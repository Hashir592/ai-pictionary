"""Open the demo in a real (headless) browser, draw with the mouse and take screenshots.

Usage:  python tools/test_demo_ui.py [--models models] [--shots results/screenshots] [--words cat,house]
"""

import argparse
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from server import Predictor, create_app   # noqa: E402


def draw(page, strokes, fraction=1.0):
    """Draw a Quick, Draw! drawing on the page with real mouse events."""
    box = page.locator("#board").bounding_box()
    scale = box["width"] / 640

    def at(x, y):
        return box["x"] + (50 + x * 540 / 255) * scale, box["y"] + (50 + y * 540 / 255) * scale

    total = sum(len(s[0]) for s in strokes)
    remaining = max(2, int(total * fraction))
    for xs, ys in strokes:
        if remaining <= 0:
            break
        page.mouse.move(*at(xs[0], ys[0]))
        page.mouse.down()
        remaining -= 1
        for x, y in list(zip(xs, ys))[1:]:
            if remaining <= 0:
                break
            page.mouse.move(*at(x, y), steps=5)
            remaining -= 1
        page.mouse.up()
    page.wait_for_timeout(700)


def top_guess(page, panel):
    return page.locator(f"#{panel} .row .name").first.inner_text()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=str(ROOT / "models"))
    parser.add_argument("--shots", default=str(ROOT / "results" / "screenshots"))
    parser.add_argument("--words", default="")
    args = parser.parse_args()
    shots = Path(args.shots)
    shots.mkdir(parents=True, exist_ok=True)

    predictor = Predictor(args.models)
    server = make_server("127.0.0.1", 5077, create_app(args.models), threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # For each word pick one stored test drawing for the screenshots: both models should be right
    # when it is finished, and ideally only the improved one is right when it is half drawn.
    # (These are chosen examples; the honest overall numbers are in results/improvement.csv.)
    def score(example):
        word = example["label"]
        index = predictor.categories.index(word)
        total, left, half = sum(len(s[0]) for s in example["strokes"]), 0, []
        left = max(2, int(total * 0.5))
        for xs, ys in example["strokes"]:
            if left > 0:
                half.append([xs[:left], ys[:left]])
                left -= len(xs[:left])
        guess = predictor.predict(half)
        early = bool(guess["improved"]) and guess["improved"][0]["label"] == word
        return (min(example["improved"][index], example["normal"][index]) > 0.5,
                early and guess["normal"][0]["label"] != word,
                early, example["improved"][index])

    def best_example(word):
        pool = [e for e in predictor.examples if e["label"] == word]
        return max(pool, key=score) if pool else None

    words = [w for w in args.words.split(",") if w and best_example(w)]
    if not words:
        words = list(dict.fromkeys(e["label"] for e in predictor.examples))[:3]

    errors, results = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1180, "height": 820}, device_scale_factor=1.5)
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("http://127.0.0.1:5077/")
        page.wait_for_function("document.getElementById('total').textContent !== '0'")
        page.screenshot(path=shots / "demo_start.png")

        for word in words:
            example = best_example(word)
            slug = word.replace(" ", "_")
            page.click("#clear")
            draw(page, example["strokes"], fraction=0.5)
            half = (top_guess(page, "improved"), top_guess(page, "normal"))
            page.screenshot(path=shots / f"demo_{slug}_half.png")
            page.click("#clear")
            draw(page, example["strokes"])
            full = (top_guess(page, "improved"), top_guess(page, "normal"))
            page.screenshot(path=shots / f"demo_{slug}_full.png")
            results.append((word, half, full))

        # undo removes the last stroke, clear empties the board
        page.click("#undo")
        page.click("#clear")
        page.wait_for_timeout(300)
        assert page.locator("#improved .empty").count() == 1, "clear did not empty the guesses"

        # game mode: the page asks for a word, we draw it
        page.evaluate("categories.length = 0; categories.push(%r)" % words[0])
        page.click("#play")
        draw(page, best_example(words[0])["strokes"])
        banner = page.locator("#banner").inner_text()
        page.screenshot(path=shots / "demo_game.png")

        # replay of a stored test drawing
        page.click("#replay")
        page.wait_for_timeout(5000)
        assert page.locator("#improved .row").count() >= 3, "replay gave no guesses"
        page.screenshot(path=shots / "demo_replay.png")

        # phone-sized screen still fits
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(300)
        overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        browser.close()
    server.shutdown()

    for word, half, full in results:
        print(f"{word:14s} half: improved={half[0]!r} normal={half[1]!r} | full: improved={full[0]!r} normal={full[1]!r}")
    print("game banner:", banner)
    print("sideways scroll on phone width:", overflow, "px")
    print("browser errors:", errors or "none")
    assert not errors
    assert overflow <= 0
    print("UI TEST PASSED")


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"took {time.time() - start:.0f} s")
