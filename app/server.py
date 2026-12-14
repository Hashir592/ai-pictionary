"""AI Pictionary demo: a drawing page plus the two trained models.

Run:   python app/server.py          then open http://127.0.0.1:5000
"""

import argparse
import json
import random
import sys
import threading
import webbrowser
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model import build_model, count_parameters   # noqa: E402
from strokes import pack, simplify_drawing        # noqa: E402


class Predictor:
    """KEY POINT (the demo's brain): loads the trained models once and answers 'what is this drawing?'."""

    def __init__(self, model_folder):
        folder = Path(model_folder)
        info = json.loads((folder / "labels.json").read_text())
        self.categories = info["categories"]
        self.names = {"normal": info["normal_model"], "improved": info["improved_model"]}
        self.models = {}
        for key, name in self.names.items():
            model = build_model(name, len(self.categories))
            weights = torch.load(folder / f"{key}.pt", map_location="cpu", weights_only=True)   # saved weights from Kaggle
            model.load_state_dict(weights)
            self.models[key] = model.eval()
        checks = folder / "demo_checks.json"
        self.examples = json.loads(checks.read_text()) if checks.exists() else []

    @torch.no_grad()
    def probabilities(self, strokes):
        """Scores of both models for strokes already in Quick, Draw! format."""
        packed, length = pack(strokes)
        if length < 2:
            return None
        points = torch.from_numpy(packed[None]).float()
        lengths = torch.tensor([length])
        return {key: model(points, lengths).softmax(1)[0] for key, model in self.models.items()}

    def predict(self, raw_strokes, top=5):
        """Full path for the demo: raw mouse points -> simplify -> models -> best guesses."""
        strokes = simplify_drawing(raw_strokes)
        scores = self.probabilities(strokes) if strokes else None
        if scores is None:
            return {"strokes": strokes, "normal": [], "improved": []}
        answer = {"strokes": strokes}
        for key, probability in scores.items():
            values, labels = probability.topk(min(top, len(self.categories)))
            answer[key] = [{"label": self.categories[i], "percent": round(v * 100, 1)}
                           for v, i in zip(values.tolist(), labels.tolist())]
        return answer


def valid_strokes(strokes):
    """Accept only [[[x...], [y...]], ...] with a sensible number of points."""
    if not isinstance(strokes, list) or len(strokes) > 500:
        return False
    total = 0
    for stroke in strokes:
        if not (isinstance(stroke, list) and len(stroke) >= 2 and isinstance(stroke[0], list)
                and isinstance(stroke[1], list) and len(stroke[0]) == len(stroke[1])):
            return False
        if not all(isinstance(v, (int, float)) and -1e5 < v < 1e5 for v in stroke[0] + stroke[1]):
            return False
        total += len(stroke[0])
    return total <= 20000


def create_app(model_folder=ROOT / "models"):
    predictor = Predictor(model_folder)
    app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"))
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

    @app.get("/")
    def page():
        return send_from_directory(app.static_folder, "index.html")

    @app.get("/info")
    def info():
        return jsonify(categories=predictor.categories, models=predictor.names,
                       parameters={k: count_parameters(m)[0] for k, m in predictor.models.items()},
                       examples=len(predictor.examples))

    @app.get("/example")
    def example():
        if not predictor.examples:
            return jsonify(error="no examples"), 404
        wanted = request.args.get("label")
        pool = [e for e in predictor.examples if e["label"] == wanted] or predictor.examples
        chosen = random.choice(pool)
        return jsonify(label=chosen["label"], strokes=chosen["strokes"])

    # KEY POINT (live guessing): the drawing page sends the strokes here after every pen movement
    @app.post("/predict")
    def predict():
        body = request.get_json(silent=True) or {}
        strokes = body.get("strokes")
        if not valid_strokes(strokes):
            return jsonify(error="strokes must look like [[[x,...],[y,...]], ...]"), 400
        return jsonify(predictor.predict(strokes))

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=str(ROOT / "models"))
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--open", action="store_true", help="open the page in your browser")
    args = parser.parse_args()
    app = create_app(args.models)
    print(f"\nAI Pictionary is running. Open  http://127.0.0.1:{args.port}  in your browser.\n")
    if args.open:
        threading.Timer(1.0, webbrowser.open, [f"http://127.0.0.1:{args.port}"]).start()
    app.run(host="127.0.0.1", port=args.port, debug=False)
