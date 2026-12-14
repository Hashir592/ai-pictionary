"""Download a few drawings in BOTH raw and simplified form (for the tests).

The raw form is what a mouse produces; the simplified form is what we train on.
The test checks that our own simplify_drawing() turns one into the other.
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://storage.googleapis.com/quickdraw_dataset/full/"
WORDS = ["cat", "house", "bicycle", "sun", "fish", "star"]
PER_WORD = 8


def lines(kind, word):
    url = f"{BASE}{kind}/{urllib.parse.quote(word)}.ndjson"
    with urllib.request.urlopen(url, timeout=60) as response:
        for line in response:
            yield json.loads(line)


pairs = []
for word in WORDS:
    raw = {}
    for record in lines("raw", word):
        if record["recognized"]:
            raw[record["key_id"]] = record["drawing"]
        if len(raw) == PER_WORD:
            break
    for number, record in enumerate(lines("simplified", word)):
        if record["key_id"] in raw:
            drawing = raw.pop(record["key_id"])
            pairs.append({"word": word, "raw": [s[:2] for s in drawing], "simplified": record["drawing"]})
        if not raw or number > 20000:
            break
    print(word, "pairs so far:", len(pairs))

target = ROOT / "tests" / "raw_vs_simplified.json"
target.write_text(json.dumps(pairs))
print("saved", len(pairs), "pairs to", target)
