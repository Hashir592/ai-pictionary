"""Automatic checks.   Run:  python -m unittest discover tests -v

The tests that need trained models are skipped if models/ is empty.
"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from model import MODELS, build_model, count_parameters, cut_drawings      # noqa: E402
from strokes import MAX_POINTS, pack, simplify_drawing, to_points          # noqa: E402

MODEL_FOLDER = ROOT / "models"
HAS_MODELS = (MODEL_FOLDER / "improved.pt").exists()


def sample_batch():
    drawings = [[[[0, 100, 200], [0, 50, 255]], [[20, 40], [200, 220]]],
                [[[0, 255], [0, 10]]]]
    packed = [pack(d) for d in drawings]
    points = torch.from_numpy(np.stack([p for p, _ in packed])).float()
    lengths = torch.tensor([n for _, n in packed])
    return points, lengths


class StrokeTests(unittest.TestCase):
    def test_simplify_moves_and_scales_to_0_255(self):
        result = simplify_drawing([[[300, 400, 500], [120, 180, 160]]])
        xs, ys = result[0]
        self.assertEqual(min(xs), 0)
        self.assertEqual(min(ys), 0)
        self.assertEqual(max(xs + ys), 255)

    def test_straight_line_keeps_only_two_points(self):
        result = simplify_drawing([[list(range(0, 300, 3)), list(range(0, 300, 3))]])
        self.assertEqual(len(result[0][0]), 2)

    def test_empty_and_single_dot(self):
        self.assertEqual(simplify_drawing([]), [])
        self.assertEqual(simplify_drawing([[[5], [5]]]), [[[0], [0]]])

    def test_pack_shape_pen_flag_and_limit(self):
        packed, length = pack([[[1, 2], [3, 4]], [[5], [6]]])
        self.assertEqual(packed.shape, (MAX_POINTS, 3))
        self.assertEqual(length, 3)
        self.assertEqual(packed[:3, 2].tolist(), [0, 1, 1])
        long_stroke = [[[i % 255 for i in range(500)], [i % 200 for i in range(500)]]]
        self.assertEqual(pack(long_stroke)[1], MAX_POINTS)

    def test_matches_google_simplification(self):
        """Our clean-up of raw mouse points must match the data the model learned from."""
        pairs = json.loads((ROOT / "tests" / "raw_vs_simplified.json").read_text())
        identical, distances = 0, []
        for pair in pairs:
            ours = simplify_drawing(pair["raw"])
            identical += ours == pair["simplified"]
            a = to_points(ours)[:, :2].astype(float)
            b = to_points(pair["simplified"])[:, :2].astype(float)
            d = np.linalg.norm(a[:, None] - b[None], axis=2)
            distances.append(max(d.min(1).mean(), d.min(0).mean()))
        self.assertGreaterEqual(identical / len(pairs), 0.8)
        self.assertLess(max(distances), 3.0)


class ModelTests(unittest.TestCase):
    def test_output_shape_and_parameter_count(self):
        points, lengths = sample_batch()
        for name in MODELS:
            model = build_model(name, 100)
            self.assertEqual(model(points, lengths).shape, (2, 100), name)
            self.assertGreater(count_parameters(model)[0], 50_000)

    def test_padding_does_not_change_the_answer(self):
        points, lengths = sample_batch()
        dirty = points.clone()
        for row, n in enumerate(lengths):
            dirty[row, n:] = 123.0
        for name in MODELS:
            model = build_model(name, 10).eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(model(points, lengths), model(dirty, lengths), atol=1e-5), name)

    def test_cutting_a_drawing(self):
        points, lengths = sample_batch()
        whole, same = cut_drawings(points, lengths, 1.0)
        self.assertTrue(torch.equal(same, lengths))
        self.assertTrue(torch.allclose(whole, points, atol=1e-3))
        half, shorter = cut_drawings(points, lengths, 0.5)
        self.assertEqual(shorter.tolist(), [3, 2])
        self.assertAlmostEqual(half[0, :3, :2].max().item(), 255.0, places=3)   # re-scaled
        self.assertEqual(half[0, 2, 2].item(), 1.0)                             # pen lifted at the cut
        self.assertEqual(half[0, 3:].abs().sum().item(), 0.0)


@unittest.skipUnless(HAS_MODELS, "trained models are not in models/ yet")
class TrainedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from server import create_app
        cls.app = create_app(MODEL_FOLDER)
        cls.client = cls.app.test_client()
        from server import Predictor
        cls.predictor = Predictor(MODEL_FOLDER)

    def test_same_probabilities_as_the_kaggle_notebook(self):
        worst = 0.0
        for example in self.predictor.examples:
            scores = self.predictor.probabilities(example["strokes"])
            for key in ("normal", "improved"):
                worst = max(worst, float(np.abs(scores[key].numpy() - np.array(example[key])).max()))
        self.assertLess(worst, 0.01)

    def test_full_demo_path_recognises_test_drawings(self):
        """Blow each test drawing up to canvas size and send it through the whole demo."""
        right = 0
        for example in self.predictor.examples:
            canvas = [[[50 + x * 2.1 for x in xs], [50 + y * 2.1 for y in ys]] for xs, ys in example["strokes"]]
            answer = self.client.post("/predict", json={"strokes": canvas}).get_json()
            right += example["label"] in [g["label"] for g in answer["improved"][:3]]
        self.assertGreater(right / len(self.predictor.examples), 0.7)

    def test_server_pages_and_bad_input(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertGreater(len(self.client.get("/info").get_json()["categories"]), 1)
        self.assertEqual(self.client.get("/example").status_code, 200)
        for bad in [None, {"strokes": "cat"}, {"strokes": [[[1, 2], [1]]]}, {"strokes": [[["a"], ["b"]]]}]:
            self.assertEqual(self.client.post("/predict", json=bad).status_code, 400, bad)
        empty = self.client.post("/predict", json={"strokes": []}).get_json()
        self.assertEqual(empty["improved"], [])


if __name__ == "__main__":
    unittest.main()
