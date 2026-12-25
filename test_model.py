import json
import unittest
from pathlib import Path
import numpy as np
from train import forward, load

ROOT = Path(__file__).resolve().parent


class DigitTests(unittest.TestCase):
    def test_saved_model_shapes(self):
        weights = {k: np.array(v, dtype="float32") for k, v in
                   json.loads((ROOT / "model.json").read_text()).items()}
        x, _ = load("optdigits.tes")
        probabilities, _ = forward(x[:3], weights)
        self.assertEqual(probabilities.shape, (3, 10))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)

    def test_report_matches_saved_model(self):
        weights = {k: np.array(v, dtype="float32") for k, v in
                   json.loads((ROOT / "model.json").read_text()).items()}
        x, y = load("optdigits.tes")
        probabilities, _ = forward(x, weights)
        report = json.loads((ROOT / "evaluation.json").read_text())
        self.assertAlmostEqual(float((probabilities.argmax(axis=1) == y).mean()), report["accuracy"])


if __name__ == "__main__":
    unittest.main()
