import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from adaptivestreamfl.paper import (
    aggregate, candidates, carry_missing, entropy, fit_scales, main, posterior_weights, probabilities,
)


class PaperTests(unittest.TestCase):
    def test_entropy_ranges(self):
        self.assertAlmostEqual(entropy([1, 1, 0]), np.log(2))
        self.assertEqual(candidates(0.71), (1, 3, 5))
        self.assertEqual(candidates(0.3), (3, 5, 7))
        self.assertEqual(candidates(0.2), (5, 7, 9, 11))

    def test_quality_and_radius(self):
        x = np.array([[-3.0], [-1.0], [1.0], [3.0]])
        y = np.array([0, 0, 1, 1])
        with threadpool_limits(limits=1):
            model = fit_scales(x, y, 2, 2, [], 0.5, 42, 0.8, "max")
        self.assertEqual(len(model), 2)
        self.assertAlmostEqual(model[0].quality, (0.5 + 4 + 1) / 3)
        self.assertAlmostEqual(model[0].radius, 1.05)
        self.assertEqual(fit_scales(x, y, 2, 1, [], 0, 42, 0.8, "max"), [])
        all_scales = fit_scales(x, y, 2, 1, [], 0, 42, 0.8, "two_sigma", "class")
        self.assertEqual({p.scale for p in all_scales}, {1, 2, 4, 8})
        self.assertAlmostEqual(all_scales[0].radius, 2)
        self.assertEqual(len(carry_missing(all_scales, [])), 2)
        self.assertEqual(len(carry_missing(all_scales, all_scales)), len(all_scales))
        posterior = probabilities(all_scales, x)
        np.testing.assert_allclose(posterior.sum(axis=1), 1)
        np.testing.assert_array_equal(posterior.argmax(axis=1), y)

    def test_weights_and_intervals(self):
        weights = posterior_weights([1, 2], [-4000, -4000], [2, 1], [0, 0])
        np.testing.assert_allclose(weights, [0.5, 0.5])
        np.testing.assert_allclose(posterior_weights([1, 2], [0, 0], [0, 0], [1, 1]), [1/3, 2/3])
        np.testing.assert_allclose(posterior_weights([1, 1], [0, 0], [1, 1], [0, 1]), [1, 0])
        mean, low, high = aggregate(np.array([[[1, 0]], [[0, 1]]]), weights)
        np.testing.assert_allclose(mean, [[0.5, 0.5]])
        self.assertTrue((low <= mean).all() and (high >= mean).all())

    def test_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            main(["--dataset", "demo", "--clients", "3", "--out", str(out),
                  "--grouping", "class", "--seeds", "42", "--peers", "2"])
            run = out / "3" / "42"
            report = json.loads((run / "metrics.json").read_text())
            self.assertEqual(report["initialized"], 300)
            self.assertEqual(report["evaluated"], 301)
            self.assertEqual(report["fallback_rows"], 0)
            table = pd.read_csv(run / "rounds.csv")
            self.assertEqual(table.evaluated.sum(), 301)
            self.assertEqual(table.correct.sum(), report["correct"])
            np.testing.assert_allclose(table.groupby("round").next_weight.sum(), 1)
            self.assertIsNone(json.loads((out / "summary.json").read_text())[0]["ci95_pct"])
