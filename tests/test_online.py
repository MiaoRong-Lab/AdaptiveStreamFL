"""Regression tests for evaluation, synchronization and optional weighting."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from adaptivestreamfl.cli import args_parser
from adaptivestreamfl.core import main
from adaptivestreamfl.data import client_pro_streams, stream_client_data
from adaptivestreamfl.microcluster import MicroCluster
from adaptivestreamfl.online import RecentPrototypes, posterior_mean


class Evaluation(unittest.TestCase):
    def run_case(self, data, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "occupancy.npy", data)
            main(["--data_dir", tmp, "--output_dir", tmp, "--clients", "3",
                  "--dataset", "occupancy", "--local_init", "2", "--max_mc", "4",
                  "--global_mc", "6", "--percent_init", "0.25", *flags])
            report, = Path(tmp, "fed").glob("*.json")
            return json.loads(report.read_text())

    def setUp(self):
        x = np.random.default_rng(11).normal(size=(40, 5))
        self.data = np.column_stack([x, (x[:, 0] > 0).astype(int)])

    def test_no_gaps(self):
        clients, _ = stream_client_data(self.data, 3)
        streams, initial = client_pro_streams(clients, 0.25)
        for i, key in enumerate(clients):
            np.testing.assert_array_equal(np.vstack([initial[key], streams[key]]), self.data[i::3])

    def test_reporting_is_observational(self):
        for engine in ("online", "weighted"):
            flags = ["--aggregation_interval", "3", "--engine", engine]
            a, b = [self.run_case(self.data, *flags, "--reporting_interval", n)
                    for n in ("1", "100")]
            self.assertEqual(a["prediction_sha256"], b["prediction_sha256"])
            self.assertEqual(a["client_counts"], [11, 10, 10])
            self.assertEqual(a["evaluated"] + a["warmup"], 40)
            self.assertEqual(a["synchronizations"], 3)
            self.assertEqual(a["correct"], sum(a["client_correct"]))
            self.assertAlmostEqual(a["accuracy_pct"], 100 * a["correct"] / 31)

    def test_last_label_cannot_change_prediction(self):
        other = self.data.copy()
        other[-1, -1] = 1 - other[-1, -1]
        for flags in [[], ["--bayes"], ["--engine", "weighted"]]:
            a, b = [self.run_case(data, *flags) for data in (self.data, other)]
            self.assertEqual(a["prediction_sha256"], b["prediction_sha256"])
            self.assertEqual(abs(a["correct"] - b["correct"]), 1)

    def test_previous_round_feedback_changes_selection(self):
        server = RecentPrototypes(2, 1)
        server.sync([(1, np.array([1.2]), 1)], None)
        self.assertEqual(server.predict([0], 0, 0, 1.0)[0], 0)
        quality = posterior_mean(np.array([1, 9]), np.array([10, 10]))
        np.testing.assert_allclose(quality, [2/12, 10/12])
        server.sync([], quality)
        self.assertEqual(server.predict([0], 0, 0, 1.0)[0], 1)
        self.assertEqual(server.predict([0], 1, 0, 5.0)[0], 0)
        server.rejected.add(0)
        server.sync([], quality)
        self.assertEqual(server.predict([0], 0, 0, 1.0)[0], 0)

    def test_decay_not_repeated(self):
        cluster = MicroCluster.from_points(np.array([0.0]), 0)
        for step in [1, 2, 2]:
            cluster.decay(step, 1)
        self.assertEqual(cluster.reliability, 0.25)

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.run_case(self.data[:5])
        with self.assertRaises(ValueError):
            self.run_case(self.data[:, :-1])
        with self.assertRaises(SystemExit):
            args_parser(["--aggregation_interval", "0"])
        with self.assertRaises(SystemExit):
            args_parser(["--bayes", "--engine", "weighted"])
