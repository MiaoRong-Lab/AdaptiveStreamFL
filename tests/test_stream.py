"""Regression checks for sample conservation, updates and paired evaluations."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from adaptivestreamfl.compare import compare
from adaptivestreamfl.data import (
    client_data_random, client_pro_streams, load_dataset, stream_client_data, stream_slice,
)
from adaptivestreamfl.microcluster import MicroCluster, MicroClusterStore
from adaptivestreamfl.prepare import convert


class StreamTests(unittest.TestCase):
    def test_no_gaps_or_repeated_rows(self):
        data = np.arange(46).reshape(23, 2)
        original = data.copy()
        for split in (stream_client_data, client_data_random):
            clients, names = split(data, 3)
            stream, initial = client_pro_streams(clients, 0.3)
            for name in names:
                np.testing.assert_array_equal(np.vstack([initial[name], stream[name]]), clients[name])
                np.testing.assert_array_equal(stream_slice(clients[name], 0.3), stream[name])
            np.testing.assert_array_equal(np.sort(np.vstack(list(clients.values()))[:, 0]), data[:, 0])
            np.testing.assert_array_equal(data, original)

    def test_invalid_partition(self):
        data = np.zeros((3, 2))
        for count in (0, 4):
            with self.assertRaises(ValueError):
                stream_client_data(data, count)
        with self.assertRaises(ValueError):
            client_pro_streams({"c": data}, 0.1)
        with self.assertRaises(ValueError):
            MicroClusterStore(1, max_clusters=0)

    def test_decay_counts_each_interval_once(self):
        cluster = MicroCluster.from_points(np.zeros(2), 1)
        for t in (1, 2, 2):
            cluster.decay(t, 1)
        self.assertAlmostEqual(cluster.reliability, 0.25)
        copied = cluster.copy()
        copied.decay(3, 1)
        self.assertAlmostEqual(copied.reliability, 0.125)

    def test_conversion_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source.csv"
            dst = Path(tmp) / "occupancy.npy"
            src.write_text("date,Temperature,Humidity,Light,CO2,HumidityRatio,Occupancy\n"
                           "2020-01-01,20,40,1,450,0.1,0\n", encoding="utf-8")
            convert([src], dst, True)
            np.testing.assert_allclose(load_dataset(tmp, "occupancy", 5), [[20, 40, 1, 450, 0.1, 0]])
            with self.assertRaises(FileExistsError):
                convert([src], dst, True)
            with self.assertRaises(ValueError):
                load_dataset(tmp, "occupancy", 4)
            for bad in (np.array([1, 2]), np.array([[np.nan, 1]]), np.empty((0, 2))):
                np.save(dst, bad)
                with self.assertRaises(ValueError):
                    load_dataset(tmp, "occupancy")

    def test_paired_tail_and_metric_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Two warm-up rows per client. Only the first client has a fourth test row.
            data = np.zeros((11, 6))
            data[-1, -1] = 1
            np.save(Path(tmp) / "occupancy.npy", data)
            out = Path(tmp) / "compare"
            compare(out, [42], ["--dataset", "occupancy", "--data_dir", tmp, "--clients", "2",
                                "--percent_init", "0.4", "--local_init", "1", "--reporting_interval", "3"])
            table = pd.read_csv(out / "runs.csv")
            self.assertEqual(len(table), 4)
            self.assertTrue((table.evaluated == 7).all())
            self.assertTrue((table.correct == 6).all())
            for report in out.rglob("*.json"):
                preset = report.parent.parent.name
                result = json.loads(report.read_text(encoding="utf-8"))
                switches = result["effective"]
                self.assertEqual(switches["dynamic_k"], preset in ("k_only", "full"))
                self.assertEqual(switches["adaptive_radius"], preset in ("prototype_only", "full"))
                self.assertEqual(switches["uncertainty_feedback"], preset == "full")
                self.assertAlmostEqual(result["accuracy_pct"], 600 / 7)
                csv = pd.read_csv(report.with_suffix(".csv"))
                self.assertEqual(csv.step.tolist(), [3, 4])
                self.assertEqual(csv.iloc[-1].tolist(), [4, 75, 100])
            with self.assertRaises(FileExistsError):
                compare(out, [42], [])
