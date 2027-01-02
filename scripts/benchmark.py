"""Paired Occupancy runs. No downloads. Run from the repository root."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--output", default="occupancy.csv")
    parser.add_argument("--clients", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 42])
    args = parser.parse_args()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(args.output, "x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["clients", "seed", "bayes", "warmup", "evaluated", "correct",
                         "accuracy_pct", "matrix_sha256", "prediction_sha256"])
        for clients in args.clients:
            for seed in args.seeds:
                pair = []
                for bayes in (False, True):
                    with TemporaryDirectory() as tmp:
                        cmd = [sys.executable, "-m", "adaptivestreamfl", "--dataset", "occupancy",
                               "--data_dir", args.data_dir, "--output_dir", tmp, "--engine", "online",
                               "--clients", str(clients), "--seed", str(seed)]
                        subprocess.run(cmd + (["--bayes"] if bayes else []), check=True, env=env)
                        path, = Path(tmp).glob("fed/*.json")
                        info = json.loads(path.read_text())
                        pair.append((info["matrix_sha256"], info["client_counts"]))
                        writer.writerow([clients, seed, int(bayes), info["warmup"], info["evaluated"],
                                         info["correct"], round(info["accuracy_pct"], 6),
                                         info["matrix_sha256"], info["prediction_sha256"]])
                        f.flush()
                if pair[0] != pair[1]:
                    raise RuntimeError("Paired runs used different data or stream lengths")


if __name__ == "__main__":
    main()
