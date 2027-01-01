"""Run paired stream experiments with separate outputs for each seed and mode."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .core import main as train


def compare(output, seeds, extra):
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in seeds:
        fingerprint = None
        for mode in ("baseline", "k_only", "prototype_only", "full"):
            folder = output / str(seed) / mode
            train([*extra, "--seed", str(seed), "--output_dir", str(folder),
                   "--run_type", "AdaptiveStreamFL", "--component_mode", mode])
            report, = (folder / "fed").glob("*.json")
            run = json.loads(report.read_text(encoding="utf-8"))
            key = (run["array_sha256"], run["initialized"], run["evaluated"])
            if run["initialized"] + run["evaluated"] != run["rows"] or fingerprint not in (None, key):
                raise RuntimeError("Unpaired data or incomplete stream")
            fingerprint = key
            rows.append({"seed": seed, "preset": mode, **{
                k: run[k] for k in ("dataset", "array_sha256", "evaluated", "correct", "accuracy_pct")
            }})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "runs.csv", index=False)
    stats = frame.groupby("preset")["accuracy_pct"].agg(["count", "mean", "std"])
    stats.to_csv(output / "summary.csv")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--dataset", default="demo")
    args, extra = parser.parse_known_args()
    if any(arg.split("=")[0] in ("--run_type", "--component_mode", "--output_dir", "--seed",
                                "--adaptive_mode", "--dynamic_k_adjustment", "--enable_prototype_learning")
           for arg in extra):
        parser.error("Mode, seed and output are managed by compare")
    compare(args.out, args.seeds, ["--dataset", args.dataset, *extra])
