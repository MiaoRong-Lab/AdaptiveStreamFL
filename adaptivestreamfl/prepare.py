"""Convert ordered numeric tables or UCI Occupancy Detection files to .npy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def convert(paths, output, occupancy=False):
    """Keep file and row order. Never overwrite prepared experimental data."""
    frames = []
    for path in paths:
        if occupancy:
            names = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]
            frame = pd.read_csv(path)[names]
        else:
            frame = pd.read_csv(path, sep=r"[\s,]+", header=None, engine="python")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True).to_numpy(dtype=float)
    if not len(data) or data.shape[1] < 2 or not np.isfinite(data).all():
        raise ValueError("Expected nonempty finite rows of equal width ending in a label")
    target = Path(output)
    if target.suffix != ".npy":
        raise ValueError("Use an output path ending in .npy")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        np.save(handle, data, allow_pickle=False)
    print(f"{target}: {len(data)} rows, {data.shape[1] - 1} features")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--occupancy", action="store_true", help="Select the six named UCI columns")
    options = parser.parse_args()
    convert(options.inputs, options.output, options.occupancy)
