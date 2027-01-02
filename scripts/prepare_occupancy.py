"""Convert a local UCI Occupancy Detection zip to the benchmark's row order."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


COLUMNS = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("dataset/occupancy.npy"))
    args = parser.parse_args()
    with ZipFile(args.archive) as z:
        parts = []
        for name in ("datatest.txt", "datatest2.txt", "datatraining.txt"):
            with z.open(name) as f:
                parts.append(pd.read_csv(f)[COLUMNS].to_numpy(dtype=float))
    data = np.vstack(parts)
    if data.shape != (20560, 6) or not np.isfinite(data).all() or not np.isin(data[:, -1], [0, 1]).all():
        raise ValueError("Unexpected Occupancy archive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.save(f, data, allow_pickle=False)


if __name__ == "__main__":
    main()
