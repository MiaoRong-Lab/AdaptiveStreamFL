"""Dataset loading and stream partition helpers."""

from __future__ import annotations

import collections
from pathlib import Path

import numpy as np


def load_dataset(data_dir, dataset_name, expected_features=None):
    """Load a prepared .npy dataset whose last column is the label."""
    data_path = Path(data_dir) / f"{dataset_name}.npy"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {data_path}. "
            "Use --data_dir to point to prepared .npy files."
        )

    data = np.load(data_path, allow_pickle=False)
    if data.ndim != 2 or not len(data) or data.shape[1] < 2:
        raise ValueError("Expected a nonempty 2D array with features and a final label column")
    if data.dtype.kind not in "biuf" or not np.isfinite(data).all():
        raise ValueError("Features and labels must be finite real numbers")
    if expected_features is not None and data.shape[1] - 1 != expected_features:
        raise ValueError(
            f"Dataset feature count mismatch: expected {expected_features}, got {data.shape[1] - 1}. "
            "Check preprocessing or set --features explicitly."
        )
    return data.astype(float, copy=False)


def initial_class_data(data, init_percent, label_index):
    """Return initial samples grouped by class label."""
    class_data = {}
    limit_size = int(init_percent * len(data))
    initial_load = data[0:limit_size, :]
    all_classes = np.unique(initial_load[:, label_index])

    for class_label in list(all_classes):
        class_data[int(class_label)] = initial_load[initial_load[:, label_index] == class_label]

    return class_data


def partition_by_class(initial_load, label_index):
    """Group an existing initial sample array by class label."""
    class_data = {}
    all_classes = np.unique(initial_load[:, label_index])
    for class_label in list(all_classes):
        class_data[int(class_label)] = initial_load[initial_load[:, label_index] == class_label]
    return class_data


def stream_slice(data, init_percent):
    """Return the stream portion after the initial prototype slice."""
    initial_size = int(init_percent * len(data))
    return data[initial_size:]


def client_data_random(data, num_clients=10, client_initial="c"):
    """Randomly shard data into client partitions."""
    return stream_client_data(np.random.permutation(data), num_clients, client_initial)


def stream_client_data(data, num_clients=10, client_initial="c"):
    """Preserve order and keep the final incomplete round."""
    if not 1 <= num_clients <= len(data):
        raise ValueError("clients must be between 1 and the number of samples")
    names = [f"{client_initial}_{i + 1}" for i in range(num_clients)]
    return collections.OrderedDict(
        (name, data[i::num_clients]) for i, name in enumerate(names)
    ), names


def client_pro_streams(clients_data, init_percent):
    """Split each client's partition into prototype and stream samples."""
    if not 0 < init_percent < 1:
        raise ValueError("percent_init must be strictly between 0 and 1")
    proto_data = collections.OrderedDict()
    stream_data = collections.OrderedDict()

    for client_key in clients_data.keys():
        client_records = len(clients_data[client_key])
        client_init = int(init_percent * client_records)
        if not 0 < client_init < client_records:
            raise ValueError(f"{client_key}: need at least one initial and one evaluation sample")
        proto_data[client_key] = clients_data[client_key][0:client_init, :]
        stream_data[client_key] = clients_data[client_key][client_init:]

    return stream_data, proto_data
