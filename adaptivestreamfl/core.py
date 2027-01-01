"""Command-line runner for the AdaptiveStreamFL reference implementation."""

from __future__ import annotations

import hashlib
import json
import platform
import socket

from collections import deque
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import sklearn

from .adaptive import (
    AdaptiveConfig,
    AdaptivePrototypeLearner,
    PrototypeAggregator,
    mean_or_default,
)
from .cli import apply_component_mode, args_parser
from .data import client_pro_streams, load_dataset, stream_client_data
from .microcluster import MicroClusterStore
from .runtime import DATASET_FEATURES, configure_standard_streams, on_off, set_random_seed


configure_standard_streams()


def result_file(output_dir: Path, *parts: str) -> Path:
    """Return an output path and create parent directories."""
    path = output_dir.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def normalize_labels(data: np.ndarray) -> np.ndarray:
    """Return a copy whose label column is encoded as contiguous integers."""
    normalized = np.asarray(data, dtype=float).copy()
    labels = normalized[:, -1]
    unique_labels = {label: idx for idx, label in enumerate(sorted(np.unique(labels)))}
    normalized[:, -1] = np.array([unique_labels[label] for label in labels], dtype=float)
    return normalized


def initialize_client_stores(
    proto_data: Dict[str, np.ndarray],
    feature_count: int,
    clusters_per_class: int,
    max_clusters: int,
    decay_rate: float,
    seed: int,
) -> Dict[str, MicroClusterStore]:
    """Create one local prototype store per client."""
    stores: Dict[str, MicroClusterStore] = {}
    for offset, (client_id, client_samples) in enumerate(proto_data.items()):
        store = MicroClusterStore(feature_count, max_clusters=max_clusters, decay_rate=decay_rate)
        store.initialize(client_samples, clusters_per_class=clusters_per_class, seed=seed + offset)
        stores[client_id] = store
    return stores


def recent_accuracy(history: Iterable[int], default: float = 1.0) -> float:
    values = list(history)
    if not values:
        return default
    return float(np.mean(values))


def run_stream(
    stream_data: Dict[str, np.ndarray],
    local_stores: Dict[str, MicroClusterStore],
    feature_count: int,
    output_dir: Path,
    dataset: str,
    client_count: int,
    max_clusters: int,
    global_max_clusters: int,
    reporting_interval: int,
    config: AdaptiveConfig,
    run_type: str,
    metadata=None,
) -> MicroClusterStore:
    """Run one federated stream pass and write step-level accuracy CSVs."""
    learner = AdaptivePrototypeLearner(config)
    aggregator = PrototypeAggregator(feature_count, max_clusters=global_max_clusters, config=config)
    global_store = MicroClusterStore(feature_count, max_clusters=global_max_clusters)
    hostname = socket.gethostname()

    client_ids = list(stream_data.keys())
    if not client_ids or any(len(rows) == 0 for rows in stream_data.values()):
        raise ValueError("Each client needs evaluation samples")
    max_steps = max((len(stream_data[client_id]) for client_id in client_ids), default=0)
    correct_counts = {client_id: 0 for client_id in client_ids}
    recent_correct = {client_id: deque(maxlen=100) for client_id in client_ids}
    recent_uncertainty = {client_id: deque(maxlen=100) for client_id in client_ids}
    accuracy_rows: list[list[float]] = []

    client_scores: Dict[str, tuple[float, float]] = {}
    seen = dict.fromkeys(client_ids, 0)
    uncertainty_sum = dict.fromkeys(client_ids, 0.0)
    for step_index in range(max_steps):

        for client_id in client_ids:
            if step_index >= len(stream_data[client_id]):
                continue
            seen[client_id] += 1
            sample = stream_data[client_id][step_index]
            features = sample[:feature_count]
            label = int(sample[feature_count])
            local_store = local_stores[client_id]

            local_acc = recent_accuracy(recent_correct[client_id])
            local_uncertainty = mean_or_default(recent_uncertainty[client_id], default=0.0)

            # Read-only view: prediction never modifies cluster statistics.
            prediction_store = MicroClusterStore(feature_count, max_clusters + global_max_clusters)
            prediction_store.clusters = local_store.clusters + global_store.clusters
            k_value = learner.select_k(local_acc, local_uncertainty, len(prediction_store))
            radius_multiplier = learner.radius_multiplier(local_acc, local_uncertainty)

            prediction, uncertainty = prediction_store.predict(features, k=k_value)
            is_correct = int(prediction == label)
            correct_counts[client_id] += is_correct
            recent_correct[client_id].append(is_correct)
            uncertainty_sum[client_id] += uncertainty
            if config.enable_uncertainty_quantification:
                recent_uncertainty[client_id].append(uncertainty)
            learner.remember_uncertainty(uncertainty)

            local_store.learn(features, label, timestamp=step_index, radius_multiplier=radius_multiplier)
            local_store.decay_reliability(current_time=step_index)

            cumulative_accuracy = correct_counts[client_id] / seen[client_id]
            client_scores[client_id] = (cumulative_accuracy, uncertainty)

        if (step_index + 1) % max(1, reporting_interval) == 0 or step_index + 1 == max_steps:
            global_store = aggregator.aggregate(local_stores, client_scores)
            row = [step_index + 1]
            for client_id in client_ids:
                row.append(round(correct_counts[client_id] / seen[client_id] * 100.0, 6))
            accuracy_rows.append(row)

    columns = ["step", *client_ids]
    results = pd.DataFrame(accuracy_rows, columns=columns)
    filename = f"{hostname}_{dataset}_{client_count}_{max_clusters}_{run_type.lower()}.csv"
    output = result_file(output_dir, "fed", filename)
    summary = {
        **(metadata or {}),
        "mode": run_type,
        "evaluated": sum(seen.values()),
        "correct": sum(correct_counts.values()),
        "accuracy_pct": 100 * sum(correct_counts.values()) / sum(seen.values()),
        "per_client": {
            cid: {
                "evaluated": seen[cid],
                "correct": correct_counts[cid],
                "mean_distance_uncertainty": uncertainty_sum[cid] / seen[cid],
            }
            for cid in client_ids
        },
    }
    results.to_csv(output, index=False)
    output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Evaluated {summary['evaluated']} samples, accuracy={summary['accuracy_pct']:.3f}%")
    print(f"Results: {output}")

    if config.enable_component_tracking and accuracy_rows:
        mean_accuracy = float(np.mean(accuracy_rows[-1][1:]))
        config.record_component_metric(f"{config.component_mode}_performance", mean_accuracy)

    return global_store


def input_array(args):
    expected = args.features if args.features is not None else DATASET_FEATURES.get(args.dataset)
    if args.dataset == "demo":
        rng = np.random.default_rng(args.seed)
        x = rng.normal(size=(601, 2))
        boundary = np.linspace(0, np.pi, len(x))
        y = x[:, 0] * np.cos(boundary) + x[:, 1] * np.sin(boundary) > 0
        raw = np.column_stack([x, y])
    elif args.dataset == "digits64":
        from sklearn.datasets import load_digits
        x, y = load_digits(return_X_y=True)
        raw = np.column_stack([x, y])
    else:
        raw = load_dataset(args.data_dir, args.dataset, expected)
    feature_count = raw.shape[1] - 1
    if expected is not None and feature_count != expected:
        raise ValueError(f"Expected {expected} features, found {feature_count}")
    return raw


def provenance(raw, args):
    return {
        "dataset": args.dataset, "rows": len(raw), "features": raw.shape[1] - 1,
        "array_sha256": hashlib.sha256(np.ascontiguousarray(raw, dtype="<f8")).hexdigest(),
        "parameters": {k: v for k, v in vars(args).items() if k not in ("data_dir", "output_dir", "out")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }


def run(run_type: str, args) -> MicroClusterStore:
    """Load data, initialize clients, and run the requested mode."""
    raw = input_array(args)
    feature_count = raw.shape[1] - 1
    metadata = provenance(raw, args)
    data = normalize_labels(raw)
    clients_data, _ = stream_client_data(data, num_clients=args.clients)
    stream_data, proto_data = client_pro_streams(clients_data, init_percent=args.percent_init)

    config = AdaptiveConfig()
    config.adaptive_mode = bool(args.adaptive_mode and run_type == "AdaptiveStreamFL")
    config.dynamic_k_adjustment = bool(args.dynamic_k_adjustment)
    config.smart_cluster_merge = bool(args.smart_cluster_merge)
    config.adaptive_weight_balance = bool(args.adaptive_weight_balance)
    config.performance_monitoring = bool(args.performance_monitoring)
    config.min_accuracy_threshold = float(args.min_accuracy_threshold)
    config.adaptation_frequency = int(args.adaptation_frequency)
    config.enable_prototype_learning = bool(args.enable_prototype_learning)
    config.enable_component_tracking = bool(args.enable_component_tracking)
    config.component_mode = args.component_mode or "full"
    config.prototype_quality_threshold = float(args.prototype_quality_threshold)

    if run_type != "AdaptiveStreamFL" or not args.adaptive_mode:
        apply_component_mode(config, "baseline")
        config.adaptive_mode = False
    elif args.component_mode is not None:
        apply_component_mode(config, config.component_mode)

    metadata["initialized"] = sum(map(len, proto_data.values()))
    metadata["effective"] = {
        "dynamic_k": config.dynamic_k_adjustment,
        "adaptive_radius": config.enable_prototype_learning,
        "uncertainty_feedback": config.enable_uncertainty_quantification,
    }
    local_stores = initialize_client_stores(
        proto_data=proto_data,
        feature_count=feature_count,
        clusters_per_class=args.local_init,
        max_clusters=args.max_mc,
        decay_rate=args.decay_rate,
        seed=args.seed,
    )

    print("AdaptiveStreamFL stream evaluation")
    print(f"dataset={args.dataset}, clients={args.clients}, mode={run_type}")
    print(f"adaptive_mode={on_off(config.adaptive_mode)}, dynamic_k={on_off(config.dynamic_k_adjustment)}")
    print(f"prototype_learning={on_off(config.enable_prototype_learning)}, uncertainty_feedback={on_off(config.enable_uncertainty_quantification)}")

    return run_stream(
        stream_data=stream_data,
        local_stores=local_stores,
        feature_count=feature_count,
        output_dir=Path(args.output_dir),
        dataset=args.dataset,
        client_count=args.clients,
        max_clusters=args.max_mc,
        global_max_clusters=args.global_mc,
        reporting_interval=args.reporting_interval,
        config=config,
        run_type=run_type,
        metadata=metadata,
    )


def main(argv=None) -> None:
    args = args_parser(argv)
    set_random_seed(args.seed)

    run(args.run_type, args)


if __name__ == "__main__":
    main()
