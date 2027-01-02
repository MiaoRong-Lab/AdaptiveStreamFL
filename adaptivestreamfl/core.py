"""Command-line runner for the AdaptiveStreamFL reference implementation."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path
from typing import Dict, Iterable

from uuid import uuid4

import numpy as np
import pandas as pd

from . import __version__
from .adaptive import (
    AdaptiveConfig,
    AdaptivePrototypeLearner,
    PrototypeAggregator,
    combine_stores,
    mean_or_default,
)
from .cli import apply_component_mode, args_parser
from .data import client_pro_streams, load_dataset, stream_client_data
from .microcluster import MicroClusterStore
from .online import LocalMemory, RecentPrototypes, posterior_mean
from .runtime import DATASET_FEATURES, configure_standard_streams, on_off, set_random_seed


configure_standard_streams()


def result_file(output_dir: Path, *parts: str) -> Path:
    """Return an output path and create parent directories."""
    path = output_dir.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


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
    engine="weighted",
    aggregation_interval=1000,
    bayes=False,
    metadata=None,
    threshold=0.6,
):
    """Run one federated stream pass and write step-level accuracy CSVs."""
    learner = AdaptivePrototypeLearner(config)
    aggregator = PrototypeAggregator(feature_count, max_clusters=global_max_clusters, config=config)
    global_store = MicroClusterStore(feature_count, max_clusters=global_max_clusters)
    clients = list(stream_data)
    max_steps = max(map(len, stream_data.values()))
    seen = np.zeros(len(clients), dtype=np.int64)
    hits = np.zeros_like(seen)
    recent_correct = [deque(maxlen=100) for _ in clients]
    recent_uncertainty = [deque(maxlen=100) for _ in clients]
    online = engine == "online"
    if online:
        memory = [LocalMemory(local_stores[key]) for key in clients]
        global_store = RecentPrototypes(global_max_clusters, feature_count)
    pending = deque(maxlen=global_max_clusters)
    scores = {}
    accuracy_rows = []
    predictions = hashlib.sha256()
    syncs = 0

    for step in range(1, max_steps + 1):
        for i, key in enumerate(clients):
            if step > len(stream_data[key]):
                continue
            sample = stream_data[key][step - 1]
            point = sample[:feature_count]
            acc = recent_accuracy(recent_correct[i])
            unc = mean_or_default(recent_uncertainty[i])
            scale = learner.radius_multiplier(acc, unc)
            if online:
                local = memory[i]
                k = learner.select_k(acc, unc, local.size)
                candidate, distance, uncertainty, neighbors = local.query(point, k)
                prediction, shared_index = global_store.predict(point, i, candidate, distance)
            else:
                local = local_stores[key]
                store = combine_stores(feature_count, local, global_store,
                                       max_clusters + global_max_clusters)
                k = learner.select_k(acc, unc, len(store))
                prediction, uncertainty = store.predict(point, k=k)

            # Freeze the prediction before exposing the current target.
            predictions.update(f"{step},{i},{prediction}\n".encode())
            label = int(sample[feature_count])
            correct = int(prediction == label)
            hits[i] += correct
            seen[i] += 1
            recent_correct[i].append(correct)
            recent_uncertainty[i].append(uncertainty)
            scores[key] = (hits[i] / seen[i], uncertainty)
            if online:
                if shared_index is not None and not correct:
                    global_store.rejected.add(shared_index)
                if local.learn(point, label, step, neighbors, distance, scale, threshold):
                    pending.append((i, point.copy(), label))
            else:
                local.learn(point, label, timestamp=step, radius_multiplier=scale)
                local.decay_reliability(current_time=step)

        if step % aggregation_interval == 0:
            syncs += 1
            if online:
                quality = posterior_mean(hits, seen) if bayes else None
                global_store.sync(pending, quality)
                pending.clear()
            else:
                global_store = aggregator.aggregate(local_stores, scores)

        if step % reporting_interval == 0 or step == max_steps:
            accuracy_rows.append([step, *np.round(100.0 * hits / seen, 6)])

    # Give every invocation its own artifact pair, including repeated seeds.
    stem = f"{dataset}_{client_count}_{max_clusters}_{run_type.lower()}_{engine}_{uuid4().hex}"
    path = result_file(output_dir, "fed", stem + ".csv")
    pd.DataFrame(accuracy_rows, columns=["step", *clients]).to_csv(path, index=False)
    summary = dict(metadata or {})
    summary.update(engine=engine, bayes=bayes, synchronizations=syncs,
                   evaluated=int(seen.sum()), correct=int(hits.sum()),
                   accuracy_pct=float(100 * hits.sum() / seen.sum()),
                   client_counts=seen.tolist(), client_correct=hits.tolist(),
                   prediction_sha256=predictions.hexdigest())
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(f"{summary['correct']}/{summary['evaluated']} ({summary['accuracy_pct']:.4f}%) {path}")
    if config.enable_component_tracking and accuracy_rows:
        mean_accuracy = summary["accuracy_pct"]
        config.record_component_metric(f"{config.component_mode}_performance", mean_accuracy)

    return global_store


def run(run_type: str, args):
    """Load data, initialize clients, and run the requested mode."""
    feature_count = DATASET_FEATURES.get(args.dataset, args.features)
    data = load_dataset(args.data_dir, args.dataset, feature_count)
    clients_data, _ = stream_client_data(data, num_clients=args.clients)
    stream_data, proto_data = client_pro_streams(clients_data, init_percent=args.percent_init)

    if any(not len(x) for x in proto_data.values()):
        raise ValueError("Each client needs warm-up data. Increase percent_init or reduce clients.")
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
    config.component_mode = args.component_mode
    config.prototype_quality_threshold = float(args.prototype_quality_threshold)

    if run_type != "AdaptiveStreamFL":
        apply_component_mode(config, "baseline")
        config.adaptive_mode = False
    elif config.component_mode != "full":
        apply_component_mode(config, config.component_mode)

    local_stores = initialize_client_stores(
        proto_data=proto_data,
        feature_count=feature_count,
        clusters_per_class=args.local_init,
        max_clusters=args.max_mc,
        decay_rate=args.decay_rate,
        seed=args.seed,
    )

    print(f"AdaptiveStreamFL {__version__} | {args.engine} | bayes={args.bayes}")
    print(f"dataset={args.dataset}, clients={args.clients}, mode={run_type}")
    print(f"adaptive_mode={on_off(config.adaptive_mode)}, dynamic_k={on_off(config.dynamic_k_adjustment)}")
    print(f"prototype_learning={on_off(config.enable_prototype_learning)}, uncertainty={on_off(config.enable_uncertainty_quantification)}")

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
        engine=args.engine,
        aggregation_interval=args.aggregation_interval,
        bayes=args.bayes,
        threshold=args.weight_const,
        metadata={
            "version": __version__,
            "parameters": {k: v for k, v in vars(args).items() if not k.endswith("_dir")},
            "matrix_sha256": hashlib.sha256(np.ascontiguousarray(data, dtype="<f8")).hexdigest(),
            "warmup": sum(map(len, proto_data.values())),
        },
    )


def main(argv=None) -> None:
    args = args_parser(argv)
    set_random_seed(args.seed)

    run(args.run_type, args)


if __name__ == "__main__":
    main()
