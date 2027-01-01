"""Window-based reconstruction of Algorithms 1–3. See docs/METHOD.md for choices."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from .core import input_array, provenance
from .data import stream_client_data
from .runtime import DATASET_FEATURES


def entropy(counts):
    """Shannon entropy in nats, with zero bins omitted."""
    positive = np.asarray(counts, dtype=float)
    positive = positive[positive > 0]
    if not len(positive):
        return 0.0
    p = positive / positive.sum()
    return float(-p @ np.log(p))


def candidates(h, low=0.3, high=0.7):
    if h > high:
        return (1, 3, 5)
    if h < low:
        return (5, 7, 9, 11)
    return (3, 5, 7)


def choose_k(x, y, history, low, high, penalty):
    """Score K by forward validation within the already revealed window."""
    n = len(x)
    bins = min(10, n)
    h = np.mean([entropy(np.histogram(col, bins=bins)[0]) for col in x.T]) / np.log(max(2, bins))
    hp = entropy(np.histogram(history, bins=10, range=(0, 1))[0])
    trend = (history[-1] - history[0]) / len(history) if history else 0.0
    cut = max(1, 4 * n // 5)
    distances = np.linalg.norm(x[cut:, None, :] - x[None, :cut, :], axis=2)
    order = np.argsort(distances, axis=1, kind="stable")
    scores = {}
    for k in candidates(h, low, high):
        neighbors = y[order[:, :k]]
        hits = [np.bincount(row).argmax() == target for row, target in zip(neighbors, y[cut:])]
        performance = np.mean(hits) if hits else 0.0
        scores[k] = performance + 0.1 * (1 - h) + 0.1 * trend - penalty * k / 50
    return max(scores, key=scores.get), float(h), hp, trend


@dataclass
class Prototype:
    center: np.ndarray
    radius: float
    quality: float
    probabilities: np.ndarray
    scale: int
    history: tuple


def fit_scales(x, y, classes, k, previous, uncertainty, seed, threshold, radius_rule, grouping="window"):
    """Create prototypes from labelled past observations only (Eqs. 7–11)."""
    retained = []
    partitions = [np.arange(len(x))]
    if grouping == "class":
        partitions = [np.flatnonzero(y == label) for label in np.unique(y)]
    for scale in (1, 2, 4, 8):
        groups = []
        for indices in partitions:
            count = min(len(np.unique(x[indices], axis=0)), max(1, k // scale))
            if count == 1:
                groups.append(indices)
            else:
                assignments = KMeans(n_clusters=count, n_init=5, random_state=seed).fit_predict(x[indices])
                groups.extend(indices[assignments == group] for group in np.unique(assignments))
        centers = np.array([x[group].mean(axis=0) for group in groups])
        parents = [p for p in previous if p.scale == scale]
        for i, group in enumerate(groups):
            center = centers[i]
            distances = np.linalg.norm(x[group] - center, axis=1)
            compactness = np.mean(distances ** 2)
            others = np.delete(centers, i, axis=0)
            separation = np.min(np.linalg.norm(others - center, axis=1)) if len(others) else 0.0
            matches = [p for p in parents if grouping == "window" or p.probabilities.argmax() == y[group[0]]]
            past = min(matches, key=lambda p: np.linalg.norm(p.center - center)).history if matches else ()
            stability = np.exp(-np.var(past)) if past else 1.0
            quality = float((1 / (1 + compactness) + separation + stability) / 3)
            if quality <= threshold:
                continue
            extent = distances.max() if radius_rule == "max" else 2 * np.sqrt(compactness)
            radius = float(extent + 0.1 * uncertainty)
            hist = np.bincount(y[group], minlength=classes).astype(float) + 1e-3
            retained.append(Prototype(center, radius, quality, hist / hist.sum(),
                                      scale, (*past[-9:], quality)))
    return retained


def carry_missing(previous, fresh):
    """Keep one last accepted prototype per missing class, outside the quality gate."""
    covered = {p.probabilities.argmax() for p in fresh}
    kept = []
    for p in sorted(previous, key=lambda p: -p.quality):
        label = p.probabilities.argmax()
        if label not in covered:
            kept.append(p)
            covered.add(label)
    return fresh + kept


def probabilities(model, x):
    """Mix labelled prototypes using radius-scaled distances in log space."""
    if not model:
        raise ValueError("A retained model is required")
    centers = np.array([p.center for p in model])
    radii = np.maximum([p.radius for p in model], 1e-6)
    distances = np.linalg.norm(x[:, None, :] - centers[None, :, :], axis=2)
    scores = np.log([p.quality for p in model]) - 0.5 * (distances / radii) ** 2
    mass = np.exp(scores - scores.max(axis=1, keepdims=True))
    return (mass / mass.sum(axis=1, keepdims=True)) @ np.array([p.probabilities for p in model])


def posterior_weights(alpha, log_likelihood, quality, uncertainty):
    """Eqs. 12–14, using the mean of a Dirichlet prior as client prior mass."""
    alpha = np.asarray(alpha, dtype=float)
    certainty = np.tanh(2 * (1 - np.clip(uncertainty, 0, 1)))
    factors = certainty * np.asarray(quality)
    scores = np.full(len(alpha), -np.inf)
    mask = factors > 0
    scores[mask] = np.log(alpha[mask] / alpha.sum()) + np.log(factors[mask]) + np.asarray(log_likelihood)[mask]
    if not np.isfinite(scores).any():
        return alpha / alpha.sum()
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()


def aggregate(votes, weights):
    """Aggregate aligned class probabilities and report weighted dispersion."""
    mean = np.tensordot(weights, votes, axes=1)
    sd = np.sqrt(np.tensordot(weights, (votes - mean) ** 2, axes=1))
    return mean, np.clip(mean - 1.96 * sd, 0, 1), np.clip(mean + 1.96 * sd, 0, 1)


def evaluate(data, args, folder):
    """Predict a complete round before any of its labels can affect a model."""
    shards, names = stream_client_data(data, args.clients)
    w = args.window
    if min(map(len, shards.values())) <= w:
        raise ValueError("Every client needs a full warm-up window and at least one test row")
    # The class vocabulary is assumed known. Feature statistics use the initial prefix only.
    labels = np.unique(data[:, -1])
    prefix = data[:w * len(names), :-1]
    mu, std = prefix.mean(axis=0), prefix.std(axis=0)
    std[std == 0] = 1
    x = [(shards[n][:, :-1] - mu) / std for n in names]
    y = [np.searchsorted(labels, shards[n][:, -1]) for n in names]
    models = [[] for _ in names]
    histories = [[] for _ in names]
    alpha = np.ones(len(names))
    weights = alpha / alpha.sum()
    uncertainty = np.zeros(len(names))
    correct = total = fallback = 0
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "rounds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["round", "client", "k", "entropy", "performance_entropy", "trend",
                         "retained", "carried", "quality", "uncertainty", "next_weight", "evaluated",
                         "correct", "mean_lower", "mean_upper"])
        for t, start in enumerate(range(0, max(map(len, x)), w)):
            likelihood = np.zeros(len(names))
            diagnostics = {}
            quality = np.zeros(len(names))
            # The previous round determines the active communication links.
            active = [i for i, model in enumerate(models) if model and weights[i] > 0]
            if args.peers:
                active = sorted(active, key=lambda i: -weights[i])[:args.peers]
            if active:
                mix = weights[active] / weights[active].sum()
            for i in range(len(names)):
                chunk = x[i][start:start + w]
                if not len(chunk):
                    continue
                count = hits = 0
                lower = upper = ""
                if t:
                    local = probabilities(models[i], chunk) if models[i] else None
                    if active:
                        votes = np.array([probabilities(models[j], chunk) for j in active])
                        pred, lo, hi = aggregate(votes, mix)
                    else:
                        fallback += len(chunk)
                        # Fall back to the client's previous-window class frequencies.
                        prior = np.bincount(y[i][start-w:start], minlength=len(labels)) + 1e-3
                        pred = np.tile(prior / prior.sum(), (len(chunk), 1))
                        lo = hi = pred
                    winner = pred.argmax(axis=1)
                    rows = np.arange(len(chunk))
                    lower, upper = lo[rows, winner].mean(), hi[rows, winner].mean()
                    target = y[i][start:start + w]
                    local = pred if local is None else local
                    uncertainty[i] = 1 - local.max(axis=1).mean()
                    likelihood[i] = np.log(np.maximum(local[rows, target], 1e-300)).sum()
                    count = len(chunk)
                    hits = int(np.sum(winner == target))
                    histories[i].append(hits / count)
                    histories[i] = histories[i][-100:]
                    correct += hits
                    total += count
                diagnostics[i] = (count, hits, lower, upper)

            # No within-round client can observe another client's newly updated model.
            details = {}
            for i in diagnostics:
                end = min(start + w, len(x[i]))
                xx, yy = x[i][end-w:end], y[i][end-w:end]
                k, h, hp, trend = choose_k(xx, yy, histories[i], args.low, args.high, args.penalty)
                fresh = fit_scales(xx, yy, len(labels), k, models[i], uncertainty[i],
                                       args.seed, args.threshold, args.radius_rule, args.grouping)
                models[i] = carry_missing(models[i], fresh) if args.memory else fresh
                if models[i]:
                    quality[i] = np.mean([p.quality for p in models[i]])
                details[i] = (k, h, hp, trend, len(models[i]), len(models[i]) - len(fresh), quality[i], uncertainty[i])
            weights = posterior_weights(alpha, likelihood, quality, uncertainty)
            alpha += weights
            for i in diagnostics:
                writer.writerow([t, names[i], *details[i], weights[i], *diagnostics[i]])
    if total + w * len(names) != len(data):
        raise RuntimeError("Incomplete evaluation")
    return {"fallback_rows": fallback, "initialized": w * len(names), "evaluated": total, "correct": correct,
            "accuracy_pct": 100 * correct / total}


def main(argv=None):
    from scipy.stats import t as student_t

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*DATASET_FEATURES, "demo", "digits64", "poker"], default="digits64")
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--features", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clients", nargs="+", type=int, default=[10])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--low", type=float, default=0.3)
    parser.add_argument("--high", type=float, default=0.7)
    parser.add_argument("--penalty", type=float, default=0.1)
    parser.add_argument("--peers", type=int, default=0, help="Top weighted clients, 0 for all eligible")
    parser.add_argument("--memory", action="store_true", help="Carry a prior prototype for missing classes")
    parser.add_argument("--grouping", choices=["window", "class"], default="window")
    parser.add_argument("--radius_rule", choices=["max", "two_sigma"], default="max")
    args = parser.parse_args(argv)
    if not (0 <= args.low < args.high <= 1 and args.window >= 2 and args.peers >= 0
            and 0 <= args.threshold < np.inf and 0 <= args.penalty < np.inf):
        parser.error("Invalid thresholds, penalty, peer count or window")
    if (min(args.clients) < 1 or min(args.seeds) < 0 or max(args.seeds) >= 2**32
            or any(len(set(values)) != len(values) for values in (args.clients, args.seeds))):
        parser.error("Use distinct positive client counts and distinct uint32 seeds")
    if args.out.exists():
        parser.error("Choose a new output directory")
    summaries = []
    with threadpool_limits(limits=1):
        for count in args.clients:
            scores = []
            for seed in args.seeds:
                run = argparse.Namespace(**vars(args))
                run.seed, run.clients = seed, count
                data = input_array(run)
                folder = args.out / str(count) / str(seed)
                result = evaluate(data, run, folder)
                scores.append(result["accuracy_pct"])
                report = {**provenance(data, run), **result}
                (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                                      encoding="utf-8")
                print(count, seed, result)
            n = len(scores)
            mean = float(np.mean(scores))
            interval = None
            if n > 1:
                half = float(student_t.ppf(0.975, n - 1) * np.std(scores, ddof=1) / np.sqrt(n))
                interval = [mean - half, mean + half]
            summaries.append({"clients": count, "runs": n, "mean_pct": mean, "ci95_pct": interval})
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
