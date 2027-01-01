# Incremental stream evaluation protocol

For the separate window reconstruction see [Method](METHOD.md).

Run from a checkout with the dependencies installed. All commands below use the CPU. The two built-in datasets need no network access. Choose a new directory for each comparison. On machines with many cores, set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 before starting Python to reduce small-batch overhead.

## What this measures

1. Preserve row order within each round-robin client. Reserve the first floor(percent_init × client size) labelled observations for per-class K-means. Every client needs at least one initial and one evaluation row.
2. Predict each remaining observation using the current local store and the last global snapshot. Score before learning its true label. A round consumes one observation from every client that still has data.
3. Refresh the shared prototype store after each reporting interval and at the final round. The interval therefore changes the learning protocol. Shorter clients retain their final score and store.
4. CSV values are cumulative percentages per client. JSON accuracy is total correct divided by total evaluated, in percent. Each JSON report includes a SHA-256 digest of the raw numeric array in C-order little-endian float64, its dimensions, requested flags, active switches, seed and runtime versions. The model uses contiguous class IDs. Distance uncertainty is a heuristic, not a calibrated probability.

The runner simulates clients in one process. It assumes immediate label feedback. It does not provide a production network or privacy guarantee. Single runs retain the historical filename convention and can overwrite earlier reports with the same name. Use separate output directories or the comparison command.

## Paired example

```bash
python -m adaptivestreamfl.compare --out results/drift --seeds 42 43 44 --clients 3 --local_init 2 --max_mc 20 --global_mc 40 --reporting_interval 25
```

For each seed the demo uses 601 independent two-dimensional normal samples with a rotating linear decision boundary (0 to π). It initializes on 60 and evaluates 541. The seed controls both generation and K-means. Each preset sees the same input and initialization for a given seed. Inspect runs.csv for individual results and summary.csv for means and sample standard deviations (undefined for one seed).

| Preset | Adaptive K | Adaptive radius | Distance feedback and weighted aggregation | Mean accuracy (%) | SD |
| --- | --- | --- | --- | ---: | ---: |
| baseline | off | off | off | 75.724 | 1.311 |
| k_only | on | off | off | 72.027 | 3.370 |
| prototype_only | off | on | off | 75.231 | 0.924 |
| full | on | on | on | 72.520 | 1.494 |

The baseline uses K=1 and uniform client weights. The FedStream switch selects this internal comparison mode. All presets retain per-prototype reliability. Explicit presets override individual component flags. Disabling adaptive mode selects baseline behavior. Historical hidden CLI options remain accepted for compatibility and do not imply additional algorithms.

## Real-data sanity check

```bash
python -m adaptivestreamfl --dataset digits64 --clients 3 --local_init 2 --max_mc 50 --global_mc 100 --reporting_interval 25 --output_dir results/digits --run_type FedStream
python -m adaptivestreamfl --dataset digits64 --clients 3 --local_init 2 --max_mc 50 --global_mc 100 --reporting_interval 25 --output_dir results/digits --run_type AdaptiveStreamFL
```

Using scikit-learn load_digits in supplied order, seed 42, 177 initial rows and 1,620 evaluated rows, the internal baseline scored 1,562 correct and the adaptive mode scored 1,474. This is a static dataset streamed in order. Both checks used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0. Results can vary with numerical libraries. Neither check establishes an advantage over the baseline or reproduces a table in the paper.

## Scope and comparability

The incremental runner selects K by recent accuracy and distance thresholds, adjusts a single store's acceptance radius per client and aggregates through a central store. The paper describes entropy-guided selection, multi-scale prototypes, Bayesian inference and dynamic topology. Mapping these to the original equations, preprocessing, hyperparameters, random seeds and evaluation protocol requires the authors' experiment materials. Keep these results separate from published benchmarks.

The previous code skipped the first post-initialization record, truncated longer streams, repeatedly applied elapsed decay, and used uncertainty weights in baseline mode. Comparisons across revisions require rerunning every mode. Record the Git revision alongside each experiment.
