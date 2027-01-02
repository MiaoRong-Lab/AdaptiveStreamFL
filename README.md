# AdaptiveStreamFL

Online classification for federated data streams. Each client predicts before learning from the current label. Run the same stream with and without experimental Bayesian weighting.

**Related publication**

> Xiong, T.; Zhang, C.; Rong, M.; Gong, D. W.; Yang, S. X.  
> **AdaptiveStreamFL: A Bayesian-enhanced multi-scale federated learning framework for dynamic data streams with uncertainty quantification.**  
> *Expert Systems with Applications*, 299, 129882, 2026.  
> DOI: [10.1016/j.eswa.2025.129882](https://doi.org/10.1016/j.eswa.2025.129882)

## What this repository runs

The maintained implementation uses bounded local prototype memories and a shared
cache in a single-process simulator. It supports adaptive neighborhoods, feedback
on prototype reliability and an optional Beta-Bernoulli adjustment. The latter
is a new experiment. This code does not reconstruct the exact training scripts,
multi-scale hierarchy or numerical results of the publication.

## Quick start

With Python 3.12 and a virtual environment, install dependencies and run the
synthetic tests. No dataset download is needed for the tests.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

Download the [UCI Occupancy Detection archive](https://archive.ics.uci.edu/dataset/357/occupancy+detection).
From the repository root, point the converter at your local ZIP. It refuses to
overwrite existing data.

```bash
python scripts/prepare_occupancy.py occupancy+detection.zip
python -m adaptivestreamfl --dataset occupancy --clients 10 --seed 42
python -m adaptivestreamfl --dataset occupancy --clients 10 --seed 42 --bayes
```

Each run saves a per-client CSV and a JSON summary under `results/fed/`.
Use `accuracy_pct` in the JSON for the total number correct divided by the
number evaluated, including uneven tails. The JSON includes counts, settings,
and SHA-256 fingerprints of the matrix and prediction sequence.

## Occupancy benchmark

Mean accuracy over seeds 0, 1 and 42. All rows after client warm-up are scored.
These are development checks for this version. The data order was chosen for
compatibility with an existing experiment and is not chronological.

| Clients | Scored | Default | With --bayes |
| ---: | ---: | ---: | ---: |
| 10 | 18,510 | 98.302% | 98.325% |
| 20 | 18,520 | 97.824% | 97.824% |
| 30 | 18,520 | 97.565% | 97.559% |

The adjustment showed no consistent gain and is off by default. See the
[protocol](docs/evaluation.md) and [18 run records](docs/occupancy.csv).
Run all pairs with `python scripts/benchmark.py --output results-check.csv`.

## Choosing a mode

- `--engine online` is the new default. Synchronization occurs after every round.
- `--engine weighted` retains the earlier weighted vote with corrected accounting.
  `--run_type FedStream` selects the package's weighted baseline with adaptive
  controls disabled. Both default to synchronization every 1,000 rounds.
- `--aggregation_interval` sets synchronization independently of
  `--reporting_interval`, which controls CSV frequency only.
- `python AdaptiveStreamFL.py` accepts the same arguments. For older experiments
  see the [migration notes](CHANGELOG.md) and [dataset guide](dataset/README.md).

The simulator can share individual labeled points as new prototypes. It offers
no privacy guarantee. Use only data suitable for this simulation.

This project uses the MIT license. See [third-party notices](THIRD_PARTY_NOTICES.md)
for the FedStream attribution and implementation scope.

## Citation

If you use this repository, please cite:

```bibtex
@article{xiong2026adaptivestreamfl,
  title = {AdaptiveStreamFL: A Bayesian-enhanced multi-scale federated learning framework for dynamic data streams with uncertainty quantification},
  author = {Xiong, Tai and Zhang, Chi and Rong, Miao and Gong, Dunwei and Yang, Shengxiang},
  journal = {Expert Systems with Applications},
  volume = {299},
  pages = {129882},
  year = {2026},
  doi = {10.1016/j.eswa.2025.129882}
}
```

Because this work is related to and compares with FedStream, cite the original
FedStream paper when you discuss that baseline or the relationship:

```bibtex
@article{mawuli2023fedstream,
  title = {FedStream: Prototype-Based Federated Learning on Distributed Concept-Drifting Data Streams},
  author = {Mawuli, Cobbinah B. and Che, Liwei and Kumar, Jay and Din, Salah Ud and Qin, Zhili and Yang, Qinli and Shao, Junming},
  journal = {IEEE Transactions on Systems, Man, and Cybernetics: Systems},
  volume = {53},
  number = {11},
  pages = {7112--7124},
  year = {2023},
  doi = {10.1109/TSMC.2023.3293462}
}
```
