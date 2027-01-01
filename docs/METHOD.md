# AdaptiveStreamFL window experiments

Independent reconstruction of [Xiong et al.](https://doi.org/10.1016/j.eswa.2025.129882), Sections 3 and 4.3. The authors' original run configuration and code have not been verified. This implementation has **not reproduced Table 3**.

## Run locally

Install requirements.txt in a fresh environment. Start with the offline digits example.

```bash
python -m adaptivestreamfl.paper --out results/digits-window
python -m adaptivestreamfl.paper --dataset demo --clients 3 --grouping class --out results/demo-window
```

Use a fresh directory for each invocation. Inspect summary.json for per-client-count accuracy means and two-sided Student t intervals over seeds. A single run has no interval. Each count/seed folder has metrics.json with the input digest, parameters, versions and fallback counts, and rounds.csv with the diagnostics. Round zero is warm-up. Weights are for the **next** round. A zero retained count means the quality filter accepted nothing and no model was carried. Check fallback_rows before interpreting scores.

## Mapping and implementation decisions

* Algorithm 1. Round-robin shards, a 100-row warm-up per client, then synchronous chunks of 100 with a partial final round. The paper specifies a monitoring window of 100. Using it also as the chunk and warm-up size is a reconstruction choice. Standardization pools initial feature statistics only. The class vocabulary is known in advance. Score an entire round before updating any client. The simulation uses one process. Optional --peers N routes predictions through the N highest-weight eligible clients from the preceding round. This is a routing heuristic. A specific topology optimizer could not be verified.
* Algorithm 2. Use the published three K candidate sets within [1,50]. Estimate normalized feature entropy by averaging ten-bin marginal entropies. Track entropy and trend of up to 100 past round accuracies. Estimate candidate performance by forward 80/20 nearest-neighbor validation on revealed observations. Eq. 6 uses coefficients 1, 0.1, 0.1 and a configurable penalty of 0.1 times K/50. Entropy thresholds default to 0.3 and 0.7. The entropy offset and trend are constant across candidates. Performance entropy is diagnostic only.
* Algorithm 3. Use scales 1, 2, 4, 8 with floor division, at least one cluster and at most the distinct point count. Use five K-means starts. Compute mean squared distance, nearest-center separation (zero for a lone center), and exponential stability with unit decay over up to ten past quality values matched by nearest center at the same scale. Weight the three terms equally. Require quality strictly above 0.8. Eq. 11 uses the maximum distance plus 0.1 times prior uncertainty. The alternative two_sigma rule interprets Section 4.3 as twice the RMS distance plus the same correction. Class grouping fits K-means separately by label. Optional memory carries one previous accepted prototype per missing majority class until replaced. These variants are exploratory.
* Predict with Gaussian distance kernels and quality-weighted class histograms smoothed by 0.001. Estimate local uncertainty by mean one minus maximum probability. Compute the true-label likelihood product in log space before training. Combine it with mean retained quality, the published tanh certainty and the mean mass of a unit-initialized Dirichlet prior. Increment concentrations by normalized weights each round. This fractional update is a modelling choice. Aggregate aligned class probabilities rather than unmatched centers. The reported lower/upper diagnostics summarize clipped 1.96-SD cross-client dispersion for the winning class, not calibrated posterior intervals for model parameters. Without eligible models, use the client's previous-window label frequencies. No claim of differential privacy is made.

## Occupancy check

Use [UCI Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection). The check used [this fixed public mirror](https://github.com/galib96/occupancy-detection-uci-data/tree/ea14728b643443bd1ef5dca529343804bddb6dab/DATASET). Concatenate chronologically, ignoring the original train/test roles for this online diagnostic. No source data is redistributed.

```bash
python -m adaptivestreamfl.prepare --occupancy datatest.txt datatraining.txt datatest2.txt --output dataset/occupancy.npy
python -m adaptivestreamfl.paper --dataset occupancy --clients 10 20 30 --radius_rule two_sigma --out results/window
python -m adaptivestreamfl.paper --dataset occupancy --clients 10 20 30 --radius_rule two_sigma --grouping class --out results/class
python -m adaptivestreamfl.paper --dataset occupancy --clients 10 20 30 --radius_rule two_sigma --grouping class --memory --out results/memory
```

Input digest 573b1ce6084a9498bf45b270b5f1436324f42df02fc6bb5d54cf60af5f50ab84. Seeds 42, 43, 44 were chosen here. See [all 27 runs](occupancy.csv). Percentages are means over runs within each configuration.

| Clients | Evaluated | Window | Class | Class + memory | Published Table 3 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 19560 | 73.17 | 85.83 | 87.09 | 98.96 |
| 20 | 18560 | 72.71 | 81.28 | 69.73 | 98.92 |
| 30 | 17560 | 77.51 | 76.00 | 69.54 | 98.84 |

In the window variant 11,000 of 19,560 evaluations at ten clients relied on fallback. Memory eliminated fallback here but reduced accuracy at 20 and 30 clients. Further work requires checking the precise prediction rule, timing of feedback, data ordering, scales, client weights and original settings. The other four paper datasets and external baselines have not been evaluated.
