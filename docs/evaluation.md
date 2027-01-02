# Evaluation protocol

## Data and environment

Use the UCI Occupancy Detection ZIP. The converter reads datatest.txt, datatest2.txt,
then datatraining.txt and retains Temperature, Humidity, Light, CO2, HumidityRatio
and Occupancy. It applies no scaling. This ordering reproduces the prepared matrix
used in development, not the provider's train/test split or time order.
The matrix contains 20,560 rows. Its row-major little-endian float64 SHA-256 is
`503ef037d4ae95b10184ba6caa7f603b75d9dc7b5de150a334666ceecd6445cf`.

Recorded on CPU with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3
and scikit-learn 1.8.0. The benchmark script requests one BLAS and OpenMP thread.
Use an empty output path. Predictions can vary with the numerical environment.

## Stream and feedback

1. Assign row i to client i modulo C, starting at zero. Initialize each client
   from the first floor(0.1 times its row count) rows. Use up to 50 KMeans
   centers per class and seed plus zero-based client index.
2. Each active client scores its next point against the nearest local prototype
   and the nearest eligible shared one. Local wins a tie. The adaptive neighborhood
   controls reliability feedback and uncertainty. Its first member supplies the
   local prediction. Uncertainty is nearest distance divided by one plus mean
   neighborhood distance. Recent feedback controls neighborhood size and radius.
3. After prediction, reveal the label. Reward matching local neighbors and
   penalize mismatches. Remove weak prototypes, keeping at least one. Update
   the nearest matching winner within its scaled radius or accept its second
   point if it was a singleton. Otherwise create a prototype. Evict the weakest,
   breaking ties by age, at the local cap of 200.
4. At synchronization, invalidate shared winners that misclassified points.
   Publish newly created singleton prototypes to a bounded FIFO cache of 1,000
   entries. A client never uses its own shared copy. With long intervals only
   the newest 1,000 pending entries survive. All communication is simulated.
5. Score every post-initialization record, including partial final rounds.
   Reports do not alter the shared cache. The prediction digest covers UTF-8
   lines of round, zero-based client index and predicted integer label, separated
   by commas with LF endings. Rounds start at one.

## Optional Bayesian adjustment

With `--bayes`, the server models each client's prediction success as Bernoulli
with a Beta(1,1) prior. At each synchronization it estimates
q = (correct + 1) / (evaluated + 2) using feedback already received.
On subsequent rounds a client i compares local distance against each shared
distance from j multiplied by q_i / q_j. This heuristic assumes a client's
past predictive performance is informative about its shared prototypes.
The posterior mean is a reliability estimate, not a calibrated causal effect.
It uses cumulative counts and may adapt slowly under drift.

The paired runs differ only by this switch. For 10 clients it adds 4, 4 and 5
correct predictions respectively. For 20 it adds none. For 30 it loses one
in each run. At 20 and 30 clients the seeds give identical prediction digests
within each setting, so they do not supply independent evidence of stability.
This dataset was used during development. No significance or generalization
claim is made. These measurements cannot establish the contribution of the
mechanism described in the paper. Earlier scores used different sample coverage,
update rules and synchronization schedules. Do not attribute cross-version
differences to Bayesian weighting.
