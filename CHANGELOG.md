# Changelog

## 1.1.0

- Change the default CLI to online prototype selection. The optional Bayesian
  distance adjustment is experimental and disabled by default.
- Include every post-warm-up sample and every client's tail. Decouple reporting
  from synchronization. Avoid repeated decay of the same time interval.
- Keep the wrapper and the weighted engine. Select `--engine weighted` and
  set `--aggregation_interval` to the old reporting interval for a similar
  schedule. For exact earlier code use commit `03f4007`.
- Use separate CSV and JSON files per invocation. Downstream scripts should
  discover the new file names or set a fresh output directory.
- Add Occupancy conversion, paired benchmarks and feedback regression tests.
  No data, original experiment archives or unpublished training logs are included.

For changes to evaluation semantics, record the sample counts, data order,
seed, aggregation interval and prediction digest. Keep old benchmark records
available through Git history. Changes to benchmark numbers should include
a command to regenerate them and a description of any protocol change.
