# Pilot a: B0 native vs B1 strict (RFC #872 task 18)

Protocol areal-dense-v0 0.1.0 (proposal); phase `pilot_a`. Every number comes from the run artefacts. The summary table and curves are in `REPORT.md` and `figures/`.

## Runs

| arm | run | launcher | status | steps | start-up s | final math500 | final aime2024 | final gsm8k |
|---|---|---|---|---|---:|---:|---:|---:|
| B0 | pilot_a-B0-s3 | prototype | completed | 300/300 | 385 | 0.655 | 0.253 | 0.935 |
| B1 | pilot_a-B1-s3 | prototype | completed | 300/300 | 289 | 0.801 | 0.248 | 0.940 |

## Time to target (sustained rule)

| benchmark | target | B0 steps / h / GPU-h | B1 steps / h / GPU-h | B1/B0 steps | B1/B0 time | B1/B0 GPU-h | B1/B0 tokens |
|---|---:|---|---|---:|---:|---:|---:|
| math500 | 0.608 | 30 / 0.34 / 2.7 | 30 / 0.45 / 3.6 | 1.00 | 1.30 | 1.30 | 0.98 |
| aime2024 | 0.207 | 100 / 1.15 / 9.2 | 170 / 2.83 / 22.6 | 1.70 | 2.46 | 2.46 | 1.88 |

## Step-time breakdown (steady state, seconds per update)

| phase | B0 | B1 | B1/B0 |
|---|---:|---:|---:|
| rollout | 29.40 | 30.85 | 1.05 |
| recompute_logp | 8.09 | 7.66 | 0.95 |
| compute_advantage | 1.36 | 1.20 | 0.88 |
| train_step | 22.01 | 20.38 | 0.93 |
| update_weights | 2.50 | 2.27 | 0.91 |
| clear_batches | 0.05 | 0.05 | 1.06 |
| other | 0.25 | 0.22 | 0.87 |
| step | 63.67 | 62.64 | 0.98 |

In async mode `rollout` is the wait for the next batch; generation overlaps training, so the phases do not add up to the rollout engine's busy time.

## Realized staleness (token-weighted)

| arm | lag0_fraction | lag1_fraction | lag2plus_fraction | mean_lag | max_lag |
|---|---:|---:|---:|---:|---:|
| B0 | 0.098 | 0.762 | 0.141 | 1.048 | 3.000 |
| B1 | 0.106 | 0.682 | 0.211 | 1.138 | 5.000 |

Confound flag (lag0 differs from B0 by > 0.1): none

## Same-version consistency

| arm | expect | verdict | same-version tokens | mismatching | rate | stale mismatch rate |
|---|---|---|---:|---:|---:|---:|
| B0 | observe | OBSERVED | 17352509 | 11474827 | 0.6613 | 0.6686 |
| B1 | strict | PASS | 12845341 | 0 | 0.0000 | 0.6180 |

## Matched controls

- B0: reference run (no check)
- B1 preflight: matched against {'arm': 'B0', 'run': 'pilot_a-B0-s3', 'source': 'run'}; allowed revision differences: ['revisions.rl_kernel.git.commit', 'revisions.rl_kernel.git.describe', 'revisions.rl_kernel.git.tree', 'revisions.rl_kernel.tree_id']
- B1 after_run: matched against {'arm': 'B0', 'run': 'pilot_a-B0-s3'}; allowed revision differences: ['revisions.rl_kernel.git.commit', 'revisions.rl_kernel.git.describe', 'revisions.rl_kernel.git.tree', 'revisions.rl_kernel.tree_id']

## Ratio decomposition (task 13)

| arm | numeric | policy lag | status |
|---|---:|---:|---|
| B0 | n/a | n/a | pending task 13 |
| B1 | n/a | n/a | pending task 13 |

## Pilot decision row (partial: B1 only)

| arm | final diff vs B0 | within margin | steps ratio | time ratio | GPU-h ratio | step time vs native | break-even step saving | provisional |
|---|---:|---|---:|---:|---:|---:|---:|---|
| B1 | 0.146 (margin 0.020) | yes | 1.00 | 1.30 | 1.30 | 0.98 | -0.016 | no_gain |

Thresholds: faster in time if time ratio <= 0.95, fewer steps if steps ratio <= 0.9. Censored: none. Not final: pilot b (task 19): B2 with relaxed-dense-v0, then the decision table.
