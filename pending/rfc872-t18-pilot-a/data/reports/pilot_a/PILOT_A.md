# Pilot a: B0 native vs B1 strict (RFC #872 task 18)

Protocol areal-dense-v0 0.1.0 (proposal); phase `pilot_a`. Every number comes from the run artefacts. The summary table and curves are in `REPORT.md` and `figures/`.

## Runs

| arm | run | launcher | status | steps | start-up s | final math500 | final aime2024 | final gsm8k |
|---|---|---|---|---|---:|---:|---:|---:|
| B0 | pilot_a-B0-s1 | prototype | completed | 300/300 | 280 | 0.723 | 0.234 | 0.940 |
| B1 | pilot_a-B1-s1 | prototype | completed | 300/300 | 285 | 0.825 | 0.270 | 0.950 |

## Time to target (sustained rule)

| benchmark | target | B0 steps / h / GPU-h | B1 steps / h / GPU-h | B1/B0 steps | B1/B0 time | B1/B0 GPU-h | B1/B0 tokens |
|---|---:|---|---|---:|---:|---:|---:|
| math500 | 0.663 | 30 / 0.33 / 2.7 | 30 / 0.45 / 3.6 | 1.00 | 1.34 | 1.34 | 0.93 |
| aime2024 | 0.192 | 120 / 1.49 / 11.9 | 110 / 1.81 / 14.5 | 0.92 | 1.22 | 1.22 | 0.82 |

## Step-time breakdown (steady state, seconds per update)

| phase | B0 | B1 | B1/B0 |
|---|---:|---:|---:|
| rollout | 25.47 | 40.02 | 1.57 |
| recompute_logp | 7.38 | 9.85 | 1.33 |
| compute_advantage | 1.32 | 1.27 | 0.96 |
| train_step | 19.99 | 26.39 | 1.32 |
| update_weights | 2.46 | 2.46 | 1.00 |
| clear_batches | 0.05 | 0.05 | 0.95 |
| other | 0.25 | 0.25 | 1.01 |
| step | 56.91 | 80.29 | 1.41 |

In async mode `rollout` is the wait for the next batch; generation overlaps training, so the phases do not add up to the rollout engine's busy time.

## Realized staleness (token-weighted)

| arm | lag0_fraction | lag1_fraction | lag2plus_fraction | mean_lag | max_lag |
|---|---:|---:|---:|---:|---:|
| B0 | 0.097 | 0.742 | 0.161 | 1.068 | 3.000 |
| B1 | 0.104 | 0.740 | 0.156 | 1.070 | 4.000 |

Confound flag (lag0 differs from B0 by > 0.1): none

## Same-version consistency

| arm | expect | verdict | same-version tokens | mismatching | rate | stale mismatch rate |
|---|---|---|---:|---:|---:|---:|
| B0 | observe | OBSERVED | 15543819 | 10400352 | 0.6691 | 0.6782 |
| B1 | strict | PASS | 16770192 | 0 | 0.0000 | 0.6818 |

## Matched controls

- B0: reference run (no check)
- B1 preflight: matched against {'arm': 'B0', 'run': 'pilot_a-B0-s1', 'source': 'run'}; allowed revision differences: ['revisions.rl_kernel.git.commit', 'revisions.rl_kernel.git.describe', 'revisions.rl_kernel.git.tree', 'revisions.rl_kernel.tree_id']
- B1 after_run: matched against {'arm': 'B0', 'run': 'pilot_a-B0-s1'}; allowed revision differences: ['revisions.rl_kernel.git.commit', 'revisions.rl_kernel.git.describe', 'revisions.rl_kernel.git.tree', 'revisions.rl_kernel.tree_id']

## Ratio decomposition (task 13)

| arm | numeric | policy lag | status |
|---|---:|---:|---|
| B0 | n/a | n/a | pending task 13 |
| B1 | n/a | n/a | pending task 13 |

## Pilot decision row (partial: B1 only)

| arm | final diff vs B0 | within margin | steps ratio | time ratio | GPU-h ratio | step time vs native | break-even step saving | provisional |
|---|---:|---|---:|---:|---:|---:|---:|---|
| B1 | 0.102 (margin 0.020) | yes | 1.00 | 1.34 | 1.34 | 1.41 | 0.291 | no_gain |

Thresholds: faster in time if time ratio <= 0.95, fewer steps if steps ratio <= 0.9. Censored: none. Not final: pilot b (task 19): B2 with relaxed-dense-v0, then the decision table.
