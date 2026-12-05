# Pilot a: B0 native vs B1 strict (RFC #872 task 18)

Protocol areal-dense-v0-smoke 0.1.0 (proposal); phase `pilot_a`. Every number comes from the run artefacts. The summary table and curves are in `REPORT.md` and `figures/`.

**Problems:**

- S0-smoke-B0: deviates from the protocol (smoke or calibration)
- S1-smoke-B1: deviates from the protocol (smoke or calibration)

## Runs

| arm | run | launcher | status | steps | start-up s | final math500 | final aime2024 | final gsm8k |
|---|---|---|---|---|---:|---:|---:|---:|
| B0 | S0-smoke-B0 | prototype | completed | 3/3 | 296 | 0.483 | 0.011 | 0.723 |
| B1 | S1-smoke-B1 | prototype | completed | 3/3 | 296 | 0.487 | 0.000 | 0.716 |

## Time to target (sustained rule)

| benchmark | target | B0 steps / h / GPU-h | B1 steps / h / GPU-h | B1/B0 steps | B1/B0 time | B1/B0 GPU-h | B1/B0 tokens |
|---|---:|---|---|---:|---:|---:|---:|
| math500 | n/a | censored | censored | n/a | n/a | n/a | n/a |
| aime2024 | n/a | censored | censored | n/a | n/a | n/a | n/a |

## Step-time breakdown (steady state, seconds per update)

| phase | B0 | B1 | B1/B0 |
|---|---:|---:|---:|
| rollout | 1.15 | 2.31 | 2.01 |
| recompute_logp | 0.98 | 1.12 | 1.14 |
| compute_advantage | 0.36 | 0.36 | 0.98 |
| train_step | 2.46 | 2.88 | 1.17 |
| update_weights | 1.96 | 1.97 | 1.01 |
| clear_batches | 0.23 | 0.14 | 0.60 |
| other | 0.16 | 0.19 | 1.16 |
| step | 7.30 | 8.96 | 1.23 |

In async mode `rollout` is the wait for the next batch; generation overlaps training, so the phases do not add up to the rollout engine's busy time.

## Realized staleness (token-weighted)

| arm | lag0_fraction | lag1_fraction | lag2plus_fraction | mean_lag | max_lag |
|---|---:|---:|---:|---:|---:|
| B0 | 0.312 | 0.688 | 0.000 | 0.688 | 1.000 |
| B1 | 0.364 | 0.636 | 0.000 | 0.636 | 1.000 |

Confound flag (lag0 differs from B0 by > 0.1): none

## Same-version consistency

| arm | expect | verdict | same-version tokens | mismatching | rate | stale mismatch rate |
|---|---|---|---:|---:|---:|---:|
| B0 | observe | OBSERVED | 36559 | 35156 | 0.9616 | 0.9637 |
| B1 | strict | PASS | 39603 | 0 | 0.0000 | 0.3308 |

## Matched controls

- B0: reference run (no check)
- B1 preflight: matched against {'arm': 'B0', 'run': 'S0-smoke-B0', 'source': 'run'}; allowed revision differences: ['revisions.rl_kernel.git.commit', 'revisions.rl_kernel.git.describe', 'revisions.rl_kernel.git.tree', 'revisions.rl_kernel.tree_id']
- B1 after_run: matched against {'arm': 'B0', 'run': 'S0-smoke-B0'}; allowed revision differences: ['revisions.rl_kernel.git.commit', 'revisions.rl_kernel.git.describe', 'revisions.rl_kernel.git.tree', 'revisions.rl_kernel.tree_id']

## Ratio decomposition (task 13)

| arm | numeric | policy lag | status |
|---|---:|---:|---|
| B0 | n/a | n/a | pending task 13 |
| B1 | n/a | n/a | pending task 13 |

## Pilot decision row (partial: B1 only)

| arm | final diff vs B0 | within margin | steps ratio | time ratio | GPU-h ratio | step time vs native | break-even step saving | provisional |
|---|---:|---|---:|---:|---:|---:|---:|---|
| B1 | 0.004 (margin 0.020) | yes | n/a | n/a | n/a | 1.23 | 0.185 | no_gain |

Thresholds: faster in time if time ratio <= 0.95, fewer steps if steps ratio <= 0.9. Censored: ['B0', 'B1']. Not final: pilot b (task 19): B2 with relaxed-dense-v0, then the decision table.
