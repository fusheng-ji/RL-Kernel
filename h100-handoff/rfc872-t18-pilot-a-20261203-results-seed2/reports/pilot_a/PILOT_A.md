# Pilot a: B0 native vs B1 strict (RFC #872 task 18)

Protocol areal-dense-v0 0.1.0 (proposal); phase `pilot_a`. Every number comes from the run artefacts. The summary table and curves are in `REPORT.md` and `figures/`.

## Runs

| arm | run | launcher | status | steps | start-up s | final math500 | final aime2024 | final gsm8k |
|---|---|---|---|---|---:|---:|---:|---:|
| B0 | pilot_a-B0-s2 | prototype | completed | 300/300 | 298 | 0.831 | 0.258 | 0.943 |
| B1 | pilot_a-B1-s2 | prototype | completed | 300/300 | 319 | 0.835 | 0.266 | 0.940 |

## Time to target (sustained rule)

| benchmark | target | B0 steps / h / GPU-h | B1 steps / h / GPU-h | B1/B0 steps | B1/B0 time | B1/B0 GPU-h | B1/B0 tokens |
|---|---:|---|---|---:|---:|---:|---:|
| math500 | 0.749 | 30 / 0.33 / 2.7 | 30 / 0.47 / 3.7 | 1.00 | 1.40 | 1.40 | 0.95 |
| aime2024 | 0.211 | 80 / 0.95 / 7.6 | 140 / 2.46 / 19.7 | 1.75 | 2.60 | 2.60 | 1.93 |

## Step-time breakdown (steady state, seconds per update)

| phase | B0 | B1 | B1/B0 |
|---|---:|---:|---:|
| rollout | 29.06 | 35.27 | 1.21 |
| recompute_logp | 8.77 | 9.26 | 1.06 |
| compute_advantage | 1.32 | 1.26 | 0.95 |
| train_step | 24.13 | 24.82 | 1.03 |
| update_weights | 2.60 | 2.39 | 0.92 |
| clear_batches | 0.05 | 0.05 | 0.97 |
| other | 0.26 | 0.24 | 0.95 |
| step | 66.18 | 73.29 | 1.11 |

In async mode `rollout` is the wait for the next batch; generation overlaps training, so the phases do not add up to the rollout engine's busy time.

## Realized staleness (token-weighted)

| arm | lag0_fraction | lag1_fraction | lag2plus_fraction | mean_lag | max_lag |
|---|---:|---:|---:|---:|---:|
| B0 | 0.100 | 0.773 | 0.127 | 1.032 | 3.000 |
| B1 | 0.106 | 0.733 | 0.162 | 1.072 | 5.000 |

Confound flag (lag0 differs from B0 by > 0.1): none

## Same-version consistency

| arm | expect | verdict | same-version tokens | mismatching | rate | stale mismatch rate |
|---|---|---|---:|---:|---:|---:|
| B0 | observe | OBSERVED | 18670086 | 12863277 | 0.6890 | 0.7024 |
| B1 | strict | PASS | 15446626 | 0 | 0.0000 | 0.5572 |

## Matched controls

- B0: reference run (no check)
- B1 preflight: matched against {'arm': 'B0', 'run': 'pilot_a-B0-s2', 'source': 'run'}; allowed revision differences: ['revisions.rl_kernel.git.commit', 'revisions.rl_kernel.git.describe', 'revisions.rl_kernel.git.tree', 'revisions.rl_kernel.tree_id']
- B1 after_run: matched against {'arm': 'B0', 'run': 'pilot_a-B0-s2'}; allowed revision differences: ['revisions.rl_kernel.git.commit', 'revisions.rl_kernel.git.describe', 'revisions.rl_kernel.git.tree', 'revisions.rl_kernel.tree_id']

## Ratio decomposition (task 13)

| arm | numeric | policy lag | status |
|---|---:|---:|---|
| B0 | n/a | n/a | pending task 13 |
| B1 | n/a | n/a | pending task 13 |

## Pilot decision row (partial: B1 only)

| arm | final diff vs B0 | within margin | steps ratio | time ratio | GPU-h ratio | step time vs native | break-even step saving | provisional |
|---|---:|---|---:|---:|---:|---:|---:|---|
| B1 | 0.004 (margin 0.020) | yes | 1.00 | 1.40 | 1.40 | 1.11 | 0.097 | no_gain |

Thresholds: faster in time if time ratio <= 0.95, fewer steps if steps ratio <= 0.9. Censored: none. Not final: pilot b (task 19): B2 with relaxed-dense-v0, then the decision table.
