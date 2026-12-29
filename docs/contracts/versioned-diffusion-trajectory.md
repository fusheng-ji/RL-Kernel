# Versioned Diffusion Trajectory Contract

## Scope

A diffusion policy samples `x_(k+1)` from `N(mean(x_k), std_k)` at the steps of its SDE window.
Training scores the stored `x_(k+1)` again and uses `exp(new_logp - old_logp)`. This contract
answers three questions:

1. **Step-0 ratio gate.** Before the first optimizer step the two policies are the same. Is the
   ratio exactly 1 for every sample, step and modality, in any batch shape?
2. **Versioned recompute.** In asynchronous RL the trainer has moved on when a sample arrives. Can
   the sample still be recomputed, bit for bit, at the version that generated it?
3. **Staleness.** How much of a ratio comes from the newer policy, and how much from the kernels?

It builds on the [trajectory contract](diffusion-trajectory.md) and does not change its schema. Quality is not judged here: equal bits say nothing about a good image.

## Record

`rl_engine.validation.trajectory.policy.rollout` runs a batch and seals one artifact **per
sample**. The boundaries are `velocity -> mean -> log_prob -> latent`. Policy fields are in
`metadata["policy"]` (`rlkernel.trajectory_policy.v1`):

| Field | Meaning |
|---|---|
| `version`, `weights_sha256` | policy version and the SHA-256 of its LoRA (names, dtypes, shapes, bytes, scale) when the sample started |
| `version_lag` | newest published version minus `version` when the generation ended; null if unknown |
| `base_sha256` | identity of the base model |
| `sample_id`, `seed` | a draw depends on seed, step, sample id and stream, not on the batch |
| `sde_window` | steps that add noise, noise level, SDE type |
| `batch` | size, row and sample ids of the rollout batch |
| `steps[k]` | the version and hash **measured** before step `k`, the mean and log-prob digests, the exact log-prob |

Tensors stay outside the artifact. The checks below first verify them against their digests.

## Step-0 Ratio Gate

`ratio_gate(policy, records, micro_batches)` recomputes the records under forced replay. It passes
only if every ratio is 1 **and** velocity, mean, log-prob and re-drawn latent have the recorded
bits. There is no tolerance. `exp` of a tiny difference rounds to 1, so a ratio of 1 alone proves
little; such a case is reported as `hidden_by_ratio`.

The log-prob is that of the *stored* next latent. Scoring a fresh draw around the new mean would
cancel an error of the mean.

The report lists every violated condition: `artifact`, `inputs`, `kernel_selection`, `precision`,
`hidden_fallback`, `batch_shape`, `ratio`, `hidden_by_ratio`, `vacuous`. `batch_shape` is measured:
a failing sample is recomputed once more in the rollout's own batch, and the condition is reported
if the difference disappears. `first_divergence` names the step, boundary, stream and sample.

## Versioned Recompute

- `LoraSnapshotStore(max_staleness=n)` holds the last `n + 1` versions and evicts older ones. Every
  read hashes the tensors again.
- `recompute(policy, records, store)` installs the snapshot of each record's version, runs the gate,
  and restores the weights that were installed before. Versions never share a batch.
- A record that cannot be recomputed exactly is refused with a reason: `invalid_record`,
  `base_mismatch`, `mixed_version`, `stale`, `unknown_version`, `hash_mismatch` or
  `tampered_snapshot`. No other version is substituted.

### One trajectory, one version

A weight sync can land while a trajectory is being generated. `VersionedEngine` publishes the new
version at once and installs it when the running batch ends. A sample then has one behaviour
policy, and its recompute needs one snapshot. The engine holds two LoRAs for at most one batch.

The version and the hash are still measured at every step. An engine that swaps mid-generation,
or writes weights without raising its version, produces a record that shows it and is refused.

## Staleness by Version Lag

A trainer at version `n` that scores a sample of version `v` sees two effects at once.
`staleness.version_staleness(policy, records, store)` scores each record twice, at `v` and at `n`,
and reports them apart, grouped by the lag `n - v`:

| Part | Compares | Rule |
|---|---|---|
| `numerical` | the record with version `v` recomputed | judged: bitwise zero at every lag |
| `staleness` | version `v` with version `n`, both recomputed | reported, not judged |
| `observed` | the record with version `n` | reported: what the trainer sees |

At lag 0 all three parts must be exactly zero. The lag here is the one at scoring time. It can be
larger than the recorded `version_lag`, which is sealed when the generation ends.

Metrics, per sample, step and stream, at the steps that add noise:

| Name | Definition |
|---|---|
| `log_prob_difference` | `new - old` of the FP32 log-prob |
| `ratio` | `exp(log_prob_difference)` |
| `kl` | `mean((mean_new - mean_old)^2) / (2 std^2)`: KL(old, new) of the two Gaussian transitions, nats per latent element |

A CPS log-prob is `-mean((x - mean)^2)`, without the factor `1 / (2 std^2)`. The ratio is then the
one the recipe trains with, not the density ratio, and `kl` cannot be derived from it.

## Use

The caller gives a `FlowPolicy` (velocity model, LoRA, dispatch witness) with a `Transition` (the
sampler: noise, step, log-prob, std). `tests/contracts/synthetic_policy.py` is a small complete one.

```bash
python -m pytest -q tests/contracts/test_trajectory_ratio_gate.py tests/contracts/test_trajectory_versioned.py
```

## Limits

- The per-step hash is taken between forwards. A write during a forward shows up as different bits
  in the recompute, not as a version change.
- The base model is identified by its config and weight-index digests; its weights are not hashed.
- All samples of a batch are at the same denoising step. A trainer that mixes steps in one
  micro-batch is not covered.
- A record holds for the GPU architecture it was made on. Rollout and training on different GPU
  architectures are not covered.
- The gate needs a log-prob. DiffusionNFT and DMD2 have none; see the
  [loss input check](loss-input-check.md).
