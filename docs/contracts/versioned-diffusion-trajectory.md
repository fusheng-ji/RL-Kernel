# Versioned Diffusion Trajectory Contract

Status: first round. CPU tests and MiniMax-H3 on one B200. H100 and ROCm: NOT RUN.

## Scope

A diffusion policy samples `x_(k+1)` from `N(mean(x_k), std_k)` at the steps of its SDE window.
Training scores the stored `x_(k+1)` again and uses `exp(new_logp - old_logp)`. This contract
answers three questions:

1. **Step-0 ratio gate.** Before the first optimizer step the two policies are the same. Is the
   ratio exactly 1 for every sample, step and modality, in any batch shape?
2. **Versioned recompute.** In asynchronous RL the trainer has moved on when a sample arrives. Can
   the sample still be recomputed, bit for bit, at the version that generated it?
3. **Staleness.** How much of a ratio comes from the newer policy, and how much from the kernels?

It builds on the shared trajectory contract (`rl_engine/contracts/trajectory`) and does not change
its schema. Quality is not judged here: equal bits say nothing about a good image.

## Record

`rl_engine.validation.trajectory.policy.rollout` runs a batch and seals one artifact **per
sample**. The boundaries are `velocity -> mean -> log_prob -> latent`. Policy fields are in
`metadata["policy"]` (`rlkernel.trajectory_policy.v1`):

| Field | Meaning |
|---|---|
| `version`, `weights_sha256` | policy version and the SHA-256 of its LoRA (names, dtypes, shapes, bytes, scale) when the sample started |
| `version_lag` | newest published version minus `version` when the generation ended; null if unknown |
| `base_sha256` | identity of the base model |
| `sample_id`, `seed` | noise is `step_noise(seed, step, sample_id, stream)`, independent of the batch |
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
version at once and installs it when the running batch ends. The alternative is to swap between
steps and keep a version per step. One version per trajectory was chosen because

- the sample then has one behaviour policy, so staleness and importance weights are well defined;
- the recompute needs one snapshot and can batch all steps of a sample;
- the cost is bounded: the sync waits for one batch, or the engine holds two LoRAs meanwhile.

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

The CPS log-prob is `-mean((x - mean)^2)`, without the factor `1 / (2 std^2)`. The ratio is the one
the recipe trains with, not the density ratio, and `kl` cannot be derived from it.

## MiniMax-H3

`adapters/h3_policy.py` runs the full transformer. With `nn.Linear`, cuBLASLt picks another kernel
when the batch size changes, so the same sample gets other bits in another batch.
`layout_dependence` calls every submodule on identical inputs, batched and alone, and lists those
whose output changes. Findings on one B200 (full weights, synthetic inputs, packed rows 12 and 264):

| Operator | Depends on the batch | Pin |
|---|---|---|
| `proj_out`, `audio_proj_out` | batch 2, 3, 4; both sizes | `head="pinned"` (`h3-projection-gemm-v1`) |
| `context_embedder`, text refiner | 12 rows: from batch 3; 264 rows: refiner from batch 2 | `text="pinned"` (RL-Kernel text path) |
| provider `transformer_blocks.*.attn.to_out` | 12 rows: from batch 3; 264 rows: none | `per_sample=("transformer_blocks", "norm_out")` |

A probe with batch 2 alone can miss the text path and the provider blocks. `norm_out` did not depend
on the batch; the tested configuration ran it per sample as well.

Step-0 gate, rollout in one batch of 4, training in batches `[0]`, `[2, 1]`, `[3]`, 10 steps, 80
transitions per cell, no LoRA. Cells give the transitions whose bits differ:

| Configuration | 12 rows | 264 rows |
|---|---|---|
| provider, native | 80, fail | 80, fail |
| provider, heads | 80, fail | 80, fail |
| provider, heads + text | 80, fail | **0, pass** |
| provider, heads + text + per-sample blocks | **0, pass** | **0, pass** |
| candidate, native | 80, fail | 80, fail |
| candidate, heads | 80, fail | 80, fail |
| candidate, text | 60, fail | 80, fail |
| candidate, heads + text | **0, pass** | **0, pass** |

A pass holds for the tested sizes and batches only; run the gate for a new geometry. The table says
which arm reproduces itself, not which arm is closer to the exact result.

Versioned recompute used 264 rows, a rank-8 LoRA and two policy-gradient updates. Both arms
recomputed all 12 samples bit for bit at lag 2, 1 and 0: alone with autograd, in pairs, and in a
fresh process. Every negative control was refused or failed the gate. With a LoRA, the candidate
blocks run one sample at a time.

Staleness on the same 12 samples, scored in pairs. The log-prob difference is the mean of absolute
values. "Unpinned" scores the same records with `nn.Linear` heads and the provider's text path:

| Arm | Lag | Pinned: numerical | Pinned: staleness, log-prob difference / KL | Unpinned: numerical, log-prob difference / KL |
|---|---|---|---|---|
| provider | 0 | 0 | 0 / 0 | 9.1e-5 / 3.3e-5 |
| provider | 1 | 0 | 1.8e-3 / 1.3e-3 | 3.6e-5 / 3.4e-6 |
| provider | 2 | 0 | 2.4e-3 / 2.3e-3 | 6.3e-5 / 1.5e-5 |
| candidate | 0 | 0 | 0 / 0 | 3.6e-5 / 2.4e-6 |
| candidate | 1 | 0 | 1.6e-3 / 8.0e-4 | 2.5e-5 / 2.6e-6 |
| candidate | 2 | 0 | 2.3e-3 / 2.1e-3 | 3.2e-5 / 4.0e-6 |

At lag 0 the unpinned kernels have zero staleness, so the mismatch is attributed to the kernels
alone. The updates are synthetic: the staleness values show that the split works, not how fast a
real run drifts. The two arms have different updates and are not comparable with each other.

## Use

```bash
python -m pytest -q tests/contracts/test_trajectory_ratio_gate.py tests/contracts/test_trajectory_versioned.py
python tools/validation/models/h3_policy_gate.py --checkpoint <H3> --output <dir> --stage g1
python tools/validation/models/h3_policy_gate.py --checkpoint <H3> --output <dir> --stage n1 --geometries tiny
python tools/validation/models/h3_policy_gate.py --checkpoint <H3> --output <dir> --stage n1-fresh --geometries tiny
```

## Limits

- The per-step hash is taken between forwards. A write during a forward shows up as different bits
  in the recompute, not as a version change.
- The base model is identified by its config and weight-index digests; its weights are not hashed.
- All samples of a batch are at the same denoising step. A trainer that mixes steps in one
  micro-batch is not covered.
- The log-prob mean is bitwise per architecture. Rollout and training on different GPU
  architectures are not covered.
- The gate needs a log-prob. DiffusionNFT and DMD2 have none; see the
  [loss input check](loss-input-check.md).
