# Versioned Diffusion Trajectory Contract

Status: first round. CPU tests and one MiniMax-H3 tool. H100 and ROCm: NOT RUN.

## Scope

A diffusion policy samples `x_(k+1)` from `N(mean(x_k), std_k)` at the steps of its SDE window.
Training scores the stored `x_(k+1)` again and uses `exp(new_logp - old_logp)`. This contract
answers two questions:

1. **Step-0 ratio gate.** Before the first optimizer step the two policies are the same. Is the
   ratio exactly 1 for every sample, step and modality, in any batch shape?
2. **Versioned recompute.** In asynchronous RL the trainer has moved on when a sample arrives. Can
   the sample still be recomputed, bit for bit, at the version that generated it?

It builds on the shared trajectory contract (`rl_engine/contracts/trajectory`) and does not change
its schema. Quality is not judged here: equal bits say nothing about a good image.

## Record

`rl_engine.validation.trajectory.policy.rollout` runs a batch and seals one artifact **per
sample**. The boundaries are `velocity -> mean -> log_prob -> latent`. Policy fields are in
`metadata["policy"]` (`rlkernel.trajectory_policy.v1`):

| Field | Meaning |
|---|---|
| `version`, `weights_sha256` | policy version and the SHA-256 of its LoRA (names, dtypes, shapes, bytes, scale) when the sample started |
| `base_sha256` | identity of the base model |
| `sample_id`, `seed` | noise is `step_noise(seed, step, sample_id, stream)`, independent of the batch |
| `sde_window` | steps that add noise, noise level, SDE type |
| `batch` | size, row and sample ids of the rollout batch |
| `steps[k]` | the version and hash **measured** before step `k`, the mean and log-prob digests, the exact log-prob |

Tensors stay outside the artifact. Both checks below first verify them against their digests.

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

## MiniMax-H3

`adapters/h3_policy.py` runs the full transformer. The two output heads need a pinned FP32 GEMM
(`h3-projection-gemm-v1`): with `nn.Linear`, cuBLASLt picks another kernel when the batch size
changes, and the ratio gate fails. With a LoRA, the candidate blocks run one sample at a time.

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
