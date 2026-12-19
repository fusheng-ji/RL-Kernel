# Async Diffusion Adapters: Interface Note

Status: design note. No adapter code exists. Nothing was run against either framework: every
statement about them comes from reading public code at the commits below.

| Framework | Commit read |
|---|---|
| [verl-omni](https://github.com/verl-project/verl-omni) | `4eeb09cb7f3ac70e9515413d04751b2656795302` |
| [miles_diffusion](https://github.com/radixark/miles_diffusion) | `36e2eb8c4fb86b4bafecfc1a76420d3298f60318` |

An adapter must do two things for the
[versioned trajectory contract](versioned-diffusion-trajectory.md): **record** what a sample was
generated with, and **recompute** its old log-prob at that version.

## What the Frameworks Do Today

| | verl-omni `separate_async` | miles_diffusion async |
|---|---|---|
| Sync during a generation | `keep`: the running batch finishes on the old weights; `abort`: the whole sample is retried with its seed | none: the next rollout is drained before the push |
| One version per trajectory | by design, not asserted | by design, not asserted |
| Version on the sample | `global_steps`, read when the output is packaged | none (`weight_version` counts pushes on the updater) |
| Trainer check | drops samples older than a threshold | none; staleness is one rollout by construction |
| LoRA on the rollout | adapter, unmerged by default | adapter sent, merged on the engine |
| Hash of the received weights | none on this path | only for the colocated merged path, opt-in, logged |
| Old log-prob | recomputed with the trainer's *current* weights by default; `bypass_mode` uses the rollout's | the rollout's by default; opt-in recompute with the *current* weights |
| Mean per step | computed, then dropped | kept in debug mode only |
| Seed, window, batch composition | seed used but not stored; H3 stores step indices; batch not stored | seed and SDE step indices stored; batch not stored |

Consequence: when a sample is one or more versions old, a recompute with the current weights
compares two different policies. A ratio different from 1 is then expected, and a kernel mismatch
cannot be told apart from it. The recompute has to run at the sample's own version.

## Common Interface

```python
class RolloutRecorder(Protocol):
    def on_weights_installed(self, version: int, tensors, scale: float) -> str: ...   # sha256
    def on_generation_start(self, sample_id: int, seed: int, window, batch) -> None: ...
    def on_step(self, sample_id: int, k: int, mean, log_prob) -> None: ...            # digests
    def on_generation_end(self, sample_id: int) -> dict: ...        # metadata["policy"]

class VersionedOldLogProb(Protocol):
    def on_weights_published(self, version: int, tensors, scale: float) -> str: ...
    def old_log_prob(self, batch) -> Tensor: ...                    # grouped by version, or refused
```

- **Hash after install, not after receive.** Engines rename tensors, cast them and fold in the
  scale. The trainer must hash the same form: the adapter maps its LoRA to the engine's form first,
  or the two sides exchange the hash of a declared canonical form.
- **Version at the start, checked at the end.** If the two differ, the sample is refused as
  `mixed_version`.
- **Digest on the GPU side of the step.** The mean exists only inside the scheduler step; the
  digest is taken there, so the mean itself need not be sent.
- **Refusals are counted, not repaired.** The trainer drops the sample and logs the reason.

## verl-omni

| Need | Hook |
|---|---|
| Version and hash at install | `_apply_lora_from_ipc` (`workers/rollout/vllm_rollout/utils.py`), after `add_lora` |
| Version at the start | the server's `generate`; keep `global_steps` from `_training_output_fields` as the end value |
| Mean and log-prob digest | the `scheduler.step` / `sample_h3_transition` call of each pipeline |
| Seed, window, batch | `_write_trajectories_to_tq` (`agent_loop/diffusion_agent_loop_tq.py`) |
| Publish a snapshot | `on_step_end` (`trainer/diffusion/v1/trainer_separate_async.py`), next to `update_weights` |
| Recompute at the version | around `_compute_old_log_prob` (`trainer/diffusion/v1/trainer_base.py`) |

`workers/detach_actor_worker.py` already saves and restores LoRA-only CPU snapshots by integer id
under FSDP2; a store can use it with its own id range. The window must hold at least as many versions
as the replay buffer accepts. `global_steps` in the sampling arguments is the trainer step at
submission; it must not be read as the weight version.

## miles_diffusion

| Need | Hook |
|---|---|
| Version and hash at install | `DiffusionUpdateWeight.update_weights`; the version must also be sent on the distributed path |
| Version, seed, batch on the sample | `generate_microgroup` (`miles/rollout/sglang_diffusion_rollout.py`) and a new `Sample` field |
| Mean and log-prob digest | the engine (sglang-diffusion), which was not read |
| Carry the fields to training pairs | `_build_per_sample_features` (`miles/ray/data_conversion_hub/flow_grpo.py`) |
| Recompute at the version | the `diffusion_recompute_old_log_prob` block of `miles/backends/fsdp_utils/actor.py` |

One previous snapshot is enough, because at most one push separates generation and training. That
block skips window 0 and lets its training forward double as the recompute. This is valid only when
the sample was generated with the weights the trainer holds, so a versioned recompute must include
window 0. The engine merges the LoRA: the training side must then score with merged weights too, or
the two sides run different kernels.

## End-to-End Check

An adapter is accepted when one run of the real framework passes the sequence below. It needs few
samples and two trainer updates, not convergence.

| # | Event | Expected |
|---|---|---|
| 1 | Trainer publishes version 1; the engine installs it | both sides report the same SHA-256 |
| 2 | Rollout batch A on version 1 | every step measured version 1; `version_lag` 0 |
| 3 | Recompute A on the trainer before any update, in other micro-batches | ratio exactly 1, all bits equal |
| 4 | Rollout batch B starts on version 1 | |
| 5 | Trainer updates on A and publishes version 2 **while B is between two denoising steps** | sync deferred (pin) or B aborted and retried whole; never installed between two steps |
| 6 | B ends | every step measured version 1; `version_lag` 1; the engine now holds version 2 |
| 7 | Rollout batch C on version 2, then update, publish and install version 3 | C records version 2 |
| 8 | Rollout batch D on version 3 | `version_lag` 0 |
| 9 | Trainer recomputes A to D, each at its own version | lags 2, 2, 1, 0; all bits equal |
| 10 | Staleness report over A to D | numerical part zero at every lag; lag 0 zero in all parts; ratio and KL of lags 1 and 2 reported |

With `abort` in step 5, B carries version 2 and `version_lag` 0, and its lag in step 9 is 1.

Controls that must fail, each with its own reason: a forced swap in step 5 (`mixed_version`); a LoRA
changed in the store (`tampered_snapshot`); a sample relabelled to another version
(`hash_mismatch`); a sample older than the window (`stale`); an unpinned kernel on the trainer,
which must appear in the numerical part and leave the staleness part of lag 0 at zero.

`log_prob_difference`, `ratio` and `kl` are defined in the
[contract](versioned-diffusion-trajectory.md#staleness-by-version-lag). Adapters report them under
these names, so later stability evaluations can reuse the numbers.

The same sequence runs today in one process without a framework:
`tools/validation/models/h3_policy_gate.py --stage n1` (step 3 is `--stage g1`, without a LoRA).
There the trainer and the engine share one
GPU and one base model, and no weights cross a process. NOT RUN: the sequence in verl-omni or
miles_diffusion.

## Open Questions

1. Which canonical LoRA form is hashed when the engine merges the adapter?
2. Does sglang-diffusion return a weight version with a generation?
3. Should a stale sample be dropped, or be recomputed with the LoRA of a longer window?
4. verl-omni runs one forward per (micro-batch, step) and miles mixes steps in a micro-batch. The
   second case needs a gate over mixed steps, which does not exist yet.
