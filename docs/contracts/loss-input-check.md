# Loss input check

DiffusionNFT and DMD2 train on the final sample `x0` of a rollout. Their losses have no old and
new log-prob, so the step-0 ratio gate of the
[versioned trajectory contract](versioned-diffusion-trajectory.md) has nothing to look at.
A loss computed from another sample's `x0`, another noise draw, another timestep or another
weight version is still a finite number.

This check records what each loss value was computed from. It adds one optional field,
`loss_inputs`, to the rollout's `rlkernel.denoising_trajectory.v1` artifact. Artifacts without
the field keep their bytes and hash.

## What is recorded

One entry per loss value ("term") of a sample:

| Field | Content |
|---|---|
| `x0` | digest of the final sample the loss used, per stream |
| `rollout_states` | digest of an intermediate state the term restarts from, and its step (DMD2) |
| `times` | every timestep and sigma, as exact FP32 text |
| `draws` | digest of every noise draw |
| `weights` | version and hash of every role: student, old policy and reference in DiffusionNFT; student, teacher and critic in DMD2 |
| `inputs` | anything else the loss reads, such as the reward weight or the text embedding |
| `outputs` | digest of every model prediction and of the loss |

The record also keeps `rollout_sha256`, the hash of the artifact before the field was added, and
`behaviour_role`, the role whose weights must be the ones that generated the sample (`old` in
DiffusionNFT, `student` in DMD2). The rollout's own version and hash are in `metadata.policy`.

## Two checks

They find different faults. Run the first one on every update; the second costs about as much as
the update itself, so use it when an integration is written or a run looks wrong.

`check_inputs` compares digests and needs no GPU. It finds a wrong input the trainer was given.
`replay_losses` runs the recipe's own loss again on the recorded inputs and compares every
output bit for bit. It finds a right input that the forward did not use.

| Fault | Found by | Reason |
|---|---|---|
| `x0` of another sample, or before the last step | `check_inputs` | `wrong_x0` |
| a missed weight sync: the sample came from an older policy | `check_inputs` | `wrong_policy` |
| a stale student, teacher or critic | `check_inputs` with the schedule | `wrong_version` |
| weights that are not the claimed version | `check_inputs` | `hash_mismatch` |
| one noise draw used twice | `check_inputs` | `reused_draw` |
| another noise draw or timestep inside the forward | `replay_losses` | `output_mismatch` |
| an adapter that was not switched or not disabled | `replay_losses` | `output_mismatch` |
| a loss that was NaN or infinite in training too | `replay_losses` | `output_not_finite` |

There is no tolerance. The first differing output of a term names the model that ran something
else.

## Use it

`published_hashes[role][version]` is the hash a role had when that version was published. Collect
it where the weights are published, not where they are used. `schedule(update)` returns the version
every role has in that update.

```python
from rl_engine.contracts.trajectory.loss_inputs import LossInputRecorder
from rl_engine.validation.trajectory.loss_replay import check_inputs, replay_losses

recorder = LossInputRecorder("diffusion_nft", behaviour_role="old")
recorder.add(
    update=6,
    x0={"image": x0},
    times={"train": (timestep, sigma)},
    draws={"noise": noise},
    weights={"student": (5, sha_student), "old": (4, sha_old), "reference": (0, sha_base)},
    inputs={"reward_prob": reward_prob},
    outputs={"old_prediction": old, "forward_prediction": new, "loss": loss},
)
artifact = recorder.attach(rollout_artifact)

report = check_inputs([artifact], ledger=published_hashes, expected=schedule)
report = replay_losses(artifact, tensors, evaluate)  # offline, on a sample of the updates
```

```bash
python -m pytest -q tests/contracts/test_trajectory_loss_inputs.py
```

Rules for an integration:

- Hash the rollout's weights where the engine reads them, not where it receives them. Fold the
  LoRA scale and the engine's dtype into one form on both sides, or equal weights hash
  differently.
- Record `x0` in one layout and dtype on both sides. A batch dimension of one is part of the shape.
- The trainer draws its own noise. To record it without changing the run, draw it with the same
  call at the same place and hand it to the loss.
- The sample id has to travel from the rollout to the trainer.

## What it does not show

- The trainer chooses noise and timesteps itself. The record makes the choice reproducible; it
  cannot say that the choice followed the intended distribution, apart from a reused draw.
- Whether a fault hurts training. Another independent noise draw is rejected although it is
  statistically harmless.
- The recompute compares the forward and the loss, not the gradient. A fault that keeps every value
  and only cuts the gradient passes both checks.
- A recompute needs a trainer whose forward is bitwise reproducible on one configuration.
