# Condition input check

In diffusion RL, the rollout engine and the trainer each prepare the conditions of a sample:
they resize the reference image, run the VAE and the vision encoder, tokenize the prompt and
build masks and positions. If the two results differ, the trainer replays the sample under
another condition and the policy ratio is wrong, often without an error.

The check records a digest of every condition tensor on both sides and compares them
**before the first replayed step**. On a mismatch it stops and names the sample and the field.

It adds one optional field, `condition_inputs`, to the
`rlkernel.denoising_trajectory.v1` artifact ([trajectory contract](diffusion-trajectory.md)).
Artifacts without it keep their bytes and hash,
and still read, verify and replay.

## What is recorded

Every sample covers seven kinds. A kind is recorded, or declared absent with a reason.

| Kind | Content | Compared online |
|---|---|---|
| `pixels` | resized, normalised pixels, as an encoder receives them | bytes |
| `vae_latents` | reference latents, marked `mean` or `sampled` | bytes, and the mark |
| `text_tokens` | token ids | bytes |
| `text_features` | text encoder output | bytes |
| `mask` | attention or frame mask, or the sequence lengths that stand in for one | bytes |
| `position_ids` | position ids | bytes |
| `vision_features` | vision encoder output | presence and shape only |

Vision features are **recorded, not compared**. Two correct vision encoders with different
kernels round differently, so their digests differ on healthy samples. Every report lists them
under `not_compared`; use the offline command below for them.

## Use it

Record where the model consumes the tensor, on both sides:

```python
from rl_engine.contracts.trajectory import ConditionRecorder, TrajectoryRecorder, require_match

recorder = ConditionRecorder(absent={"text_features": "no text encoder; token ids are recorded"})
recorder.add("prompt7-0", "vae_pixels", pixels, kind="pixels")
recorder.add("prompt7-0", "vae_latents", latents, kind="vae_latents", posterior="mean")
...
trajectory = TrajectoryRecorder(..., condition_inputs=recorder.record())   # rollout
require_match(artifact["condition_inputs"], recorder.record())             # trainer, before step 0
```

`require_match` raises `ConditionInputMismatch`; its `mismatches` list has one entry per
sample and field. When the replay holds the value of another sample of the same rollout record,
the entry names it (`same_as`), which is what a swapped or badly grouped batch looks like. With
one record per sample there is no other sample to name; the mismatch is still reported.

A training micro-batch rarely holds the samples of one rollout request batch, and a parallel
rollout has several ranks. Keep every record and pick the samples of the micro-batch:

```python
from rl_engine.contracts.trajectory import select_samples

expected = select_samples(rollout_records, micro_batch_sample_ids)
require_match(expected, recorder.record())
```

`select_samples` also raises when two ranks recorded different values for one sample. The
sample id has to travel with the sample from the rollout to the trainer.

With the replay driver, give the adapter a `condition_inputs()` method that returns the
record. `capture` seals it and `replay` checks it before the first step. `compare` and
`verify_tier` give no verdict across different conditions.

Rules for an integration:

- `absent` describes the model, not a run. Write it by hand; do not derive it from what was
  recorded, or an encoder that never ran will look intended.
- Use one layout. If the engine flattens a patch as (channel, height, width) and the trainer as
  (height, width, channel), record one of them on both sides.
- Give one sample its own tensors, without padding that depends on the batch.
- If the trainer receives an input instead of computing it, for example the VAE latents that
  the rollout encoded, record what it received. Declare what it never sees, here `pixels`,
  absent on **both** sides. The check then covers the hand-over, not how the rollout prepared
  the image; compare the pixels offline.
- Batch the encoders in the same way on both sides, or hand the encoded result over. In BF16, a
  VAE can give one sample other latents when it is encoded together with others, and engines
  form these batches from whatever requests are waiting. Tiled VAE encoding differs as well.
- Run the encoders with the same settings on both sides: precision, and the attention backend.
  Importing vLLM turns cuDNN attention off for the whole process; a Diffusers process leaves it
  on, and the same text encoder then gives other features. Call
  `torch.backends.cuda.enable_cudnn_sdp(False)` in the trainer to match.

## Missing data is not a pass

| Situation | Result |
|---|---|
| Neither side has a record | `not_recorded`; `replay` and `compare` say so in `not_run`; `require_match` raises |
| One side has a record | mismatch |
| A field or a sample on one side only | mismatch |
| A kind with no field and no reason, even on both sides | mismatch |

## Compare with the official pipeline

The online check cannot see a mistake that the rollout and the trainer share, unless a whole
kind is missing. For that, record the same samples with the official pipeline and compare:

```bash
python -m rl_engine.validation.trajectory.condition_reference \
  --run rollout.pt --reference official.pt \
  --expect-difference "vae_latents=the official pipeline samples the posterior" \
  --expect-difference "vision_features=BF16 rounding, judged in FP32" \
  --max-rel-l2 vision_features.fp32=LIMIT
```

The files come from `save_conditions(path, recorder.record(), recorder.tensors)` with
`ConditionRecorder(keep_tensors=True)`. No limit is built in: a measured field without
`--max-rel-l2` gives `incomplete` (exit code 3), not a pass.

To tell rounding from a different implementation, run the vision encoder once more under
`fp32_weights(encoder)` on both sides and record the output as `vision_features.fp32`. A
rounding error shrinks with the precision. A missing layer or a wrong weight layout does not.
`fp32_weights` also turns TF32 off, which PyTorch allows in cuDNN convolutions by default. It
cannot undo the rounding of weights that were loaded in BF16.

For Wan2.2 A14B image-to-video, `adapters/wan_i2v_conditions.py` records a Diffusers or a
vLLM-Omni pipeline without changing it, and writes the official record as a command. That
command needs Diffusers and ftfy, and does not load the transformers. Add
`--no-cudnn-attention` when the run is a vLLM-Omni rollout.

## Limits

- It proves that the inputs match, not that they are right, and not that the outputs match.
- During training it does not detect a wrong vision encoder. Only the offline comparison does.
- The digest is exact. A healthy trainer that computes a compared field with other settings is
  stopped. For Wan2.2 image-to-video, vLLM-Omni normalises the VAE latents in the VAE's
  precision and Diffusers in FP32, so a Diffusers trainer has to match that step and the
  attention backend first.
- Recording copies each tensor to the CPU and hashes it. The cost grows with the size of the
  recorded tensors, not with the number of steps.
- Record on the rank that holds the full tensor. Sharded tensors are not gathered.
