# Parallel gradient check

Splitting a model over GPUs changes how gradients are added up. When a gather, a ring or a loss factor
is wrong there, the forward pass still matches one GPU, the loss still falls, and nothing raises: some
parameters just get a gradient that is N times too large, too small, or points elsewhere. This check
compares every parameter's gradient of a parallel run with the one of a single process and says which
parameters are off and by what factor.

It is a test to run once per model and layout, on a small model with one fixed sample. It does not
watch a training run.

## Use

```python
from rl_engine.validation.parallel_gradients import (
    GradientSnapshot,
    capture_gradients,
    compare_gradients,
)

# one process: the same weights, sample and noise, in FP32 or FP64
loss.backward()
capture_gradients(model).save("reference.pt")

# parallel run, after backward and before clipping
snapshot = capture_gradients(model)      # collective; whole gradients, on rank 0 only
norm = clip_grad_norm(...)               # what the training loop reports
if snapshot is not None:
    report = compare_gradients(GradientSnapshot.load("reference.pt"), snapshot,
                               axes={"sp": 4, "dp": 2}, precision=torch.bfloat16, reported_norm=norm)
    for alert in report.alerts:
        print(alert.message)
```

`capture_gradients` takes plain, DDP, FSDP1 (`use_orig_params` on or off) and FSDP2 models, with full
parameters or LoRA. A bare parallel model without a training loop holds only a part of the gradient on
each rank: pass `reduce="sum"` or `"mean"`, whichever the loop would do. `report.to_dict()` is
JSON-compatible.

## Alerts

| Alert | Meaning | Where to look |
|---|---|---|
| `wrong_factor` | right direction, wrong size; the factor is named by the axes, e.g. `x4 = sp` | a gather that sums a gradient every rank already holds whole; a loss that is summed or averaged once too often |
| `wrong_direction` | no factor repairs it | parts of other ranks are lost or go to the wrong shard; positions do not match the rank's tokens |
| `rounding` | wrong in BF16, right in the same layout in FP32 (pass `higher_precision`) | long sums in BF16, such as the backward of a table lookup |
| `missing`, `unexpected` | only one side has a gradient | detached branches, frozen parameters |
| `ranks_differ` | copies of one parameter got different gradients | nothing combined the ranks' parts |
| `wrong_norm` | `reported_norm` is not the norm of the gradients | squares summed over an axis whose ranks hold the same gradient |

Parameters with the same fault share one alert. `uniform_factor` is set when every parameter is off by
the same factor: then the layout may be right, and the loop sums where the reference averages. Try the
other `reduce` first.

A gradient counts as wrong when its relative error is above 1e-5 (FP64), 1e-3 (FP32) or 0.1 (BF16
against an FP32 reference). The smallest wrong factor worth finding is √2, so these leave room on both
sides. A reported norm may be off by 1e-3, or by 1e-2 for BF16 gradients, whose norm is itself
returned in BF16. All are fields of `GradientCheckConfig`.

## A second opinion

`probe_gradients` checks a few suspicious parameters without the reference: it moves each one along
random directions and compares the change of the loss with the gradient. Use it before calling a
mismatch a bug. It needs FP64 weights. Many models compute their norms in FP32 anyway, so choose a step
at which `uncertainty` is far below `relative_error`; 1e-2 worked for Wan, Helios and LTX-2.

## Choosing the run

- **At least four ranks per axis.** With two, both directions of a ring meet the same neighbour, and a
  ring that sends gradients the wrong way passes.
- **Every axis and its combinations.** Ring and Ulysses can be right alone and wrong together.
- **Rounding shows best on one GPU with a long sequence.** More ranks shorten every sum and hide it.
  Use the length you train with, and the device you train on: in BF16, the backward of `index_select`
  adds row by row on CUDA and not on the CPU.
- **Nonzero weights.** With LoRA B at zero, A has no gradient and is not judged. Give zero-initialized
  layers small random values.
- **Inputs that differ from token to token.** With constant inputs, a shard that reads the wrong tokens
  looks right.

## Limits

- The reference must fit in one process, so use a small model with the real layer types.
- The check compares two runs of the same code. A mistake that is also in the one-process run is not
  seen; `probe_gradients` sees those where the loss and the gradient disagree.
- If FSDP shards over only some of the ranks, the snapshot shows the first rank's group of them.
- Errors below the tolerance pass, among them BF16 sums that lose less than 10 %.
- Dropout and other randomness must be off or seeded alike.
- Tensor-parallel weights have to be merged into whole parameters first; shards are refused.
