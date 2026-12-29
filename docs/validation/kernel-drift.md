# Kernel drift guard

The same operator on the same input can return other bits later in the life of a process, with no
error: cuDNN or PyTorch has switched to another kernel. `KernelDriftGuard` notices. It replays the
job's own convolution, attention and GroupNorm calls on fixed data and compares the output bits with a
baseline taken in the same thread.

The case it was built for is [pytorch/pytorch#209252](https://github.com/pytorch/pytorch/issues/209252).
When the workspace of a cached cuDNN convolution plan cannot be allocated, PyTorch takes a plan that
needs less memory **and keeps it**, after the memory is back too. In colocated RL, memory is short at
every switch between rollout and training. If only the VAE decode drifts, the pixels that the reward
model scores change while the policy ratio still starts at 1.

## Use

```python
from rl_engine.validation.kernel_drift import KernelDriftGuard

# in the thread that decodes, after warm-up, while memory is plentiful
guard = KernelDriftGuard.record(lambda: vae.decode(latents))

# after every event that made memory short: wake-up, weight sync, a caught out-of-memory error
guard.check("after wake-up").raise_if_drifted()
```

`record` runs the call once and keeps each distinct operator call as a probe: shapes, strides, dtype
after autocast, padding and the cuDNN flags, because these select the plan. `check` returns a report;
`report.to_dict()` is JSON-compatible and `report.metrics()` is flat numbers for a training logger.
`guard.digests` can be compared between processes that run the same call.

| Field | Meaning |
|---|---|
| `drifted` | probes whose output bits differ from the baseline, with the time before and now |
| `skipped` | probes that did not run because memory was short; they may have drifted |
| `unstable` | probes left out because two baseline runs already differed |

The time is a single call and raises no alarm.

## After an alarm

- **Avoid the switch.** Set `TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT=-1` before the process starts.
  PyTorch then keeps no plan and chooses again in every call, so a call that is short of memory can
  still differ, but later calls do not. A Wan VAE decode on a B200 was not measurably slower; measure
  it for models with many small convolutions.
- **Get the first plan back without a restart.** The plan cache has no clear function, but
  `deterministic` is part of its key. Changing `torch.backends.cudnn.deterministic` while memory is
  free makes PyTorch choose again. Record a new guard afterwards: the flag is part of the probe.
- **Do not rely on a new thread.** Its cache is empty, but on a B200 new threads have chosen another
  kernel for channels-last convolutions with no memory pressure at all.

## Rules it follows

- **It must run in the thread that runs the operators.** cuDNN plans are cached per thread; `check`
  raises in any other thread.
- **It must not cause the switch itself.** Every probe needs its full workspace, so `check` first
  returns PyTorch's unused cache to the driver and skips a probe that does not fit with a margin
  (`memory_margin_bytes`, 256 MiB). Check again when memory is free: a skipped probe is not a pass.
- It does not touch the global random state or the job's tensors. The baseline resets PyTorch's peak
  memory statistics once.

## Limits

- **It sees the followed operators only.** Matrix products, normalization layers written as single
  operations, the math attention backend, custom kernels and backward passes have no probe.
- **It compares with the start of the process, not with the truth.** If the baseline was taken after
  the switch, it takes the drifted kernel for normal.
- **It says that bits changed, not that it matters.** Compare the reward before deciding.
- New shapes need a new `record`.
