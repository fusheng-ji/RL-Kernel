# Wan: same output alone and in a batch

Stock diffusers Wan gives one sample different bits depending on the batch it runs in. This page
covers the switch that removes the difference and the check that shows where it comes from.

## Use

```python
from rl_engine.integrations.diffusers import check_batch_invariance, make_wan_batch_invariant

handle = make_wan_batch_invariant(transformer, attention_backend="_native_cudnn")
report = check_batch_invariance(transformer, samples)  # one kwargs dict per sample
print(report.batch_invariant, [op.name for op in report.differing_operators])
handle.restore()
```

Use the same `attention_backend` for rollout and training. If the check still names leaf modules,
pass their names, or `fnmatch` patterns, as `per_sample=[...]`. An attention entry cannot be passed: its
backend decides. `report.not_checked` lists operators with calls the check could not split by sample.

## What the switch changes

- The timestep MLP runs one row at a time. Stock Wan runs it on one row for a single sample and on
  several rows for a batch or merged CFG, and the FP32 matrix product then takes another code path.
- The attention backend is pinned.
- Operators listed in `per_sample` run one sample at a time.

A single sample keeps its stock output bits for the same attention backend.

## Measured on B200

Wan2.1-T2V-1.3B, BF16, PyTorch 2.12.0+cu130, diffusers 0.35.2. Each cell counts samples whose
output is bitwise equal alone and in the batch (batch of 4 plus merged CFG), over the cuDNN and
memory-efficient backends.

| Case | Tokens | Stock | Switch | Operators still named | With `per_sample` |
|---|---|---|---|---|---|
| 480p, 81 frames | 32,760 | 0 / 36 | 36 / 36 | none | not needed |
| 480p, 21 frames | 9,360 | 0 / 60 | 60 / 60 | none | not needed |
| 512 x 512 image | 1,024 | 3 / 60 | 60 / 60 | none | not needed |
| 256 x 256 image | 256 | 0 / 60 | 0 / 60 | `blocks.*.ffn.net.2` | 60 / 60 |
| 21 frames, BF16 LoRA | 9,360 | 0 / 60 | 60 / 60 | none | not needed |
| 21 frames, FP32 LoRA | 9,360 | 0 / 60 | 20 / 60 | `blocks.*.attn2.to_[kv].lora_A.*` | 60 / 60 |

The flash backend gave the same result at 9,360 and 32,760 tokens. At 256 and 1,024 tokens its
attention itself depends on the batch, and the switch does not cover that.

Step time, switch against the same backend without it, BF16 LoRA, median:

| Backend | Frames | Batch | Forward | Forward + backward |
|---|---|---|---|---|
| cuDNN | 21 | 4 | 354.1 -> 354.5 ms | 1174 -> 1176 ms |
| cuDNN | 81 | 4 | 1638 -> 1646 ms | 6258 -> 6280 ms |
| flash | 21 | 4 | 475.2 -> 475.8 ms | 1772 -> 1773 ms |
| flash | 81 | 4 | 3019 -> 3017 ms | 13061 -> 13060 ms |
| memory-efficient | 21 | 4 | 712.3 -> 712.5 ms | 3020 -> 3020 ms |
| memory-efficient | 81 | 4 | 5775 -> 5775 ms | 27689 -> 27696 ms |

`per_sample` for FP32 LoRA costs up to 0.4 % (21 frames). For 256 x 256 images it costs up to 12 %
of a forward and 8 % of a training step.

## Limits

- This is a workaround for measured differences, not a kernel guarantee. Run the check again for
  every checkpoint, size, software stack and GPU.
- Gradients are not covered. Repeating the same backward gave different bits with cuDNN and flash,
  up to 2.0 % relative error in one LoRA tensor. It repeated exactly with the memory-efficient
  backend, whose training step takes 2.6 times (21 frames) to 4.4 times (81 frames) as long as with
  cuDNN.
- The numbers above use the diffusers default, which keeps the timestep MLP in FP32. With every
  parameter cast to BF16, the 1.3B model was already batch invariant on B200 without the switch, at
  one size (10,560 tokens, batch of 4).
- Pass contiguous inputs. A text embedding repeated with `expand` gave other bits than the same
  values in a contiguous tensor, with and without the switch.
- NOT RUN: H100, Wan2.2-TI2V-5B on a GPU, 14B, tensor or sequence parallelism, ROCm.

Reproduce with `python -m benchmarks.models.benchmark_wan_batch_invariance --help`.
