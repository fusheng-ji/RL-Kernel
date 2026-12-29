# Wan Attention Output Reuse

Gradient checkpointing runs every Wan block twice: once in the forward and again in the
backward. The second run recomputes an attention output that the first run already had.
This module keeps that output and its log-sum-exp (LSE), so the backward skips the second
attention forward. Every gradient stays bitwise identical. The module
`rl_engine/backends/cuda/attention/attention_reuse.py` has nothing specific to Wan, but Wan is the
only model it was run on.

## Usage

Build self-attention on `checkpointable_core()` and pass `AttentionOutputReuse.checkpoint` to
Diffusers:

```python
from rl_engine.backends.cuda.attention.attention_reuse import (
    AttentionOutputReuse,
    checkpointable_core,
)
from rl_engine.backends.cuda.model_specific.wan.fa4_attention import WanAttentionFA4

self_attention = WanAttentionFA4(core=checkpointable_core())  # Call this for self-attention.
cross_attention = WanAttentionFA4()  # As large to keep, but cheap to recompute.

reuse = AttentionOutputReuse(max_bytes=16 * 2**30)
transformer.enable_gradient_checkpointing(reuse.checkpoint)
```

- `max_bytes` limits the memory for kept outputs. Blocks run in order, and each one that no
  longer fits is recomputed as usual.
- `blocks=[...]` limits reuse to the listed block modules. List them after wrapping the model
  in FSDP, because FSDP replaces the modules.
- `reuse.kept`, `reuse.recomputed`, `reuse.live_bytes` and `reuse.peak_bytes` show what happened.
- `checkpointable_core(verify=True)` runs every attention forward again in the backward and
  raises unless all bits match. Use it to check a new model or trainer. It removes the speedup.

## Memory

One attention call keeps `batch × tokens × heads × 260` bytes: 128 BF16 output values and one
FP32 LSE per head and token. Classifier-free guidance runs the model twice before the backward,
so it keeps twice as much.

| Tokens | 12 heads | 24 heads | 40 heads |
| --- | ---: | ---: | ---: |
| 32,760 (480p, 81 frames) | 102 MB | 204 MB | 341 MB |
| 75,600 (720p, 81 frames) | 236 MB | 472 MB | 786 MB |

## How it works

PyTorch's selective checkpointing already stores chosen operator outputs and returns them in the
backward. It only sees operators that go through the PyTorch dispatcher. FlashAttention-4 is a
Python autograd function, so selective checkpointing cannot see it. `checkpointable_core()`
registers the same FA4 forward and backward as one operator, `rl_kernel::strict_fa4_attention`.
`AttentionOutputReuse` only decides which outputs to keep. PyTorch owns them and frees them with
the autograd graph, so nothing carries over to the next step.

## Errors

| Situation | Result |
| --- | --- |
| Second backward through a forward that kept outputs | `RuntimeError` |
| The backward asks for an output that was not stored | `RuntimeError` |
| A kept tensor was modified in place | `RuntimeError` |
| Nested use of the same `AttentionOutputReuse` | `RuntimeError` |
| `create_graph=True` | `RuntimeError` |
| A selected block runs no attention on `checkpointable_core()` | `RuntimeError` |

Like ordinary checkpointing, the default mode does not notice weights that change between the
forward and its backward. `verify=True` does.

## Results

The table shows one full training step: DanceGRPO loss with classifier-free guidance, rank-32
LoRA, FSDP1 on one GPU, gradient checkpointing, gradient clipping and AdamW. It was measured on
one B200 with PyTorch 2.14 and the FA4 bundled in vLLM 0.33.0. All arms alternate in one process,
and times are medians. Native is PyTorch's cuDNN attention without reuse.

| Model, 81 frames | Native | FA4 | FA4 with reuse | Saving over FA4 | Peak memory without → with reuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wan2.1-T2V-1.3B, 480p | 3.01 s | 3.20 s | 2.88 s | 10.2% | 13.1 → 18.7 GiB |
| Wan2.1-T2V-1.3B, 720p | 11.37 s | 12.42 s | 10.27 s | 17.3% | 26.0 → 39.0 GiB |
| Wan2.2-I2V-A14B, 480p | 14.22 s | 14.96 s | 13.14 s | 12.1% | 64.3 → 89.4 GiB |
| Wan2.2-I2V-A14B, 720p, 40 GiB limit | 52.35 s | 57.38 s | 50.95 s | 11.2% | 111.2 → 150.8 GiB |

- With and without reuse, every LoRA gradient and every updated weight was bitwise equal: 600
  tensors on 1.3B and 800 on A14B.
- The 40 GiB limit kept 54 of the 80 attention outputs in the last row.
- The saving depends on the FA4 version, because a faster forward leaves less to skip. On a single
  block, a newer FA4 source build saved 7.5% at 480p and 12% at 720p. The bundled version saved
  8–9% and 15%.
- Native attention can use selective checkpointing without this module. On a single block that
  saved 7–8% at 480p and 11–12% at 720p. Compare strict and native attention with reuse either on
  or off for both.

Reproduce one row, with VeRL-Omni installed:

```bash
PYTHONPATH=. python benchmarks/models/benchmark_wan_attention_reuse.py \
    --model /path/to/Wan2.1-T2V-1.3B-Diffusers --height 480 --width 832 \
    --output artifacts/wan-attention-reuse/13b-480p.json
```

## Tests

```bash
python -m pytest tests/ops/attention/test_attention_reuse.py -q
```

Twenty tests run on CPU with a fake attention kernel. They change every kept value once and check
that the gradients or `verify=True` notice. Three tests need CUDA and FA4. They compare the operator
and a Diffusers Wan block with the unmodified FA4 path, bit by bit.

## Limitations

- `WanAttentionFA4` accepts 12 and 24 heads. For the 40-head A14B, the benchmark calls
  `StrictFlashAttention4Core` directly.
- Only non-reentrant checkpointing works, because PyTorch's selective checkpointing requires it.
- The A14B rows use the high-noise expert with random latents and a random image condition.
- Not run: H100, multiple GPUs, sequence parallelism, FSDP2, `torch.compile`, Wan2.2-TI2V-5B and
  training without LoRA.
