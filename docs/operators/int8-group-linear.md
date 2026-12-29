# Grouped INT8 linear (B200)

## Summary

An INT8 replacement for the BF16 linear layers of a diffusion transformer, for RL
rollouts and LoRA training. The sum of products is an exact INT32, so its order cannot
change a bit: a token's output does not depend on the batch around it, and the CUDA kernel
returns the same bytes as the PyTorch reference on a CPU.

Only this operator has that property. Norms, softmax and attention still round
differently across devices, so a whole model does not become equal across hardware.

## Entry Point

```python
from rl_engine.backends.cuda.gemm.int8_group_linear import Int8GroupLinearCudaOp
from rl_engine.layers.quantized_linear import QuantizedLinear

for block in transformer.blocks:  # shares weight and bias
    block.attn1.to_q = QuantizedLinear(block.attn1.to_q, Int8GroupLinearCudaOp)
```

`QuantizedLinear` takes inputs of any leading shape and supports autograd. A frozen weight is
quantized once and again after an in-place update; call `refresh()` after writing through
`.data`. A trainable weight is quantized in every forward. `Int8GroupLinearCudaOp` exposes the
separate steps.

## Semantics

With `c = k // 256` and `K = in_features`:

```text
weight      qw[n, k] = round(w / scale[n])          scale[n] = max|w[n]| / 127, FP32
activation  q[m, k]  = round(x / 2^(base[m] + shift[m, c]))
sum         Y[m, n]  = sum_k (q[m, k] << shift[m, c]) * qw[n, k]              INT32
output      BF16(FP32(FP32(FP32(Y) * scale[n]) * 2^base[m] + bias[n]))
```

- Every rounding is half to even.
- Each token has one power-of-two exponent per 256 channels. `shift` is at most 15 and at
  most a per-layer cap derived from the weight bytes, so that `Y` cannot overflow.
- A row holding a NaN or an infinity produces a row without finite values. Other rows are
  unaffected.

The backward is straight-through:

- `dx` quantizes `FP32(dy * scale)` with the activation rule and uses the same INT32 sum
  over `qw^T`. It is batch-invariant and byte-equal to the reference. It carries the error of
  an 8-bit gradient, 0.4-2.7 % per layer on Wan 2.1 1.3B.
- `dW = dy^T @ x_hat` sums over tokens. It is the BF16 matmul native training uses, not
  batch-invariant and not equal across devices.

## Backends

| Backend | Wrapper | Native symbol | Status |
| --- | --- | --- | --- |
| PyTorch reference | `rl_engine.reference.gemm.int8_group_linear` | - | CPU and CUDA |
| CUDA SM100 (B200) | `rl_engine.backends.cuda.gemm.int8_group_linear` | `int8_group_quantize`, `int8_group_quantize_grad`, `int8_group_gemm` | opt-in build |
| CUDA SM90 (H100), ROCm, others | - | - | not implemented |

The kernel needs the `sm_100a` target, so it is compiled only on request:

```bash
KERNEL_ALIGN_SM100=1 python setup.py build_ext --inplace
```

This builds the whole extension for `sm_100a` instead of `sm_100`. It cannot be
combined with the SM90 switches. Without the flag the default build is unchanged.

## Dispatch Behavior

The operator is not in the registry; callers choose it explicitly. Construction raises on
any GPU other than SM100 and on a build without the kernel. There is no silent fallback.

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `x` | `[..., K]` | BF16; the module also rounds FP32 | `K` a multiple of 256, at most 28672 |
| `weight` | `[N, K]` | any float | finite; `N` a multiple of 8 |
| `bias` | `[N]` | any float | optional |
| output | `[..., N]` | BF16 | |

`dx` sums over `N`, so a layer whose input requires a gradient needs `N` to be a multiple
of 256, at most 28672.

## Accuracy

Wan 2.1 T2V 1.3B with all 300 block linears replaced, one B200, relative to FP32:

| Relative error | BF16 | INT8 |
| --- | --- | --- |
| Velocity, one step | 0.012 | 0.015 |
| Latent after 10 steps | 0.053 / 0.049 | 0.072 / 0.071 |
| LoRA gradient, one step | 0.13-0.21 | 0.20-0.26 |

A short single-frame LoRA run with a JPEG-size reward (50 iterations, 4 seeds) gained
+0.78 +- 0.07 with INT8 and +0.73 +- 0.07 with BF16. A reward curve does not validate a
backward: a deliberately wrong one also gained reward. The byte comparison with the reference
does.

## Performance Notes

B200, time relative to the native BF16 product on Wan 2.1 1.3B operands (two runs):

| `in -> out` | Tokens | Forward | `dx` |
| --- | --- | --- | --- |
| 1536 -> 1536 | 10560 | 1.15 | 1.27 |
| 1536 -> 1536 | 32760 | 0.96-0.97 | 1.28 |
| 1536 -> 8960 | 10560 | 0.84-0.86 | 1.18-1.23 |
| 1536 -> 8960 | 32760 | 0.83-0.86 | 1.25-1.28 |
| 8960 -> 1536 | 10560 | 0.97-0.98 | 0.88-0.91 |
| 8960 -> 1536 | 32760 | 1.03-1.04 | 0.82-0.83 |

With all 300 linears replaced and LoRA on each, the whole model takes 1.01 times the BF16
time, both for the forward and for forward plus backward.

`dx` is slower where the gradient is summed over a short dimension, because quantizing it
takes as long as part of the product.

## Tests

```bash
python -m pytest tests/ops/gemm/test_int8_group_linear.py \
    tests/ops/gemm/test_int8_group_linear_cuda.py -q
```

The first file checks the reference against exact rational arithmetic and runs on a CPU. The
second compares the CUDA bytes with it and is skipped without a B200 build.

## Known Limitations

- B200 only. An H100 needs a separate SM90 kernel.
- After a LoRA update the rounding error of the changed activations is drawn again. This
  lowers the recomputed log-probability by about `(k * dv)^2 / (2 * sd^2)`, roughly three
  times as much as with BF16 and largest in the late denoising steps. The first update after
  a rollout is not affected.
- The operator is meant for a frozen base weight with LoRA. Training the weight itself
  works, but it is quantized again in every forward and has not been tried in a real run.
- PyTorch's default fused attention has a backward that does not repeat from run to run,
  with BF16 linears as well. Bitwise-equal LoRA gradients need a repeatable attention
  backward, for example the math backend.
- Measured on a 1.3B model with single frames on one GPU. Larger models, long training,
  multiple GPUs and `torch.compile` have not been tested.
