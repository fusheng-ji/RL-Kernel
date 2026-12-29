# Block-scaled FP8 linear for diffusion transformers

## Summary

An FP8 replacement for the BF16 linear layers of a diffusion transformer, for RL rollouts and LoRA
training. Every scale looks at one token only, so the output of a token does not depend on the
batch around it. The usual recipe, one scale for the whole activation, does not have this property:
one loud neighbor moves every token.

## Entry Point

```python
from rl_engine.backends.cuda.gemm.fp8_dit_linear import Fp8DitLinear
from rl_engine.layers.quantized_linear import QuantizedLinear, swap_linears


def make(name, linear):
    if not name.startswith("blocks.") or linear.in_features % 128 or linear.out_features % 128:
        return "stays in BF16"
    return QuantizedLinear(linear, Fp8DitLinear.from_dense, name=name, share_weight=False)


replaced, kept = swap_linears(transformer, make)  # `kept` gives the reason for each layer
```

With `share_weight=False` only the FP8 bytes stay in memory. `Fp8DitLinear` exposes the separate
steps: `quantize`, `gemm_fp32`, `gemm`, `backward_dx`.

## Semantics

For `x [M, K]` and `W [N, K]`:

```text
s_x[m, g] = pow2_ceil(max|x[m, 128g : 128g+128]| / 448)     one per token and 128 channels
s_w[i, j] = pow2_ceil(max|W[128i : 128i+128, 128j : 128j+128]| / 448)     one per 128 x 128 block
qx = e4m3(x / s_x)       qw = e4m3(W / s_w)
y  = BF16(FP32(sum_g (sum_{k in g} qx[m, k] * qw[n, k]) * s_x[m, g] * s_w[i, g]) + bias[n])
```

- The activation bytes are those of [`fp8_group_quant`](fp8-group-quant.md).
- `quantize(x, scales)` uses recorded scales instead. The bytes are then a function of `x` and the
  record. Values above `448 * scale` saturate. `QuantScaleStore` in
  `rl_engine/validation/trajectory/quant_record.py` records them per step and layer for a
  [denoising trajectory](../contracts/diffusion-trajectory.md) and checks the weights of a replay.
- A NaN in `x` becomes the finite value `-448 * scale`, a rule of `fp8_group_quant`. The
  [INT8 linear](int8-group-linear.md) keeps such a row non-finite.

The backward is straight-through: `dx = dy @ (s_w * qw)`, accumulated in FP32. Scales count as
constants, and a saturated value still passes its gradient. The weight is frozen.

## Backends

| Backend | Forward | Backward | Status |
| --- | --- | --- | --- |
| PyTorch reference | `rl_engine.reference.gemm.fp8_dit_linear` | same | CPU and CUDA, slow |
| CUDA SM100 (B200) | `fp8_gemm_nt` of DeepGEMM 2.8.0, shipped in vLLM | its `bf16_gemm_nt`, which runs cuBLASLt | tested |
| CUDA SM90 (H100) | the same call of the DeepGEMM build DSv4 pins | same | not run |
| Others | - | - | not implemented |

DeepGEMM's FP8 product has no split-K and a fixed K block of 128, so its order depends on `K` only.
Its BF16 product is a cuBLASLt call on B200, and cuBLASLt picks a kernel by shape: 1 to 77 rows of
a 5376 x 7168 product differ from the same rows of a 1024-row call. `backward_dx` therefore always
runs it with 1024 rows, zero-padded. The gradient bits are tied to the cuBLASLt version.

## Dispatch Behavior

The operator is not in the registry; callers choose it explicitly. Construction checks the GPU, the
DeepGEMM version, its symbols and `nvcc`, and raises `DeepGemmUnavailable` if one is not what was
validated. There is no silent fallback. `RL_KERNEL_DEEPGEMM_ALLOW_UNPINNED=1` accepts another
version, for development only.

## Tensor Contract

| Argument | Shape | Dtype | Requirements |
| --- | --- | --- | --- |
| `x` | `[..., K]` | BF16 | `K` a multiple of 128 |
| `weight` | `[N, K]` | BF16, FP16 or FP32 | finite; `N` a multiple of 128 |
| `bias` | `[N]` | any float | optional |
| output | `[..., N]` | BF16 | |

`QuantizedLinear` also takes an FP32 input, rounds it to BF16 and returns FP32.

## Accuracy

Relative L2 error against an FP64 evaluation of the unquantized operands, one B200:

| Arm | 7168 x 5376 | 28672 x 5376 | 5376 x 14336 |
| --- | --- | --- | --- |
| BF16 `torch` | 1.7e-3 | 1.7e-3 | 1.7e-3 |
| FP8 | 3.75e-2 | 3.75e-2 | 3.75e-2 |

That is the format: for the same FP8 operands the kernel is within 1e-6 of an FP64 sum. It adds the
same exact products as the reference in another order, so the two are compared under an error bound,
not bitwise.

## Performance Notes

Forward in milliseconds on one B200, 20 repeats, FP8 including the quantizer:

| `N x K` | Tokens | BF16 `torch` | FP8 |
| --- | --- | --- | --- |
| 7168 x 5376 | 1024 | 0.059 | 0.071 |
| 7168 x 5376 | 4608 | 0.227 | 0.165 |
| 28672 x 5376 | 4608 | 0.889 | 0.549 |
| 5376 x 14336 | 4608 | 0.485 | 0.329 |

`backward_dx` is slower than BF16: 0.75 ms against 0.23 ms for 7168 x 5376 at 4608 tokens. It
dequantizes the weight in every call and pads to 1024 rows.

## Tests

```bash
python -m pytest -q tests/ops/gemm/test_fp8_dit_linear.py tests/layers/test_quantized_linear.py \
    tests/ops/gemm/test_fp8_dit_linear_cuda.py
```

The CUDA file is skipped without a supported DeepGEMM.

## Known Limitations

- A model keeps its bits across batches only if every layer that still runs in BF16 does. `torch`
  linears do not for small row counts, so a text refiner or an output head left in BF16 is enough
  to lose the property.
- The input gradient is batch-invariant. There is no weight gradient.
- H100 and ROCm: not run.
