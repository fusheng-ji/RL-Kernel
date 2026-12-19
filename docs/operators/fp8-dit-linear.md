# fp8_dit_linear (block-scaled FP8 linear for diffusion transformers)

The linear layers of a diffusion transformer, in E4M3 with power-of-two (UE8M0) block
scales, batch-invariant by construction, and able to quantize under *recorded* scales so a
quantized rollout and the recompute that follows it are bitwise equal.

Target workload: the attention and feed-forward projections of a video/audio DiT such as
MiniMax-H3 — long packed sequences (thousands of tokens), widths that are multiples of 128,
AdaLN-modulated inputs. Timestep, patch and output projections stay FP32 and AdaLN
modulation stays unquantized; see [Scope](#scope).

## Semantics

For `x [M, K]` and `W [N, K]`:

```text
s_x[m, g] = ue8m0(max(|x[m, 128g : 128g+128]|) / 448)     one scale per token and 128 channels
s_w[i, j] = ue8m0(max(|W[128i:…, 128j:…]|) / 448)         one scale per 128x128 weight block
qx = e4m3(x / s_x)   qw = e4m3(W / s_w)
y  = sum_g (sum_{k in g} qx[m, k] * qw[n, k]) * (s_x[m, g] * s_w[n/128, g])     in FP32
```

The activation scales come from
[`fp8_group_quant`](fp8-group-quant.md) — the same operator, the same bytes — so an
activation quantized for this linear is the activation DSv4 would quantize.

**Why this is batch-invariant.** No scale looks at another token, and the GEMM's reduction
order depends only on `K`: DeepGEMM's FP8 kernel has no split-K and a fixed 128-wide K
block whatever block M / N it picks from the shape. A token's output is therefore a
function of that token and the weight alone — asserted bitwise against the same row alone,
beside different neighbours, at different positions, in different sequence lengths, and
beside a neighbour of 1e4.

The per-tensor recipe that most FP8 inference paths use
(`per_tensor_scales`, one scale for the whole batch) is kept as the negative control: the
same tests must fail for it, and they do.

## Backends

| Device | Forward | Straight-through backward |
| --- | --- | --- |
| SM100 (B200) | DeepGEMM 2.8.0 as shipped in vLLM 0.30.0, `fp8_gemm_nt`, recipe (1, 128, 128) | DeepGEMM `bf16_gemm_nt` on `W_hat`, FP32 output, M padded to fixed 1024-row chunks |
| SM90 (H100) | the pinned DSv4 DeepGEMM, same call | same, from the pinned module |
| anything else | `DeepGemmUnavailable` | `DeepGemmUnavailable` |

`resolve_backend(device)` is the gate: it checks the compute capability, the DeepGEMM
build (module, exact version, required symbols) and `nvcc`, and raises rather than falling
back. `RL_KERNEL_DEEPGEMM_ALLOW_UNPINNED=1` accepts another DeepGEMM build for development
only.

The backward's BF16 GEMM is *not* batch-invariant as DeepGEMM ships it — it chooses its K
block from the shape, which was measured on SM100 — so `backward_dx` always launches it
with `DGRAD_ROWS = 1024` rows, zero-padded. `backward_dw` reduces over the tokens of the
batch and is claimed to be run-to-run identical only, never batch-invariant: a weight
gradient is a property of the batch.

## Entry points

```python
from rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear import Fp8DitLinear, ordered_linear_fp32
from rl_engine.kernels.ops.pytorch.quant.fp8_dit_linear import Fp8DitLinearOp  # golden

op = Fp8DitLinear.from_dense(weight_bf16)        # [N, K] -> FP8 bytes + block scales
q, scales = op.quantize(x_bf16)                  # fresh scales
y = op.forward_quantized(q, scales)              # BF16 [M, N], rounded once from FP32
y32 = op.forward_fp32(q, scales)                 # the FP32 accumulator
q2, _ = op.quantize(x_bf16, scales)              # a replay: byte-equal to the golden
dx = op.backward_dx(dy)                          # FP32 dy @ W_hat (batch-invariant)
dw = op.backward_dw(dy, q, scales)               # FP32 dy^T @ x_hat
```

- Activations are BF16 `[M, K]`; `M` is free, `K` and `N` are multiples of 128.
- `ordered_linear_fp32(x, weight, bias)` is the batch-invariant FP32 linear for the
  projections that stay FP32 (one ascending-K chain per element, byte-equal to the golden
  `ordered_matmul_fp32`). It exists because cuBLAS changes kernel with `M`, which is the
  one place a quantized H3 trajectory was observed to stop being layout-invariant.

### Straight-through backward

`y` is the linear map of the fake-quantized operands `x_hat = s_x * qx` and
`W_hat = s_w * qw`, both exact in BF16. Rounding is the identity, saturation a constant,
scales constants:

```text
dx = (dy @ W_hat)    where |x| <= 448 * s_x, else 0
dW = (dy^T @ x_hat)  where |W| <= 448 * s_w, else 0
```

Fresh scales never saturate a finite value, so the mask is all-true outside a replay with
foreign scales. `QuantizedLinear` applies it through `torch.autograd`.

### Recorded scales (N3)

`QuantScaleStore` keeps one scale per token group, per linear and per denoising step, as
the `uint8` exponents they are; `QuantizedLinear` asks it which scales to use.

```python
from rl_engine.validation.trajectory.quant_record import QuantScaleStore
from rl_engine.validation.trajectory.quant_linear import QuantizedLinear, swap_linears

store = QuantScaleStore(mode="record")           # the rollout
swap_linears(model, select, build=Fp8DitLinear.from_dense, store=store)
...
metadata = store.save("scales.safetensors")      # goes into metadata["quant"], then re-seal
replay = QuantScaleStore.load("scales.safetensors", metadata)   # mode="replay"
```

In `"replay"` mode the sample's rows come from the record and every other row keeps its
own fresh scales, so the sample's bytes are independent of its neighbours even under a
recipe that is not. The store also holds the digests of the scales and of the FP8 weight
bytes, and refuses a sidecar that does not match them.

Two honest qualifications:

- under this operator's own per-token-group recipe the recompute matches **without** a
  record, because the scales are row-local and there was nothing for the batch to change.
  Recording is what makes a per-tensor rollout reproducible, and what makes the claim
  independent of the recipe;
- a UE8M0 scale is an exact power-of-two rescaling, so a record that is wrong by a power of
  two moves no mantissa: it changes the result only where the new scale saturates E4M3 or
  pushes values under its subnormal floor.

## Scope

Quantized: the DiT blocks' `to_q / to_k / to_v / to_out` and feed-forward projections.
Left alone: timestep, patch and output projections (FP32), AdaLN modulation and its
`linear`, the text `context_embedder`, and any weight whose shape is not a multiple of 128
(`swap_linears` names each module it skips and why).

## Accuracy

Measured on one B200, H3 shapes, versus an FP64 evaluation of the same unquantized BF16
operands (relative L2):

| Arm | `to_q` 7168x5376 | `to_out` 5376x7168 | `ff_up` 28672x5376 | `ff_down` 5376x14336 |
| --- | --- | --- | --- | --- |
| FP32 `torch` | 7.1e-7 | 8.6e-7 | 7.1e-7 | 1.3e-6 |
| BF16 `torch` | 1.7e-3 | 1.7e-3 | 1.7e-3 | 1.7e-3 |
| FP8 block-scaled | 3.75e-2 | 3.75e-2 | 3.75e-2 | 3.75e-2 |

FP8 is about 22x less accurate per linear than BF16; that is the format, not the kernel —
with the *same* FP8 operands the kernel sits within 1e-6 of an FP64 reduction. Against the
golden the GEMM is compared under a forward-error bound, never bitwise: both add the same
exact products, in a different order.

## Performance

One B200, 5 warmups and 20 repeats, forward in milliseconds (FP8 includes the CUDA
quantizer; `M` = tokens):

| Shape | M | BF16 `torch` | FP8 block | FP8 GEMM only | FP32 `torch` |
| --- | --- | --- | --- | --- | --- |
| `to_q` | 1024 | 0.059 | 0.071 | 0.059 | 1.61 |
| `to_q` | 4608 | 0.227 | 0.165 | 0.142 | 5.72 |
| `to_out` | 4608 | 0.238 | 0.169 | 0.141 | 6.51 |
| `ff_up` | 1024 | 0.217 | 0.141 | 0.134 | 5.64 |
| `ff_up` | 4608 | 0.889 | 0.549 | 0.523 | 22.6 |
| `ff_down` | 4608 | 0.485 | 0.329 | 0.273 | 12.96 |

FP8 is 1.4x to 1.6x faster than BF16 at DiT token counts and *slower* than BF16 at
`M = 1024` on the narrow `to_q` shape, where the quantizer is most of the call. The
batch-invariant `backward_dx` is the expensive part (0.75 ms at `to_q` / M=4608 against
0.23 ms for `dy @ W` in BF16): it dequantizes `W_hat` per call and pads to 1024-row chunks.
Transient peak memory of the FP8 forward is above BF16's (it holds the FP8 copy, the scales
and the FP32 accumulator); the saving is in the weights, which are half of BF16 plus
`N*K/16384` scale bytes.

## On the live MiniMax-H3

One B200, the H3 fixture (12 packed rows), 4 Euler steps, all 300 block linears in FP8 and
the two FP32 output heads through `ordered_linear_fp32`; the request is captured alone and
replayed as row 1 of a batch of two
(`tools/validation/models/h3_fp8_trajectory.py`, on the H3 trajectory branch):

| Arm | Verdict |
| --- | --- |
| repeat, same process | bitwise equal |
| batched replay, forced, under the recorded scales | bitwise equal |
| batched replay, free-running | bitwise equal |
| batched replay, record off | bitwise equal (group scales are row-local) |
| batched replay, one recorded scale x 2^20 | diverges at step 0, rel L2 0.45 |
| the unquantized BF16 arm, same batched replay | **diverges**, rel L2 3.5e-7, max 2.4e-6 |

The last row is the point of the FP32 heads: with the blocks in FP8 but the heads left on
cuBLAS the FP8 arm diverges by the same 3.5e-7, because cuBLAS changes kernel with the row
count. The whole quantized trajectory is layout-invariant where the BF16 one is not.

Quality on that fixture is **not** measured: the FP8 arm's per-step velocity differs from
the BF16 arm by 26-42 % relative L2, but BF16 already differs from FP32 by 12-20 % on these
12 ill-conditioned rows. A quality number needs a realistic layout and an FP32 reference
(about 135 GB of GPU memory); that has NOT been run.

## Tests

| Test | What it covers |
| --- | --- |
| `tests/ops/gemm/test_fp8_dit_linear_golden.py` | the golden on the CPU: exactness of the quantizers, batch invariance, replay, the STE formulas, the ordered FP32 GEMM |
| `tests/ops/gemm/test_fp8_dit_linear_cuda.py` | the CUDA path: the gates fail closed, the replay quantizer and ordered GEMM are byte-equal to the golden, batch invariance of forward and `dx`, the forward-error bound, run-to-run equality |
| `tests/validation/trajectory/test_quant_record.py` | record/replay across a whole synthetic trajectory, with the controls |
| `tests/validation/trajectory/test_quant_record_cuda.py` | the same trajectory on the GPU kernels |

```bash
python -m pytest tests/ops/gemm/test_fp8_dit_linear_golden.py tests/ops/gemm/test_fp8_dit_linear_cuda.py tests/validation/trajectory -q
```

## Known limitations

- SM90 is gated and compiles (`nvcc -arch=sm_90` on both `.cu` files), but **has not been
  run**: every number here is SM100.
- ROCm: not implemented, not run.
- `backward_dw` is run-to-run identical, not batch-invariant.
- The FP8 output path rounds the FP32 accumulator to BF16 once; there is no FP8 output.
