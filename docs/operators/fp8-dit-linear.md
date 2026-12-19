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

## Prior art: NVIDIA Model-Optimizer's recipes

Read-only survey (2026-12-19) of what
[NVIDIA TensorRT Model-Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) offers
as a source of quantization recipes, and which of them can be made batch-invariant. Nothing
was installed and nothing here is a dependency: the recipes were read from the library's own
`modelopt_recipes/configs/**/*.yaml` and `modelopt/torch/quantization/*` on `main`, and the
deployed side from the copy of vLLM this repo already pins
(`vllm/model_executor/layers/quantization/modelopt.py` and its `QuantKey` table in
`utils/quant_utils.py`). The published documentation pages the source links to (the
`guides/_choosing_quant_methods` page) were 404 at the time of reading.

A recipe is batch-invariant exactly when every scale a token's bytes depend on is a function
of that token alone — a constant from calibration, a weight-side scale, or an amax reduced
only inside that token's own row or block.

| Recipe | Weight scale | Activation scale | Batch-invariant? |
| --- | --- | --- | --- |
| `FP8_DEFAULT_CFG` (`FP8`) | E4M3, per tensor, `axis: ` empty, `type` defaults to `static` | per tensor, **static**: one amax calibrated offline (`algorithm: max`) | Yes at run time, because the scale is frozen; it is a property of the calibration set, not of the sample |
| `FP8_PER_CHANNEL_PER_TOKEN` | E4M3 per output channel, static | per token, dynamic (vLLM resolves it to `kFp8StaticTokenSym` weights + `kFp8DynamicTokenSym` activations) | Yes: a per-token amax is reduced inside one row |
| `FP8_PB_WO` / 128x128 block FP8 | E4M3, 128x128 blocks | 1x128 groups, dynamic (`kFp8Static128BlockSym` + `kFp8Dynamic128Sym`) | Yes, and this is the recipe this operator implements, plus the UE8M0 rounding DeepSeek's recipe uses |
| `MXFP8` numerics (`block_sizes: {-1: 32, type: dynamic, scale_bits: e8m0}`) | E4M3 with per-32 E8M0 scales | same, dynamic per 32-element block (`kMxfp8Dynamic`, scale dtype `uint8`) | Yes in principle: the block is inside one row and E8M0 is a power of two. The rounding itself happens in `cuda_ext_mx.fused_amax_convert`, which was not read, so this is unverified |
| `NVFP4_DEFAULT_CFG` (`num_bits: e2m1`, `block_sizes: {-1: 16, type: dynamic, scale_bits: e4m3}`) | E2M1 with per-16 E4M3 block scales **and** one global FP32 scale `reduce_amax(w) / (6 * 448)` | the same two-level scheme on activations | **Not as the library computes it.** `_dynamic_block_quantize_impl` collapses any multi-element amax to one value (`if amax.numel() != 1: amax = amax.amax()`, commented "one global scale per tensor"), so the global scale spans the whole live tensor, batch rows included. It becomes batch-invariant only if that global scale is frozen — which is what the deployed path does: vLLM reads a static `input_scale` from the checkpoint (`kNvfp4Static` weights, and for W4A16 no activation quantizer at all) |
| `INT8_SMOOTHQUANT_CFG`, `W4A8_AWQ_BETA_CFG` | per-channel INT8 / INT4 with AWQ or SmoothQuant scales from calibration | static per tensor | Yes at run time; the smoothing and AWQ factors come from the calibration set, so two calibrations give two different functions of the same sample. Contents not read beyond the names |

What this changes here: nothing is reused, because the one recipe that fits this operator
(`FP8_PB_WO`, 128x128 weight blocks with 1x128 activation groups) is the recipe already
implemented, and Model-Optimizer's value is a PTQ *calibration* pipeline — it has no
batch-invariant GEMM to borrow, and its own kernels route through `cuda_ext_mx` and a Triton
NVFP4 path that were not measured. The survey's useful output is the rule above: a static
per-tensor scale is batch-invariant but calibration-dependent; a dynamic *per-token or
per-block* amax is batch-invariant by construction; a dynamic *per-tensor* amax never is. For
G8 (NVFP4, out of scope here) that rule says the two-level scheme can only be made
batch-invariant by freezing the global scale, or by making it a per-row quantity.

## Scope

Quantized: the `to_q / to_k / to_v / to_out` and feed-forward projections of the DiT blocks
**and of the text token refiner** — 312 modules on H3, not 300. The refiner carries the same
linears, but is called with the request's text rows alone, and that small row count is where
cuBLAS stops being row-subset invariant; leaving it out is enough to break the trajectory at
a realistic layout (see below). The rule that follows from the measurements: quantize every
linear in the forward, especially the ones with few rows, not only the obviously expensive
ones.

Left alone: timestep and patch projections, AdaLN modulation and its `linear`, the text
`context_embedder`, and any weight whose shape is not a multiple of 128 (`swap_linears` names
each module it skips and why). The output projections stay FP32 but go through
`ordered_linear_fp32`, because cuBLAS changes kernel with the row count there too.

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

All numbers below are from the run on the corrected denoising path (job of 2026-12-19
19:07 UTC). H3's velocity points to the data (`x0 = x + sigma v`), so an Euler step *adds*
`(sigma - sigma') v`; the live adapter used the usual flow convention and walked the other
way, which left the states of steps 1-3 off the H3 path. An earlier edition of this page
reported the per-step drift, log-prob and KL from that path; step 0 and every bitwise
verdict are the same on both, because they do not depend on where the later states lie.

One B200, the H3 fixture (12 packed rows), 4 Euler steps, the tool's default recipe — the 312
block and refiner linears in FP8, the two output heads through `ordered_linear_fp32` — with
the request captured alone and replayed as row 1 of a batch of two
(`tools/validation/models/h3_fp8_trajectory.py`, on the H3 trajectory branch). The default is
that recipe because it is the one that replays bitwise; `--no-quantize-refiner` and
`--no-ordered-fp32-heads` take it apart, which is how the rows further down were measured:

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

### At a realistic layout

The 12 rows above are an invariance fixture, not a request anyone sends. At the repo's named
FL2VA layouts (`H3_BLOCK_LAYOUTS`, `--layout-preset`) the blocks alone are **not** enough.
Step-0 velocity, relative L2 of the batched replay against the single-request capture
(`pass` = bitwise equal):

| Packed rows | unquantized BF16 arm | blocks only (`--no-quantize-refiner`) | blocks only, record off | default (blocks + refiner) |
| --- | --- | --- | --- | --- |
| 12 (fixture) | 3.5e-7 | **pass** | **pass** | **pass** |
| 264 (`tiny`) | 1.8e-2 | 4.7e-2 | 9.2e-2 | **pass** |
| 925 (`small`) | 7.3e-3 | 2.9e-2 | 3.1e-2 | **pass** |
| 3160 (`medium`) | 6.6e-3 | 2.4e-2 | 2.9e-2 | **pass** |

The unquantized arm fails at every realistic size, so the divergence is not caused by the
quantization. The last column is the resolution and the reason it is the default: with the
refiner's linears covered, the whole trajectory is bitwise at every one of the four sizes —
forced, free-running and with the record off — while the altered-scale control still fails
(0.12 at 3160 rows) and the unquantized arm keeps diverging. The two middle columns are what
the same run does with `--no-quantize-refiner`.

#### Which module, and why

`tools/validation/models/h3_first_divergence.py` runs one step twice, alone and as row 1 of a
batch of two, with a forward hook on all 1000 submodules, and digests the request's own row of
every output. The first module whose digest differs:

| Layout | First differing module |
| --- | --- |
| 12 rows | `proj_out` (`Linear`), the last module of the forward — what the ordered FP32 head fixes |
| 3160 rows | `token_refiner.refiner_blocks.0.ff.net.2` (`Linear`), module 18 of 1000 |

Everything before it is bitwise: the refiner's own attention, its norms, its up-projection,
the text embedder. Everything after it differs because it carries the text embeddings.

`tools/validation/models/h3_batch_probe.py` then asks each operation the same question in
isolation, and explains it. No operation is batch-dependent on the *batch* axis at these
lengths (attention under every SDPA backend, all four block linears under both BLAS
libraries, the norms, SwiGLU). What fails is the *row-subset* question — the first `m` rows of
a `2m`-row call against an `m`-row call — in a window of small `m`, which is where cuBLAS
starts splitting K:

| BF16 linear, default BLAS | `m` that are not row-subset invariant |
| --- | --- |
| `ff.net.2` (5376x14336) | **48, 60, 64, 77, 96, 120, 128, 144, 160** (4, 8, 16, 32 and 192 upwards pass) |
| `attn.to_out.0` (5376x7168) | 32, 48, 60, 64, 77 (4, 8, 16 and 96 upwards pass) |
| `ff.net.0.proj` (28672x5376) | 8 |
| `attn.to_q` (7168x5376) | none |

Swept: 4, 8, 16, 32, 48, 60, 64, 77, 96, 120, 128, 144, 160, 192, 240, 256, 320, 384, 512, 925,
1024, 2880, 3160. A sparser earlier sweep of this page saw only 60, 120 and 128 for `ff.net.2`
because it skipped the points between; the window is a band of small `m`, not three isolated
values. With `preferred_blas_library("cublaslt")` it moves to `m` = 4, 8, 16.

That band is exactly where the token refiner lives: it is called with the request's **text rows
alone** — 120 of the 3160 in `medium`, 77 in `small`, 32 in `tiny`, and 4 in the fixture, the
only one of the four outside it. So the rule is not "long sequences break it" but
**every linear whose row count is small**, whatever the request's total length. Put those
through this operator (DeepGEMM's FP8 path has no split-K and a fixed BLOCK_K) and the
trajectory is bitwise; leave one out and it is not.

It is not attention, and it is not the provider's choice of GEMM alone: at 3160 rows with
`--execution candidate` (`strict_boundaries` off, it is SM90-only) the unquantized arm still
diverges by 6.0e-3.

One integration limit found while measuring that: **FP8 blocks and `--execution candidate`
cannot be combined today.** The candidate path replays each block from a dict of named
weights (`h3_block.run_graph`), so it never calls the block's submodules; after
`swap_linears` the name `transformer_blocks.0.attn.to_q.weight` is simply gone and the run
raises `KeyError`. Making the quantized linear a node of that graph is follow-up work; giving
the swapped module a `weight` attribute would only hide the problem, because the graph would
then run its own BF16 GEMM and the arm would not be FP8 at all.

### Against an FP32 reference

Each layout was run a third time with the transformer loaded in FP32 (its own process: it
needs the memory the other two arms hold; 72 s to load, 9.8 s for four steps at 3160 rows)
and replayed forced on the BF16 arm's states, so all three arms are evaluated at one state
per step. Relative L2 of each arm's velocity against FP32, per step:

| Layout | Arm | video | audio |
| --- | --- | --- | --- |
| 3160 rows | BF16 (unquantized) | 0.008 / 0.027 / 0.015 / 0.020 | 0.0123 / 0.0121 / 0.0117 / 0.0113 |
| 3160 rows | FP8 blocks | 0.046 / 0.068 / 0.047 / 0.032 | 0.057 / 0.051 / 0.042 / 0.037 |
| 12 rows | BF16 (unquantized) | 0.155 / 0.112 / 0.114 / 0.034 | 0.227 / 0.344 / 0.489 / 0.193 |
| 12 rows | FP8 blocks | 0.311 / 0.187 / 0.217 / 0.107 | 0.341 / 0.473 / 0.522 / 0.401 |

At the realistic layout the FP8 blocks cost 3-7 % of the velocity against an FP32 reference,
where BF16 alone costs 0.8-2.7 %: quantization multiplies the step's error by roughly three
to five, and the absolute error stays in the low single digits of a percent. The 12-row
fixture is 10-50 % on both arms and tells you nothing about the format — it is 384 video and
128 audio elements of an ill-conditioned case, and it is in the table only to show how far a
fixture can mislead.

Free-running (each arm on its own path) the FP8 and BF16 trajectories separate over the four
steps: at 3160 rows the latent relative L2 is 0.002 / 0.008 / 0.027 / 0.167 (video) and
0.007 / 0.011 / 0.033 / 0.130 (audio).

None of this is a quality verdict on generated video: it is one request, four steps, no
decoder and no human judgement. Quality in that sense has NOT been measured.

### What it does to the log-probability and the KL

Drift says how far two arms are apart; an RL run cares what that does to the quantity it
optimises. `tools/validation/models/h3_fp8_logprob.py` scores the pair through the H3 CPS
transition (`rl_engine/models/minimax_h3/transition.py`, `sde_type="cps"`,
`noise_level=0.8`): the FP8 arm is replayed *forced* on the BF16 arm's states, so both
velocities are evaluated at the same `x_t`; the BF16 arm is the behaviour policy and draws
`x_prev = mean_bf16 + std * eps` with the batch-invariant per-sample `step_noise`; both arms
then score that same `x_prev`. Both have the same `std` — it is a function of `sigma_prev`
alone, not of the policy — so the KL between the two step distributions is exactly
`|mean_bf16 - mean_fp8|^2 / (2 std^2)`.

Same B200 run as above (4 steps, the 300 block linears in FP8, FP32 heads, the 12-row
fixture). `log_prob` is the scheduler's own convention: the mean of `-(x_prev - mean)^2`, with
no normaliser, so the delta is a difference of means, not of normalised log densities.

At 3160 rows (276,480 video and 5,120 audio elements a sample):

| Step | `std` | Δ log-prob (video) | KL video, nats/sample (per element) | Δ log-prob (audio) | KL audio, nats/sample (per element) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.925 / 0.856 | +4.8e-6 | 0.485 (1.75e-6) | +1.41e-4 | 0.140 (2.73e-5) |
| 1 | 0.878 / 0.713 | -2.8e-5 | 9.16 (3.31e-5) | +4.39e-5 | 0.456 (8.91e-5) |
| 2 | 0.761 / 0.476 | -1.2e-4 | 30.2 (1.09e-4) | -5.5e-6 | 2.09 (4.08e-4) |
| 3 | 0 / 0 | -1.78e-3 | not defined | -2.77e-4 | not defined |

Per element the divergence is tiny (1e-6 to 4e-4 nats); per *sample* — the quantity an RL
objective sees for one trajectory — it reaches 30 nats at step 2, simply because the sample
has 276,480 elements. Both readings are in the table because either alone misleads.

The same four steps on the 12-row fixture, for comparison, run 1.17e-4 to 8.9e-2 nats per
element: a hundred to a thousand times worse per element than the realistic layout.

Read it as it is: the KL grows as `sigma_prev` falls, because the same velocity gap is
divided by a smaller `std`, and the last step is deterministic (`std == 0`), so its KL is not
defined and only the log-prob delta exists. The per-sample numbers are small because this
sample's size enters it directly; the per-element column is the one to compare across shapes.
The local velocity gap at the shared state is 0.045 / 0.075 / 0.048 / 0.037 (video) and
0.061 / 0.046 / 0.041 / 0.037 (audio) relative L2 at 3160 rows, against 0.348 / 0.180 /
0.257 / 0.111 and 0.329 / 0.456 / 0.676 / 0.427 on the fixture.

Reward, loss and convergence are NOT RUN: they need training runs.

## Tests

| Test | What it covers |
| --- | --- |
| `tests/ops/gemm/test_fp8_dit_linear_golden.py` | the golden on the CPU: exactness of the quantizers, batch invariance, replay, the STE formulas, the ordered FP32 GEMM |
| `tests/ops/gemm/test_fp8_dit_linear_cuda.py` | the CUDA path: the gates fail closed, the replay quantizer and ordered GEMM are byte-equal to the golden, batch invariance of forward and `dx`, the forward-error bound, run-to-run equality |
| `tests/validation/trajectory/test_quant_record.py` | record/replay across a whole synthetic trajectory, with the controls, and which rows of a call belong to the sample |
| `tests/validation/trajectory/test_quant_record_cuda.py` | the same trajectory on the GPU kernels |

```bash
python -m pytest tests/ops/gemm/test_fp8_dit_linear_golden.py tests/ops/gemm/test_fp8_dit_linear_cuda.py tests/validation/trajectory -q
```

On the live model, with a checkpoint and one B200 (H3 trajectory branch), the default recipe
and its two diagnostics:

```bash
python tools/validation/models/h3_fp8_trajectory.py --checkpoint "$CKPT" --output "$OUT" --layout-preset medium --steps 4 --bf16-reference
```

```bash
python tools/validation/models/h3_first_divergence.py --checkpoint "$CKPT" --layout-preset medium
```

```bash
python tools/validation/models/h3_batch_probe.py --rows 120
```

## Known limitations

- SM90 is gated and compiles (`nvcc -arch=sm_90` on both `.cu` files), but **has not been
  run**: every number here is SM100.
- Trajectory-level batch invariance on the live H3 needs *every* small-row-count linear in
  the forward, not just the blocks': the text token refiner is swapped too, which is why the
  tool does it by default. The unquantized BF16 model is not layout-invariant at any
  realistic size, under the provider's kernels or the candidate ops.
- The default recipe is shown bitwise at 12, 264, 925 and 3160 packed rows; no layout larger
  than `medium` has been run.
- FP8 blocks do not combine with `--execution candidate`: that path replays blocks from named
  weights and bypasses the swapped modules.
- ROCm: not implemented, not run.
- `backward_dw` is run-to-run identical, not batch-invariant.
- The FP8 output path rounds the FP32 accumulator to BF16 once; there is no FP8 output.
