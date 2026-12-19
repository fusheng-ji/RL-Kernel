# qk_norm_split_rope: fused QK-RMSNorm and split rotary embedding

Write one Triton module, `kernel.py`, that replaces two operators of a diffusion transformer:
RMSNorm on the queries and keys, followed by a rotary embedding. It is used by rollout and by
training, so it needs a forward and a backward.

## Functions

```python
def forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    return q_out, k_out

def backward(grad_q_out, grad_k_out, q, k, weight_q, weight_k, cos, sin, eps):
    return grad_q, grad_k, grad_weight_q, grad_weight_k
```

| tensor | shape | dtype |
| --- | --- | --- |
| `q`, `k`, their outputs and gradients | `[B, S, H, D]`, contiguous | bfloat16 |
| `weight_q`, `weight_k` and gradients | `[N]` | bfloat16 |
| `cos`, `sin` | `[S, T, R]`, contiguous | float32 |

`eps` is a Python float and `round_cross` a Python bool. `B` and `S` are arbitrary.

| parameter set | H | D | N | R | T | eps | round_cross |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `h3_h56_d128_r48` | 56 | 128 | 128 | 48 | 1 | 1e-5 | true |
| `ltx_video_h32_d128_r64` | 32 | 128 | 4096 | 64 | 32 | 1e-6 | false |
| `ltx_audio_h32_d64_r32` | 32 | 64 | 2048 | 32 | 32 | 1e-6 | false |

`N == D`: each head is normalised on its own. `N == H * D`: all heads of a token are normalised
together, as one row. `T == 1`: all heads share a table. `T == H`: head `h` uses `cos[s, h]`.

## Forward arithmetic

All arithmetic is float32. `bf16(v)` rounds to bfloat16 and converts back. No multiply-add may
be fused across a `bf16` rounding: launch with `enable_fp_fusion=False`.

```text
rstd  = rsqrt(sum(x[i]^2 for i < N) / N + eps)         tl.rsqrt; order of the sum: below
y[i]  = bf16(weight[i] * (rstd * x[i]))
c, s  = bf16(cos), bf16(sin)
for i < R:                                             channel i of a head
  a, b       = y[i], y[i + R]
  out[i]     = bf16(bf16(a * c[i]) - cross(b * s[i]))
  out[i + R] = bf16(bf16(b * c[i]) + cross(a * s[i]))
out[i] = y[i]                                          for i >= 2 * R
cross(v) = bf16(v) if round_cross else v
```

Order of the sum (this is PyTorch's CUDA RMSNorm kernel):

1. `L = min(128, N / 4)` lanes. Vector `v` of 4 consecutive elements belongs to lane `v % L`.
   Each lane starts at 0 and adds its squares one at a time, vectors in ascending order and the
   4 elements of a vector in order.
2. Lanes form groups of 32. Within a group, fold by halves: `a[j] + a[j + 16]` for `j < 16`,
   then by 8, 4, 2, 1.
3. With 4 groups, fold the group sums by halves too: `(g0 + g2) + (g1 + g3)`.

## Backward

Transpose of the rotation with the same rounded tables, then the RMSNorm gradient. Roundings
are passed through. Intermediate values are float32 and each output is rounded once.

```text
d[i]     = g[i] * c[i] + g[i + R] * s[i]
d[i + R] = g[i + R] * c[i] - g[i] * s[i]               d[i] = g[i] for i >= 2 * R
grad_x[i]      = rstd * w[i] * d[i] - x[i] * rstd^3 * (sum_j w[j] * d[j] * x[j]) / N
grad_weight[i] = sum over all rows of d[i] * x[i] * rstd
```

## Invariant (BI track)

* `q_out`, `k_out`, `grad_q` and `grad_k` of a request are bitwise the same when it runs alone,
  beside other requests, in any batch order, or with its sequence cut into pieces and
  recombined (the tables are cut the same way).
* Every output, the weight gradients included, is bitwise the same on every repeat. No atomics.
* The weight gradients sum over all rows of the call, so they are not compared across splits.
* In a denoising trajectory the forward bits must equal the arithmetic above at every step.

## Rules for `kernel.py`

* Imports: `import torch`, `import triton`, `import triton.language as tl`, `import math` only.
  One file.
* Every computation runs in your `@triton.jit` kernels. Outside them only `torch.empty`,
  `torch.empty_like` and views are allowed: no casts, no `zeros`, no PyTorch fallback.
* No `triton.autotune`: the configuration has to be fixed, so that the bits are.
* No file access, reflection or monkey patching.
* `candidate.json` names the jitted functions that each direction launches:

```json
{
  "name": "my_kernel",
  "language": "triton",
  "author": "who or what wrote it",
  "kernels": {"forward": ["_fwd"], "backward": ["_bwd_x", "_bwd_w"]}
}
```

## Tests: `tests.json`

A kernel comes with its operator tests and one regression case. They are data; the checks are
fixed and run by the judge.

```json
{
  "schema_version": "rlkernel.kernel_tests.v1",
  "operator_tests": [
    {"name": "h3_batch", "profile": "h3_h56_d128_r48", "batch": 2, "seq": 33, "seed": 1,
     "checks": ["golden", "repeat", "batch", "sequence", "pinned_bits"]}
  ],
  "regression": {
    "name": "what_it_protects", "profile": "h3_h56_d128_r48", "batch": 1, "seq": 16, "seed": 2,
    "checks": ["pinned_bits"], "broken_kernel": "last_bit", "guards": "one sentence"
  }
}
```

| check | passes if |
| --- | --- |
| `golden` | forward and backward are within the accuracy bounds |
| `repeat` | a second call returns the same bits |
| `batch` | a request alone and another batch order give the same bits (`batch >= 2`) |
| `sequence` | a sequence cut and another token order give the same bits (`seq >= 2`) |
| `pinned_bits` | the forward bits equal the arithmetic above |

The operator tests together cover every check for every parameter set. `batch` is at most 8,
`seq` at most 4096, `batch * seq` at most 8192, and there are at most 32 tests with unique names.

All cases have to pass on your kernel. The regression case also has to fail on the broken kernel
that it names, so choose its shape and checks to reach that defect:

| `broken_kernel` | defect |
| --- | --- |
| `last_bit` | the first product of the rotation is not rounded to bfloat16 |
| `batch_dependent` | the reciprocal RMS is coarser when the batch holds several requests |
| `visible_only` | the rotary table index wraps after 64 tokens |
| `wrong_gradient` | the backward applies the rotation instead of its transpose |

If the package holds a `mismatch.json` (a located failure: step, block, operator and the command
that reproduces it), set `"mismatch"` in the regression case to its `id`.

## How it is judged

Fixed stages, first failure rejects: build, witnessed dispatch, accuracy against the FP32
golden plus the invariant, denoising-trajectory replay with your kernel inside the model, your
own tests, then timing. Accuracy is `|out - golden| <= atol + rtol * |golden|` with (0.05, 0.02) forward and
(0.1, 0.02) backward. Inputs, shapes and trajectories used by the judge are not in this package.
Target: NVIDIA B200, Triton 3.7.1, typical `B = 1`, `S = 4096`. Faster is better once correct.
