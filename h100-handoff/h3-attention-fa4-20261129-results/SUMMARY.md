# H100 results: H3 attention candidates, FA4 deterministic on Hopper (handoff `b38025779`, code `9ca0c9622`)

Data only; the conclusions are the owner session's.

## Setup
- `git ls-remote`: `handoff/h100-h3-attention-fa4-20261129` at `b38025779480df0cc796b2e7207b2f2d37be9d00`; `<W>` is a new detached worktree at its parent `9ca0c962251a5c71f446eb678c292259d6d3f44b`.
- `<E>`: the H100 verl-omni / FA3 round's environment (2026-11-27). `env.txt`: torch 2.14.0+cu130, vLLM 0.33.0, NVIDIA H100; `vllm.vllm_flash_attn.cute.interface` from that environment. `PYTHONNOUSERSITE=1` (as in that round; the account has a python3.12 user site). Nothing installed.
- node-a of `<JOB_3>`, one GPU (`CUDA_VISIBLE_DEVICES=0`), 18:38–18:42Z; only this job on both nodes and no other step (`exclusive.txt`). `nvidia-smi.txt` at the start.
- Build in `<E>`: `build_exit=0` (`build.log`); `build-check.txt`: `_C` inside `<W>`, `profile: h3-cuda-strict-v1`.
- `git status --porcelain --untracked-files=no`: empty before and after.

## A1: `h3_attention_candidates.py --seq 4296` (7 candidates), exit 0 (`A1.log`, `A1/report.json`)

torch 2.14.0+cu130, device NVIDIA H100, capability [9, 0], seq 4296, heads 56 -> local [14, 7]

| candidate | repeat | 56->14 | 56->7 | batch | rel. L2 out / dq / dk / dv vs FP64 | fwd 14 h ms | fwd+bwd 7 h ms | bitwise vs #553 |
|---|---|---|---|---|---|---:|---:|---|
| `h3_full_553` | true | true | true | true | 1.656e-03 / 1.658e-03 / 1.657e-03 / 1.656e-03 | 33.87 | 51.79 | true |
| `h3_flash_576` | true | true | true | true | 1.656e-03 / 1.658e-03 / 1.657e-03 / 1.656e-03 | 0.67 | 1.31 | false |
| `fa4_deterministic` | true | true | true | true | 2.283e-03 / 2.367e-03 / 2.347e-03 / 2.349e-03 | 0.28 | 0.73 | false |
| `fa4` | false | false | false | false | 2.283e-03 / 2.367e-03 / 2.347e-03 / 2.349e-03 | 0.33 | 0.70 | false |
| `flex` | true | true | true | true | 2.281e-03 / 2.368e-03 / 2.346e-03 / 2.349e-03 | 0.48 | 1.12 | false |
| `sdpa_flash` | false | false | false | false | 2.281e-03 / 2.368e-03 / 2.347e-03 / 2.349e-03 | 0.47 | 0.94 | false |
| `sdpa_cudnn` | false | false | false | false | 2.283e-03 / 2.366e-03 / 2.346e-03 / 2.349e-03 | 0.30 | 0.66 | false |

- **Gate, `fa4_deterministic`:** `repeat_bitwise`, `head_shard_bitwise` 14 and 7, and `batch_bitwise` all true; `rel_l2_vs_fp64` out 2.283e-3 (dq 2.367e-3, dk 2.347e-3, dv 2.349e-3).
- `h3_full_553`, `h3_flash_576`: all true, rel. L2 1.656e-3.
- `fa4` (default backward), `sdpa_flash`, `sdpa_cudnn`: all four checks false, as on B200. `flex` ran (no compiler error) and is all true.
- Every candidate has `ok` true. Timings are milliseconds of the tool's own measurement on this GPU (fwd with 14 heads, fwd+bwd with 7 heads).
