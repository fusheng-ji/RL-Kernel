# H100 results: the H3 grid on FA4 deterministic attention (handoff `c1b8d1b8c`, code `d22291c3a`)

Data only; the conclusions are the owner session's.

## Setup
- `git ls-remote`: `handoff/h100-h3-grid-fa4-20261129` at `c1b8d1b8cf06c07fc3c5739605a2d0880c3e809b`; `<W>` is a new detached worktree at its parent `d22291c3a1809f4ac1d942ec1844a9da009a3609`.
- `<E>`: the FA4 attention round's environment (torch 2.14.0+cu130, vLLM 0.33.0), `PYTHONNOUSERSITE=1`; `<PROVIDER>` Diffusers `f53d552036a0d1bd5570782a39cd40cfabf112bc` on `PYTHONPATH`. No NCCL variable exported (`F2/nccl-env.txt` empty), nothing installed.
- Build on node-b of `<JOB_4>` (4 GPUs held by the F1 step; node-a of that job ran the #635 setup on its own GPUs): `build_exit=0`; `build-check.txt` `profile: h3-cuda-strict-v1`; `env.txt`: `_C` inside `<W>`, `fa4_attention.readback()` with `backend: flash_attention_4.cute`, `contract: h3-fa4-deterministic-v1`, `api_source: vllm.vllm_flash_attn.cute.interface`, `package_version: 0.33.0`.
- `git status --porcelain --untracked-files=no`: empty before, after F1 and after F2.

## F1: tests (4 GPUs, 19:14–19:34Z)

`300 passed, 18 skipped, 70 warnings in 1193.42s` (`F1/tests.txt`), no failure.

| file | passed | skipped |
|---|---:|---:|
| `test_h3_fa4_attention.py` | 16 | 3 |
| `test_h3_parallel.py` | 79 | 0 |
| `test_h3_parallel_model.py` | 38 | 1 |
| `test_h3_omni_model.py` | 66 | 0 |
| `test_h3_grid_actor.py` | 73 | 0 |
| `test_h3_ring_attention.py` | 28 | 14 |

Every skip is a "needs 5 / 6 / 7 / 8 GPUs" case (`-rs` at the end of `F1/tests.txt`).

## F2: G5, `--attention fa4 --cp-mode ulysses`, TP4 × CP2 + SP, five rows (8 ranks, 4 per node, ranks contiguous per node; 19:14–19:43Z)

On `<JOB_3>` (node-a / node-b), only this job on both nodes and no other step (`F2/exclusive.txt`); the same `<W>`, no rebuild. Each row ran in its own `srun ... < /dev/null`.

| row | exit | `pass` | `every_canonical_tensor_is_held` | ranks passing | grid s/step (rank 0, steps 1 / 2) | canonical s/step |
|---|---:|---|---|---|---|---|
| `--size 928` | 0 | true | true | 8/8 | 29.39 / 6.44 | 17.32 / 7.20 |
| `--size 928 --lora-b-zero` | 0 | true | true | 8/8 | 18.45 / 6.36 | 17.05 / 6.74 |
| `--size 928 --max-norm 1e-3` | 0 | true | true | 8/8 | 81.08 / 6.09 | 18.04 / 7.19 |
| control `--max-norm 1e9 --inject 17.attn.to_v.A:2` | 0 | **false** | true | 7/8, **only rank 2 fails** | 6.85 / 6.13 | 16.90 / 6.90 |
| `--size recipe` | 0 | true | true | 8/8 | 45.22 / 10.34 | 28.32 / 15.38 |

- Every rank of every row: `attention` `fa4`, `readback.grid.attention_readback.backend` `flash_attention_4.cute`, `deterministic_backward` true.
- Control, rank 2, step 0: `block_grads_mismatched` `["17.attn.to_v.A"]` (1 gradient).
- Step 1 includes warm-up and JIT compilation. For comparison, the grid-RoPE round (#553 attention) measured step 2 at 6.55 s grid / 10.89 s canonical for Ulysses 928, and 26.7 / 88.3 s for recipe (ring).
- Each row's `report.json` is in `F2/<row>/`, its log in `F2/<row>.log`; the `export/` directories are not committed.
