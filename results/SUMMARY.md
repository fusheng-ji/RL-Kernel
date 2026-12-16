# H100 results: LG, `h3_image_lora_gradient_gate` (#882, RFC #738), handoff `fbccec17a`

Code `a1ca4b230` in a detached clean worktree, `_C` built strict on the node (`ext.txt` `True h3-cuda-strict-v1 3.7.1`),
`status-before.txt` and `status-after.txt` empty. One node of 4 H100 (node-b of `<JOB_6>`), commands of the README,
12-03. Nothing installed.

| Task | Exit codes | Headline |
|---|---|---|
| LG | build 0; `pytest-gate` 0, `pytest-parallel` 0, `pytest-suite` 0; `capture` 0; `canonical` 0; grids `tp2-cp1-ring`, `tp1-cp2-ring`, `tp1-cp2-ulysses`, `tp1-cp3-ring`, `tp1-cp4-ring`, `tp2-cp2-ring`, `tp4-cp1-ulysses` all 0 | **All gates hold.** Tests: gate `25 passed, 1 skipped` (the 8-GPU edit grid), parallel `64 passed, 4 skipped` (5–8 GPUs), suite `596 passed, 33 skipped` (the predicted count). Capture: `t2i_upscaled` 4,383 rows / `5254cd8c…`, `edit_two_refs` 17,203 / `7e78b8df…`, as B200. Canonical `ok True`; controls `repeat_bitwise`, `no_lora_training_equals_rollout`, `recipe_init_dA_zero`, `recipe_init_dB_nonzero`, `recipe_init_velocity_equals_rollout` all true; all 8 steps: 671 gradients, none non-finite or zero, base frozen, every per-rank flag true; the released head per step equals `expected.json` `gates.head_per_step` in every field. Grids, each `ok True` with no `first_differing`: rank checks TP2 128, CP2 ring 128, CP2 Ulysses 128, CP3 192, CP4 256, TP2 x CP2 256, TP4 256 (1,344 in all, none false). SM90 rows in `readback.kernels`: `o_gemm`, `gate_up_gemm` and `down_gemm` all present |

Peak memory (GiB, max over the 8 steps) and step-5 seconds, `t2i_upscaled` / `edit_two_refs`:

| Run | Peak t2i | Peak edit | Step 5 t2i (s) | Step 5 edit (s) |
|---|---:|---:|---:|---:|
| canonical (1 GPU) | 68.3 | 85.1 | 30.4 | 429.2 |
| tp2-cp1-ring | 68.2 | 81.6 | 16.2 | 219.8 |
| tp1-cp2-ring | 66.7 | 78.0 | 23.7 | 328.1 |
| tp1-cp2-ulysses | 66.7 | 77.8 | 17.3 | 222.4 |
| tp1-cp3-ring | 66.1 | 75.6 | 21.2 | 292.7 |
| tp1-cp4-ring | 66.0 | 74.4 | 20.0 | 275.7 |
| tp2-cp2-ring | 66.6 | 75.8 | 12.9 | 168.0 |
| tp4-cp1-ulysses | 67.2 | 78.9 | 9.6 | 125.9 |

No out of memory, no hang, no finding. `inputs/*.safetensors` (about 100 MB) not sent.

## TC: #882 TP4 x CP2 ring on 2 x 4 H100 (handoff `510b28ff0`, 2026-12-16)

| Task | Exit codes | Headline |
|---|---|---|
| TC | build 0; capture 0; `tp4-cp2-ring` 0; `check` 0 | PASS: `ok` True, 8 steps x 8 ranks x 8 flags = 512 rank checks true, `first_differing` empty, 671 gradients per step; extension `True h3-cuda-strict-v1 3.7.1` on both nodes; layout 4 + 4; LG canonical sha256 `29a48f05…`; inputs equal LG's |

Step-5 seconds and peak memory (rank 0): `t2i_upscaled` 8.9 s, 65.8 GiB (B200 6.3 s, 65.7 GiB); `edit_two_refs` 100.6 s,
74.0 GiB (B200 82.6 s, 73.7 GiB). `load_seconds` 96.2. SM90 rows in readback: `o_gemm`, `gate_up_gemm`, `down_gemm` True.
Run inside an allocation already held (`TC/launch.txt`); no NCCL exception, step f not run. `inputs/*.safetensors` not sent.
