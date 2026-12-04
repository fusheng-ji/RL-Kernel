# H3 grid GEMM programs and the H100 memory fixes (RFC #420 `cuda_perf_closeout`, PR B #934): B200 evidence (2026-12-01 to 2026-12-04)

Code: `feat/h3-grid-adaln-tp` @ `32a0c7a76` on #933 (PR A, `1e2dc654b`) with #889 (`04035119a`) merged. The B200 runs
(except `b200/g6-rr-head-fast/`, on `32a0c7a76`) measured the same PR B code before its rebase onto #933 (`d311ce29f` + the docs commit `5fbe0de3a`; the rebase adds
only #933's model-row tool fix `1e2dc654b` underneath). B1 = the base GEMMs on quack (`a49ab436c` .. `2380be134`), B2 =
`lora_gemm="fast"` (`8cfed88f1`, `5328ed872`), head = B1 + B2 + the sleep-pool return + AdaLN TP. Hosts are `node-a` ..
`node-e`; paths are placeholders (`<E>` the torch 2.14 + vLLM 0.33 environment, `<TREE>` the RL-Kernel checkout under
test, `<FORK>` the verl-omni fork, `<CKPT>` the H3 checkpoint and provider, `<TMP>` the job's scratch directory,
`<TOOLS>` the folder of `tools/`, `<CACHE>` / `<USER>` / `<HOME>` / `<DATA>` the user's cache, name, home and data
directory). Process ids (`pid=...`) are left as logged.

| Folder | What |
|---|---|
| `b200/gemm-candidates/` | `tools/h3_gemm_candidates.py` on one B200 at the G6 actor's shapes: every candidate's repeat / row / column-shard invariance, FP32 output, error to FP64 and times (the PR's Prior art table) |
| `b200/digests-b1/` | B1 on PR A + #889: `digest_wrap.py` around `h3_parallel_full_model.py` (TP4 x CP2 at 925 / 928, + SP at 928, TP8 at 925, PP2 x TP4 at 925), `h3_grid_train_step.py` (G5: Ulysses 928, recipe, recipe without SP), `h3_omni_rollout_report.py engine` (rollout TP4), the controls (`inject_block`, `g5_inject_928`) and the profile rows (`profile_*`): every row's report, log and per-rank digest dump |
| `b200/digests-b2-ieee/` | B2 with the default `lora_gemm="ieee"`: the model rows, G5 and the rollout |
| `b200/digests-b2-fast/` | B2 with `lora_gemm="fast"`: all rows (each row's report is its grid-vs-`Grid(1, 1, lora_gemm="fast")` check) |
| `b200/digests-head-ieee/`, `b200/digests-head-fast/` | the PR head (+ sleep-pool return + AdaLN TP), `ieee` and `fast`: all rows |
| `b200/compare.txt` | `tools/compare_digests.py`: B1 vs PR A's `pending/h3-grid-same-bytes/b200/digests-this-pr/`, B2 `ieee` vs B1, head `ieee` vs B1, head `fast` vs B2 `fast`: **0 differ** on every row compared; `tools/compare_rollout_calls.py` on the rollout's two recorded DiT calls (2 x 34 entries, bytewise; the `.pt` dumps are not uploaded): **0 differ** |
| `b200/profile-walls.txt` | `tools/profile_walls.py`: wall medians of the profile rows, B1 / B2 `fast` / head `ieee` / head `fast` (PR A's column: `pending/h3-grid-same-bytes/b200/digests-this-pr/profile_*`) |
| `b200/g6-rr-b1/`, `b200/g6-rr-b2-fast/`, `b200/g6-rr-head-fast/`, `b200/g6-pp-stock/` | G6, 8 steps: R/R with B1 (`ieee`), R/R with B1 + B2 (`fast`), R/R on the final head `32a0c7a76` (`fast`; the one B200 run after the rebase), and the stock verl-omni P/P run of B2's day: one metrics line per step (`gate-lines.txt`), `summary.txt`, `smi.csv`, commits and environment. `b200/g6-steps.txt` = `tools/g6_steps.py` over them (median and range of steps 2-8, gate) |
| `b200/h100-sized-probe/` | G6 R/R `fast`, 3 steps, with `tools/ballast.py` leaving 95,830 MiB free per GPU (`ballast.txt`) and the rollout's reservation scaled to an H100's: before the memory fixes (`b2/`), with the sleep-pool return (`pool-fix/`) and with it plus a memory-diagnostics build (`pool-fix-diag/`); each failed in `rlk_h3_install` (`oom-lines.txt`). `pool-fix-diag/memdiag-*.json`: rollout rank 0 before the engine DiT's release, after it, and after the trim; `memdiag-stages.txt` = `tools/memdiag_stages.py`: the release frees 15.49 GiB of the weights pool, the trim returns 12.54 GiB (free 19.46 -> 32.00 GiB), against the 34.8 GiB the bound model's TP4 load needs (`weights-per-rank.txt`) |
| `b200/weights-per-rank.txt` | `tools/resident_weights.py` on the checkpoint's safetensors headers: DiT weights per rank before (AdaLN projection in full) and after AdaLN TP, TP4 34.8 -> 16.6 GiB |
| `b200/tests-4gpu-head/part-{a,b,c}/` | the 4-GPU tests on the head: `test_h3_tp_adaln.py`, `test_h3_parallel.py`, `test_h3_parallel_model.py`, `test_h3_sharded_load.py` (a); `test_h3_parallel_lora.py` (b); `test_h3_omni_model.py`, `test_h3_grid_actor.py` (c): 392 passed, 2 skipped |
| `b200/tests-4gpu-b2/{ieee,fast}/` | B2's grid-vs-canonical LoRA block tests on 4 GPUs (TP4 + SP, TP2 x CP2) for each setting |
| `b200/tests-sleep-pool/` | the sleep-pool return's GPU tests (vLLM's real `CuMemAllocator`) |
| `b200/tests-8gpu/{head,base}/p*/` | the H3 GPU test set (`tests/models/minimax_h3`, `tests/distributed/collectives`, `tests/runtime/test_dispatch.py`, `tests/runtime/test_kernel_registry.py`, `tests/validation/operators`) on the head and on its base (PR A before `1e2dc654b`, + #889), in parts of at most 30 minutes, `pytest -v -rfEs`: p1 `test_h3_[a-o]*`, p2 `test_h3_[p-r]*` (stopped at its time limit inside `test_h3_pipeline.py` on both sides), p2b the files after it, p2c `test_h3_pipeline.py` alone, p3 `test_h3_[s-z]*`, p4 the rest. `diff.txt` = `tools/diff_test_runs.py head base` |
| `b200/tests-pollution-repro.txt` | one B200: this PR's new quack / `fast` tests alone (25 passed) and after #889's `test_h3_attention_candidates_tool.py` (17 failed: its monkeypatch teardown stops at torch 2.14's missing cuBLAS `allow_tf32`, so its `get_device_capability` stub stays in place) |
| `tools/` | `digest_wrap.py`, `compare_digests.py` (as PR A's), `compare_rollout_calls.py`, `profile_walls.py`, `g6_steps.py`, `resident_weights.py`, `diff_test_runs.py`, `memdiag_stages.py`, `ballast.py`, and `h3_gemm_candidates.py` (the survey tool, not part of the PR) |

The `commits*.txt` files record the commits each run checked out, before the rebase onto #933. The same changes
after the rebase:

| Before | After | Commit |
|---|---|---|
| `d7169228d`, `508c01358`, `100e7123f` | `a49ab436c`, `efcf20d7d`, `2380be134` | B1: base GEMMs on quack, lint, kernel-table test |
| `d5a78eaa0`, `3b18fbb38` | `8cfed88f1`, `5328ed872` | B2: `lora_gemm="fast"`, its test formatting |
| `46cc642dc`, `86223f64f` | `7c11d1037`, `785599d8b` | sleep-pool return, its test |
| `d311ce29f`, `5fbe0de3a` | `5210389bc`, `32a0c7a76` | AdaLN TP, docs |

`pool-fix-diag/` ran a local diagnostics build (`16b0f728f`, debug logging around the engine DiT release, not
published) on top of the sleep-pool return.

Not here: the wide quack-vs-Triton same-bytes scan (1,728 shapes / layouts / output dtypes, run interactively on one
B200; the PR's `test_h3_base_gemm.py` checks the same property on its own cases).

H100 (2 x 4 H100) results of this PR's head are on the fork's G6 end-to-end handoff results branches, redacted the
same way (the PR's Hopper section links each one).
