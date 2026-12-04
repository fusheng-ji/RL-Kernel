# H3 grid "same bytes, less work" (RFC #420 `cuda_perf_closeout`, PR A): evidence (2026-11-30 to 2026-12-04)

Code: `feat/h3-grid-same-bytes` @ `1e2dc654b` (six commits on `test-h3` `e00224286`). The B200 runs measured this PR
merged onto #889's head (`d22291c3a`, FA4 attention); the digest dumps of the model rows, G5 and the rollout ran on
both trees with the same inputs. Hosts are `node-a`, `node-b`, `node-c`; paths are placeholders (`<E>` the torch 2.14
+ vLLM 0.33 environment, `<TREE>` the RL-Kernel checkout under test, `<FORK>` the verl-omni fork, `<CKPT>` the H3
checkpoint, `<TMP>` the job's scratch directory, `<TOOLS>` the folder of `tools/`).

| Folder | What |
|---|---|
| `b200/digests-889/`, `b200/digests-889-part2/` | #889's head: `digest_wrap.py` around `h3_parallel_full_model.py` (TP4 x CP2 at 925 / 928, + SP at 928, TP8 at 925), `h3_grid_train_step.py` (G5: Ulysses 928, recipe, recipe without SP) and `h3_omni_rollout_report.py engine` (rollout TP4): every row's report, log and per-rank digest dump |
| `b200/digests-this-pr/` | the same rows with this PR, plus PP2 x TP4 at 925, the controls (`inject_block`, `g5_inject_928`) and the profile rows (`profile_*`) |
| `b200/compare.txt` | `tools/compare_digests.py` of the two trees: model rows 136,016 values, G5 194,688 values, rollout 98 values, **0 differ** |
| `b200/census-889/`, `b200/census-this-pr/` | `tools/h3_grid_profile_census.py` in its census mode (CUDA events per call site, rank 0): actor TP4 x CP2 with and without SP, TP8, rollout TP4 with and without SP (the PR's census table) |
| `b200/g6-rr-this-pr/`, `b200/g6-rr-this-pr-sp/` | G6 R/R, 8 steps, this PR on #889's head, actor without SP and with `sequence_parallel=auto`: one metrics line per step (`gate-lines.txt`), `summary.txt`, `smi.csv`, commits and environment. #889's own G6 R/R is in `pending/h3-grid-fa4/b200/g6-rr-fa4/` |
| `b200/tests-base/`, `b200/tests-this-pr/` | the H3 GPU test set (`tests/models/minimax_h3`, `tests/distributed/collectives`, `tests/runtime/test_dispatch.py`, `tests/runtime/test_kernel_registry.py`, `tests/validation/operators`) on `e00224286` and on this PR; `tests-base/bench-w{4,8}.log` are the collective timings before |
| `b200/collectives-first-commit/` | the collective timings after the first commit (vectorised deterministic collectives; `tools/coll_bench.py`) |
| `tools/` | `digest_wrap.py`, `compare_digests.py`, `coll_bench.py`, and the census version of `h3_grid_profile.py` these runs used (`h3_grid_profile_census.py`) |

H100 (2 x 4 H100) results are on the fork's H100 results branches, redacted the same way:
`handoff/h100-h3-grid-same-bytes-results-20261201` (round 1: tests, collectives, G5 and the digest comparison; the model
rows found the one-GPU reference not repeating) and `handoff/h100-h3-grid-same-bytes-r2-results-20261203` (round 2:
the model rows with the tool's refiner fix `1e2dc654b`, grid == one GPU and byte-equal to #889's head).
