# H3 grid: sequence parallelism for rows that do not split evenly (RFC #420 `cuda_perf_closeout`)

Evidence for the PR from `fusheng-ji:feat/h3-grid-uneven-sp` (commits `8c4b7c4a8`, `895a8ed24`, `7f2969e80` on
#982's `f073b239c`, merged with #982's head `b3d6397bb`). Paths, users, hosts and job ids are redacted
(`<TREE>`, `<FORK>`, `<DATA>`, `<HOME>`, `<USER>`, `node-*`, `<JOB>`).

## B200 (one 8 x B200 node per job)

| Folder | What |
|---|---|
| `b200/digests/` | the digest gate of #933 (`lora_gemm="fast"`) on #982's head `f073b239c`, `895a8ed24` and `7f2969e80`: each run's `summary.txt` (the controls fail there as designed), `compare-982-to-895a8ed24.txt` and `compare-895a8ed24-to-7f2969e80.txt` (10 rows each, 0 differ), `rollout-call-sha256.txt` (the rollout call dumps, equal on all three) |
| `b200/768p-before/8c4b7c4a8-g5-and-gen/` | G5 at 768p (TP4 x DP2, `--lora-gemm fast`; 8 of 8 ranks bitwise) and the 768p generation benchmark before uneven SP (`rlk` 18.52 s, `omni-stock` 12.13 s). Its rollout stage ran with one sequence, so the report had no batched call to replay; the next folder is that stage rerun with two |
| `b200/768p-before/8c4b7c4a8-rollout/`, `b200/768p-before/895a8ed24-rollout/` | the 768p rollout (TP4) and its one-GPU replay before uneven SP: pass, bitwise |
| `b200/768p-this-pr/7f2969e80-rollout-and-gen/` | the 768p rollout and replay with uneven SP (pass, bitwise, peak 49,348 MiB) and generation at 768p and the G6 shape, `rlk` and `omni-stock` (`gen-*/gen_bench.json`: every request's seconds) |
| `b200/tests/head/`, `b200/tests/base/` | the six H3 grid test files on this branch's head and on #982's head |

## H100 (1 x 4 H100, one node)

| Folder | What |
|---|---|
| `h100/768p-before-895a8ed24/` | the 768p round on `895a8ed24` (2026-12-08): `F1` rollout + replay (bitwise), `F2` generation (`rlk` 57.38 s, `omni-stock` 21.81 s), `F3` tests (461 passed), `SUMMARY.md` |
| `h100/uneven-sp-7f2969e80/` | the uneven-SP round on `7f2969e80` (2026-12-09): `G1` rollout + replay (bitwise), `G2` generation (`rlk` 50.80 s, `omni-stock` 21.77 s), `G3` the uneven-SP tests (38 passed), `SUMMARY.md` |

`tools/compare_digests.py` compares two digest runs row by row.
