# H3 grid: reduce a unit sum through the collective's staging payload (RFC #420 `cuda_perf_closeout`)

Evidence for the PR from `fusheng-ji:feat/h3-grid-staged-rs` (commit `1196b3409` on #1058's `7f2969e80`, merged with
#1058's head `8a19e8638`). Paths, users, hosts and job ids are redacted (`<TREE>`, `<FORK>`, `<DATA>`, `<HOME>`,
`<USER>`, `node-*`, `<JOB>`).

## B200 (one 8 x B200 node per job)

| Folder | What |
|---|---|
| `b200/digests/` | the digest gate of #933 (`lora_gemm="fast"`) on `7f2969e80` (#1058) and `1196b3409`: each run's `summary.txt` (the negative controls fail there as designed; the `profile_*` rows are the grid profile of the PR body), `compare-7f2969e80-to-1196b3409.txt` (10 rows, 0 differ), `rollout-call-sha256.txt` (the rollout call dumps, equal) |
| `b200/768p/1196b3409-rollout-and-gen/` | the 768p rollout (TP4) and its one-GPU replay (pass, bitwise, peak 48,316 MiB) and generation at 768p and the G6 shape, `rlk` and `omni-stock` (`gen-*/gen_bench.json`: every request's seconds) |
| `b200/tests/head/`, `b200/tests/base/` | the seven H3 grid and collective test files on this branch's head and on #1058's head |
| `b200/probes/` | `transport.out`: reduce-scatter and all-gather transports at the 768p chunk (4 x B200); `overlap.out`: the O / down GEMM with the reduce-scatter on a second stream; `staged-vs-plain-768p.out`: the staged reduce-scatter against the plain one at the 768p shape (plain, after a GEMM, with LoRA, with syncs: 0 mismatches) |
| `b200/probes/nccl-allgather-trial/` | the dropped NCCL all-gather variant (Prior art): its 768p generation and digest-gate profile |

`tools/`: `compare_digests.py` compares two digest runs row by row; `nvlink_bench.py`, `overlap_bench.py` and
`staged_rs_diag.py` produced the probes.

## H100

Added when the H100 results branches are pushed: round 1 (rollout check failed once, generation, tests), round 2
(rollout check passed, generation), and the bisection that did not reproduce the failure.
