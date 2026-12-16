# H100 handoff: row 37 quantized-collectives audit arm (2026-12-16)

## Why

RFC #1015 row 37 is an audit arm: INT8 pre-quantized video QKV transfer and a fused BF16 combine +
reduce-scatter in the TP-MoE, measured against the strict BF16/FP32 collectives of the strict TP block.
The PR (RL-Align/RL-Kernel#1164) has B200 results on 1 x 4 GPUs (TP 1, 2, 4). This round adds H100.

What H100 can and cannot show:
- **Bytes and collective counts** are architecture independent: they must equal the B200 reference exactly.
- **Drift** (relative L2, max abs, fraction changed, router expert-set agreement) is report-only and
  architecture specific. Compare H100 with H100 only; side-by-side prints against B200 are context, never a gate.
- The arm moves INT8 as plain `uint8` packets through `all_gather`, and the fused arm uses
  `reduce_scatter_tensor` on BF16, so the H100 NCCL path handles both like B200; this run only confirms it.
- No bitwise property is claimed for an arm. The gates are the ones in the PR (fail-closed selection, strict
  never reaches the audit code, BF16/FP32 payloads only, equal collective counts, `moe_fused` at TP 1 = strict).
- Digests are compared only between two H100 processes, never with B200.

**Code:** `<RLKR>` = this commit's parent, `a3d9b51b82a084eec90bae93453752094bd33aeb` (head of #1164).

## Tasks

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **H1** | TP 1, 2, 4, two separate processes (`run.sh <RLKR> <OUT> 1node`) | 1 node, 4 H100, exclusive | ~10 min |
| **H2** (optional) | TP 1, 2, 4, 8 with TP 8 across both nodes (`run.sh ... 2node` on both nodes) | 2 x 4 H100, exclusive | ~20 min |

Order: H1, then H2 if the window allows. Synthetic weights are built on the GPU; nothing to download or install.
Memory: layer 1 builds the full 256-expert synthetic block (about 8 GiB on the GPU) per rank; if a run goes out of memory,
report it as it is.

## Rules

- Clean `<RLKR>` tree before and after (`dirty.txt` must say 0).
- Node-local Triton/Inductor caches (`run.sh` sets them); `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Report failures as they are; rerun only into a new output directory.
- Push only a results branch; `git add -f` the JSON and logs, `git commit -s`, no AI attribution lines;
  redact paths, hostnames, job ids and personal email.

## Check

```bash
python compare_ref.py <OUT>/h100_1x4_proc1.json b200_reference/row37_b200.json
```

It exits 0 only if the H100 report has `gated_pass` and `reproducible` true and every collective count and
byte total equals the B200 reference (TP sizes missing there are listed, not compared). `run.sh 1node` also prints
whether the two processes' digests are equal. B200 reference: `b200_reference/row37_b200.json` (1 x 4 B200, synthetic,
digest `75b9819c02e14417ff604b58b3a8b8b5cf0a5d21a0ab69819e1011387e8cdfc0`; not comparable with an H100 digest).

## Report

Put in `SUMMARY.md`: GPU model, `head.txt`, gates, digests of both processes, the compare output, the bytes table
(video QKV gather and MoE reduce-scatter at TP 2/4 [/8]) and the drift rows. Mark drift as report-only.
