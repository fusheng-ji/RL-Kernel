# H100 diagnostic: the staged reduce-scatter's H1 mismatch, 1 x 4 H100 (2026-12-09)

## Why

The staged-RS round (`handoff/h100-h3-staged-rs-20261209`, code `1196b3409`) failed H1 on H100: the 4-GPU
768p rollout passed (the ranks agree, repeats agree), but the one-GPU replay differs from it (call0 video max
|diff| 0.178, call1 0.829). On B200 the same commit's H1 passes. The uneven-SP round (`7f2969e80`, the parent)
passed its G1 on the same node, so the change is in `1196b3409`. These two checks find which part:

- **D1** runs the new path (`scatter_units`: the unit sum written into the collective's staging payload in row
  chunks, then `reduce_scatter_reserved`) against the old one (`sp_scatter(unit_sum(...))`) at the 768p call's
  exact shape (37,727 rows x 5,376 FP32 columns, 4 ranks, the rollout's 256 MiB collective: 4 chunks of 2,358
  rows), bitwise, in four variants: random units; the units of the real O / down GEMMs; the GEMM units followed
  by the LoRA `z` all-reduce (the order of `_RowParallelLoRA`); random units with a device sync and barrier around
  every step (a race check). **B200 (2026-12-09, `1196b3409`):** 0 mismatching elements in every variant, rank
  and iteration (8 each); repeats agree.
- **D2** compares the H1 engine's outputs with the G1 engine's (the uneven-SP round, same request): if they are
  equal, the rollout did not change and the replay did; if not, the rollout changed.

No build: D1 runs against `<RLK6>` as built by H0. Script: `staged_rs_diag.py` next to this README.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **D1** | `staged_rs_diag.py`, 4 ranks, twice (uneven rows, then even rows) | 4 H100, node-a, exclusive | 5 min |
| **D2** | sha256 of the H1 and G1 call dumps and engine outputs (files already on the node) | CPU | 2 min |

## D1

```bash
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-staged-rs-diag-20261209
git show FETCH_HEAD:h100-handoff/h3-staged-rs-diag-20261209/staged_rs_diag.py > <WORK>/staged_rs_diag.py
cd <RLK6>
export PYTHONPATH=<RLK6> TRITON_CACHE_DIR=<a node-local directory>
CUDA_VISIBLE_DEVICES=0,1,2,3 <E>/bin/torchrun --standalone --nproc_per_node 4 <WORK>/staged_rs_diag.py > <OUT>/D1/uneven.txt 2>&1
echo "exit=$?" >> <OUT>/D1/uneven.txt
CUDA_VISIBLE_DEVICES=0,1,2,3 ROWS=37728 <E>/bin/torchrun --standalone --nproc_per_node 4 <WORK>/staged_rs_diag.py > <OUT>/D1/even.txt 2>&1
echo "exit=$?" >> <OUT>/D1/even.txt
```

**Expected:** the first line says `"staged": true`, `"capacity": 268435456`, `"chunk_rows": 2358`; then one
`summary` line per variant and rank, each with `"mismatch": 0` and `"repeats_agree": true`. A mismatch prints
its own line (iteration, first `[row, column]`, its chunk, max |diff|, rows hit) before the summary: keep it all.

## D2

From the H1 and G1 output directories of the two rounds:

```bash
for r in <OUT-usp>/G1 <OUT-srs>/H1; do echo "== $r"; (cd $r && find . -path ./calls -prune -o -type f -name '*.json' -print | sort | head -20; cd calls 2>/dev/null && sha256sum $(ls | sort)); done > <OUT>/D2/hashes.txt
```

Report whether each `calls/*` file's hash is the same in G1 and H1, and the canonical log lines of both rounds that
name call0 / call1 (`max_abs`, which tensors).

## Return

Branch `handoff/h100-h3-staged-rs-diag-results-20261209`: `D1/uneven.txt`, `D1/even.txt`, `D2/hashes.txt`, the
`.out` file, and a `SUMMARY.md` with one line per task. Redacted as round 1.
