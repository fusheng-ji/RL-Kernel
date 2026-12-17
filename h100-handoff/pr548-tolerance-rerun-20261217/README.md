# PR #548: FP32 comparisons rerun with the proposed tolerance (2026-12-17)

**CPU only, no GPU, no training. About 2–3 h at 4 comparisons at a time; cap 8 h. Reads the
step-3 tensors; changes nothing in them.**

## Why

The step-6 diagnosis (`c18e4bb3f`) showed that every FP32 update the current rule does not
explain is FP32 AdamW step rounding on tiny weights. It also showed that the FP32 critic loss and
grad_norm are 4–5 FP32 ulps off, against bounds at or near the floor.

The proposal on the fork, branch `review/548-tolerance-proposal` @
`0f2cc3e05afff146c406d2d7ae086c345b194c91` (one commit on the PR head `c54fe2fb`), changes
`compare_fixed` for FP32 pairs only:
- **Update rule:** the tolerance is 2 FP32 ulps of the weight + 8 FP32 ulps of `lr * |d|`, where
  `|d|` is the AdamW direction built from `|g|`.
- **Scalars:** an FP32 `loss`, `grad_norm` or `clipped_norm` over its bound passes within 16
  FP32 ulps of the reference value.

The frozen bounds and the reference are unchanged. Projected from the step-6 numbers, all 12
FP32 comparisons pass. This run measures it with the real code.

## What runs

`run_rerun.sh` runs `compare_fixed` at `0f2cc3e05` for the 12 FP32 comparisons of step 3: both
engines, candidate vs HF FP32 reference (actor and critic, TP2 and TP4), and TP2 vs TP4. The
arguments are those of `qualify_candidate.sbatch` at the PR head. That includes `--checkpoint`
for the TP2-vs-TP4 comparisons, which step 6 ran without it.

The 6 BF16 comparisons are not rerun. The proposed rules apply only to FP32 pairs, so
`summarize_rerun.py` takes their verdict from step 6.

For each rerun comparison, the summary also checks that every tensor's `max_abs` error equals
the step-6 value (`same_errors_as_step6`). That confirms the inputs are the same.

Each step-6 comparison took about 40 min. `JOBS` sets how many run at a time (default 4).

## Hardware and inputs

- A node that sees the step-3 result directory, the frozen reference and the Qwen3-8B
  checkpoint. The idle H100 node is fine; GPUs are not used (`CUDA_VISIBLE_DEVICES=""`).
- 16 CPU cores and 96 GB host memory for `JOBS=4`; < 1 GB new disk.
- **`<src>`: a new clean checkout at `0f2cc3e05`**, not the step-3 one. For example, in the
  step-3 checkout:
  `git fetch <fork> review/548-tolerance-proposal && git worktree add <src> 0f2cc3e05afff146c406d2d7ae086c345b194c91`.
  The runner refuses any other commit.
- Trainer environment: the same one as step 3.
- Paths must not contain spaces.

## Steps

1. Check out this handoff branch; `<handoff>` = `h100-handoff/pr548-tolerance-rerun-20261217`.
2. Selftest, about 1 min, no tensors needed:
   `bash <handoff>/selftest_rerun.sh <src> <trainer-python>`
   It must end with `PASS`. If it does not, stop and report.
3. Run, cap 8 h:
   `timeout 28800 bash <handoff>/run_rerun.sh <src> <trainer-python> <checkpoint> <ref> <results>/candidate-report-only <results>/tolerance-rerun`
   `<ref>` is the reference directory step 3 used (it holds `acceptance.json`).
   - If memory is tight, use `JOBS=2` (about 4–5 h).
   - `compare_fixed` refuses to overwrite an output. To rerun after a failure, use a new out
     directory.
4. Hand back: commit `<results>/tolerance-rerun` (all `.json`, `.log`, `.rc`, `.seconds`,
   `SUMMARY.md`, `summary.json`, `steps.txt`, `commit.txt`, `jobs.txt`) and the selftest output.
   - Put it on a new branch `handoff/h100-pr548-tolerance-rerun-results-20261217`, on top of this
     handoff branch.
   - Redact cluster, partition, job and node names, paths, usernames and emails first.
   - The push needs the owner's OK.

## What to report

- Selftest result. `run_rerun.sh` exit code, and every `.rc` (0 = passed, 1 = failed or error;
  the `.log` tells which).
- `SUMMARY.md`: PASS/FAIL per comparison. Expected: all 12 FP32 PASS, and BF16 as in step 6
  (5 FAIL, 1 PASS).
- Any `same_errors_as_step6` that is not `true`.
- Wall time per comparison and peak memory if you have it.

Nothing here changes the PR. Whether the proposal goes to the PR is the owner's decision, and then
the reviewer's.
