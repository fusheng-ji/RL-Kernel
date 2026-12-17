# PR #548: FP32 comparisons rerun with the proposed tolerance (2026-12-17)

**CPU only, no GPU, no training. About 2–3 h at 4 comparisons at a time (each step-6 comparison
took 37–42 min); cap 8 h; resumable. Reads the step-3 tensors; changes nothing in them.**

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
   - If the run is stopped (window end, cap, node loss), continue later in the same out
     directory with `RESUME=1`. Finished comparisons are kept and only the missing ones run.
     `compare_fixed` writes its output only when it finishes, and never overwrites one.
4. Hand back: commit `<results>/tolerance-rerun` (all `.json`, `.log`, `.rc`, `.seconds`,
   `SUMMARY.md`, `summary.json`, `steps.txt`, `commit.txt`, `jobs.txt`) and the selftest output.
   - Put it on a new branch `handoff/h100-pr548-tolerance-rerun-results-20261217`, on top of this
     handoff branch.
   - Redact cluster, partition, job and node names, paths, usernames and emails first.
   - The push needs the owner's OK.

## Gates and defaults

| Gate | Default action |
|---|---|
| Selftest does not end in `PASS` | Stop. Report the selftest output. Do not run step 3. |
| `<src>` is not at `0f2cc3e05` or not clean | The runner exits 2 before any work. Fix the checkout; do not edit the runner. |
| Free host memory < 96 GB, or < 16 cores | `JOBS=2` (about 4–5 h). Below 48 GB: `JOBS=1`. |
| ≥ 32 cores and ≥ 160 GB free, and < 3.5 h left in the window | `JOBS=6`. |
| The window ends before `DONE` | Stop the run (Ctrl-C or `kill` the runner; tensors are only read). Hand back the partial out directory. Next window: same command with `RESUME=1`. |
| A comparison's `.rc` is 124 (cap) | Same as the window end. On resume, `CAP_COMPARE=10800`. |
| A `.rc` is 1 and `<name>.json` exists | That comparison ran and failed: a finding. Do not rerun it. Report its `failures`. |
| A `.rc` is not 0 and there is no `<name>.json` | An error. Report the last 30 lines of `<name>.log`. Retry once with `RESUME=1`; if it fails again, stop. |
| `same_errors_as_step6` is not `true` for any comparison | A finding: the inputs differ from step 6. Report it; do not rerun. |
| Any result differs from the expected table below | A finding. Report it as it is; nothing is to be tuned or rerun. |

## Expected results

Megatron and DeepSpeed should give the same numbers (they did in step 6 and in the diagnosis).
Everything below is per engine. "Tol" is `max_tolerance_ratio` in the summary's rule entries; it
must be < 1. The expected values come from the diagnosis `c18e4bb3f`, which scored the step term
with |update| instead of `lr * |d|`. Those two scales are equal at step 0, so tol should be within
about ±0.1 of the value shown.

| Comparison (`<engine>-fp32-...`) | Verdict | `explained_updates` (tensor: tol) | `explained_scalars` (ulps) |
|---|---|---|---|
| `actor-tp2` | PASS | none | none |
| `actor-tp4` | PASS | L17 post_attention_layernorm (step 0): 0.50 | none |
| `actor-tp-comparison` | PASS | L17 post_attention_layernorm (step 0): 0.50 | none |
| `critic-tp2` | PASS | L29 input_layernorm (0): 0.49; L32 k_norm (0): 0.43; L30 input_layernorm (1): 0.50 | `0/loss` 5.00; `0/grad_norm` 5.27 |
| `critic-tp4` | PASS | L29 input_layernorm (0): 0.49; **L6 gate_proj (0): 0.50**; L26 input_layernorm (1): 0.50 | `0/grad_norm` 4.28 |
| `critic-tp-comparison` | PASS | **L6 gate_proj, L3 up_proj, L6 q_proj** (0): 0.50 each; L32 k_norm (0): 0.46; L26, L30 input_layernorm (1): 0.50 | none |
| BF16 (6, carried over) | 5 FAIL, `megatron-bf16-critic-tp2` PASS | not rerun | not rerun |

Scalar ulps are exact (the same arithmetic as the diagnosis): expect them to ±0.01. `failures`
must be empty for all 12 FP32 comparisons. In step 6, the bold tensors were the ones the
weight-only rule rejected (8.31, 6.87, 7.32 and 5.83 weight ulps).

## Why there is no diagnosis script in this handoff

The step-6 diagnosis reproduced the *old* rule to show where it fails. Here the measurement is the
proposed `compare_fixed` itself. For every tensor it uses, it writes `max_tolerance_ratio`,
`max_residual_ulps` and the worst element, and `summarize_rerun.py` carries them into the
summary. Running the old diagnosis against the new code would only re-measure the old rule.

## What to report

- Selftest result. `run_rerun.sh` exit code, and every `.rc` (0 = passed, 1 = failed or error;
  the `.log` tells which).
- `SUMMARY.md`: PASS/FAIL per comparison. Expected: all 12 FP32 PASS, and BF16 as in step 6
  (5 FAIL, 1 PASS).
- Any `same_errors_as_step6` that is not `true`.
- Wall time per comparison and peak memory if you have it.

Nothing here changes the PR. Whether the proposal goes to the PR is the owner's decision, and then
the reviewer's.
