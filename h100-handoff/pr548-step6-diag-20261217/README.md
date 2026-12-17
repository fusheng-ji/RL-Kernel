# PR #548 step 6, open item B: rule-tolerance diagnosis on the kept H100 tensors (2026-12-17)

**CPU only, no GPU, no training. About 30 min, cap 2 h. Reads the step-3 tensors; changes nothing.**

## Why

In the step-6 report-only run, one FP32 update tensor over its bound was *not* explained by the
PR-head rule: `0/update/model.layers.6.mlp.gate_proj.weight` in the FP32 critic TP4 runs (8.3 ulps
at element 16969331). The FP32 critic rows also have `0/grad_norm` (1.73x / 1.41x) and `0/loss`
(1.19x) over their bounds.

Hypothesis, from local data only:
- **gate_proj:** the rule's tolerance is 2 FP32 ulps *of the weight*, but the AdamW step is
  itself computed in FP32, and its rounding scales with |update| (~lr = 1e-5), not with |weight|.
  At element 16969331 the checkpoint weight is −2.77e-6, so the update is as large as the weight.
  - Evidence: a simulation on the real L6 gate_proj weights, two FP32 AdamW steps whose only
    difference is the gradient, scored with the rule's own formula. It gives up to 7.9 ulps on
    CPU and 7.4 ulps on a B200 GPU on hundreds of tiny-weight elements, with nothing wrong.
  - A tolerance of 2 ulps of the weight + 4 ulps of |update| passes all of them (max 0.79).
- **loss / grad_norm:** loss 2.33 differs by 5 FP32 ulps and grad_norm 357 by 5 ulps, both about
  5e-7 relative, the same as the critic values. The bounds are the 1e-6 floor (the HF control
  matched the loss bit for bit) and about 3 ulps for grad_norm. Clipping divides the common shift
  out: `clipped_norm` agrees to 5e-8 relative.

This run checks the hypothesis on the real tensors.

## What runs

`run_diag.sh` calls `diagnose_rule_tolerance.py` for every FP32 comparison of step 3, both engines:
- candidate vs HF FP32 reference: actor TP4, critic TP2, critic TP4;
- TP2 vs TP4: actor, critic (step 6 ran these without the rule).

For each update tensor the comparison lists as over its bound, it:
1. reproduces the PR-head rule (`compare_fixed.explained_update`) and checks it against the step-6
   record;
2. reports the elements over 2 ulps, with their |weight| and |update|;
3. applies a tolerance of 2 ulps of the weight + K ulps of |update|, for K = 2, 4 and 8.

It also prints loss, grad_norm and clipped_norm of both runs in FP32 ulps. Tensors are read
through `fixed_contract.read_tensor` (SHA-256 checked); the checkpoint is verified against the PR's
manifest.

## Hardware and inputs

- Any node that sees the step-3 result directory, the frozen reference and the Qwen3-8B
  checkpoint. The idle H100 node is fine; GPUs are not used (`CUDA_VISIBLE_DEVICES=""`).
- 8 CPU cores, 32 GB host memory, < 1 GB new disk.
- `<src>`: the same clean checkout at `c54fe2fb` as step 3. Trainer environment: the same one.

## Steps

1. Check out this handoff branch; `<handoff>` = `h100-handoff/pr548-step6-diag-20261217`.
2. Selftest, about 2 min, needs the checkpoint only:
   `PYTHONNOUSERSITE=1 PYTHONPATH=<src> <trainer-python> <handoff>/selftest_rule_tolerance.py <checkpoint>`
   It must end with `PASS`. If it does not, stop and report.
3. Run, cap 2 h:
   `timeout 7200 bash <handoff>/run_diag.sh <src> <trainer-python> <checkpoint> <ref> <results>/candidate-report-only <results>/diag-rule-tolerance`
   `<ref>` is the reference run directory step 3 used. Each comparison takes a few minutes; most of
   that is the checkpoint check.
4. Hand back:
   - commit `<results>/diag-rule-tolerance/` (JSON, logs, `steps.txt`, `commit.txt`) and the
     selftest output to a new results branch `handoff/h100-pr548-step6-diag-results-20261217`;
   - `git commit -s`, no `*.pt`, with the same redaction as step 6 (hostnames, paths, job ids,
     GPU UUIDs);
   - do not push; send the branch and SHA to the coordinator.

## Reruns

Only for infrastructure failures (killed process, I/O error): rerun the same command once into a
new `<out dir>`. A nonzero rc from the script itself (for example a SHA-256 mismatch) is a result:
report it, do not rerun.

## Reading the result (for the PR author)

- `reproduces_explained_update` and `matches_step6_record` must be true everywhere.
- Hypothesis confirmed if the gate_proj elements over 2 ulps all have |weight| of order 1e-5 or
  less and `step_term_k4_passed` is true, while the other update tensors pass already.
- For the TP comparisons, the same fields say whether the rule (with or without the step term)
  would explain the FP32 TP2-vs-TP4 update failures.
