# Trajectory-gated acceptance of kernels

This directory decides whether a new kernel, written by an agent or by hand, may be *reviewed*. It
does not write kernels, does not register them and does not merge anything. The first target is
`qk_norm_split_rope`: RMSNorm on the queries and keys followed by a split rotary embedding,
forward and backward. [`SPEC.md`](SPEC.md) is what the author of a candidate works from.

Operator checks alone are not enough for a multi-step sampler. A kernel can be closer to the
exact result than the one in use and still change every step of a recorded trajectory. The gate
therefore replays sealed trajectories (`rl_engine.contracts.trajectory`) with the candidate
bound into the model and requires equal bits.

## Parts

| File | Role |
| --- | --- |
| `problem.py`, `golden.py` | parameter sets, pinned arithmetic and inputs; FP32 golden |
| `cases.py` | `tests.json` (operator tests and regression case) and the checks every case is judged by |
| `evaluate.py` | the judge; never imports candidate code |
| `worker.py` | the process that does |
| `audit.py`, `witness.py` | source policy and integrity manifest; witnessed dispatch |
| `mini_dit.py` | synthetic trajectory target (CPU or GPU) |
| `faults.py` | deliberately bad candidates and the stage that has to stop each |
| `baselines/` | hand-written Triton kernel, CPU fixture (`hostkernel.py`), their `tests.json` |

## Stages

The first failure rejects. The integrity manifest (evaluator, trajectory contract, thresholds,
references, the submitted files) is compared before the first stage and after every stage.

1. **build**: copy to a sandbox, audit the source, compile with a small call.
2. **witness**: for every held-out call, the launches seen by Triton's hook must be the declared
   kernels, the device kernels recorded by CUPTI must be the same ones, and no other tensor op
   may compute anything.
3. **operator**: forward and backward against the FP32 golden under the WS1 tolerances; bitwise
   repeat, batch composition, batch order, token order and sequence split.
4. **trajectory**: forced and free-running replay, equal bits, dispatch checked at every step.
5. **tests**: the candidate's own `tests.json`. Its operator tests cover every check for every
   parameter set and pass; its regression case passes on the candidate and fails on the broken
   kernel it names (`faults.BROKEN`, built by the judge). A missing or incomplete file is already
   rejected at **build**. The report lists which case fails on which broken kernel.
6. **timing**: candidate, hand-written and eager PyTorch, two rounds in opposite order. A
   candidate is rejected here only if the timed results differ from the judged ones. Being slower
   is reported, not rejected.

An accepted candidate gets `report.json` and `candidate.patch`, which adds the unregistered
kernel, its `tests.json` and a pytest file that runs both the cases and the broken kernel.

## What the gate claims

* Two references are kept apart. Accuracy is measured against the FP32 golden. The trajectory is
  compared with the pinned arithmetic of the current kernels; a difference there means "not the
  same bits", not "worse".
* The LTX-2.5 parameter sets have operator evidence only; no LTX trajectory target exists yet.
  `mini_dit` is synthetic and is evidence for no model.
* The weight gradients are checked for accuracy and repeatability, not across splits.

## Trust boundary

Candidate code runs in its own process, without network and with all protected paths mounted
read-only if the host allows user namespaces (`isolation` in the report). Python audit events and
hashes are checked in any case. The launch hook and the timer live in the candidate's process, so
a hostile candidate that got past the source audit could try to forge them. The gate is built
against shortcuts and mistakes. It is not a sandbox for malicious code, and a person reads the
patch before it goes anywhere.

Give the held-out seed and the target list as files outside the checkout. The report stores only
the seed's hash.

## Use

A candidate is a directory with `kernel.py`, `candidate.json` and `tests.json`.

```bash
python -m rl_engine.validation.kernel_agent.evaluate CANDIDATE --out OUT \
  --references REFERENCES --heldout-seed-file SEED --targets TARGETS.json
python -m rl_engine.validation.kernel_agent.evaluate --selfcheck --out OUT \
  --references REFERENCES --heldout-seed-file SEED --targets TARGETS.json
```

`TARGETS.json` is a list such as
`[{"factory": "rl_engine.validation.kernel_agent.mini_dit:mini_dit", "options": {"seed": 1}}]`.
References are captured on first use and belong to one evaluator and one environment.

`--selfcheck` judges the correct kernel and the ten bad ones and fails unless each stops at its
stage. The table of stages (`faults.EXPECTED_STAGE`) holds for targets that call the kernel at most
40 times per shape: the two `cached_*` kernels start to return stored results after that, so a longer
replay stops them before the timing does. For a full model run `--selfcheck --only good last_bit`.
