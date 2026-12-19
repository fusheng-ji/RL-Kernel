# Trajectory-gated acceptance of generated kernels

This directory decides whether a kernel written by an agent (or by hand) may be *reviewed*. It
does not write kernels, does not register them and does not merge anything. The first target is
`qk_norm_split_rope`: RMSNorm on the queries and keys followed by a split rotary embedding,
forward and backward.

Operator checks alone are not enough for a multi-step sampler. A kernel can be closer to the
exact result than the one in use and still change every step of a recorded trajectory. The gate
therefore replays sealed trajectories (`rl_engine.contracts.trajectory`) with the candidate
bound into the model and requires equal bits.

## Parts

| File | Role |
| --- | --- |
| `tasks/qk_norm_split_rope/` | the task: specification, FP32 golden, SOL-ExecBench definitions and workloads, `trajectory_context.json` |
| `cases.py` | `tests.json` (operator tests and regression case) and the checks every case is judged by |
| `problem.py` | parameter sets, pinned arithmetic, inputs |
| `package.py` | writes the task files, the generator's package and SOL-ExecBench solutions |
| `generator.py` | one bounded, confined, headless `claude` request per candidate |
| `evaluate.py` | the judge; never imports candidate code |
| `worker.py` | the process that does |
| `audit.py`, `witness.py` | source policy and integrity manifest; witnessed dispatch |
| `mini_dit.py` | synthetic trajectory target (CPU or GPU) |
| `faults.py`, `selfcheck.py` | deliberately bad candidates and the stage that has to stop each |
| `baselines/` | hand-written Triton, Triton autotune, CPU fixture |

## Stages

The first failure rejects. The integrity manifest (evaluator, trajectory contract, thresholds,
references, the submitted files) is compared before the first stage and after every stage.

1. **build**: copy to a sandbox, audit the source, compile with a small call.
2. **witness**: for every held-out call, the launches seen by Triton's hook must be the declared
   kernels, the device kernels recorded by CUPTI must be the same ones, and no other tensor op
   may compute anything.
3. **operator**: forward and backward against the FP32 golden under the WS1 tolerances; bitwise
   repeat, batch composition, batch order, token order and sequence split.
4. **trajectory**: forced and free-running replay, strict class, dispatch checked at every step.
5. **tests**: the candidate's own `tests.json`. Its operator tests cover every check for every
   parameter set and pass; its regression case passes on the candidate and fails on the broken
   kernel it names (`faults.BROKEN`, built by the judge). A missing or incomplete file is already
   rejected at **build**. The report lists which case fails on which broken kernel.
6. **timing**: candidate, hand-written, Triton autotune and eager PyTorch, two rounds in opposite
   order. A candidate is rejected here only if the timed results differ from the judged ones.
   Being slower is reported, not rejected.

An accepted candidate gets `report.json` and `candidate.patch`, which adds the unregistered
kernel, its `tests.json` and a pytest file that runs both the cases and the broken kernel.

A task can start from a located mismatch: `mismatch.json` with the step, block, operator and
reproducing command (`package.MISMATCH_REQUIRED`). Only the fields exist so far. Nothing produces
the file, runs its command or checks that a regression case refers to it.

## What the gate claims

* Two references are kept apart. Accuracy is measured against the FP32 golden. The trajectory is
  compared with the pinned arithmetic of the current kernels; a difference there means "not the
  same bits", not "worse".
* `h3_h56_d128_r48` has operator evidence and, with the H3 target, full-model trajectory evidence.
  The LTX-2.5 parameter sets have operator evidence only: there is no LTX model in this
  repository, and their widths are the public code's defaults because the 2.5 header is gated.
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

```bash
python -m rl_engine.validation.kernel_agent.selfcheck --out OUT --references OUT/references \
  --heldout-seed-file SEED --targets TARGETS.json
python -m rl_engine.validation.kernel_agent.generator RUN --cli claude
python -m rl_engine.validation.kernel_agent.evaluate RUN/candidate-1 --out RUN/report-1 \
  --references REFERENCES --heldout-seed-file SEED --targets TARGETS.json
```

`TARGETS.json` is a list such as
`[{"factory": "rl_engine.validation.kernel_agent.mini_dit:mini_dit", "options": {"seed": 1}}]`.

The generator uses the login of the CLI it is given and sets none up. Without one, the request
fails, is written to `generation.json` and counts against the budget. A hand-written directory
with `kernel.py`, `candidate.json` and `tests.json` goes through `evaluate` in the same way.

The formats follow the public documentation of NVIDIA/SOL-ExecBench (Apache-2.0) and
flashinfer-ai/flashinfer-trace; no code was copied from them or from NVlabs/kda. Nothing here
submits anything to a service.
