# H100 handoff: Vidu S3 operator provenance trace (RFC #1015 row 04), 2026-12-16

## Why

RFC RL-Align/RL-Kernel#1015 row 04 (`runtime_operator_trace`, PR #1172): a record of which operator
actually ran, per chunk, step and layer, for a strict Vidu S3 rollout. The gate
`benchmarks/vidu_s3/row04_operator_trace_gate.py` runs strict FA4 joint attention and the strict Pro MoE
on tiny fixtures of Avatar-Mini, Editing-Mini and Avatar-Pro and checks that tracing changes no byte,
that the trace covers every chunk, step and layer, that attention is labelled strict FA4, that the
strict profile has no fallback, that the MoE records its selected experts, that a golden run is labelled
golden, and that the strict profile refuses a SageAttention label. B200 passes 21 of 21. The H100 run
shows the same labels on SM90, where FA4 and the strict MoE take Hopper code paths.

**Code:** `<RLK>` = RL-Kernel at this README's commit (PR #1172's single commit on the #1161 head).
**Scripts:** use only `h100-handoff/rfc1015-04-trace-20261216/scripts/{stage.sh, check.py, collect.py}`.

**Environment:** the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1, `nvcc`
and `ninja` on `PATH`) with `python` on `PATH`. The stage builds the CUDA extension in `<RLK>` (the strict
Pro MoE needs `vidu_router_topk`, as in the earlier Vidu H100 stage `s0`); it writes only untracked build
outputs there.

## Needs

* **1 idle H100** (compute capability 9.0; any other GPU exits 97). No weights, no network, no token.
* `<OUT>` outside the checkout.

## Stage

| Stage | What | Hardware | Expected | Cap |
|---|---|---|---|---|
| **g0** | build `_C`, env report, 11 CPU unit tests, the gate twice in separate processes | 1 H100 | 5-15 min (B200: build 144 s, tests 6 s, gate 15-20 s each) | 45 min |

If the stage hits its cap, stop it, keep the logs and report it as not finished. Do not rerun with other
settings. A build failure is a finding: keep `build.log` and change nothing.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 bash <RLK>/h100-handoff/rfc1015-04-trace-20261216/scripts/stage.sh g0
```

`GPUS=<id>` picks the GPU by `nvidia-smi` index (default 0). `MAX_JOBS=<n>` caps the build (default 16).
`VS3_LOCAL_TMP=<node-local dir>` sets the temp and Triton / Inductor cache location (default `/tmp`). The run
prints `GATE ...` lines and `STAGE g0 PASS|FAIL` into `<OUT>/g0-<TAG>/verdict.txt`.

## Pass gate

`STAGE g0 PASS`: the build exits 0 and the in-tree extension has `vidu_router_topk`; the 11 unit tests
pass; both gate repeats exit 0, run on compute capability 9.0, pass every gated check (21 of 21), have
every check name of the B200 reference, and agree on every verdict and on the 3 trace digests. Whether the
H100 digests equal the B200 ones, the build time and the gate seconds are `NOTE` lines, never gated. A
failing check on H100 that passes on B200 is a finding: keep the logs and change nothing.

## Collect and send back

```bash
python3 <RLK>/h100-handoff/rfc1015-04-trace-20261216/scripts/collect.py <OUT>/g0-<TAG> <RESULTS>/g0-<TAG>
```

Commit `<RESULTS>` on a results branch `handoff/h100-rfc1015-04-results-20261216` (one commit, signed off,
no AI attribution lines). `collect.py` copies only `.json` / `.log` / `.txt`, replaces checkout, run, home
and environment paths, masks host lines, GPU UUIDs, PCI ids and private IPs, and refuses any file that
still holds a value of `<run>/.private`. If it prints `REFUSED`, fix nothing by hand: report which file
(the build and gate logs may carry warning lines with paths; the reports and the verdict do not).

## Not covered

Correctness of the labelled kernels (earlier rows), the quantized and sparse-attention profiles
(rows 21-22, 46), real weights, and TP / EP layouts.

## B200 reference

`reference/b200-reference.json`: 21 of 21 gated checks, 11 of 11 tests, 3 trace digests, gate about 15 s.
A dry run of the stage from a fresh clone of this commit on B200 (`VS3_DRY_RUN=1` only lifts the
compute-capability refusal there; `check.py` then fails its sm90 gates on purpose) is recorded in the
reply with this branch's SHA.
