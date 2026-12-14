# H100 handoff: SageAttention audit of the Vidu S3 engine (RFC #1015 row 23), 2026-12-14

## Why

RFC RL-Align/RL-Kernel#1015 row 23 (`sage_attention_audit`). On compute capability 9.0 the released
engine runs attention with `sageattn_qk_int8_pv_fp8_cuda_sm90` (INT8 Q/K per thread, FP8 PV,
`smooth_k`, one sequence per call); B200 takes FlashAttention instead, so **only H100 can run the
real kernel**. The gate `benchmarks/vidu_s3/row23_sage_audit.py` pins what the engine does, checks
the INT8 quantisers bit for bit against an independent PyTorch statement
(`benchmarks/vidu_s3/sage_reference.py`), and audits the SM90 kernel: determinism, error against an
exact fp64 attention (and against the dequantised-attention bound), and the row / length
invariances the strict profile needs, which are *reported* (Sage is an audit and performance arm,
never strict). Row 46 uses the same numbers.

**Code:** `<RLK>` = RL-Kernel at this README's commit. **Scripts:** use only
`h100-handoff/rfc1015-23-sage-20261214/scripts/{stage.sh, check.py, collect.py}`.

## Needs

* **1 idle H100** (compute capability 9.0; the stage refuses anything else with exit 97).
* The CPython 3.14 environment and the released-code checkout of the **row 40 handoff**:
  `<NATIVE_DIR>/env` and `<NATIVE_DIR>/upstream` (stage `e0` of
  `h100-handoff/rfc1015-40-native-20261213`, no GPU, about a minute with a warm cache). They hold
  SageAttention 2.2.0 and flash-attn 2.8.3; the gate itself imports no RL-Kernel package.
* **No weights, no network at run time, no token.** Inputs are random BF16 tensors.
  `<NATIVE_DIR>` stays outside the checkout and outside `OUT`.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 NATIVE_DIR=<NATIVE_DIR> bash <RLK>/h100-handoff/rfc1015-23-sage-20261214/scripts/stage.sh g0
```

`GPUS=<id>` picks the GPU by `nvidia-smi` index (default 0). `VS3_LOCAL_TMP=<node-local dir>` sets the
temp / Triton cache location. The stage runs the gate twice, each in its own process, then prints
`GATE ...` lines and `STAGE g0 PASS|FAIL` into `<OUT>/g0-<TAG>/verdict.txt`. Cap: **30 min**
(B200 takes about 20 s for the sections that run there; the kernel section adds a few shapes).
If the cap is hit, stop and report it as not finished; do not rerun with other settings.

## Pass gate

`STAGE g0 PASS`: both repeats pass every gated check of the gate (quantiser codes and scales bitwise,
pin, kernel deterministic), the real SM90 kernel section ran (`sm90_real_kernel`), and the two repeats
agree. The `NOTE` lines (kernel error magnitudes, which invariances hold) are the audit result and
are not gated. If a quantiser check fails on H100 and not on B200, that is a finding: keep the logs,
do not edit anything.

## Collect and send back

```bash
python3 <RLK>/h100-handoff/rfc1015-23-sage-20261214/scripts/collect.py <OUT>/g0-<TAG> <RESULTS>/g0-<TAG>
```

Commit `<RESULTS>` on a results branch `handoff/h100-rfc1015-23-results-20261214` (one commit, signed
off, no AI attribution lines). `collect.py` copies only `.json` / `.log` / `.txt`, replaces checkout,
run, home and environment paths, masks host lines, GPU UUIDs, PCI ids and private IPs, and refuses any
file that still holds a value of `<run>/.private`. Nothing weight-derived exists in this stage.
If it prints `REFUSED`, fix nothing by hand: report which file.

## B200 reference

The sections that run on any GPU (pin, 24 quantiser checks, sharing, BF16 FlashAttention baseline)
pass 43 of 43 gated checks on B200 (`reference/b200-reference.json` lists their names). The SM90
kernel section has no B200 reference; its code path was dry-run on B200 with the kernel replaced by
the dequantised reference (`--kernel-stub`; `check.py` refuses a stub report).
