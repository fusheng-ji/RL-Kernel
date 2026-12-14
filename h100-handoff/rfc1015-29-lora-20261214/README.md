# H100 handoff: Vidu S3 LoRA adapter contract (RFC #1015 row 29), 2026-12-14

## Why

RFC RL-Align/RL-Kernel#1015 row 29 (`lora_adapter_contract`): LoRA on the QKV / proj, dense MLP and
expert linears of the Vidu S3 blocks with **unmerged arithmetic** `y = bf16(x Wᵀ + s·((x Aᵀ) Bᵀ))`
(fp32 intermediate, one rounding, `B = 0` at init so a fresh adapter is bitwise the base), a fail-closed
adapter validator, a trainer forward that equals the rollout forward, a deterministic backward, and an
in-place rollout sync that a CUDA Graph replays. The gate `benchmarks/vidu_s3/row29_lora_gate.py`
checks all of that on Avatar-Mini layers 0 and 23 and Avatar-Pro layers 0 and 1. The fixed-order Triton
GEMM underneath has SM-specific code generation, so Hopper evidence has to come from an H100.

**Code:** `<RLK>` = RL-Kernel at this README's commit (one squashed row 29 commit on the merged
#1043-#1055 stack). **Scripts:** use only
`h100-handoff/rfc1015-29-lora-20261214/scripts/{stage.sh, fetch.py, check.py, collect.py}`.

**Environment:** the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1) with
`python` on `PATH`. Install nothing; `_C` is not needed (the gate and its tests import none of it).

## Needs

* **1 idle H100** (compute capability 9.0; any other GPU exits 97).
* **No weights.** The arithmetic runs on random BF16 bases of the released shapes. The gate also
  compares its derived target set with the released checkpoint's `model.safetensors.index.json`:
  that is two small public files (53 KB: `config.json` and the index of Avatar-Mini BF16 from
  `GensPI/Vidu-S3` at revision `7c4b7ba85b3d`), fetched and verified by `m0` (HTTPS to huggingface.co,
  no token, no GPU, size and SHA-256 pinned). Without network, skip `m0` and leave `META_DIR` unset:
  the stage then runs without that one comparison (2 fewer gated checks) and says so.
* `<META_DIR>` stays outside the checkout and outside `OUT`.

## Stages

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **m0** | fetch + verify the two index files into `<META_DIR>` | any node with network | 5 min |
| **l0** | pytest `tests/models/vidu_s3/test_vs3_lora.py` (9 CPU tests), then the gate twice, each in its own process | 1 H100 | 30 min |

B200 takes about 20 s for the gate and 1 s for the tests; H100 should be similar. If l0 hits its cap,
stop it, keep the logs and report it as not finished. Do not rerun with other settings.

## Run

```bash
RLK=<RLK> OUT=<OUT> TAG=r1 META_DIR=<META_DIR> bash <RLK>/h100-handoff/rfc1015-29-lora-20261214/scripts/stage.sh m0
RLK=<RLK> OUT=<OUT> TAG=r1 META_DIR=<META_DIR> bash <RLK>/h100-handoff/rfc1015-29-lora-20261214/scripts/stage.sh l0
```

`GPUS=<id>` picks the GPU by `nvidia-smi` index (default 0). `VS3_LOCAL_TMP=<node-local dir>` sets the
temp and Triton / Inductor cache location (default `/tmp`). The run prints `GATE ...` lines and
`STAGE m0|l0 PASS|FAIL` into `<OUT>/<stage>-<TAG>/verdict.txt`.

## Pass gate

`STAGE l0 PASS`: the 9 unit tests pass; both gate repeats exit 0 and pass every gated check (272 in
index mode, 271 without it); the GPU is compute capability 9.0; every check the B200 reference has is
present; the CUDA Graph sync checks are among them and pass; the two repeats agree on every verdict
and on the reported merge error. The merge error (adapter folded into `W` and re-rounded, against the
unmerged result) and the gate time are `NOTE` lines, never gated. A failing check on H100 that passes
on B200 is a finding: keep the logs and change nothing.

## Collect and send back

```bash
python3 <RLK>/h100-handoff/rfc1015-29-lora-20261214/scripts/collect.py <OUT>/l0-<TAG> <RESULTS>/l0-<TAG>
python3 <RLK>/h100-handoff/rfc1015-29-lora-20261214/scripts/collect.py <OUT>/m0-<TAG> <RESULTS>/m0-<TAG>
```

Commit `<RESULTS>` on a results branch `handoff/h100-rfc1015-29-results-20261214` (one commit, signed off,
no AI attribution lines). `collect.py` copies only `.json` / `.log` / `.txt`, replaces checkout, run, home
and environment paths, masks host lines, GPU UUIDs, PCI ids and private IPs, and refuses any file that
still holds a value of `<run>/.private`. Nothing weight-derived exists in these stages. If it prints
`REFUSED`, fix nothing by hand: report which file.

## Not covered

A quantized base (rows 21-22), the arithmetic of per-expert LoRA (row 20's grouped GEMM; experts are
checked only for targets, shapes and sync here), and the strict QKV / proj kernels (row 08 supplies the
base GEMM; this gate uses the same fixed-order Triton GEMM as row 17).

## B200 reference

`reference/b200-reference.json`: 272 of 272 gated checks in index mode and 271 of 271 without, 9 of 9
tests, about 20 s. A dry run of both stages from a fresh clone of this commit on B200
(`VS3_DRY_RUN=1` only lifts the compute-capability refusal there; `check.py` then fails its sm90 gate on
purpose) is recorded in the reply with this branch's SHA.
