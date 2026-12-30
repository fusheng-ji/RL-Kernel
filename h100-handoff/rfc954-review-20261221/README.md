# H100 handoff: RFC #954 review follow-up, 15 new PR heads (2026-12-21, heads updated 2026-12-30)

## Why

The review fixes of RFC RL-Align/RL-Kernel#954 moved 15 PR heads, so their H100 results no longer match the code. This
run repeats each row's earlier H100 round at the new head. `run.sh` takes the `run.sh` of that earlier round from its
handoff commit, unchanged except for the pinned SHA (and, for rows 08/10/11/24, which shared one script, the single test
file of the row). Each arm builds its own detached worktree at the exact PR head.

| Arm | PR | Head |
|---|---|---|
| 18 | #1144 | `d2d86c48b` |
| 19 | #1145 | `19f5bd894` |
| 20 | #1146 | `f6393f00a` |
| 21 | #1147 | `6363640e1` |
| 23 | #1148 | `0d49f788e` |
| 22 | #1150 | `71edf25ae` |
| 08 | #1151 | `29caef3b3` |
| 10 | #1152 | `4ba5c4117` |
| 11 | #1153 | `f904c28ab` |
| 24 | #1154 | `4759ab0ad` |
| 12 | #1162 | `be4ff9c44` |
| 14 | #1190 | `32241ea37` |
| 04 (covers 07) | #1194 (and #1193) | `d86904529` |
| 03 (run separately) | #1195 | `1283ec038` |

Arm 04 compiles nothing: its head contains #1193's head `9d0b40e0a`. No checkpoint is needed except for arm 04.

**Arm 04 changed on 2026-12-23 and can run alone, first.** The reviewer of #1194 asked for the Megatron and vLLM traces
of `l4` on one H100 (family coverage, absent sites, strict reject). The arm now uses the `run.sh` of
`handoff/h100-rfc954-04-engine-20261217` (`190c7929a`), which contains the earlier rows 07/04 steps plus those engine
traces, so that handoff needs no run of its own. `run.sh` here only replaces its test path: the tests moved to
`tests/models/qwen3_8/`. A B200 dry run of this arm at its new head gave every line expected below.

**Update of 2026-12-30.** A review round moved the heads of arms 18, 20, 21, 23, 22 and 04 and of row 14, which joins
this package as arm 14 (its earlier round: `fc6a89d9d`; `run.sh` also places that round's `measure.py`). The native
bindings now check sequence bounds, slots and devices before a launch, a D256 attention call copies its page table, and
the trace loader rejects rows without a positive call count. No kernel changed.

## Hardware and time

| Part | Hardware | Booking |
|---|---|---|
| arms 18-14 | 1 H100, 256 GB host memory | 3.5 h |
| arm 04 | 1 H100, 96 GB host memory, the container image of the row 03 round | 1 h |
| arm 03 | 1 H100, 64 GB host memory, the container image of the row 03 round | 30 min |

The skips in arms 18-23 and 22 are two-GPU tests. A B200 dry run on 2026-12-30 ran the arms whose head moved (18, 20,
21, 23, 22, 14, 04) with this `run.sh` and gave the totals below, except where the table names an H100 difference; the
other arms are unchanged since the earlier dry runs. The B200 dry run of all twelve arms (first-round heads) took 32 minutes with `ninja` on `PATH` (builds included), host peak 61 GiB. Without
`ninja` each of the twelve builds takes about 15 minutes instead of 1: book 5.5 h. `MAX_JOBS=32`; a smaller step memory cap
has killed this build before.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds (torch 2.13.0+cu130, CUDA 13.0 with
`CUDA_HOME` set to it, Triton 3.7.1, `ninja` on `PATH`). Install nothing. One idle GPU:
`export CUDA_VISIBLE_DEVICES=<gpu>`; no two-node pairs.

**Checkpoint (arm 04).** `Qwen/Qwen3.8-27B` at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, the same copy as the
rows 07/04 round (index plus shards 1, 2, 3, 16, 18; download command in the README of `190c7929a`). The files are data; run nothing from that directory.

## Checkout and run

```bash
cd <REPO>
R=https://github.com/fusheng-ji/RL-Kernel.git
git fetch $R \
  rfc954/row18-gdn-causal-conv rfc954/row19-gdn-gates-l2norm rfc954/row20-gdn-recurrence \
  rfc954/row21-gdn-backward-pr rfc954/row23-gdn-state-lifecycle-pr rfc954/row22-gdn-gated-norm \
  rfc954/row08-embedding-v248320 rfc954/row10-dense-gemm-shapes rfc954/row11-swiglu-ffn-17408-pr \
  rfc954/row24-lm-head-selected-logp-pr rfc954/row12-qk-rmsnorm-d256 rfc954/row07-fixtures \
  rfc954/row04-operator-trace rfc954/row03-framework-support-gate rfc954/row14-attention-core-d256 \
  handoff/h100-rfc954-18-20261214 handoff/h100-rfc954-19-20261214 handoff/h100-rfc954-20-20261214 \
  handoff/h100-rfc954-21-triton-20261214 handoff/h100-rfc954-22-20261214 handoff/h100-rfc954-23-20261215 \
  handoff/h100-rfc954-10-11-08-24-tip-20261215 handoff/h100-rfc954-12-20261215 \
  handoff/h100-rfc954-04-engine-20261217 handoff/h100-rfc954-03-20261217 handoff/h100-rfc954-14-20261217
git fetch $R handoff/h100-rfc954-review-20261221
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-review-20261221/run.sh > <OUT>/run.sh

# arm 04, from the batch shell of its own one-GPU allocation (it starts a container step with srun)
CKPT=<CKPT> SQSH=<WORK03>/vime.sqsh bash <OUT>/run.sh <REPO> <WORK> <OUT>/arms 04 > <OUT>/run04.log 2>&1

# arms 18 ... 14, one allocation
bash <OUT>/run.sh <REPO> <WORK> <OUT>/arms 18 19 20 21 23 22 08 10 11 24 12 14 > <OUT>/run.log 2>&1

# arm 03: the row 03 script at the new head; <WORK03> may be the earlier one (it keeps vime.sqsh)
git worktree add --detach <RLK03> 1283ec038
git show 12be80c16:h100-handoff/rfc954-03-20261217/run.sh > <OUT>/run03.sh
bash <OUT>/run03.sh <RLK03> <WORK03> build > <OUT>/build03.log 2>&1     # CPU with network; reuses an existing image
bash <OUT>/run03.sh <RLK03> <WORK03> gate  > <OUT>/gate03.log 2>&1      # starts its own container step on the H100
```

`<WORK>` must be empty and must not lie inside `<OUT>`.

## Expected results

Every arm prints its HEAD; it must start with the SHA in the table. `build rc=0`, and `tree-before.txt` /
`tree-after.txt` are empty.

| Arm | Expected on H100 |
|---|---|
| 18 | S1 28 passed, 1 skipped; S2 35 passed |
| 19 | S1 25 passed, 1 skipped; S2 35 passed |
| 20 | S1 31 passed, 1 skipped; S2 35 passed |
| 21 | S1 38 passed, 1 skipped; S2 125 passed, 3 skipped |
| 23 | S1 10 passed; S2 163 passed, 4 skipped |
| 22 | S1 30 passed, 2 skipped; S2 107 passed, 73 skipped, **7 failed** (known: `libnvrtc.so.12` lookup in `test_reproducible_norm.py`) |
| 08 | S1a and S1b 7 passed |
| 10 | S1a 130 passed, 11 skipped, **4 xfailed** (the `cublaslt_nosplitk` N=48 cells, `failed` before this head); S1b 91 passed, 54 skipped |
| 11 | S1a 18 passed; S1b 9 passed, 9 skipped |
| 24 | S1a and S1b 13 passed |
| 12 | S1 46 passed; S2 about 150 passed, 73 skipped, **10 failed** (7 NVRTC as in arm 22, 2 preprocess tests that need `transformer_engine`, `test_registry_dispatches_rms_norm`) |
| 14 | S1 60 passed; S2 `rc=0`, every bit check `True`; S3 1000 passed, 182 skipped, **4 failed** (2 in `tests/runtime/test_attention_dispatch.py`, 2 preprocess tests that need `transformer_engine`), as before plus the 2 new tests; B200: 998 passed, 186 skipped, 2 failed |
| 04 | S1 85 passed; S2 both fixtures materialize and trace (290 / 565 records); S3 every `meg_*` and `vllm_*` `rc=0` with `absent_sites=0 unexpected=0`, B200 counts Megatron 116 / 226 and vLLM 174 / 339; every `strict_*` exits 1 as intended; backward records carry no `kernel_id` (58 on `l4`, 113 on `l8`, reference and Megatron), so strict also lists it as missing there. A different record count is a finding to report |
| 03 | every step `rc=0`, `gate status=0`; `vime_converters` 60, `output_gate` 50, `gdn_decode` 4 passed, `gdn_module` 27 passed 1 skipped |

The numbers marked for H100 are derived from the earlier H100 rounds plus the new tests; the B200 dry run gives the same
totals where the hardware does not differ. A different number is a result, not a reason to change anything. One B200
run of the row 03 gate ended with status 1 because a VIME converter test hit its own 120 s subprocess timeout; if that
happens, report it as it is.

## Rules

* Report failures as they are: keep the logs, change nothing, do not loosen a check.
* One rerun at most per arm, only for a start-up failure outside the tests (a killed build, a node that never became
  ready, an out-of-memory kill of the step), with the same SHA and settings except the step memory. Keep the first
  attempt unedited with a `REASON.txt`. `run.sh` takes arm names, so only that arm is repeated (use a new `<WORK>`).
* Push only the results branch `handoff/h100-rfc954-review-results-20261221`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<REPO>`, `<WORK>`, `<OUT>`, `<CKPT>`, `<ENV>` or `<HOME>`
  (`env.txt`, `tests.txt`, `build.log` print them; `junit.xml` has a `hostname` attribute).
* Commit with `git commit -s`. No AI attribution lines.

## Return

Per arm under `results/<arm>/`: `S0/` (`env.txt`, `gpus-before.txt`, `head.txt`, `tree-before.txt`, `tree-after.txt`, the
redacted last 3 lines of `build.log`), each step's `tests.txt` and redacted `junit.xml`; for arm 04 also the
`S2` and `S3` files (never `logs/`, which prints host names and addresses); for arm 03 `gate.log`, `build.log` and `<WORK03>/out/*.log`
(never the image or the checkpoint files). Plus `results/RESULTS.md` with one row per arm and step (passed / skipped /
failed), the first line of every failure and every unexpected skip.
