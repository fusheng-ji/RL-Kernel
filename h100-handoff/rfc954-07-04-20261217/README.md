# H100 handoff: Qwen3.8-27B fixtures and operator trace, RFC #954 rows 07 and 04 (2026-12-17)

## Why

RFC RL-Align/RL-Kernel#954 (Qwen3.8-27B WS1 kernel roadmap). Row 07 `fixtures`: the first 4 and 8 layers of the released
checkpoint, rebuilt from a committed per-tensor SHA-256 record. Row 04 `operator_trace`: a per-layer trace of what runs
on the train and rollout sides, and a strict check that fails on a missing operator or field. Both are data and
bookkeeping: no RL-Kernel kernel is exercised, **nothing is compiled**, and no bit claim is made.

| Check | Where |
|---|---|
| all 109 slice tensors of the real checkpoint re-hash to the committed values | `tests/models/qwen3_5/test_fixtures.py` |
| `l4` and `l8` load into transformers' `Qwen3_5ForCausalLM` with no missing or unexpected key; logits finite | same file |
| `l4` and `l8` rebuild byte for byte; a forward, backward, prefill, chunked prefill and decode run records every operator site; a strict check of that trace fails (native code declares no accumulator or split policy) | `run.sh` S2 |

**Missing, stated plainly**

* The traced run is transformers' reference code, not VIME / Megatron or vLLM.
* Fixtures are not full-model evidence.

**Code.** `<RLK>` is RL-Kernel at the parent of this handoff's commit, `acb8fe788898bc077809669008f2078961dee6eb`:
`test-qwen38-27b` plus PR #1116 (head `c653b183d`) plus the row 07 and row 04 commits.

**Checkpoint.** `Qwen/Qwen3.8-27B` (public, Apache-2.0) at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. Only
`model.safetensors.index.json` and shards 1, 2, 3, 16 and 18 are read (about 17 GB). Use an existing copy at that
revision if there is one; otherwise, into its own new directory:

```bash
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir <CKPT> \
  --include model.safetensors.index.json 'model-0000[123]-of-00018.safetensors' 'model-0001[68]-of-00018.safetensors'
```

The downloaded files are data; run nothing from that directory. Every slice tensor is hashed against the committed
record, so a wrong copy fails.

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | environment check | 1 H100 | 2 min |
| **S1** | `tests/models/qwen3_5` with the real checkpoint | 1 H100 | 15 min |
| **S2** | rebuild `l4` and `l8`, trace, strict check | 1 H100 | 15 min |

Book 45 minutes on one card with 96 GB of host memory. `run.sh` writes about 19 GB under node-local `/tmp` and removes
it.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* One rerun at most, only for a start-up failure outside the arm (a node that never became ready, an out-of-memory kill
  of the step itself), with the same SHA, `run.sh` and settings except the step memory. Keep the first attempt unedited
  with a `REASON.txt`.
* Push only the results branch `handoff/h100-rfc954-07-04-results-20261217`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<CKPT>`, `<OUT>`, `<ENV>` or `<HOME>` (tracebacks,
  `env.txt` and the `materialize` / `trace` logs can print them; `junit.xml` has a `hostname` attribute).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> rev-parse HEAD` must print `acb8fe788898bc077809669008f2078961dee6eb`; stop if it does not.

**GPU pinning.** Export `CUDA_VISIBLE_DEVICES=<one idle GPU of the allocation>` before `run.sh`.

**Environment.** The same H100 RL-Kernel environment as the earlier rounds (torch 2.13.0+cu130). It needs a
`transformers` with `qwen3_5` (5.2 or later) and `safetensors`; S0 stops being meaningful without them, so report that
instead of installing.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-07-04-20261217
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect acb8fe788898bc077809669008f2078961dee6eb
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-07-04-20261217/run.sh > <OUT>/run.sh
export CUDA_VISIBLE_DEVICES=0            # one idle GPU
bash <OUT>/run.sh <RLK> <CKPT> <OUT>/run > <OUT>/run.log 2>&1
```

## Expected results

**Pass**

* S0: `env rc=0`; `capability (9, 0)`; `tree-before.txt` and `tree-after.txt` empty.
* S1: `0 failed`, `0 errors`; **54 passed**, no skips.
* S2: `materialize_l4 rc=0`, `materialize_l8 rc=0` (56 and 109 tensors verified); `trace_l4 rc=0`, `trace_l8 rc=0` with
  `absent_sites=0 unexpected=0`; `strict_l4` and `strict_l8` **rc=1** with `OperatorTraceError`.
