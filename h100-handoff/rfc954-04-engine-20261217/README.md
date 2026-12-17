# H100 handoff: Qwen3.8-27B engine operator traces, RFC #954 row 04 (2026-12-17)

## Why

RFC RL-Align/RL-Kernel#954 row 04 `operator_trace` (PR #1194). The H100 run of `handoff/h100-rfc954-07-04-20261217`
covered `acb8fe788`, with a trace of transformers' reference code only. Since then:

* `793fd39f0` changes how the reference capture finds the GDN functions on transformers 5.13.1;
* `16836e756` adds the two engine traces the row asks for: `megatron_trace` (one VIME `train_one_step`, forward and
  backward) and `vllm_trace` (vLLM prefill, a later prompt chunk, decode), run inside the VIME image pinned by row 03.

Neither has run on H100. vLLM picks other backends on SM90 than on SM100, so the kernel IDs may differ there; that is
the point of the run. Both traces are data and bookkeeping: **nothing is compiled from RL-Kernel**, no RL-Kernel kernel
is exercised and no bit claim is made.

**Missing, stated plainly**

* One rank; the VIME recipe's TP / PP / CP layout is not traced. vLLM runs without MTP speculation.
* Fixtures are not full-model evidence.

**Code.** `<RLK>` is RL-Kernel at the parent of this handoff's commit, `16836e756` (full SHA:
`git rev-parse FETCH_HEAD~1`).

**Image.** `<SQSH>` is the squashfs the row 03 H100 run built (`<WORK>/vime.sqsh`; `vllm/vime` linux/amd64 manifest
`sha256:a28bef767e066aae285f9f09d9e7fa49d6d8566de906aea2208a35a75d67e373`). If it is gone, rebuild it with that
handoff (`handoff/h100-rfc954-03-20261217`, `run.sh <RLK03> <WORK> build`, about 12 minutes, CPU with network).

**Checkpoint.** `Qwen/Qwen3.8-27B` (public, Apache-2.0, no token) at revision
`37561816e66b5b9153b1b64c10968c18c1e6f4a0`: the weight index and shards 1, 2, 3, 16 and 18 (about 17 GB). The rows
07 / 04 copy was deleted, so download it again, into its own new directory (file names as positional arguments; some
`hf` CLI versions ignore `--include`):

```bash
hf download Qwen/Qwen3.8-27B model.safetensors.index.json \
  model-00001-of-00018.safetensors model-00002-of-00018.safetensors model-00003-of-00018.safetensors \
  model-00016-of-00018.safetensors model-00018-of-00018.safetensors \
  --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir <CKPT>
```

The image and checkpoint are data from outside: the only thing run from them is the image, as a container.

| Step | What | Hardware | Cap |
|---|---|---|---|
| **S0** | environment check | 1 H100 | 2 min |
| **S1** | `tests/models/qwen3_5` with the real checkpoint | 1 H100 | 15 min |
| **S2** | rebuild `l4` / `l8`, reference trace, strict check | 1 H100 | 10 min |
| **S3** | Megatron and vLLM traces in the image, strict check | 1 H100 | 25 min |

Book 60 minutes on one card with 96 GB of host memory. `run.sh` writes about 19 GB under node-local `/tmp` and removes
it.

## Rules

* Clean tree before and after. The GPU is idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing, do not loosen a check.
* One rerun at most, only for a start-up failure outside the steps (a node that never became ready, a container that
  never started, an out-of-memory kill of the step itself), with the same SHA, `run.sh` and settings. Keep the first
  attempt unedited with a `REASON.txt`.
* Push only the results branch `handoff/h100-rfc954-04-engine-results-20261217`: `<OUT>/S0` to `<OUT>/S3`, never
  `<OUT>/logs` (engine logs print host names and addresses), the image or the checkpoint.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<CKPT>`, `<OUT>`, `<ENV>` or `<HOME>` (`env.txt`, the
  `S2` logs and `junit.xml`, which has a `hostname` attribute, can carry them).
* Commit with `git commit -s`. No AI attribution lines.

**Pin check.** `git -C <RLK> log -1 --format=%h --abbrev=9` must print `16836e756`; stop if it does not.

**Environment.** The H100 RL-Kernel environment of the earlier rounds (torch 2.13.0+cu130, `transformers` with
`qwen3_5`) for S0 to S2 and the strict checks; S3 uses only what is in the image.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-04-engine-20261217
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format=%h --abbrev=9      # expect 16836e756
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-04-engine-20261217/run.sh > <OUT>.sh
# in the batch shell of a one-GPU allocation:
bash <OUT>.sh <RLK> <CKPT> <SQSH> <OUT> > <OUT>.log 2>&1
```

## Expected results (B200, for comparison)

* S0: `env rc=0`; on H100 `capability (9, 0)`; `tree-before.txt` and `tree-after.txt` empty.
* S1: `0 failed`, `0 errors`, **63 passed**, no skips.
* S2: `materialize_l4 rc=0`, `materialize_l8 rc=0`; `trace_l4 rc=0`, `trace_l8 rc=0` with `absent_sites=0
  unexpected=0` (290 and 565 records); strict **rc=1**.
* S3: every `meg_*` and `vllm_*` `rc=0`, each with `absent_sites=0 unexpected=0`; B200 counts: Megatron 116 (`l4`) and
  226 (`l8`), vLLM 174 and 339; strict **rc=1** with 290 and 565 problems; every listed one is `missing accumulator, split_policy`.
* **Pass** is the lines above. A different record count with no absent and no unexpected site is a finding to report,
  not a pass to assume.
* Keep `S3/vllm_backends_*.txt`: which GDN prefill kernel and attention backend vLLM chose.
