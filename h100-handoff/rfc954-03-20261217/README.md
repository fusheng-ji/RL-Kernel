# H100 handoff: Qwen3.8-27B framework support gate, RFC #954 row 03 (2026-12-17)

## Why

RFC RL-Align/RL-Kernel#954 row 03 `framework_support_gate` (CUDA, S1, 1 x H100): revisions of the native VIME stack
pinned by a container digest, and where each capability comes from
(`docs/validation/qwen3_8_27b-03-framework-support.md`). The runtime checks ran on a B200 only. This run repeats them on
H100, where vLLM dispatches the SM90 GDN prefill path. **Nothing is compiled from RL-Kernel**, no RL-Kernel kernel is
exercised and no bit claim is made.

**Code.** `<RLK>` is RL-Kernel at the parent of this handoff's commit, `5a108863c0091c9fd85f1180d7c6ee20bc980609`.

**Image.** `vllm/vime`, linux/amd64 manifest `sha256:a28bef767e066aae285f9f09d9e7fa49d6d8566de906aea2208a35a75d67e373`
(public, about 14 GB compressed). `enroot import` cannot convert it, so `run.sh build` applies the layers itself and
checks every blob against its digest.

**Checkpoint.** `Qwen/Qwen3.8-27B` at revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, non-weight files only
(about 23 MB).

The downloaded image and checkpoint files are data from outside: they go into their own new directory under `<WORK>`,
and the only thing run from them is the image, as a container.

| Step | What | Hardware | Cap |
|---|---|---|---|
| **build** | download, unpack, `mksquashfs` | CPU with network, 16+ cores, 100 GB free on `<WORK>` (the unpack goes to `$SCRATCH` if set) | 45 min |
| **gate** | `run_gate.sh` inside the image | 1 H100, 64 GB host memory | 30 min |

The build took about 12 minutes and the gate about 7 minutes on B200. The gate compiles FLA, tilelang and FlashInfer
kernels on first use.

## Run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc954-03-20261217
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 5a108863c0091c9fd85f1180d7c6ee20bc980609
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/rfc954-03-20261217/run.sh > <OUT>/run.sh
bash <OUT>/run.sh <RLK> <WORK> build > <OUT>/build.log 2>&1
bash <OUT>/run.sh <RLK> <WORK> gate > <OUT>/gate.log 2>&1     # inside the allocation
```

## Expected results

* build: `verified 55 blobs for 61 layers`.
* gate: every step `rc=0`, `gate status=0`; `vime_converters` 60 passed; `output_gate` 50 passed; `gdn_decode` 4 passed;
  `gdn_module` 27 passed, 1 skipped; all imports `OK`; the `SMOKE` lines show finite logprobs, aligned sampling masks,
  and `changed_logprobs [True, True]` then `restored_bits [True, True]`.
* Record which GDN prefill kernel the rollout log names, and keep `<WORK>/out/rollout.log`.

## Rules

* Install nothing into the image or the host environment. The GPU is idle at start.
* Report failures as they are: keep the logs, change nothing, do not loosen a check.
* One rerun at most, only for a start-up failure outside the checks.
* Push only the results branch `handoff/h100-rfc954-03-results-20261217`: `gate.log`, `build.log` and
  `<WORK>/out/*.log`, never the image or the checkpoint files.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<WORK>`, `<OUT>` or `<HOME>`.
* Commit with `git commit -s`. No AI attribution lines.
