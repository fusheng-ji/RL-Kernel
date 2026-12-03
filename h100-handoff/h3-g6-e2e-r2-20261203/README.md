# H100 handoff: H3 G6 end to end, round 2: PB2, PB3, P3 and P6s again (2026-12-03)

## Why

Round 1 (`handoff/h100-h3-g6-e2e-results-20261202`, `e79eebc4f`) gave the headline: R/R `rr-fast` bitwise on all 8
steps on 2 x 4 H100 (P2: 191.1 s per step, peak 77,455 MiB per GPU), and P0, PB1, P6's vLLM-Omni and RL-Kernel `g6`
arms. Four tasks were not green, each for its own cause. This round fixes the cause and reruns only those tasks:

| Round 1 | Cause | This round |
|---|---|---|
| **PB2**: 3 of 4 rows `all_bitwise` false | the tool's one-GPU reference ran the provider token refiner on PyTorch's default SDPA backends, which do not repeat on H100 (same-bytes round, 2026-12-03); the grid was fine | **R2-PB2**: the four rows on `<RLK2>` = round 1's code + the fix that pins that refiner to math SDPA |
| **PB3**: `engine.json` `pass` false | **the handoff's own error**: it passed `--max-num-seqs 1`, so no DiT call ever batched two requests, and the engine stage passes only when every batched call has its alone twin (the tool's default is 2). Round 1's README also expected `sleep_pool_bytes_returned` > 0: wrong, this tool does not turn on vLLM's sleep mode, so 0 is what it reports. Everything else held (LoRA sync accepted, tamper refused, ranks agree, same inputs same outputs) | **R2-PB3**: the same two stages without `--max-num-seqs 1` |
| **P3**: exit 1 before step 1 | the Hub cache held only `build/` of the FA3 kernel's snapshot; offline, `<E>`'s huggingface_hub refuses an incomplete snapshot | **F** completes the snapshot (download), then **R2-P3** = P3 |
| **P6s**: server stops at start | SGLang's MiniMax H3 pipeline needs `ffmpeg` and `ffprobe` on `PATH`; the cluster has neither | **S** adds a pinned ffmpeg to the P6s environment (download), then **R2-P6s** = P6s-3 |

Not rerun: P0, PB1, P1, P2, P6 (all as round 1 left them). P6's `rlk` arm at `768p` stopped on a real limit (the
bound DiT's deterministic collective holds 256 MiB; a 1344 x 768 request needs 811 MB), which this round does not
change: it is reported as a limit. P4, P5 stay optional.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **F** | `scripts/r2_fa3_cache.sh`: complete the FA3 snapshot in the Hub cache P3 reads (about 6.8 GB) | login or CPU node with internet | 5 min |
| **S** | `scripts/r2_ffmpeg.sh`: ffmpeg 7.1.1 (conda-forge) into the P6s environment | login or CPU node with internet | 5 min |
| **R2-PB2** | the four TP4 model rows on `<RLK2>` | 1 x 4 H100 (node-a), exclusive | 20 min |
| **R2-PB3** | vLLM-Omni TP4 rollout with RL-Kernel's DiT, then its one-GPU replay | 1 x 4 H100 (node-a), exclusive | 15 min |
| **R2-P3** | P/P `pp-fa3`, 8 steps | 2 x 4 H100, exclusive | 30-40 min |
| **R2-P6s** | P6's `sglang` arm at `768p` | 1 x 4 H100 (node-a), exclusive | 30-60 min |

**Wenbo allows F and S to use the network and to write what the scripts write** (F: files added to the FA3 entry of
the Hub cache; S: a new prefix `ffmpeg/` and two links in the P6s environment's `bin/`). Everything else in round 1's
Rules stands: nothing goes into `<E>`, the image, the conda base or the user site; no token, anonymous downloads.

Order: F and S any time before their tasks. Then R2-PB2 and R2-PB3 on node-a, R2-P3 on both nodes, R2-P6s on
node-a, in any order that fits the allocation (round 1's site file and checkouts are reused). Round 1's Rules apply
unchanged (clean trees, idle exclusive GPUs, no NCCL variables, failures reported as they are in
`not-green-attempts/`, push only the results branch, redaction, `git commit -s`, no AI lines).

## Checkouts

Round 1's `<RLK>` (`fc1e49437`), `<HW>`, `<VERL_OMNI_RLK>`, `<WORK>/site.env` and the P6s environment and cache stay
as they are. New:

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-e2e-r2-20261203
git worktree add --detach <RLK2> c50d06488      # the code for R2-PB2 and R2-PB3 (an ancestor of FETCH_HEAD)
git worktree add --detach <HW2> FETCH_HEAD      # this folder
cd <RLK2> && git log -1 --format='%H %s' && \
  RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 <E>/bin/python setup.py build_ext --inplace
```

`<RLK2>` = `c50d06488` = round 1's `<RLK>` (`fc1e49437`, through the round-1 handoff commits) + one commit: the fix
(`h3_lora.pin_refiner_math_sdpa`; `h3_parallel_full_model` pins the refiner in both of its runs with
`--provider-boundaries` and reports `refiner_sdpa: "math"`). The fix is Python only; the build is round 1's `.cu`
files. `S2=<HW2>/h100-handoff/h3-g6-e2e-r2-20261203/scripts`, and `S` is round 1's
`<HW>/h100-handoff/h3-g6-e2e-20261202/scripts` as before.

## F and S (no GPU)

```bash
PY=<E>/bin/python HF=<HF_HOME of <WORK>/site.env> bash $S2/r2_fa3_cache.sh > <WORK>/R2-fa3-cache.log 2>&1
CONDA=<a conda executable> SGL=<the P6s environment> bash $S2/r2_ffmpeg.sh > <WORK>/R2-ffmpeg.log 2>&1
```

`<the P6s environment>` is round 1's P6s-1 `DEST` (the directory `SGLANG_BIN` in `<WORK>/site.env` points into).
Each script ends with `FA3_CACHE_OK` / `P6S_FFMPEG_OK`; otherwise stop the task that needs it and report the log.
F stops by itself if the kernel's `v1` is no longer round 1's commit `7cb368cf…`. Both ran end to end on a B200
node on 2026-12-03 (F resolved the kernel offline afterwards; on B200 only the arch check fails, as it must: the
build is for 8.0 and 9.0a; S encoded and probed an H.264 + AAC file).

## R2-PB2 and R2-PB3 (1 x 4 H100, node-a)

As round 1's PB, in `<RLK2>`, `<OUT>` = `<WORK>/R2-PB`:

```bash
cd <RLK2>
export PYTHONPATH=<RLK2>:<PROVIDER> RL_KERNEL_H3_WEIGHTS=<WEIGHTS> HF_HUB_OFFLINE=1 KERNEL_ALIGN_USE_FAST_MATH=0
export MASTER_ADDR=127.0.0.1 MASTER_PORT=29531   # round 1's first PB2 launch failed without them
mkdir -p <OUT>/PB2
for LG in ieee fast; do for SP in "" "--sp"; do
  row=tp4${SP:+_sp}_s928_lora_$LG
  srun --ntasks=4 <E>/bin/python tools/validation/models/h3_parallel_full_model.py --checkpoint <H3CKPT> \
    --provider-boundaries --sharded --attention fa4 --cp-mode ulysses --lora-rank 64 --lora-gemm $LG \
    --tp 4 $SP --size 928 --out <OUT>/PB2/$row < /dev/null > <OUT>/PB2/$row.log 2>&1
done; done
export VLLM_WORKER_MULTIPROC_METHOD=spawn
CUDA_VISIBLE_DEVICES=0,1,2,3 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py engine \
  --checkpoint <H3CKPT> --engine-model <CKPT>/FL2VA --out <OUT>/PB3 --tp 4 --height 256 --width 384 \
  --duration 5.0417 --steps 2 --lora-rank 64 --release-weights --attention fa4 --lora-gemm fast \
  > <OUT>/PB3-engine.log 2>&1
CUDA_VISIBLE_DEVICES=0 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py canonical \
  --checkpoint <H3CKPT> --out <OUT>/PB3 > <OUT>/PB3-canonical.log 2>&1
nvidia-smi > <OUT>/PB3-smi-after.txt
```

**Expected:**
- **R2-PB2:** every row exits 0; `report.json` has `refiner_sdpa` `"math"`, the row's `lora_gemm` and `all_bitwise`
  true, on all 4 rows.
- **R2-PB3:** the engine stage exits 0 and `engine.json` has `pass` true: `request_calls_in_batches` > 0 and
  `batched_calls_without_an_alone_twin` 0, `lora.pass` true (sync accepted, tamper refused), `ranks_agree` true,
  `lora_gemm` `fast` in every `install` record. `sleep_pool_bytes_returned` is reported, not gated (0 here: no sleep
  mode in this tool; the run that has it is G6, where P1/P2 fit). The canonical stage exits 0 with every recorded call
  bitwise equal. This is the first run of the canonical stage on Hopper: a difference is a result, keep the captures'
  digests and report the first differing call.

## R2-P3 (2 x 4 H100)

After F, with round 1's `run` function, `S` and site file unchanged:

```bash
run pp-fa3 p3r2
```

**Expected:** exit 0, 8 steps, the rollout on `_flash_3_varlen_hub` (no `IncompleteSnapshotError`). `logprob_abs_diff_*`
and times are reported, not gated (P/P is the stock baseline).

## R2-P6s (1 x 4 H100, node-a)

After S, `<WORK>/site.env` unchanged from round 1's P6s:

```bash
sbatch <partition/account> --nodes=1 --gres=gpu:4 --exclusive --mem=0 --time=02:00:00 --output=<WORK>/%j.out \
  --nodelist=<node-a> --export=ALL,THIS_DIR=$S,SITE=<WORK>/site.env,TAG=p6sr2,ARMS=sglang,SHAPES=768p $S/gen_bench.sbatch
```

**Expected:** `<WORK>/runs/p6-gen-p6sr2/summary.txt` has `sglang 768p exit=0` with 4 timed requests. A failure to
start or an out-of-memory is a result: report it with `sglang_server.log`. Do not change SGLang's arguments.

## Return

Branch `handoff/h100-h3-g6-e2e-r2-results-20261203` on the RL-Kernel fork: `R2-fa3-cache.log`, `R2-ffmpeg.log`,
`R2-PB/` (`PB2/` with every row's log and `report.json`, `PB3/` reports and both logs, `PB3-smi-after.txt`),
`P3r2/` (the run directory's files as round 1's `P<n>/`), `P6sr2/` (`p6-gen-p6sr2/` without videos), the `.out`
files, `not-green-attempts/` if any. Redacted as round 1.
