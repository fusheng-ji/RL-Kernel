# H100 handoff: H3 G6 end to end, round 3: P6's SGLang arm with SGLang's own memory policies (2026-12-04)

## Why

Round 2's R2-P6s (P6's `sglang` arm at `768p`, SGLang 0.5.21, `--ulysses-degree 4 --encoder-parallel auto
--performance-mode speed`) found `ffmpeg` this time, but the server ran out of memory at start: 93.0 GiB in use on
GPUs 1-3, "Tried to allocate 64.00 MiB", peak 95,255 MiB per GPU. That is what `speed` asks for on this model:

- SGLang's own H3 deployment config (`configs/pipeline_configs/minimax_h3.py`, 0.5.21) says the DiT holds 61.73 GB of
  weights and that "every card that is not part of a 4xH200 set has to stream them";
- `speed` keeps every component resident on every GPU (Ulysses replicates the DiT), and turns FSDP on only for
  models with a validated FSDP default, which H3 does not have (`fsdp_auto_min_available_memory_gb` unset);
- round 2's `sglang_server.log` (results `bda392d45`) shows exactly that: `Applying performance_mode=speed`, then on
  every GPU the text encoder (13.21 GB; 89.55 → 76.10 GB available), the DiT (76.1 → 11.5 GB available) and the audio
  VAE (0.56 GB; 11.47 GB left); the video VAE's load then ran out of memory in `vae_loader.py`
  (`_rehome_cast_weights_to_file`). The server never reached a request. vLLM-Omni's Ulysses 4 recipe (P6
  `omni-recipe`) ran out of memory on H100 in round 1 for the same reason.

This round runs the arm with two residency settings that SGLang itself offers for this case. Neither changes the
model's math (both move weights between CPU and GPU or across GPUs; attention, Ulysses 4 and the steps are as in P6):

| Task | `SGLANG_SERVE_ARGS` | What SGLang does on H100 |
|---|---|---|
| **R3-A** | `--performance-mode auto` | SGLang's default mode. For H3 on cards with less than 120 GB free it streams the DiT layer by layer from CPU memory (H3's `dit_layerwise_offload_modes` includes `auto`); other components per its auto policy. |
| **R3-F** | `--performance-mode speed --use-fsdp-inference true` | everything stays on the GPUs; the DiT's blocks are sharded over the 4 GPUs (FSDP, about 15.4 GB each) and gathered per block (H3's DiT declares FSDP shard conditions). |

Nothing else is rerun. P6's other arms and round 2's results stand.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **R3-A** | P6's `sglang` arm at `768p`, `auto` | 1 x 4 H100 (node-a), exclusive | 30-60 min |
| **R3-F** | P6's `sglang` arm at `768p`, `speed` + FSDP | 1 x 4 H100 (node-a), exclusive | 30-60 min |

Order: either first; one after the other on node-a, nothing else on the node while they run. Round 1's Rules apply
unchanged (clean trees, idle exclusive GPUs, no NCCL variables, failures reported as they are in
`not-green-attempts/`, push only the results branch, redaction, `git commit -s`, no AI lines). Nothing is installed or
downloaded in this round.

## Checkout

The P6s environment (with round 2's `ffmpeg`), its Hub cache and `<WORK>/site.env` stay exactly as round 2 left them.
New: this branch's scripts, which differ from round 1's `S` only in `gen_bench.py` (reads `SGLANG_SERVE_ARGS`; unset,
the command is round 1's) and `gen_bench.sbatch` (also samples the host's used memory every 2 s and writes its peak
and the serve arguments to `summary.txt`), commit `8aa6a0013`:

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-e2e-r3-20261204
git worktree add --detach <HW3> FETCH_HEAD
S3=<HW3>/h100-handoff/h3-g6-e2e-20261202/scripts
```

## R3-A and R3-F (1 x 4 H100, node-a)

```bash
SGLANG_SERVE_ARGS="--performance-mode auto" sbatch <partition/account> --nodes=1 --gres=gpu:4 --exclusive --mem=0 \
  --time=02:00:00 --output=<WORK>/%j.out --nodelist=<node-a> \
  --export=ALL,THIS_DIR=$S3,SITE=<WORK>/site.env,TAG=p6sr3a,ARMS=sglang,SHAPES=768p $S3/gen_bench.sbatch
SGLANG_SERVE_ARGS="--performance-mode speed --use-fsdp-inference true" sbatch <partition/account> --nodes=1 \
  --gres=gpu:4 --exclusive --mem=0 --time=02:00:00 --output=<WORK>/%j.out --nodelist=<node-a> \
  --export=ALL,THIS_DIR=$S3,SITE=<WORK>/site.env,TAG=p6sr3f,ARMS=sglang,SHAPES=768p $S3/gen_bench.sbatch
```

(`SGLANG_SERVE_ARGS` reaches the job through `--export=ALL`; it is not in the `--export` list because its value has
spaces.)

**B200 (2026-12-04, these scripts at `8aa6a0013`, 1 x 4 B200, a fresh P6s environment built with round 1's
`p6s_env.sh`, ffmpeg 7.1.1 as round 2's task S):** every arm exit 0 with 4 timed requests at 768p.

| `SGLANG_SERVE_ARGS` | median s per request | warmup s | peak MiB per GPU | what the server log says |
|---|---:|---:|---:|---|
| `--performance-mode speed` (round 2's) | 9.106 | 13.889 | 97,078 | everything resident: more than an H100's 95,830 MiB, as round 2 found |
| `--performance-mode speed --use-fsdp-inference true` (R3-F) | 9.589 | 11.995 | 54,690 | `Applied FSDP to 52 submodules`, `rank-local FSDP checkpoint slices ... 15.43 GiB` per rank |
| `--performance-mode auto --dit-layerwise-offload true` | 13.858 | 14.303 | 33,620 | `Using layerwise offload components: dit`, DiT `vram: 2.09 GB, host pinned: 61.56 GB` |

On B200 (178 GiB free per GPU) `auto` alone keeps the DiT resident (H3's threshold is 120 GB), so the B200 run forced
the DiT's layerwise offload to test the path `auto` should choose on H100; R3-A on H100 passes `auto` alone and the
server log says what it chose. The layerwise run pins the DiT in host memory (61.56 GiB in the rank-0 log; the B200
node's host use peaked at 401 GB, other jobs included): record `host_used_peak_MiB` and the node's `free -g` before
R3-A. SGLang uses a fixed internal port (30005): never run R3-A and R3-F on the same node at the same time (the
first B200 attempt did, and both failed on that port).

**Expected on H100:** each `<WORK>/runs/p6-gen-<tag>/summary.txt` has `sglang 768p exit=0` with 4 timed requests,
`serve_args="..."` as above, `peak_MiB` below 95,830 and `host_used_peak_MiB`. Report also the lines of
`sglang_server.log` that say where each component's weights went (they contain `Auto memory policy`, `layerwise`,
`FSDP`, `offload` or `resident`): R3-A should name the DiT as layerwise offloaded, R3-F should show FSDP on and no DiT
offload. A start failure, an out-of-memory (GPU or host) or a timeout is a result: report it with
`sglang_server.log`, `smi.csv` and `host_used_peak_MiB`, and go on with the other task. Do not change SGLang's
arguments beyond `SGLANG_SERVE_ARGS` as given.

## Return

Branch `handoff/h100-h3-g6-e2e-r3-results-20261204` on the RL-Kernel fork: `P6sr3a/` and `P6sr3f/` (each run
directory `p6-gen-<tag>/` without videos: `summary.txt`, `gpus.txt`, `sglang-768p/` with `gen_bench.json`, `run.log`,
`sglang_server.log`, `smi.csv`, `host_mem_used_MiB.txt`), the `.out` files, `not-green-attempts/` if any. Redacted as
round 1.
