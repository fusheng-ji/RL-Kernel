# H100 handoff: H3 G6 end to end, RL-Kernel R/R against stock verl-omni P/P, 2 x 4 H100 (2026-12-02)

## Why

RFC #420 `cuda_perf_closeout`: the end-to-end number. G6 is the multi-step H3 RL run
(`final_distributed_h3_run`): MiniMax-H3 T2VA LoRA FlowGRPO, 256 x 384, 121 frames, 10 denoise steps, SDE window 3,
4 prompts x 4 samples, 2 optimizer steps per training step, 8 training steps. Two arms on the same 8 GPUs:

- **R/R** (RL-Kernel): the actor is the H3 grid (TP4 x CP2, FlashAttention 4 with its deterministic backward,
  Ulysses CP), the rollout is vLLM-Omni TP4 x 2 replicas with RL-Kernel's DiT bound. Gate: every rollout velocity and
  SDE mean equals the actor's recompute **bit for bit**, every training step.
- **P/P** (stock verl-omni, `RL_KERNEL_H3_MODE=off`): upstream FSDP2 + Ulysses SP2 actor, stock vLLM-Omni rollout.
  This is the baseline. On H100 it can run the recipe's own attention pair, FlashAttention 3 (`pp-fa3`); `pp-sdpa`
  is the pair B200 had to use.

On B200 (8 x B200, one node) the R/R step went from 444 s to 101.1 s (`rr-fast`) against P/P's 46.7 s (table
below). This round
gives the same comparison on Hopper, and also checks PR B (B1 base GEMMs, B2 `lora_gemm="fast"`, the sleep-pool
return and the TP-sharded AdaLN projection) on Hopper (PB). The H100 nodes have 4 GPUs each, so this is also the first **two-node** G6:
one Ray cluster over both nodes, the actor's TP groups inside a node, CP across the nodes, one rollout replica per
node.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **P0** | preflight: environment, imports, FA4 and FA3 resolve, idle GPUs, CPUs | 1 H100 | 10 min |
| **PB** | PR B on Hopper: its GPU tests, TP4 model rows `ieee` and `fast` against one GPU, a vLLM-Omni TP4 rollout with the DiT released | 1 x 4 H100 (node-a) | 1-1.5 h |
| **P1** | R/R `rr-fast`, 3 steps: does it fit 95,830 MiB per GPU (and the two-node bring-up) | 2 x 4 H100, exclusive | 30 min |
| **P2** | R/R `rr-fast`, 8 steps: gate + timing | 2 x 4 H100, exclusive | 60-80 min |
| **P3** | P/P `pp-fa3`, 8 steps: the stock baseline | 2 x 4 H100, exclusive | 30-40 min |
| **P4** (optional) | R/R `rr-ieee`, 8 steps (the default LoRA products) | 2 x 4 H100, exclusive | 60-80 min |
| **P5** (optional) | P/P `pp-sdpa`, 8 steps (B200's pair) | 2 x 4 H100, exclusive | 30-40 min |
| **P6** | rollout generation benchmark: vLLM-Omni (stock and its recipe's lossless setup), SGLang Diffusion (lossless), RL-Kernel's bound DiT; one request at a time | 1 x 4 H100 (node-a), exclusive | 1.5-2.5 h |
| **P6s** | P6's SGLang arm with an SGLang environment and Hub cache made here (see P6s) | login node + 1 x 4 H100 (node-a) | 1-1.5 h |

**Status (2026-12-03).** Every task is ready. The 2 x 4 B200 dry run of the G6 scripts passed (below). This head
adds PR B's last two commits on top of that dry run (the sleep-pool return and the TP-sharded AdaLN projection);
they were not dry-run on B200 again, so **P1 is the first run of this head end to end**: if P1 fails, report it and
stop P2-P5. P6's B200 dry run did not finish (the job was preempted); run P6 last, and report a script failure as a
result.

Order: P0, then PB, then P1. Run P2 and P3 only if P1 is green. Then P6, then P6s, then P4 and P5 if the
allocation has time left. PB, P6 and P6s need one node only: run them on node-a while nothing else runs there (not
during P1-P5). P6s-1 and P6s-2 need no GPU and can run any time before.

## Rules (as in the earlier H3 rounds)

- **Clean trees.** `git status --porcelain --untracked-files=no` empty before and after, in both checkouts (the job
  checks and records it). Change no file, no config, no bound.
- **Idle, exclusive hardware.** Both nodes exclusive (`--exclusive --mem=0`), 4 idle GPUs each; the job stops with
  rc 96 otherwise. It records `nproc` per node: it must be the node's full CPU count.
- **No NCCL variables** unless a run hangs in a collective. Then rerun that task once with
  `NCCL_EXTRA="NCCL_P2P_PXN_LEVEL=0"` (what the 2026-11-28 miles round needed on these nodes) and a new `TAG`, and
  report both. One exception: if the two-node bring-up fails with "No route to host" (NCCL or Gloo picked an interface
  the other node cannot reach; the B200 dry run needed this), rerun with
  `NCCL_EXTRA="NCCL_SOCKET_IFNAME=<if> GLOO_SOCKET_IFNAME=<if>"`, where `<if>` is the interface the nodes reach each
  other on, and report both.
- **Report failures as they are.** An out-of-memory is a result: report it with its logs and stop that task. Failed
  attempts go, as they are, into `not-green-attempts/`. Rerun only with a new `TAG`.
- **Install nothing** into the environments. Never relax a security setting of the node or a library.
- **Push only the results branch.** No PR, no comment. Redact cluster, job, partition, node, user, environment name,
  `/home/...` and `/data/...` paths, IPs, PCI ids, GPU UUIDs, UID/GID and email; hosts become `node-a` / `node-b`.
  `git add -f` the logs. `git commit -s`, no AI attribution lines.

## Environment

- `<E>`: the environment of the FA4 grid round (torch 2.14.0+cu130, vLLM 0.33.0, vLLM-Omni `6039984e`, verl
  `2b4ed682`, diffusers 0.43.0, transformers 5.19.0, the FA4 package). P0 checks every import; if `verl` or
  `vllm_omni` is missing from `<E>`, stop and report (do not install).
- `<OVERLAY>`, `<REWARDS>`: the reward packages and weights of the 2026-11-24 verl-omni round (same files).
- `<CKPT>`: the H3 checkpoint directory of the earlier rounds (`FL2VA/` and `transformer/`).
- The FA3 kernel cache of the 2026-11-24 round (its F0), for `pp-fa3` under `HF_HUB_OFFLINE=1`.
- `<WORK>`: a directory on storage both nodes see. Run outputs and the LoRA sync files go there.
- For PB only, as in the same-bytes round (`handoff/h100-h3-grid-same-bytes-20261201`): `<H3CKPT>` (the H3 checkpoint
  in Diffusers layout, with `transformer/`), `<WEIGHTS>` (the pinned block-0 tensors) and `<PROVIDER>` (Diffusers
  `f53d552036a0d1bd5570782a39cd40cfabf112bc`, on `PYTHONPATH`).

Checkouts (all detached):

```bash
cd <REPO>                                       # an RL-Kernel clone
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-e2e-20261202
git worktree add --detach <RLK> fc1e49437       # the code (an ancestor of FETCH_HEAD)
git worktree add --detach <HW> FETCH_HEAD       # this folder (scripts, prompts, reference)
git clone https://github.com/fusheng-ji/verl-omni.git <VERL_OMNI_RLK>
git -C <VERL_OMNI_RLK> fetch origin handoff/h100-h3-g6-e2e-20261202
git -C <VERL_OMNI_RLK> checkout --detach fe69a89    # the fork: lora_gemm option + NNODES
```

`<RLK>` at `fc1e49437` is `test-h3` with #881, #889 (FA4 grid), PR A (same bytes, less work) and PR B: B1 (base
GEMMs on quack on SM100; Triton on Hopper, so quack is not needed here), B2 (`lora_gemm`), the sleep-pool return
(`46cc642dc`: the rollout gives the released vLLM-Omni DiT's memory back before it loads RL-Kernel's) and the
TP-sharded AdaLN projection (`d311ce29f`: each rank loads and holds a quarter of the 24.2 GiB AdaLN projection at TP4
instead of all of it; the B200 memory probe without it ran out of memory exactly there). It is the previous handoff
head's code (`d5a78eaa0`) plus a merge of PR B's head `5fbe0de3a`. The job builds it in place (strict) on the head
node. `<VERL_OMNI_RLK>` at `fe69a89` is the fork with the RL-Kernel engine, `lora_gemm` and the
launchers' `NNODES`.

Site file: copy `<HW>/h100-handoff/h3-g6-e2e-20261202/scripts/site-h100.env.template` to `<WORK>/site.env` and fill
it in. `DATA_DIR` is this folder's `prompts/` (the same files as the 2026-11-24 round's `prompts/`).

Every task below is one `sbatch` of `scripts/g6_2node.sbatch` (2 nodes x 1 task; the head node builds and runs the
driver, the other joins the Ray cluster):

```bash
S=<HW>/h100-handoff/h3-g6-e2e-20261202/scripts
run() {  # ARM TAG [VAR=value ...]
  local arm=$1 tag=$2; shift 2
  sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
    --export=ALL,THIS_DIR=$S,SITE=<WORK>/site.env,ARM=$arm,TAG=$tag${*:+,$(IFS=,; echo "$*")} $S/g6_2node.sbatch
}
```

Each run writes `<WORK>/runs/g6-<ARM>-<TAG>/`: `train.log`, `summary.json` (gates per step, median phase times over
steps 2..N, peak MiB per GPU and node), `gate-lines.txt`, `smi_node{0,1}.csv`, `gpus_node*.txt`, `node*.txt`,
`commits.txt`, `env.txt`, `build.log`, `argv.txt`, `train_rc.txt`, `ray_*.log`, `ray_logs_node*/`.

## P0: preflight (1 H100 of node-a)

```bash
cd <RLK> && RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 <E>/bin/python setup.py build_ext --inplace
PYTHONPATH=<VERL_OMNI_RLK>:<RLK>:<OVERLAY> HF_HUB_OFFLINE=1 <E>/bin/python - <<'PY' > <WORK>/P0.txt 2>&1
import torch, vllm, vllm_omni, verl, verl_omni, diffusers, transformers, ray
from rl_engine.backends.extension import _C
from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm, fa4_attention, parallel_lora
print({m.__name__: getattr(m, "__version__", "?") for m in (torch, vllm, vllm_omni, verl, diffusers, transformers, ray)})
print("cc", torch.cuda.get_device_capability(0), "_C", _C.__file__, "verl_omni", verl_omni.__file__)
print("fa4", fa4_attention.readback())
print("base_gemm", base_gemm.readback(), "lora_gemm contracts", parallel_lora.GEMMS)
import imagebind, timm, pytorchvideo  # the reward packages
PY
nproc >> <WORK>/P0.txt
```

**Expected:** cc `(9, 0)`; `_C` inside `<RLK>`, `verl_omni` inside `<VERL_OMNI_RLK>`; `fa4` names the FA4 build with
`deterministic_backward` true; `base_gemm` backend `triton` (Hopper is not in quack's `auto` list); every import works.
If anything is missing, stop and report.

## PB: PR B on Hopper (1 x 4 H100, node-a)

In `<RLK>` (built in P0), 4 idle GPUs, `<OUT>` = `<WORK>/PB`. Common environment:

```bash
cd <RLK>
export PYTHONPATH=<RLK>:<PROVIDER> RL_KERNEL_H3_WEIGHTS=<WEIGHTS> HF_HUB_OFFLINE=1 KERNEL_ALIGN_USE_FAST_MATH=0
```

**PB1, tests:**

```bash
<E>/bin/python -m pytest -v -p no:cacheprovider -rfs tests/models/minimax_h3/test_h3_base_gemm.py \
  tests/models/minimax_h3/test_h3_lora_gemm_fast.py tests/models/minimax_h3/test_h3_parallel_lora.py \
  tests/models/minimax_h3/test_h3_parallel.py tests/models/minimax_h3/test_h3_sharded_load.py \
  tests/models/minimax_h3/test_h3_omni_model.py > <OUT>/PB1-tests.txt 2>&1
```

**PB2, model rows, TP4 against one GPU, both LoRA programs** (4 ranks, each row its own `srun`, `< /dev/null`):

```bash
for LG in ieee fast; do for SP in "" "--sp"; do
  row=tp4${SP:+_sp}_s928_lora_$LG
  srun --ntasks=4 <E>/bin/python tools/validation/models/h3_parallel_full_model.py --checkpoint <H3CKPT> \
    --provider-boundaries --sharded --attention fa4 --cp-mode ulysses --lora-rank 64 --lora-gemm $LG \
    --tp 4 $SP --size 928 --out <OUT>/PB2/$row < /dev/null > <OUT>/PB2/$row.log 2>&1
done; done
```

**PB3, vLLM-Omni TP4 rollout with RL-Kernel's DiT, then its one-GPU replay** (`fast`, the stock DiT released):

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
CUDA_VISIBLE_DEVICES=0,1,2,3 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py engine \
  --checkpoint <H3CKPT> --engine-model <CKPT>/FL2VA --out <OUT>/PB3 --tp 4 --height 256 --width 384 \
  --duration 5.0417 --steps 2 --max-num-seqs 1 --lora-rank 64 --release-weights --attention fa4 --lora-gemm fast \
  > <OUT>/PB3-engine.log 2>&1
CUDA_VISIBLE_DEVICES=0 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py canonical \
  --checkpoint <H3CKPT> --out <OUT>/PB3 > <OUT>/PB3-canonical.log 2>&1
nvidia-smi > <OUT>/PB3-smi-after.txt
```

**Expected:**
- **PB1:** passes, apart from tests that skip for want of 8 GPUs. `test_real_cumem_pool_memory_comes_back` passes
  (on B200: 78 passed in `test_h3_omni_model.py`).
- **PB2:** every row exits 0 with `all_bitwise` true (grid == one GPU) for `ieee` and for `fast`; the report's
  `lora_gemm` matches the row. `ieee` and `fast` are expected to differ from each other (on B200 they do, by design).
- **PB3:** the engine stage exits 0 with the LoRA sync accepted and the tamper control refused; every rank's
  `install` record in `engine.json` has `sleep_pool_bytes_returned` > 0 and `lora_gemm` `fast`. The canonical stage reports every recorded call bitwise
  equal. Record the per-GPU memory the engine log shows after the install.

Anything not green: keep the logs, change no code, and still go on to P1 (PB and P1 test different things); say
which PB step failed in the return.

## P1: does it fit (R/R, 3 steps)

```bash
run rr-fast p1 STEPS=3
```

On B200 the colocated R/R arm peaks at 122-130 GB per GPU, but most of that is vLLM-Omni's reservation, which
scales with the card (`gpu_memory_utilization` 0.5 of the total) and the caching allocator. B200 runs with a ballast
that leaves exactly 95,830 MiB free per GPU and the reservation scaled to an H100's 0.5 ran out of memory at the
first weight sync, while the rollout loaded RL-Kernel's DiT: the load needed 34.8 GiB per rank with 32.0 GiB free,
and 24.2 GiB of it was the AdaLN projection held whole on every rank. This head shards that projection (the load is
16.6 GiB per rank at TP4) and returns the released DiT's sleep-pool memory first. It has **not** been run under the
ballast on B200 again: P1 on H100 is that test.

**Expected:** `train_rc.txt` exit 0, `ray_gpus.txt` 8, `summary.json` `rr_gate_pass` true on steps 1-3, peak per GPU
under 95,830 MiB. `env.txt` and `build.log` clean. If it runs out of memory, report where (the `train.log` phase,
the rank) and stop: do not change `ROLLOUT_GPU_MEM` on your own.

## P2: R/R, 8 steps

```bash
run rr-fast p2
```

**Expected:** `rr_gate_pass` true on all 8 steps: `rollout_corr/rlk_velocity_mismatch` and `rlk_mean_mismatch` 0 with
`rlk_digests_compared` > 0, `actor/rollout_corr/rlk_train_velocity_mismatch` and `rlk_train_mean_mismatch` 0. Times
are reported, not gated.

## P3: P/P baseline (stock verl-omni, FA3 pair), 8 steps

```bash
run pp-fa3 p3
```

**Expected:** exit 0, 8 steps. `logprob_abs_diff_*` and times are reported, not gated (P/P is the reference; its
actor and rollout are not bitwise equal by design: 2026-11-24 round).

## P4, P5 (optional)

```bash
run rr-ieee p4     # R/R with the default LoRA products (h3-parallel-lora-v2)
run pp-sdpa p5     # P/P with B200's SDPA pair
```

Expected as P2 and P3.

## P6: rollout generation benchmark (1 x 4 H100)

The rollout's generation phase against the inference engines' own fastest **lossless** 4-GPU setups, so the R/R
rollout is compared with the best published serving of the same model, not only with verl-omni's stock rollout.
No step caching, sparse attention, distillation, quantization or few-step LoRA in any arm (those change the output;
the R/R contract is bitwise). `gen_bench.py` holds the exact settings:

| Arm | Engine | Setup |
|---|---|---|
| `omni-stock` | vLLM-Omni (`<E>`) | as verl-omni's stock rollout: TP4, text encoder TP4, request mode |
| `omni-recipe` | vLLM-Omni (`<E>`) | vLLM's published 4-GPU best practice: Ulysses 4, ring 1, VAE patch parallel 4 (tile, tiling), regional `torch.compile` |
| `rlk` | vLLM-Omni + RL-Kernel (`<E>`, `<RLK>`) | TP4 with RL-Kernel's H3 DiT bound (`rlk_h3_install`, FA4), eager, as the R/R rollout |
| `sglang` | SGLang Diffusion (`<SGLANG_ENV>`, 0.5.21) | its lossless 4-GPU path: Ulysses 4, encoder parallel auto, performance mode speed (HTTP, 50 ms polling) |

Two shapes, 10 denoising forwards (both engines' `num_inference_steps` count forwards in these versions), T2VA, no
LoRA, one warmup request, then one timed request per G6 prompt (4), each with its own seed:
- `g6`: 384 x 256, 5.0417 s (121 frames), the RL workload. SGLang's T2VA aspect ratios do not include 3:2, so its
  arm runs only the other shape;
- `768p`: 1344 x 768, 5 s, the shape both engines publish numbers for.

`SGLANG_BIN` and `SGLANG_HF_HOME` in `<WORK>/site.env`: this cluster has neither (an earlier version of this README
assumed the 2026-11-19 round had left an SGLang environment; it had not). Leave them as they are for P6: its
`sglang` arm then fails to start and is recorded as such, and P6s below runs that arm with its own environment.
Then:

```bash
sbatch <partition/account> --nodes=1 --gres=gpu:4 --exclusive --mem=0 --time=04:00:00 --output=<WORK>/%j.out \
  --nodelist=<node-a> --export=ALL,THIS_DIR=$S,SITE=<WORK>/site.env,TAG=p6 $S/gen_bench.sbatch
```

Output `<WORK>/runs/p6-gen-p6/`: `summary.txt` (one line per arm and shape: exit code, peak MiB, median seconds),
and per arm and shape `gen_bench.json` (every request's seconds, median, warmup, the engine settings, output
shapes), `run.log`, `smi.csv` (and `sglang_server.log`).

**Expected:** every arm and shape exits 0 with 4 timed requests. Times are reported, not gated. An arm that fails
to start or runs out of memory is a result: report it with its log and go on to the next (the script does). B200
dry run: not completed (preempted), so `gen_bench.py` runs here for the first time end to end.

## P6s: the SGLang arm of P6, with its own environment (added 2026-12-03)

This cluster has no SGLang 0.5.21 environment and no Hub cache with `MiniMaxAI/MiniMax-H3`, so P6's `sglang` arm
cannot start as P6 is written. P6s provides both. **Wenbo allows exactly these two steps to install and to use the
network**; everything else in the Rules stands (nothing goes into `<E>`, the image or the user site; no token is used,
downloads are anonymous). Run P6 as written first (its `sglang` arm failing to start is a result); then P6s.

| Step | Where | What | Time |
|---|---|---|---|
| **P6s-1** | login or CPU node with internet | `scripts/p6s_env.sh`: a new venv with SGLang 0.5.21 (pip, from PyPI and the PyTorch cu130 index; about 10 GB) | 15-30 min |
| **P6s-2** | any node | `scripts/p6s_cache.sh`: a Hub cache of symlinks to the H3 files already here (`<H3CKPT>`, `<CKPT>/FL2VA`); **no weights are downloaded** | 1 min |
| **P6s-3** | node-a, 4 H100, exclusive | P6's `gen_bench.sbatch` with only the `sglang` arm at `768p` | 30-60 min |

```bash
PY312=<a python3.12> DEST=<WORK>/sglang-0.5.21 bash $S/p6s_env.sh > <WORK>/P6s-env.log 2>&1        # P6s-1
H3CKPT=<H3CKPT> FL2VA=<CKPT>/FL2VA DEST=<WORK>/sglang-hf bash $S/p6s_cache.sh > <WORK>/P6s-cache.log 2>&1   # P6s-2
```

Each script ends with `P6S_ENV_OK` / `P6S_CACHE_OK`; otherwise stop and report its log. Then set in `<WORK>/site.env`:
`SGLANG_BIN=<WORK>/sglang-0.5.21/bin` and `SGLANG_HF_HOME=<WORK>/sglang-hf`, and add the line `export CUDA_HOME`
(SGLang builds its all-reduce kernel on first use and looks for `nvcc` there). P6s-3:

```bash
sbatch <partition/account> --nodes=1 --gres=gpu:4 --exclusive --mem=0 --time=02:00:00 --output=<WORK>/%j.out \
  --nodelist=<node-a> --export=ALL,THIS_DIR=$S,SITE=<WORK>/site.env,TAG=p6s,ARMS=sglang,SHAPES=768p $S/gen_bench.sbatch
```

**Expected:** `<WORK>/runs/p6-gen-p6s/summary.txt` has one line `sglang 768p exit=0` with 4 timed requests;
`sglang-768p/gen_bench.json` holds the times and the server command, `sglang_server.log` the server's own log. This
arm has not run end to end anywhere yet (the B200 P6 dry run was preempted), so a failure to start or an
out-of-memory is a result: report it with `sglang_server.log` and stop P6s. Do not change SGLang's arguments.
Return `P6s/` with both step logs, `freeze.txt` from the new venv, and the `p6-gen-p6s/` directory without videos.

## B200 reference (8 x B200, one node, same workload, same scripts' summary)

| Arm | Reference | step | gen | old_log_prob | update_actor | update_weights | Peak MiB/GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| P/P stock, SDPA pair | `pp-a` | 48.7 | 22.5 | 4.5 | 14.0 | 6.0 | 66,913 |
| R/R, #889 + PR A (`ieee`) | `rr-pra` | 125.6 | 42.4 | 15.4 | 60.3 | 7.3 | 128,133 |
| R/R, + B1 (`ieee`) | `rr-b1` | 117.6 | 37.4 | 13.9 | 58.1 | 7.4 | 130,351 |
| R/R, + B1 + B2 (`fast`) | `rr-b2fast` | 101.1 | 27.9 | 11.3 | 54.0 | 7.4 | 130,761 |
| P/P stock, SDPA pair, same day as B2 | `pp-b` | 46.7 | 21.0 | 4.5 | 14.0 | 6.0 | 69,273 |

Medians over steps 2-8, seconds. `reference/b200-g6-<reference>.json` is the `summary.json` of each run. Every R/R
row passed its gate on all 8 steps. The R/R rows ran on one B200 node, before the sleep-pool return and the AdaLN
sharding.

2 x 4 B200 dry run of these scripts (2 steps, two nodes of 4 GPUs, one Ray cluster), at the sleep-pool commit
`86223f64f` with the fixed `env_common.sh`: `rr-fast` gate bitwise on both steps, 144.2 s per step, peak 116,416 MiB;
`pp-sdpa` 46.5 s per step, peak 62,840 MiB; both exit 0. The B200 nodes needed the `NCCL_EXTRA` interface pin from
the Rules.

## Return

Branch `handoff/h100-h3-g6-e2e-results-20261202` on the RL-Kernel fork: `P0.txt`; `PB/` (`PB1-tests.txt`, `PB2/`
with every row's log and report, `PB3/` reports and both logs, `PB3-smi-after.txt`); `P6/` (the `p6-gen-p6/`
directory without videos); for each other task `P<n>/` with the
run directory's files listed above (the LoRA sync files and `out/` checkpoints need not be committed); the `.out`
files; `not-green-attempts/` if any. Redacted as above.
