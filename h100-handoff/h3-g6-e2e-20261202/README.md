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
gives the same comparison on Hopper. The H100 nodes have 4 GPUs each, so this is also the first **two-node** G6:
one Ray cluster over both nodes, the actor's TP groups inside a node, CP across the nodes, one rollout replica per
node.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **P0** | preflight: environment, imports, FA4 and FA3 resolve, idle GPUs, CPUs | 1 H100 | 10 min |
| **P1** | R/R `rr-fast`, 3 steps: does it fit 95,830 MiB per GPU (and the two-node bring-up) | 2 x 4 H100, exclusive | 30 min |
| **P2** | R/R `rr-fast`, 8 steps: gate + timing | 2 x 4 H100, exclusive | 60-80 min |
| **P3** | P/P `pp-fa3`, 8 steps: the stock baseline | 2 x 4 H100, exclusive | 30-40 min |
| **P4** (optional) | R/R `rr-ieee`, 8 steps (the default LoRA products) | 2 x 4 H100, exclusive | 60-80 min |
| **P5** (optional) | P/P `pp-sdpa`, 8 steps (B200's pair) | 2 x 4 H100, exclusive | 30-40 min |
| **P6** | rollout generation benchmark: vLLM-Omni (stock and its recipe's lossless setup), SGLang Diffusion (lossless), RL-Kernel's bound DiT; one request at a time | 1 x 4 H100 (node-a), exclusive | 1.5-2.5 h |

**Status.** P0 is ready now. P1-P5 wait for the 2 x 4 B200 dry run of these scripts to pass (below); P6 waits for
its 1 x 4 B200 dry run. A task whose B200 dry run has not passed is not to be run: it would spend the allocation on
a script bug.

P0 to P3 and P6 are the round. Run P4 and P5 if the allocation has time left, in that order. P6 needs one node
only: run it on node-a while nothing else runs there (not during P1-P5).

## Rules (as in the earlier H3 rounds)

- **Clean trees.** `git status --porcelain --untracked-files=no` empty before and after, in both checkouts (the job
  checks and records it). Change no file, no config, no bound.
- **Idle, exclusive hardware.** Both nodes exclusive (`--exclusive --mem=0`), 4 idle GPUs each; the job stops with
  rc 96 otherwise. It records `nproc` per node: it must be the node's full CPU count.
- **No NCCL variables** unless a run hangs in a collective. Then rerun that task once with
  `NCCL_EXTRA="NCCL_P2P_PXN_LEVEL=0"` (what the 2026-11-28 miles round needed on these nodes) and a new `TAG`, and
  report both.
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

Checkouts (all detached):

```bash
cd <REPO>                                       # an RL-Kernel clone
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-e2e-20261202
git worktree add --detach <RLK> FETCH_HEAD~1    # the code: d5a78eaa0
git worktree add --detach <HW> FETCH_HEAD       # this folder (scripts, prompts, reference)
git clone https://github.com/fusheng-ji/verl-omni.git <VERL_OMNI_RLK>
git -C <VERL_OMNI_RLK> fetch origin handoff/h100-h3-g6-e2e-20261202
git -C <VERL_OMNI_RLK> checkout --detach fe69a89    # the fork: lora_gemm option + NNODES
```

`<RLK>` at `d5a78eaa0` is `test-h3` with #881, #889 (FA4 grid), PR A (same bytes, less work), B1 (base GEMMs on
quack on SM100; Triton on Hopper, so quack is not needed here) and B2 (`lora_gemm`). The job builds it in place
(strict) on the head node. `<VERL_OMNI_RLK>` at `fe69a89` is the fork with the RL-Kernel engine, `lora_gemm` and the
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

## P1: does it fit (R/R, 3 steps)

```bash
run rr-fast p1 STEPS=3
```

On B200 the colocated R/R arm peaks at 122-130 GB per GPU, but most of that is vLLM-Omni's reservation, which
scales with the card (`gpu_memory_utilization` 0.5 of the total) and the caching allocator. A B200 run with a ballast
that leaves exactly 95,830 MiB free per GPU and the reservation scaled to an H100's 0.5 gave: **{FIT_PROBE}**.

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

Add to `<WORK>/site.env`: `SGLANG_BIN` (the SGLang environment of the 2026-11-19 round) and `SGLANG_HF_HOME` (a Hub
cache holding `MiniMaxAI/MiniMax-H3`; SGLang loads it by Hub id, offline). Then:

```bash
sbatch <partition/account> --nodes=1 --gres=gpu:4 --exclusive --mem=0 --time=04:00:00 --output=<WORK>/%j.out \
  --nodelist=<node-a> --export=ALL,THIS_DIR=$S,SITE=<WORK>/site.env,TAG=p6 $S/gen_bench.sbatch
```

Output `<WORK>/runs/p6-gen-p6/`: `summary.txt` (one line per arm and shape: exit code, peak MiB, median seconds),
and per arm and shape `gen_bench.json` (every request's seconds, median, warmup, the engine settings, output
shapes), `run.log`, `smi.csv` (and `sglang_server.log`).

**Expected:** every arm and shape exits 0 with 4 timed requests. Times are reported, not gated. An arm that fails
to start or runs out of memory is a result: report it with its log and go on to the next (the script does). B200
dry run: **{P6_DRYRUN}**.

## B200 reference (8 x B200, one node, same workload, same scripts' summary)

| Arm | Reference | step | gen | old_log_prob | update_actor | update_weights | Peak MiB/GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| P/P stock, SDPA pair | `pp-a` | 48.7 | 22.5 | 4.5 | 14.0 | 6.0 | 66,913 |
| R/R, #889 + PR A (`ieee`) | `rr-pra` | 125.6 | 42.4 | 15.4 | 60.3 | 7.3 | 128,133 |
| R/R, + B1 (`ieee`) | `rr-b1`: {B200_B1} | | | | | | |
| R/R, + B1 + B2 (`fast`) | `rr-b2fast` | 101.1 | 27.9 | 11.3 | 54.0 | 7.4 | 130,761 |
| P/P stock, SDPA pair, same day as B2 | `pp-b` | 46.7 | 21.0 | 4.5 | 14.0 | 6.0 | 69,273 |
| 2 x 4 B200 dry run of these scripts (`rr-fast`, `pp-sdpa`, 2 steps) | {DRYRUN} | | | | | | |

Medians over steps 2-8, seconds. `reference/b200-g6-<reference>.json` is the `summary.json` of each run.

## Return

Branch `handoff/h100-h3-g6-e2e-results-20261202` on the RL-Kernel fork: `P0.txt`; `P6/` (the `p6-gen-p6/` directory
without videos); for each other task `P<n>/` with the
run directory's files listed above (the LoRA sync files and `out/` checkpoints need not be committed); the `.out`
files; `not-green-attempts/` if any. Redacted as above.
