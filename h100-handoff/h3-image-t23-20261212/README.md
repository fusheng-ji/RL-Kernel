# H100 handoff T23: H3-Image R/R arm, RL-Kernel actor + strict rollout, 100 steps on 1 x 4 H100 (2026-12-12)

## Why

RFC #738 (MiniMax-H3-Image). T23 is the R/R pair of T22. T22 runs verl-omni's own MiniMax-H3-Image FlowGRPO LoRA recipe, unmodified, for 100 steps on one node of 4 H100: that is the stock arm. T23 runs the same recipe with RL-Kernel on both sides. It keeps the same settings, prompts, reward shim, step count, epochs and summary. The H100 pair answers four questions:

- What does R/R cost per step and per phase on H100?
- Is the rollout-vs-actor log-prob gap 0 on every step? The stock recipe is not bitwise: on B200 its gap reached 9.8e-3.
- Does the reward over 100 steps look like the stock arm's?
- What are the peak GPU and host memory?

What changes from T22:

- **Actor:** RL-Kernel's H3-Image TP4 grid over the 4 actor ranks (`diffusion/model_engine=rl_kernel_h3_image`, verl DP 1).
  - Each rank loads only its TP shards of the 50 transformer blocks from the safetensors.
  - The AdaLN projection shards stay in host memory.
  - FP32 LoRA masters, exact global-norm clip, AdamW (lr 1e-4, weight decay 0.01, constant).
  - The replay goes through RL-Kernel's CPS transition, the same code the rollout samples with.
- **Rollout:** vLLM-Omni (2 replicas x TP2, text encoder TP2) with its DiT replaced by RL-Kernel's strict image loop (#884's binding).
  - It runs on the recipe's FlowGRPO loop: the deterministic steps use RL-Kernel's sampler, and the CPS window uses the same transition as the actor.
  - It records digests of the input rows, velocity and `prev_sample_mean` at every SDE step.
- **LoRA sync:** actor to rollout through `/dev/shm`. Every rollout rank's shard digest must equal the one the actor computed.
- **Gate:** at `old_log_prob` the actor replays every SDE step of every trajectory and compares the three digests with the rollout's. `rollout_corr/rr_gate_pass` is 1 only if all were compared and none differ. The training pass of the first mini-batch, before any optimizer step, is compared the same way.

Two deviations from the stock recipe:

- No LoRA on the two token-refiner blocks: RL-Kernel's image grid trains the 50 transformer blocks.
- LoRA A is initialized with RL-Kernel's RNG: same distribution as peft's, different random stream; B = 0, as in peft.

Unchanged: 512 x 512, 8 prompts x 4 samples per step, mini-batch 4, LoRA r64 / alpha 128 on the same six projections, six PDD steps, CPS noise 0.8, window 2 in [0, 5], JPEG compressibility reward, seed.

## Code

Three clean checkouts, outside any RL-Kernel tree, on a file system the node sees. Change no tracked file in any of them. The RL-Kernel build adds untracked files only.

```bash
# verl: as T22
git init -q <VERL> && git -C <VERL> fetch --depth 1 https://github.com/verl-project/verl.git 2b4ed6826a39205838d0ca004bdd942334dbe4b6 && git -C <VERL> checkout -q FETCH_HEAD
# verl-omni: the R/R branch (fork), upstream 197444136 + the binding  {PIN: push pending, see "Pushes needed"}
git init -q <VOMNI> && git -C <VOMNI> fetch --depth 1 https://github.com/fusheng-ji/verl-omni.git 1a22fec2f2f6fbcc65aea8aebf7fa8f9f8d9847b && git -C <VOMNI> checkout -q FETCH_HEAD
# RL-Kernel: the merge of #1030's head 251c3f79c and #886's head e03148e13, both public. This recreates
# commit 829fbd0ca exactly (same tree, parents, author, date and message), so nothing has to be pushed for it.
git init -q <RLK> && cd <RLK>
git fetch -q https://github.com/fusheng-ji/RL-Kernel.git 251c3f79c6a4532233e3e0b3c1d5d4939a8017ad
git fetch -q https://github.com/RL-Align/RL-Kernel.git e03148e13039d52b6ea16ab9a4c92f4e7a20ef50
git checkout -q 251c3f79c6a4532233e3e0b3c1d5d4939a8017ad
GIT_AUTHOR_NAME="Wenbo Ji" GIT_AUTHOR_EMAIL="36562829+fusheng-ji@users.noreply.github.com" GIT_AUTHOR_DATE="1797016915 +0000" \
GIT_COMMITTER_NAME="Wenbo Ji" GIT_COMMITTER_EMAIL="36562829+fusheng-ji@users.noreply.github.com" GIT_COMMITTER_DATE="1797016915 +0000" \
git merge -q --no-ff -m "Merge #886 head e03148e13 (training test fix) into the H3-Image R/R tree (on #1030 251c3f79c)" \
  -m "Signed-off-by: Wenbo Ji <36562829+fusheng-ji@users.noreply.github.com>" e03148e13039d52b6ea16ab9a4c92f4e7a20ef50
cd -
git -C <VERL> rev-parse HEAD     # must be 2b4ed6826a39205838d0ca004bdd942334dbe4b6
git -C <VOMNI> rev-parse HEAD    # must be 1a22fec2f2f6fbcc65aea8aebf7fa8f9f8d9847b
git -C <RLK> rev-parse HEAD      # must be 829fbd0caf992509cea2b5f49679379bdbefb7a9
```

The RL-Kernel fetches are full, not shallow: the merge needs the common history. That is about 80 MB.

- **verl-omni at `1a22fec`:**
  - `942d55e`: the binding, under `verl_omni/integrations/rl_kernel_h3_image/`, plus three hooks: the engine registry import, the LoRA-sync dispatch in `engine_workers.py`, and the R/R metrics in `trainer_base.py`.
  - `b00181f`: returns the freed engine DiT's sleep-mode pool memory before the strict model loads.
  - `1a22fec`: the B200 results only.
  - The launcher is `examples/flowgrpo_trainer/minimax_h3_image/run_minimax_h3_image_lora_rl_kernel_rr.sh`. It is the stock launcher without its FSDP settings, plus the RL-Kernel engine, the rollout's worker extension and the two environment variables the Ray workers need.
- **RL-Kernel at `829fbd0ca`:** T21's tree (#1030 at `251c3f79c`, the grid-perf5 stack T21 checked on H100) with #886's head merged in (the H3-Image training adapter the actor uses).
- **Checks:** `t23.sh` checks all three commits, that every checkout is unmodified before and after the run, and that verl, verl-omni and `rl_engine` (with its built `_C`) are imported from these checkouts (`env.txt`).

## Environment and weights

Nothing new is installed: T13-b's venv and serving view, as T22 uses, plus a CUDA 13.0 toolkit for the build, as T21 uses.

| `t23.sh` variable | What | From |
|---|---|---|
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, vLLM 0.33 with its FA4 CuTe build, Diffusers 0.43, ray 2.60, ninja) | T13-b (`<VO>`) |
| `IMGV` | vLLM-Omni serving view of the H3-Image download (`text_encoder/`, `transformer_diffusers/`) | T13-b (`<IMGV>`) |
| `CUDA13` | CUDA 13.0 toolkit (`bin/nvcc`, `bin/ptxas`) | T21 (`<CUDA13>`) |
| `VERL`, `VOMNI`, `RLK` | the checkouts above | this task |
| `OUT` | `<OUT>/T23`, empty | this task |
| `THIS_DIR` | this folder; T22's folder `h3-image-t22-20261210/` must sit next to it (prompts `data/` and the reward shim `verl_jpeg_reward.py` are read from there, not copied) | this task |

What `t23.sh` sets up before the run:

- **Build.** It builds RL-Kernel's `rl_engine._C` and `_H3_C` in place in `<RLK>` on this node, as T21's build stage: `RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 python setup.py build_ext --inplace` with `CUDA_HOME=<CUDA13>`. The build targets the GPUs it sees (`setup.py` ignores `TORCH_CUDA_ARCH_LIST`), so build on the H100 node. A B200 build is no use there.
  - `ext.txt` must read `ext True h3-cuda-strict-v1 fa4 import ok`.
  - If `<RLK>` already holds a build that imports, the build is skipped.
- **SM90 settings.** The defaults are what T21 proved on H100:
  - attention `fa4` (vLLM's FA4 CuTe build) on both actor and rollout;
  - LoRA GEMM `ieee`;
  - base GEMMs on RL-Kernel's own default, which is Triton outside SM100. `t23.sh` unsets `RL_KERNEL_H3_BASE_GEMM`, so quack is never forced.
- **ptxas.** One ptxas for every process: `TRITON_PTXAS_PATH` (and `TRITON_PTXAS_BLACKWELL_PATH`) is `<CUDA13>/bin/ptxas`. The strict Triton kernels' bits depend on ptxas, and vLLM's FlashInfer import otherwise picks the `PATH`'s.
- **Triton cache.** The Triton cache is node-local, under the run's temp folder.

Optional settings:

- `T23_TMP` (default `/tmp`): the node-local folder for the run's temporary files (Ray, vLLM sockets, the Triton cache). Keep its path short: vLLM's IPC paths fail when `TMPDIR` is long.
- `TRAIN_TIMEOUT` (default 18,000 s = 5 h).

**Never set `PYTORCH_CUDA_ALLOC_CONF`**: the TP collectives share their buffers by CUDA IPC, and `t23.sh` unsets it.

The LoRA sync writes one version (BF16) at a time under `/dev/shm/rlk-h3i-lora-sync/`. It may be removed after the run.

## Allocation

- **Node.** One node, 4 H100, **exclusive**, as T22: other jobs on the node can remove vLLM-Omni's `/dev/shm` semaphores. Make exactly 4 GPUs visible.
- **Host memory.** On B200 the R/R run used about 363 GiB on top of what was in use before it (67 GiB before, 438 GiB peak). That is less than T22's 453 GiB, because the actor does not offload to the host. As for T22, ask for a node with at least 500 GiB available: check `free -g` first and report it in `launch.txt` (`t23.sh` also writes `host-memory.txt`).
- **GPU memory.**
  - On B200, under the H100 limits (93 GiB free per GPU, the rollout's share scaled to the recipe's 0.5 of an H100 card), the run itself peaked at about 78,372 MiB (76.5 GiB) per GPU, inside the 93 GiB. That is about 9.4 GiB more than T22's 67.1 GiB.
  - On H100 nothing is changed: the recipe's `gpu_memory_utilization=0.5` applies as written.
- **Time.**
  - On B200, the 100 steps took 1 h 40 min of train-command wall time: steps 2-100 median 52.3 s, step 1 176 s (warm-up).
  - The RL-Kernel build is a few minutes with `VO`'s ninja.
  - H100 will be slower: the training pass is GEMM-bound, and T17 took about 1.3x as long on H100 as on B200.
  - Ask for **6 h**. `TRAIN_TIMEOUT` stops the train command at 5 h; the summary still runs.

## Run

```bash
export VO=<VO> IMGV=<IMGV> CUDA13=<CUDA13> VERL=<VERL> VOMNI=<VOMNI> RLK=<RLK> OUT=<OUT>/T23 THIS_DIR=<this folder>
bash $THIS_DIR/t23.sh
```

That is all. `t23.sh`:

- refuses to start if `OUT` is not empty, if a checkout is at another commit or modified, if T22's folder is missing, or if a package is not imported from its checkout;
- builds RL-Kernel;
- records the versions (`env.txt`, `ext.txt`), `nvidia-smi`, GPU memory every 5 s (`smi.csv`) and host memory every 30 s (`host-used-mib.csv`);
- runs the recipe once with `STEPS=100`;
- writes `steps.csv`, `summary.json` and `summary.txt` with `summary.py`.

An optional short check first: `STEPS=4 OUT=<OUT>/T23-check bash $THIS_DIR/t23.sh` (about 18 min on B200 with the build already done). It does not replace the 100-step run.

**Stop rules, as T22:** if the run fails (the build, out of memory, a Ray or vLLM error, a digest mismatch, the timeout), stop. Do not change any setting and do not retry. Report how far it got: `summary.txt` shows the last logged step, and `train.log` shows the first error. A digest mismatch does not stop the run by itself; the summary's R/R gates show it. Collect everything as below either way.

## What is a pass

`summary.json` `ok: true`:

- T22's four completion gates:
  - `train_exit_0`;
  - `steps_1_to_N_logged_once` (steps 1 to 100);
  - `step_timing_finite`;
  - `no_nonfinite_grad_step`.
- `rr_gate_pass_every_step`: `rollout_corr/rr_gate_pass` is 1 at every one of the 100 steps. At every step the actor's `old_log_prob` replay compared every SDE step of every trajectory with the rollout (64 per step) and no input, velocity or `prev_sample_mean` digest differed.
- `rr_no_mismatch`: summed over the run, no rollout replay and no training-pass replay differed, and both compared at least one digest.

Reported, not gated:

- the rollout-vs-actor log-prob gap (`rollout_corr/logprob_abs_diff_mean` and `_max`; expected 0 at every step);
- the median step and phase times over steps 2-100 (`gen`, `old_log_prob`, `update_actor`, `update_weights`);
- the reward mean in 20-step blocks;
- peak GPU and host memory;
- the `rr` block of `summary.json`: steps passing, digests compared, mismatches.

## What to commit

Under `results/T23/` on `handoff/h100-h3-image-results-20261123`, commit everything in `<OUT>/T23`:

- `argv.txt`, `commits.txt`, `host-memory.txt`, `ext.txt`, `build.log`, `build_rc.txt`;
- `env.txt`, `nvidia-smi.txt`, `smi.csv`, `host-used-mib.csv`, `phases.txt`;
- `train.log`, `train_rc.txt`, `steps.csv`, `summary.json`, `summary.txt`.

Add `launch.txt` (how it was started, `free -g`, any deviation) and a `SUMMARY.md` line.

`train.log` and `build.log` carry absolute paths in library warnings and Ray's local addresses. Redact as usual (paths, node names, job ids, IPs including the ANSI and URL-encoded forms) and keep every JSON parseable.

## Reference (B200)

`reference/b200/` holds two runs:

- **`steps4/`:** the B200 dry run of this `t23.sh` with `STEPS=4` under the H100 memory limits above, at the three pinned commits:
  - `ok: true`, all six gates;
  - `rr_gate_pass` on 4 of 4 steps: 256 rollout replays and 128 training-pass replays compared, 0 mismatches;
  - log-prob gap 0 at every step;
  - steps 2-4 median 53.3 s (`gen` 10.8, `old_log_prob` 6.6, `update_actor` 28.8, `update_weights` 6.9), step 1 169 s;
  - step 1 reward mean -0.2113;
  - the run itself peaked at 78,372 MiB per GPU and about 361 GiB of host memory;
  - the build was skipped (that checkout was already built for B200): `ext.txt` shows the check.
- **`steps100/`:** the B200 100-step R/R run under the same limits. It was run with verl-omni's `rl_kernel_rr/rr.sh` at the same code (`t23.sh` is that script plus the build and the commit pins). Results:
  - `ok: true`, all six gates;
  - `rr_gate_pass` on 100 of 100 steps: 6,400 rollout replays and 3,200 training-pass replays compared, 0 input, velocity or mean mismatches;
  - log-prob gap 0 at every step.

Stock (T22's `reference/b200/steps100/`) against R/R (`reference/b200/steps100/`), both 100 steps on 1 x 4 B200 with 93 GiB free per GPU:

| metric | stock (T22) | R/R (T23) |
|---|---|---|
| median step s (steps 2-100) | 56.0 | 52.3 |
| median `gen` s | 11.4 | 10.6 |
| median `old_log_prob` s | 11.8 | 5.7 |
| median `update_actor` s | 17.0 | 29.1 |
| median `update_weights` (LoRA sync) s | 15.1 | 6.4 |
| step 1 s | 157.5 | 176.3 |
| total step time s | 5,717 | 5,345 |
| log-prob gap per step, max | median 4.6e-4, largest 9.8e-3 | 0 at every step |
| log-prob gap per step, mean | median 9.3e-5, largest 2.9e-4 | 0 at every step |
| reward mean, 20-step blocks | -0.221, -0.174, -0.099, -0.032, -0.025 | -0.210, -0.133, -0.056, -0.025, -0.022 |
| reward mean, step 1 | -0.2110 | -0.2113 |
| peak GPU of the run (per GPU, without the ballast) | 68,710 MiB | 78,372 MiB |
| peak host used (before the run) | 541,204 MiB (77,022) | 438,050 MiB (67,338) |

What the table shows:

- The R/R `update_actor` is 1.7x the stock one: the grid's training pass on fixed TP4 shards against FSDP2.
- Its `old_log_prob` and LoRA sync are about 2x faster.
- The whole step is about 7 % faster.
- One seed each: the reward curves are reported, not compared for significance.

## Pushes needed

To be removed before this handoff is sent. Each push needs Wenbo's OK.

1. verl-omni: push the branch `rl-kernel/h3-image-rr` (tip `1a22fec2f2f6fbcc65aea8aebf7fa8f9f8d9847b`) to `fusheng-ji/verl-omni`, then drop the `{PIN}` note in "Code".
2. This handoff: push `handoff/h100-h3-image-20261123` (the commit adding this folder) to the fork.

RL-Kernel needs no push: `829fbd0ca` is recreated from two public commits (see "Code").
