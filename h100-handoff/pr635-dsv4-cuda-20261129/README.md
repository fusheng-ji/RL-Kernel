# H100 handoff: #635 DeepSeek-V4 batch-invariant stack on H100 (2026-11-29)

## Why

[RL-Align/RL-Kernel#635](https://github.com/RL-Align/RL-Kernel/pull/635) makes DeepSeek-V4-Flash bitwise
batch-invariant on SM90: the vLLM rollout's FP32 log-prob of every response token equals the actor's
recompute. All of its results come from H200:

- the single-GPU regression: 1217 passed, 72 skipped on one H200;
- the end-to-end run: verl GRPO with LoRA, 8 × H200 on one node, the real checkpoint's 43 layers, DAPO
  math. Two runs of 100 steps (E2, E3) had `training/rollout_logprobs_mismatch_count` = 0 at every step.

H100 is the same architecture (SM90, 132 SMs), but the memory is 94 GB instead of 141 GB and our nodes have
4 GPUs each. This round checks that the stack builds and stays bitwise on H100, within what one 4-GPU
node allows.

**Code under test:** the parent of this branch's commit, `7377e0b3d` (#635's head on 2026-11-29). This
commit only adds this README.

## What is out of scope, and why

- **The full model (`experiments.sh`: E2, E3, A3) and the 8-GPU runs of the guide.** The guide's scripts
  run on one node with 8 GPUs (`run_dsv4_rlkernel_grpo.sh`: `trainer.nnodes=1`; `run.sh baseline`:
  `NNODES=1 NGPUS_PER_NODE=8`). Our H100 nodes have 4 GPUs, and making the scripts span two nodes is a
  code change for the PR author. At 4 GPUs, the 43-layer actor does not fit either: it peaked at 60 GB
  per H200 with the experts over EP 8; over EP 4 they take twice the space, and the rollout shares the
  GPU.
- **The baseline (verl #7483, `run.sh baseline`).** It is fixed to EP 8 / TP 8 on one node.

Do not change any script to get around this. Report what you see.

## Hardware and time

One H100 node with 4 GPUs, held only by this account (one node of a 2 × 4 allocation is fine if the other
node runs nothing of ours meanwhile).

| Step | GPUs | Time (guide's H200 numbers) |
|---|---|---|
| S0 setup: preflight, `setup.sh rlkernel`, `setup.sh data` | none (needs network) | 3–4 h + the checkpoint download (~160 GB) |
| R1 single-GPU regression | 1 | ~10 min |
| R2 gate on the real checkpoint | 2 | 30–60 min |
| R3a RL-Kernel + verl, 2 layers, no EP, 20 steps | 4 | ~1 h |
| R4 negative control, 3 steps | 4 | ~15 min |
| R3b RL-Kernel + verl, 4 layers, EP 4 / DP 4, 20 steps | 4 | ~1 h |
| R5 ablation (optional) | 4 | ~1 h |

About 4–5 h of GPU time after the setup. On this cluster S0 is split (section "S0 on this cluster"): the
data download needs no GPU and runs first on the login node; the env build runs in the container on the
GPU node, about 4 h, so the GPU job is one node for 12 h.

## Placeholders and rules

- `<RLK>`: a fresh clone of the fork at this branch. `<E2E>`: the guide's `LORA_E2E_ROOT`, on the shared
  filesystem, with at least **300 GB** free (checkpoint ~160 GB, the RL-Kernel env, source builds,
  outputs; no baseline env). Not under the home quota.
- Follow `scripts/verl_e2e_lora/README.md` (the guide) for everything not said here. **Do not change pins
  or scripts.** If a locked package is not found, the guide says to install the nearest version and report
  it; do exactly that and nothing more.
- Failures are results: keep the logs, put a failed attempt under `not-green-attempts/<name>/` with a
  one-line reason, and do not rerun with changed settings unless this README lists the change.
- The usual redaction and push rules (end of this file).

## S0 on this cluster: glibc 2.35, so enroot (update, 2026-11-29)

The first S0 attempt (2026-11-29) stopped at step 2 below: the login node and the GPU nodes run Ubuntu
22.04.5 with glibc 2.35, and none has `singularity` or `apptainer`; the GPU nodes have `enroot`. Keep
that attempt's `S0/preflight.txt` as it is. **This section replaces step 2's stop**; everything else
below still holds.

Why this is not a script change: the guide builds the RL-Kernel env on any host and needs glibc ≥ 2.38
only to *load* some of its wheels (flash-attn; guide section 1, `run.sh` lines 17–18). Its own answer is
to run inside an Ubuntu 24.04 CUDA 13 image, the one named in the guide
(`nvidia/cuda:13.0.2-devel-ubuntu24.04`). Here that image runs under enroot instead of Singularity, and
**every step that runs code from the env runs inside it**, the setup included, with `CONTAINER`
**unset**. The scripts then see a glibc 2.39 host and take their normal path; no file of the PR is
touched, and the paths inside the container are the host paths (the same directories are mounted at the
same places).

`enroot_run.sh` (next to this README) does one `enroot start` with the settings of the earlier H100
enroot rounds: `ENROOT_MOUNT_HOME=n`, the enroot data/runtime/temp directories on node-local disk,
`PYTHONNOUSERSITE=1`, `<E2E>`, `<RLK>` (and `<RLK867>` for the #867 round) and the conda install
mounted at their host paths, and host variables that would point at host tools or trees
(`PYTHONPATH`, `LD_LIBRARY_PATH`, `CUDA_HOME`, `CC`, `CXX`, `CONDA_*`, `CONTAINER`, `TMPDIR`) unset.
On this cluster enroot passes no host variable into the container, and the image's
`/etc/environment` sets `PATH` and `LD_LIBRARY_PATH` (S0b attempts 1 and 2, 2026-11-29: first no
`conda` on `PATH`, then `LORA_E2E_ROOT` / `HOME` unset, so `setup.sh` wrote its env into the
container's own filesystem). So `enroot_run.sh` writes the caller's environment (for example
`LORA_E2E_ROOT=…`, `LAYERS=…`, `N_GPUS=…` in front of the call, `CUDA_VISIBLE_DEVICES`, the `SLURM_*`
variables) to a private file under `<E2E>/home/.enroot_run/`, sources it inside and deletes it, minus
the host variables above and the enroot / module / `NVIDIA_*` ones; then it sets `PATH` (the conda
install's `bin`, then the image's own `PATH`), `HOME` and `PYTHONNOUSERSITE=1`. `LD_LIBRARY_PATH` and
`NVIDIA_*` inside stay the image's own (image directories only), as in the guide's container route.
`HOME` inside is `<E2E>/home`, so caches stay on `<E2E>` and nothing from the real home is seen. It
keeps the working directory. Export before using it:

```bash
export E2E=<E2E> RLK=<RLK> CONDA_ROOT=<the conda install setup.sh will call> LOCAL_SCRATCH=<node-local disk>
HO=$RLK/h100-handoff/pr635-dsv4-cuda-20261129
```

**S0a: the data, now, on the login node (no GPU, no container).** `setup.sh data` needs only a Python
with `huggingface_hub`, and the guide lets you choose it (`PY`). Use a small env of its own:

```bash
conda create -y -p <E2E>/envs/dl -c conda-forge python=3.12 huggingface_hub
cd <RLK>/scripts/verl_e2e_lora
export LORA_E2E_ROOT=<E2E>
PY=<E2E>/envs/dl/bin/python LAYERS=2 bash setup.sh data > <out>/S0/data-L2.log 2>&1
PY=<E2E>/envs/dl/bin/python LAYERS=4 bash setup.sh data > <out>/S0/data-L4.log 2>&1
```

Run it in tmux. It may run through the maintenance if the login node and the filesystem stay up; if a
long download is not allowed on the login node, do it as the first step of the GPU job instead. Success
as in step 4 below: `missing shards []`, `[0, 0]`, `[0, 0, 4, 128]`.

**S0b: the image and the RL-Kernel env, on the GPU node of the allocation (about 4 h).** Everything from
here on is one exclusive 4-GPU node.

1. Image, once, into `<E2E>/enroot/` (shared, so later jobs reuse it):
   ```bash
   mkdir -p $E2E/enroot && cd $E2E/enroot
   export ENROOT_MOUNT_HOME=n ENROOT_DATA_PATH=$LOCAL_SCRATCH/enroot-img/data ENROOT_RUNTIME_PATH=$LOCAL_SCRATCH/enroot-img/run ENROOT_TEMP_PATH=$LOCAL_SCRATCH/enroot-img/tmp
   mkdir -p $LOCAL_SCRATCH/enroot-img/{data,run,tmp}
   enroot import -o cuda13-u2404.sqsh 'docker://nvidia/cuda:13.0.2-devel-ubuntu24.04' > img-import.log 2>&1
   enroot create --name img-tools cuda13-u2404.sqsh
   enroot start --root --rw img-tools sh -c 'apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git curl ca-certificates patch procps && apt-get clean' > img-apt.log 2>&1
   enroot export -o cuda13-u2404-tools.sqsh img-tools && enroot remove -f img-tools
   ```
   The image has no git (the guide says so too); `setup.sh` clones with git, downloads with curl and
   applies the DeepGEMM fix with `patch`. Nothing else is added to the image.
2. Record the container, into `S0/container.txt`:
   ```bash
   bash $HO/enroot_run.sh sh -c 'ldd --version | head -1; head -2 /etc/os-release; echo CUDA_VERSION=$CUDA_VERSION; nvcc --version | tail -2; nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader; nproc; dpkg-query -W git curl patch procps; command -v conda; echo PATH=$PATH; echo LD_LIBRARY_PATH=$LD_LIBRARY_PATH; echo CONTAINER=${CONTAINER:-unset} PYTHONPATH=${PYTHONPATH:-unset} CUDA_HOME=${CUDA_HOME:-unset}'
   ```
   Also `sha256sum` of both `.sqsh` files. (This image has no `/usr/local/cuda/version.json`, and
   `enroot import` prints no digest; `CUDA_VERSION`, `nvcc` and the two hashes stand in for them.)
   **Expected:** glibc 2.39, Ubuntu 24.04, CUDA 13.0, the 4 GPUs, `conda` found under `CONDA_ROOT`,
   `PATH` starting with `CONDA_ROOT/bin`, `CONTAINER`, `PYTHONPATH` and `CUDA_HOME` `unset`.
   If the GPUs are not visible inside, stop and report.
3. The RL-Kernel env, inside the container, with all 4 GPUs visible (`_C` is built for the GPU it sees):
   ```bash
   cd $RLK/scripts/verl_e2e_lora
   LORA_E2E_ROOT=$E2E bash $HO/enroot_run.sh bash setup.sh rlkernel > <out>/S0/setup-rlkernel.log 2>&1
   ```
   Success line as in step 3 below (`rlkernel env ok`, the same versions, `gpus 4 NVIDIA H100 …`). If
   the vLLM build fails, send `src/vllm-build.log`.

**R1–R5: run every command of their sections inside the container**, from the same directory, by putting
`bash $HO/enroot_run.sh` in front, for example
`LAYERS=2 N_GPUS=4 bash $HO/enroot_run.sh bash run.sh rlkernel` and
`bash $HO/enroot_run.sh $E2E/envs/rlk/bin/python compare.py $E2E/outputs/rlkernel_*`. For R1, run the
`export`s, the `python -c` check and the `pytest` together in one `bash $HO/enroot_run.sh bash -c '…'`.
`CONTAINER` stays unset throughout. Several `enroot_run.sh` calls at once (a run plus `compare.py`) are
fine.

**Time on the GPU node:** S0b about 4 h (image ~15 min, setup 3–4 h), then R1–R5 4–5 h, then the #867
round about 1 h: ask for **one exclusive 4-GPU node with `--time=12:00:00`**. Not during the maintenance
(2026-11-30 06:30 to 2026-12-02 17:00).

## S0: setup (no GPU)

```bash
git clone -b handoff/h100-pr635-dsv4-cuda-20261129 https://github.com/fusheng-ji/RL-Kernel.git <RLK>
cd <RLK> && git rev-parse HEAD^    # must be 7377e0b3df232ce4fdad1647daf53ddc3171093a
cd scripts/verl_e2e_lora
export LORA_E2E_ROOT=<E2E> LAYERS=2
```

1. **Preflight**, into `S0/preflight.txt`:
   - `ldd --version | head -1`, `cat /etc/os-release | head -2`, `which singularity apptainer enroot`;
   - `nvidia-smi` on a GPU node, `nproc`, `free -g`, `ulimit -u`, `df -h <E2E>`;
   - whether the login node and the GPU nodes can reach GitHub, PyPI, download.pytorch.org, the verl
     wheelhouse and Hugging Face (`curl -sI` each, one line per host).
2. **glibc.** The guide needs glibc ≥ 2.38 on the host, or a Singularity image (`CONTAINER`). If glibc is
   older **and** there is no `singularity`/`apptainer`, stop here and report: the scripts do not support
   enroot, and adapting them is not part of this round.
3. `bash setup.sh rlkernel`. Success line: `rlkernel env ok` with `torch 2.13.0+cu130 ... 13.0 | vllm
   20260817.dev33+g1a6542cde | deep_gemm 2.6.1+e21c821 | flash_mla 1.0.0+a8f794d`. If the vLLM build fails,
   send `src/vllm-build.log`. If the build needs a GPU or a compute node, run it there as one step and say
   so.
4. `LAYERS=2 bash setup.sh data`, then `LAYERS=4 bash setup.sh data` (the second only cuts another view
   from the downloaded checkpoint). Success: `missing shards []`, layer types `[0, 0]` for L2 and
   `[0, 0, 4, 128]` for L4.
5. **Do not run `setup.sh baseline`.**

## R1: single-GPU regression (1 GPU)

In the RL-Kernel env, set up the way `run.sh`'s `use_rlk_env` does it (a conda prefix, not a venv), from
`<RLK>`:

```bash
export CUDA_HOME=<E2E>/envs/cuda130-home RL_KERNEL_REQUIRE_EXT=1   # or SYSTEM_CUDA_HOME if you set one in S0
export PATH=$CUDA_HOME/bin:<E2E>/envs/rlk/bin:$PATH LD_LIBRARY_PATH=<E2E>/envs/rlk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p R1
python -c 'import rl_engine._C as c, torch; print(c.__file__, c.sm90_moe_fc1_swiglu_quant_forward, torch.cuda.get_device_properties(0).multi_processor_count)'
CUDA_VISIBLE_DEVICES=0 python -m pytest -q -p no:cacheprovider -rs \
    tests/ops/logprob_dsv4 tests/ops/mhc tests/models tests/ops/router tests/ops/moe \
    tests/ops/compressor tests/ops/indexer tests/ops/topk tests/ops/attention_dsv4 \
    tests/ops/quant tests/ops/activation tests/ops/gemm/test_dsv4_fp8_linear.py \
    tests/ops/gemm/test_deepgemm_capability.py tests/test_deepgemm_shared_expert.py \
    tests/test_sm90_fused_moe_mlp.py tests/test_sm90_moe_backward.py tests/build \
    > R1/pytest.txt 2>&1
```

- This is the command of `docs/architecture/dsv4-design.md` section 2.3. The PR description lists
  `tests/ops/mhc_dsv4`, which does not exist at `7377e0b3d`; use `tests/ops/mhc` as above.
- The first line must print a path inside `<RLK>`, a function, and `132`. If `_C` has no
  `sm90_moe_fc1_swiglu_quant_forward`, the MoE kernels were not built (`KERNEL_ALIGN_MOE_SM90=1`): stop and
  report.
- **Expected:** no failure. H200: `1217 passed, 72 skipped`. Report the H100 counts and the skip reasons
  (`-rs`).

## R2: gate on the real checkpoint (2 GPUs, `LAYERS=2`)

```bash
cd <RLK>/scripts/verl_e2e_lora
LAYERS=2 GATE_GPU_UTIL=0.8 bash run.sh gate
```

- `GATE_GPU_UTIL=0.8` is the guide's H100 setting.
- **Expected:** both `vllm_gate*.log` and `layerwise_gate.log` pass with zero differing tokens, and
  `verl_engine.log` ends in `VERL ENGINE PASS`. `vllm_ablation.log` must run to the end; its differences
  are expected (report its log-prob line).
- **If any check fails, stop here** and send the logs and JSON reports: the training runs would repeat the
  failure.

## R3a: RL-Kernel + verl, 2 layers, no EP (4 GPUs, 20 steps)

```bash
LAYERS=2 N_GPUS=4 bash run.sh rlkernel
```

- After step 3, from another shell: `python3 compare.py <E2E>/outputs/rlkernel_*`. Every row must show
  `rollout_logprobs_mismatch_count` 0, `actor/old_logprobs_mismatch_count` 0 and a nonzero
  `actor/grad_norm`. If not, stop the run and report (the guide explains what a mismatch at step 1 or
  later means).
- **Out of memory:** only the guide's list, in its order (`GPU_UTIL=0.3`; then `TOKENS_PER_GPU=3072
  MAX_RESPONSE_LENGTH=1024`). Note what worked. Do not go below 2 layers.
- Set `RAY_NUM_CPUS` to the CPUs of the job step if `nproc` is larger than what you may use (the guide's
  `ulimit -u` warning).

## R4: negative control (4 GPUs, 3 steps)

```bash
LAYERS=2 N_GPUS=4 bash run.sh control
```

**Expected:** mismatch 0 at step 1, nonzero from step 2.

## R3b: RL-Kernel + verl, 4 layers, EP 4 / DP 4 (4 GPUs, 20 steps)

```bash
LAYERS=4 N_GPUS=4 ACTOR_EP=4 ROLLOUT_DP=4 RECOMPUTE=1 RL_KERNEL_DSV4_PERSIST_W8=0 bash run.sh rlkernel
```

- This is the full-model configuration of `experiments.sh` (EP in the actor and the rollout, activation
  recompute, E4M3 expansion per call) at 4 layers on one node. It covers all three attention types and
  the expert all-to-all, which R3a does not.
- Same checks as R3a. **Out of memory is a result here:** report it with the rank, the phase and the
  peak; try only `GPU_UTIL=0.3` once, then stop.

## R5 (optional, if time remains): ablation

```bash
LAYERS=2 N_GPUS=4 bash run.sh ablation
```

Expected: a nonzero mismatch count and a shorter `timing_s/gen` than R3a.

## Sending results back

Push to the new branch `handoff/h100-pr635-dsv4-cuda-results-20261129`, created from this branch's tip,
under `h100-handoff/pr635-dsv4-cuda-20261129-results/`:

- `SUMMARY.md`: hardware (node-a, GPU name, memory, driver, SM count), S0 findings (glibc, container,
  network, any package installed at a nearest version), and one row per step with its verdict and key
  numbers. For R3a / R3b / R5: steps completed, bitwise every step (yes / no), first mismatching step,
  `actor/old_logprobs_mismatch_count`, mean `timing_s/step`, `gen`, `old_log_prob`, `update_actor`,
  `update_weights`, peak memory, any setting changed after an OOM. Data only; the conclusions are the
  owner session's.
- `S0/`: `preflight.txt` (both attempts), `container.txt` with the two `sqsh` hashes and the
  apt versions, `img-import.log`, `img-apt.log`, `data-L2.log`, `data-L4.log`, `setup-rlkernel.log` (or
  its last 200 lines if it is long), the `rlkernel env ok` and `setup.sh data` lines,
  `src/vllm-build.log` only if the build failed.
- `R1/pytest.txt`; `R2/`: the gate logs and JSON reports; `R3a/`, `R4/`, `R3b/`, `R5/`: per run
  `summary.md`, `summary.json`, `run_info.txt`, `metrics.jsonl`, `train.log` and the `compare.py` output.
  No checkpoints, dumps or model files.
- `not-green-attempts/` for failed attempts.

Before pushing:

- **Redact as in every H100 round:** user and group names, home and site paths (`<HOME>`, `<WORK>`,
  `<E2E>`), job ids, host names and anything computed from them (md5 / sha prefixes), node names
  (`node-a`), IPs, GPU UUIDs, PCI bus IDs in both forms (`XXXXXXXX:XX:XX.X` and `XXXX:XX:XX.X`) and
  `pciXXXX:XX` root complexes, e-mail addresses, tokens (`HF_TOKEN`). Check binaries with `git grep -a`.
- Run `stage_push_validate.sh`.
- `git commit -s`, no AI attribution. Push only the results branch, fast-forward, never force. No PR, no
  comment.
