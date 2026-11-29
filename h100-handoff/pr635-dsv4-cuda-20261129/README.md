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

About 4–5 h of GPU time after the setup. S0 needs no GPU and can run before an allocation starts.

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
- `S0/`: `preflight.txt`, the `rlkernel env ok` and `setup.sh data` lines, `src/vllm-build.log` only if
  the build failed.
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
