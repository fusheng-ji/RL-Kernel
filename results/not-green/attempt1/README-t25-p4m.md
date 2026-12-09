# H100 handoff: #872 task 25, P4 Megatron side: the strict MoE layer inside Megatron-core MoELayer (2026-12-10)

Independent of the other T25 handoffs, including the P4 vLLM one (`handoff/h100-rfc872-t25-p4-20261209`); run in
any slot. One H100, about 20 minutes.

## Why

RL-Align/RL-Kernel#872 task 25.

P4 shares one strict MoE layer, `strict_moe_forward`, between rollout and training. The vLLM side is in the P4
handoff. This one checks the training side (commit `2e4132527`): Megatron-core's `MoELayer.forward` is replaced by
`strict_moe_forward` on the layer's own router and expert parameters.
- Experts: `TEGroupedMLP` (TE grouped linear) and `SequentialMLP`.
- R3: Megatron's `RouterReplay` (record / replay forward / replay backward).
- Selective MoE recompute through `tensor_parallel.checkpoint`.

On B200 (router contract skipped as a dry run) every check passed in the Miles image (Megatron-core 0.19). This run
is the first with the SM90 router contract.

It also answers one question the two P4 runs cannot answer alone: whether the strict layer gives the same bits in the
training image (torch 2.14 / CUDA 13.0) and in the rollout environment of the P4 handoff (torch 2.10 / CUDA 12.9).
`scripts/strict_moe_digest.py` (commit `6195c2ec9`) hashes its forward and backward on fixed inputs in both (M3).

**Code:** `<RLK>` = RL-Kernel at this branch's tip (this commit only adds this folder). Nothing is built: the strict
layer uses only PyTorch, and the log line `Core binary extension (_C) unavailable` is expected.

| Stage | What | Where | Cap |
|---|---|---|---|
| **M0** | identity; unit tests under the contract env | Miles image, 1 H100 | 5 min |
| **M1** | real Megatron `MoELayer`, both expert classes, contract env | same | 5 min |
| **M2** | M1 **without** the contract env (negative control: must refuse) | same | 2 min |
| **M3a** | strict-layer digests | same | 2 min |
| **M3b** | the same digests, compared with M3a | the P4 vLLM env, 1 H100 | 2 min |

M0 to M3a run in one container step (`stages.sh`); M3b runs after it, outside the image.

**Gates:**
- M0 `env.txt`:
  - `HEAD:rl_engine 697d1c9e927960a9b1d4ae7a4c394bdceda1086a`, `HEAD:tests 542116b6a5b0c7d6bd0b658b814feae1f0b0311f`,
    `HEAD:scripts 160635023ba64472a850fa1dd392874631559593`, `status []`, `dry_run=unset`;
  - the version line reads `2.14.1+cu130 13.0 0.19.0+8e43d3852 2.17.0+miles NVIDIA H100 ... 1`.
- M0 `tests.txt`: `53 passed, 1 skipped`. The skip is the vLLM patch test (no vLLM in the image). The SM90 router
  row-invariance test runs here (it was the second skip on B200).
- M1 `megatron.json`:
  - `pass` is `true`, and `provenance.router_contract` is `sm90_cublaslt`;
  - for both entries of `layers` (`TEGroupedMLP`, `SequentialMLP`), each of `bound_ok`, `shared_ok`,
    `grads_run_to_run`, `native_close`, `recompute_ok`, `replay_ok` and `row_invariant` is `true`.
- M2: `M2 exit=1`; `no-contract.json` has `pass` `false` and an `error` that names `CUBLAS_WORKSPACE_CONFIG`.
- M3a: `M3a exit=0`.
- Recorded, not gated:
  - M1 `native` per layer (`rows_same_route` of 128, `max_abs_same_route`; B200: 128, 4.9e-4 / 6.1e-4);
  - M3b `compare.equal` per token count, of 8 tensors each, and `compare.differs`.

**What M3b means:** 8/8 at every token count means rollout in the P4 env and training in the Miles image share the
strict MoE bits. Anything less lists which tensors differ. That is a finding to report, not a failure.

**Fallback:**
- If M0 tests fail, keep the log and still run M1 to M3b.
- If the P4 vLLM env is gone, mark M3b not run.

## Placeholders

- `<WORK>`: the work directory of the native Miles H100 handoff (`handoff/h100-miles-inkling2-20261126`). This uses
  only its image, `<WORK>/images/miles-inkling2-mini.sqsh` (the image the INK-56 Miles handoffs run).
- `<RLK>`: a clean checkout of this branch.
- `<OUT>`: an empty output directory.
- `<PY>`: the Python of the environment the P4 vLLM handoff runs in (torch 2.10, vLLM 0.19.1).
- `<PART>`, `<ACCOUNT>`: your Slurm partition and account. Job names stay `exp`.

## Rules

These are the same as for the other handoffs:
- Use a fresh checkout, idle GPUs, and leave the tree clean.
- Set no NCCL variables, install nothing, and change no file in the image or in `<RLK>`.
- Do not set `RL_KERNEL_STRICT_MOE_DRY_RUN` (M0 records it).
- Report failures as they are: keep the log and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-p4m-results-20261210`.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, PCI ids, GPU UUIDs or
  virtual-env directory names in anything pushed.
- Use `git commit -s` and add no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-p4m-20261210
git worktree add --detach <RLK> FETCH_HEAD
git -C <RLK> log -1 --format='%H %s'
mkdir -p <OUT>
cp <RLK>/h100-handoff/rfc872-t25-p4m-20261210/README.md <OUT>/README-t25-p4m.md
```

## M0 to M3a (Miles image)

```bash
srun -p <PART> -A <ACCOUNT> -J exp -N 1 -n 1 --gres=gpu:1 -t 00:30:00 \
  --container-image=<WORK>/images/miles-inkling2-mini.sqsh --container-remap-root --no-container-mount-home \
  --container-writable --container-mounts=<RLK>:<RLK>,<OUT>:<OUT> --container-workdir=/root \
  bash <RLK>/h100-handoff/rfc872-t25-p4m-20261210/stages.sh <RLK> <OUT>
```

**Expected:** `exits.txt` reads `M0 exit=0`, `M1 exit=0`, `M2 exit=1`, `M3a exit=0`.

## M3b (P4 vLLM env, one H100)

```bash
cd <RLK>
srun -p <PART> -A <ACCOUNT> -J exp -N 1 -n 1 --gres=gpu:1 -t 00:10:00 bash -c '
  env CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 PYTHONPATH=<RLK> <PY> scripts/strict_moe_digest.py \
    --out <OUT>/M3/digest-vllm-env.json --compare <OUT>/M3/digest-miles.json > <OUT>/M3/digest-vllm-env.log 2>&1
  echo "M3b exit=$?" >> <OUT>/exits.txt
  <PY> -c "import torch, vllm; print(torch.__version__, torch.version.cuda, vllm.__version__)" >> <OUT>/M3/digest-vllm-env.log'
```

**Expected:** the last two lines of `digest-vllm-env.log` are the `compare` JSON and the version line (torch 2.10,
CUDA 12.9, vLLM 0.19.1).

## Results

Delete `<OUT>/tmp` and `<OUT>/triton`. Push the rest of `<OUT>` to `handoff/h100-rfc872-t25-p4m-results-20261210`
with a `RESULTS.md` that gives:
- M0: the `env.txt` lines (redacted) and the test counts;
- M1: `pass`, `provenance`, and per layer the seven checks and `native`;
- M2: exit code and the `error` line;
- M3: both version lines, and `compare` (`equal` per token count, `differs`).
