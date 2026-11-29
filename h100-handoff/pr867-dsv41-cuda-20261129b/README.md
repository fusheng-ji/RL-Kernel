# H100 handoff: #867 DeepSeek-V4.1 on the #635 kernel set, single-GPU checks (2026-11-29, rev b)

## Why

[RL-Align/RL-Kernel#867](https://github.com/RL-Align/RL-Kernel/pull/867) brings DeepSeek-V4.1-Flash onto
the batch-invariant DSv4 kernel set of #635 (new: Engram, cross-layer KV sharing, the single-pass mHC at
H = 5120, compressor ratios 1 and 2). It is stacked on #635. Like #635, all of its results come from H200
(the layerwise gate on 4 × H200, the 100-step verl run on 8 × H200), and its "How to test" section has no
test counts yet.

This round runs what one H100 can run without a new environment: the DSv4 regression on #867's tree
(the PR says it must stay green), the DSv4.1 tests, and the toy layerwise gate.

**Code under test:** the parent of this branch's commit, `befbe9e15` (#867's head on 2026-11-29, checked
against `refs/pull/867/head`). This commit only adds this README.

**This branch replaces `handoff/h100-pr867-dsv41-cuda-20261129`** (`78eebed33`, on `640f6574f`), which
did not run. Since then #867 gained three commits (6 files, +248 / −227): `0890957c8` a verl engine
provider for DSv4 / DSv4.1 (`rl_engine/integrations/dsv4/verl_provider.py`, changes to `verl_engine.py`
and the launcher), `4b501c445` its design-doc section, `befbe9e15` stop tracking `CLAUDE.md`.
`setup.sh`, `rlkernel-env.lock.txt` and `setup.py` are still identical to #635's `7377e0b3d`; `env.sh`
gained a `MODEL_FAMILY` switch whose default (`dsv4`) leaves the #635 paths as they are.

**Depends on** the #635 handoff (`handoff/h100-pr635-dsv4-cuda-20261129`, README
`h100-handoff/pr635-dsv4-cuda-20261129/`): its S0 builds the RL-Kernel env (`<E2E>/envs/rlk`) that this
round reuses. `setup.sh`, `rlkernel-env.lock.txt` and `setup.py` are identical in both PRs, so the env
fits #867 too.

**Container.** This cluster's hosts have glibc 2.35, so the #635 round builds and runs its env inside the
Ubuntu 24.04 CUDA 13 image under enroot (#635 README, section "S0 on this cluster"). **Every command of
Q0–Q3 that runs the env's Python runs inside that container too**, through the #635 handoff's
`enroot_run.sh` with `RLK867` exported (it then mounts `<RLK867>` as well). `CONTAINER` stays unset.

## What is out of scope, and why

- **The vLLM gate (`check_dsv41_vllm_gate.py`) and the end-to-end runs (`experiments.sh D41 / D41G`).**
  They need the env `rlk41` (torch 2.14, vLLM main `3f86db3` built from source with GCC 14, DeepGEMM
  patched to C++20; design doc `dsv41-design.md` section 10.1). The script that builds it
  (`build_rlk41.sbatch`) is not in the repository. Do not try to reproduce it.
- **The layerwise gate on the release checkpoint.** The release is about 540B expert weights plus 196 GB
  of Engram tables; this round downloads only the metadata.
- **The 8-GPU runs**, for the reason given in the #635 handoff (the scripts run on one 8-GPU node).

## Hardware and time

One H100, on the same node as the #635 round, inside its 12 h GPU job (#635 README, "S0 on this
cluster"). About 30–45 min including the build.

**When:** after #635's R1. If the #635 round stops at its R2 gate, still run this one. Never while a #635
step uses the same GPU.

## Rules

- Do not change any file. Failures are results: keep the logs, put a failed attempt under
  `not-green-attempts/<name>/` with a one-line reason.
- **Do not `pip install` this tree into the RL-Kernel env.** The env has the #635 tree installed in
  editable mode, and the #635 runs depend on it. Build in place and put this tree first on `PYTHONPATH`
  (below); every run checks that it imports this tree.
- The usual redaction and push rules (end of this file).

## Q0: tree, build, metadata

```bash
git clone -b handoff/h100-pr867-dsv41-cuda-20261129b https://github.com/fusheng-ji/RL-Kernel.git <RLK867>
cd <RLK867> && git rev-parse HEAD^    # must be befbe9e158dcda0e142b41797441eac9eeca3a2f
mkdir -p Q
export RLK867=<RLK867>                # plus E2E, RLK, CONDA_ROOT, LOCAL_SCRATCH as in the #635 round
HO=<RLK>/h100-handoff/pr635-dsv4-cuda-20261129

# From here, every command that runs the env's Python runs inside the container, after
# sourcing envset.sh (next to this README; the #635 env, this tree first on PYTHONPATH), e.g.
#   bash $HO/enroot_run.sh bash -c 'source h100-handoff/pr867-dsv41-cuda-20261129b/envset.sh && <command>'
# The commands below are written as they run inside.

# build on the H100 node (the build targets the visible GPU), one GPU visible
CUDA_VISIBLE_DEVICES=0 KERNEL_ALIGN_MOE_SM90=1 TORCH_CUDA_ARCH_LIST=9.0 \
    python setup.py build_ext --inplace > Q/build.log 2>&1; echo "exit=$?" >> Q/build.log
python -c 'import os, rl_engine, rl_engine._C as c; p=os.path.realpath; print(p(rl_engine.__file__), p(c.__file__)); print(hasattr(c, "sm90_moe_fc1_swiglu_quant_forward"), hasattr(c, "stable_topk_per_row_out"))' > Q/ext.txt
git status --porcelain --untracked-files=no > Q/git-status.txt
```

- `Q/build.log` ends in `exit=0`.
- `Q/ext.txt`: both paths inside `<RLK867>`, then `True True`. If a path points at the #635 tree, or
  either is `False`, stop and report.
- `Q/git-status.txt` is empty.

**Metadata** (small files only, no weights), from the release at the revision the PR pins. This needs no
GPU and no container: run it on the login node with the #635 round's download env (S0a, `<E2E>/envs/dl`),
any time before the GPU job:

```bash
<E2E>/envs/dl/bin/huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash --revision 314113f8 \
    --include config.json tokenizer.json 'inference/*' --local-dir <E2E>/models/DeepSeek-V4.1-Flash-meta
ls <E2E>/models/DeepSeek-V4.1-Flash-meta <E2E>/models/DeepSeek-V4.1-Flash-meta/inference > <RLK867>/Q/meta-files.txt
```

If `314113f8` cannot be resolved, use the full revision from the model page that starts with it, and say
so. `envset.sh` exports `DSV41_META` when that directory exists. If the download fails, run Q1–Q3
without it and report which tests then skip.

## Q1: the DSv4 regression on #867's tree (1 GPU)

Inside the container, after `source …/envset.sh` (Q0). The same list as the #635 round's R1 (design doc `dsv4-design.md` section 2.3):

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest -q -p no:cacheprovider -rs \
    tests/ops/logprob_dsv4 tests/ops/mhc tests/models tests/ops/router tests/ops/moe \
    tests/ops/compressor tests/ops/indexer tests/ops/topk tests/ops/attention_dsv4 \
    tests/ops/quant tests/ops/activation tests/ops/gemm/test_dsv4_fp8_linear.py \
    tests/ops/gemm/test_deepgemm_capability.py tests/test_deepgemm_shared_expert.py \
    tests/test_sm90_fused_moe_mlp.py tests/test_sm90_moe_backward.py tests/build \
    > Q/dsv4-regression.txt 2>&1
```

**Expected:** no failure. `tests/models` and `tests/ops/*` now also contain the DSv4.1 tests, so the
counts are higher than in the #635 round. Report the counts and the skip reasons.

## Q2: the DSv4.1 tests (1 GPU)

Inside the container, after `source …/envset.sh`. The PR's list, plus the new provider tests:

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest -q -p no:cacheprovider -rs \
    tests/models/deepseek_v41 tests/ops/mhc tests/ops/engram \
    tests/ops/compressor/test_dsv41_compressor.py tests/ops/topk/test_dsv41_candidates.py \
    tests/integrations/test_dsv4_verl_provider.py \
    > Q/dsv41-tests.txt 2>&1
```

**Expected:** no failure. Skips are reported, not failures: `test_dsv41_act_quant.py` needs `tilelang`,
which the env does not have; tests that need `DSV41_META` skip without it;
`test_dsv4_verl_provider.py` skips as a whole (`needs RL-Align/verl with the engine provider
boundary`): the env's verl is #635's `8c047f4d`, not the RL-Align/verl branch `rlk/engine-provider`.
Do not install that branch; report the skip.

## Q3: the toy layerwise gate (1 GPU)

Inside the container, after `source …/envset.sh`:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/check_dsv41_layerwise_gate.py --out Q/layerwise-toy.json \
    > Q/layerwise-toy.log 2>&1; echo "exit=$?" >> Q/layerwise-toy.log
```

A random checkpoint with the toy config (7 layers, every layer role, one Engram layer), with LoRA and the
training forward. **Expected:** `exit=0`, a pass with 0 differing tokens at every layer, final hidden
states and log-probs identical.

## Sending results back

Push to the new branch `handoff/h100-pr867-dsv41-cuda-results-20261129b`, created from this branch's tip,
under `h100-handoff/pr867-dsv41-cuda-20261129b-results/`:

- `SUMMARY.md`: the GPU (node label, name, memory, driver), the env reused (the #635 round's `rlkernel env
  ok` line and its `S0/container.txt` glibc line), and one row per step: Q0 build and import check, Q1 and Q2 counts with skip reasons, Q3
  verdict. Data only; the conclusions are the owner session's.
- `Q/`: every file above. No model files.
- `not-green-attempts/` for failed attempts.

Before pushing:

- **Redact as in every H100 round:** user and group names, home and site paths (`<HOME>`, `<WORK>`,
  `<E2E>`, `<RLK867>`), job ids, host names and anything computed from them (md5 / sha prefixes), node
  names (`node-a`), IPs, GPU UUIDs, PCI bus IDs in both forms (`XXXXXXXX:XX:XX.X` and `XXXX:XX:XX.X`) and
  `pciXXXX:XX` root complexes, e-mail addresses, tokens (`HF_TOKEN`). Check binaries with `git grep -a`.
- Run `stage_push_validate.sh`.
- `git commit -s`, no AI attribution. Push only the results branch, fast-forward, never force. No PR, no
  comment.
