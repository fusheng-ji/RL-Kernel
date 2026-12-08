# H100 handoff: Qwen3-Next stock train-rollout logprob gap (RFC #428 baseline A, 2026-12-08)

## Why

Baseline A measures how far stock vLLM's rollout logprobs are from stock VIME's training logprobs for the same sampled tokens, with the strict path as the reference. It has run on 4 × B200 at `f763746c`. This round runs the same commit on 4 × H100, so the report covers both architectures.

Everything here is forward only (rollout, prompt logprobs, replay). There is no training step, so it fits in 80 GB like the replay and rollout of the #745 speed test.

Rules 1-7 of `h100-handoff/flink-round-20261116/README.md` still apply:
- clean detached tree;
- `rl_engine._C.__file__` checked before every GPU run;
- an **exclusive** node (vLLM's `/dev/shm` buffers are deleted when another job on the node ends);
- everything redacted before it goes back.

**GPUs:** one node, 4 × H100. **Cap:** 5 h for A-C together (B200: build 1 min, chain 63 min, stock-gap 38 min).

## Code

The bundle `qwen3-next-stock-gap-20261208.bundle` in this directory holds one ref, `local/stock-gap` at `f763746cb2827eb27351faec59b3c5a5f5909ff4`. Its prerequisite is `de517036`, the head of #745 on the fork.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/qwen3-next-e2e-bench     # provides de517036
git bundle verify <THIS_DIR>/qwen3-next-stock-gap-20261208.bundle
git fetch <THIS_DIR>/qwen3-next-stock-gap-20261208.bundle \
  'refs/heads/local/stock-gap:refs/heads/local/stock-gap'
git worktree add --detach <SRC> local/stock-gap                                      # f763746c
cd <SRC> && git config core.fileMode false && git status --porcelain --untracked-files=no   # must be empty
```

`gsm8k-test-questions.jsonl` in this directory is the GSM8K test split's questions, one JSON object per line (`index`, `question`), SHA-256 `0432c7ff3faed784a47c1a218966f1d51676711910b3736adf135fc3bfa5a565`. The runner uses the first 64. Pass this file as is; the report records its hash.

## Environment

Use the #745 rounds' environment unchanged:
- the training environment, with `flash-linear-attention==0.4.2` and `fla-core==0.4.2`;
- `unset CUDA_DEVICE_MAX_CONNECTIONS PYTHONPATH` (the launcher sets the connection limit where Megatron needs it);
- `CUDNN_HOME` and `LD_LIBRARY_PATH` at the base environment's nvidia directories;
- `HF_HUB_OFFLINE=1`, `TRITON_F32_DEFAULT=ieee`;
- `ninja` on `PATH` (FlashInfer compiles its kernels at first use);
- a **short** `TMPDIR` (vLLM's IPC socket paths fail when it is long).

**Compile caches on node-local disk.** On B200 the stock vLLM rollout at TP4 sometimes hung when its compile caches sat on the shared filesystem: one rank could not load a compiled Triton kernel ("CUDA driver error: file not found"). So:

```bash
LOCAL_CACHE=/tmp/<short unique name>                  # node-local disk
export VLLM_CACHE_ROOT=$LOCAL_CACHE/vllm-cache; mkdir -p "$VLLM_CACHE_ROOT"
```

and pass `--vllm-cache $LOCAL_CACHE/steps` in C. At this commit the runner itself sets `VLLM_USE_AOT_COMPILE=0` and `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` for the rollout steps (recorded in the report as `rollout_compile_environment`); do not override them.

Install nothing new.

## A. Build (about 5 min)

```bash
cd <SRC>
python setup.py build_ext --inplace > <OUT>/A/build.log 2>&1
python -c "import rl_engine._C as c; print(c.__file__)" > <OUT>/A/c-file.txt        # must be under <SRC>
git status --porcelain --untracked-files=no                                       # still empty
```

## B. TP4 chain to `l2` (about 1-2 h, four GPUs)

The strict replay step uses the `l2` run's certificate and source clone, so it needs an `l2` run at this commit.

```bash
cd <SRC>; unset CUDA_DEVICE_MAX_CONNECTIONS PYTHONPATH
python tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 --runs-root <OUT>/B/runs \
  --checkpoint <CKPT> --cuda-home <CUDA13> --python <PY> > <OUT>/B/chain.log 2>&1; echo "rc=$?" >> <OUT>/B/chain.log
```

`<CKPT>` is `Qwen/Qwen3-Next-80B-A3B-Instruct` at revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`, as in earlier rounds.

**Gate:** `rc=0`; `preflight`, `layers` and `l2` pass, each run recording `source_commit` `f763746c…`. Stop here if not.

## C. Stock-gap run (about 1-2 h, four GPUs)

```bash
cd <SRC>
L2=$(ls -d <OUT>/B/runs/*-l2-* | tail -1)
python benchmarks/models/qwen3_next/qwen3_next_stock_gap.py --run "$L2" --out <OUT>/C/gap \
  --questions <THIS_DIR>/gsm8k-test-questions.jsonl --vllm-cache "$LOCAL_CACHE/steps" \
  > <OUT>/C/gap.log 2>&1; echo "rc=$?" >> <OUT>/C/gap.log
grep -rl "file not found" <OUT>/C/gap/logs <OUT>/C/gap.log                        # must print nothing
```

Each workload (`synthetic`, `gsm8k`) runs four steps, each in its own processes on the same four GPUs: `rollout-primary`, `rollout-repeat` (stock vLLM TP4, CUDA graphs), `replay-native` (stock VIME, TP2 + SP / EP4 / ETP1 / DP2) and `replay-strict` (strict TP4).

**Gates:**
- `rc=0`, and no "file not found" anywhere in the logs;
- `C/gap/report.json` with `rl_kernel_commit` `f763746c…`, `tracked_tree_dirty: false`, `settings.questions_sha256` as above;
- both workloads have all four pairs under `workloads.<name>.all` (`rollout_decode_vs_prefill`, `rollout_vs_stock_trainer`, `rollout_vs_strict`, `stock_trainer_vs_strict`) and `rollout_repeat` in every group (`synthetic`: `p512-b1`, `p512-b16`, `p512-b64`; `gsm8k`: `gsm8k-64`).

**What this round measures:** the H100 numbers themselves. Report them either way; they are expected to differ from B200 (different kernels). For scale, B200 pooled mean |Δ logprob| (synthetic / GSM8K):

| Pair | B200 synthetic | B200 GSM8K |
|---|---:|---:|
| stock rollout, run to run (common prefix) | 0.0036 | 0.0038 |
| vLLM decode vs its own prefill | 0.0383 | 0.0128 |
| stock rollout vs stock training | 0.0421 | 0.0136 |
| stock rollout vs strict | 0.0416 | 0.0130 |
| stock training vs strict | 0.0352 | 0.0107 |

If a step hangs, record which step and rank, keep its log, and rerun C once with a fresh `LOCAL_CACHE`.

## Send back

Push to a new fork branch `handoff/h100-qwen3-next-stock-gap-results-20261208`, under `results/<A..C>/`. Use `git add -f` for `*.log`.

Include:
- `c-file.txt`, `build.log`, `chain.log`, `gap.log`;
- the run directories' `run.json` and `result.json`;
- `C/gap/report.json`, `C/gap/workers/`, `C/gap/inputs/` and `C/gap/logs/` (skip any `rendezvous` files: they hold host names);
- `nvidia-smi --query-gpu=name,driver_version --format=csv`, and `pip list` for torch, vllm, flashinfer-python, transformer-engine, megatron-core, vime;
- a `SUMMARY.md` with one row per step (rc, duration) and the pooled table above filled with the H100 numbers.

Keep failed attempts under `not-green-attempts/`, unedited. Redact host names, user names, paths, IPs, job ids and environment names before pushing. Do not open a PR or post comments.
