# H100 handoff: Qwen3-Next strict-path ablation, bitwise subset (RFC #428 baseline B, 2026-12-08)

## Why

Baseline B starts from the certified strict path (A0). Each row A1–A11 switches **one** strict component back to each engine's own stock provider: vLLM on the rollout side, VIME/Megatron/FLA/TE on the replay side. It then measures where, and how much, rollout and replay logprobs stop matching. It has run on 4 × B200.

This round runs the drift half on 4 × H100:
- **Rows:** every row, on the `l2` raw-bit matrix. Per row: how many of the 16 cells stay raw-bit equal, and the first layer and sub-node that differs.
- **GSM8K:** A0 and every row. Per row: the rollout-vs-replay logprob drift on 64 GSM8K responses, frozen from B200's A0.

The stock providers pick different kernels on Hopper (tiles, attention backend, GDN kernels). So the B200 results may not hold here, in particular A6 being raw-bit equal.

**Not in this round:**
- training timing: the strict TP4 actor's forward + backward does not fit in 80 GB;
- rollout and replay timing;
- the 48-layer drift profile (`--skip-profile`; the matrix and the first drift are unchanged).

Rules 1-7 of `h100-handoff/flink-round-20261116/README.md` still apply:
- clean detached tree;
- `rl_engine._C.__file__` checked before every GPU run;
- an **exclusive** node (vLLM's `/dev/shm` buffers are deleted when another job on the node ends);
- everything redacted before it goes back.

**GPUs:** one node, 4 × H100 (one 4-GPU half; the rows need TP4).

**Cap:** 10 h in total. `run.sh` starts no step that would end past `CAP_HOURS=9.5` (default), which leaves 30 min to send results back.

**B200 durations:**

| Step | B200 duration |
|---|---|
| build | 1 min |
| chain to `l2` | 63 min |
| one row | 15 min raw-bit equal, about 25 min drifting |
| GSM8K | about 10 min per row |
| total | about 8.5 h |

Rows that do not fit are recorded as `SKIP … (cap)`. The row order is by priority: `A1 A6 A11 A9 A2 A7 A4 A3 A5 A8a A8b A10 A4b`.

## Code

The bundle `qwen3-next-ablation-b-20261208.bundle` in this directory holds one ref, `local/qwen3-next-ablation-b` at `d1aa7ccf0b45816d69dff149c19982035d3e4c4c`. Its prerequisite is `de517036`, the head of #745 on the fork (the same as baseline A's handoff).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/qwen3-next-e2e-bench     # provides de517036
git bundle verify <THIS_DIR>/qwen3-next-ablation-b-20261208.bundle
git fetch <THIS_DIR>/qwen3-next-ablation-b-20261208.bundle \
  'refs/heads/local/qwen3-next-ablation-b:refs/heads/local/qwen3-next-ablation-b'
git worktree add --detach <SRC> local/qwen3-next-ablation-b                          # d1aa7ccf
cd <SRC> && git config core.fileMode false && git status --porcelain --untracked-files=no   # must be empty
```

The other files in this directory:

| File | SHA-256 | What it holds |
|---|---|---|
| `gsm8k-prompts.json` | `77c39ae7fa32711a007b118455e760b110f706fb49307eb78f62b48d8009a1f1` | the 64 GSM8K prompt token ids |
| `gsm8k-tokens.json` | `4bf25259cef9f4f6206a2bb22a58a85c9c2c4deea3e68ea401722cf2869db9d6` | the responses A0 sampled on B200 (20,604 tokens), frozen |
| `run.sh` | | the runner for A-C |

Every row scores these same tokens on both sides, so the H100 and B200 numbers compare directly. Pass the files as they are.

## Environment

Use baseline A's environment unchanged:
- the training environment, with `flash-linear-attention==0.4.2` and `fla-core==0.4.2`;
- `CUDNN_HOME` and `LD_LIBRARY_PATH` at the base environment's nvidia directories;
- `ninja` on `PATH` (FlashInfer compiles its kernels at first use);
- a **short** `TMPDIR` (vLLM's IPC socket paths fail when it is long).

`run.sh` also sets:
- `unset CUDA_DEVICE_MAX_CONNECTIONS PYTHONPATH`;
- `PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRITON_F32_DEFAULT=ieee`;
- `VLLM_USE_AOT_COMPILE=0 TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` (every engine here is eager, so this changes no kernel);
- `VLLM_CACHE_ROOT=<OUT>/vllm-cache`.

**Put `<OUT>` on node-local disk, with about 250 GB free.** The chain and the rows keep their Triton caches under their run directories. Each row writes about 14 GB of tensors, of which only the JSON files go back. Shared-filesystem Triton caches lost compiled kernels mid-compile on B200.

Install nothing new.

## A-C. One command

```bash
cd <THIS_DIR>
SRC=<SRC> OUT=<OUT> CKPT=<CKPT> CUDA13=<CUDA13> PY=<PY> CAP_HOURS=9.5 bash run.sh > <OUT>/run.log 2>&1
```

`<CKPT>` is `Qwen/Qwen3-Next-80B-A3B-Instruct` at revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`, as in earlier rounds.

`run.sh` logs every step to `<OUT>/steps.txt` as `START`, `END <step> rc=<n>` or `SKIP`. Rerunning it resumes and skips finished steps, but the cap counts again from the rerun.

### A. Build

```bash
python setup.py build_ext --inplace                                       # <OUT>/A/build.log
python -c "import rl_engine._C as c; print(c.__file__)"                   # <OUT>/A/c-file.txt
```

**Gate:** `END build rc=0`:
- `c-file.txt` is under `<SRC>`;
- the tree is still clean.

`run.sh` stops if not.

### B. TP4 chain to `l2`

```bash
python tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 --runs-root <OUT>/B/runs \
  --checkpoint <CKPT> --cuda-home <CUDA13> --python <PY>                  # <OUT>/B/chain.log
```

**Gate:** `END chain rc=0`:
- `preflight`, `layers` and `l2` pass;
- each run records `source_commit` `d1aa7ccf…`.

`run.sh` stops if not. This `l2` run is A0, and its matrix and frozen inputs are what every row is compared on.

### C. Rows and GSM8K, in priority order

First `gsm8k-A0`: the strict path on the frozen tokens. Then, for each row:
- `l2-<row>`: the row on the `l2` matrix, without the profile capture.
  ```bash
  <l2 run>/source/tools/validation/models/qwen3_next/qwen3_next_ablation.py \
      --l2-run <l2 run> --row <row> --out <OUT>/C/rows/<row> --skip-profile
  ```
- `gsm8k-<row>`: the row on the frozen GSM8K tokens.
  ```bash
  <l2 run>/source/benchmarks/models/qwen3_next/qwen3_next_ablation_bench.py --run <l2 run> \
      --out <OUT>/C/gsm8k --rows A0,<row> --steps gsm8k-rollout,gsm8k-replay
  ```
Last, `gsm8k-report` rebuilds `<OUT>/C/gsm8k/report.json` over every finished row, from the cached results.

A row that fails is recorded with its `rc`, and the next row starts. If a step hangs, record which step and rank, keep its log, and kill only that step's processes.

**Gates:**
- **`gsm8k-A0`:** `rc=0`, and `report.json` has A0's `rollout_vs_replay.bitwise_equal_fraction` = 1.0. A0 is the certified strict path, so anything else is a finding: report it first.
- **Each `l2-<row>`:** `rc=0`, and `C/rows/<row>/ablation-result.json` has `l2_matrix_status` and a `summary` with `cells`, `cells_logprobs_bitwise_equal` and `first_drift`. `row` is the row and `source_commit` is `d1aa7ccf…`.
- **Each `gsm8k-<row>`:** `rc=0`. Both `C/gsm8k/workers/<row>-gsm8k-rollout.json` and `<row>-gsm8k-replay.json` exist; `run.sh` checks this, because the bench records a failed worker and still exits 0.
- **Logs:** no "CUDA driver error: file not found" in `C/gsm8k/logs/` or `C/rows/*.log`.

**What this round measures:** the H100 numbers themselves. Report them either way. For comparison, B200 (rows at `a45d6390`, GSM8K at `87df63a9`, same row code):

| Row | Strict component replaced | B200 l2 cells raw-bit equal | B200 first drift | B200 GSM8K tokens bitwise | B200 GSM8K p99 \|Δ logprob\| |
|---|---|---:|---|---:|---:|
| A0 | none | 16/16 | – | 100% | 0 |
| A1 | `VLLM_BATCH_INVARIANT` off | 16/16 | none | 100% | 0 |
| A2 | dense GEMM (incl. LM head, router) | 0/16 | L0 GDN mixer | 63.8% | 0.171 |
| A3 | TP all-reduce | 0/16 | L0 GDN mixer | 62.7% | 0.194 |
| A4 | GDN conv + recurrence | 0/16 | L0 GDN mixer | 62.6% | 0.189 |
| A4b | GDN conv | 0/16 | L0 GDN mixer | 62.6% | 0.194 |
| A5 | MoE routing + combine | 0/16 | L0 MoE | 62.9% | 0.182 |
| A6 | MoE grouped GEMM | 16/16 | none | 100% | 0 |
| A7 | attention core | 0/16 | L3 attention | 62.9% | 0.189 |
| A8a | zero-centred RMSNorm | 0/16 | L0 post-attention norm | 91.1% | 0.083 |
| A8b | gated RMSNorm | 0/16 | L0 GDN mixer | 62.6% | 0.180 |
| A9 | vocab-parallel logprob | 0/16 | logprob only | 81.9% | 2e-7 |
| A10 | RoPE | 0/16 | L3 attention | 62.6% | 0.190 |
| A11 | all of the above | 0/16 | L0 GDN mixer | 50.6% | 0.183 |

## Send back

Push to a new fork branch `handoff/h100-qwen3-next-ablation-b-results-20261208`, under `results/<A..C>/`. Use `git add -f` for `*.log`.

Include:
- `steps.txt`, `run.log`, `A/c-file.txt`, `A/build.log`, `B/chain.log`;
- the `B/runs/*` directories' `run.json` and `result.json`;
- per row:
  - `C/rows/<row>.log`;
  - `C/rows/<row>/ablation-result.json`, `run.json` and `ablation.log`;
  - `C/rows/<row>/matrix/l2-matrix.json`, `first-divergence.json`, `processes.json` and `environment.json`;
  - `C/rows/<row>/matrix/rollout.log` and `recompute.log`;
- `C/gsm8k/report.json`, `C/gsm8k/workers/*.json`, `C/gsm8k/logs/` and `C/gsm8k.log`;
- `nvidia-smi --query-gpu=name,driver_version --format=csv`, and `pip list` for torch, vllm, flashinfer-python, transformer-engine, megatron-core, vime;
- a `SUMMARY.md` with one row per step (rc, duration) and the table above with an H100 column for each B200 column.

No tensor files (`*.pt`, `*.so`, `first-divergence/`, `rollout/`, `recompute/`). Skip any `rendezvous` files: they hold host names.

Keep failed attempts under `not-green-attempts/`, unedited. Redact host names, user names, paths, IPs, job ids and environment names before pushing. Do not open a PR or post comments.
