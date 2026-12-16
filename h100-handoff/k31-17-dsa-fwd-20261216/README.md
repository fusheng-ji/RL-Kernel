# H100 handoff: Kimi-K3.1 strict DSA sparse attention forward (2026-12-16)

## Why

RFC RL-Align/RL-Kernel#924 item 17 (`dsa_sparse_attention_fwd`, PR not opened yet). A new
CUDA kernel `csrc/cuda/attention/k31_dsa_sparse_fwd.cu` gathers exactly the top-2048
selected keys and runs a fixed-order FP32 sparse MLA forward (profile
`k31-sparse-attn-tree-fp32-v1`). B200 (sm_100) is green: 39/39 tests and every strict check
of the benchmark. This round qualifies sm_90.

The bits are checked against the PyTorch golden run on the same GPU and against a one-hot
masked reference. Never compare them with B200 bits.

**Code.** `<RLK>` is RL-Kernel at the parent of this README's commit,
`71d4a54bc` (`feat(kimi-k31): strict DSA sparse attention forward (RFC #924 item 17)`),
on top of `test-kimi-k31` at `924682026`.

**Build.** None with `setup.py`. The op's loader builds the single `.cu` by JIT when
`rl_engine._C` lacks `k31_dsa_sparse_fwd` (it does in every existing build). JIT needs
`ninja` on `PATH` and a node-local `TORCH_EXTENSIONS_DIR`.

**Scripts:** use only these:

* `tests/ops/attention/test_k31_dsa_sparse_fwd.py`
* `benchmarks/benchmark_kimi_k31_dsa_sparse_fwd.py`

| Task | What | Hardware | Cap |
|---|---|---|---|
| **S0** | env check (JIT build) and the test file | 1 H100 | 20 min |
| **S1** | consistency + perf benchmark | 1 H100 | 30 min |

Order: S0 -> S1. If S0 has a failure, still run S1, then report. Both fit on one card
next to other single-card work.

## Rules

* Clean tree before and after. GPU idle at start. Install nothing.
* Report failures as they are: keep the log, change nothing.
* Push only the results branch `handoff/h100-k31-17-dsa-fwd-results-20261216`.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names,
  absolute paths, IP addresses, PCI ids, GPU UUIDs or the hostname md5 prefix. Replace
  absolute paths with `<RLK>`, `<OUT>`, `<ENV>` or `<HOME>`. The JIT build log and
  pytest tracebacks print absolute paths: scrub them.
* Commit with `git commit -s`. No AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-17-dsa-fwd-20261216
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect 71d4a54bc...
mkdir -p <OUT>/S0 <OUT>/S1
```

## S0: env and tests (1 H100)

```bash
cd <RLK>
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<RLK>
export TORCH_EXTENSIONS_DIR=<node-local dir>/ext TMPDIR=<node-local dir>/tmp
unset RL_KERNEL_REQUIRE_EXT
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > <OUT>/S0/gpus-before.txt
python - > <OUT>/S0/env.txt 2>&1 <<'PY'
import torch
import rl_engine.backends.cuda.attention.k31_dsa_sparse_fwd as b
b.backend()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability())
print("backend", b.backend_name())
PY
python -m pytest -v -p no:cacheprovider -rfEs tests/ops/attention/test_k31_dsa_sparse_fwd.py \
  > <OUT>/S0/tests.txt 2>&1
```

**Expected:** `env.txt` shows capability `(9, 0)` and `backend jit`; `tests.txt` shows
`39 passed`, none skipped.

## S1: benchmark (1 H100)

```bash
cd <RLK>   # same exports as S0
python benchmarks/benchmark_kimi_k31_dsa_sparse_fwd.py --out <OUT>/S1 > <OUT>/S1/stdout.txt 2>&1
```

**Expected:** `<OUT>/S1/results.json` and `summary.md`. Every `strict` check `True` in both
layouts (`nonabsorbed`, `absorbed`). The `native` rows are a baseline and may be `False`.
The native baseline at 512 rows in the absorbed layout needs tens of GiB (it fit on B200); an
OOM there is a result to report, not a reason to change the script.

## What only H100 can check

* The kernel compiles for sm_90 and gives the same bits as the golden there (`expf`/`logf`
  and IEEE ops on another architecture).
* Hopper timings for the perf table.

## Return

Push to `handoff/h100-k31-17-dsa-fwd-results-20261216`:

* `results/S0/`: env.txt, tests.txt, gpus-before.txt;
* `results/S1/`: results.json, summary.md, stdout.txt;
* `results/RESULTS.md`: one table with these columns: task; result (passed / strict checks
  true out of total); notes. Add the torch/CUDA versions and the GPU name (no ids).
