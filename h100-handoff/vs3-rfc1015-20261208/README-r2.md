# H100 handoff, round 2: Vidu S3 S2 rerun with the OOM fix (RFC #1015), 2026-12-08

## Why

Round 1 (`handoff/h100-vs3-rfc1015-20261208` at `f43e3ff7e`, results
`handoff/h100-vs3-rfc1015-results-20261208` at `e89f67d7d`) passed S0, S1 and S3. S2 stopped
after 18 of 24 gated cells. It ran out of memory in `strict-grad-vs-autograd`, a reported-only
cell that runs torch autograd over the full golden MoE (15 GiB more on top of 88.6 GiB in use),
so the six gradient cells after it (`moe-grad-tp1/2/4`, `moe-grad-ep1/2/4`) never ran.

The fix (`benchmarks/distributed/vidu_s3_ws2_matrix.py`): a reported-only cell that hits CUDA
out-of-memory is recorded as `SKIP cuda_oom` and the run goes on. Gated cells are unchanged; an
out-of-memory error in a gated cell still fails the run. This round reruns S2 only, to get all
24 gated cells on one node of 4 H100.

**No B200 dry run of this handoff commit:** skipped on Wenbo's call. What did run on B200:
- the code in this commit, with H100's S2 command on 4 B200 each capped at 79 GiB
  (`--gpu-mem-gib 79`). It ran out of memory in the same cell with the same 15 GiB request, then
  logged `SKIP cuda_oom` and passed all 24 gated cells;
- the `stage.sh` idle check (only the stage's own `GPUS=`), with S1 and S2 in parallel on one
  node plus a busy-GPU and a wrong-count refusal.

The two script fixes in this commit were checked locally only (fake run dir and the round-1
results):
- `collect.py` masks torchrun's `host :` lines and no longer writes `<ENV><ENV>`;
- `check.py` no longer mentions S3 when S2 has no JSON.

**Code:** `<RLK>` = RL-Kernel at this README's commit. Its parent merges the fix into round 1's
code; nothing else changed in `rl_engine/` or the tests.

**Environment:** the same H100 RL-Kernel env as round 1 (torch 2.13.0+cu130, Triton 3.7.1), the
same `torchrun` wrapper. No build is needed: the WS2 matrix does not use `_C`, so `env.txt` may
show `ext False`. Install nothing.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **S2** | WS2 matrix on one node: TP 1/2/4, EP 1/2/4, layers 0 + 1, strict vs golden and vs autograd | 4 H100, one node | 20 min |

Round 1 took 1 min for S2 on H100. Same rules as round 1: clean tree before and after, no NCCL
variables, node-local caches (`stage.sh` does it), report failures as they are, redaction,
`git commit -s`, no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-vs3-rfc1015-r2-20261208
git worktree add --detach <RLK> FETCH_HEAD
git -C <RLK> log -2 --format='%H %s'
```

The second line must be `Merge branch 'vs3/ws2' into vs3/handoff-next`.

## S2

```bash
RLK=<RLK> OUT=<OUT> TAG=r2 GPUS=0,1,2,3 bash <RLK>/h100-handoff/vs3-rfc1015-20261208/scripts/stage.sh s2
```

`stage.sh` now checks only the GPUs in `GPUS=`, so other GPUs of the node may be busy. Exit 96
means one of these four is busy, missing, or the count is wrong: not a result, rerun with a new
`TAG` once they are free.

**Gate S2:** `verdict.txt` reads `ws2: gated 24/24, gated_pass=True` and `STAGE s2 PASS`.

Reported, not gated:
- `strict-grad-vs-autograd` is expected to print `SKIP cuda_oom` (as on the capped B200). If it
  completes instead, keep its relative errors;
- `strict-tp1-vs-golden` and `released-row-tp{n}` as in round 1.

If a gated cell fails or the run stops in any other way, report it with `run.log`.

## Return

```bash
cd <RLK>
RLK=<RLK> OUT=<OUT> python h100-handoff/vs3-rfc1015-20261208/scripts/collect.py <OUT>/s2-r2 <RESULTS>/results/s2-r2
```

Push to `handoff/h100-vs3-rfc1015-results-r2-20261208`: `results/s2-r2/` and `results/README.md`
with the verdict, start/end times, exit code, and the GPU model and driver. If `collect.py`
refuses a file, fix it by hand and say so; never push `.private`.
