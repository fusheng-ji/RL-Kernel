# H100 handoff: Vidu S3 WS2 rerun at the slot_sum heads + row 20 empty-expert test (RFC #1015), 2026-12-10

## Why

The earlier H100 rounds (results `e89f67d7d`, `a83890a51`) ran the WS2 matrix (rows 34-36) on code
from before two router fixes:

- #1044 (rows 34+35) at `22c34df17`: the strict TP router renormalises the top-8 weights with
  `ops.slot_sum` (the released CUDA order) instead of a left fold, so it is bitwise the golden router.
- #1045 (row 36) at `d714a5e74`: the router backward divides by the same `ops.slot_sum`.

This round reruns the WS2 matrix at both heads on H100. It also runs a new row 20 test (#1051,
`ac35654bb`): experts that get no rows must get weight gradients of exactly +0. No earlier run had
an empty expert.

**Code:** `<RLK>` = RL-Kernel at this README's commit. Its parent merges `ac35654bb` (the new test
file only) into #1045's head `d714a5e74`, which contains #1044's head `22c34df17`. S2a exports
`22c34df17` from the checkout's history into a node-local directory and runs it from there.

**Environment:** the same H100 RL-Kernel env as the earlier Vidu rounds (torch 2.13.0+cu130,
Triton 3.7.1), the same `torchrun` wrapper. S0 builds `_C` in place (ninja on `PATH`, as in round 1).
Install nothing.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **S0** | build `_C`, `tests/models/vidu_s3`, then the three new tests by id | 1 H100 | 30 min |
| **S2a** | #1044's WS2 matrix: TP 1/2/4, layers 0 + 1, strict vs golden | 4 H100, one node | 20 min |
| **S2** | #1045's WS2 matrix: TP 1/2/4, EP 1/2/4, layers 0 + 1, strict vs golden and vs autograd | 4 H100, one node | 20 min |
| **S3** | #1045's WS2 matrix on two nodes: TP 1/2/4/8, EP 1/2/4/8, cross-node groups | 2 x 4 H100 | 20 min |

B200 dry run of this handoff (4-GPU node shape; S3 on 2 x 4): S0 225 s (build 2 min, 89 passed,
4 skipped for the checkpoint), S2a 39 s (11/11 gated), S2 45 s (24/24), S3 61 s (46/46). Counts are in
`reference/b200-reference.json`. Run S0 first (it builds `_C`); S2a,
S2 and S3 do not need `_C` and may run in any order after it, or on other nodes from their own checkout.

Same rules as the earlier rounds: clean tree before and after, no NCCL variables except what `stage.sh`
sets for S3, node-local caches (`stage.sh` does it), report failures as they are, redaction,
`git commit -s`, no AI attribution lines.

## Checkout

Fetch the branch with its history (S2a exports `22c34df17` from it; a shallow fetch fails S2a with exit 2).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-vs3-ws2-slotsum-20261210
git worktree add --detach <RLK> FETCH_HEAD
git -C <RLK> log -3 --format='%h %s'
```

The second line must be `Merge the row 20 empty-expert test (#1051) into the WS2 head (#1045)`.

## Stages

```bash
RLK=<RLK> OUT=<OUT> TAG=r3 GPUS=0 bash <RLK>/h100-handoff/vs3-ws2-slotsum-20261210/scripts/stage.sh s0
RLK=<RLK> OUT=<OUT> TAG=r3 GPUS=0,1,2,3 bash <RLK>/h100-handoff/vs3-ws2-slotsum-20261210/scripts/stage.sh s2a
RLK=<RLK> OUT=<OUT> TAG=r3 GPUS=0,1,2,3 bash <RLK>/h100-handoff/vs3-ws2-slotsum-20261210/scripts/stage.sh s2
```

S3, once on each of two nodes (node A is `NODE_RANK=0`):

```bash
RLK=<RLK> OUT=<OUT> TAG=r3 NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<NODE_A> MASTER_PORT=<PORT> IFACE=<IFACE> \
  bash <RLK>/h100-handoff/vs3-ws2-slotsum-20261210/scripts/stage.sh s3
```

Exit 96 means one of the stage's `GPUS=` is busy or missing, or the count is wrong: not a result,
rerun with a new `TAG` once they are free. Exit 4 means the run directory exists: use a new `TAG`.

## Gates

Each stage writes `verdict.txt`; the last line must read `STAGE <s> PASS`.

- **S0:** build PASS, `_C in tree True`, tests PASS with the B200 count, and all three new tests
  `PASSED`:
  - `test_empty_experts_get_exact_zero_weight_grads[False]` and `[True]` (row 20, #1051);
  - `test_select_routes_matches_the_golden_router_bitwise` (#1044).
- **S2a:** `ws2: gated n/n, gated_pass=True` with n = the B200 count in `reference/b200-reference.json`.
- **S2:** same, for #1045's matrix. `strict-grad-vs-autograd` may print `SKIP cuda_oom` (reported
  only, as in round 2); if it completes, keep its relative errors.
- **S3:** node 0's `verdict.txt` reads `ws2: gated n/n, gated_pass=True`; node 1 has no JSON (global
  rank 0 writes it) and reads `STAGE s3 PASS`.

A cell count different from B200 is printed as `FINDING`: report it, do not rerun to make it match.
Reported, not gated: `strict-tp1-vs-golden`, `released-row-tp{n}`, `strict-grad-vs-autograd`.
H100 bits are compared only with H100 bits; never compare a digest with B200.

## Return

```bash
cd <RLK>
for s in s0-r3 s2a-r3 s2-r3 s3-r3/node0 s3-r3/node1; do
  RLK=<RLK> OUT=<OUT> python h100-handoff/vs3-ws2-slotsum-20261210/scripts/collect.py <OUT>/$s <RESULTS>/results/$s
done
```

Push to `handoff/h100-vs3-ws2-slotsum-results-20261210`: `results/` and `results/README.md` with each
stage's verdict, start/end times, exit code, and the GPU model and driver. If `collect.py` refuses a
file, fix it by hand and say so; never push `.private`.
