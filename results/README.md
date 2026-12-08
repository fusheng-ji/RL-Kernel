# Vidu S3 (RFC #1015) on H100: results

Handoff `handoff/h100-vs3-rfc1015-20261208` at `f43e3ff7e`; `<RLK>` = a detached worktree at that commit
(`git log -2` second line: `Merge branch 'vs3/ws2' into vs3/h100`), clean before and after every stage
(`tree_before.txt` / `tree_after.txt` empty). Scripts: the handoff's `stage.sh`, `check.py`, `collect.py`, unchanged.

- **GPU:** NVIDIA H100 (94 GB), driver 580.178.04, CUDA 13.0; one node of 4 GPUs for S0-S2, two such nodes for S3.
- **Environment:** the RL-Kernel H100 env of items 31 / 35: torch 2.13.0+cu130, Triton 3.7.1, cc 9.0. This env has no
  `torchrun` script, so `torchrun` on `PATH` was a two-line wrapper running `python -m torch.distributed.run` in the same
  env. Nothing was installed. No NCCL variables in S0-S2; S3 only `IFACE` (stage.sh sets `NCCL_SOCKET_IFNAME` /
  `GLOO_SOCKET_IFNAME` = `<IFACE>`) and `NCCL_RUNTIME_CONNECT=0` (set by stage.sh).
- **Placement:** S0 -> S1 -> S2 one after another on node-b (`GPUS=0` / `0` / `0,1,2,3`, each step holding the node's
  4 GPUs because stage.sh's idle check covers the whole node), S3 on both nodes with node-a as `NODE_RANK=0`.
  Every stage ran once, `TAG=r1`; no exit 96.
- **collect.py:** refused one file, `s2-r1/run.log` (torchrun's failure summary names the host in 4 `host :` lines).
  That file was written by hand with collect.py's own substitutions plus the host name replaced by `node-b`; the
  private-value check then found nothing. Every other file is collect.py's output unchanged.

| Stage | Start (UTC) | End (UTC) | stage.sh exit | rc.txt | Verdict |
|---|---|---|---|---|---|
| s0-r1 | 2026-12-08T18:13:18Z | 2026-12-08T18:19:43Z | 0 | build rc=0 pytest rc=0 | STAGE s0 PASS |
| s1-r1 | 2026-12-08T18:19:48Z | 2026-12-08T18:24:30Z | 0 | row10 rc=0 row09 rc=0 row15 rc=0 row16 rc=0 row17 rc=0 row26 rc=0 row18 rc=0 row19 rc=0 row20 rc=0 row11_12 rc=0 row13 rc=0 row14 rc=0 | STAGE s1 PASS |
| s2-r1 | 2026-12-08T18:24:34Z | 2026-12-08T18:25:28Z | 0 | ws2 rc=1 | STAGE s2 FAIL |
| s3-r1/node0 | 2026-12-08T18:33:05Z | 2026-12-08T18:34:15Z | 0 | ws2 rc=0 | STAGE s3 PASS |
| s3-r1/node1 | 2026-12-08T18:33:04Z | 2026-12-08T18:34:15Z | 0 | ws2 rc=0 | STAGE s3 PASS |

## verdict.txt

### s0-r1

```
build PASS; _C in tree True
tests PASS: 223 passed (B200 reference 223)
fa4 available: True (reported)
STAGE s0 PASS
```

### s1-r1

```
row10: PASS (204 checks)
row09: PASS (58 checks)
row15: PASS (14 checks)
row16: PASS (76 checks)
row17: PASS (68 checks)
row26: PASS (24 checks)
row18: PASS (30 checks)
row19: PASS (23 checks)
row20: PASS (17 checks)
row11_12: PASS (20 checks)
row13: PASS (19 checks)
row14: PASS (80 checks)
STAGE s1 PASS
```

### s2-r1

```
ws2: no JSON here (on node 1 of s3 this is expected; rank 0 writes it)
STAGE s2 FAIL
```

### s3-r1/node0

```
ws2: gated 46/46, gated_pass=True
STAGE s3 PASS
```

### s3-r1/node1

```
ws2: no JSON here (on node 1 of s3 this is expected; rank 0 writes it)
STAGE s3 PASS
```

## Notes

- **S0:** `build rc=0`, `ext True in_tree True`, cc 9.0; pytest 223 passed, 0 failed, 4 skipped (all four
  `test_vs3_reference.py`, which need `VIDU_S3_CHECKPOINT`; B200: 223 passed, 4 skipped). `fa4 True`.
- **S1:** all 12 rows PASS with the B200 check counts (row10 204, row09 58, row15 14, row16 76, row17 68, row26 24,
  row18 30, row19 23, row20 17, row11_12 20, row13 19, row14 80); no coverage finding. Row 20's SM90-only
  configuration ran for the first time and passed. Row 14 took 72 s (B200 51 s).
- **S2 (FAIL, not finished):** all 4 ranks ran out of GPU memory in the `--golden` cell `strict-grad-vs-autograd`
  (reported-only in the README), in `vidu_s3_ws2_matrix.py:334` `rel()`, which makes float64 copies of a
  gradient: "Tried to allocate 15.00 GiB ... this process has 88.58 GiB memory in use" on 93.09 GiB GPUs. 18 of the 24
  gated cells had passed before it (`block-tp1-rerun`, `block-tp1`, `block-tp2`, `block-tp4` on L0; on L1 those plus
  `block-tp{1,2,4}-ep`, `router-tp{1,2,4}`, `moe-ep{1,2,4}`, `moe-grad-tp1-rerun`). Not run: `moe-grad-tp1`,
  `moe-grad-tp2`, `moe-grad-tp4`, `moe-grad-ep1`, `moe-grad-ep2`, `moe-grad-ep4`. `ws2 rc=1`, no `ws2.json`.
  Not rerun (the rules allow no rerun with other settings).
  Details (added 12-08 after the first push): `s2-r1/oom-excerpt.txt` holds `run.log` lines 38-98 unchanged (the last
  PASS line, then the four ranks' OOM records and tracebacks); `s2-r1/oom-memory.md` gives each card's memory at the
  OOM from those lines (88.58 GiB in use of 93.09 GiB, 71.13 GiB allocated, 15.10 GiB reserved but unallocated, 4.49-4.50
  GiB free, 15.00 GiB requested, on all 4 GPUs; no `nvidia-smi` sampling ran during S2). S2's `verdict.txt` and `run.log`
  are unchanged. Owner (12-08): the OOM is a finding, not rerun here; the fix goes into the next handoff.
- **S3:** `ws2: gated 46/46, gated_pass=True` on node 0 (B200: 46); node 1's verdict only points to node 0. S3's
  command has no `--golden`, so the cell that failed S2 is not part of it.
