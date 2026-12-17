# H100 results: RFC #1015 row 37 quantized-collectives audit arm (handoff `423b34210`, code `a3d9b51b8`), 2026-12-17

- GPU: NVIDIA H100, driver 580.178.04 (4 per node); torch 2.13.0+cu130, CUDA 13.0, Python 3.12.15.
- `head.txt`: `a3d9b51b82a084eec90bae93453752094bd33aeb feat(vidu_s3): quantized-collectives audit arm (RFC #1015 row 37)`.
- README commands unchanged (`run.sh`, `compare_ref.py`, `b200_reference/` from the handoff commit). No NCCL variable set besides
  the ones `run.sh` sets. H2: each node got its own `<OUT>` (`H2/node0`, `H2/node1`) so the two nodes' `tee` logs on the shared
  file system do not overwrite each other; the JSON reports are written by node 0.

| Task | Hardware | Gates | Digests (two processes) | compare_ref.py |
|---|---|---|---|---|
| H1 (TP 1, 2, 4) | 1 node (node-a) x 4 H100 | `dirty` 0 before / 0 after; `gated_pass` True, `reproducible` True | equal: `af1f247e8d2a59ab31520dde750fd540328351a94bd62469fafeb73ef7181c29` | rc 0, bytes/counts mismatches 0 |
| H2 (TP 1, 2, 4, 8; TP 8 across both nodes) | 2 nodes (node-a, node-b) x 4 H100 | `dirty` 0 before / 0 after on both nodes; `gated_pass` True, `reproducible` True (both processes) | equal: `f60c1c1fe4ca841ac8e7ded708cd8983f7663e98d4cd13fc135ab7b4e5c4bd8f` | rc 0, bytes/counts mismatches 0 (TP 8 has no B200 reference: listed, not compared) |

Gates in the report (H2): selection fails closed, strict never calls the audit arithmetic, strict payloads BF16/FP32 only, arm collective
counts equal strict, strict counts independent of TP, `moe_fused` at TP 1 equals strict: all True. Digests are compared between the two
H100 processes only, never with B200. No out of memory.

Bytes (H2 report; TP 2 / 4 equal B200):

| TP | video QKV gather: strict BF16 -> INT8 (ratio) | MoE reduce-scatter: strict FP32 -> fused BF16 (ratio) |
|---|---|---|
| 2 | 811008 -> 405900 (0.5005) | 18874368 -> 1179648 (0.0625) |
| 4 | 1212416 -> 606800 (0.5005) | 28704768 -> 1794048 (0.0625) |
| 8 | 1417216 -> 709300 (0.5005) | 33947648 -> 2121728 (0.0625) |

Drift, **report-only** (H1 compare output; B200 values are context, never a gate):

```
TP1 layer0 qkv_int8             bytes/counts equal B200: True  video rel_l2 H100 1.046e-02 vs B200 1.040e-02  max_abs 0.125 vs 0.0938
TP1 layer1 moe_fused            bytes/counts equal B200: True  video rel_l2 H100 0.000e+00 vs B200 0.000e+00  max_abs 0 vs 0
TP1 layer1 qkv_int8             bytes/counts equal B200: True  video rel_l2 H100 8.310e-02 vs B200 5.979e-02  max_abs 1.96 vs 1.97
TP1 layer1 qkv_int8+moe_fused   bytes/counts equal B200: True  video rel_l2 H100 8.310e-02 vs B200 5.979e-02  max_abs 1.96 vs 1.97
TP2 layer0 qkv_int8             bytes/counts equal B200: True  video rel_l2 H100 1.046e-02 vs B200 1.040e-02  max_abs 0.125 vs 0.0938
TP2 layer1 moe_fused            bytes/counts equal B200: True  video rel_l2 H100 2.348e-03 vs B200 2.343e-03  max_abs 0.0625 vs 0.0625
TP2 layer1 qkv_int8             bytes/counts equal B200: True  video rel_l2 H100 8.310e-02 vs B200 5.979e-02  max_abs 1.96 vs 1.97
TP2 layer1 qkv_int8+moe_fused   bytes/counts equal B200: True  video rel_l2 H100 8.311e-02 vs B200 5.979e-02  max_abs 1.95 vs 1.98
TP4 layer0 qkv_int8             bytes/counts equal B200: True  video rel_l2 H100 1.046e-02 vs B200 1.040e-02  max_abs 0.125 vs 0.0938
TP4 layer1 moe_fused            bytes/counts equal B200: True  video rel_l2 H100 2.602e-03 vs B200 2.579e-03  max_abs 0.0625 vs 0.0312
TP4 layer1 qkv_int8             bytes/counts equal B200: True  video rel_l2 H100 8.310e-02 vs B200 5.979e-02  max_abs 1.96 vs 1.97
TP4 layer1 qkv_int8+moe_fused   bytes/counts equal B200: True  video rel_l2 H100 8.311e-02 vs B200 5.979e-02  max_abs 1.96 vs 1.98
```

H2, TP 8 `moe_fused` video rel_l2: 2.915e-03 (report-only).
