# Vidu S3 WS2 evidence (RFC #1015 rows 34, 35, 36)

Evidence for the two stacked PRs:

- rows 34 + 35: strict TP for the Pro Avatar block (sequence/head sharding, router-logit all-reduce);
- row 36: EP vs TP-sliced experts with equal outputs and gradients.

All runs use `benchmarks/distributed/vidu_s3_ws2_matrix.py` on synthetic weights with the released Pro geometry.
Every rank compares its slice of every output (and gradient) with a TP1 run it computes itself, so bits are only
ever compared within one job on one GPU type. Paths are masked as `<ENV>`, `<RLK>`, `<RUN>` and `<HOST>`.

| Directory | Hardware | Command (beyond `--out`) | Code | Result |
|---|---|---|---|---|
| `b200-1x8/` | 1 node, 8x B200 | `--golden` | pre-squash code; same gated paths as the PR heads | 31/31 gated, `gated_pass=True` |
| `b200-1x8-63d1fdc7a/` | 1 node, 8x B200 | `--golden` | rows 34+35 PR head 63d1fdc7a (EP and gradient code split off to row 36) | 14/14 gated on 8/8 ranks; TP1 digests, released-recipe and strict-vs-golden rows identical to `b200-1x8/` |
| `b200-2x8/` | 2 nodes, 8x B200 each | defaults (`--layers 0,1 --tp 1,2,4,8 --ep 1,2,4,8,16`) | row 36 head minus docstring edits | 48/48 gated, every cell equal on 16/16 ranks (EP16 included) |
| `b200-1x4-cap79/` | 1 node, 4x B200, allocator capped at 79 GiB | `--tp 1,2,4 --ep 1,2,4 --golden --gpu-mem-gib 79` | same as `b200-2x8/` | 24/24 gated; `strict-grad-vs-autograd` recorded as `SKIP cuda_oom` (reproduces the H100 out-of-memory) |
| `h100-2x4/` | 2 nodes, 4x H100 each | `--layers 0,1 --tp 1,2,4,8 --ep 1,2,4,8` | public handoff `handoff/h100-vs3-rfc1015-20261208` (f43e3ff7e) | 46/46 gated (rank 0 on node 0 writes `ws2.json`) |
| `h100-1x4-r1/` | 1 node, 4x H100 | `--tp 1,2,4 --ep 1,2,4 --golden` | same as `h100-2x4/` | stopped after 18/24 gated cells: out of memory in the reported-only autograd cell; `oom-memory.md` has each card's numbers |
| `h100-1x4-r2/` | 1 node, 4x H100 | same as r1 | public handoff `handoff/h100-vs3-rfc1015-r2-20261208` (77df5382b), with the skip-on-OOM guard | 24/24 gated, `gated_pass=True`; the autograd cell `SKIP cuda_oom` |

`charts/` holds the four PR charts, rendered from `b200-1x8/ws2.json` with
`benchmarks/distributed/plot_vidu_s3_ws2.py`:

- `ws2_tp_accuracy.png`: row-parallel `a_proj` outputs that change with TP, released recipe vs strict;
- `ws2_tp_latency.png`: strict TP block time per call, layers 0 and 1;
- `ws2_grad_error.png`: strict MoE backward vs torch autograd of the golden MoE (relative L2 per gradient);
- `ws2_ep_latency.png`: MoE forward and forward + backward time, EP vs TP-sliced experts.

Times in `ws2.json` (`ms`, per rank; the PR bodies quote the slowest rank) are validation timings: the FP32-output
GEMM runs SIMT FMA, not tensor cores.
