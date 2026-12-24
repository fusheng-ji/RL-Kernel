# Kimi-K3.1-Pro in Miles, every operator strict (v4), B200

FP32 log-prob bits of every compared token from three runs, with the launch settings, phase times and update reports.
`python3 verify.py` recomputes the numbers below (standard library only).

| Cell | Hardware | Tokens with different bits |
|---|---|---:|
| `93l/native`: released checkpoint, stock Miles, 2 rollouts | 4 × 8 B200 | 1,884,905 of 2,028,690 |
| `93l/strict-v4`: released checkpoint, v4, 2 rollouts | 4 × 8 B200 | **0 of 2,056,791** |
| `4l/native`: 4 layers, synthetic weights, 11 rollouts | 1 × 8 B200 | 2,111,096 of 2,111,180 |
| `4l/strict-v4`: 4 layers, synthetic weights, 11 rollouts | 1 × 8 B200 | **0 of 2,132,409** |

Strict ÷ native time per step: 7.05× on 4 layers (medians of 10 steps, both arms in one job), 8.97× on 93 layers (one step, the
second, from two separate jobs).

- `logp-bits.jsonl.gz`: one line per response with the rollout's and the trainer's FP32 bits (hex), the loss mask and the prompt length.
- `perf-steps.json`: phase times and peak memory per step. `launch.json`: arguments, with paths removed.
- `report.json`: adapter digests, updates and per-step comparison. `readback-last.json`: the operators each SGLang rank ran.
- `93l/native` has no `report.json`; its bits are complete.
- The 93-layer strict run has one update between its two rollouts. The update after the second rollout was not compared.
- The 93-layer strict run kept the trainer's offloaded weights on local disk, the native run in host memory.
- `grad-norms.json`: gradient norm per step. **The 93-layer v4 norms (0.177, 0.201) are far above the native ones (0.009, 0.012).** On one
  replayed rollout the ratio is about 14. v4's backward had two errors in these runs, in the 4-layer run too: attention sums the
  key/value latent's gradient over TP twice, and the expert layers leave out the gradient through the router weights. With both
  fixed, a replay of that rollout gave 0.0090 against 0.0084 in native, with 0 of 1,020,080 log-probs different, but the gradients of
  layers 0–31 still differ by 2–5×. A repeat test with small rounding changes attributes that to rounding, with one of its preset checks
  narrowly missed (log-prob change 1.6× between the arms, limit 1.5×). The runs in this folder predate the fixes. The bits above compare log-probs only and don't validate any v4 update.
- Code: both strict cells and `4l/native` ran the code of `9338dd182b9b12324540d485baa0c26c834c7908` on `k31/item53-ep-uneven` (four docstring
  lines differ). The gradient fixes are in `f26c89b5abe4912b43222fc387cca218f8cf7f3f`, and `pr1201/row53-b200-v4/tables/gradient-fix.md` has the test after them. `93l/native` ran at `c6d6360fd569f1a56f661839f4cd86d48d764021`.
