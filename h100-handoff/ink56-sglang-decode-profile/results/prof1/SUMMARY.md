# H100 results: INK-54 / INK-56 SGLang decode nsys profile, native vs strict (handoff `b2fd89a59`, TAG `prof1`), 2026-12-17

- One NVIDIA H100 (driver 580.178.04) on node-a, one 1-GPU step of the Miles image (`radixark/miles:inkling-2-mini`, the base handoff's
  `<WORK>`), `-c 16 --mem 200G`, job name `exp`. `profile.sh` **exit 0** (`profile rc=0`), wall 13 min 20 s (02:10:12 to 02:23:32 UTC).
- nsys: the image's own Nsight Systems 2026.4.1 (no `NSYS_DIR`, nothing installed). **CPU sampling used** (`cpu_sampling=true`;
  process-tree OK, paranoid level 2). **`CAPTURE=window`** for both modes (no `CAPTURE=full` retry). `MEM` 0.80 and concurrency 24 unchanged;
  24 requests running in every window.
- Deviation: `stage.log` line `tree=` is empty (`fatal: not a git repository`): the worktree's git directory is outside the two mounts.
  The tree was checked on the host instead: `b2fd89a594aba5d9e29567ea3c3beb74a14db4fb`, clean before and after.
- Image software (`env.txt`): Python 3.12.16, torch 2.14.1+cu130, Triton 3.8.0, SGLang `99f0be561`.

| Mode | untraced tokens/s | traced tokens/s | traced step (us) | GPU busy / idle per step (us) |
|---|---|---|---|---|
| native | 751.5 | 709.7 | 33812.8 | 33018.9 / 793.9 |
| strict | 462.3 | 408.3 | 59105.0 | 45862.3 / 13242.7 |

Strict over native: step 1.75x, GPU busy 1.39x, GPU idle 16.7x; host sync calls per step 1 vs 2. Family table in `compare.txt`.

Top kernels (us per step): native `_grouped_gemm_kernel` 22667 (classed `dense_gemm` by the name heuristic, though it is the
grouped/MoE GEMM: native kernel names had not been seen before, see README), `_decode_partials` 2610, `_combine_gate_sink_kernel` 2523;
strict `device_kernel` (moe_expert_gemm) 20786, `_ink2_attn_fwd_kernel` 5686, `device_kernel` (dense_gemm) 3113, `_blend_kernel` 1400.

Kept on the H100 machine, not committed: `*/trace.nsys-rep`, `*/trace.sqlite`, `*/server.log`, `*/prompts.pt`, `triton-cache/`.
