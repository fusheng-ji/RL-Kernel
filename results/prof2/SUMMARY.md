# H100 results: INK-54 / INK-56 SGLang decode nsys profile, rerun prof2 (handoff fix `f262f341a`), 2026-12-17

- Same launch line as prof1 (one 1-GPU step of the Miles image on node-a, `-c 16 --mem 200G`, job name `exp`), only `<W>` = a clean
  worktree at `f262f341a3f46fc2a4f166f1fe85a8d2d04c25cc` and `TAG=prof2`. Image, checkpoint, `MEM` 0.80 and concurrency 24 unchanged;
  no download, no token, nothing installed. **`profile.sh` exit 0**, wall 13 min 30 s (03:03:59 to 03:17:29 UTC).
- nsys 2026.4.1 from the image; **CPU sampling used**; **`CAPTURE=window`** for both modes (no `CAPTURE=full`). 24 requests running in every window.
- Strict started and ran (the `rl_engine` change had only been tested on CPU before).
- Deviation as in prof1: `tree=` in `stage.log` is empty (`fatal: not a git repository`, the worktree's git directory is not mounted);
  checked on the host: `f262f341a`, clean before and after.

Comparison with prof1 (`b2fd89a59`):

| | prof1 native | prof1 strict | prof2 native | prof2 strict |
|---|---|---|---|---|
| host sync calls per step | 1 | 2 | 1 | **1** |
| inter-graph gap, mean (median) us | 423.8 (423.7) | 5547.1 (4494.4) | 423.7 (423.7) | **1203.9 (1204.2)** |
| GPU idle per step, us | 793.9 | 13242.7 | 794.1 | **2468.1** |
| traced step, us | 33812.8 | 59105.0 | 33811.0 | **48760.3** |
| untraced tokens/s | 751.5 | 462.3 | 751.6 | **518.1** |
| traced tokens/s | 709.7 | 408.3 | 709.6 | **492.8** |

Strict over native in prof2: step 1.44x (prof1 1.75x), GPU busy 1.40x (1.39x), GPU idle 3.11x (16.7x). Kernel family times are
unchanged within about 1% (attention 6310, MoE expert GEMM 21383, dense GEMM 3594 us/step for strict); the difference is the idle time.

Kept on the H100 machine, not committed: `*/trace.nsys-rep`, `*/trace.sqlite`, `*/server.log`, `*/prompts.pt`, `triton-cache/`.
