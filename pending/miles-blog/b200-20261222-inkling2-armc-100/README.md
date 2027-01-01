# Miles + RL-Kernel: Inkling-2-Mini, strict trainer + strict rollout, 100 steps on 8 x B200 (2026-12-22)

This is the 0.92x run of the blog post. `python3 verify.py` recomputes every number below from the JSON files (standard library only). The
native numbers come from `pr879/inkling2-miles-ab/b200-strict/b200_native_100_perf.json` in this branch.

Real weights, arithmetic v3, decode CUDA graphs on, one run. Timing is the mean over steps 1 to 99; tok/s is total tokens over total step time.

| | native (RL-Align/RL-Kernel#879) | strict trainer + strict rollout |
|---|---|---|
| tokens whose FP32 log-prob bits differ, trainer vs rollout | 50,590,055 / 50,590,074 | **0 / 53,957,677** |
| step / rollout / train | 193.0 / 79.1 / 92.2 s | 178.3 / 94.1 / 63.9 s |
| step, strict / native | | **0.92x** |
| decode step | 17.7 ms | 20.8 ms |
| generated tok/s | 2,611 | 3,017 |
| peak GPU memory | 136.1 GiB | 170.7 GiB, at step 4; median of the per-step peaks 118.9 GiB |
| reward, last 10 steps | 0.857 | 0.848 |

- Every step is `fallback_free` on both sides, with 48 logical visits.
- Both runs use the same recipe file (`recipe_sha256`) and the same formulas. Each is a single run, so the ratio is indicative.
- Code: 05e2d1d92 of RL-Align/RL-Kernel#1277, which contains RL-Align/RL-Kernel#1275. Both are merged into `test-Inkling`.
- A later 100-step run with the final code of RL-Align/RL-Kernel#1277 (84219b1df) is reported in RL-Align/RL-Kernel#879; it is not in this folder.
