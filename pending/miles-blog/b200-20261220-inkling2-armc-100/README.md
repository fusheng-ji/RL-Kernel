# Miles + RL-Kernel: Inkling-2-Mini, strict trainer + strict rollout, 100 steps on 8 x B200 (2026-12-20)

`python3 verify.py` recomputes every number below from the two JSON files in this folder (standard library only).

Real weights, arithmetic v3, decode CUDA graphs on, one run. Timing is the mean over steps 1 to 99; tok/s is total tokens over total step time.

| | strict trainer + strict rollout, new decode code |
|---|---|
| tokens whose FP32 log-prob bits differ, trainer vs rollout | **0 / 53,233,374** |
| step / rollout / train | 210.3 / 128.3 / 62.4 s |
| decode step | 28.5 ms |
| generated tok/s | 2,523 |
| peak GPU memory | 175.9 GiB, at step 2; median of the per-step peaks 119.2 GiB |
| reward, last 10 steps | 0.844 |

- Every step is `fallback_free` on both sides, with 48 logical visits.
- The native run of RL-Align/RL-Kernel#879 (same recipe file, same formulas) takes 193.0 s per step. The ratio is 1.09x. It compares two
  single runs on different nodes, so it is indicative.
- Code: b22bf5124, i.e. 9411cd4cd (public branch `handoff/h100-ink56-miles-binding-20261204`) merged with RL-Align/RL-Kernel#1275 and
  RL-Align/RL-Kernel#1277. The merge commit is not public.
- The launcher's own check of the code version failed, because it pins the trees of the earlier code. The recorded trees equal those of
  b22bf5124. Its training, readback, contract and rollout checks passed.
