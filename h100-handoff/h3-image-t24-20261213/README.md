# H100 handoff T24: H3-Image R/R arm, base-GEMM A/B (Triton vs quack), 2 x 20 steps on 1 x 4 H100 (2026-12-13)

## Why

RFC #738 (MiniMax-H3-Image). On H100, T23 (R/R arm) ran 1.21x slower per step than T22 (stock arm); on B200 it ran
0.93x. Almost all of the difference is in the R/R arm's RL-Kernel phases:

| Median, steps 2 on (s) | T22 stock H100 | T23 R/R H100 | R/R / stock, H100 | R/R / stock, B200 |
|---|---|---|---|---|
| gen | 17.1 | 19.6 | 1.15 | 0.93 |
| old_log_prob | 15.6 | 10.3 | 0.66 | 0.48 |
| update_actor | 23.5 | 52.1 | 2.21 | 1.71 |
| update_weights | 18.4 | 8.4 | 0.46 | 0.42 |
| step | 75.5 | 91.5 | 1.21 | 0.93 |

RL-Kernel at `829fbd0ca` (T23's tree) runs the image grid's base GEMMs on quack only on SM100
(`RL_KERNEL_H3_BASE_GEMM=auto`); on SM90 it runs them on the Triton kernels. Both give the same bytes: T21's H100
head-quack probe (`head_equals_sync true`) and #1064 checked quack on SM90 bitwise, and T21 measured the grid forward
at 125 ms (Triton) vs 68 ms (quack) on H100. `auto` turns quack on for SM90 only from #1064 on, which T23's tree
predates. So T23 measured the R/R arm with the slower GEMMs on H100 and the faster ones on B200.

T24 measures that directly: T23's recipe twice on the same node, Triton then quack, with nothing else changed.

## Code, environment, weights

All as T23 (`../h3-image-t23-20261212/README.md`, "Code" and "Environment and weights"): the same three checkouts
(verl `2b4ed6826`, verl-omni fork branch `rl-kernel/h3-image-rr` `1a22fec`, RL-Kernel `829fbd0ca` recreated by T23's
merge commands), T13-b's `VO` and `IMGV`, `CUDA13`. Nothing is installed. quack 0.6.5 is already in T13-b's venv
(T21 used it). T22's and T23's folders must sit next to this one (prompts, reward shim, `summary.py`).

## Run

One node, 4 H100, exclusive, `--time=02:30:00`, at least 500 GiB host memory available (as T23).

```bash
export VO=<VO> IMGV=<IMGV> CUDA13=<CUDA13> VERL=<VERL> VOMNI=<VOMNI> RLK=<RLK>
export THIS_DIR=<this folder> OUT=<OUT>/T24          # OUT empty
CUDA_VISIBLE_DEVICES=0,1,2,3 bash $THIS_DIR/t24.sh    # STEPS=20 per arm
```

- `t24.sh` runs `arm.sh` twice, `ARM=triton` into `<OUT>/T24/triton`, then `ARM=quack` into `<OUT>/T24/quack`, and
  writes `compare.json` / `compare.txt`. `arms.txt` has each arm's start, end and exit.
- `arm.sh` is T23's `t23.sh` with these changes only (`diff ../h3-image-t23-20261212/t23.sh arm.sh`):
  `ARM` required and `RL_KERNEL_H3_BASE_GEMM=$ARM` exported to every process, `STEPS` 20, a 5,400 s train timeout,
  `ARM` in `argv.txt`, the temp folder named `t24.*` (`T24_TMP` in place of `T23_TMP`), the resolved backend checked in
  `env.txt` (`base_gemm_is_arm True`), and T23's `summary.py` read from T23's folder.
- The extensions are built in `<RLK>` by the first arm (as T23, about 5 min); the second arm finds them built. If
  T23's build is still in `<RLK>` on a node of the same kind, neither arm builds.
- Expected time: about 35 min per arm (first step about 4 min, then about 1.5 min per step), so about 75 min.

## Gate

- `compare.json` `ok: true`: both arms' `summary.json` `ok: true`, i.e. T23's six gates in each arm (train exit 0,
  steps 1-20 logged once, finite step times, no non-finite gradient step, `rr_gate_pass` 1 on every step, no digest
  mismatch).
- Reported, not gated: `quack_over_triton` (per-phase median ratios), the per-arm medians and peak GPU memory.

Expected: the triton arm close to T23's medians, and the quack arm faster in `update_actor`, `old_log_prob` and `gen`.
On B200 the difference is small (quack / triton: step 0.94, `update_actor` 0.94, see "B200 reference"); on H100 T21
measured the grid forward 1.84x faster with quack, so a larger share is expected there. Whatever T23's `update_actor`
excess quack does not remove is the next thing to profile.

## Stop rules

As T23: on any failure stop, change nothing, do not retry, and report which arm, which step, and the last lines of
that arm's `train.log` (or `<ARM>.out` if it failed before training). If the triton arm passes and the quack arm
fails, still return both.

## Results

`handoff/h100-h3-image-results-20261123`, `results/T24/`: `arms.txt`, `compare.json`, `compare.txt`, `triton.out`,
`quack.out`, and per arm T23's file set (`train.log`, `steps.csv`, `summary.json`, `summary.txt`, `env.txt`,
`ext.txt`, `commits.txt`, `phases.txt`, `smi.csv`, `host-used-mib.csv`, `host-memory.txt`, `nvidia-smi.txt`,
`argv.txt`, `train_rc.txt`, and `build.log` / `build_rc.txt` where a build ran), plus `launch.txt` (launch line,
deviations, `free -g`) and one row in `results/SUMMARY.md`. Redact as for T23 (also ANSI- and URL-encoded forms).
Report the SHA before pushing.

## B200 reference

`reference/b200/`: this folder's `t24.sh` with `STEPS=6` on 1 x 4 B200 under H100 memory limits (each GPU held to
93 GiB free, rollout memory share scaled to the recipe's 0.5 of an H100 card), as T23's dry run. Both arms passed all
six gates (384 rollout and 192 training digests each, 0 mismatches); `env.txt` shows each arm resolved its backend.

| Median, steps 2-6 (s) | triton | quack | quack / triton |
|---|---|---|---|
| gen | 11.59 | 10.44 | 0.90 |
| old_log_prob | 6.95 | 6.47 | 0.93 |
| update_actor | 29.67 | 27.75 | 0.94 |
| update_weights | 6.40 | 6.62 | 1.03 |
| step | 54.97 | 51.51 | 0.94 |

Wall time 21 min (triton) and 19 min (quack) for 6 steps each, start-up included.
