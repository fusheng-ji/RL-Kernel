# H100 handoff: H3 G6 R/R with every boundary module strict, 2 x 4 H100 (2026-12-11)

## Why

RFC #420. Every G6 number so far ran the eight boundary modules around the transformer blocks (among them
`proj_in`, `proj_out` and the token refiner) on Diffusers' code on both sides (`strict_boundaries=False`, the
2026-11-21 decision: B200 for the runs, all-strict boundaries left to Hopper). The strict boundary kernels are SM90
only (`video_input_projection_fp32.py`, `video_output_projection_fp32.py`, `h3_projections.py`, `h3_ffn_down.py`
refuse other GPUs), so this is an H100-only round: does the multi-step R/R gate stay at 0 when the boundaries run
RL-Kernel's strict rows on both sides, and what do they cost in the step?

**One change of workload, on purpose:** a strict-boundary grid refuses a token-refiner LoRA (the strict refiner row
does not apply one; `RLKernelH3EngineConfig` raises on `strict_boundaries=True` with `refiner_lora=True`). S1 and S2
therefore train the LoRA on the 60 transformer blocks only (`refiner_lora=False`), not on the 2 refiner blocks as
the recipe does. S2 is the same LoRA with the boundaries on Diffusers' code: S1 / S2 is the boundary cost with
everything else equal, and S2 / D1 what dropping the refiner LoRA changes.

**Code:** `<RLK8>` = RL-Kernel `f9ff5b920` (the parent of this README's commit; round C/D's `<RLK8>`, use the built
one). `<VO3>` = verl-omni fork `d87ba13`, unchanged: the engine already takes `strict_boundaries` and
`refiner_lora` and hands `strict_boundaries` to the rollout binding (`rl_kernel_capabilities`). **Scripts:** round
1's folder exactly as on the 100-step branch (`<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts`, unchanged).
**Site file:** round C/D's `site-c.env`, unchanged. No new script, no new site file.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **S1** | G6 R/R `rr-fast`, actor TP4 x DP2, 8 steps, `strict_boundaries=True`, `refiner_lora=False` | 2 x 4 H100, exclusive | 25-35 min |
| **S2** | S1 with `strict_boundaries=False` (the same LoRA, Diffusers' boundaries): the same-day pair | 2 x 4 H100, exclusive | 25-30 min |

Order: S1 → S2 on the same pair of nodes. If an allocation has room for one task only, S1.

## Rules

Round 1's Rules apply unchanged (`handoff/h100-h3-g6-e2e-20261202`): clean trees before and after, both nodes
exclusive with 4 idle GPUs each (rc 96 otherwise), no NCCL variables (with round 1's two exceptions), failures
reported as they are in `not-green-attempts/`, rerun only with a new `TAG`, install nothing, push only the results
branch, redaction as round 1, `git add -f` the logs, `git commit -s`, no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-strict-20261211
git rev-parse FETCH_HEAD~1                              # = f9ff5b920...: <RLK8>, as built for round C/D
git show FETCH_HEAD:h100-handoff/h3-g6-strict-20261211/README.md > <OUT>/README-strict.md   # this file
git -C <RLK8> log -1 --format='%H %s'; git -C <RLK8> status --porcelain   # clean
git -C <VO3> log -1 --format='%H %s'                    # d87ba13..., unchanged
```

## S1, S2: G6

Round 1's `run`, as round C's C1 with one more variable, `G6_EXTRA` (space-separated Hydra overrides, appended
after the launcher's; `run_arm.sh` already reads it):

```bash
S=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
X=actor_rollout_ref.actor.rl_kernel_h3
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-c.env,ARM=rr-fast,TAG=s1,ACTOR_DP=2,G6_EXTRA=$X.strict_boundaries=True $X.refiner_lora=False" \
  $S/g6_2node.sbatch
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-c.env,ARM=rr-fast,TAG=s2,ACTOR_DP=2,G6_EXTRA=$X.strict_boundaries=False $X.refiner_lora=False" \
  $S/g6_2node.sbatch
```

From an allocation shell (as the earlier rounds ran): the same variables exported (quote `G6_EXTRA`), then
`g6_2node.sbatch`, with the clean-up between tasks of those rounds.

**Expected:**
- **S1:** `train_rc.txt` exit 0, steps 1-8, `rr_gate_pass` true on every step (0 velocity / mean mismatch, 192
  rollout and 96 training digests compared, `logprob_abs_diff_max` 0). `argv.txt` and the launcher's command line in
  `train.log` end with `rl_kernel_h3.strict_boundaries=True rl_kernel_h3.refiner_lora=False` (and `tp=4`, `cp=1`,
  `dp=2`, `rollout_tp=0`). Also: `grep -n "strict_boundaries" train.log | head -20 > S1-strict-lines.txt` (the
  binding's install line, `RL-Kernel H3 binding installed on replica ...`, reports the boundaries it bound).
  Report the medians over steps 2-8 (step, `gen`, `old_log_prob`, `update_actor`, `update_weights`) and the peak MiB
  per GPU on each node.
- **S2:** as S1 with `strict_boundaries=False`; the gate 0 on every step; the same medians and peaks. Round D's D1
  (the recipe's LoRA with the refiner): 71.76 s per step, peak 79,999 MiB.
- A refusal at start-up (a strict boundary module that refuses this layout, an `SM90` message, a refiner-LoRA
  refusal) is a result: report the first traceback of `train.log` and run S2 anyway.
- A non-zero mismatch on any step is the result to report first: the step, the metric, and the lines of `train.log`
  around it; let the run finish. An out-of-memory: report it with its logs, run S2 anyway.

## Return

Branch `handoff/h100-h3-g6-strict-results-20261211` on the RL-Kernel fork: `S1/` and `S2/` as round 1's `P<n>/`
(`train.log`, `summary.json`, `gate-lines.txt`, `smi_node{0,1}.csv`, `gpus_node*.txt`, `node*.txt`, `commits.txt`,
`env.txt`, `build.log`, `argv.txt`, `train_rc.txt`, `ray_*.log`, `ray_logs_node*/`; not `out/` or `lora-sync/`),
`S1-strict-lines.txt`, the `.out` files, `not-green-attempts/` if any, and a `SUMMARY.md` with one line per task and
the same-day ratio S1 / S2. Redacted as round 1.
