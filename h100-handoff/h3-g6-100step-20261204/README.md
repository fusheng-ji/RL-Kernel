# H100 handoff: H3 G6 for 100 training steps, R/R and P/P, 2 x 4 H100 (2026-12-04)

## Why

The G6 rounds (`handoff/h100-h3-g6-e2e-20261202` and its round 2) ran 8 training steps per arm on 2 x 4 H100:
R/R `rr-fast` 191.1 s per step, bitwise on 8 of 8 steps (round 1 P2); stock P/P `pp-fa3` 72.3 s per step, its
actor and rollout log-probs 2.3e-5 to 9.8e-5 apart (round 2 R2-P3). This round runs the **same two arms, same code,
same workload, for 100 training steps**: does R/R stay at 0 on every step over a longer run (the LoRA moves further
from its start, the reward changes), and what does the stock gap do over the same steps. The per-step series is the
data for a figure (mismatch and reward per step, R/R against P/P).

Nothing changes but the length: the code is round 1's `<RLK>` (`fc1e49437`) and `<VERL_OMNI_RLK>` (`fe69a89`), the
site file, prompts, checkpoint and FA3 cache are round 1's and round 2's. One script commit on top of round 2's
folder: `run_arm.sh` passes `G6_EXTRA` (further Hydra overrides) after the launcher's own. The launcher pins
`trainer.total_epochs=15`, and with the 16 G6 prompts at 4 per step an epoch is 4 steps, so 100 steps need
`trainer.total_epochs=25` (a later Hydra override wins: checked on Hydra 1.3.8, and end to end on B200, see below).

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **L1** | R/R `rr-fast`, 100 steps | 2 x 4 H100, exclusive | 5.5-6 h (191 s per step after step 1) |
| **L2** | P/P `pp-fa3`, 100 steps | 2 x 4 H100, exclusive | 2-2.5 h (72 s per step after step 2) |

Order: either first, one at a time (each needs both nodes). If an allocation has room for only one, L1 first.

## Rules

Round 1's Rules apply unchanged: clean trees before and after, both nodes exclusive with 4 idle GPUs each (the job
stops with rc 96 otherwise), no NCCL variables (with round 1's two exceptions), failures reported as they are in
`not-green-attempts/`, rerun only with a new `TAG`, install nothing, push only the results branch, redaction as round
1, `git add -f` the logs, `git commit -s`, no AI attribution lines. No checkpoints are written (`SAVE_FREQ` stays
the launcher's -1); the LoRA sync directory holds only the latest version (about 2.6 GB). A preempted or timed-out
run is a result: report how many steps it logged, do not resume it.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-100step-20261204
git worktree add --detach <HW100> FETCH_HEAD
S100=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
```

`<RLK>` (round 1, `fc1e49437`, built in place), `<VERL_OMNI_RLK>` (`fe69a89`) and `<WORK>/site.env` stay as they
are; the job rebuilds `<RLK>` in place as in round 1. `pp-fa3` needs the FA3 cache that round 2's task F completed.

## L1 and L2

Round 1's `run` with a longer time limit:

```bash
run100() {  # ARM TAG TIME [VAR=value ...]
  local arm=$1 tag=$2 time=$3; shift 3
  sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=$time --output=<WORK>/%j.out \
    --export=ALL,THIS_DIR=$S100,SITE=<WORK>/site.env,ARM=$arm,TAG=$tag${*:+,$(IFS=,; echo "$*")} $S100/g6_2node.sbatch
}
run100 rr-fast l1 08:00:00 STEPS=100 G6_EXTRA=trainer.total_epochs=25 TRAIN_TIMEOUT=27000
run100 pp-fa3 l2 04:00:00 STEPS=100 G6_EXTRA=trainer.total_epochs=25
```

Each writes `<WORK>/runs/g6-<ARM>-<TAG>/` as round 1 (`summary.json` has the gates of every step and the medians over
steps 2-100; `gate-lines.txt` keeps only the last 60 matching lines, `train.log` has all of them).

**Expected:**
- **L1:** `train_rc.txt` exit 0, `summary.json` `steps_logged` 1-100 and `rr_gate_pass` true on all 100 steps
  (`rollout_corr/rlk_velocity_mismatch`, `rlk_mean_mismatch`, `actor/rollout_corr/rlk_train_velocity_mismatch`,
  `rlk_train_mean_mismatch` 0, `rlk_digests_compared` > 0, `logprob_abs_diff_max` 0). Median step near round 1's
  191.1 s, peak per GPU near 77,455 MiB (under 95,830). **A non-zero mismatch on any step is the result to report
  first**: the step, which metric, and the lines of `train.log` around it; let the run finish.
- **L2:** exit 0, `steps_logged` 1-100, the rollout on `_flash_3_varlen_hub`; `logprob_abs_diff_*` and times
  reported, not gated (round 2: 72.3 s per step, peak 66,757 MiB).
- Both: `argv.txt` ends with `trainer.total_epochs=25`. If a run stops at step 60, the override did not reach the
  trainer: report it.

**B200 check of this folder (2026-12-04, 2 x 4 B200, `36830b511`):** `pp-sdpa` with `STEPS=5` and
`G6_EXTRA=trainer.total_epochs=1` logged steps 1-4 and exited 0 (`argv.txt` ends with `trainer.total_epochs=1`):
the override reached the trainer, which stopped at the end of its one epoch (4 steps) rather than at 5. Trees clean
after. The full-length runs were not repeated on B200.

## Return

Branch `handoff/h100-h3-g6-100step-results-20261204` on the RL-Kernel fork: `L1/` and `L2/`, each the run directory's
files as round 1's `P<n>/` (`train.log`, `summary.json`, `gate-lines.txt`, `smi_node{0,1}.csv`, `gpus_node*.txt`,
`node*.txt`, `commits.txt`, `env.txt`, `build.log`, `argv.txt`, `train_rc.txt`, `ray_*.log`, `ray_logs_node*/`; not
`out/` or `lora-sync/`), the `.out` files, `not-green-attempts/` if any. Redacted as round 1.
