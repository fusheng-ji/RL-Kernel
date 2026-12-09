# H100 handoff: H3 G6 R/R on the whole perf stack, quack on SM90, 2 x 4 H100 (2026-12-10)

## Why

RFC #420 `cuda_perf_closeout`. The last H100 G6 numbers are perf round 5's (`handoff/h100-h3-g6-perf5-results-20261206`,
#982's head `f073b239c`, actor TP4 x DP2): **88.89 s** per step (gen 39.11, old_log_prob 10.23, update_actor 33.92,
update_weights 4.94), against stock verl-omni P/P `pp-fa3` 72.3 s (round 2) / 74.99 s (the 100-step L2). Since then
three PRs stack on #982, every one same-bytes:

- #1058: sequence parallelism for rows that do not split over the TP ranks;
- #1060: the row-parallel unit sums reduced through the collective's staging buffer;
- #1064: the grid's base GEMMs on quack on SM90 by default (`base_gemm.AUTO_CAPABILITIES` gains `(9, 0)`). On H100
  quack gave the Triton bytes (336/336 kernel cases, the 768p rollout's call hashes) and took a 768p request from
  48.85 to 25.00 s and a G6-shape request from 2.96 to 2.34 s (`handoff/h100-h3-quack-sm90-results-20261209`).

This round measures the G6 step on #1064's head, checks the gate there, and pairs it on the same nodes and day with
stock P/P, with the same head on Triton (what quack gives in the step) and with #982's head (what the stack gives).

**Code:** `<RLK8>` = RL-Kernel `f9ff5b920` (#1064's head, the parent of this README's commit). If tonight's
quack-auto round (`handoff/h100-h3-quack-auto-20261209`) left `<RLK7>` built green, that is the same commit: use it as
`<RLK8>`. `<VO3>` = verl-omni fork `d87ba13`, perf round 5's checkout, unchanged (the engine needs nothing new for
#1058, #1060 or #1064). **Scripts:** round 1's folder exactly as on the 100-step branch
(`<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts`, unchanged). No new script.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **C1** | G6 R/R `rr-fast`, actor TP4 x DP2, 8 steps, #1064's head (`auto`: quack) | 2 x 4 H100, exclusive | 25-30 min |
| **C3** | G6 P/P `pp-fa3` (stock verl-omni), 8 steps: the same-day stock arm | 2 x 4 H100, exclusive | 15-20 min |
| **C2** | C1 with `RL_KERNEL_H3_BASE_GEMM=triton` (the same head, base GEMMs on Triton) | 2 x 4 H100, exclusive | 30-35 min |
| **C5** | perf round 5's E2 again (#982's head, `<RLK3>` / `site-perf5.env`): the same-day stack reference | 2 x 4 H100, exclusive | 30-35 min |
| **C4** (optional) | C1 with the rollout servers kept awake (`rollout.free_cache_engine=False`) | 2 x 4 H100, exclusive | 25-30 min |

Order: C1 → C3 → C2 → C5 → C4, one at a time. If an allocation has room for only one task, C1; for two, C1 and C3.

## Rules

Round 1's Rules apply unchanged (`handoff/h100-h3-g6-e2e-20261202`): clean trees before and after, both nodes
exclusive with 4 idle GPUs each (rc 96 otherwise), no NCCL variables (with round 1's two exceptions), failures
reported as they are in `not-green-attempts/`, rerun only with a new `TAG`, install nothing, push only the results
branch, redaction as round 1, `git add -f` the logs, `git commit -s`, no AI attribution lines.

The G6 rounds' `<WORK>`, `<HW100>`, `<RLK3>`, `<VO3>`, `site.env` and `site-perf5.env` are used as they are. If this
pair of nodes does not see them (another file system), set them up as those rounds did before C1 and say so in
`SUMMARY.md`.

## Checkout and site files

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-c-20261210
git worktree add --detach <RLK8> FETCH_HEAD~1          # = f9ff5b920, built in place by the G6 job (skip if <RLK7> is used)
git -C <RLK8> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-g6-c-20261210/README.md > <OUT>/README-c.md   # this file
git -C <VO3> log -1 --format='%H %s'                   # d87ba13..., unchanged
cp <WORK>/site-perf5.env <WORK>/site-c.env             # then change only the lines below
cp <WORK>/site-perf5.env <WORK>/site-c-triton.env      # then change only the lines below
```

`site-c.env` differs from `site-perf5.env` in these three lines (`FORK_W` stays `<VO3>`; **no**
`RL_KERNEL_H3_BASE_GEMM` line):

```bash
RLK_W=<RLK8>
export VLLM_CACHE_ROOT=<WORK>/cache-c/vllm
export TRITON_CACHE_DIR=<WORK>/cache-c/triton
```

`site-c-triton.env` differs from `site-perf5.env` in these four lines:

```bash
RLK_W=<RLK8>
export VLLM_CACHE_ROOT=<WORK>/cache-c-triton/vllm
export TRITON_CACHE_DIR=<WORK>/cache-c-triton/triton
export RL_KERNEL_H3_BASE_GEMM=triton
```

The site file is sourced on both nodes before Ray starts there, so the variable reaches every actor and rollout
worker. `env.txt` of a run does not list variables, so before each task record what its site file sets:
`(source <its site file>; env | grep RL_KERNEL_H3_BASE_GEMM) > <OUT>/C<n>-gemm-env.txt` (empty for C1, C3, C4 and C5;
`RL_KERNEL_H3_BASE_GEMM=triton` for C2); the shell that submits must not have the variable set itself.

## C1, C2, C3, C5: G6

Round 1's `run`, as perf round 5's E2 / E4:

```bash
S=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-c.env,ARM=rr-fast,TAG=c1,ACTOR_DP=2" $S/g6_2node.sbatch
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site.env,ARM=pp-fa3,TAG=c3" $S/g6_2node.sbatch
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-c-triton.env,ARM=rr-fast,TAG=c2,ACTOR_DP=2" $S/g6_2node.sbatch
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-perf5.env,ARM=rr-fast,TAG=c5,ACTOR_DP=2" $S/g6_2node.sbatch
```

From an allocation shell (as the earlier rounds ran): the same variables exported, then `g6_2node.sbatch`, with the
clean-up between tasks of those rounds. C3 is round 2's P3 / the 100-step L2 with 8 steps (`pp-fa3` needs the FA3
Hub cache of round 2's task F, `HF_HOME` as there).

**Expected:**
- **C1:** `train_rc.txt` exit 0, steps 1-8, `rr_gate_pass` true on every step (0 velocity / mean mismatch, 192
  rollout and 96 training digests compared, `logprob_abs_diff_max` 0). The launcher's command line in `train.log`
  has `rl_kernel_h3.tp=4`, `rl_kernel_h3.cp=1`, `rl_kernel_h3.dp=2`, `rl_kernel_h3.rollout_tp=0`; `C1-gemm-env.txt` empty.
  Report the medians over steps 2-8 (step, `gen`, `old_log_prob`, `update_actor`,
  `update_weights`) and the peak MiB per GPU on each node. E2's peak here was 78,875 of 95,830 MiB.
  **B200 check of this folder (2026-12-10, 2 x 4 B200, `f9ff5b920` / `d87ba13`,
  the 100-step branch's scripts, the C1 command with `STEPS=2`):** exit 0, steps 1-2, `rr_gate_pass` true (0 on
  both steps, 192 rollout digests, `logprob_abs_diff_max` 0), step 2 in 50.26 s (`gen` 18.64, `old_log_prob` 4.70,
  `update_actor` 19.34, `update_weights` 6.82), peak 80,918 MiB on the fullest GPU, trees clean, the job 20 min.
- **C2:** as C1, with `RL_KERNEL_H3_BASE_GEMM=triton` in `C2-gemm-env.txt`; the gate 0 on every step. **B200 (the C2 command with `STEPS=2`):** exit 0, the gate 0 on both
  steps, step 2 in 60.50 s (`gen` 24.51, `old_log_prob` 6.84, `update_actor` 23.92, `update_weights` 4.53): slower
  than C1's 50.26 s, so the site file's variable reached the workers; peak 80,910 MiB.
- **C3:** exit 0, steps 1-8 (P/P has no R/R gate; report its `logprob_abs_diff_max` per step as round 2 did), the
  same medians and peaks. Round 2's P3: 72.3 s per step, peak 66,757 MiB.
- **C5:** as perf round 5's E2 (88.89 s per step), the gate 0 on every step.
- A non-zero mismatch on any step is the result to report first: the step, the metric, and the lines of `train.log`
  around it; let the run finish. An out-of-memory: report it with its logs, run the next task anyway.

## C4 (optional): C1 with the rollout servers kept awake

As perf round 5's E4 (82.46 s there against E2's 88.89 s):

```bash
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-c.env,ARM=rr-fast,TAG=c4,ACTOR_DP=2,G6_EXTRA=actor_rollout_ref.rollout.free_cache_engine=False" $S/g6_2node.sbatch
```

**Expected:** as C1, `free_cache_engine=False` in the launcher's command line; report the same medians and peaks.
E4's peak here was 80,011 MiB on node-a.

## Return

Branch `handoff/h100-h3-g6-c-results-20261210` on the RL-Kernel fork: `C1/` … `C5/` as round 1's `P<n>/`
(`train.log`, `summary.json`, `gate-lines.txt`, `smi_node{0,1}.csv`, `gpus_node*.txt`, `node*.txt`, `commits.txt`,
`env.txt`, `build.log`, `argv.txt`, `train_rc.txt`, `ray_*.log`, `ray_logs_node*/`; not `out/` or `lora-sync/`),
the `C<n>-gemm-env.txt` files, the `.out` files, `not-green-attempts/` if any, and a `SUMMARY.md` with
one line per task and the same-day ratios (C1 / C3, C1 / C2, C1 / C5). Redacted as round 1.
