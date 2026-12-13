# H100 handoff: H3 G6 S2 again with the provider token refiner pinned to math SDPA, 2 x 4 H100 (2026-12-13)

## Why

RFC #420. The strict-boundary round (`handoff/h100-h3-g6-strict-20261211`) returned S1 green and S2 not green:
S2 (`strict_boundaries=False`, `refiner_lora=False`) matched on steps 1-2 and mismatched from step 3 on. S2 is the
only G6 run so far whose token refiner runs on Diffusers' code **without** a LoRA:

- With a refiner LoRA (the recipe; rounds C/D, the recipe's R2) the refiner's attention runs on PyTorch's math SDPA
  backend (`h3_lora._refiner_block_forward`), the same program in the actor and the rollout.
- Without one it ran PyTorch's default SDPA backends. On H100 their forward gives one of two results from process
  to process (2 x 4 H100, 2026-12-03, recorded in `h3_lora.pin_refiner_math_sdpa`). Actor and rollout are separate
  processes, so they can disagree, depending on the prompt.
- S1 never reaches that code: the strict refiner row replaces it.

**The change** (this README's parent commit, on `f9ff5b920`): `parallel_model_execution` (both the actor and the
rollout binding run every forward inside it) holds the refiner on math SDPA whenever `strict_boundaries=False`, with
or without a refiner LoRA (`h3_lora.refiner_math_sdpa`, restored on exit). With a refiner LoRA nothing changes (it
ran math SDPA already); with strict boundaries nothing changes (not applied). Python only: `git diff --stat
f9ff5b920 FETCH_HEAD~1` lists `rl_engine/validation/models/h3_lora.py`, `.../h3_parallel_model.py` and one test file.

**Code:** `<RLK9>` = RL-Kernel at this README's parent (the change), built in place by the G6 job as `<RLK8>` was.
`<VO3>` = verl-omni fork `d87ba13`, unchanged. **Scripts:** round 1's folder exactly as on the 100-step branch
(`<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts`, unchanged). **Site file:** `site-s2r.env` = `site-c.env` with
three lines changed (below). No new script.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **R1** | S2 again on `<RLK9>`: G6 R/R `rr-fast`, actor TP4 x DP2, 8 steps, `strict_boundaries=False`, `refiner_lora=False` | 2 x 4 H100, exclusive | 25-30 min |
| **R2** (optional) | R1 with the recipe's LoRA (no `G6_EXTRA`, `refiner_lora=True`): the change leaves the recipe green | 2 x 4 H100, exclusive | 25-30 min |

Order: R1 → R2 on the same pair of nodes. If an allocation has room for one task only, R1.

## Rules

Round 1's Rules apply unchanged (`handoff/h100-h3-g6-e2e-20261202`): clean trees before and after, both nodes
exclusive with 4 idle GPUs each (rc 96 otherwise), no NCCL variables (with round 1's two exceptions), failures
reported as they are in `not-green-attempts/`, rerun only with a new `TAG`, install nothing, push only the results
branch, redaction as round 1, `git add -f` the logs, `git commit -s`, no AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-strict-s2r-20261213
git diff --stat f9ff5b920 FETCH_HEAD~1                  # the three Python files above, nothing in csrc/
git worktree add --detach <RLK9> FETCH_HEAD~1          # built in place by the G6 job
git -C <RLK9> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-g6-strict-s2r-20261213/README.md > <OUT>/README-s2r.md   # this file
git -C <VO3> log -1 --format='%H %s'                   # d87ba13..., unchanged
cp <WORK>/site-c.env <WORK>/site-s2r.env               # then change only the lines below
```

`site-s2r.env` differs from `site-c.env` in these three lines:

```bash
RLK_W=<RLK9>
export VLLM_CACHE_ROOT=<WORK>/cache-s2r/vllm
export TRITON_CACHE_DIR=<WORK>/cache-s2r/triton
```

## R1, R2: G6

As the strict round's S2, with the new site file:

```bash
S=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
X=actor_rollout_ref.actor.rl_kernel_h3
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-s2r.env,ARM=rr-fast,TAG=r1,ACTOR_DP=2,G6_EXTRA=$X.strict_boundaries=False $X.refiner_lora=False" \
  $S/g6_2node.sbatch
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-s2r.env,ARM=rr-fast,TAG=r2,ACTOR_DP=2" \
  $S/g6_2node.sbatch
```

From an allocation shell (as the earlier rounds ran): the same variables exported (quote `G6_EXTRA`), then
`g6_2node.sbatch`, with the clean-up between tasks of those rounds.

**Expected:**
- **R1:** `train_rc.txt` exit 0, steps 1-8, `rr_gate_pass` true on every step (0 velocity / mean mismatch, 192
  rollout and 96 training digests compared, `logprob_abs_diff_max` 0). `build_check.txt` shows `_C` from `<RLK9>`.
  `argv.txt` ends with `rl_kernel_h3.strict_boundaries=False rl_kernel_h3.refiner_lora=False`. Report the medians
  over steps 2-8 (step, `gen`, `old_log_prob`, `update_actor`, `update_weights`) and the peak MiB per GPU on each
  node. The strict round's S2: not green from step 3 (the result this round answers).
- **R2:** as R1, no `G6_EXTRA` in `argv.txt`; the gate 0 on every step. Round D's D1 (the same LoRA on `<RLK8>`):
  71.76 s per step, peak 79,999 MiB.
- A non-zero mismatch on any step is the result to report first: the step, the metric, and the lines of `train.log`
  around it; let the run finish. A start-up failure: report the first traceback of `train.log`.

## Return

Branch `handoff/h100-h3-g6-strict-s2r-results-20261213` on the RL-Kernel fork: `R1/` (and `R2/`) as round 1's
`P<n>/` (`train.log`, `summary.json`, `gate-lines.txt`, `smi_node{0,1}.csv`, `gpus_node*.txt`, `node*.txt`,
`commits.txt`, `env.txt`, `build.log`, `build_check.txt`, `argv.txt`, `train_rc.txt`, `ray_*.log`,
`ray_logs_node*/`; not `out/` or `lora-sync/`), the `.out` files, `not-green-attempts/` if any, and a `SUMMARY.md`
with one line per task. Redacted as round 1.
