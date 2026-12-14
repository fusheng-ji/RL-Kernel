# H100 handoff: H3 G7 mixed arms R/P and P/R, 2 x 4 H100 (2026-12-14)

## Why

RFC #420, gate G7: which side carries the train/rollout drift? Two mixed arms, each with one side on RL-Kernel and
the other on stock verl-omni:

- **R/P**: the R/R actor grid (TP4 x DP2, FA4, Ulysses, LoRA products `fast`) with the **stock** vLLM-Omni rollout.
  The grid rebuilds the peft LoRA from its own export files and the stock adapter sync carries it (the rollout keeps
  its base weights; only the LoRA moves).
- **P/R**: the **stock** FSDP2 + Ulysses SP2 actor with the **R/R rollout binding** (FA4, `fast`, Diffusers'
  boundary modules). The actor's peft LoRA is cut into the binding's shard files and goes through the R/R sync hook.

On B200 (2026-12-12) both mixed arms mismatched on every step, at the P/P level; only R/R was 0 (reference numbers
below). This round repeats them on H100, with a same-day stock P/P and R/R pair on the same nodes.

**Code:**
- `<RLK9>` = RL-Kernel `a3c3cc5ff` (this README's parent: the refiner math-SDPA fix, as built in place for the S2r
  round). No rebuild needed if `<RLK9>` is that build.
- `<VO4>` = verl-omni fork `f2e083c` (branch `rl-kernel/h3-g7`): `d87ba13` (= `<VO3>`, rounds C/D/S2r) plus two
  commits, `6ee6a55` (the G7 arms: `RL_KERNEL_H3_ARM=rr|rp|pr`, two launchers, CPU tests) and `f2e083c` (the P/R
  launcher passes its 0/1 flag to Ray as a string). With `RL_KERNEL_H3_ARM` unset (`rr`) the R/R path is unchanged;
  G4 checks that.
- **Scripts:** `scripts/` next to this README = round 1's folder (`h100-handoff/h3-g6-e2e-20261202/scripts`) with
  two changes: `run_arm.sh` gains the arms `rp` and `pr`, and `g6_2node.sbatch`'s usage line lists them. Every other
  file is byte-identical to round 1's (`gen_bench*` and `p6s_*` are left out, unused here).

| Task | What | Shape | Time cap | Est. |
|---|---|---|---|---|
| **G1** | R/P: `ARM=rp`, actor TP4 x DP2, rollout 2 x TP4, 8 steps | 2 x 4 H100, exclusive | 1 h 30 min | 30-35 min |
| **G2** | P/R: `ARM=pr`, stock actor SP2, rollout 2 x TP4 binding, 8 steps | 2 x 4 H100, exclusive | 1 h 30 min | 30-35 min |
| **G3** | same-day P/P: `ARM=pp-sdpa`, 8 steps | 2 x 4 H100, exclusive | 1 h 30 min | 25-30 min |
| **G4** | same-day R/R on `<VO4>`: `ARM=rr-fast`, TP4 x DP2, 8 steps | 2 x 4 H100, exclusive | 1 h 30 min | 25-30 min |

Order: G1 → G2 → G3 → G4 on the same pair of nodes. If an allocation has room for two tasks only: G1 and G2.

## Rules

Round 1's Rules apply unchanged (`handoff/h100-h3-g6-e2e-20261202`): clean trees before and after, both nodes
exclusive with 4 idle GPUs each (rc 96 otherwise), no NCCL variables (with round 1's two exceptions), install
nothing, push only the results branch, redaction as round 1, `git add -f` the logs, `git commit -s`, no AI
attribution lines. **A mismatch is not a failure here** (G1, G2 and G3 are expected to mismatch): report what the
run gives. Reruns: only a start-up failure outside the arm (rc 96 / 97, a node that does not join, Ray not
starting) may be rerun once with a new `TAG`; anything the trainer itself reports is the result, in
`not-green-attempts/` if the run did not finish.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g7-mixed-20261214
git rev-parse FETCH_HEAD~1                              # = a3c3cc5ff...: <RLK9>, as built for S2r
git -C <RLK9> log -1 --format='%H %s'; git -C <RLK9> status --porcelain   # a3c3cc5ff, clean
git worktree add --detach <HW7> FETCH_HEAD              # this README and scripts/ (read-only use)
cd <VO3-REPO>
git fetch https://github.com/fusheng-ji/verl-omni.git rl-kernel/h3-g7
git rev-parse FETCH_HEAD FETCH_HEAD~2                   # = f2e083c..., d87ba13...
git worktree add --detach <VO4> FETCH_HEAD
git -C <VO4> log -3 --format='%h %s'                    # f2e083c, 6ee6a55, d87ba13
cp <WORK>/site-s2r.env <WORK>/site-g7.env              # then change only the lines below
```

`site-g7.env` differs from `site-s2r.env` in these lines: `FORK_W` is `<VO4>`, and the compile caches are
node-local and unique per job and task (`SLURM_JOB_ID` and `TAG` are set when the sbatch and every node source the
site file; nothing on shared storage):

```bash
FORK_W=<VO4>
export VLLM_CACHE_ROOT=/tmp/c$SLURM_JOB_ID-$TAG/vllm
export TRITON_CACHE_DIR=/tmp/c$SLURM_JOB_ID-$TAG/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/c$SLURM_JOB_ID-$TAG/inductor
```

(`RLK_W=<RLK9>` and the other lines stay as in `site-s2r.env`. If `site-s2r.env` sets the caches elsewhere, those
three lines replace them.)

## G1-G4

```bash
S=<HW7>/h100-handoff/h3-g7-mixed-20261214/scripts
for t in "rp g1 ACTOR_DP=2" "pr g2" "pp-sdpa g3" "rr-fast g4 ACTOR_DP=2"; do
  set -- $t
  sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=01:30:00 --output=<WORK>/%j.out \
    --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-g7.env,ARM=$1,TAG=$2,TRAIN_TIMEOUT=4800${3:+,$3}" \
    $S/g6_2node.sbatch
done
```

One at a time on the same two nodes (submit the next when the previous ends, or chain with
`--dependency=afterany`). From an allocation shell (as the earlier rounds ran): the same variables exported, then
`g6_2node.sbatch`, with the clean-up between tasks of those rounds; `TAG` keeps the caches apart there too.

After each task, on node 0:

```bash
R=<WORK>/runs/g6-<ARM>-<TAG>
(cd "$R" && find lora-sync -maxdepth 3 | sort) > "$R/lora-sync-listing.txt"
grep -rhE "RL-Kernel H3 binding installed|RL-Kernel H3 LoRA sync|P/R|source dtype" "$R"/ray_logs_node* 2>/dev/null \
  | head -40 > "$R/sync-lines.txt"
```

**Expected (the pass gate per task):**
- **All four:** `train_rc.txt` exit 0, steps 1-8 in `gate-lines.txt`, `argv.txt` naming the arm's launcher
  (`..._rl_kernel_rp.sh`, `..._rl_kernel_pr.sh`, `..._rl_kernel_pp.sh`, `..._rl_kernel_rr.sh`), both trees clean
  after (`train_rc.txt`). Report the medians over steps 2-8 (step, `gen`, `old_log_prob`, `update_actor`,
  `update_weights`) and the peak MiB per GPU on each node.
- **G1 (R/P):** `rollout_corr/rlk_digests_compared` 192 on every step (the comparison runs); per step, the
  velocity / mean mismatch counts (rollout and training pass) and `logprob_abs_diff_max`. `rr_gate_pass` false is
  the expected outcome, not a failure. `lora-sync-listing.txt` shows a `*-rp/` directory with the latest
  `v00000<n>` (older versions are pruned): the R/P export path.
- **G2 (P/R):** per step `logprob_abs_diff_max` (no digests: the stock actor makes none). `lora-sync-listing.txt`
  shows the latest `v00000<n>-step<n>/` with `cp0/` and `cp1/` (older versions are pruned): the P/R export path
  into the binding. `sync-lines.txt` has the binding's install line for replicas 0 and 1 if the Ray logs carry the
  workers' info lines (empty is not a failure).
- **G3 (P/P):** per step `logprob_abs_diff_max`, non-zero as in every stock run.
- **G4 (R/R on `<VO4>`):** `rr_gate_pass` true on every step (0 velocity / mean mismatch, 192 rollout and 96
  training digests compared, `logprob_abs_diff_max` 0), as the S2r round's R2 on `<VO3>`.
- A start-up refusal in G1 or G2 (a `RLKernelSyncError`, a launcher's shape check, an import error): report the
  first traceback of `train.log` and go on with the next task.

**Reference numbers** (8 steps, the same workload; `logprob_abs_diff_max` at step 1 / range over steps 2-8):

| Arm | Where | Gate | `logprob_abs_diff_max` | Median step | Peak MiB |
|---|---|---|---|---|---|
| R/R | 1 x 8 B200, 12-11 | 0 every step | 0 / 0 | 46.7 s | 81,558 |
| P/P (SDPA) | 1 x 8 B200, 12-11 | n/a | 2.1e-5 / 3.7e-5 - 1.2e-4 | 45.2 s | 69,502 |
| **R/P** | 1 x 8 B200, 12-12 | 192/192 rollout and 48/48 training digests differ every step | 2.7e-5 / 9.9e-5 - 2.9e-4 | 50.4 s | 77,727 |
| **P/R** | 1 x 8 B200, 12-12 | n/a (no actor digests) | 2.4e-5 / 7.7e-5 - 3.4e-4 | 50.4 s (`update_weights` 13.4 s) | 74,129 |
| R/R, no refiner LoRA, `<RLK9>` | 1 x 8 B200, 12-13 | 0 every step | 0 / 0 | 46.86 s | 81,715 |
| R/R (S2r R2), `<RLK9>` + `<VO3>` | 2 x 4 H100, 12-13 | 0 every step | 0 / 0 | 71.53 s | 80,079 |
| P/P pp-fa3 (D2) | 2 x 4 H100, 12-10 | n/a | 3.55e-5 / 3.7e-5 - 1.15e-4 | 74.71 s | 62,747 |
| P/P pp-sdpa (P5, round 1, early stack) | 2 x 4 H100, 12-03/04 | n/a | 2.61e-5 / 5.1e-5 - 1.26e-4 | 72.87 s | 61,199 |

## Not covered

- The recipe's FA3 pair for the stock sides (`pp-fa3`-style mixed arms); both mixed arms use the SDPA pair, as on
  B200.
- `strict_boundaries=True` in either mixed arm; one node (1 x 8); more than 8 steps; rollout TP different from the
  actor's TP (the R/P launcher refuses it).
- Why the drift enters on each side (which op): G7 says on which side, not which op.

## Return

Branch `handoff/h100-h3-g7-mixed-results-20261214` on the RL-Kernel fork: `G1/` to `G4/` as round 1's `P<n>/`
(`train.log`, `summary.json`, `gate-lines.txt`, `smi_node{0,1}.csv`, `gpus_node*.txt`, `node*.txt`, `commits.txt`,
`env.txt`, `build.log`, `argv.txt`, `train_rc.txt`, `ray_*.log`, `ray_logs_node*/`; not `out/` or `lora-sync/`),
plus `lora-sync-listing.txt` and `sync-lines.txt` for each task, the `.out` files, `not-green-attempts/` if any,
and a `SUMMARY.md` with one line per task (for G1-G3: the per-step mismatch counts and `logprob_abs_diff_max`; for
G4: the gate). Redacted as round 1.
