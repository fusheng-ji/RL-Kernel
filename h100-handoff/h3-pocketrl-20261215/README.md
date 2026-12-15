# H100 handoff: PocketRL-style shared LoRA A/B on the H3 recipe, 2 x 4 H100 (2026-12-15)

## Why

RFC #420 asks whether PocketRL (arXiv 2611.37942) helps the H3 G6 RL step. PocketRL has three techniques:

- **ActGRA** (activation-basis gradient projection) and **16-bit weights with a 4-bit remainder**: both target
  full-weight training, so they do not apply to G6, which trains LoRA only.
- **Trainer and rollout share one weight copy**: the only one that applies, rebuilt here for H3.

**What the change does.** The actor moves its LoRA parameters once into one flat buffer and hands it to the
vLLM-Omni worker on the same GPU over CUDA IPC. The rollout's LoRA becomes a view of the actor's memory. After that,
no per-step LoRA file is written to the sync directory, read back or copied. Two modes:

- `ipc`: the LoRA digests are still compared every step.
- `ipc-trust`: the digests are compared only at the first bind.

**B200 result** (2 x 4 B200, the three arms back to back in one allocation, 8 steps each, medians of steps 2-8, s):

| arm | step | gen | old_log_prob | update_actor | update_weights | peak MiB | R/R gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `off` (= recipe `rr`) | 47.64 | 18.73 | 4.95 | 18.30 | 5.03 | 81,596 | PASS 8/8 |
| `ipc` | 43.78 | 18.54 | 4.74 | 16.56 | 3.30 | 80,792 | PASS 8/8 |
| `ipc-trust` | 45.41 | 18.86 | 4.92 | 17.85 | 2.81 | 80,128 | PASS 8/8 |

**How to read it.** Only `update_weights` is changed by the code: 1.7 s faster (`ipc`) and 2.2 s faster
(`ipc-trust`). The other phase differences are run-to-run variation. This round measures the same on H100 (recipe
R2: `update_weights` 5.59 s).

**Code**

- **RL-Kernel:** `<RLKP>` = this README's parent commit, `5efdff8d3`. That is two commits on the recipe head
  `70fd7c5f0` (#1090, merged since):
  - `H3GridActor.share_lora` (`rl_engine/integrations/engines/train/h3_grid_actor.py`);
  - `rlk_h3_share_lora` (`rl_engine/integrations/engines/rollout/vllm/h3_omni_worker.py`);
  - `H3_VERL_OMNI_DIR` in `env.sh` / `container.sh` (only for the image; this round runs on the host).
- **verl-omni:** branch `exp/h3-pocketrl-lora-share` on the fusheng-ji/verl-omni fork, commit `ec9ae70`. That is one
  commit on `d87ba13`, the recipe's pin. It changes `verl_omni/integrations/rl_kernel/{engine/h3_engine.py,
  rollout/sync_hook.py}`:
  - the mode comes from `RL_KERNEL_H3_LORA_SHARE=off|ipc|ipc-trust`, default `off`, which is the d87ba13 behaviour;
  - every arm prints one `rlk_h3_sync_s` line per sync with the sync's own breakdown.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **P0** | two checkouts (`<RLKP>`, `<VOP>`), build check; reuse recipe round R0's workspace `<H3W>` | login node | 10 min |
| **P1** | `run.sh rr` three times in one allocation: `ipc`, `off`, `ipc-trust`, 8 steps each | 2 x 4 H100, exclusive | 60-90 min |

## Rules

The recipe round's rules apply (`handoff/h100-h3-recipe-20261211`, README "Rules"):

- clean trees before and after;
- both nodes exclusive, 4 idle GPUs each, GPUs requested explicitly;
- failures reported as they are, in `not-green-attempts/`;
- rerun only with a new `RUN_TAG`;
- push only the results branch;
- redact as round 1;
- `git add -f` the logs, `git commit -s`, no AI attribution lines.

**Environment.** Install nothing. This round uses R0's recipe venv and weights as they are. The NCCL/Gloo variables
are the same as in recipe R2/R3, if any.

**Separate checkout.** `<RLKP>` must be its own checkout, not R0's `<RLKR>`. `run.sh` builds the CUDA extension
inside the checkout and takes a lock there.

## P0: checkouts

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-pocketrl-20261215
git worktree add --detach <RLKP> FETCH_HEAD~1          # = 5efdff8d3
git -C <RLKP> log -3 --format='%H %s'                  # 5efdff8d3, f2cae6ea9, 70fd7c5f0
git clone https://github.com/fusheng-ji/verl-omni.git <VOP>
git -C <VOP> checkout --detach ec9ae700d2982c5fe1bf6a84df79dc7bc22e175e
git -C <VOP> log -2 --format='%H %s'                   # ec9ae70, then d87ba139
```

`<VOP>` must be on storage both nodes see.

## P1: three arms, same nodes

```bash
salloc <partition/account> -N 2 --gpus-per-node=4 --exclusive --time=02:00:00
# inside the allocation, from <RLKP>:
export H3_E2E_ROOT=<H3W> VERL_OMNI_DIR=<VOP> NNODES=2   # (+ the NCCL variables of R2/R3, if any)
unset SLURM_CPUS_PER_TASK SLURM_CPU_BIND SLURM_TRES_PER_TASK
for mode in ipc off ipc-trust; do
  RUN_TAG=p1-$mode srun --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" --kill-on-bad-exit=0 \
    bash scripts/h3_verl_omni/run.sh rr "+ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_LORA_SHARE=$mode" \
    2>&1 | tee <OUT>/p1-$mode.out
done
```

Keep the order: `ipc` first, so that a bind failure shows within the first ~15 min.

**Expected**, for each arm, in `<H3W>/runs/rr-tp4cp1dp2-p1-<mode>/`:

- **Exit and gate.**
  - `run_info.txt` ends with `exit 0`.
  - It shows `verl-omni ec9ae700…` and `rl-kernel 5efdff8d3…`.
  - `env.txt` says `imports from the checkouts: True`.
  - `summarize.py --brief` says `R/R gate PASS on every step` for steps 1-8 (0 mismatch, 192 rollout digests per
    step, `logprob_abs_diff_max` 0).
- **Sync lines.** `train.log` has one `rlk_h3_sync_s mode=<mode> cp0 …` and one `cp1` line per sync (9 per run:
  step 0 plus 8 steps).
  - On B200, `ipc` showed `rollout_load` ≈ 7.5 s at step 0 (the one-time bind), then ≈ 0.27 s.
  - `off` showed `export` and `rollout_load` together ≈ 2 s every step.
- **Medians.**
  - `off` should be near recipe R2: 72.3 s, `update_weights` 5.59 s, peak 79,999 MiB.
  - The `update_weights` gap between `off` and `ipc` / `ipc-trust` is the result.
- **Failures.**
  - A non-zero R/R mismatch in an `ipc` arm is the most important result: report the step, the metric and the
    `train.log` lines around it, and let the run finish.
  - A refusal at the bind (`rlk_h3_share_lora refused`, `RLKernelSyncError`, a device-UUID mismatch) is a
    result too: report it, then still run `off` and `ipc-trust`.

## Return

Branch `handoff/h100-h3-pocketrl-results-20261215` on the RL-Kernel fork, containing:

- `P0/`: the two `log` outputs above.
- `P1/<mode>/`: each run folder:
  - `run_info.txt`, `summary.json`, `train.log`, `argv.txt`, `env.txt`, `build.log`, `build_check.txt`,
    `gpus_node*.txt`, `smi_node*.csv`, `ray_node*.log`, `*.warn` if any;
  - leave out `out/`, `lora-sync/` and every `.pt`.
- The `.out` files, and `not-green-attempts/` if any.
- A `SUMMARY.md` with:
  - one line per arm: exit, gate, medians of steps 2-8 (step, gen, old_log_prob, update_actor, update_weights), peak
    per node;
  - per arm, the `rlk_h3_sync_s` medians of `export`, `rollout_load`, `resume_weights` and `resume_kv_cache` over
    steps 2-8;
  - which NCCL variables were set.

Redact as round 1: no host names, IPs, user names or absolute paths.
