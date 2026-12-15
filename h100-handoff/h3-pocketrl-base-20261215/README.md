# H100 handoff: servers awake + shared LoRA (`ipc-trust`) + shared base DiT, 2 x 4 H100 (2026-12-15)

## Why

RFC #420, follow-up to `handoff/h100-h3-pocketrl-20261215` (the shared-LoRA A/B, P0-P1). That round shares only
the LoRA between the actor and the vLLM-Omni worker on the same GPU. This one adds two things:

- **Servers awake** (`run.sh awake`): the rollout keeps its weights between steps, so there is no sleep/wake per
  step. Combined with `ipc-trust`, almost nothing is left of the weight sync.
- **Shared base DiT** (`RL_KERNEL_H3_BASE_SHARE=ipc`): the rollout's bound DiT runs on the actor's frozen base
  weights over CUDA IPC, instead of its own copy read from the checkpoint (~15.5 GB per GPU). It is bound once,
  at the first sync. Its checksum (an integer sum over the base bytes) is compared at the bind; the actor also
  refuses a base tensor that is replaced after the share.

**B200 result** (2 x 4 B200, the three arms back to back in one allocation, 8 steps each, medians of steps 2-8, s):

| arm (`run.sh awake`) | step | gen | old_log_prob | update_actor | update_weights | peak MiB | R/R gate |
|---|---:|---:|---:|---:|---:|---:|---|
| `ipc-trust` + shared base | 39.63 | 16.41 | 4.81 | 17.17 | 0.21 | 62,816 | PASS 8/8 |
| `ipc-trust` | 39.79 | 16.43 | 4.66 | 17.35 | 0.23 | 80,382 | PASS 8/8 |
| `off` (= recipe `awake`) | 45.14 | 16.54 | 4.72 | 16.88 | 4.97 | 81,792 | PASS 8/8 |

- `ipc-trust` vs `off`: `update_weights` 4.97 → 0.21 s, step 45.14 → 39.63 s (-12 %).
- The shared base changes no time per step (the base never moves). It takes 17.6 GB off the peak and shortens the
  one-time bind at step 0 (`rollout_load` 7.20 → 2.72 s).
- A second B200 allocation (`ipc` instead of `ipc-trust`, with and without the shared base, also `rr`) gave the same
  picture: peak 80,382 → 62,816 MiB (`awake`) and 80,792 → 64,408 MiB (`rr`), gate PASS 8/8 in every arm.

**What is new to measure on H100.** H100 has 95,830 MiB per GPU; recipe `awake` peaked at 80,313 MiB there. The
shared base should take ~15-16 GB off the peak; `update_weights` should drop to well under 1 s.

**Code**

- **RL-Kernel:** `<RLKB>` = this README's parent commit, `fb0d20cac`. It is the previous PocketRL handoff
  (`97667c9a6`: shared LoRA on the recipe head `70fd7c5f0`) plus one commit:
  - `h3_sharded_load.share_model` / `load_shared_model` / `base_checksum`
    (`rl_engine/validation/models/h3_sharded_load.py`);
  - `H3GridActor.share_base` / `base_checksum` (`rl_engine/integrations/engines/train/h3_grid_actor.py`);
  - `rlk_h3_install(shared_base=...)` (`rl_engine/integrations/engines/rollout/vllm/h3_omni_worker.py`).
- **verl-omni:** branch `exp/h3-pocketrl-base-share` on the fusheng-ji/verl-omni fork, commit `1be718c`. It is
  `ec9ae70` (the previous round's) plus one commit in `verl_omni/integrations/rl_kernel/{engine/h3_engine.py,
  rollout/sync_hook.py}`. `RL_KERNEL_H3_BASE_SHARE=off|ipc`, default `off`; `ipc` needs
  `RL_KERNEL_H3_LORA_SHARE=ipc` or `ipc-trust`. The `rlk_h3_sync_s` line shows `mode=<lora mode>+base` when on.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **Q0** | two checkouts (`<RLKB>`, `<VOB>`); reuse recipe round R0's workspace `<H3W>` | login node | 10 min |
| **Q1** | `run.sh awake` three times in one allocation, 8 steps each | 2 x 4 H100, exclusive | 50-70 min |

Q1 does not depend on the P0-P1 round; either may run first.

## Rules

As the P0-P1 round (`handoff/h100-h3-pocketrl-20261215`, README "Rules"): clean trees before and after; both nodes
exclusive with 4 idle GPUs each, GPUs requested explicitly; failures reported as they are, in
`not-green-attempts/`; rerun only with a new `RUN_TAG`; push only the results branch; redact as round 1;
`git add -f` the logs, `git commit -s`, no AI attribution lines. Install nothing; the NCCL/Gloo variables are those
of recipe R2/R3, if any. `<RLKB>` must be its own checkout (not R0's `<RLKR>` or P0's `<RLKP>`).

## Q0: checkouts

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-pocketrl-base-20261215
git worktree add --detach <RLKB> FETCH_HEAD~1          # = fb0d20cac
git -C <RLKB> log -2 --format='%H %s'                  # fb0d20cac, then 97667c9a6
git clone https://github.com/fusheng-ji/verl-omni.git <VOB>
git -C <VOB> checkout --detach 1be718c875d6e17d054324599f034af51314b291
git -C <VOB> log -3 --format='%H %s'                   # 1be718c, ec9ae70, d87ba139
```

`<VOB>` must be on storage both nodes see.

## Q1: three arms, same nodes

```bash
salloc <partition/account> -N 2 --gpus-per-node=4 --exclusive --time=01:45:00
# inside the allocation, from <RLKB>:
export H3_E2E_ROOT=<H3W> VERL_OMNI_DIR=<VOB> NNODES=2   # (+ the NCCL variables of R2/R3, if any)
unset SLURM_CPUS_PER_TASK SLURM_CPU_BIND SLURM_TRES_PER_TASK
E=+ray_kwargs.ray_init.runtime_env.env_vars
for arm in ipc-trust:ipc ipc-trust:off off:off; do
  IFS=: read -r mode base <<<"$arm"
  RUN_TAG=q1-$mode-base$base srun --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" --kill-on-bad-exit=0 \
    bash scripts/h3_verl_omni/run.sh awake "$E.RL_KERNEL_H3_LORA_SHARE=$mode" "$E.RL_KERNEL_H3_BASE_SHARE=$base" \
    2>&1 | tee <OUT>/q1-$mode-base$base.out
done
```

Keep the order: the shared-base arm first, so that a bind failure shows within the first ~15 min.

**Expected**, for each arm, in `<H3W>/runs/awake-tp4cp1dp2-q1-<mode>-base<base>/`:

- **Exit and gate.** `run_info.txt` ends with `exit 0` and shows `verl-omni 1be718c…` and `rl-kernel fb0d20cac…`;
  `env.txt` says `imports from the checkouts: True`; `summarize.py --brief` says `R/R gate PASS on every step` for
  steps 1-8.
- **Sync lines.** One `rlk_h3_sync_s` line per CP group and sync (9 per run). The first arm's lines read
  `mode=ipc-trust+base`; with `ipc-trust` the per-step `export` is ~0 and `rollout_load` a few ms after step 0.
- **Peak.** The first arm's peak should be ~15-16 GB below the other two (B200: 62,816 vs 80,382 and 81,792 MiB).
- **Failures.**
  - A bind refusal (`shared base checksum`, `is not this worker's`, `rlk_h3_install failed`) or an out-of-memory
    is a result: report it with the `train.log` lines around it, then still run the other two arms.
  - A non-zero R/R mismatch in any arm is the most important result: report the step, the metric and the
    `train.log` lines around it, and let the run finish.

## Return

Branch `handoff/h100-h3-pocketrl-base-results-20261215` on the RL-Kernel fork, containing:

- `Q0/`: the two `log` outputs above.
- `Q1/<mode>-base<base>/`: each run folder (`run_info.txt`, `summary.json`, `train.log`, `argv.txt`, `env.txt`,
  `build.log`, `build_check.txt`, `gpus_node*.txt`, `smi_node*.csv`, `ray_node*.log`, `*.warn` if any); leave out
  `out/`, `lora-sync/` and every `.pt`.
- The `.out` files, and `not-green-attempts/` if any.
- A `SUMMARY.md` with one line per arm (exit, gate, medians of steps 2-8: step, gen, old_log_prob, update_actor,
  update_weights; peak per node), the `rlk_h3_sync_s` medians of `export` and `rollout_load` over steps 2-8, the
  first arm's step-0 sync line, and which NCCL variables were set.

Redact as round 1: no host names, IPs, user names or absolute paths.
