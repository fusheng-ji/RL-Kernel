#!/usr/bin/env bash
# One Phase 3 arm (100 steps, val every 10) inside a 2 x 4 H100 allocation.
# Usage, from <RLKR> inside the allocation:  bash h100-handoff/h3-phase3-20261217/run_arm.sh <ARM> <H3W>
# ARM: a1..a9 (see README). Output: <H3W>/runs/<variant>-<layout>-p3h-<arm>/
set -uo pipefail
ARM=${1:?arm a1..a9}
H3W=${2:?H3 workspace}
case $ARM in
  a1) V=rr    BYP=1 SEED=42 ;;
  a2) V=stock BYP=1 SEED=42 ;;
  a3) V=stock BYP=0 SEED=42 ;;
  a4) V=rr    BYP=1 SEED=43 ;;
  a5) V=stock BYP=1 SEED=43 ;;
  a6) V=stock BYP=0 SEED=43 ;;
  a7) V=rr    BYP=1 SEED=44 ;;
  a8) V=stock BYP=1 SEED=44 ;;
  a9) V=stock BYP=0 SEED=44 ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
export H3_E2E_ROOT=$H3W NNODES=2 STEPS=100 TRAIN_PROMPTS=16 ROLLOUT_N=8 MINI_BATCH_PROMPTS=16
export DATA_DIR=$H3W/data/av2k TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-61200}
unset SLURM_CPUS_PER_TASK SLURM_CPU_BIND SLURM_TRES_PER_TASK
P=actor_rollout_ref.rollout.val_kwargs.pipeline
OV=(actor_rollout_ref.actor.optim.lr=1e-4 data.seed=$SEED actor_rollout_ref.rollout.seed=$SEED
    actor_rollout_ref.rollout.algo.sde_window_seed=$SEED
    trainer.test_freq=10 trainer.val_before_train=True
    $P.height=256 $P.width=384 $P.num_frames=121 $P.frame_rate=24.0 $P.num_inference_steps=10
    $P.true_cfg_scale=1.0 +$P.output_type=pt
    actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5)
[[ $BYP == 1 ]] && OV+=(algorithm.rollout_correction.bypass_mode=True)
echo "arm $ARM variant $V bypass $BYP seed $SEED steps $STEPS 16x8 mini16 clip 1e-5 data $DATA_DIR"
RUN_TAG=p3h-${ARM}${RUN_SUFFIX:-} srun --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_ON_NODE" \
  --kill-on-bad-exit=0 bash scripts/h3_verl_omni/run.sh "$V" "${OV[@]}"
