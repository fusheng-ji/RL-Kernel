#!/bin/bash
# The driver, on node 0 inside the Ray cluster. ARM: rr-fast / rr-ieee (RL-Kernel R/R: FA4 Ulysses grid, LoRA products
# fast or ieee) or pp-sdpa / pp-fa3 (stock verl-omni P/P with the SDPA pair, as on B200, or the recipe's FA3 pair).
set -u
cd "$FORK_W"
L=examples/flowgrpo_trainer/minimax_h3
export TOTAL_TRAINING_STEPS=${STEPS:-8} OUTPUT_DIR=$RUN/out
EXTRA=()
[[ -n ${ROLLOUT_GPU_MEM:-} ]] && EXTRA+=("actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM")
# G6_EXTRA: further Hydra overrides ("key=value ..."), after the launcher's own (a later override wins), e.g.
# "trainer.total_epochs=25" for 100 steps (16 prompts / 4 per step = 4 steps per epoch; the launcher pins 15 epochs).
[[ -n ${G6_EXTRA:-} ]] && read -r -a _g6x <<< "$G6_EXTRA" && EXTRA+=("${_g6x[@]}")
X=actor_rollout_ref.actor.rl_kernel_h3
case $ARM in
  rr-fast|rr-ieee)
    export ACTOR_ATTN_BACKEND=native ROLLOUT_ATTN_BACKEND=TORCH_SDPA  # the parts the grid does not run, as on B200
    S=$L/run_minimax_h3_t2va_lora_v1_rl_kernel_rr.sh
    EXTRA+=("$X.attention=fa4" "$X.cp_mode=ulysses" "$X.lora_gemm=${ARM#rr-}") ;;
  pp-sdpa)
    export ACTOR_ATTN_BACKEND=native ROLLOUT_ATTN_BACKEND=TORCH_SDPA
    S=$L/run_minimax_h3_t2va_lora_v1_rl_kernel_pp.sh ;;
  pp-fa3)
    S=$L/run_minimax_h3_t2va_lora_v1_rl_kernel_pp.sh ;;  # the recipe's default pair (Hopper only)
  *) echo "unknown ARM $ARM"; exit 2 ;;
esac
echo "$S ${EXTRA[*]}" > "$RUN/argv.txt"
timeout ${TRAIN_TIMEOUT:-20000} bash "$S" "${EXTRA[@]}" > "$RUN/train.log" 2>&1
rc=$?
echo "train exit=$rc" >> "$RUN/train_rc.txt"
grep -E 'rlk_(velocity|mean)_mismatch|rlk_digests_compared|logprob_abs_diff|step:' "$RUN/train.log" | tail -n 60 > "$RUN/gate-lines.txt"
for W in "$RLK_W" "$FORK_W"; do echo "after $(basename "$W"): $(git -C "$W" status --porcelain --untracked-files=no | wc -l)" >> "$RUN/train_rc.txt"; done
exit $rc
