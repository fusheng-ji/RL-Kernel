# Sourced inside the container. Turns the RL-Kernel strict worker on for the next Miles launch, through the
# environment only (rl_engine/integrations/common/inkling2_strict_env.py). The recipe file and its arguments do not
# change. arg: strict | passthrough   (passthrough = load the RL-Kernel package but build the unchanged Miles model)
# optional: READBACK=<dir> before sourcing, for the per-forward visit/fallback readback.
export PYTHONPATH=$RLK/rl_engine/integrations/orchestrators/miles/titan_bootstrap:$RLK${PYTHONPATH:+:$PYTHONPATH}
export RL_KERNEL_INKLING2_STRICT=1 RL_KERNEL_INKLING2_TRAIN_MODE=$1 RL_KERNEL_INKLING2_ARITH=${ARITH:-v1}
[ -n "${READBACK:-}" ] && export RL_KERNEL_INKLING2_READBACK_DIR=$READBACK
true
