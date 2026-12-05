# Sourced inside the container before one Miles launch. Sets only RL_KERNEL_INKLING2_* and PYTHONPATH; the recipe
# file and its arguments do not change.
# usage: source ws2_env.sh <native|strict> <det:on|off> <digest dir> [weight-sync: off|enforce|record]
# optional (outer env): WS2_COLLECTIVE (auto|ipc|all_to_all), WS2_PIECES (dispatch,reduce_scatter,shared_grad),
#   WS2_VISIT_ORDER (backward|forward), WS2_ARITH (strict arithmetic contract, e.g. v2),
#   READBACK (strict per-forward readback dir).
export PYTHONPATH=$RLK/rl_engine/integrations/orchestrators/miles/titan_bootstrap:$RLK${PYTHONPATH:+:$PYTHONPATH}
unset $(env | grep -oE "^RL_KERNEL_INKLING2_[A-Z_]+") 2>/dev/null
[ "$1" = strict ] && export RL_KERNEL_INKLING2_STRICT=1
[ -n "${WS2_ARITH:-}" ] && export RL_KERNEL_INKLING2_ARITH=$WS2_ARITH
if [ "$2" = on ]; then
  export RL_KERNEL_INKLING2_DETERMINISTIC=1
  [ -n "${WS2_COLLECTIVE:-}" ] && export RL_KERNEL_INKLING2_DETERMINISTIC_COLLECTIVE=$WS2_COLLECTIVE
  [ -n "${WS2_PIECES:-}" ] && export RL_KERNEL_INKLING2_DETERMINISTIC_PIECES=$WS2_PIECES
  [ -n "${WS2_VISIT_ORDER:-}" ] && export RL_KERNEL_INKLING2_VISIT_ORDER=$WS2_VISIT_ORDER
fi
export RL_KERNEL_INKLING2_STEP_DIGEST_DIR=$3
if [ -n "${4:-}" ] && [ "$4" != off ]; then
  export RL_KERNEL_INKLING2_WEIGHT_SYNC_CHECK=$4 RL_KERNEL_INKLING2_WEIGHT_SYNC_DIR=$3
fi
[ -n "${READBACK:-}" ] && export RL_KERNEL_INKLING2_READBACK_DIR=$READBACK
true
