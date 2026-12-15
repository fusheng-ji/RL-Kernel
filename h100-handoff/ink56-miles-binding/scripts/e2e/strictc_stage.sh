# Sourced by the arm C wrappers (c1_smoke.sh, h6_strictc.sh) on node 0. Arm C = arm B (strict trainer) with the
# rollout also strict: the RL-Kernel bootstrap finds the SGLang strict package (#1088) in <RLK> and sets
# SGLANG_EXTERNAL_MODEL_PACKAGE for the Miles job when RL_KERNEL_INKLING2_STRICT=1. Decode CUDA graphs stay on
# (#1088 S5/S7: graph == eager bitwise; eager v3 is about 4x slower on H100). Refuses (exit 93) without the package.
RLK=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
[ -f "$RLK/rl_engine/integrations/engines/rollout/sglang/inkling2_strict/__init__.py" ] || {
  echo "refused: no SGLang strict package in $RLK (arm C needs it)" | tee "$RUN/refused.txt"; exit 93; }
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/strict_stage.sh"
export RL_KERNEL_INKLING2_SGLANG_DECODE_GRAPH=1
env | grep -E "^RL_KERNEL_INKLING2_SGLANG" | sort > "$RUN/sglang_env.txt"
