#!/bin/bash
# Strict arm of the native Miles H100 stage h3_smoke.sh (handoff/h100-miles-inkling2-20261126): the native script itself,
# run with the native launch layer, plus only the RL_KERNEL_INKLING2_* environment (strict_stage.sh). Not part of
# the E3 run (see README, section E).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/strict_stage.sh"
exec bash "$THIS/scripts/h3_smoke.sh" "$@"
