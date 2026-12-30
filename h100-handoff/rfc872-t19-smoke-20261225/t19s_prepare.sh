#!/usr/bin/env bash
# Data, versions, pins, and a dry run of the three arms (AReaL's own parser, matched controls), so a
# configuration problem shows before any GPU time.
# usage (login shell, after t19s_build.sh): bash t19s_prepare.sh JOB   -> one step on node-a
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t19s_env.sh"
if [ "${1:-}" != "--inner" ]; then
  t19s_as_step "${1:?job id}" t19s_prepare "$D/t19s_prepare.sh" "$T19S_OUT/prepare/prepare.log"
  rc=$?; tail -n 25 "$T19S_OUT/prepare/prepare.log"; exit $rc
fi

P=$T19S_OUT/prepare
fail() { echo "PREPARE STOP: $*"; exit 1; }
tail -1 "$T19S_OUT/build/build-check.txt" 2>/dev/null | grep -q "BUILD OK" || fail "run t19s_build.sh first"
t19s_bundle_env
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1 HF_HUB_OFFLINE=1
cd "$P" || fail "cd"
python -m rl_engine.integrations.orchestrators.areal.experiments.protocol \
  "$T19S_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml" || fail "protocol invalid"
python -m "$T19S_PKG.revisions" snapshot --areal-root "$T19S_AREAL" --model "$T17_MODEL" \
  --out "$T19S_OUT/pins-snapshot.json" --pins-out "$T19S_OUT/pins.json" > /dev/null || fail "revisions snapshot failed"
python "$D/t19s_versions.py" || fail "data, versions or AReaL commit are not the expected ones"
case " $T19S_ARMS " in *" B1 "*|*" B2 "*)
  # Without the compiled op the switch does nothing, and says nothing.
  RL_KERNEL_DET_GEMM_LT_CACHE=1 python -c 'import sys
from rl_engine import _C
from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_lt_cache_enabled as enabled
sys.exit(not (enabled() and hasattr(_C, "det_gemm_cublaslt_cache_set_limit")))' \
    || fail "rl_engine._C has no cached cuBLASLt GEMM with a plan limit" ;;
esac
rm -rf "$P/dry"; mkdir -p "$P/dry"   # this script's own dry runs
for arm in $T19S_ARMS; do
  t19s_arm_args "$arm"
  python -m "$T19S_PKG.run_arm" "${T19S_ARGS[@]}" --run-id "$arm" --out "$P/dry" --dry-run \
    > "$P/dry-$arm.log" 2>&1 || { tail -n 15 "$P/dry-$arm.log"; fail "dry run of $arm"; }
  grep "AReaL config OK" "$P/dry-$arm.log" >/dev/null || fail "AReaL's parser did not check $arm"
  [ "$arm" = B0 ] || python "$D/t19s_match.py" "$P/dry/B0" "$P/dry/$arm" || fail "$arm is not matched to B0"
done
echo "PREPARE OK"
