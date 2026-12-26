#!/usr/bin/env bash
# The gate, then everything that can be checked without a training run: protocol, graders, data,
# versions, pins, pilot a's runs captured again, and B2's preflight against pilot a's B0.
# Exit 3 = the gate says no (the reason is printed). It can be repeated.
# usage (login shell, after `t19b.sh build`): bash t19b_prepare.sh JOB   -> one step on node-a
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t19b_env.sh"
P=$T19B_OUT/prepare
if [ "${1:-}" != "--inner" ]; then
  t19s_as_step "${1:?job id}" t19b_prepare "$D/t19b_prepare.sh" "$P/prepare.log"
  rc=$?; tail -n 30 "$P/prepare.log"; exit $rc
fi

fail() { echo "PREPARE STOP: $1"; exit "${2:-1}"; }
problem=$(t19b_gate_problem); [ -z "$problem" ] || fail "GATE: $problem" 3
for r in "$T19B_B0_RUN" "$T19B_B1_RUN"; do
  [ -f "$r/run_record.json" ] && [ -f "$r/launch/stats.jsonl" ] && [ -d "$r/eval" ] || fail "no complete run at $r"
done
tail -1 "$T19B_OUT/build/build-check.txt" 2>/dev/null | grep -q "BUILD OK" || fail "run t19b.sh build first"
t19s_bundle_env
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1 HF_HUB_OFFLINE=1
cd "$P" || fail "cd"
python -m rl_engine.integrations.orchestrators.areal.experiments.protocol "$T19B_PROTOCOL" || fail "protocol invalid"
python -c "
import sys
from $T19B_PKG.eval_heldout import check_graders
from $T19B_PKG.protocol_view import load_view
check_graders(load_view(sys.argv[1])); print('graders: OK')
" "$T19B_PROTOCOL" || fail "the grader or math-verify version is not the protocol's"
if [ ! -f "$T19B_OUT/pins.json" ]; then
  python -m "$T19B_PKG.revisions" snapshot --areal-root "$T19B_AREAL" --model "$T17_MODEL" \
    --out "$T19B_OUT/pins-snapshot.json" --pins-out "$T19B_OUT/pins.json" > /dev/null || fail "revisions snapshot failed"
fi
python "$SMOKE/t19s_versions.py" || fail "data, versions or AReaL commit are not the expected ones"
python "$D/t19b_reference.py" "$T19B_OUT/reference" "$T19B_TREE" "$T19B_B0_RUN" "$T19B_B1_RUN" \
  || fail "pilot a's runs do not come out the same when captured again"
t19b_launch "$P/dry" --preflight-only > "$P/dry.log" 2>&1; rc=$?
grep '^\[pilot_a\]' "$P/dry.log"
[ $rc = 0 ] || { tail -n 15 "$P/dry.log"; fail "B2 would not start"; }
grep -q "AReaL config OK" "$P/dry.log" || fail "AReaL's parser did not check the configuration"
python "$D/t19b_check.py" --preset "$P/dry/$T19B_ID/preflight/$T19B_ID" || fail "not the pinned preset"
echo "PREPARE OK"
