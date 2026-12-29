#!/usr/bin/env bash
# The gate, then everything that can be checked without a training run: protocol, graders, data,
# versions, pins, the plan with its time limits, and a dry run of every arm in every phase.
# Exit 3 = not pinned (the reason is printed). It can be repeated: a pinned plan never changes.
# usage (login shell, after `t20.sh build`): bash t20_prepare.sh JOB   -> one step on node-a
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t20_env.sh"
P=$T20_OUT/prepare
if [ "${1:-}" != "--inner" ]; then
  t19s_as_step "${1:?job id}" t20_prepare "$D/t20_prepare.sh" "$P/prepare.log"
  rc=$?; tail -n 45 "$P/prepare.log"; exit $rc
fi

fail() { echo "PREPARE STOP: $1"; exit "${2:-1}"; }
problem=$(t20_tree_problem); [ -z "$problem" ] || fail "NOT PINNED: $problem" 3
sel=()
if [ -n "$T20_PILOT_SUMMARY" ] && [ -n "$T20_ARMS" ]; then
  fail "NOT PINNED: set T20_PILOT_SUMMARY or T20_ARMS, not both" 3
elif [ -n "$T20_PILOT_SUMMARY" ]; then
  [ -f "$T20_PILOT_SUMMARY" ] || fail "NOT PINNED: no file at T20_PILOT_SUMMARY" 3
  sel+=(--pilot-summary "$T20_PILOT_SUMMARY")
elif [ -n "$T20_ARMS" ]; then
  [ -n "$T20_ARMS_REASON" ] || fail "NOT PINNED: T20_ARMS needs T20_ARMS_REASON" 3
  sel+=(--arms "$T20_ARMS" --arms-reason "$T20_ARMS_REASON")
else
  fail "NOT PINNED: no arm list (T20_PILOT_SUMMARY, or T20_ARMS with T20_ARMS_REASON)" 3
fi
if [ -n "$T20_PRESET_SELECTION" ]; then
  [ -f "$T20_PRESET_SELECTION" ] || fail "NOT PINNED: no file at T20_PRESET_SELECTION" 3
  sel+=(--preset-selection "$T20_PRESET_SELECTION")
fi
[ -z "$T20_ACCEPT_PROVISIONAL" ] || sel+=(--accept-provisional "$T20_ACCEPT_PROVISIONAL")
for f in "$T20_B0_ASYNC_RECORD" "$T20_B0_SYNC_RECORD" "$T20_TARGET_RECORD"; do
  [ -f "$f" ] || fail "missing $f"
done
for item in $T20_RATIO_RECORDS; do
  [ -f "${item#*=}" ] || fail "missing ${item#*=}"
  sel+=(--ratio-record "$item")
done

tail -1 "$T20_OUT/build/build-check.txt" 2>/dev/null | grep -q "BUILD OK" || fail "run t20.sh build first"
t19s_bundle_env
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1 HF_HUB_OFFLINE=1
cd "$P" || fail "cd"
python -m rl_engine.integrations.orchestrators.areal.experiments.protocol "$T20_PROTOCOL" || fail "protocol invalid"
python -c "
import sys
from $T20_PKG.eval_heldout import check_graders
from $T20_PKG.protocol_view import load_view
check_graders(load_view(sys.argv[1])); print('graders: OK')
" "$T20_PROTOCOL" || fail "the grader or math-verify version is not the protocol's"
if [ ! -f "$T20_OUT/pins.json" ]; then
  python -m "$T20_PKG.revisions" snapshot --areal-root "$T20_AREAL" --model "$T17_MODEL" \
    --out "$T20_OUT/pins-snapshot.json" --pins-out "$T20_OUT/pins.json" > /dev/null || fail "revisions snapshot failed"
fi
python "$SMOKE/t19s_versions.py" || fail "data, versions or AReaL commit are not the expected ones"

t20_run_args
case ",$T20_ARMS," in *,B2,*)
  if [ -z "$T20_PRESET_SELECTION" ]; then
    # Every arm runs this tree, so the preset is pinned from B2's plan in this tree.
    rm -rf "$P/preset"
    python -m "$T20_PKG.run_arm" --arm B2 --phase full_async --seed 1 "${T20_ARGS[@]}" \
      --run-id preset --out "$P/preset" --dry-run > "$P/preset.log" 2>&1 \
      || { tail -n 15 "$P/preset.log"; fail "dry run of B2's preset"; }
    T20_PRESET_SELECTION=$P/preset/preset/preset_selection.json
    sel+=(--preset-selection "$T20_PRESET_SELECTION")
  fi
  python3 -c '
import json, sys
preset = json.load(open(sys.argv[1]))["preset"] or {}
print("preset:", preset.get("name"), preset.get("version"), str(preset.get("sha256"))[:12])
sys.exit(preset.get("sha256") != sys.argv[2])' "$T20_PRESET_SELECTION" "$T20_PRESET_SHA256" \
    || fail "NOT PINNED: the preset is not the expected one ($T20_PRESET_SHA256)" 3 ;;
esac

for root in "$T20_OUT" "$T20_OUT/smoke"; do
  python -m "$T20_FC" init --root "$root" --protocol "$T20_PROTOCOL" "${sel[@]}" \
    --b0-async "$T20_B0_ASYNC_RECORD" --b0-sync "$T20_B0_SYNC_RECORD" \
    --target-record "$T20_TARGET_RECORD" > "$P/init.txt" 2>&1
  rc=$?
  [ $rc = 0 ] || { tail -n 15 "$P/init.txt"; [ $rc = 3 ] && fail "NOT PINNED (see above)" 3; fail "plan of $root"; }
done
cp "$P/init.txt" "$T20_OUT/plan-budget.txt"
python -m "$T20_FC" gate --root "$T20_OUT" --protocol "$T20_PROTOCOL" || fail "NOT PINNED (see above)" 3
python "$D/t20_dry.py" "$T20_OUT" "$P/dry" -- "${T20_ARGS[@]}" || fail "an arm would not start (see above)"
grep -E '^\||^allocations|^- allocation' "$T20_OUT/plan-budget.txt"
echo "PREPARE OK"
