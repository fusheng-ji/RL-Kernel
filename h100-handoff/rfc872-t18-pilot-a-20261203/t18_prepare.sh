#!/usr/bin/env bash
# Login node, no GPU, after t17_prepare.sh and t18_build.sh: protocol, data, graders and pins of the
# t18 tree, checked against task 17's. B1 uses task 17's data directory and smoke protocol as they are.
# usage: bash t18_prepare.sh
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t18_env.sh"
mkdir -p "$T18_OUT"
fail() { log "PREPARE STOP: $*"; exit 1; }
[ -f "$T18_TREE/RLK_TREE_ID" ] || fail "run t18_build.sh first"
[ -z "$(git -C "$T18_TREE" status --porcelain --untracked-files=no)" ] || fail "t18 tree has local changes"
for f in "$T17_OUT/pins.json" "$T17_DATA/manifest.json" "$T17_OUT/smoke_protocol.yaml"; do
  [ -f "$f" ] || fail "task 17 is not prepared ($f missing): run t17_prepare.sh first"
done
PROTOCOL=${T17_PROTOCOL:-$T17_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml}
T18_PROTOCOL_FILE=$T18_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml
cmp -s "$PROTOCOL" "$T18_PROTOCOL_FILE" || [ -n "${T17_PROTOCOL:-}" ] || fail "protocol_v0.yaml differs between the t17 and t18 trees"
t18_bundle_env
python -m rl_engine.integrations.orchestrators.areal.experiments.protocol "$PROTOCOL" || fail "protocol invalid"
python - "$T17_DATA/manifest.json" "$T17_PKG_DIR/expected_data.json" <<'PY' || fail "data checksums differ from expected_data.json"
import json, sys
files = json.load(open(sys.argv[1]))["files"]
expected = json.load(open(sys.argv[2]))["files"]
bad = [k for k, v in expected.items() if files.get(k, {}).get("sha256") != v["sha256"] or files[k]["rows"] != v["rows"]]
print("data checksums (task 17 data):", "OK" if not bad else f"DIFFER {bad}")
sys.exit(1 if bad else 0)
PY
python -c "
import sys
from $T17_PKG.eval_heldout import check_graders
from $T17_PKG.protocol_view import load_view
check_graders(load_view(sys.argv[1])); print('graders: OK (math-verify pinned version installed)')
" "$PROTOCOL" || fail "held-out grader or math-verify version does not match the protocol"
if [ ! -f "$T18_OUT/pins.json" ]; then
  python -m "$T17_PKG.revisions" snapshot --areal-root "$T17_AREAL_ROOT" --model "$T17_MODEL" \
    --out "$T18_OUT/pins-snapshot.json" --pins-out "$T18_OUT/pins.json" > /dev/null || fail "revisions snapshot failed"
fi
# B1's pins must be task 17's except the RL-Kernel tree identity (t18 = t17 + added files, same _C).
python - "$T17_OUT/pins.json" "$T18_OUT/pins.json" "${T18_ALLOWED_REVISION_KEYS[@]}" <<'PY' | tee "$T18_OUT/pins-vs-t17.txt" || fail "pins differ from task 17's beyond the tree identity"
import json, sys
from rl_engine.integrations.orchestrators.areal.experiments.outcome.matching import flatten
t17, t18 = (flatten(json.load(open(p))) for p in sys.argv[1:3]); allowed = sys.argv[3:]
under = lambda k: any(k == a or k.startswith(a + ".") for a in allowed)
diff = sorted(k for k in set(t17) | set(t18) if t17.get(k) != t18.get(k))
bad = [k for k in diff if not under(k)]
print("pins vs t17: allowed differences", [k for k in diff if under(k)])
print("pins vs t17:", "OK (same AReaL, engines, model, _C)" if not bad else f"DIFFER {[(k, t17.get(k), t18.get(k)) for k in bad]}")
sys.exit(1 if bad else 0)
PY
log "t18_prepare OK"
