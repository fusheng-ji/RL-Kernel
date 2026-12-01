#!/usr/bin/env bash
# Login node, no GPU, after t17_build.sh: data with checksums, model check, smoke protocol, pins.
# usage: bash t17_prepare.sh
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t17_env.sh"
fail() { log "PREPARE STOP: $*"; exit 1; }
[ -f "$T17_TREE/RLK_TREE_ID" ] || fail "run t17_build.sh first"
[ -z "$(git -C "$T17_TREE" status --porcelain --untracked-files=no)" ] || fail "t17 tree has local changes"
t17_bundle_env
PROTOCOL=${T17_PROTOCOL:-$T17_TREE/configs/integrations/orchestrators/areal/protocol_v0.yaml}
python -m rl_engine.integrations.orchestrators.areal.experiments.protocol "$PROTOCOL" || fail "protocol invalid"
if [ ! -f "$T17_DATA/manifest.json" ]; then
  # Downloads the four public sources unless they are already in $T17_DATA/raw/ (README step 0).
  python -m "$T17_PKG.prepare_data" --out "$T17_DATA" --protocol "$PROTOCOL" --download || fail "prepare_data failed"
fi
python - "$T17_DATA/manifest.json" "$D/expected_data.json" <<'PY' || fail "data checksums differ from expected_data.json"
import json, sys
files = json.load(open(sys.argv[1]))["files"]
expected = json.load(open(sys.argv[2]))["files"]
bad = [k for k, v in expected.items() if files.get(k, {}).get("sha256") != v["sha256"] or files[k]["rows"] != v["rows"]]
print("data checksums:", "OK" if not bad else f"DIFFER {bad}")
sys.exit(1 if bad else 0)
PY
python - "$T17_MODEL/config.json" <<'PY' || fail "T17_MODEL is not a Qwen3-8B checkpoint"
import json, sys
c = json.load(open(sys.argv[1]))
ok = c.get("architectures") == ["Qwen3ForCausalLM"] and c.get("vocab_size") == 151936 and c.get("num_hidden_layers") == 36
print("model:", c.get("architectures"), c.get("vocab_size"), c.get("num_hidden_layers"), "OK" if ok else "UNEXPECTED")
sys.exit(0 if ok else 1)
PY
# The held-out grader must be the protocol's, with math-verify at the pinned version (AReaL pins it).
python -c "
import sys
from $T17_PKG.eval_heldout import check_graders
from $T17_PKG.protocol_view import load_view
check_graders(load_view(sys.argv[1])); print('graders: OK (math-verify pinned version installed)')
" "$PROTOCOL" || fail "held-out grader or math-verify version does not match the protocol"
python "$D/make_smoke_protocol.py" "$PROTOCOL" "$T17_OUT/smoke_protocol.yaml" || fail "smoke protocol"
if [ ! -f "$T17_OUT/pins.json" ]; then
  python -m "$T17_PKG.revisions" snapshot --areal-root "$T17_AREAL_ROOT" --model "$T17_MODEL" \
    --out "$T17_OUT/pins-snapshot.json" --pins-out "$T17_OUT/pins.json" > /dev/null || fail "revisions snapshot failed"
fi
python - "$T17_OUT/pins.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
print("pins: AReaL", (p.get("areal") or {}).get("commit"), "dirty", (p.get("areal") or {}).get("dirty"),
      "| RL-Kernel", p["rl_kernel"]["git"]["commit"], p["rl_kernel"]["tree_id"],
      "| model config", (p.get("model") or {}).get("config_sha256_16"),
      "| " + ", ".join(f"{k} {v}" for k, v in p["packages"].items() if v))
PY
log "t17_prepare OK"
