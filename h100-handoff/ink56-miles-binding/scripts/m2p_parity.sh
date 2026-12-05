#!/bin/bash
# M2p (1 GPU, ~5 min): M2's parity row again, on the bound16 dump of an earlier M2 run. The first revision's
# miles_strict_parity pinned the reference attention and MoE backends by default whatever ARITH said, so under v2 it
# compared the trainer with another contract (H100 12-05, m2_ep8-r1). Nothing else of that run is redone.
# The recompute must use the code that trained: RLK is the checkout the earlier run used (for m2_ep8-r1 the first
# revision, rl_engine tree EXPECT_RLK_TREE), not this revision (its v2 arithmetic is newer). Only the backends are
# named explicitly, the ones ARITH selects (v1: reference; v2, v3: triton), which every revision's parity accepts and
# none records as an override.
# Reads SRC (the earlier M2 run directory; only bound16/dump/{rollout_data,policy_loss_debug} are read), ARITH (from
# SRC/arith.txt when the run wrote one, else the environment, else v2) and EXPECT_RLK_TREE (optional).
# Writes $RUN/parity_bound16.json, parity.log, source.txt and parity_gate.txt (last line: "m2p_ok True|False").
set -x
: "${SRC:?SRC=<earlier M2 run dir>}"
if [ -f "$SRC/arith.txt" ]; then ARITH=$(sed -n 's/^ARITH=//p' "$SRC/arith.txt"); fi
export ARITH=${ARITH:-v2}
case $ARITH in v1) B=reference ;; v2|v3) B=triton ;; *) echo "unknown ARITH=$ARITH"; exit 2 ;; esac
G="git -c safe.directory=$RLK -C $RLK"
{
  echo "src $(basename "$SRC") arith $ARITH backends $B"
  echo "rlk $($G rev-parse HEAD 2>/dev/null)"
  echo "rlk_status [$($G status --porcelain -uno 2>/dev/null | tr '\n' ' ')]"
  echo "rlk_rl_engine_tree $($G rev-parse HEAD:rl_engine 2>/dev/null)"
  echo "rlk_rl_engine_tree_expected ${EXPECT_RLK_TREE:-}"
  sha256sum "$SRC"/bound16/dump/rollout_data/*.pt "$SRC"/bound16/dump/policy_loss_debug/*.pt | sed "s|$SRC/||"
} > "$RUN/source.txt"
( source $THIS/scripts/strict_env.sh strict; cd /root/miles
  python3 -m rl_engine.validation.models.inkling2.miles_strict_parity --dump "$SRC/bound16/dump" \
    --checkpoint $WORK/models/Inkling-2-Mini-bf16 --samples 16 --pack 1 --attention-backend $B --moe-backend $B \
    --out $RUN/parity_bound16.json > $RUN/parity.log 2>&1
  echo "parity rc=$?" )
python3 - "$RUN/parity_bound16.json" "$ARITH" "$B" "$RUN/source.txt" <<'PY' | tee "$RUN/parity_gate.txt"
import json, os, sys
path, arith, backend, source = sys.argv[1:5]
par = json.load(open(path)) if os.path.exists(path) else {}
total, evidence = par.get("total") or {}, par.get("strict_evidence") or {}
contract = par.get("contract")  # reports of the first revision have none
lines = dict(line.rstrip("\n").split(" ", 1) for line in open(source) if line[:4] in ("rlk_", "rlk "))
expected_tree = lines.get("rlk_rl_engine_tree_expected", "").strip()
gates = {
    "parity_bitwise": total.get("tokens", 0) > 0 and total.get("bit_mismatches") == 0,
    "contract_ok": par.get("attention_backend") == backend and par.get("moe_backend") == backend
    and (contract is None or (contract.get("arith") == arith and not contract.get("overrides"))),
    "evidence_ok": evidence.get("complete") is True and evidence.get("fallback_free") is True
    and evidence.get("logical_visits") == 48,
    "code_ok": lines.get("rlk_status", "").strip() == "[]"
    and (not expected_tree or lines.get("rlk_rl_engine_tree", "").strip() == expected_tree),
}
print("total", json.dumps(total))
print("contract", json.dumps(contract), "backends", par.get("attention_backend"), par.get("moe_backend"))
for k, v in gates.items():
    print(k, v)
print("m2p_ok", all(gates.values()))
PY
