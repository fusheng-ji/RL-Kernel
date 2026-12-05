#!/bin/bash
# M2p (1 GPU, ~5 min): M2's parity row again, on the bound16 dump of an earlier M2 run, with this revision's
# miles_strict_parity (its backends follow ARITH). The first revision's parity pinned the reference attention and MoE
# backends whatever ARITH said, so under v2 it compared the trainer with another contract (H100 12-05, m2_ep8-r1).
# Nothing else of that run is redone: its other gates stand as recorded.
# Reads SRC (the earlier M2 run directory; only bound16/dump/{rollout_data,policy_loss_debug} are read) and takes
# ARITH from SRC/arith.txt when the run wrote one, else from the environment, else v2 (m2_ep8-r1 ran v2 and wrote none).
# Writes $RUN/parity_bound16.json, parity.log, source.txt and parity_gate.txt (last line: "m2p_ok True|False").
set -x
: "${SRC:?SRC=<earlier M2 run dir>}"
if [ -f "$SRC/arith.txt" ]; then ARITH=$(sed -n 's/^ARITH=//p' "$SRC/arith.txt"); fi
export ARITH=${ARITH:-v2}
{
  echo "src $(basename "$SRC") arith $ARITH"
  sha256sum "$SRC"/bound16/dump/rollout_data/*.pt "$SRC"/bound16/dump/policy_loss_debug/*.pt | sed "s|$SRC/||"
} > "$RUN/source.txt"
( source $THIS/scripts/strict_env.sh strict; cd /root/miles
  python3 -m rl_engine.validation.models.inkling2.miles_strict_parity --dump "$SRC/bound16/dump" \
    --checkpoint $WORK/models/Inkling-2-Mini-bf16 --samples 16 --pack 1 --out $RUN/parity_bound16.json > $RUN/parity.log 2>&1
  echo "parity rc=$?" )
python3 - "$RUN/parity_bound16.json" "$ARITH" <<'PY' | tee "$RUN/parity_gate.txt"
import json, os, sys
path, arith = sys.argv[1], sys.argv[2]
par = json.load(open(path)) if os.path.exists(path) else {}
total, contract = par.get("total") or {}, par.get("contract") or {}
evidence = par.get("strict_evidence") or {}
gates = {
    "parity_bitwise": total.get("tokens", 0) > 0 and total.get("bit_mismatches") == 0,
    "contract_ok": contract.get("arith") == arith and not contract.get("overrides")
    and par.get("attention_backend") is None and par.get("moe_backend") is None,
    "evidence_ok": evidence.get("complete") is True and evidence.get("fallback_free") is True
    and evidence.get("logical_visits") == 48,
}
print("total", json.dumps(total))
print("contract", json.dumps(contract))
for k, v in gates.items():
    print(k, v)
print("m2p_ok", all(gates.values()))
PY
