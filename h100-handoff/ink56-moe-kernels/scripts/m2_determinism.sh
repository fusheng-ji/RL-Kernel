#!/bin/bash
# M2 (1 GPU): fixed-input fingerprints in two separate processes, plus the tile probe.
STAGE=M2
source "$(dirname "$0")/common.sh"
check_code > "$OUT/code_check.txt"; grep -q CODE_OK "$OUT/code_check.txt" || { cat "$OUT/code_check.txt"; finish stopped; exit 93; }
REF="$THIS_DIR/reference/b200-hashes.json"
for i in 1 2; do
  "$PY" "$THIS_DIR/scripts/determinism_hashes.py" "$OUT/hashes_run$i.json" --reference "$REF" > "$OUT/hashes_run$i.log" 2>&1
  echo "run$i rc=$?"; tail -1 "$OUT/hashes_run$i.log"
done
if cmp -s "$OUT/hashes_run1.json" "$OUT/hashes_run2.json"; then echo RUNS_IDENTICAL; else echo RUNS_DIFFER; diff "$OUT/hashes_run1.json" "$OUT/hashes_run2.json" | head -20; fi | tee "$OUT/runs_compare.txt"
# Reuse path (torch._grouped_mm for the BF16 expert GEMMs): every hash must
# equal the H100 r1 run, which used the Triton kernels for every GEMM.
"$PY" - "$OUT/hashes_run1.json" "$THIS_DIR/reference/h100-r1-hashes.json" <<'PY' | tee "$OUT/h100_r1_compare.txt"
import json, sys
new, old = (json.load(open(p))["hashes"] for p in sys.argv[1:3])
diff = sorted(k for k in old if new.get(k) != old[k])
print("SAME_AS_H100_R1" if not diff and set(new) == set(old) else "DIFFERS_FROM_H100_R1 " + " ".join(diff))
PY
"$PY" "$THIS_DIR/scripts/tile_probe.py" "$OUT/tile_probe.jsonl" > "$OUT/tile_probe.log" 2>&1; echo "tile_probe rc=$?"
finish
