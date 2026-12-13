#!/bin/bash
# RFC #1103 snapshot export on one GPU: three arms, about 5 minutes. See README.md.
#   RLK   checkout whose rl_engine/ tree is the pinned one (README)    PY    python with torch + triton (3.8.0)
#   OUT   empty results folder                                          PY2   optional second python (other Triton version)
set -u
: "${RLK:?checkout (README)}" "${PY:?python with torch and triton}" "${OUT:?empty results folder}"
THIS_DIR=$(cd "$(dirname "$0")" && pwd)
PIN_TREE=$(cat "$THIS_DIR/pinned-rl_engine-tree.txt")
[ "$(git -C "$RLK" rev-parse HEAD:rl_engine)" = "$PIN_TREE" ] \
  && [ -z "$(git -C "$RLK" status --porcelain --untracked-files=no -- rl_engine)" ] \
  || { echo "RLK/rl_engine must be the pinned clean tree $PIN_TREE"; exit 1; }
mkdir -p "$OUT"; [ -z "$(ls -A "$OUT")" ] || { echo "OUT must be empty"; exit 1; }
export PYTHONPATH=$RLK
cd "$THIS_DIR"
{ echo "tree $PIN_TREE"; "$PY" -c "import torch,triton;print('torch',torch.__version__,'triton',triton.__version__)"; nvidia-smi -L | sed 's/ (UUID.*//'; } > "$OUT/env.txt" 2>&1
# system ptxas: first CUDA toolkit ptxas on the node that is not Triton's bundled one (empty = arm skipped)
SYS=$(ls /usr/local/cuda*/bin/ptxas 2>/dev/null | tail -1); [ -z "$SYS" ] && SYS=$(command -v ptxas || true)
echo "system_ptxas=${SYS:-none}" >> "$OUT/env.txt"
arm() {  # name python backend [extra args]
  name=$1; py=$2; backend=$3; shift 3
  export TRITON_CACHE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/rfc1103.$name.XXXXXX")   # node-local, one per arm
  "$py" snapshot.py export --backend "$backend" --device cuda --out "$OUT/$name.json" "$@" > "$OUT/$name.log" 2>&1
  echo "$name exit $?" >> "$OUT/arms.txt"
}
arm gpu_triton_bundled "$PY" triton
arm gpu_torchref       "$PY" torch_ref
[ -n "$SYS" ] && arm gpu_triton_sysptxas "$PY" triton --ptxas "$SYS"
[ -n "${PY2:-}" ] && arm gpu_triton_py2 "$PY2" triton
{ "$PY" snapshot.py compare "$OUT/gpu_triton_bundled.json" "$OUT/gpu_triton_sysptxas.json"
  [ -n "${PY2:-}" ] && "$PY" snapshot.py compare "$OUT/gpu_triton_bundled.json" "$OUT/gpu_triton_py2.json"
  [ -f "$THIS_DIR/reference/b200/triton_bundled.json" ] && "$PY" snapshot.py compare "$OUT/gpu_triton_bundled.json" "$THIS_DIR/reference/b200/triton_bundled.json"; } > "$OUT/compare.txt" 2>&1
cat "$OUT/arms.txt"; cat "$OUT/compare.txt"
