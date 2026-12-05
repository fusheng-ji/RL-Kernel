#!/bin/bash
# INK-56 ops kernels on one H100. Usage (from any directory):
#   W=<W> PY=<PY> WORK=<WORK> TAG=<TAG> bash <THIS_DIR>/scripts/run_ops.sh K0 K1 K2 K3 K4 K5 K6
# W    : detached worktree at the code commit below (clean)
# PY   : python inside the Miles image (torch 2.14.1+cu130, Triton 3.8.0); see run_image_1gpu.sbatch
# WORK : scratch directory; outputs go to $WORK/ink56-ops-$TAG/<stage>/
# TAG  : new value for every rerun
# Exactly one GPU must be visible: CUDA_VISIBLE_DEVICES=<one index> (pin it inside a multi-GPU step;
# a 1-GPU job gets it from Slurm). Indices follow nvidia-smi (CUDA_DEVICE_ORDER=PCI_BUS_ID).
set -uo pipefail
EXPECTED_HEAD=b9af22851596e945dd8ffbf6034a14f98d430e34
EXPECTED_CAP=${EXPECTED_CAP:-9.0}
EXPECTED_TORCH=${EXPECTED_TORCH:-2.14.1+cu130}
EXPECTED_TRITON=${EXPECTED_TRITON:-3.8.0}
V1_COMMIT=3e65c4ccc82f2412d3964c9f20857eb531d37ddc  # kernels before INK-56 O3 (K5 baseline)
EXPECTED_TREE=5eef3af38da36f1912780c8dec1ca3dd8f670ac7
THIS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${W:?set W}" "${PY:?set PY}" "${WORK:?set WORK}" "${TAG:?set TAG}"
ROOT=$WORK/ink56-ops-$TAG
mkdir -p "$ROOT" "$WORK/tmp-ink56-ops-$TAG"
export PYTHONPATH=$W OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRITON_CACHE_DIR=$WORK/triton-cache-ink56-ops-$TAG TMPDIR=$WORK/tmp-ink56-ops-$TAG
cd "$W" || exit 2

head=$(git rev-parse HEAD) tree=$(git rev-parse 'HEAD^{tree}')
if [ "$head" != "$EXPECTED_HEAD" ] || [ "$tree" != "$EXPECTED_TREE" ]; then
  echo "wrong code commit: HEAD $head tree $tree (expected $EXPECTED_HEAD / $EXPECTED_TREE)"; exit 2
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "worktree is not clean"; git status --porcelain --untracked-files=no; exit 2
fi

gpu_idle() {  # the pinned GPU must be idle: under 1 GiB used and no compute process on it
  local sel="${CUDA_VISIBLE_DEVICES:-0}" used procs
  case "$sel" in "" | *,*) echo "need CUDA_VISIBLE_DEVICES=<one index>, got '$sel'"; return 1 ;; esac
  used=$(nvidia-smi -i "$sel" --query-gpu=memory.used --format=csv,noheader,nounits 2>&1) \
    || { echo "nvidia-smi -i $sel failed: $used"; return 1; }
  procs=$(nvidia-smi -i "$sel" --query-compute-apps=pid --format=csv,noheader | grep -c .)
  echo "gpu $sel memory.used_mib=$used compute_procs=$procs"
  [ "$used" -lt 1024 ] && [ "$procs" -eq 0 ]
}

TESTS="tests/models/inkling2/test_strict_triton_ops.py tests/models/inkling2/test_attn_res_mix.py
tests/models/inkling2/test_loop_message_gates.py tests/models/inkling2/test_sink_gate.py
tests/models/inkling2/test_relative_bias.py tests/models/inkling2/test_log_scaling.py
tests/models/inkling2/test_norm_clip.py tests/models/inkling2/test_expert_merge.py"

stage_K0() {  # environment (Miles image versions) and capability check
  "$PY" - > "$D/env.txt" 2>&1 <<'EOF'
import sys, torch, triton
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("triton", triton.__version__)
print("cuda_visible_devices", __import__("os").environ.get("CUDA_VISIBLE_DEVICES"))
print("visible_gpus", torch.cuda.device_count())
print("device", torch.cuda.get_device_name(0))
print("capability", ".".join(map(str, torch.cuda.get_device_capability(0))))
import rl_engine.backends.shared.triton.inkling2 as k
print("kernels_import_ok", k.__name__)
EOF
  nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.total,driver_version,compute_cap \
    --format=csv > "$D/gpu.txt" 2>&1
  echo "code_head $head" >> "$D/env.txt"; echo "code_tree $tree" >> "$D/env.txt"
  if grep -q "^capability $EXPECTED_CAP\$" "$D/env.txt" && grep -q '^visible_gpus 1$' "$D/env.txt" \
     && grep -q "^torch $EXPECTED_TORCH " "$D/env.txt" && grep -q "^triton $EXPECTED_TRITON\$" "$D/env.txt" \
     && grep -q '^kernels_import_ok' "$D/env.txt"; then echo PASS; else echo FAIL; fi
}

stage_K1() {  # tests, three times
  local ok=1
  for i in 1 2 3; do
    # shellcheck disable=SC2086
    "$PY" -m pytest -q -p no:cacheprovider -rfEs $TESTS > "$D/pytest-$i.txt" 2>&1
    echo "run $i rc=$? $(tail -1 "$D/pytest-$i.txt")" >> "$D/runs.txt"
    tail -1 "$D/pytest-$i.txt" | grep -qE '^180 passed in' || ok=0
  done
  [ $ok = 1 ] && echo PASS || echo FAIL
}

stage_K2() {  # CUDA graph capture of forward + backward
  "$PY" "$THIS/scripts/graph_capture.py" --out "$D/graph.json" > "$D/graph.log" 2>&1
  echo "rc=$?" >> "$D/graph.log"
  grep -q 'graph capture fwd+bwd: 12/12 ' "$D/graph.log" && echo PASS || echo FAIL
}

stage_K3() {  # determinism across processes, reference parity, row invariance
  "$PY" "$THIS/scripts/op_hashes.py" --out "$D/hashes-a.json" > "$D/hashes-a.log" 2>&1; echo "rc=$?" >> "$D/hashes-a.log"
  "$PY" "$THIS/scripts/op_hashes.py" --out "$D/hashes-b.json" > "$D/hashes-b.log" 2>&1; echo "rc=$?" >> "$D/hashes-b.log"
  "$PY" - "$THIS/reference/b200-op-hashes.json" "$D" > "$D/compare.txt" 2>&1 <<'EOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[2]}/{n}")) for n in ("hashes-a.json", "hashes-b.json"))
same = a["rows"] == b["rows"] and a["row_invariance_333_in_4096"] == b["row_invariance_333_in_4096"]
print("two_processes_identical", same)
bad = [f"{r['op']} T={r['tokens']}" for r in a["rows"] if r["bitwise_expected"] and not r["fwd_equals_reference"]]
print("bitwise_expected_rows", sum(r["bitwise_expected"] for r in a["rows"]), "not_equal", bad)
inv = a["row_invariance_333_in_4096"]
print("row_invariance", sum(inv.values()), "of", len(inv), [k for k, v in inv.items() if not v])
try:  # informational only: bits may differ between B200 and H100
    b2 = {(r["op"], r["tokens"]): r for r in json.load(open(sys.argv[1]))["rows"]}
    get = lambda r: b2.get((r["op"], r["tokens"]), {})
    fwd = sum(get(r).get("fwd_sha256") == r["fwd_sha256"] for r in a["rows"])
    grd = sum(get(r).get("grad_sha256") == r["grad_sha256"] for r in a["rows"])
    print("informational_same_bits_as_b200 fwd", fwd, "grad", grd, "of", len(a["rows"]))
except Exception as exc:
    print("informational_b200_compare_error", type(exc).__name__, exc)
print("VERDICT", "PASS" if same and not bad and all(inv.values()) else "FAIL")
EOF
  grep -q '^VERDICT PASS' "$D/compare.txt" && echo PASS || echo FAIL
}

stage_K4() {  # timings, reference vs strict (no pass gate)
  "$PY" "$THIS/scripts/run_bench.py" --tokens 1 64 4096 16384 --out "$D/bench.json" --md "$D/bench.md" \
    > "$D/bench.log" 2>&1
  local rc=$?
  echo "rc=$rc" >> "$D/bench.log"
  [ $rc = 0 ] && echo PASS || echo FAIL
}

stage_K5() {  # INK-56 O3 before/after (v1 kernels of 3e65c4ccc vs current), no pass gate
  mkdir -p "$D/v1mods"
  local f
  for f in attn_res message_gates; do
    git -C "$W" show "$V1_COMMIT:rl_engine/backends/shared/triton/inkling2/$f.py" \
      | sed 's/^from \._common import/from rl_engine.backends.shared.triton.inkling2._common import/' \
      > "$D/v1mods/v1_$f.py"
  done
  "$PY" "$THIS/scripts/bench_o3.py" "$D/v1mods" 1,64,4096,16384 "$D/o3.json" > "$D/o3.log" 2>&1
  local rc=$?
  echo "rc=$rc" >> "$D/o3.log"
  rm -rf "$D/v1mods"
  [ $rc = 0 ] && echo PASS || echo FAIL
}

stage_K6() {  # same bits under Triton's bundled ptxas and the image's CUDA ptxas
  "$PY" - > "$D/ptxas.txt" 2>&1 <<'EOF'
import subprocess, torch
from triton.backends.nvidia.compiler import get_ptxas
major, minor = torch.cuda.get_device_capability()
for name, path in (("bundled", get_ptxas(major * 10 + minor).path), ("alt", "/usr/local/cuda/bin/ptxas")):
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True).stdout
        print(name, out.strip().splitlines()[-1])
    except OSError as exc:
        print(name, "missing", type(exc).__name__)
EOF
  "$PY" -m pytest -q -p no:cacheprovider -rfEs tests/models/inkling2/test_strict_triton_ptxas.py \
    > "$D/pytest.txt" 2>&1
  echo "rc=$?" >> "$D/pytest.txt"
  grep -qE '^1 passed in' "$D/pytest.txt" && echo PASS || echo FAIL
}

for s in "$@"; do
  case $s in K0|K1|K2|K3|K4|K5|K6) ;; *) echo "unknown stage $s"; exit 2 ;; esac
  D=$ROOT/$s
  if [ -e "$D" ]; then echo "$D exists: use a new TAG"; exit 2; fi
  mkdir -p "$D"
  if ! gpu_idle > "$D/gpu_idle.txt" 2>&1; then
    echo "$s FAIL gpu-not-idle 0s ($(tail -1 "$D/gpu_idle.txt"))" | tee -a "$ROOT/verdicts.txt"
    continue
  fi
  t0=$(date +%s)
  v=$("stage_$s")
  echo "$s $v $(( $(date +%s) - t0 ))s" | tee -a "$ROOT/verdicts.txt"
done

if [ -n "$(git -C "$W" status --porcelain --untracked-files=no)" ]; then
  echo "worktree changed during the run" | tee -a "$ROOT/verdicts.txt"
fi
