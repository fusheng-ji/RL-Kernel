#!/bin/bash
# INK-56 WS1 Triton kernels on one H100. Usage (from any directory):
#   W=<W> PY=<PY> WORK=<WORK> TAG=<TAG> bash <THIS_DIR>/scripts/run_ws1.sh W0 W1 W2 W3
# W    : detached worktree at the code commit below (clean)
# PY   : python inside the Miles image (torch 2.14.1+cu130, Triton 3.8.0); see run_image_1gpu.sbatch
# WORK : scratch directory; outputs go to $WORK/ink56-ws1-$TAG/<stage>/
# TAG  : new value for every rerun
# Exactly one GPU must be visible to torch: set CUDA_VISIBLE_DEVICES=<k> (other cards of the
# step may be busy with other stages; only the pinned card is recorded).
set -uo pipefail
EXPECTED_HEAD=28741eca8015da49d0173c7731176ddfeb1313ac
EXPECTED_TREE=5b349e5edab48e6a94c75cfb777d0ed44b8cb109
EXPECTED_CAP=${EXPECTED_CAP:-9.0}
EXPECTED_TORCH=${EXPECTED_TORCH:-2.14.1+cu130}
EXPECTED_TRITON=${EXPECTED_TRITON:-3.8.0}
THIS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${W:?set W}" "${PY:?set PY}" "${WORK:?set WORK}" "${TAG:?set TAG}"
ROOT=$WORK/ink56-ws1-$TAG
mkdir -p "$ROOT" "$WORK/tmp-ink56-ws1-$TAG"
export PYTHONPATH=$W OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export TRITON_CACHE_DIR=$WORK/triton-cache-ink56-ws1-$TAG TMPDIR=$WORK/tmp-ink56-ws1-$TAG
cd "$W" || exit 2

head=$(git rev-parse HEAD) tree=$(git rev-parse 'HEAD^{tree}')
if [ "$head" != "$EXPECTED_HEAD" ] || [ "$tree" != "$EXPECTED_TREE" ]; then
  echo "wrong code commit: HEAD $head tree $tree (expected $EXPECTED_HEAD / $EXPECTED_TREE)"; exit 2
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "worktree is not clean"; git status --porcelain --untracked-files=no; exit 2
fi

NEW_TESTS=tests/models/inkling2/test_ws1_triton_kernels.py
OLD_TESTS="tests/models/inkling2/test_token_embedding.py tests/models/inkling2/test_attention_residual.py
tests/models/inkling2/test_visit_cache.py tests/models/inkling2/test_lm_head_logprob.py
tests/models/inkling2/test_vocab_logprob.py"

pinned_gpu() {  # nvidia-smi row of the card torch sees as device 0 (found by UUID, not printed)
  local uuid
  uuid=$("$PY" -c 'import torch; print("GPU-" + str(torch.cuda.get_device_properties(0).uuid))' 2>/dev/null)
  nvidia-smi -i "$uuid" --query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version,compute_cap \
    --format=csv 2>&1
}

stage_W0() {  # environment and capability check
  "$PY" - > "$D/env.txt" 2>&1 <<'EOF'
import sys, torch, triton
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("triton", triton.__version__)
print("visible_gpus", torch.cuda.device_count())
print("device", torch.cuda.get_device_name(0))
print("capability", ".".join(map(str, torch.cuda.get_device_capability(0))))
import rl_engine.backends.extension as ext
print("rl_engine_C_available", bool(ext._EXT_AVAILABLE))
import rl_engine.backends.shared.triton.inkling2_ws1 as k
print("kernels_import_ok", k.__name__)
EOF
  pinned_gpu > "$D/gpu.txt"
  echo "code_head $head" >> "$D/env.txt"; echo "code_tree $tree" >> "$D/env.txt"
  if grep -q "^capability $EXPECTED_CAP\$" "$D/env.txt" && grep -q '^visible_gpus 1$' "$D/env.txt" \
     && grep -q "^torch $EXPECTED_TORCH " "$D/env.txt" && grep -q "^triton $EXPECTED_TRITON\$" "$D/env.txt" \
     && grep -q '^kernels_import_ok' "$D/env.txt"; then echo PASS; else echo FAIL; fi
}

stage_W1() {  # new tests three times, existing tests of the touched modules once
  local ok=1
  for i in 1 2 3; do
    "$PY" -m pytest -q -p no:cacheprovider -rfEs $NEW_TESTS > "$D/pytest-new-$i.txt" 2>&1
    echo "new run $i rc=$? $(tail -1 "$D/pytest-new-$i.txt")" >> "$D/runs.txt"
    tail -1 "$D/pytest-new-$i.txt" | grep -qE '^36 passed in' || ok=0
  done
  # shellcheck disable=SC2086
  "$PY" -m pytest -q -p no:cacheprovider -rfEs $OLD_TESTS > "$D/pytest-existing.txt" 2>&1
  local rc=$?
  echo "existing rc=$rc $(tail -1 "$D/pytest-existing.txt")" >> "$D/runs.txt"
  [ $rc = 0 ] || ok=0
  [ $ok = 1 ] && echo PASS || echo FAIL
}

stage_W2() {  # hashes in two processes, same-device reference / invariance / decode checks
  "$PY" "$THIS/scripts/digest.py" --out "$D/digest-a.json" > "$D/digest-a.log" 2>&1; echo "rc=$?" >> "$D/digest-a.log"
  "$PY" "$THIS/scripts/digest.py" --out "$D/digest-b.json" > "$D/digest-b.log" 2>&1; echo "rc=$?" >> "$D/digest-b.log"
  "$PY" "$THIS/scripts/compare.py" "$D/digest-a.json" "$D/digest-b.json" \
    "$THIS/reference/b200-digest.json" > "$D/compare.txt" 2>&1
  grep -q '^VERDICT PASS' "$D/compare.txt" && echo PASS || echo FAIL
}

stage_W3() {  # timings at Inkling 2 Mini shapes (no pass gate)
  pinned_gpu > "$D/gpu-before.txt"
  "$PY" benchmarks/benchmark_inkling2_ws1_kernels.py --out "$D/bench.json" > "$D/bench.log" 2>&1
  local rc=$?
  echo "rc=$rc" >> "$D/bench.log"
  [ $rc = 0 ] && "$PY" "$THIS/scripts/bench_table.py" "$D/bench.json" > "$D/bench.md" 2>&1
  [ $rc = 0 ] && echo PASS || echo FAIL
}

for s in "$@"; do
  case $s in W0|W1|W2|W3) ;; *) echo "unknown stage $s"; exit 2 ;; esac
  D=$ROOT/$s
  if [ -e "$D" ]; then echo "$D exists: use a new TAG"; exit 2; fi
  mkdir -p "$D"
  t0=$(date +%s)
  v=$("stage_$s")
  echo "$s $v $(( $(date +%s) - t0 ))s" | tee -a "$ROOT/verdicts.txt"
done

if [ -n "$(git -C "$W" status --porcelain --untracked-files=no)" ]; then
  echo "worktree changed during the run" | tee -a "$ROOT/verdicts.txt"
fi
