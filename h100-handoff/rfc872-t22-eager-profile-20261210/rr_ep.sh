#!/usr/bin/env bash
# Task-22 eager-step profile on 4 H100 of one node: build the tree, then the arms in order N1 S1 S2 N2
# (native / strict, two of each, interleaved), then the optional tier X, then the table.
# usage (login shell, in tmux): [RR_EP_NODE=HOST] bash rr_ep.sh JOB [X]
#   JOB: a 1 x 4 H100 allocation, or a 2 x 4 one (one node is used: RR_EP_NODE, else the first).
#   X:   also run the optional strict ablation (RL_KERNEL_DET_GEMM_BACKEND=sm90), recorded only.
#   RR_EP_NODE: run on this node of JOB, e.g. the one another job of the pair leaves free.
# Needs AREAL_BUNDLE, RR_BUNDLE_SCRIPTS and RR_OUT (README, step 0); the tree at $RR_OUT/trees/rlk-ep.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
: "${AREAL_BUNDLE:?}"; : "${RR_BUNDLE_SCRIPTS:?}"; : "${RR_OUT:?}"
RR_TREE_EP=${RR_TREE_EP:-$RR_OUT/trees/rlk-ep}
FIX_CODE=60ff15493   # code of the round-3 fix tree (#907 at 684e4cdbd on round 1); this tree must match it
export AREAL_BUNDLE RR_BUNDLE_SCRIPTS RR_OUT RR_TREE_EP
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$RR_OUT/rr-ep.log" >&2; }

if [ "${1:-}" != "--inner" ]; then
  J=${1:?job id}; X=${2:-}
  mkdir -p "$RR_OUT"
  nodes=$(scontrol show hostnames "$(squeue -h -j "$J" -o '%N')")
  N0=${RR_EP_NODE:-$(head -1 <<<"$nodes")}
  grep -qxF "$N0" <<<"$nodes" || { log "STOP: node $N0 is not in job $J"; exit 1; }
  info=$(scontrol show job "$J")
  cpus=$(grep -oE 'NumCPUs=[0-9]+' <<<"$info" | head -1 | cut -d= -f2)
  nn=$(grep -oE 'NumNodes=[0-9]+' <<<"$info" | head -1 | cut -d= -f2)
  CPN=$(( cpus / nn ))
  for v in SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_ON_NODE SLURM_JOB_CPUS_PER_NODE \
           $(env | grep -oE '^SLURM_CPU_BIND[A-Z_]*'); do unset "$v"; done
  log "rr_ep start job nodes=$nn run_node=$N0 cpus_per_node=$CPN tier_x=${X:-no}"
  srun --jobid="$J" --overlap -w "$N0" --ntasks=1 -c "$CPN" -J rr_ep \
    bash "$D/rr_ep.sh" --inner "$X" > "$RR_OUT/rr-ep-inner.log" 2>&1
  rc=$?; log "rr_ep exit=$rc (log: rr-ep-inner.log)"; exit $rc
fi

X=${2:-}
for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH PYTHONPATH RL_KERNEL_DET_ALL_REDUCE_TWO_SHOT_MIN_BYTES \
      FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED FLASH_ATTENTION_CUTE_DSL_CACHE_DIR
# shellcheck disable=SC1091
source "$RR_BUNDLE_SCRIPTS/cluster_env.sh"
# shellcheck disable=SC1091
source "$AREAL_BUNDLE/activate.sh"
: "${MODEL:?the bundle sets MODEL (Qwen3-8B)}"
B=$RR_OUT/build; mkdir -p "$B"; C=$B/build-check-ep.txt; : > "$C"
fail() { echo "STOP: $*" | tee -a "$C"; exit 1; }

# 1. Tree and build (as round 3: KERNEL_ALIGN_DET_GEMM_SM90=1, so tier X can select the SM90 GEMM).
head=$(git -C "$RR_TREE_EP" rev-parse --short=9 HEAD) || fail "no git tree at $RR_TREE_EP"
git -C "$RR_TREE_EP" diff --quiet "$FIX_CODE" HEAD -- rl_engine csrc setup.py build_tools pyproject.toml \
  || fail "tree code differs from $FIX_CODE"
[ -z "$(git -C "$RR_TREE_EP" status --porcelain --untracked-files=no)" ] || fail "tree has local changes"
{ echo "tree: $head (code = $FIX_CODE)"; nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sort | uniq -c
  python -c 'import torch, vllm; print("torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__)'
  command -v ninja >/dev/null && echo "ninja: yes" || echo "ninja: no (slow build)"; } >> "$C" 2>&1
export KERNEL_ALIGN_DET_GEMM_SM90=1
if [ -f "$RR_TREE_EP/RLK_TREE_ID" ] && [ "$(cat "$RR_TREE_EP/RLK_TREE_ID")" = "ep $head" ] && ls "$RR_TREE_EP"/rl_engine/_C*.so >/dev/null 2>&1; then
  echo "reusing the existing build" >> "$C"
else
  t0=$SECONDS
  (cd "$RR_TREE_EP" && MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace > "$B/build-ep.log" 2>&1) || fail "build_ext failed"
  echo "build seconds: $((SECONDS - t0))" >> "$C"
  echo "ep $head" > "$RR_TREE_EP/RLK_TREE_ID"
fi
(cd "$B" && PYTHONPATH="$RR_TREE_EP" python -c '
import pathlib, rl_engine, rl_engine._C as c
root = pathlib.Path(rl_engine.__file__).resolve().parents[1]
eager = (root / "rl_engine/utils/eager_dispatch.py").read_text()
print((root / "RLK_TREE_ID").read_text().strip(), "review_fix", "def register_dispatch_transparent_type" in eager,
      "task22_c_ext", hasattr(c, "deterministic_collective_two_shot_min_bytes"),
      "det_gemm_sm90", bool(getattr(c, "det_gemm_sm90_compiled", lambda: False)()))
') >> "$C" 2>&1 || fail "import check"
grep -q "review_fix True task22_c_ext True det_gemm_sm90 True$" "$C" || fail "import check flags"
echo "BUILD OK" >> "$C"

# 2. Arms. Node-local caches per arm (FA4 CuTe, Triton), so no run reads a cache another process writes.
LOCAL=${RR_EP_LOCAL:-/tmp/rlk-ep-$(id -u)}   # node-local, never the shared filesystem
export PYTHONPATH="$RR_TREE_EP"
run_arm() {  # id arm [extra-env]
  local id=$1 arm=$2 extra=${3:-} out=$RR_OUT/arms/$1
  mkdir -p "$out" "$LOCAL/$id"
  log "arm $id ($arm${extra:+, $extra}) start"
  local t0=$SECONDS
  FLASH_ATTENTION_CUTE_DSL_CACHE_DIR="$LOCAL/fa4-$arm" TRITON_CACHE_DIR="$LOCAL/triton-$id" TMPDIR="$LOCAL/$id" \
    timeout 2400 python "$D/rr_ep_run.py" --arm "$arm" --model "$MODEL" --out "$out" ${extra:+--extra-env "$extra"} \
    > "$out/run.log" 2>&1
  local rc=$?
  echo "exit=$rc seconds=$((SECONDS - t0))" > "$out/status.txt"
  grep -hoE '\[RL-Kernel\]\[route\][^"]*' "$out/run.log" | sort | uniq -c > "$out/routes.txt"
  log "arm $id exit=$rc seconds=$((SECONDS - t0))"
  return $rc
}
rc=0
run_arm N1 native || rc=1
run_arm S1 strict || rc=1
run_arm S2 strict || rc=1
run_arm N2 native || rc=1
if [ "$X" = X ]; then
  run_arm X1 strict RL_KERNEL_DET_GEMM_BACKEND=sm90 || log "tier X failed (recorded only)"
fi
python "$D/rr_ep_table.py" "$RR_OUT/arms" > "$RR_OUT/table.md" 2>&1 || rc=1
cat "$RR_OUT/table.md"
echo "rr_ep rc=$rc"
exit $rc
