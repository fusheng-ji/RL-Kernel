#!/usr/bin/env bash
# RFC #872 task 24 on one H100 node (4 GPUs): build rl_engine._C for sm90 in this tree, then
#   S1  #985's strict FFN canonical-fusion tests, Qwen3-8B and Qwen3-32B TP4 shards (78 cases, 1 GPU)
#   S2  strict paged decode vs training forward, GQA ratio 4 (control) and 8 (Qwen3-32B) (72 cases, 1 GPU)
#   S3  #985 arena capacity at 32B message sizes + cross-TP all-reduce regression (4 GPUs)
# Each stage has its own time cap; a failed stage does not stop the next one.
# T24_STAGES selects stages (default "S1 S2 S3"; S0 always runs), e.g. T24_STAGES=S1 for an S1-only rerun.
# S1 runs with the cuBLASLt no-split-K startup contract (CUBLAS_WORKSPACE_CONFIG=:16:8, CUBLASLT_WORKSPACE_SIZE=1).
# usage (login shell): bash t24_run.sh JOB     -> one srun step on the job's first node
#        (inside an allocation's node shell):  bash t24_run.sh --inner
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t24_env.sh"
EXPECT_BASE=799e2b9c7   # RL-Align/RL-Kernel#985 head

if [ "${1:-}" != "--inner" ]; then
  J=${1:?job id}; mapfile -t N < <(nodes_of "$J")
  CPN=$(scontrol show job "$J" | grep -oE 'NumCPUs=[0-9]+' | head -1 | cut -d= -f2)
  NN=$(scontrol show job "$J" | grep -oE 'NumNodes=[0-9]+' | head -1 | cut -d= -f2)
  # GPUs for the step: what the selected stages use (S3 uses 4, S1/S2 use 1); T24_GPUS overrides.
  # Without a GPU request the step sees no GPU on the node (S0 then fails "not an SM90 node").
  G=${T24_GPUS:-$([[ " ${T24_STAGES:-S1 S2 S3} " == *" S3 "* ]] && echo 4 || echo 1)}
  GPJ=$(scontrol show job "$J" | grep -oE 'AllocTRES=[^ ]*' | grep -oE 'gres/gpu=[0-9]+' | head -1 | cut -d= -f2)
  GPN=$(( ${GPJ:-0} / NN ))
  [ "$G" -le "$GPN" ] || { log "t24_run needs $G GPUs on one node, job $J has $GPN per node"; exit 1; }
  for v in SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_ON_NODE SLURM_JOB_CPUS_PER_NODE; do unset "$v"; done
  srun --jobid="$J" --overlap -w "${N[0]}" --ntasks=1 -c $((CPN / NN)) --gres=gpu:"$G" -J t24_run \
    bash "$D/t24_run.sh" --inner > "$T24_OUT/t24-run.log" 2>&1
  rc=$?; log "t24_run exit=$rc"; exit $rc
fi

O=$T24_OUT; mkdir -p "$O/build" "$O/stages"
: > "$O/status.txt"
st() { echo "$*" | tee -a "$O/status.txt"; }
for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH PYTHONPATH RL_KERNEL_DET_ALL_REDUCE_TWO_SHOT_MIN_BYTES
# shellcheck disable=SC1091
source "$T24_BUNDLE_SCRIPTS/cluster_env.sh"
# shellcheck disable=SC1091
source "$AREAL_BUNDLE/activate.sh"
cd "$T24_TREE" || { st "S0 FAIL no tree"; exit 1; }

# S0: tree, GPU and build checks (cap 30 min).
head=$(git rev-parse --short=9 HEAD)
git merge-base --is-ancestor "$EXPECT_BASE" HEAD || { st "S0 FAIL tree $head does not contain $EXPECT_BASE"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { st "S0 FAIL tree has local changes"; exit 1; }
{ echo "tree $head"; nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sort | uniq -c
  python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "cc", torch.cuda.get_device_capability())'
  python -c 'import flash_attn.cute.interface as f; print("fa4 cute", getattr(f, "__file__", "?").split("site-packages/")[-1])' 2>&1 | tail -1
  command -v ninja >/dev/null && echo "ninja: yes" || echo "ninja: no (slow build)"; } > "$O/build/build-check.txt" 2>&1
grep -q "9.0" "$O/build/build-check.txt" || { st "S0 FAIL not an SM90 node"; exit 1; }
t0=$SECONDS
timeout 1800 env MAX_JOBS="${MAX_JOBS:-32}" python setup.py build_ext --inplace > "$O/build/build.log" 2>&1 \
  || { st "S0 FAIL build_ext (see build/build.log)"; exit 1; }
echo "build seconds: $((SECONDS - t0))" >> "$O/build/build-check.txt"
export PYTHONPATH=$T24_TREE
python -c 'import os, hashlib, pathlib, rl_engine._C as c
p = pathlib.Path(c.__file__).resolve(); root = pathlib.Path(os.environ["T24_TREE"]).resolve()
print("_C in tree", p.is_relative_to(root), "sha256", hashlib.sha256(p.read_bytes()).hexdigest()[:16])' \
  >> "$O/build/build-check.txt" 2>&1
grep -q "_C in tree True" "$O/build/build-check.txt" || { st "S0 FAIL _C not loaded from this tree"; exit 1; }
st "S0 OK tree $head"

export T24_STAGES=${T24_STAGES:-S1 S2 S3}
want() { [[ " $T24_STAGES " == *" $1 "* ]]; }
stage() {  # name cap_seconds gpus "VAR=value ..." pytest-args...
  local name=$1 cap=$2 gpus=$3 extra; read -ra extra <<< "$4"; shift 4
  # The first $gpus of the GPUs this step was given (Slurm sets CUDA_VISIBLE_DEVICES; it need not start at 0).
  local vis; vis=$(echo "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 7)}" | cut -d, -f1-"$gpus")
  [ "$(echo "$vis" | tr ',' '\n' | grep -c .)" -ge "$gpus" ] || { st "$name SKIP needs $gpus GPUs, step has $vis"; return; }
  local t=$SECONDS
  echo "stage env: ${extra[*]:-(none)}" > "$O/stages/$name.env"
  env "${extra[@]}" CUDA_VISIBLE_DEVICES="$vis" timeout "$cap" python -m pytest -q -p no:cacheprovider -rfEs \
    --junitxml="$O/stages/$name.xml" "$@" > "$O/stages/$name.log" 2>&1
  local rc=$?
  st "$name exit=$rc seconds=$((SECONDS - t)) $(tail -n 1 "$O/stages/$name.log")"
}
# The cuBLASLt no-split-K GEMM (RL_KERNEL_DET_GEMM_BACKEND=cublaslt_nosplitk, set by the S1 tests) refuses
# to run unless both variables are set before the process starts (det_gemm.py). S2 and S3 run as before.
want S1 && stage S1-ffn-fusion 1800 1 "CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1" \
  tests/backends/cuda/test_canonical_column_fusion.py tests/backends/cuda/test_canonical_backward_fusion.py
want S2 && stage S2-decode-gqa 1800 1 "" tests/backends/cuda/test_strict_decode_matches_training_gqa.py
want S3 && stage S3-capacity 900 4 "" tests/distributed/collectives/test_deterministic_all_reduce_capacity.py
python "$D/t24_summary.py" "$O" | tee "$O/SUMMARY.txt"
