#!/bin/bash
# RFC #1015 (Vidu S3) WS2 slot_sum H100 rerun: one stage, run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> bash <RLK>/h100-handoff/vs3-ws2-slotsum-20261210/scripts/stage.sh s0|s2a|s2
#   RLK=<RLK> OUT=<OUT> TAG=<tag> NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<NODE_A> MASTER_PORT=<PORT> IFACE=<IFACE> \
#     bash <RLK>/h100-handoff/vs3-ws2-slotsum-20261210/scripts/stage.sh s3        (once per node)
#
# s0:  1 GPU.  build _C for the visible GPU, env check, tests/models/vidu_s3, then the three new tests by id.
# s2a: 4 GPUs. WS2 matrix of #1044 (rows 34+35) at 22c34df17, exported from this checkout's history:
#              TP 1/2/4, layers 0 and 1, strict vs golden.
# s2:  4 GPUs. WS2 matrix of #1045 (rows 34-36) at this checkout: TP 1/2/4, EP 1/2/4, layers 0 and 1,
#              strict vs golden and vs autograd.
# s3:  2 x 4 GPUs. #1045's WS2 matrix across two nodes: TP8 and EP8 span both nodes, plus strided groups.
#
# GPUS= picks the stage's GPUs by nvidia-smi index (default 0 for s0, 0,1,2,3 otherwise); only those
# must be idle, so stages can share a node on disjoint GPUS=.
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 96 GPUS busy, missing or not NGPU.
set -u
STAGE=${1:?s0, s2a, s2 or s3}
: "${RLK:?}" "${OUT:?}" "${TAG:?}"
THIS=$RLK/h100-handoff/vs3-ws2-slotsum-20261210
PR1044=22c34df177fed82d11fb52f797bbf23307cb7c35
export RLK
case $STAGE in s0) NGPU=1 ;; s2a|s2|s3) NGPU=4 ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
RUN=$OUT/$STAGE-$TAG
[ "$STAGE" = s3 ] && RUN=$OUT/$STAGE-$TAG/node${NODE_RANK:?}
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
# private values, used only by collect.py to refuse residue; never collected
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; } > "$RUN/.private"

# GPUs: exactly NGPU of them, by nvidia-smi index (PCI order), and only those must be idle
case $STAGE in s0) GPUS=${GPUS:-0} ;; *) GPUS=${GPUS:-0,1,2,3} ;; esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS
HAVE=$(nvidia-smi -i "$GPUS" --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
[ "$HAVE" = "$NGPU" ] && [ "$(tr ',' '\n' <<< "$GPUS" | sort -u | wc -l)" = "$NGPU" ] || {
  echo "GPUS=$GPUS: need $NGPU distinct existing GPU indices, found $HAVE"; exit 96; }
BUSY=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
[ "$BUSY" = 0 ] || { echo "GPUS=$GPUS busy ($BUSY compute processes)"; exit 96; }
echo "GPUS=$GPUS idle"

# compile caches on node-local storage, unique to this run (a shared-FS Triton cache races across ranks)
CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
trap 'rm -rf "$CACHE"' EXIT
export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
# nvcc and the tests write temporaries under TMPDIR: keep them in this run's own directory, since a
# shared /tmp can be cleaned by another job on the node mid-build (seen on the B200 dry run)
mkdir -p "$CACHE/tmp"; export TMPDIR=$CACHE/tmp
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$RLK"
git -C "$RLK" -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
git -C "$RLK" -c safe.directory="$RLK" rev-parse HEAD > "$RUN/head.txt"
date -u +%FT%TZ > "$RUN/start.txt"

# the code a stage runs: this checkout, or #1044's head exported from its history
CODE=$RLK
if [ "$STAGE" = s2a ]; then
  CODE=$CACHE/code-1044
  mkdir -p "$CODE"
  git -C "$RLK" -c safe.directory="$RLK" cat-file -e "$PR1044^{commit}" 2>/dev/null || {
    echo "cannot find $PR1044 in this checkout (fetch the handoff branch with history)"; exit 2; }
  git -C "$RLK" -c safe.directory="$RLK" archive "$PR1044" | tar -x -C "$CODE" || { echo "export of $PR1044 failed"; exit 2; }
  echo "$PR1044" > "$RUN/code.txt"
else
  cat "$RUN/head.txt" > "$RUN/code.txt"
fi
export PYTHONPATH=$CODE CODE
# run from the code tree: `python -` puts the working directory ahead of PYTHONPATH
cd "$CODE"

env_report() {
  python - <<'PY'
import os, torch, triton
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
print("torch", torch.__version__, "triton", triton.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(), "cc", ".".join(map(str, torch.cuda.get_device_capability())))
print("count", torch.cuda.device_count())
code = os.path.realpath(os.environ["CODE"]) + os.sep
import rl_engine
print("rl_engine_from_code", os.path.realpath(rl_engine.__file__).startswith(code))
print("ext", _EXT_AVAILABLE, "in_tree", bool(_EXT_AVAILABLE) and os.path.realpath(_C.__file__).startswith(code))
PY
}

case $STAGE in
s0)
  MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace > "$RUN/build.log" 2>&1; echo "build rc=$?" | tee "$RUN/rc.txt"
  env_report | tee "$RUN/env.txt"
  python -m pytest -p no:cacheprovider -q -rfEs tests/models/vidu_s3 > "$RUN/pytest.log" 2>&1
  echo "pytest rc=$?" | tee -a "$RUN/rc.txt"
  python -m pytest -p no:cacheprovider -v -rfEs \
    "tests/models/vidu_s3/test_vs3_grouped_gelu_gemm.py::test_empty_experts_get_exact_zero_weight_grads" \
    "tests/models/vidu_s3/test_vs3_ws2_parallel.py::test_select_routes_matches_the_golden_router_bitwise" \
    > "$RUN/focus.log" 2>&1
  echo "focus rc=$?" | tee -a "$RUN/rc.txt"
  ;;
s2a)
  env_report > "$RUN/env.txt"
  torchrun --standalone --nproc-per-node 4 benchmarks/distributed/vidu_s3_ws2_matrix.py \
    --out "$RUN/ws2.json" --layers 0,1 --tp 1,2,4 --golden > "$RUN/run.log" 2>&1
  echo "ws2 rc=$?" | tee "$RUN/rc.txt"
  ;;
s2)
  env_report > "$RUN/env.txt"
  torchrun --standalone --nproc-per-node 4 benchmarks/distributed/vidu_s3_ws2_matrix.py \
    --out "$RUN/ws2.json" --layers 0,1 --tp 1,2,4 --ep 1,2,4 --golden > "$RUN/run.log" 2>&1
  echo "ws2 rc=$?" | tee "$RUN/rc.txt"
  ;;
s3)
  : "${NNODES:?}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}" "${IFACE:?}"
  export NCCL_SOCKET_IFNAME=$IFACE GLOO_SOCKET_IFNAME=$IFACE NCCL_RUNTIME_CONNECT=0
  env_report > "$RUN/env.txt"
  # the matrix writes its JSON from global rank 0 (node 0)
  torchrun --nnodes "$NNODES" --nproc-per-node 4 --node-rank "$NODE_RANK" \
    --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
    benchmarks/distributed/vidu_s3_ws2_matrix.py --out "$RUN/ws2.json" --layers 0,1 --tp 1,2,4,8 --ep 1,2,4,8 \
    > "$RUN/run.log" 2>&1
  echo "ws2 rc=$?" | tee "$RUN/rc.txt"
  ;;
esac

date -u +%FT%TZ > "$RUN/end.txt"
git -C "$RLK" -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
