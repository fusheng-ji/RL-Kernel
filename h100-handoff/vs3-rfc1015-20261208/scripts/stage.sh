#!/bin/bash
# RFC #1015 (Vidu S3) H100 handoff: one stage, run from the RL-Kernel checkout <RLK>.
#
#   RLK=<RLK> OUT=<OUT> TAG=<tag> bash <RLK>/h100-handoff/vs3-rfc1015-20261208/scripts/stage.sh s0|s1|s2
#   RLK=<RLK> OUT=<OUT> TAG=<tag> NNODES=2 NODE_RANK=<0|1> MASTER_ADDR=<NODE_A> MASTER_PORT=<PORT> IFACE=<IFACE> \
#     bash <RLK>/h100-handoff/vs3-rfc1015-20261208/scripts/stage.sh s3        (once per node)
#
# s0: 1 GPU.  build _C for the visible GPU, env check, tests/models/vidu_s3.
# s1: 1 GPU.  the 12 single-GPU row gates (09, 10, 11/12, 13, 14, 15, 16, 17, 18, 19, 20, 26), fixtures only.
# s2: 4 GPUs. WS2 matrix (rows 34-36) on one node: TP 1/2/4, EP 1/2/4, layers 0 and 1, strict vs golden.
# s3: 2 x 4 GPUs. WS2 matrix across two nodes: TP8 and EP8 span both nodes, plus strided TP2/TP4 groups.
#
# Exit codes: 0 stage ran (verdict in <run>/verdict.txt), 2 usage, 4 run dir exists, 96 GPUs busy or too few.
set -u
STAGE=${1:?s0, s1, s2 or s3}
: "${RLK:?}" "${OUT:?}" "${TAG:?}"
THIS=$RLK/h100-handoff/vs3-rfc1015-20261208
export RLK
case $STAGE in s0|s1) NGPU=1 ;; s2|s3) NGPU=4 ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
RUN=$OUT/$STAGE-$TAG
[ "$STAGE" = s3 ] && RUN=$OUT/$STAGE-$TAG/node${NODE_RANK:?}
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN"
exec > >(tee "$RUN/stage.log") 2>&1
# private values, used only by collect.py to refuse residue; never collected
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}"; \
  echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; echo "$HOME"; } > "$RUN/.private"

# GPUs: idle and enough of them
BUSY=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)
HAVE=$(python -c "import torch; print(torch.cuda.device_count())")
[ "$BUSY" = 0 ] && [ "$HAVE" -ge "$NGPU" ] || { echo "GPUs busy ($BUSY procs) or too few ($HAVE < $NGPU)"; exit 96; }

# compile caches on node-local storage, unique to this run (a shared-FS Triton cache races across ranks)
CACHE=$(mktemp -d "${VS3_LOCAL_TMP:-/tmp}/vs3-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
trap 'rm -rf "$CACHE"' EXIT
export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export PYTHONPATH=$RLK PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$RLK"
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_before.txt"
date -u +%FT%TZ > "$RUN/start.txt"

env_report() {
  python - <<'PY'
import torch, triton
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
print("torch", torch.__version__, "triton", triton.__version__, "cuda", torch.version.cuda)
print("gpu", torch.cuda.get_device_name(), "cc", ".".join(map(str, torch.cuda.get_device_capability())))
print("count", torch.cuda.device_count())
import os
rlk = os.path.realpath(os.environ["RLK"]) + os.sep
print("ext", _EXT_AVAILABLE, "in_tree", bool(_EXT_AVAILABLE) and os.path.realpath(_C.__file__).startswith(rlk))
try:
    from rl_engine.models.vidu_s3.joint_attention import fa4_core
    fa4_core()
    print("fa4", True)
except Exception as exc:  # reported, the row 11-14 FA4 arms need it
    print("fa4", False, type(exc).__name__, str(exc)[:200])
PY
}

case $STAGE in
s0)
  export CUDA_VISIBLE_DEVICES=${GPUS:-0}
  MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace > "$RUN/build.log" 2>&1; echo "build rc=$?" | tee "$RUN/rc.txt"
  env_report | tee "$RUN/env.txt"
  python -m pytest -p no:cacheprovider -q -rfEs tests/models/vidu_s3 > "$RUN/pytest.log" 2>&1
  echo "pytest rc=$?" | tee -a "$RUN/rc.txt"
  ;;
s1)
  export CUDA_VISIBLE_DEVICES=${GPUS:-0}
  env_report > "$RUN/env.txt"
  for g in row10:rope_phase_tables_gate row09:qk_rmsnorm_rope_identity_gate row15:row15_adaln_gate \
           row16:row16_sandwich_norm_gate row17:row17_dense_mlp_gate row26:row26_flow_step_gate \
           row18:row18_gate row19:row19_gate row20:row20_gate row11_12:joint_attention_gate \
           row13:block_causal_kv_cache_gate row14:streaming_replay_gate; do
    name=${g%%:*}; script=${g#*:}
    t0=$(date +%s)
    python "benchmarks/vidu_s3/$script.py" --out "$RUN/$name.json" > "$RUN/$name.log" 2>&1
    rc=$?
    echo "$name rc=$rc seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN/rc.txt"
  done
  ;;
s2)
  export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3}
  env_report > "$RUN/env.txt"
  torchrun --standalone --nproc-per-node 4 benchmarks/distributed/vidu_s3_ws2_matrix.py \
    --out "$RUN/ws2.json" --layers 0,1 --tp 1,2,4 --ep 1,2,4 --golden > "$RUN/run.log" 2>&1
  echo "ws2 rc=$?" | tee "$RUN/rc.txt"
  ;;
s3)
  : "${NNODES:?}" "${MASTER_ADDR:?}" "${MASTER_PORT:?}" "${IFACE:?}"
  export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3}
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
git -c safe.directory="$RLK" status --porcelain --untracked-files=no > "$RUN/tree_after.txt"
cmp -s "$RUN/tree_before.txt" "$RUN/tree_after.txt" || echo "WARNING: tracked files changed during the run"
python "$THIS/scripts/check.py" "$STAGE" "$RUN" --reference "$THIS/reference/b200-reference.json" | tee "$RUN/verdict.txt"
echo "stage $STAGE done: $RUN"
