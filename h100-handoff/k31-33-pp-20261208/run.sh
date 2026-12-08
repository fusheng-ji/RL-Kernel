#!/usr/bin/env bash
# H100 handoff, RFC #924 item 33 (k31-pipeline-v1). Usage, from <RLK>:
#   bash h100-handoff/k31-33-pp-20261208/run.sh H0 <OUT>        # build check + tests (node-a)
#   bash h100-handoff/k31-33-pp-20261208/run.sh H1 <OUT>        # 1-node matrix, 4 GPUs (node-a)
#   H2_NODE_RANK=0|1 H2_MASTER=<NODE_A> H2_PORT=<PORT> \
#     bash h100-handoff/k31-33-pp-20261208/run.sh H2 <OUT>      # on BOTH nodes at the same time
#   bash h100-handoff/k31-33-pp-20261208/run.sh H2cmp <OUT>     # node-a, after H2 on both nodes
# <OUT> must be on a filesystem both nodes see (H2 ranks write next to each other).
set -uo pipefail
STAGE=${1:?stage H0|H1|H2|H2cmp}
OUT=${2:?output dir}
RLK=$(cd "$(dirname "$0")/../.." && pwd)
cd "$RLK"
PY=${PY:-python}
export PYTHONPATH=$RLK CUBLAS_WORKSPACE_CONFIG=:4096:8 RL_KERNEL_REQUIRE_EXT=1
# node-local, run-unique compiler caches
CACHE=$(mktemp -d "${LOCAL_TMP:-/tmp}/k31pp-cache.XXXXXX")
export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
trap 'rm -rf "$CACHE"' EXIT
M=tools/validation/distributed/ws2_k31_pp_matrix.py
CMP=tools/validation/distributed/ws2_k31_pp_compare.py
mkdir -p "$OUT/$STAGE"

check_c() {
  $PY - "$RLK" <<'EOF'
import os, sys, torch, rl_engine._C as C
p, rlk = os.path.realpath(C.__file__), os.path.realpath(sys.argv[1])
need = ("attn_res_fwd", "kda_recurrent_fwd", "situ_glu_fwd", "k31_lora_epilogue_add",
        "k31_grouped_expert_lora_down", "k31_fixture_checksum_u64")
missing = [n for n in need if not hasattr(C, n)]
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(),
      "cc", torch.cuda.get_device_capability())
print("_C inside <RLK>:", p.startswith(rlk + os.sep), "| missing ops:", missing or "none")
sys.exit(0 if p.startswith(rlk + os.sep) and not missing else 1)
EOF
}

cell1() {  # one-node cell: name pp args...
  local n=$1 pp=$2; shift 2
  local d=$OUT/H1
  if [ "$pp" = 1 ]; then
    CUDA_VISIBLE_DEVICES=0 timeout 900 $PY $M --pp 1 --name "$n" --out "$d/cells" "$@" > "$d/$n.log" 2>&1
  else
    CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((pp - 1))) timeout 900 $PY -m torch.distributed.run --standalone \
      --nproc-per-node "$pp" $M --pp "$pp" --name "$n" --out "$d/cells" "$@" > "$d/$n.log" 2>&1
  fi
  echo "$n rc=$? $(grep -c 'done:' "$d/$n.log") ranks done"
}

I=0
cell2() {  # two-node cell: name per-node-gpus args...
  local n=$1 per=$2; shift 2
  local d=$OUT/H2
  I=$((I + 1))
  CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((per - 1))) timeout 900 $PY -m torch.distributed.run --nnodes 2 \
    --nproc-per-node "$per" --node-rank "${H2_NODE_RANK:?}" --master-addr "${H2_MASTER:?}" \
    --master-port $((${H2_PORT:?} + I)) $M --pp $((2 * per)) --name "$n" --out "$d/cells" "$@" \
    > "$d/$n.node${H2_NODE_RANK}.log" 2>&1
  echo "$n rc=$? $(grep -c 'done:' "$d/$n.node${H2_NODE_RANK}.log") ranks done on this node"
}

case $STAGE in
H0)
  check_c > "$OUT/H0/env.txt" 2>&1; echo "check_c rc=$?"; cat "$OUT/H0/env.txt"
  $PY -m pytest -q -p no:cacheprovider -rfEs tests/models/kimi_k31/test_k31_pipeline_map.py \
    tests/validation/distributed/test_k31_pipeline_serial.py > "$OUT/H0/pp_tests.txt" 2>&1
  echo "pp tests rc=$?"; tail -3 "$OUT/H0/pp_tests.txt"
  $PY -m pytest -q -p no:cacheprovider -rfEs tests/ops/norm/test_attn_res_strict.py \
    tests/ops/linear_attn/test_kda_strict.py tests/ops/activation/test_situ_glu.py tests/models/test_k31_lora.py \
    tests/validation/test_k31_capacity_fixture.py > "$OUT/H0/kernel_tests.txt" 2>&1
  echo "kernel tests rc=$?"; tail -3 "$OUT/H0/kernel_tests.txt"
  ;;
H1)
  check_c > "$OUT/H1/env.txt" 2>&1 || { cat "$OUT/H1/env.txt"; exit 1; }
  cell1 pp1 1
  cell1 pp1_repeat 1
  cell1 pp2_block_gpipe 2
  cell1 pp2_block_1f1b 2 --schedule 1f1b
  cell1 pp2_mid_gpipe 2 --cuts 6
  cell1 pp2_mid_1f1b 2 --cuts 6 --schedule 1f1b
  cell1 pp4_a_gpipe 4 --cuts 3,7,12
  cell1 pp4_a_1f1b 4 --cuts 3,7,12 --schedule 1f1b
  cell1 pp4_b_gpipe 4 --cuts 4,8,11
  cell1 pp4_b_1f1b 4 --cuts 4,8,11 --schedule 1f1b
  for c in wire_hidden:7 wire_grad:12 wire_dtype:3 drop_state:12 stage_hidden:7 stage_grad:12; do
    cell1 "ctl_${c%%:*}" 4 --cuts 3,7,12 --control "$c"
  done
  cell1 pp1_l25 1 --layers 25
  cell1 pp3_l25_block 3 --layers 25 --cuts 12,24
  cell1 pp4_l25_mid 4 --layers 25 --cuts 6,13,18 --schedule 1f1b
  C=$OUT/H1/cells
  $PY $CMP --ref "$C/pp1" --out "$OUT/H1/cmp" --cells $(ls -d "$C"/*/ | grep -v -E '/pp1/$|_l25')
  $PY $CMP --ref "$C/pp1_l25" --out "$OUT/H1/cmp25" --cells "$C/pp3_l25_block" "$C/pp4_l25_mid"
  ;;
H2)
  cell2 x2_pp2_mid 1 --cuts 6
  cell2 x2_pp4_a_gpipe 2 --cuts 3,7,12
  cell2 x2_pp4_a_1f1b 2 --cuts 3,7,12 --schedule 1f1b
  cell2 x2_pp8_even_gpipe 4 --policy even_layers
  cell2 x2_pp8_even_1f1b 4 --policy even_layers --schedule 1f1b
  cell2 x2_pp4_l25_mid 2 --layers 25 --cuts 6,13,18 --schedule 1f1b
  cell2 x2_pp8_l25_even 4 --layers 25 --policy even_layers
  ;;
H2cmp)
  C=$OUT/H2/cells R=$OUT/H1/cells
  $PY $CMP --ref "$R/pp1" --out "$OUT/H2/cmp" --cells $(ls -d "$C"/*/ | grep -v _l25)
  $PY $CMP --ref "$R/pp1_l25" --out "$OUT/H2/cmp25" --cells $(ls -d "$C"/*_l25*/)
  ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
