#!/bin/bash
# P4c: #1067's 2e7cb5e8d (the pair-tree loop bound as a literal) on one H100. Three clean, unbuilt trees:
#   m = main ea0528a87, c = c0f48e085 (P4's head), n = 2e7cb5e8d (#1067's head); two venvs (V: Triton 3.7.1,
#   VO: Triton 3.8.0). Stages, all on GPU 0:
#   test    tests/backends/shared/test_pair_tree.py in tree n, both venvs
#   probe   P4's sum_probe.py in trees c and n, both venvs: 61 output digests each, c against n
#   time    P4b's rms_time.py in trees m, c, n, both venvs, interleaved, two passes (12 runs)
#   summary summary.py -> summary.json
set -u
: "${WM:?}" "${WC:?}" "${WN:?}" "${V:?}" "${VO:?}" "${OUT:?results folder, e.g. <OUT>/P4c}" "${THIS_DIR:?}"
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=${GPU:-0}
P4_DIR=$THIS_DIR/../rlk-triton-sum-20261208
P4B_DIR=$THIS_DIR/../rlk-triton-sum-p4b-20261209
CACHE=$(mktemp -d)
trap 'rm -rf $CACHE' EXIT
declare -A TREE=([m]=$WM [c]=$WC [n]=$WN)
declare -A PYS=([7]=$V/bin/python [8]=$VO/bin/python)
: > $OUT/exits.txt
for t in m c n; do echo "$t $(git -C ${TREE[$t]} rev-parse HEAD) dirty=$(git -C ${TREE[$t]} status --porcelain --untracked-files=no | wc -l) built=$(ls ${TREE[$t]}/rl_engine/_C*.so 2>/dev/null | wc -l)"; done > $OUT/trees.txt
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm --format=csv > $OUT/gpus.txt
for v in 7 8; do echo "$v $(${PYS[$v]} -c 'import torch, triton; print(torch.__version__, triton.__version__)')"; done > $OUT/versions.txt
run() {  # run <name> <tree> <venv> <cmd...>
  local name=$1 t=$2 v=$3; shift 3
  (cd ${TREE[$t]} && PYTHONPATH=${TREE[$t]} TRITON_CACHE_DIR=$CACHE/$t$v timeout 1800 ${PYS[$v]} "$@" < /dev/null > $OUT/$name.log 2>&1)
  echo "$name exit=$?" >> $OUT/exits.txt
}
for v in 7 8; do
  run test-n$v n $v -m pytest -q -p no:cacheprovider tests/backends/shared/test_pair_tree.py
  tail -1 $OUT/test-n$v.log > $OUT/test-n$v.txt
done
for v in 7 8; do for t in c n; do
  run probe-$t$v $t $v $P4_DIR/sum_probe.py run --out $OUT/probe-$t$v.json
done; done
for pass in 1 2; do for v in 7 8; do for t in m c n; do
  run time$pass-$t$v $t $v $P4B_DIR/rms_time.py $OUT/time$pass-$t$v.json 7
done; done; done
$VO/bin/python -I $THIS_DIR/summary.py $OUT > $OUT/summary.log 2>&1
echo "summary exit=$?" >> $OUT/exits.txt
cat $OUT/exits.txt $OUT/summary.log
