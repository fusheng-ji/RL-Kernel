#!/bin/bash
# P4d: #1067 after its merge of main (head c109a2479) on one H100. Three clean, unbuilt trees:
#   m = upstream main 3c483c623 (the main commit merged in), p = 2e7cb5e8d (#1067's head before the merge, P4c's n),
#   n = c109a2479 (#1067's head); two venvs (V: Triton 3.7.1, VO: Triton 3.8.0). Stages, all on one GPU:
#   test    the PR's Tests file list in trees m and n, both venvs (TP cases that need 2 or 4 GPUs skip)
#   probe   P4's sum_probe.py in trees m, p, n, both venvs: 61 output digests each
#   summary summary.py -> summary.json
set -u
: "${WM:?}" "${WP:?}" "${WN:?}" "${V:?}" "${VO:?}" "${OUT:?results folder, e.g. <OUT>/P4d}" "${THIS_DIR:?}"
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=${GPU:-0}
P4_DIR=$THIS_DIR/../rlk-triton-sum-20261208
CACHE=$(mktemp -d -p $OUT .work-XXXX)   # caches and temp files inside OUT: some nodes clear /tmp during a job
mkdir -p $CACHE/tmp
export TMPDIR=$CACHE/tmp
trap 'rm -rf $CACHE' EXIT
declare -A TREE=([m]=$WM [p]=$WP [n]=$WN)
declare -A PYS=([7]=$V/bin/python [8]=$VO/bin/python)
STAGES=${STAGES:-test probe summary}
FILES="tests/backends/shared/test_pair_tree.py tests/ops/loss/test_grpo_loss.py tests/ops/loss/test_ratio_kl.py
  tests/ops/logprob/test_batch_invariant_logp.py tests/ops/logprob/test_linear_logp.py tests/ops/logprob/test_logp.py
  tests/ops/norm/test_rms_norm.py tests/ops/norm/test_reproducible_norm.py tests/ops/autograd/test_vjp_fp32.py
  tests/distributed/tp/test_vocab_parallel_logp.py tests/validation/common/test_distributed_logprob_comparison.py
  tests/contracts/operators/test_grpo_loss_contract.py tests/distributed/tp/test_distributed_grpo_loss.py"
touch $OUT/exits.txt
for t in m p n; do echo "$t $(git -C ${TREE[$t]} rev-parse HEAD) dirty=$(git -C ${TREE[$t]} status --porcelain --untracked-files=no | wc -l) built=$(ls ${TREE[$t]}/rl_engine/_C*.so 2>/dev/null | wc -l)"; done > $OUT/trees.txt
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm --format=csv > $OUT/gpus.txt
for v in 7 8; do echo "$v $(${PYS[$v]} -c 'import torch, triton; print(torch.__version__, triton.__version__)')"; done > $OUT/versions.txt
run() {  # run <name> <tree> <venv> <cmd...>
  local name=$1 t=$2 v=$3; shift 3
  (cd ${TREE[$t]} && PYTHONPATH=${TREE[$t]} TRITON_CACHE_DIR=$CACHE/$t$v timeout 3600 ${PYS[$v]} "$@" < /dev/null > $OUT/$name.log 2>&1)
  echo "$name exit=$?" >> $OUT/exits.txt
}
case " $STAGES " in *" test "*)
  for v in 7 8; do for t in m n; do
    present=""   # main has no tests/backends/shared/test_pair_tree.py
    for f in $FILES; do [ -f ${TREE[$t]}/$f ] && present="$present $f"; done
    run test-$t$v $t $v -m pytest -q -p no:cacheprovider -rf --basetemp=$CACHE/pytest-$t$v $present
    grep -E '^(FAILED|ERROR) ' $OUT/test-$t$v.log | sed 's/ - .*//' | sort > $OUT/test-$t$v-failed.txt
    tail -1 $OUT/test-$t$v.log > $OUT/test-$t$v.txt
  done; done;;
esac
case " $STAGES " in *" probe "*)
  for v in 7 8; do for t in m p n; do
    run probe-$t$v $t $v $P4_DIR/sum_probe.py run --out $OUT/probe-$t$v.json
  done; done;;
esac
case " $STAGES " in *" summary "*)
  $VO/bin/python -I $THIS_DIR/summary.py $OUT > $OUT/summary.log 2>&1
  echo "summary exit=$?" >> $OUT/exits.txt;;
esac
cat $OUT/exits.txt $OUT/summary.log
