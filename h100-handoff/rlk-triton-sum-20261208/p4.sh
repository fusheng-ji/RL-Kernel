#!/bin/bash
# P4: the fixed-order sums in the generic Triton RL kernels (fork branch fix/triton-sum-fixed-tree) on one node
# of 4 H100, against upstream main, under Triton 3.7.1 (torch 2.13) and Triton 3.8.0 (torch 2.14).
#   bash p4.sh                     # all stages
#   STAGES="test summary" bash p4.sh
#
#   build    _C in the two torch 2.14 worktrees, with KERNEL_ALIGN_FORCE_SM90=1 (the SM90 TMA kernels,
#            batch_invariant_logp_sm90 among them, and the deterministic collective): GPU 0 base, GPU 1 head
#   probe    sum_probe.py in the four worktrees at once (GPU 0..3): bytes, error against FP64, time
#   sweep    grpo_composition.py, 40 seeds x 10 group sizes x 10 neighbours: base, base with FP fusion off,
#            head; both venvs (GPU 0)
#   test     the kernels' test files in the four worktrees, one after another, 4 GPUs each
#   summary  summary.json: the gates below, from the files above
set -u
: "${WB7:?base worktree for torch 2.13}" "${WH7:?head worktree for torch 2.13}"
: "${WB8:?base worktree for torch 2.14}" "${WH8:?head worktree for torch 2.14}"
: "${V:?Diffusers 875373ac venv (torch 2.13, Triton 3.7.1)}" "${VO:?vLLM-Omni 6039984e venv (torch 2.14, Triton 3.8.0)}"
: "${CUDA13:?CUDA 13.0 toolkit}" "${OUT:?results folder, e.g. <OUT>/P4}" "${THIS_DIR:?this handoff folder}"
STAGES=${STAGES:-"build probe sweep test summary"}
FORCE_SM90=${FORCE_SM90:-1}   # 0 only for a dry run off Hopper
BASE=ea0528a8762eeac6341f072401c0681bbc605f3e HEAD=c0f48e085a9f05c04be6fdc8b5387585fbd179d8
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 MAX_JOBS=32
declare -A TREE=([b7]=$WB7 [h7]=$WH7 [b8]=$WB8 [h8]=$WH8)
declare -A PYS=([b7]=$V/bin/python [h7]=$V/bin/python [b8]=$VO/bin/python [h8]=$VO/bin/python)
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
for t in b7 b8; do [ "$(git -C ${TREE[$t]} rev-parse HEAD)" = $BASE ] || { echo "$t must be at $BASE"; exit 1; }; done
for t in h7 h8; do [ "$(git -C ${TREE[$t]} rev-parse HEAD)" = $HEAD ] || { echo "$t must be at $HEAD"; exit 1; }; done
for t in b7 h7 b8 h8; do
  echo "dirty_before $t=$(git -C ${TREE[$t]} status --porcelain --untracked-files=no | wc -l)"
done >> $OUT/dirty.txt
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
env_line() {  # tag: torch, triton, capability, and whether _C (and its SM90 kernel) loads from the tree
  (cd ${TREE[$1]} && PYTHONPATH=${TREE[$1]} ${PYS[$1]} -c "
import os, torch, triton
p = os.path.realpath
try:
    import rl_engine._C as c
    ext = p(c.__file__).startswith(p('${TREE[$1]}'))
    sm90 = hasattr(c, 'batch_invariant_logp_sm90')
except Exception:
    ext, sm90 = False, False
print('$1', torch.__version__, 'triton', triton.__version__, 'cc', '.'.join(map(str, torch.cuda.get_device_capability())), 'ext', ext, 'sm90', sm90)
" 2>&1 | tail -n 1)
}

if has build; then
  stamp build
  build() {  # tag gpu
    (cd ${TREE[$1]} && CUDA_VISIBLE_DEVICES=$2 CUDA_HOME=$CUDA13 PATH=$VO/bin:$PATH KERNEL_ALIGN_FORCE_SM90=$FORCE_SM90 \
      ${PYS[$1]} setup.py build_ext --inplace > $OUT/build-$1.log 2>&1)
    echo "build-$1 exit=$?" >> $OUT/exits.txt
  }
  build b8 0 & p1=$!
  build h8 1 & p2=$!
  wait $p1 $p2
fi
for t in b7 h7 b8 h8; do env_line $t; done | tee $OUT/env.txt

if has probe; then
  stamp probe
  probe() {  # tag gpu
    (cd ${TREE[$1]} && CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=${TREE[$1]} TRITON_CACHE_DIR=$OUT/cache-probe-$1 timeout 1800 \
      ${PYS[$1]} $THIS_DIR/sum_probe.py run --out $OUT/probe-$1.json < /dev/null > $OUT/probe-$1.log 2>&1)
    echo "probe-$1 exit=$?" >> $OUT/exits.txt
  }
  probe b7 0 & a=$!; probe h7 1 & b=$!; probe b8 2 & c=$!; probe h8 3 & d=$!
  wait $a $b $c $d
  P=$VO/bin/python
  $P -I $THIS_DIR/sum_probe.py compare $OUT/probe-b7.json $OUT/probe-b8.json > $OUT/base-371-vs-380.txt 2>&1
  $P -I $THIS_DIR/sum_probe.py compare $OUT/probe-h7.json $OUT/probe-h8.json > $OUT/head-371-vs-380.txt 2>&1
  $P -I $THIS_DIR/sum_probe.py compare $OUT/probe-b7.json $OUT/probe-h7.json > $OUT/base-vs-head-371.txt 2>&1
  $P -I $THIS_DIR/sum_probe.py compare $OUT/probe-b8.json $OUT/probe-h8.json > $OUT/base-vs-head-380.txt 2>&1
  rm -rf $OUT/cache-probe-*
fi

if has sweep; then
  stamp sweep
  sweep() {  # tag name [--no-fusion]
    local t=$1 name=$2; shift 2
    (cd ${TREE[$t]} && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=${TREE[$t]} TRITON_CACHE_DIR=$OUT/cache-sweep-$name timeout 900 \
      ${PYS[$t]} $THIS_DIR/grpo_composition.py --seeds 40 "$@" --out $OUT/sweep-$name.json < /dev/null > $OUT/sweep-$name.log 2>&1)
    echo "sweep-$name exit=$?" >> $OUT/exits.txt
  }
  declare -A VER=([7]=371 [8]=380)
  for v in 7 8; do
    sweep b$v base-${VER[$v]}-fusion-on
    sweep b$v base-${VER[$v]}-fusion-off --no-fusion
    sweep h$v head-${VER[$v]}
  done
  rm -rf $OUT/cache-sweep-*
fi

FILES="tests/backends/shared/test_pair_tree.py tests/ops/loss/test_grpo_loss.py tests/ops/loss/test_ratio_kl.py
  tests/ops/logprob/test_batch_invariant_logp.py tests/ops/logprob/test_linear_logp.py tests/ops/logprob/test_logp.py
  tests/ops/norm/test_rms_norm.py tests/ops/norm/test_reproducible_norm.py tests/ops/autograd/test_vjp_fp32.py
  tests/distributed/tp/test_vocab_parallel_logp.py tests/validation/common/test_distributed_logprob_comparison.py
  tests/contracts/operators/test_grpo_loss_contract.py tests/distributed/tp/test_distributed_grpo_loss.py"
if has test; then
  stamp test
  for t in b7 h7 b8 h8; do
    present=""
    for f in $FILES; do [ -f ${TREE[$t]}/$f ] && present="$present $f"; done
    (cd ${TREE[$t]} && CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=${TREE[$t]} TRITON_CACHE_DIR=$OUT/cache-test-$t timeout 3600 \
      ${PYS[$t]} -m pytest -q -p no:cacheprovider -rfs --junitxml=$OUT/junit-$t.xml --basetemp=$OUT/pytest-tmp-$t $present \
      < /dev/null > $OUT/pytest-$t.txt 2>&1)
    echo "pytest-$t exit=$?" >> $OUT/exits.txt
    rm -rf $OUT/pytest-tmp-$t $OUT/cache-test-$t
  done
fi

if has summary; then
  stamp summary
  $VO/bin/python -I $THIS_DIR/p4_summary.py $OUT > $OUT/summary.log 2>&1
  echo "summary exit=$?" >> $OUT/exits.txt
fi
stamp end
kill $smi 2>/dev/null
awk -F', ' '{if ($2>m[$1]) m[$1]=$2} END {for (i in m) printf "gpu%s_peak_MiB %s\n", i, m[i]}' $OUT/smi.csv | sort > $OUT/peak-memory.txt
for t in b7 h7 b8 h8; do
  echo "dirty_after $t=$(git -C ${TREE[$t]} status --porcelain --untracked-files=no | wc -l)"
done >> $OUT/dirty.txt
cat $OUT/exits.txt
