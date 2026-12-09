#!/bin/bash
# P4b: time the shared Triton RMSNorm kernels again on one H100, each tree alone, to tell whether P4's
# 1.7x at H 4096 BF16 under Triton 3.8.0 is the kernel or the timing. Reuses P4's four worktrees, as built.
#   alone       rms_time.py in each worktree, one after another, GPU 0: GPU-event time of 500 back-to-back
#               launches and sum_probe.py's host time, 7 rounds each
#   concurrent  sum_probe.py in the four worktrees at once on GPU 0..3, as P4 ran it, twice
set -u
: "${WB7:?}" "${WH7:?}" "${WB8:?}" "${WH8:?}" "${V:?}" "${VO:?}" "${OUT:?results folder, e.g. <OUT>/P4b}" "${THIS_DIR:?}" "${P4_DIR:?P4 handoff folder (sum_probe.py)}"
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
declare -A TREE=([b7]=$WB7 [h7]=$WH7 [b8]=$WB8 [h8]=$WH8)
declare -A PYS=([b7]=$V/bin/python [h7]=$V/bin/python [b8]=$VO/bin/python [h8]=$VO/bin/python)
for t in b7 h7 b8 h8; do echo "$t $(git -C ${TREE[$t]} rev-parse --short HEAD) dirty=$(git -C ${TREE[$t]} status --porcelain --untracked-files=no | wc -l)"; done > $OUT/trees.txt
nvidia-smi --query-gpu=index,name,clocks.sm,clocks.max.sm --format=csv > $OUT/gpus.txt
for t in b7 h7 b8 h8; do
  (cd ${TREE[$t]} && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=${TREE[$t]} TRITON_CACHE_DIR=$OUT/cache-alone-$t ${PYS[$t]} $THIS_DIR/rms_time.py $OUT/alone-$t.json 7 > $OUT/alone-$t.log 2>&1)
  echo "alone-$t exit=$?" >> $OUT/exits.txt
done
for rep in 1 2; do
  pids=(); g=0
  for t in b7 h7 b8 h8; do
    (cd ${TREE[$t]} && CUDA_VISIBLE_DEVICES=$g PYTHONPATH=${TREE[$t]} TRITON_CACHE_DIR=$OUT/cache-c$rep-$t timeout 1800 ${PYS[$t]} $P4_DIR/sum_probe.py run --out $OUT/concurrent$rep-$t.json < /dev/null > $OUT/concurrent$rep-$t.log 2>&1; echo "concurrent$rep-$t exit=$?" >> $OUT/exits.txt) &
    pids+=($!); g=$((g+1))
  done
  wait "${pids[@]}"
done
rm -rf $OUT/cache-*
cat $OUT/exits.txt
for t in b7 h7 b8 h8; do echo "== alone $t"; grep -v WARNING $OUT/alone-$t.log; done
