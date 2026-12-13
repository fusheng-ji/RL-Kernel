#!/bin/bash
# T24: RFC #738 H3-Image R/R arm, base-GEMM A/B on H100 (2026-12-13).
# T23 ran the R/R arm 1.21x slower per step than T22 (stock) on H100, but 0.93x on B200. RL-Kernel at 829fbd0ca
# runs the grid's base GEMMs on quack only on SM100 (RL_KERNEL_H3_BASE_GEMM=auto) and on Triton on SM90; both give
# the same bytes (T21's H100 head-quack probe: head_equals_sync true; #1064). T24 runs T23's recipe, checkouts,
# build and gates unchanged, twice on the same node, one arm after the other (arm.sh):
#   <OUT>/triton  RL_KERNEL_H3_BASE_GEMM=triton  (what T23 ran on H100)
#   <OUT>/quack   RL_KERNEL_H3_BASE_GEMM=quack   (refuses to run without quack)
# then writes compare.json (per-phase medians, quack / triton). Each arm must pass T23's six gates. The extensions
# are built once, by the first arm (the second finds them built).
#   bash t24.sh                  # STEPS=20 per arm
#   STEPS=4 bash t24.sh          # a short check first, if wanted (OUT must then be a different folder)
set -u
: "${OUT:?results folder, e.g. <OUT>/T24}" "${THIS_DIR:?this handoff folder}" "${VO:?as T23}"
mkdir -p $OUT
[ -z "$(ls -A $OUT 2>/dev/null)" ] || { echo "OUT must be empty: $OUT"; exit 1; }
rc=0
for ARM in triton quack; do
  echo "arm $ARM start $(date +%s)" >> $OUT/arms.txt
  ARM=$ARM OUT=$OUT/$ARM bash $THIS_DIR/arm.sh > $OUT/$ARM.out 2>&1
  r=$?
  echo "arm $ARM exit=$r end $(date +%s)" >> $OUT/arms.txt
  [ $r = 0 ] || rc=$r
done
$VO/bin/python -I $THIS_DIR/compare.py $OUT | tee $OUT/compare.txt
r=${PIPESTATUS[0]}
[ $r = 0 ] || rc=$r
exit $rc
