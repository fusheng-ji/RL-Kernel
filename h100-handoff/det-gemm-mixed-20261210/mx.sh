#!/bin/bash
# MX: PR #1074 (fix/det-gemm-fp32-mixed-dtypes at f19d29693, on test-h3 a62989655) on one H100.
# The fix promotes a mixed BF16/FP32 operand pair to FP32 before the shared FP32 GEMM kernel launches.
# On B200 under Triton 3.7.1 such a pair ran on the TF32 MMA. MX checks on SM90, in the torch 2.13 and 2.14 venvs:
#   test     tests/ops/gemm/test_det_gemm_fp32.py at the head and at the base
#   digests  sha256 and error vs FP64 of the three FP32-output entry points, for BF16/FP32 pairs (gemm_digests.py)
#   ptx      which dot instruction the compiled kernel variants contain
# then summary.py. Nothing is built or installed; the tests need no extension.
#   bash mx.sh
set -u
: "${WH:?worktree at f19d29693}" "${WB:?worktree at a62989655}" "${OUT:?results folder, e.g. <OUT>/MX}"
: "${THIS_DIR:?this handoff folder}" "${V:?torch 2.13 venv (Diffusers 875373ac, T13-a)}" "${VO:?torch 2.14 venv (vLLM-Omni, T13-b)}"
HEAD=f19d296936b5e7d0307c0a218df6e040a5cb9abf BASE=a6298965582952871882221bb149b19055cff9f3
GPU=${GPU:-0}
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF
[ "$(git -C $WH rev-parse HEAD)" = $HEAD ] && [ "$(git -C $WB rev-parse HEAD)" = $BASE ] \
  || { echo "WH must be at $HEAD and WB at $BASE"; exit 1; }
for w in $WH $WB; do git -C $w status --porcelain --untracked-files=no | wc -l | sed "s|^|dirty_before $(basename $w)=|"; done > $OUT/dirty.txt
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader -i $GPU > $OUT/gpu.txt
: > $OUT/exits.txt
for pair in "213 $V" "214 $VO"; do
  set -- $pair; tag=$1; venv=$2
  echo "$tag $($venv/bin/python -c 'import torch, triton; print(torch.__version__, triton.__version__)')" >> $OUT/versions.txt
  for tree in head base; do
    w=$WH; [ $tree = base ] && w=$WB
    cache=$(mktemp -d /tmp/mx-triton-XXXXXX)   # node-local and per run: a shared cache loses files mid-compile
    (cd $w && CUDA_VISIBLE_DEVICES=$GPU TRITON_CACHE_DIR=$cache PYTHONPATH=$w $venv/bin/python -m pytest -q \
       -p no:cacheprovider -rf --tb=short tests/ops/gemm/test_det_gemm_fp32.py > $OUT/pytest-$tag-$tree.txt 2>&1)
    echo "pytest-$tag-$tree exit=$?" >> $OUT/exits.txt
    (cd $w && CUDA_VISIBLE_DEVICES=$GPU TRITON_CACHE_DIR=$cache PYTHONPATH=$w $venv/bin/python $THIS_DIR/gemm_digests.py \
       > $OUT/digests-$tag-$tree.json 2> $OUT/digests-$tag-$tree.log)
    echo "digests-$tag-$tree exit=$?" >> $OUT/exits.txt
    ptx=$(grep -l _det_gemm_fp32_kernel -r $cache --include=*.ptx)
    { echo "files $(echo $ptx | wc -w)"
      cat $ptx /dev/null | grep -oE 'tcgen05\.mma[a-z0-9:._]*|wgmma\.mma_async[a-z0-9._]*|mma\.sync[a-z0-9._]*' | sort | uniq -c
      echo "fma.rn.f32 $(cat $ptx /dev/null | grep -c 'fma\.rn\.f32')"; } > $OUT/ptx-$tag-$tree.txt
    rm -rf $cache
  done
done
for w in $WH $WB; do git -C $w status --porcelain --untracked-files=no | wc -l | sed "s|^|dirty_after $(basename $w)=|"; done >> $OUT/dirty.txt
python3 $THIS_DIR/summary.py $OUT > $OUT/summary.log 2>&1
echo "summary exit=$?" >> $OUT/exits.txt
cat $OUT/summary.log
