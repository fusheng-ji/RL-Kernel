#!/bin/bash
# T26: two short checks on one H100 node, RFC #738 (MiniMax-H3-Image).
#  A. #894 (TF32 MMA pin for BF16 operands on sm_100) is inert on sm_90: the six strict interim GEMM rows
#     (forward, dX, dW through h3_block._InterimLinear) have the same sha256 at #894's base and head, in the
#     torch 2.13 venv (Triton 3.7.1) and the torch 2.14 venv (Triton 3.8.0); plus #894's GEMM tests at its head.
#     One GPU, no build (the interim GEMM is a Triton kernel).
#  C. #1155 (forward_batch): RL-Kernel's image grid suites on 4 H100 at T25's checkout b45cfe0b2 (built in T25).
#   bash t26.sh
set -u
: "${V:?Diffusers 875373ac venv (T13-a), torch 2.13}" "${VO:?vLLM-Omni 6039984e venv (T13-b), torch 2.14}"
: "${CUDA13:?CUDA 13.0 toolkit}" "${BASE894:?clean checkout at 3583b8dd1 (README)}" "${HEAD894:?clean checkout at a63d1903a (README)}"
: "${RLK25:?the T25 RL-Kernel checkout at b45cfe0b2, built (README)}" "${OUT:?results folder, e.g. <OUT>/T26}" "${THIS_DIR:?this handoff folder}"
BASE_SHA=3583b8dd1e8135cad2e513e15f39fda2ac969f34
HEAD_SHA=a63d1903a972d5bfe9ce410bf5e4df1eceafe477
RLK25_SHA=b45cfe0b265bd18b4d64cf8705e9e55ae0889563
mkdir -p $OUT
[ -z "$(ls -A $OUT 2>/dev/null)" ] || { echo "OUT must be empty: $OUT"; exit 1; }
[ "$(git -C $BASE894 rev-parse HEAD)" = $BASE_SHA ] && [ "$(git -C $HEAD894 rev-parse HEAD)" = $HEAD_SHA ] \
  && [ "$(git -C $RLK25 rev-parse HEAD)" = $RLK25_SHA ] \
  || { echo "BASE894 must be at $BASE_SHA, HEAD894 at $HEAD_SHA and RLK25 at $RLK25_SHA"; exit 1; }
for c in $BASE894 $HEAD894 $RLK25; do echo "$(git -C $c rev-parse HEAD) dirty_before=$(git -C $c status --porcelain --untracked-files=no | wc -l)"; done > $OUT/commits.txt
grep -q 'dirty_before=[1-9]' $OUT/commits.txt && { echo "a checkout is modified"; cat $OUT/commits.txt; exit 1; }
[ -x $CUDA13/bin/ptxas ] || { echo "CUDA13 needs bin/ptxas"; exit 1; }

unset PYTORCH_CUDA_ALLOC_CONF RL_KERNEL_H3_BASE_GEMM
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export TMPDIR=${T26_TMP:-/tmp}/t26.$$; mkdir -p $TMPDIR
trap 'rm -rf "${TMPDIR:?}"' EXIT
export TRITON_PTXAS_PATH=$CUDA13/bin/ptxas TRITON_PTXAS_BLACKWELL_PATH=$CUDA13/bin/ptxas
nvidia-smi > $OUT/nvidia-smi.txt
echo "start $(date +%s)" > $OUT/phases.txt

# A: digests, one GPU, a fresh Triton cache per run
for venv in V VO; do
  PY=${!venv}/bin/python
  for side in base head; do
    co=$BASE894; [ $side = head ] && co=$HEAD894
    (cd $TMPDIR && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$co TRITON_CACHE_DIR=$TMPDIR/triton-$venv-$side \
      $PY $THIS_DIR/gemm_digest.py $OUT/digest-$venv-$side.json > $OUT/digest-$venv-$side.log 2>&1)
    echo "digest $venv $side exit=$?" | tee -a $OUT/phases.txt
  done
  # #894's GEMM tests: test_det_gemm_fp32.py at base and head (the same failures, if any, on both: the Triton 3.7.1
  # venv has 12 known mixed-dtype failures on B200, the same at #894's base), and the new file at the head
  for side in base head; do
    co=$BASE894; [ $side = head ] && co=$HEAD894
    files=tests/ops/gemm/test_det_gemm_fp32.py; [ $side = head ] && files="$files tests/ops/gemm/test_det_gemm_bf16_tf32_mma.py"
    (cd $co && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$co TRITON_CACHE_DIR=$TMPDIR/triton-$venv-tests-$side timeout 3600 \
      $PY -m pytest -q -rf -p no:cacheprovider $files > $OUT/tests-a-$venv-$side.log 2>&1; echo "exit=$?") > $OUT/tests-a-$venv-$side.txt
    tail -n 1 $OUT/tests-a-$venv-$side.log >> $OUT/tests-a-$venv-$side.txt
    echo "tests A $venv $side: $(tr '\n' ' ' < $OUT/tests-a-$venv-$side.txt)"
  done
done
echo "a end $(date +%s)" >> $OUT/phases.txt

# C: #1155's grid suites on 4 GPUs (ranks above 4 deselected), at T25's built checkout
(cd $RLK25 && CUDA_VISIBLE_DEVICES=0,1,2,3 PATH=$VO/bin:$CUDA13/bin:$PATH PYTHONPATH=$RLK25 TRITON_CACHE_DIR=$TMPDIR/triton-c timeout 5400 \
  $VO/bin/python -m pytest -q -p no:cacheprovider tests/models/minimax_h3_image/test_h3_image_parallel_batch.py \
  tests/models/minimax_h3_image/test_h3_image_parallel.py tests/models/minimax_h3_image/test_h3_image_lora_gate.py \
  -k "not tp4-cp2 and not cp5 and not cp7 and not tp2-cp3" > $OUT/tests-c.log 2>&1; echo "exit=$?") > $OUT/tests-c.txt
tail -n 1 $OUT/tests-c.log >> $OUT/tests-c.txt
cat $OUT/tests-c.txt
echo "end $(date +%s)" >> $OUT/phases.txt
for c in $BASE894 $HEAD894 $RLK25; do echo "$(git -C $c rev-parse HEAD) dirty_after=$(git -C $c status --porcelain --untracked-files=no | wc -l)"; done >> $OUT/commits.txt
$VO/bin/python -I $THIS_DIR/compare.py $OUT | tee $OUT/summary.txt
