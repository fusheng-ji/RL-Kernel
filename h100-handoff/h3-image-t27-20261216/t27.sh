#!/bin/bash
# T27: #1176 (strict GEMM lowering fingerprint; enable_fp_fusion=False on the full-K FP32 and H3 projection
# launches) on one H100, RFC #738 (MiniMax-H3-Image). One GPU, no build, nothing installed.
#  A. In the torch 2.13 venv (Triton 3.7.1) and the torch 2.14 venv (Triton 3.8.0): run every fingerprint entry
#     natively on sm_90 (`emit --execute`) at #1176's base and head; every output digest must be equal (the flag
#     changes no byte). The base run uses the head's tool file with the base's rl_engine. Also a compile-only emit
#     for sm_90 and sm_100 at the head, and the V-vs-VO comparison of both (reported, not gated).
#  B. Tests: the fingerprint test file at the head (no failure), and test_det_gemm_fp32.py + test_det_gemm.py at
#     base and head (the same failures, if any, at both). At the head the fingerprint file runs first, in the same
#     process as the GEMM tests (that order caught a cache leak the PR fixes).
#   bash t27.sh
set -u
: "${V:?Diffusers 875373ac venv (T13-a), torch 2.13}" "${VO:?vLLM-Omni 6039984e venv (T13-b), torch 2.14}"
: "${CUDA13:?CUDA 13.0 toolkit}" "${BASE1176:?clean checkout at 34af49455 (README)}" "${HEAD1176:?clean checkout at 1bd4b9d3f (README)}"
: "${OUT:?results folder, e.g. <OUT>/T27}" "${THIS_DIR:?this handoff folder}"
BASE_SHA=34af49455b7a26a8e556eed825c8392ba3f6c1d8
HEAD_SHA=1bd4b9d3f7a97080bccbfb0c50c7b84b61cbd1a4
TOOL=tools/validation/operators/triton_lowering_fingerprint.py
mkdir -p $OUT
[ -z "$(ls -A $OUT 2>/dev/null)" ] || { echo "OUT must be empty: $OUT"; exit 1; }
[ "$(git -C $BASE1176 rev-parse HEAD)" = $BASE_SHA ] && [ "$(git -C $HEAD1176 rev-parse HEAD)" = $HEAD_SHA ] \
  || { echo "BASE1176 must be at $BASE_SHA and HEAD1176 at $HEAD_SHA"; exit 1; }
for c in $BASE1176 $HEAD1176; do echo "$(git -C $c rev-parse HEAD) dirty_before=$(git -C $c status --porcelain --untracked-files=no | wc -l)"; done > $OUT/commits.txt
grep -q 'dirty_before=[1-9]' $OUT/commits.txt && { echo "a checkout is modified"; cat $OUT/commits.txt; exit 1; }
[ -x $CUDA13/bin/ptxas ] || { echo "CUDA13 needs bin/ptxas"; exit 1; }

unset PYTORCH_CUDA_ALLOC_CONF
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export TMPDIR=${T27_TMP:-/tmp}/t27.$$; mkdir -p $TMPDIR
trap 'rm -rf "${TMPDIR:?}"' EXIT
export TRITON_PTXAS_PATH=$CUDA13/bin/ptxas TRITON_PTXAS_BLACKWELL_PATH=$CUDA13/bin/ptxas
nvidia-smi > $OUT/nvidia-smi.txt
echo "start $(date +%s)" > $OUT/phases.txt

# the head's tool file outside any checkout: its repo root has no rl_engine, so PYTHONPATH picks the checkout
mkdir -p $TMPDIR/tool/$(dirname $TOOL)
cp $HEAD1176/$TOOL $TMPDIR/tool/$TOOL

for venv in V VO; do
  PY=${!venv}/bin/python
  # A: which rl_engine each side imports, then the native runs
  for side in base head; do
    co=$BASE1176; [ $side = head ] && co=$HEAD1176
    (cd $TMPDIR && PYTHONPATH=$co $PY -c 'import json, sys, torch, triton, rl_engine; print(json.dumps({"rl_engine": rl_engine.__file__.startswith(sys.argv[1] + "/"), "torch": torch.__version__, "triton": triton.__version__, "capability": list(torch.cuda.get_device_capability())}))' $co) > $OUT/import-$venv-$side.json 2> $OUT/import-$venv-$side.log
    (cd $TMPDIR && PYTHONPATH=$co TRITON_CACHE_DIR=$TMPDIR/triton-$venv-exec-$side \
      $PY $TMPDIR/tool/$TOOL emit --execute --out $OUT/exec-$venv-$side.json > $OUT/exec-$venv-$side.log 2>&1)
    echo "exec $venv $side exit=$?" | tee -a $OUT/phases.txt
  done
  (cd $TMPDIR && PYTHONPATH=$HEAD1176 TRITON_CACHE_DIR=$TMPDIR/triton-$venv-compile \
    $PY $TMPDIR/tool/$TOOL emit --arch 90 --arch 100 --out $OUT/compile-$venv.json > $OUT/compile-$venv.log 2>&1)
  echo "compile $venv exit=$?" | tee -a $OUT/phases.txt

  # B: tests (the GEMM files at base and head; the head adds the fingerprint file in front)
  for side in base head; do
    co=$BASE1176; [ $side = head ] && co=$HEAD1176
    files="tests/ops/gemm/test_det_gemm_fp32.py tests/ops/gemm/test_det_gemm.py"
    [ $side = head ] && files="tests/validation/operators/test_triton_lowering_fingerprint.py $files"
    (cd $co && PYTHONPATH=$co TRITON_CACHE_DIR=$TMPDIR/triton-$venv-tests-$side timeout 3600 \
      $PY -m pytest -q -rfE -p no:cacheprovider --basetemp=$TMPDIR/pytest-$venv-$side $files > $OUT/tests-$venv-$side.log 2>&1; echo "exit=$?") > $OUT/tests-$venv-$side.txt
    tail -n 1 $OUT/tests-$venv-$side.log >> $OUT/tests-$venv-$side.txt
    echo "tests $venv $side: $(tr '\n' ' ' < $OUT/tests-$venv-$side.txt)"
  done
done
echo "end $(date +%s)" >> $OUT/phases.txt

# V vs VO at the head (reported): native outputs, and the sm_90 / sm_100 FP sequences
$VO/bin/python -I $TMPDIR/tool/$TOOL diff $OUT/exec-V-head.json $OUT/exec-VO-head.json --out $OUT/diff-exec-V-VO.json > /dev/null
$VO/bin/python -I $TMPDIR/tool/$TOOL diff $OUT/compile-V.json $OUT/compile-VO.json --out $OUT/diff-compile-V-VO.json > /dev/null
for c in $BASE1176 $HEAD1176; do echo "$(git -C $c rev-parse HEAD) dirty_after=$(git -C $c status --porcelain --untracked-files=no | wc -l)"; done >> $OUT/commits.txt
$VO/bin/python -I $THIS_DIR/compare.py $OUT | tee $OUT/summary.txt
