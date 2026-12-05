#!/bin/bash
# T14c: the FP32 chunk-merge fix for T14 (#895) failure 1, on one node of 4 H100. See README.md.
#   bash t14c.sh                        # all stages
#   STAGES="trace compare" bash t14c.sh # resume (each stage reads the earlier ones' files)
#
#   build     _C in <W14C> with E1 (torch 2.13) and in <W14CV> with VO (torch 2.14)
#   diffusers GPU 0    Diffusers, all 16 arms, torch 2.13
#             GPU 3    tests in both venvs, then the head check in both venvs
#   replay    GPU 0    the Diffusers strict arms replayed in the vLLM-Omni build (torch 2.14)
#   trace     GPU 1    step 0 of t2i_upscaled R/R with a per-node trace, torch 2.13, pin on, then pin off
#             GPU 2    the same in torch 2.14
#   compare   CPU      summary.json
# The replay, trace and op_trace.py are T14b's (../h3-image-t14b-20261203), unchanged.
set -u
: "${W14C:?worktree for torch 2.13 (built with E1)}" "${W14CV:?worktree for torch 2.14 (built with VO)}"
: "${OUT:?results folder, e.g. <OUT>/T14c}" "${THIS_DIR:?this handoff folder}"
: "${IMG:?MiniMax-H3-Image download}" "${IMGV:?vLLM-Omni serving view of IMG (T13-b)}"
: "${CKPT:?MiniMax-H3 checkpoint (text encoder)}"
: "${E1:?torch 2.13 env (build)}" "${V:?Diffusers 875373ac venv (T13-a)}"
: "${VO:?vLLM-Omni venv (T13-b)}" "${CUDA13:?CUDA 13.0 toolkit}"
STAGES=${STAGES:-"build diffusers replay trace compare"}
T14B_DIR=$THIS_DIR/../h3-image-t14b-20261203
TOOL=tools/validation/models/h3_image_final_e2e.py
BUNDLES=$OUT/bundles
mkdir -p $OUT $BUNDLES
unset PYTORCH_CUDA_ALLOC_CONF   # never expandable segments
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 MAX_JOBS=32 CUDA_HOME=$CUDA13
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers
export RL_KERNEL_H3_IMAGE_TEXT_ENCODER_ROOT=$CKPT
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
for w in $W14C $W14CV; do
  ( cd $w && git status --porcelain --untracked-files=no | wc -l ) | sed "s|^|dirty_before $(basename $w)=|" >> $OUT/dirty.txt
done
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
free -g > $OUT/host-memory.txt
ext_check() {  # tree python
  ( cd $1 && PYTHONPATH=$1 $2 -c "import os, rl_engine._C as c, rl_engine._H3_C as h, torch, triton; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$1')), h.h3_attention_build_info()['profile'], torch.__version__, 'triton', triton.__version__)" 2>&1 | grep '^ext ' )
}
if has build; then
  stamp build
  ( cd $W14C && CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $E1/bin/python setup.py build_ext --inplace > $OUT/build-213.log 2>&1; echo "build 2.13 exit=$?" >> $OUT/build-213.log ) &
  b1=$!
  ( cd $W14CV && PATH=$VO/bin:$PATH CUDA_VISIBLE_DEVICES=2,3 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $VO/bin/python setup.py build_ext --inplace > $OUT/build-214.log 2>&1; echo "build 2.14 exit=$?" >> $OUT/build-214.log ) &
  b2=$!
  wait $b1 $b2
  { ext_check $W14C $V/bin/python | sed 's/^/diffusers-venv /'
    ext_check $W14CV $VO/bin/python | sed 's/^/vllm-omni-venv /'; } | tee $OUT/ext.txt
  [ "$(grep -c ' ext True h3-cuda-strict-v1 ' $OUT/ext.txt)" = 2 ] || { echo "BUILD FAILED: see ext.txt"; kill $smi; exit 1; }
fi
# the fix's own tests (most need SM90), and the tests T14b ran
T="tests/ops/gemm/test_det_gemm_fp32.py tests/ops/gemm/test_video_output_projection_fp32.py tests/ops/gemm/test_video_input_projection_fp32.py"
T="$T tests/ops/gemm/test_det_gemm_bf16_tf32_mma.py tests/models/minimax_h3_image/test_h3_image_final_e2e.py"
pids=()
if has diffusers; then
  stamp diffusers
  ( cd $W14C && PYTHONPATH=$W14C CUDA_VISIBLE_DEVICES=3 RL_KERNEL_REQUIRE_FP32_GPU=1 $V/bin/python -m pytest -q -p no:cacheprovider -rs $T > $OUT/pytest-diffusers-venv.txt 2>&1; echo "pytest diffusers-venv exit=$?"
    cd $W14CV && PYTHONPATH=$W14CV CUDA_VISIBLE_DEVICES=3 RL_KERNEL_REQUIRE_FP32_GPU=1 $VO/bin/python -m pytest -q -p no:cacheprovider -rs $T > $OUT/pytest-vllm-omni-venv.txt 2>&1; echo "pytest vllm-omni-venv exit=$?"
    tail -qn1 $OUT/pytest-*-venv.txt
    cd $W14C && PYTHONPATH=$W14C CUDA_VISIBLE_DEVICES=3 $V/bin/python $THIS_DIR/headcheck.py --out $OUT/head-213.json > $OUT/head-213.log 2>&1; echo "head 213 exit=$?"
    cd $W14CV && PYTHONPATH=$W14CV CUDA_VISIBLE_DEVICES=3 $VO/bin/python $THIS_DIR/headcheck.py --out $OUT/head-214.json > $OUT/head-214.log 2>&1; echo "head 214 exit=$?"
  ) > $OUT/tests.summary 2>&1 &
  pids+=($!)
  ( cd $W14C && mkdir -p $OUT/tmp-diffusers && PYTHONPATH=$W14C CUDA_VISIBLE_DEVICES=0 TMPDIR=$OUT/tmp-diffusers \
      $V/bin/python $TOOL diffusers --root $IMG --text-encoder-root $CKPT --out $OUT/diffusers --bundles $BUNDLES > $OUT/diffusers.log 2>&1
    echo "diffusers exit=$?" >> $OUT/exits.txt; rm -rf $OUT/tmp-diffusers ) &
  pids+=($!)
  wait "${pids[@]}"   # not a bare wait: the nvidia-smi sampler never exits
fi
ARM=$OUT/diffusers/arms/t2i_upscaled.R-R.r0
trace_one() {  # build gpu tree python pin
  ( cd $3 && PYTHONPATH=$3 CUDA_VISIBLE_DEVICES=$2 timeout 3600 $4 $T14B_DIR/op_trace.py --root $IMG --arm $ARM --pin $5 \
      --out $OUT/op-$1-pin$5.json < /dev/null > $OUT/op-$1-pin$5.log 2>&1
    echo "trace $1 pin $5 exit=$?" >> $OUT/exits.txt )
}
pids=()
if has replay; then
  stamp replay
  ( cd $W14CV && PYTHONPATH=$W14CV CUDA_VISIBLE_DEVICES=0 PATH=$VO/bin:$PATH $VO/bin/python $TOOL replay --root $IMGV --out $OUT \
      --dirs diffusers --loader vllm --tag stack-in-vllm-build > $OUT/replay-stack-in-vllm-build.log 2>&1
    echo "replay-stack-in-vllm-build exit=$?" >> $OUT/exits.txt ) &
  pids+=($!)
fi
if has trace; then
  stamp trace
  ( trace_one 213 1 $W14C $V/bin/python on; trace_one 213 1 $W14C $V/bin/python off ) & pids+=($!)
  ( trace_one 214 2 $W14CV $VO/bin/python on; trace_one 214 2 $W14CV $VO/bin/python off ) & pids+=($!)
fi
[ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
kill $smi 2>/dev/null
if has compare; then
  stamp compare
  $V/bin/python -I $THIS_DIR/t14c_compare.py $OUT > $OUT/compare.log 2>&1
  echo "compare exit=$?" >> $OUT/exits.txt
fi
stamp end
for w in $W14C $W14CV; do
  ( cd $w && git status --porcelain --untracked-files=no | wc -l ) | sed "s|^|dirty_after $(basename $w)=|" >> $OUT/dirty.txt
done
awk -F', ' '{if ($2 > m[$1]) m[$1] = $2} END {for (i in m) printf "gpu%s %s MiB\n", i, m[i]}' $OUT/smi.csv | sort > $OUT/peak-memory.txt
cat $OUT/exits.txt $OUT/tests.summary $OUT/peak-memory.txt $OUT/dirty.txt 2>/dev/null
echo done
