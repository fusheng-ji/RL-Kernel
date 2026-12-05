#!/bin/bash
# T14d: the text-encoder fix for T14 (#895) failure 2, on one node of 4 H100. See README.md.
#   bash t14d.sh                      # all stages
#   STAGES="cost compare" bash t14d.sh  # resume (each stage reads the earlier ones' files)
#
#   build    _C in <W14D> with VO (torch 2.14)
#   tests    GPU 0      the final_e2e and encoder-diagnostic tests (VO venv)
#   encoder  GPU 0-3    vLLM-Omni DiT TP 4 + text encoder TP 4, t2i_upscaled, one request per process,
#                       with the text-encoder diagnostic: observe P/P, strict P/R, observe P/P, strict P/R
#                       (T14b's encoder stage, now with the text encoder off cuDNN SDPA)
#   cost     CPU        prompt_embeds against T14b's processes and T14b's Diffusers bundle (if T14B_OUT is set)
#   compare  CPU        summary.json
set -u
: "${W14D:?worktree (built with VO)}" "${OUT:?results folder, e.g. <OUT>/T14d}" "${THIS_DIR:?this handoff folder}"
: "${IMGV:?vLLM-Omni serving view of IMG (T13-b)}" "${CKPT:?MiniMax-H3 checkpoint (text encoder)}"
: "${VO:?vLLM-Omni venv (T13-b)}" "${CUDA13:?CUDA 13.0 toolkit}"
T14B_OUT=${T14B_OUT:-}   # optional: T14b's output folder on this node (bundles/ and c/*/arms/*.start.safetensors)
STAGES=${STAGES:-"build tests encoder cost compare"}
TOOL=tools/validation/models/h3_image_final_e2e.py
BUNDLES=$OUT/bundles
mkdir -p $OUT $BUNDLES
unset PYTORCH_CUDA_ALLOC_CONF   # never expandable segments
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 MAX_JOBS=32 CUDA_HOME=$CUDA13
export RL_KERNEL_H3_IMAGE_TEXT_ENCODER_ROOT=$CKPT
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
( cd $W14D && git status --porcelain --untracked-files=no | wc -l ) | sed "s|^|dirty_before W14D=|" >> $OUT/dirty.txt
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
free -g > $OUT/host-memory.txt
if has build; then
  stamp build
  ( cd $W14D && PATH=$VO/bin:$PATH CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $VO/bin/python setup.py build_ext --inplace > $OUT/build.log 2>&1; echo "build exit=$?" >> $OUT/build.log )
  ( cd $W14D && PYTHONPATH=$W14D $VO/bin/python -c "import os, rl_engine._C as c, rl_engine._H3_C as h, torch, triton; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$W14D')), h.h3_attention_build_info()['profile'], torch.__version__, 'triton', triton.__version__)" 2>&1 | grep '^ext ' ) | tee $OUT/ext.txt
  grep -q ' ext True h3-cuda-strict-v1 ' <(sed 's/^/ /' $OUT/ext.txt) || { echo "BUILD FAILED: see ext.txt"; kill $smi; exit 1; }
fi
if has tests; then
  stamp tests
  T="tests/models/minimax_h3_image/test_h3_image_final_e2e.py tests/models/minimax_h3_image/test_h3_image_encoder_diag.py"
  ( cd $W14D && PYTHONPATH=$W14D CUDA_VISIBLE_DEVICES=0 $VO/bin/python -m pytest -q -p no:cacheprovider -rs $T > $OUT/pytest-vllm-omni-venv.txt 2>&1
    echo "pytest vllm-omni-venv exit=$?"; tail -n1 $OUT/pytest-vllm-omni-venv.txt ) > $OUT/tests.summary 2>&1
fi
if has encoder; then
  stamp encoder
  encoder_run() {  # name mode arm
    local name=$1 mode=$2 arm=$3 tmp=/tmp/t14d$1   # vLLM's distributed init segfaults with a long TMPDIR
    mkdir -p $tmp
    ( cd $W14D && RLK_DIAG_ENCODER=1 PYTHONPATH=$W14D TMPDIR=$tmp CUDA_VISIBLE_DEVICES=0,1,2,3 PATH=$VO/bin:$PATH timeout 3600 \
        $VO/bin/python $TOOL vllm --root $IMGV --out $OUT/c/$name --bundles $BUNDLES --tp 4 --text-encoder-tp 4 \
        --mode $mode --arms $arm --repeats 1 --fixtures t2i_upscaled < /dev/null > $OUT/c/$name.log 2>&1
      echo "encoder-$name exit=$?" >> $OUT/exits.txt )
    rm -rf $tmp
  }
  mkdir -p $OUT/c
  encoder_run observe-1 observe P/P
  encoder_run strict-1 strict P/R
  encoder_run observe-2 observe P/P
  encoder_run strict-2 strict P/R
fi
kill $smi 2>/dev/null
if has cost; then
  stamp cost
  ( cd $W14D && CUDA_VISIBLE_DEVICES= $VO/bin/python $THIS_DIR/cost.py $OUT "$T14B_OUT" > $OUT/cost.log 2>&1; echo "cost exit=$?" >> $OUT/exits.txt )
fi
if has compare; then
  stamp compare
  $VO/bin/python -I $THIS_DIR/t14d_compare.py $OUT > $OUT/compare.log 2>&1
  echo "compare exit=$?" >> $OUT/exits.txt
fi
stamp end
( cd $W14D && git status --porcelain --untracked-files=no | wc -l ) | sed "s|^|dirty_after W14D=|" >> $OUT/dirty.txt
awk -F', ' '{if ($2 > m[$1]) m[$1] = $2} END {for (i in m) printf "gpu%s %s MiB\n", i, m[i]}' $OUT/smi.csv | sort > $OUT/peak-memory.txt
cat $OUT/exits.txt $OUT/tests.summary $OUT/peak-memory.txt $OUT/dirty.txt 2>/dev/null
echo done
