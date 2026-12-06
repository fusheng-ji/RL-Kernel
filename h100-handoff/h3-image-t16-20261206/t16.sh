#!/bin/bash
# T16: RFC #738 final_e2e_h3_image_cuda with the strict arms on FA4 (--attention fa4), one node of 4 H100,
# gate profile vllm-omni-tp4. T14's runner with one more option; ATT=h3_full runs T14 itself.
# Fill the variables below (see README.md), then run on an allocated node with 4 idle H100:
#   bash t16.sh            # all stages
#   STAGES="replay merge" bash t16.sh   # resume from a stage (each stage reads the earlier ones' files)
#
#   probe    GPU 0-2   FA4 in the three venvs (fa4_probe.py): loads, leaves the SDPA backends alone, same bytes
#   phase A  GPU 0     Diffusers: R/R first (writes the R bundles), R/P, P/P, P/R, then the repeats
#            GPU 1, 2  SGLang, one request per process: lane t2i_upscaled (GPU 1), lane edit_two_refs (GPU 2)
#                      (SGL_LANES=1: both lanes one after the other on GPU 1)
#            GPU 3     the final E2E and FA4 attention test files in the three venvs
#   phase B  GPU 0-3   vLLM-Omni DiT TP 4 + text-encoder TP 4: observe (P/P, R/P) x2, then strict (P/R, R/R) x2
#   phase C  GPU 0     replay of the SGLang strict arms (stack, torch 2.13)
#            GPU 1     replay of the vLLM-Omni TP4 strict arms on Grid(1, 1) (torch 2.14)
#            GPU 2     replay of the Diffusers strict arms in the vLLM-Omni venv (torch 2.14): R/R across builds
#            GPU 3     the stack's VAE decode of every engine arm
#   then     CPU       merge --profile vllm-omni-tp4 (gate and seal), verify (second process), start_diff
set -u
: "${W14:?worktree for torch 2.13 (built with E1)}" "${W14V:?worktree for torch 2.14 (built with VO)}"
: "${OUT:?results folder, e.g. <OUT>/T16}" "${THIS_DIR:?this handoff folder}"
: "${IMG:?MiniMax-H3-Image download}" "${IMGV:?vLLM-Omni serving view of IMG (T13-b)}"
: "${M:?SGLang model folder (T13-c)}" "${CKPT:?MiniMax-H3 checkpoint (text encoder)}"
: "${E1:?torch 2.13 env (build)}" "${V:?Diffusers 875373ac venv (T13-a)}" "${V13C:?SGLang venv (T13-c, with sgl-fa3)}"
: "${VO:?vLLM-Omni venv (T13-b)}" "${CUDA13:?CUDA 13.0 toolkit}"
STAGES=${STAGES:-"build probe test diffusers sglang vllm replay merge"}
SGL_LANES=${SGL_LANES:-2}
ATT=${ATT:-fa4}   # the strict transformer's attention in every strict arm and the R bundle
FIXTURES="t2i_upscaled edit_two_refs"
TOOL=tools/validation/models/h3_image_final_e2e.py
BUNDLES=$OUT/bundles
mkdir -p $OUT $BUNDLES
unset PYTORCH_CUDA_ALLOC_CONF   # never expandable segments: the TP collective shares its buffer by CUDA IPC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 MAX_JOBS=32 CUDA_HOME=$CUDA13
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers
export RL_KERNEL_H3_IMAGE_TEXT_ENCODER_ROOT=$CKPT
export VLLM_WORKER_MULTIPROC_METHOD=spawn
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
for w in $W14 $W14V; do
  ( cd $w && git status --porcelain --untracked-files=no | wc -l ) | sed "s|^|dirty_before $(basename $w)=|" >> $OUT/dirty.txt
done
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
free -g > $OUT/host-memory.txt
ext_check() {  # tree python
  ( cd $1 && PYTHONPATH=$1 $2 -c "import os, rl_engine._C as c, rl_engine._H3_C as h, torch; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$1')), h.h3_attention_build_info()['profile'], torch.__version__)" 2>&1 | grep '^ext ' )
}
if has build; then
  stamp build
  ( cd $W14 && CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $E1/bin/python setup.py build_ext --inplace > $OUT/build-213.log 2>&1; echo "build 2.13 exit=$?" >> $OUT/build-213.log ) &
  b1=$!
  ( cd $W14V && PATH=$VO/bin:$PATH CUDA_VISIBLE_DEVICES=2,3 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $VO/bin/python setup.py build_ext --inplace > $OUT/build-214.log 2>&1; echo "build 2.14 exit=$?" >> $OUT/build-214.log ) &
  b2=$!
  wait $b1 $b2
  { ext_check $W14 $V/bin/python | sed 's/^/diffusers-venv /'
    ext_check $W14 $V13C/bin/python | sed 's/^/sglang-venv /'
    ext_check $W14V $VO/bin/python | sed 's/^/vllm-omni-venv /'; } | tee $OUT/ext.txt
  [ "$(grep -c ' ext True h3-cuda-strict-v1 ' $OUT/ext.txt)" = 3 ] || { echo "BUILD FAILED: see ext.txt"; kill $smi; exit 1; }
fi
if has probe; then   # FA4 in the three venvs, before the long stages: stop here if one cannot run it
  stamp probe
  ( cd $W14 && PYTHONPATH=$W14 CUDA_VISIBLE_DEVICES=0 $V/bin/python $THIS_DIR/fa4_probe.py run $OUT/fa4-diffusers-venv.json > $OUT/fa4-diffusers-venv.log 2>&1 ) &
  p1=$!
  ( cd $W14 && PYTHONPATH=$W14 CUDA_VISIBLE_DEVICES=1 $V13C/bin/python $THIS_DIR/fa4_probe.py run $OUT/fa4-sglang-venv.json > $OUT/fa4-sglang-venv.log 2>&1 ) &
  p2=$!
  ( cd $W14V && PYTHONPATH=$W14V CUDA_VISIBLE_DEVICES=2 PATH=$VO/bin:$PATH $VO/bin/python $THIS_DIR/fa4_probe.py run $OUT/fa4-vllm-omni-venv.json > $OUT/fa4-vllm-omni-venv.log 2>&1 ) &
  p3=$!
  wait $p1 $p2 $p3
  $V/bin/python -I $THIS_DIR/fa4_probe.py compare $OUT/fa4-probe.json $OUT/fa4-diffusers-venv.json $OUT/fa4-sglang-venv.json $OUT/fa4-vllm-omni-venv.json > $OUT/fa4-probe.log 2>&1
  echo "fa4-probe exit=$?" > $OUT/fa4-probe.exit
  cat $OUT/fa4-probe.log
  if [ "$ATT" = fa4 ] && ! grep -q "exit=0" $OUT/fa4-probe.exit; then echo "FA4 PROBE FAILED: see fa4-probe.json"; kill $smi; exit 1; fi
fi
T="tests/models/minimax_h3_image/test_h3_image_final_e2e.py tests/models/minimax_h3/test_h3_fa4_attention.py"
pids=()
if has test; then
  stamp test
  ( cd $W14 && PYTHONPATH=$W14 CUDA_VISIBLE_DEVICES=3 $V/bin/python -m pytest -q -p no:cacheprovider -rs $T > $OUT/pytest-diffusers-venv.txt 2>&1; echo "pytest diffusers-venv exit=$?"
    PYTHONPATH=$W14 CUDA_VISIBLE_DEVICES=3 $V13C/bin/python -m pytest -q -p no:cacheprovider -rs $T > $OUT/pytest-sglang-venv.txt 2>&1; echo "pytest sglang-venv exit=$?"
    cd $W14V && PYTHONPATH=$W14V CUDA_VISIBLE_DEVICES=3 $VO/bin/python -m pytest -q -p no:cacheprovider -rs $T > $OUT/pytest-vllm-omni-venv.txt 2>&1; echo "pytest vllm-omni-venv exit=$?"
    tail -qn1 $OUT/pytest-*-venv.txt ) > $OUT/tests.summary 2>&1 &
  pids+=($!)
fi
if has diffusers; then
  stamp diffusers
  ( cd $W14 && mkdir -p $OUT/tmp-diffusers && PYTHONPATH=$W14 CUDA_VISIBLE_DEVICES=0 TMPDIR=$OUT/tmp-diffusers \
      $V/bin/python $TOOL diffusers --attention $ATT --root $IMG --text-encoder-root $CKPT --out $OUT/diffusers --bundles $BUNDLES > $OUT/diffusers.log 2>&1
    echo "diffusers exit=$?" > $OUT/diffusers.exit; rm -rf $OUT/tmp-diffusers ) &
  pids+=($!)
fi
sglang_one() {  # gpu fixture mode arm repeat
  local gpu=$1 f=$2 mode=$3 arm=$4 rep=$5
  local tag=$f-${arm/\//-}-r$rep tmp=/tmp/t16s$gpu   # short node-local TMPDIR: SGLang's IPC sockets
  mkdir -p $tmp
  ( cd $W14 && t0=$(date +%s)
    PYTHONPATH=$W14 TMPDIR=$tmp CUDA_VISIBLE_DEVICES=$gpu timeout 7200 $V13C/bin/python $TOOL sglang --mode $mode --attention $ATT \
      --model-path $M --root $IMG --fixtures $f --arms $arm --repeat-index $rep --tag $tag --master-port $((30005 + 100 * gpu)) \
      --out $OUT/sglang --bundles $BUNDLES < /dev/null > $OUT/sglang-$tag.log 2>&1
    echo "sglang-$tag exit=$? seconds=$(( $(date +%s) - t0 ))" >> $OUT/sglang.exit )
  rm -rf $tmp
}
sglang_lane() {  # gpu fixture: one process per request, P arms before R arms (R arms wait for the bundles)
  for rep in 0 1; do
    sglang_one $1 $2 observe P/P $rep
    sglang_one $1 $2 strict P/R $rep
    sglang_one $1 $2 observe R/P $rep
    sglang_one $1 $2 strict R/R $rep
  done
}
if has sglang; then
  stamp sglang
  if [ "$SGL_LANES" = 2 ]; then
    sglang_lane 1 t2i_upscaled & pids+=($!)
    sglang_lane 2 edit_two_refs & pids+=($!)
  else
    ( sglang_lane 1 t2i_upscaled; sglang_lane 1 edit_two_refs ) & pids+=($!)
  fi
fi
wait "${pids[@]}"   # not a bare wait: the nvidia-smi sampler never exits
if has vllm; then
  stamp vllm
  vllm_run() {  # name extra-args
    local name=$1; shift
    local tmp=/tmp/t16v$name; mkdir -p $tmp   # vLLM's distributed init segfaults with a long TMPDIR
    ( cd $W14V && PYTHONPATH=$W14V TMPDIR=$tmp CUDA_VISIBLE_DEVICES=0,1,2,3 PATH=$VO/bin:$PATH timeout 10800 \
        $VO/bin/python $TOOL vllm --root $IMGV --out $OUT/vllm_omni_tp4 --bundles $BUNDLES --tp 4 --text-encoder-tp 4 --attention $ATT "$@" \
        < /dev/null > $OUT/$name.log 2>&1
      echo "$name exit=$?" > $OUT/$name.exit )
    rm -rf $tmp
  }
  vllm_run vllm-tp4-observe --mode observe
  vllm_run vllm-tp4-strict --mode strict
fi
if has replay; then
  stamp replay
  rp=()
  ( cd $W14 && PYTHONPATH=$W14 CUDA_VISIBLE_DEVICES=0 $V/bin/python $TOOL replay --attention $ATT --root $IMG --out $OUT \
      --dirs sglang --loader stack --tag stack > $OUT/replay-stack.log 2>&1; echo "replay-stack exit=$?" > $OUT/replay-stack.exit ) &
  rp+=($!)
  ( cd $W14V && PYTHONPATH=$W14V CUDA_VISIBLE_DEVICES=1 PATH=$VO/bin:$PATH $VO/bin/python $TOOL replay --attention $ATT --root $IMGV --out $OUT \
      --dirs vllm_omni_tp4 --loader vllm --grid canonical --tag vllm-tp4 > $OUT/replay-vllm-tp4.log 2>&1; echo "replay-vllm-tp4 exit=$?" > $OUT/replay-vllm-tp4.exit ) &
  rp+=($!)
  ( cd $W14V && PYTHONPATH=$W14V CUDA_VISIBLE_DEVICES=2 PATH=$VO/bin:$PATH $VO/bin/python $TOOL replay --attention $ATT --root $IMGV --out $OUT \
      --dirs diffusers --loader vllm --tag stack-in-vllm-build > $OUT/replay-stack-in-vllm-build.log 2>&1; echo "replay-stack-in-vllm-build exit=$?" > $OUT/replay-stack-in-vllm-build.exit ) &
  rp+=($!)
  ( cd $W14 && PYTHONPATH=$W14 CUDA_VISIBLE_DEVICES=3 $V/bin/python $TOOL decode --root $IMG --out $OUT \
      --dirs sglang,vllm_omni_tp4 > $OUT/decode.log 2>&1; echo "decode exit=$?" > $OUT/decode.exit ) &
  rp+=($!)
  wait "${rp[@]}"
fi
kill $smi 2>/dev/null
if has merge; then
  stamp merge
  ( cd $W14 && PYTHONPATH=$W14 CUDA_VISIBLE_DEVICES= $V/bin/python $TOOL merge --out $OUT --profile vllm-omni-tp4 > $OUT/merge.log 2>&1; echo "merge exit=$?" > $OUT/merge.exit
    PYTHONPATH=$W14 CUDA_VISIBLE_DEVICES= $V/bin/python $TOOL verify --out $OUT > $OUT/verify.log 2>&1; echo "verify exit=$?" > $OUT/verify.exit
    CUDA_VISIBLE_DEVICES= $V/bin/python -I $THIS_DIR/start_diff.py $OUT $OUT/starts.json > $OUT/start_diff.log 2>&1; echo "start_diff exit=$?" > $OUT/start_diff.exit )
fi
stamp end
for w in $W14 $W14V; do
  ( cd $w && git status --porcelain --untracked-files=no | wc -l ) | sed "s|^|dirty_after $(basename $w)=|" >> $OUT/dirty.txt
done
cat $OUT/*.exit 2>/dev/null; cat $OUT/tests.summary 2>/dev/null
tail -n2 $OUT/merge.log $OUT/verify.log 2>/dev/null
awk -F', ' '{if ($2 > m[$1]) m[$1] = $2} END {for (i in m) printf "gpu%s %s MiB\n", i, m[i]}' $OUT/smi.csv | sort > $OUT/peak-memory.txt
cat $OUT/peak-memory.txt $OUT/dirty.txt
echo done
