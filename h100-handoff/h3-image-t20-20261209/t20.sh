#!/bin/bash
# T20: RFC #738 image_perf_closeout (#1030) at its head b83bdd64b, on one node of 4 H100. T17 ran the head before
# three commits: 1de92b922 (lora_gemm option, default unchanged), 2f115e84a (AdaLN tables kept per timestep set,
# same bytes on B200) and b83bdd64b (the rollout turns the text encoder's cuDNN SDPA off and reads it back).
# T17's tree (95039b3eb, built by T17) is the control. Nothing is installed.
#   bash t20.sh
#   STAGES="rollout compare" bash t20.sh   # resume
#
#   build    <W20> with <VO> (GPU 0,1); <W17> is used as T17 built it
#   test     GPU 0-3  the three test files the commits change, at <W20>
#   rollout  the strict rollout of T17 / T17b (4 prompts x 4, DiT TP 2, text encoder TP 2, --keep-steps):
#              <W20> runs the tool as it is (its default is now cuDNN SDPA off);
#              <W17> runs it through T17b's encoder_rollout.py --cudnn-sdp off.
#            per attention (h3_full, then fa4), two rounds on swapped GPU pairs:
#              round 1  GPU 0,1 <W20>   GPU 2,3 <W17>        round 2  GPU 0,1 <W17>   GPU 2,3 <W20>
#   compare  gate, per attention: the four captures are equal tensor for tensor, and every rank of every run
#            reads back cudnn_sdp False (<W20>: rollout.json; <W17>: encoder.json)
set -u
: "${W20:?worktree at b83bdd64b}" "${W17:?worktree of T17 at 95039b3eb, built by T17}"
: "${OUT:?results folder, e.g. <OUT>/T20}" "${THIS_DIR:?this handoff folder}"
: "${IMG:?MiniMax-H3-Image download (T6)}" "${IMGV:?vLLM-Omni serving view of IMG (T13-b)}"
: "${VO:?vLLM-Omni 6039984e venv (T13-b)}" "${CUDA13:?CUDA 13.0 toolkit}"
STAGES=${STAGES:-"build test rollout compare"}
HEAD20=b83bdd64b144a5339e915baa98be788be7ad27a5 HEAD17=95039b3eb3c412479d44b047577b5fccd7282f1d
T17B_DIR=$THIS_DIR/../h3-image-t17b-20261208
PROMPTS=$THIS_DIR/../h3-image-t17-20261208/reference/train.parquet
TOOL=tools/validation/models/h3_image_rl_components.py
PY=$VO/bin/python
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF   # never expandable segments: the TP collective shares its buffer by CUDA IPC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 MAX_JOBS=32 CUDA_HOME=$CUDA13 PATH=$VO/bin:$PATH
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers
export VLLM_WORKER_MULTIPROC_METHOD=spawn
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
[ "$(git -C $W20 rev-parse HEAD)" = $HEAD20 ] && [ "$(git -C $W17 rev-parse HEAD)" = $HEAD17 ] \
  || { echo "W20 must be at $HEAD20 and W17 at $HEAD17"; exit 1; }
for w in $W20 $W17; do git -C $w status --porcelain --untracked-files=no | wc -l | sed "s|^|dirty_before $(basename $w)=|"; done >> $OUT/dirty.txt
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
ext() {  # tree: one line on the extension that tree imports
  (cd $1 && PYTHONPATH=$1 $PY -c "import os, rl_engine._C as c, rl_engine._H3_C as h, torch, vllm; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$1')), h.h3_attention_build_info()['profile'], torch.__version__, 'vllm', vllm.__version__)" 2>&1 | tail -n 1)
}

if has build; then
  stamp build
  (cd $W20 && CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $PY setup.py build_ext --inplace > $OUT/build.log 2>&1)
  echo "build exit=$?" >> $OUT/build.log
fi
{ ext $W20 | sed 's/^ext/ext-t20/'; ext $W17 | sed 's/^ext/ext-t17/'; } > $OUT/ext.txt
cat $OUT/ext.txt
[ "$(grep -c '^ext-t\(20\|17\) True h3-cuda-strict-v1 ' $OUT/ext.txt)" = 2 ] || { echo "a tree does not import its own built extension: see ext.txt"; kill $smi; exit 1; }

if has test; then
  stamp test
  (cd $W20 && CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=$W20 $PY -m pytest -q -p no:cacheprovider -rs \
    tests/models/minimax_h3_image/test_h3_image_parallel.py tests/models/minimax_h3_image/test_h3_image_lora_gate.py \
    tests/models/minimax_h3_image/test_h3_image_rl_components.py > $OUT/pytest.txt 2>&1)
  echo "pytest exit=$?" >> $OUT/pytest.txt
fi

rollout() {  # attention tree(t20|t17) gpus
  local att=$1 tree=$2 gpus=$3 w tmp rc attempt name cmd
  w=$([ $tree = t20 ] && echo $W20 || echo $W17)
  name=$att/$tree-${gpus/,/}
  mkdir -p $OUT/$att
  if [ $tree = t20 ]; then cmd=($PY $w/$TOOL rollout); else cmd=($PY $T17B_DIR/encoder_rollout.py --cudnn-sdp off --tool $w/$TOOL --); fi
  for attempt in 1 2; do
    tmp=$(mktemp -d /tmp/t20XXXX)   # short and node-local: vLLM's distributed init fails on a long TMPDIR
    (cd $w && TMPDIR=$tmp CUDA_VISIBLE_DEVICES=$gpus PYTHONPATH=$w timeout 3600 "${cmd[@]}" \
      --root $IMGV --prompts $PROMPTS --first-prompt 0 --num-prompts 4 --n 4 --tp 2 --text-encoder-tp 2 \
      --mode strict --rounds 1 --keep-steps --attention $att --out $OUT/$name < /dev/null > $OUT/$name.log 2>&1)
    rc=$?; rm -rf $tmp
    # one retry when engine start-up loses its /dev/shm semaphores (seen on B200 when another job ends)
    [ $rc != 0 ] && [ $attempt = 1 ] && grep -q "SemLock._rebuild" $OUT/$name.log || break
    mv $OUT/$name.log $OUT/$name.attempt1.log
  done
  echo "$name exit=$rc" >> $OUT/exits.txt
}
pair() {  # attention tree-on-0,1 tree-on-2,3
  rollout $1 $2 0,1 & local a=$!
  rollout $1 $3 2,3 & local b=$!
  wait $a $b
}
if has rollout; then
  for att in h3_full fa4; do
    stamp rollout-$att
    pair $att t20 t17
    pair $att t17 t20
  done
fi

if has compare; then
  stamp compare
  for att in h3_full fa4; do
    d=$OUT/$att
    # <W20>'s tool records its own setting and every rank's readback in rollout.json: give the comparator
    # the same encoder.json that encoder_rollout.py writes for <W17>
    $PY -I $THIS_DIR/readback.py $d/t20-01 $d/t20-23 > $OUT/readback-$att.log 2>&1
    $PY -I $T17B_DIR/encoder_compare.py $OUT/compare-$att.json --gate $d/t20-01 $d/t20-23 $d/t17-23 $d/t17-01 \
      > $OUT/compare-$att.log 2>&1
    echo "compare-$att exit=$?" >> $OUT/exits.txt
  done
fi
stamp end
kill $smi 2>/dev/null
awk -F', ' '{if ($2>m[$1]) m[$1]=$2} END {for (i in m) printf "gpu%s_peak_MiB %s\n", i, m[i]}' $OUT/smi.csv | sort > $OUT/peak-memory.txt
for w in $W20 $W17; do git -C $w status --porcelain --untracked-files=no | wc -l | sed "s|^|dirty_after $(basename $w)=|"; done >> $OUT/dirty.txt
cat $OUT/exits.txt
