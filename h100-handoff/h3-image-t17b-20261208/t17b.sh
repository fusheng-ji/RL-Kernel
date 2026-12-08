#!/bin/bash
# T17b: why T17's rollout differs from T15's on H100 (results/T17/rollout-vs-t15.json: every capture differs
# from prompt_embeds on, i.e. from the text encoder's output). Claim under test: the vLLM-Omni text encoder
# runs its attention with cuDNN SDPA, which picks its plan per process, and that is the only difference
# between the two trees' rollouts. Both trees are T17's, already built; nothing is built or installed.
#   bash t17b.sh
#
#   off   the strict rollout (as T17's rollout-strict-a: 4 prompts x 4, DiT TP 2, text encoder TP 2,
#         --keep-steps) with text_encoder_cudnn_sdp=False, each tree twice on swapped GPU pairs:
#           round 1  GPU 0,1 <W15>   GPU 2,3 <W17>        round 2  GPU 0,1 <W17>   GPU 2,3 <W15>
#         for attention h3_full, then the same two rounds for fa4
#   on    control, cuDNN SDPA on (the default, as in T15 and T17): GPU 0,1 <W15>, GPU 2,3 <W17>, h3_full
#   compare
#         gate, per attention: the four "off" captures are equal tensor for tensor, and every rank of every
#         "off" run reads back cudnn_sdp False
#         reported only: "on" <W15> vs <W17>, "on" vs T15's and T17's own captures, "off" vs "on"
set -u
: "${W17:?T17's worktree (feat/h3-image-grid-speed 95039b3eb, built by T17)}"
: "${W15:?T15's worktree (feat/h3-image-perf-closeout 1a593a246, built by T15)}"
: "${OUT:?results folder, e.g. <OUT>/T17b}" "${THIS_DIR:?this handoff folder}"
: "${IMG:?MiniMax-H3-Image download (T6)}" "${IMGV:?vLLM-Omni serving view of IMG (T13-b)}"
: "${VO:?vLLM-Omni 6039984e venv (T13-b)}"
T17OUT=${T17OUT:-}   # optional: T17's results folder (rr-*/rollout-strict-a/tensors.pt)
T15OUT=${T15OUT:-}   # optional: T15's results folder
STAGES=${STAGES:-"off on compare"}
HEAD17=95039b3eb3c412479d44b047577b5fccd7282f1d HEAD15=1a593a2468bcc3e75f2d2b3f60649a8780f1c0c7
TOOL=tools/validation/models/h3_image_rl_components.py
PY=$VO/bin/python
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF   # never expandable segments: the TP collective shares its buffer by CUDA IPC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 PATH=$VO/bin:$PATH
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers
export VLLM_WORKER_MULTIPROC_METHOD=spawn
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
[ "$(git -C $W17 rev-parse HEAD)" = $HEAD17 ] && [ "$(git -C $W15 rev-parse HEAD)" = $HEAD15 ] \
  || { echo "W17 must be at $HEAD17 and W15 at $HEAD15"; exit 1; }
for w in $W15 $W17; do git -C $w status --porcelain --untracked-files=no | wc -l | sed "s|^|dirty_before $(basename $w)=|"; done >> $OUT/dirty.txt
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
ext() {  # tree: one line on the extension that tree imports
  (cd $1 && PYTHONPATH=$1 $PY -c "import os, rl_engine._C as c, rl_engine._H3_C as h, torch, vllm; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$1')), h.h3_attention_build_info()['profile'], torch.__version__, 'vllm', vllm.__version__)" 2>&1 | tail -n 1)
}
{ ext $W15 | sed 's/^ext/ext-t15/'; ext $W17 | sed 's/^ext/ext-t17/'; } | tee $OUT/ext.txt
[ "$(grep -c '^ext-t1[57] True h3-cuda-strict-v1 ' $OUT/ext.txt)" = 2 ] || { echo "a tree does not import its own built extension: see ext.txt"; kill $smi; exit 1; }

rollout() {  # sdp(on|off) attention tree(t15|t17) gpus
  local sdp=$1 att=$2 tree=$3 gpus=$4 w tmp rc attempt name
  w=$([ $tree = t15 ] && echo $W15 || echo $W17)
  name=$sdp-$att/$tree-${gpus/,/}
  mkdir -p $OUT/$sdp-$att
  for attempt in 1 2; do
    tmp=$(mktemp -d /tmp/t17bXXXX)   # short and node-local: vLLM's distributed init fails on a long TMPDIR
    (cd $w && TMPDIR=$tmp CUDA_VISIBLE_DEVICES=$gpus PYTHONPATH=$w timeout 3600 $PY $THIS_DIR/encoder_rollout.py \
      --cudnn-sdp $sdp --tool $w/$TOOL -- --root $IMGV --prompts $THIS_DIR/../h3-image-t17-20261208/reference/train.parquet \
      --first-prompt 0 --num-prompts 4 --n 4 --tp 2 --text-encoder-tp 2 --mode strict --rounds 1 --keep-steps \
      --attention $att --out $OUT/$name < /dev/null > $OUT/$name.log 2>&1)
    rc=$?; rm -rf $tmp
    # one retry when engine start-up loses its /dev/shm semaphores (seen on B200 when another job ends)
    [ $rc != 0 ] && [ $attempt = 1 ] && grep -q "SemLock._rebuild" $OUT/$name.log || break
    mv $OUT/$name.log $OUT/$name.attempt1.log
  done
  echo "$name exit=$rc" >> $OUT/exits.txt
}
pair() {  # sdp attention tree-on-0,1 tree-on-2,3
  rollout $1 $2 $3 0,1 & local a=$!
  rollout $1 $2 $4 2,3 & local b=$!
  wait $a $b
}
if has off; then
  for att in h3_full fa4; do
    stamp off-$att
    pair off $att t15 t17
    pair off $att t17 t15
  done
fi
if has on; then
  stamp on
  pair on h3_full t15 t17
fi
if has compare; then
  stamp compare
  for att in h3_full fa4; do
    d=$OUT/off-$att
    info=()
    [ -d $OUT/on-h3_full ] && [ $att = h3_full ] && info+=(
      "on_t15_vs_on_t17=$OUT/on-h3_full/t15-01:$OUT/on-h3_full/t17-23"
      "off_t17_vs_on_t17=$d/t17-23:$OUT/on-h3_full/t17-23")
    [ -n "$T15OUT" ] && [ -d $OUT/on-h3_full ] && [ $att = h3_full ] && info+=("on_t15_vs_T15=$OUT/on-h3_full/t15-01:$T15OUT/rr-h3_full/rollout-strict-a")
    [ -n "$T17OUT" ] && [ -d $OUT/on-h3_full ] && [ $att = h3_full ] && info+=("on_t17_vs_T17=$OUT/on-h3_full/t17-23:$T17OUT/rr-h3_full/rollout-strict-a")
    $PY -I $THIS_DIR/encoder_compare.py $OUT/compare-$att.json --gate $d/t15-01 $d/t17-23 $d/t17-01 $d/t15-23 \
      --info "${info[@]}" > $OUT/compare-$att.log 2>&1
    echo "compare-$att exit=$?" >> $OUT/exits.txt
  done
fi
stamp end
kill $smi 2>/dev/null
awk -F', ' '{if ($2>m[$1]) m[$1]=$2} END {for (i in m) printf "gpu%s_peak_MiB %s\n", i, m[i]}' $OUT/smi.csv | sort > $OUT/peak-memory.txt
for w in $W15 $W17; do git -C $w status --porcelain --untracked-files=no | wc -l | sed "s|^|dirty_after $(basename $w)=|"; done >> $OUT/dirty.txt
cat $OUT/exits.txt
