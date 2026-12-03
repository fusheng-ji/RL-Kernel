#!/bin/bash
# T15: RFC #738 image_perf_closeout on one node of 4 H100: FA4 for the H3-Image grid.
# Fill the variables below (see README.md), then run on an allocated node with 4 idle H100:
#   bash t15.sh                        # all stages
#   STAGES="profile candidates" bash t15.sh   # resume (each stage reads the earlier ones' files)
#
#   build       _C in <W15> with the vLLM-Omni venv (torch 2.14)
#   rr          R/R on the verl-omni recipe workload (512 x 512, 2 engines x 4 prompts x 4 samples, one after
#               the other): strict rollout (vLLM-Omni DiT TP 2, --keep-steps), then the actor replay of every
#               saved step (torchrun 2, Grid(1, 1) per rank), bitwise
#                 GPU 0, 1  attention h3_full (#553, today's default)
#                 GPU 2, 3  attention fa4 (FA4 deterministic, the new option)
#   profile     GPU time per operator of the strict image transformer, one GPU each:
#                 GPU 0  h3_full     GPU 1  fa4
#               cases: rl (step 0 of a request captured by the h3_full rollout) and three #888 fixtures
#   candidates  GPU 2  the attention candidates (#889's tool) at the image row counts, 56 and 14 heads
#   test        GPU 3  the changed test files
#   GPUS=2 (a 2-GPU node; how the B200 reference ran): both rr lanes on GPU 0, 1 one after the other; then
#               the two profiles on GPU 0 and 1; then candidates on GPU 0 next to the tests on GPU 1
set -u
: "${W15:?worktree at the T15 commit}" "${OUT:?results folder, e.g. <OUT>/T15}" "${THIS_DIR:?this handoff folder}"
: "${IMG:?MiniMax-H3-Image download with transformer_diffusers/ (T6)}" "${IMGV:?vLLM-Omni serving view of IMG (T13-b)}"
: "${REF:?#888 one-GPU reference folder written by T13-f-a (<OUT>/T13/f/reference)}"
: "${VO:?vLLM-Omni 6039984e venv (T13-b)}" "${CUDA13:?CUDA 13.0 toolkit}"
STAGES=${STAGES:-"build rr profile candidates test"}
FIXTURES=${FIXTURES:-"t2i_square_2048,t2i_uhd_16x9,edit_example"}
TRAIN_CASES=${TRAIN_CASES:-"rl,t2i_square_2048"}
SEQS=${SEQS:-"276 4409 8473 18867"}
GPUS=${GPUS:-4}
if [ "$GPUS" = 2 ]; then LANE_B=0,1; CAND_GPU=0; TEST_GPU=1; else LANE_B=2,3; CAND_GPU=2; TEST_GPU=3; fi
TOOL=tools/validation/models/h3_image_rl_components.py
PY=$VO/bin/python
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF   # never expandable segments: the TP collective shares its buffer by CUDA IPC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 MAX_JOBS=32 CUDA_HOME=$CUDA13 PATH=$VO/bin:$PATH
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONPATH=$W15
cd $W15
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
git status --porcelain --untracked-files=no | wc -l | sed 's/^/dirty_before=/' >> $OUT/dirty.txt
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
free -g > $OUT/host-memory.txt

if has build; then
  stamp build
  CUDA_VISIBLE_DEVICES=0 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $PY setup.py build_ext --inplace > $OUT/build.log 2>&1
  echo "build exit=$?" >> $OUT/exits.txt
  $PY -c "import os, rl_engine._C as c, rl_engine._H3_C as h, torch, vllm; from vllm.vllm_flash_attn.cute.interface import flash_attn_func; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$W15')), h.h3_attention_build_info()['profile'], torch.__version__, 'vllm', vllm.__version__, 'fa4 import ok')" 2>&1 | tail -1 | tee $OUT/ext.txt
  grep -q '^ext True h3-cuda-strict-v1 ' $OUT/ext.txt || { echo "BUILD OR FA4 IMPORT FAILED: see ext.txt and build.log"; kill $smi; exit 1; }
fi

rollout() {  # attention gpus first name
  local att=$1 gpus=$2 first=$3 name=$4 tmp rc attempt
  for attempt in 1 2; do
    tmp=$(mktemp -d /tmp/t15XXXX)   # short and node-local: vLLM's distributed init fails on a long TMPDIR
    TMPDIR=$tmp CUDA_VISIBLE_DEVICES=$gpus timeout 3600 $PY $TOOL rollout --root $IMGV \
      --prompts $THIS_DIR/reference/train.parquet --first-prompt $first --num-prompts 4 --n 4 \
      --tp 2 --text-encoder-tp 2 --mode strict --rounds 1 --keep-steps --attention $att \
      --out $OUT/rr-$att/$name < /dev/null > $OUT/rr-$att/$name.log 2>&1
    rc=$?; rm -rf $tmp
    # one retry when engine start-up loses its /dev/shm semaphores (seen on B200 when another job ends)
    [ $rc != 0 ] && [ $attempt = 1 ] && grep -q "SemLock._rebuild" $OUT/rr-$att/$name.log || break
    mv $OUT/rr-$att/$name.log $OUT/rr-$att/$name.attempt1.log
  done
  echo "rr-$att $name exit=$rc" >> $OUT/exits.txt
}
lane() {  # attention gpus port
  local att=$1 gpus=$2 port=$3
  mkdir -p $OUT/rr-$att
  rollout $att $gpus 0 rollout-strict-a
  rollout $att $gpus 4 rollout-strict-b
  CUDA_VISIBLE_DEVICES=$gpus timeout 5400 $PY -m torch.distributed.run --standalone --nproc_per_node=2 \
    --master-port=$port $TOOL consistency --root $IMG \
    --captures $OUT/rr-$att/rollout-strict-a,$OUT/rr-$att/rollout-strict-b --attention $att \
    --out $OUT/rr-$att/consistency < /dev/null > $OUT/rr-$att/consistency.log 2>&1
  echo "rr-$att consistency exit=$?" >> $OUT/exits.txt
}
if has rr; then
  stamp rr
  if [ "$GPUS" = 2 ]; then
    lane h3_full 0,1 29611
    lane fa4 $LANE_B 29622
  else
    lane h3_full 0,1 29611 & l1=$!
    lane fa4 $LANE_B 29622 & l2=$!
    wait $l1 $l2
  fi
  stamp rr-end
fi

CAP=$OUT/rr-h3_full/rollout-strict-a/tensors.pt
profile() {  # attention gpu
  CUDA_VISIBLE_DEVICES=$2 timeout 7200 $PY tools/validation/models/h3_image_profile.py --root $IMG --capture $CAP \
    --reference $REF --cases rl,$FIXTURES --train-cases $TRAIN_CASES --attention $1 \
    --out $OUT/profile-$1 < /dev/null > $OUT/profile-$1.log 2>&1
  echo "profile-$1 exit=$?" >> $OUT/exits.txt
}
candidates() {
  for seq in $SEQS; do
    CUDA_VISIBLE_DEVICES=$CAND_GPU timeout 3600 $PY tools/validation/models/h3_attention_candidates.py --seq $seq \
      --heads-full 56 --heads-local 56,14 --repeats 5 --out $OUT/candidates-$seq < /dev/null > $OUT/candidates-$seq.log 2>&1
    echo "candidates-$seq exit=$?" >> $OUT/exits.txt
  done
}
tests() {
  CUDA_VISIBLE_DEVICES=$TEST_GPU timeout 3600 $PY -m pytest -q -p no:cacheprovider -rs \
    tests/models/minimax_h3/test_h3_fa4_attention.py tests/models/minimax_h3/test_h3_attention_candidates_tool.py \
    tests/models/minimax_h3/test_h3_omni_model.py tests/models/minimax_h3_image/test_h3_image_omni_rollout.py \
    tests/models/minimax_h3_image/test_h3_image_rl_components.py > $OUT/pytest.txt 2>&1
  echo "test exit=$?" >> $OUT/exits.txt
  tail -1 $OUT/pytest.txt > $OUT/tests.summary
}
stamp phase-b
pids=()
if has profile; then
  [ -f $CAP ] || { echo "profile needs $CAP from stage rr"; kill $smi; exit 1; }
  profile h3_full 0 & pids+=($!)
  profile fa4 1 & pids+=($!)
fi
if [ "$GPUS" = 2 ] && [ ${#pids[@]} -gt 0 ]; then wait "${pids[@]}"; pids=(); fi
if has candidates; then candidates & pids+=($!); fi
if has test; then tests & pids+=($!); fi
[ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
stamp end
kill $smi 2>/dev/null
awk -F', ' '{if ($2>m[$1]) m[$1]=$2} END {for (i in m) printf "gpu%s_peak_MiB %s\n", i, m[i]}' $OUT/smi.csv | sort > $OUT/peak-memory.txt
git status --porcelain --untracked-files=no | wc -l | sed 's/^/dirty_after=/' >> $OUT/dirty.txt
cat $OUT/exits.txt
