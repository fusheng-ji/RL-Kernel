#!/bin/bash
# T17: RFC #738 image_perf_closeout step 2 on one node of 4 H100: the grid speed stack (test-h3 sync, the
# video stack's same-bytes grid commits, a frozen base without weight gradients) at the image head.
# Fill the variables below (see README.md), then run on an allocated node with 4 idle H100:
#   bash t17.sh                           # all stages
#   STAGES="profile test" bash t17.sh     # resume (each stage reads the earlier ones' files)
#
#   build    _C in <W17> with the vLLM-Omni venv (torch 2.14); <W17S> (the sync-only commit, same native
#            sources) takes a copy of the two extension files
#   rr       R/R on the verl-omni recipe workload, as T15: strict rollout (vLLM-Omni DiT TP 2, --keep-steps),
#            then the actor replay of every saved step (torchrun 2, Grid(1, 1) per rank), bitwise
#              GPU 0, 1  attention h3_full        GPU 2, 3  attention fa4
#   probe    Grid(1, 1) digests (forward, old_log_prob, training output, LoRA gradients) of one captured
#            request and one #888 fixture, in each tree, then their comparison:
#              GPU 0  <W17> head      GPU 1  <W17S> sync only      GPU 2  <W15> T15's head (optional)
#            and, with T15OUT set, this run's rollout tensors against T15's
#   profile  GPU time per operator of the strict image transformer at the head: GPU 0 h3_full, GPU 1 fa4
#   test     GPU 2     T15's test files, then GPU 2, 3 the files this stack adds or changes
#   quack    GPU 2  quack's GEMM against the grid's Triton launches on this GPU (reported, not a gate;
#            skipped when quack is not installed)
set -u
: "${W17:?worktree at the T17 head}" "${W17S:?worktree at the sync-only commit}" "${OUT:?results folder, e.g. <OUT>/T17}"
: "${THIS_DIR:?this handoff folder}" "${IMG:?MiniMax-H3-Image download with transformer_diffusers/ (T6)}"
: "${IMGV:?vLLM-Omni serving view of IMG (T13-b)}" "${REF:?#888 one-GPU reference folder (<OUT>/T13/f/reference)}"
: "${VO:?vLLM-Omni 6039984e venv (T13-b)}" "${CUDA13:?CUDA 13.0 toolkit}"
W15=${W15:-}         # optional: T15's worktree (feat/h3-image-perf-closeout 1a593a246), built by T15
T15OUT=${T15OUT:-}   # optional: T15's results folder, if its rr-*/rollout-strict-*/tensors.pt are still there
STAGES=${STAGES:-"build rr probe profile test quack"}
FIXTURES=${FIXTURES:-"t2i_square_2048,t2i_uhd_16x9,edit_example"}
TRAIN_CASES=${TRAIN_CASES:-"rl,t2i_square_2048"}
HEAD=95039b3eb3c412479d44b047577b5fccd7282f1d SYNC=4cb72583f56f909b2b02d50e408ec4844d1492ea
TOOL=tools/validation/models/h3_image_rl_components.py
PY=$VO/bin/python
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF   # never expandable segments: the TP collective shares its buffer by CUDA IPC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 MAX_JOBS=32 CUDA_HOME=$CUDA13 PATH=$VO/bin:$PATH
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONPATH=$W17
cd $W17
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
[ "$(git -C $W17 rev-parse HEAD)" = $HEAD ] && [ "$(git -C $W17S rev-parse HEAD)" = $SYNC ] \
  || { echo "W17 must be at $HEAD and W17S at $SYNC"; exit 1; }
git status --porcelain --untracked-files=no | wc -l | sed 's/^/dirty_before=/' >> $OUT/dirty.txt
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
free -g > $OUT/host-memory.txt
ext() {  # tree: one line on the extension that tree imports
  (cd $1 && PYTHONPATH=$1 $PY -c "import os, rl_engine._C as c, rl_engine._H3_C as h, torch, vllm; from vllm.vllm_flash_attn.cute.interface import flash_attn_func; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$1')), h.h3_attention_build_info()['profile'], torch.__version__, 'vllm', vllm.__version__, 'fa4 import ok')" 2>&1 | tail -n 1)
}

if has build; then
  stamp build
  CUDA_VISIBLE_DEVICES=0 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $PY setup.py build_ext --inplace > $OUT/build.log 2>&1
  echo "build exit=$?" >> $OUT/exits.txt
  ext $W17 | tee $OUT/ext.txt
  grep -q '^ext True h3-cuda-strict-v1 ' $OUT/ext.txt || { echo "BUILD OR FA4 IMPORT FAILED: see ext.txt and build.log"; kill $smi; exit 1; }
  # the sync-only commit has the head's native sources, so it runs the head's extension files
  git -C $W17 diff --quiet $SYNC $HEAD -- csrc setup.py build_tools || { echo "native sources differ between the two commits"; kill $smi; exit 1; }
  cp $W17/rl_engine/_C.*.so $W17/rl_engine/_H3_C.*.so $W17S/rl_engine/
  ext $W17S | sed 's/^ext/ext-sync/' | tee -a $OUT/ext.txt
  [ -n "$W15" ] && ext $W15 | sed 's/^ext/ext-t15/' | tee -a $OUT/ext.txt
fi

rollout() {  # attention gpus first name
  local att=$1 gpus=$2 first=$3 name=$4 tmp rc attempt
  for attempt in 1 2; do
    tmp=$(mktemp -d /tmp/t17XXXX)   # short and node-local: vLLM's distributed init fails on a long TMPDIR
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
  lane h3_full 0,1 29711 & l1=$!
  lane fa4 2,3 29722 & l2=$!
  wait $l1 $l2
  stamp rr-end
fi

CAP=$OUT/rr-h3_full/rollout-strict-a/tensors.pt
probe() {  # name tree gpu
  (cd $2 && CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$2 timeout 4000 $PY $THIS_DIR/grid_probe.py run --root $IMG \
    --capture $CAP --reference $REF --out $OUT/probe-$1.json < /dev/null > $OUT/probe-$1.log 2>&1)
  echo "probe-$1 exit=$?" >> $OUT/exits.txt
}
if has probe; then
  stamp probe
  [ -f $CAP ] || { echo "probe needs $CAP from stage rr"; kill $smi; exit 1; }
  pids=()
  probe head $W17 0 & pids+=($!)
  probe sync $W17S 1 & pids+=($!)
  if [ -n "$W15" ]; then probe t15 $W15 2 & pids+=($!); fi
  wait "${pids[@]}"
  base=(); [ -n "$W15" ] && base=(--base $OUT/probe-t15.json)
  $PY -I $THIS_DIR/grid_probe.py compare $OUT/probe-compare.json --head $OUT/probe-head.json \
    --sync $OUT/probe-sync.json "${base[@]}" > $OUT/probe-compare.log 2>&1
  echo "probe-compare exit=$?" >> $OUT/exits.txt
  if [ -n "$T15OUT" ]; then
    $PY -I $THIS_DIR/grid_probe.py tensors $OUT/rollout-vs-t15.json $T15OUT $OUT > $OUT/rollout-vs-t15.log 2>&1
    echo "rollout-vs-t15 exit=$?" >> $OUT/exits.txt
  fi
fi

profile() {  # attention gpu
  CUDA_VISIBLE_DEVICES=$2 timeout 7200 $PY tools/validation/models/h3_image_profile.py --root $IMG --capture $CAP \
    --reference $REF --cases rl,$FIXTURES --train-cases $TRAIN_CASES --attention $1 \
    --out $OUT/profile-$1 < /dev/null > $OUT/profile-$1.log 2>&1
  echo "profile-$1 exit=$?" >> $OUT/exits.txt
}
tests() {
  # pytest's temporary files stay out of /tmp: another job ending on the node may clear it.
  # T15's files on one GPU, as in T15 (their two-GPU cases need the H3 video block weights and skip);
  # the files this stack adds or changes on two.
  CUDA_VISIBLE_DEVICES=2 timeout 3600 $PY -m pytest -q -p no:cacheprovider -rs -rf --basetemp=$OUT/pytest-tmp-a \
    tests/models/minimax_h3/test_h3_fa4_attention.py tests/models/minimax_h3/test_h3_attention_candidates_tool.py \
    tests/models/minimax_h3/test_h3_omni_model.py tests/models/minimax_h3_image/test_h3_image_omni_rollout.py \
    tests/models/minimax_h3_image/test_h3_image_rl_components.py > $OUT/pytest-t15-files.txt 2>&1
  echo "test-t15-files exit=$?" >> $OUT/exits.txt
  CUDA_VISIBLE_DEVICES=2,3 timeout 3600 $PY -m pytest -q -p no:cacheprovider -rs -rf --basetemp=$OUT/pytest-tmp-b \
    tests/models/minimax_h3/test_h3_parallel_same_bytes.py tests/distributed/collectives/test_deterministic_collective_large.py \
    tests/models/minimax_h3/test_h3_base_gemm.py tests/models/minimax_h3/test_h3_lora_gemm_fast.py \
    tests/models/minimax_h3/test_h3_grid_actor.py tests/models/minimax_h3_image/test_h3_image_lora_gate.py \
    > $OUT/pytest-new-files.txt 2>&1
  echo "test-new-files exit=$?" >> $OUT/exits.txt
  { tail -n 1 $OUT/pytest-t15-files.txt; tail -n 1 $OUT/pytest-new-files.txt; } > $OUT/tests.summary
  rm -rf $OUT/pytest-tmp-a $OUT/pytest-tmp-b
}
quack() {
  CUDA_VISIBLE_DEVICES=2 timeout 1800 $PY $THIS_DIR/base_gemm_probe.py --out $OUT/base-gemm-probe.json \
    < /dev/null > $OUT/base-gemm-probe.log 2>&1
  echo "quack exit=$?" >> $OUT/exits.txt
}
stamp phase-c
pids=()
if has profile; then
  [ -f $CAP ] || { echo "profile needs $CAP from stage rr"; kill $smi; exit 1; }
  profile h3_full 0 & pids+=($!)
  profile fa4 1 & pids+=($!)
fi
( if has test; then tests; fi; if has quack; then quack; fi ) & pids+=($!)
wait "${pids[@]}"
stamp end
kill $smi 2>/dev/null
awk -F', ' '{if ($2>m[$1]) m[$1]=$2} END {for (i in m) printf "gpu%s_peak_MiB %s\n", i, m[i]}' $OUT/smi.csv | sort > $OUT/peak-memory.txt
git status --porcelain --untracked-files=no | wc -l | sed 's/^/dirty_after=/' >> $OUT/dirty.txt
cat $OUT/exits.txt
