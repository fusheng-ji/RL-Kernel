#!/bin/bash
# T21: RFC #738 image_perf_closeout, the grid-perf5 stack (feat/h3-image-grid-perf5 at 251c3f79c) on one node of
# 4 H100. Fourteen commits on T20's tree b83bdd64b, all same bytes: seven ported from the video stack (fewer launches,
# rows kept between blocks, a fused FP32 unit sum and LoRA epilogue, a narrow RMSNorm launch), the AdaLN index range-
# checked once per pass, the base GEMM capability cached, the row-parallel K-units in one batched quack launch, and
# the LoRA's narrow FP32 products on tiles sized for their outputs, and the
# K-units of the LoRA x A^T and of a column-parallel dX in one launch. Nothing is installed.
#   bash t21.sh
#   STAGES="rr probe host profile" bash t21.sh   # resume
#
#   build       _C in <W21> (GPU 0,1); the base <W20> (T20's tree) as T20 built it, or <W21B> built here
#   test        GPU 0,1  base GEMM + LoRA tests      GPU 2,3  the K-unit tests      then GPU 0-3 the image tests
#   quack-test  the same base GEMM and K-unit tests with quack forced (RL_KERNEL_H3_BASE_GEMM=quack) and the
#               quack tests' SM100 pin lifted for this run (quack_sm90_plugin.py): reported, not a gate
#   rr          the actor replay of T17's four rollout captures at <W21>, bitwise (GPU 0,1 h3_full, 2,3 fa4),
#               then again with quack forced (reported). Without T17's captures: new captures at <W21> first.
#   probe       Grid(1, 1) digests: GPU 0 <W21>, GPU 1 <W21> quack forced, GPU 2 the base; compared with T17's
#               H100 probe-head.json (reference/h100-t17/)
#   host        GPU 0 alone: wall time of the 269-row forward and old_log_prob, <W21> / <W21> quack / base, x2
#   profile     GPU 0 alone: GPU time per operator, fa4 + ieee, <W21> / <W21> quack / base
set -u
: "${W21:?worktree at 251c3f79c}" "${OUT:?results folder, e.g. <OUT>/T21}" "${THIS_DIR:?this handoff folder}"
: "${IMG:?MiniMax-H3-Image download with transformer_diffusers/ (T6)}" "${IMGV:?vLLM-Omni serving view of IMG (T13-b)}"
: "${REF:?#888 one-GPU reference folder (<OUT>/T13/f/reference)}"
: "${VO:?vLLM-Omni 6039984e venv (T13-b)}" "${CUDA13:?CUDA 13.0 toolkit}"
W20=${W20:-}       # optional: T20's worktree at b83bdd64b, built by T20
W21B=${W21B:-}     # without W20: a clean detached worktree at b83bdd64b, built here
T17OUT=${T17OUT:-} # optional: T17's results folder, if its rr-*/rollout-strict-*/tensors.pt are still there
T17PROBE=${T17PROBE:-$THIS_DIR/reference/h100-t17/probe-head.json}   # T17's H100 probe digests
STAGES=${STAGES:-"build test quack-test rr probe host profile"}
HEAD21=251c3f79c6a4532233e3e0b3c1d5d4939a8017ad BASE=b83bdd64b144a5339e915baa98be788be7ad27a5
PROMPTS=$THIS_DIR/../h3-image-t17-20261208/reference/train.parquet
PROBE=$THIS_DIR/../h3-image-t17-20261208/grid_probe.py
TOOL=tools/validation/models/h3_image_rl_components.py
PY=$VO/bin/python
QUACK=RL_KERNEL_H3_BASE_GEMM=quack
mkdir -p $OUT
unset PYTORCH_CUDA_ALLOC_CONF RL_KERNEL_H3_BASE_GEMM   # never expandable segments: the TP collective shares its buffer by CUDA IPC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 MAX_JOBS=32 CUDA_HOME=$CUDA13 PATH=$VO/bin:$PATH
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers
export VLLM_WORKER_MULTIPROC_METHOD=spawn
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
WB=${W20:-$W21B}
[ -n "$WB" ] || { echo "set W20 (T20's built tree) or W21B (a worktree at $BASE to build here)"; exit 1; }
[ "$(git -C $W21 rev-parse HEAD)" = $HEAD21 ] && [ "$(git -C $WB rev-parse HEAD)" = $BASE ] \
  || { echo "W21 must be at $HEAD21 and the base at $BASE"; exit 1; }
for w in $W21 $WB; do git -C $w status --porcelain --untracked-files=no | wc -l | sed "s|^|dirty_before $(basename $w)=|"; done >> $OUT/dirty.txt
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
free -g > $OUT/host-memory.txt
ext() {  # tree: one line on the extension that tree imports
  (cd $1 && PYTHONPATH=$1 $PY -c "import os, rl_engine._C as c, rl_engine._H3_C as h, torch, vllm; from vllm.vllm_flash_attn.cute.interface import flash_attn_func; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$1')), h.h3_attention_build_info()['profile'], torch.__version__, 'vllm', vllm.__version__, 'fa4 import ok')" 2>&1 | tail -n 1)
}
build() {  # tree log
  (cd $1 && CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $PY setup.py build_ext --inplace > $OUT/$2 2>&1)
  echo "$2 exit=$?" >> $OUT/exits.txt
}

if has build; then
  stamp build
  build $W21 build.log
  [ -z "$W20" ] && build $W21B build-base.log   # T20's tree is used as T20 built it
fi
{ ext $W21 | sed 's/^ext/ext-t21/'; ext $WB | sed 's/^ext/ext-base/'; } > $OUT/ext.txt
cat $OUT/ext.txt
[ "$(grep -c '^ext-\(t21\|base\) True h3-cuda-strict-v1 .* fa4 import ok$' $OUT/ext.txt)" = 2 ] \
  || { echo "a tree does not import its own built extension, or FA4 does not import: see ext.txt"; kill $smi; exit 1; }

# pytest's temporary files stay out of /tmp: another job ending on the node may clear it
ptest() {  # name gpus env pytest-args...
  local name=$1 gpus=$2 env=$3; shift 3
  (cd $W21 && env $env CUDA_VISIBLE_DEVICES=$gpus PYTHONPATH=$W21:$THIS_DIR timeout 3600 $PY -m pytest -q \
    -p no:cacheprovider -rs -rf --basetemp=$OUT/pytest-tmp-$name "$@" > $OUT/pytest-$name.txt 2>&1)
  echo "test-$name exit=$?" >> $OUT/exits.txt
  rm -rf $OUT/pytest-tmp-$name
}
GEMM_TESTS="tests/models/minimax_h3/test_h3_base_gemm.py tests/models/minimax_h3/test_h3_parallel_lora.py"
UNIT_TESTS="tests/models/minimax_h3/test_h3_parallel.py"
if has test; then
  stamp test
  ptest base-gemm 0,1 T21_ARM=default $GEMM_TESTS & a=$!
  ptest units 2,3 T21_ARM=default $UNIT_TESTS -k "CanonicalReduction or row_parallel" & b=$!
  wait $a $b
  ptest image 0,1,2,3 T21_ARM=default tests/models/minimax_h3_image/test_h3_image_parallel.py \
    tests/models/minimax_h3_image/test_h3_image_lora_gate.py tests/models/minimax_h3_image/test_h3_image_rl_components.py
fi
if has quack-test; then
  stamp quack-test
  ptest quack-base-gemm 0,1 $QUACK -p quack_sm90_plugin tests/models/minimax_h3/test_h3_base_gemm.py \
    -k "not TestBackendChoice" & a=$!
  ptest quack-units 2,3 $QUACK $UNIT_TESTS -k "CanonicalReduction or row_parallel" & b=$!
  wait $a $b
fi

CAPS=$OUT/captures
[ -n "$T17OUT" ] && [ -f $T17OUT/rr-h3_full/rollout-strict-a/tensors.pt ] && CAPS=$T17OUT
rollout() {  # attention gpus first name
  local att=$1 gpus=$2 first=$3 name=$4 tmp rc attempt
  mkdir -p $OUT/captures/rr-$att
  for attempt in 1 2; do
    tmp=$(mktemp -d /tmp/t21XXXX)   # short and node-local: vLLM's distributed init fails on a long TMPDIR
    (cd $W21 && TMPDIR=$tmp CUDA_VISIBLE_DEVICES=$gpus PYTHONPATH=$W21 timeout 3600 $PY $TOOL rollout --root $IMGV \
      --prompts $PROMPTS --first-prompt $first --num-prompts 4 --n 4 --tp 2 --text-encoder-tp 2 --mode strict \
      --rounds 1 --keep-steps --attention $att --out $OUT/captures/rr-$att/$name \
      < /dev/null > $OUT/captures/rr-$att/$name.log 2>&1)
    rc=$?; rm -rf $tmp
    # one retry when engine start-up loses its /dev/shm semaphores (seen on B200 when another job ends)
    [ $rc != 0 ] && [ $attempt = 1 ] && grep -q "SemLock._rebuild" $OUT/captures/rr-$att/$name.log || break
    mv $OUT/captures/rr-$att/$name.log $OUT/captures/rr-$att/$name.attempt1.log
  done
  echo "capture-$att-$name exit=$rc" >> $OUT/exits.txt
}
consistency() {  # attention gpus port arm(default|quack)
  local o=$OUT/rr-$1-$4 env=T21_ARM=default
  [ $4 = quack ] && env=$QUACK
  mkdir -p $o
  (cd $W21 && env $env CUDA_VISIBLE_DEVICES=$2 PYTHONPATH=$W21 timeout 5400 $PY -m torch.distributed.run --standalone \
    --nproc_per_node=2 --master-port=$3 $TOOL consistency --root $IMG \
    --captures $CAPS/rr-$1/rollout-strict-a,$CAPS/rr-$1/rollout-strict-b --attention $1 --lora-gemm ieee \
    --out $o/consistency < /dev/null > $o/consistency.log 2>&1)
  echo "rr-$1-$4 exit=$?" >> $OUT/exits.txt
}
lane() {  # attention gpus port
  if [ $CAPS = $OUT/captures ]; then rollout $1 $2 0 rollout-strict-a; rollout $1 $2 4 rollout-strict-b; fi
  consistency $1 $2 $3 default
  consistency $1 $2 $(($3 + 1)) quack
}
if has rr; then
  stamp rr
  echo "captures from $([ $CAPS = $OUT/captures ] && echo 'this run (T17 captures absent)' || echo T17)" | tee $OUT/captures.txt
  lane h3_full 0,1 29811 & a=$!
  lane fa4 2,3 29821 & b=$!
  wait $a $b
fi

CAP=$CAPS/rr-h3_full/rollout-strict-a/tensors.pt
probe() {  # name tree gpu env
  (cd $2 && env $4 CUDA_VISIBLE_DEVICES=$3 PYTHONPATH=$2 timeout 4000 $PY $PROBE run --root $IMG --capture $CAP \
    --reference $REF --out $OUT/probe-$1.json < /dev/null > $OUT/probe-$1.log 2>&1)
  echo "probe-$1 exit=$?" >> $OUT/exits.txt
}
if has probe; then
  stamp probe
  [ -f $CAP ] || { echo "probe needs $CAP"; kill $smi; exit 1; }
  probe head $W21 0 T21_ARM=default & a=$!
  probe head-quack $W21 1 $QUACK & b=$!
  probe base $WB 2 T21_ARM=default & c=$!
  wait $a $b $c
  for p in head head-quack base; do   # head: the gate; head-quack and base: reported
    $PY -I $PROBE compare $OUT/probe-compare-$p.json --head $OUT/probe-$p.json --sync $T17PROBE \
      > $OUT/probe-compare-$p.log 2>&1
    echo "probe-compare-$p exit=$?" >> $OUT/exits.txt
  done
fi

run_tree() {  # name -> "tree env"
  case $1 in head) echo "$W21 T21_ARM=default";; head-quack) echo "$W21 $QUACK";; base) echo "$WB T21_ARM=default";; esac
}
if has host; then
  stamp host
  [ -f $CAP ] || { echo "host needs $CAP"; kill $smi; exit 1; }
  for round in 1 2; do
    for name in head head-quack base; do
      read t e <<< "$(run_tree $name)"
      (cd $t && env $e PYTHONPATH=$t CUDA_VISIBLE_DEVICES=0 timeout 1800 $PY $THIS_DIR/host_profile.py --root $IMG \
        --capture $CAP --calls 20 --out $OUT/host-$name-$round.txt < /dev/null > $OUT/host-$name-$round.log 2>&1)
      echo "host-$name-$round exit=$?" >> $OUT/exits.txt
    done
  done
fi
if has profile; then
  stamp profile
  [ -f $CAP ] || { echo "profile needs $CAP"; kill $smi; exit 1; }
  for name in head head-quack base; do
    read t e <<< "$(run_tree $name)"
    (cd $t && env $e PYTHONPATH=$t CUDA_VISIBLE_DEVICES=0 timeout 3600 $PY tools/validation/models/h3_image_profile.py \
      --root $IMG --capture $CAP --reference $REF --cases rl,t2i_square_2048,edit_example \
      --train-cases rl,t2i_square_2048 --attention fa4 --lora-gemm ieee --out $OUT/profile-$name \
      < /dev/null > $OUT/profile-$name.log 2>&1)
    echo "profile-$name exit=$?" >> $OUT/exits.txt
  done
fi
stamp summary
$PY -I $THIS_DIR/summary.py $OUT > $OUT/summary.log 2>&1
echo "summary exit=$?" >> $OUT/exits.txt
stamp end
kill $smi 2>/dev/null
awk -F', ' '{if ($2>m[$1]) m[$1]=$2} END {for (i in m) printf "gpu%s_peak_MiB %s\n", i, m[i]}' $OUT/smi.csv | sort > $OUT/peak-memory.txt
for w in $W21 $WB; do git -C $w status --porcelain --untracked-files=no | wc -l | sed "s|^|dirty_after $(basename $w)=|"; done >> $OUT/dirty.txt
cat $OUT/exits.txt
cat $OUT/summary.log
