#!/bin/bash
# T23: RFC #738 H3-Image R/R arm, 100 steps, the pair of T22 (stock arm). The same verl-omni MiniMax-H3-Image
# FlowGRPO LoRA recipe, settings, prompts, reward shim, step count and summary as T22, with RL-Kernel on both sides:
# the actor is RL-Kernel's TP4 image grid over the 4 actor ranks, the rollout is vLLM-Omni with its DiT replaced by
# RL-Kernel's strict image loop (2 replicas x TP2), and the LoRA is synced actor -> rollout through /dev/shm with
# digest checks. Every step the actor's old-log-prob replay is compared, per SDE step, with the rollout's digests
# (input rows, velocity, prev_sample_mean): rollout_corr/rr_gate_pass must be 1 at every step.
# Nothing is installed: verl, verl-omni and RL-Kernel are read from clean checkouts on PYTHONPATH; RL-Kernel's
# extensions (rl_engine._C, _H3_C) are built in place in <RLK> on this node first (they target the visible GPUs).
#   bash t23.sh
#   STEPS=4 bash t23.sh          # a short check first, if wanted (OUT must then be a different folder)
set -u
: "${VO:?vLLM-Omni 6039984e venv (T13-b)}" "${IMGV:?vLLM-Omni serving view of the H3-Image download (T13-b)}"
: "${VERL:?clean checkout of verl at 2b4ed6826}" "${VOMNI:?clean checkout of the verl-omni R/R branch (README)}"
: "${RLK:?clean checkout of RL-Kernel at 829fbd0ca (README)}" "${CUDA13:?CUDA 13.0 toolkit}"
: "${OUT:?results folder, e.g. <OUT>/T23}" "${THIS_DIR:?this handoff folder}"
T22_DIR=$THIS_DIR/../h3-image-t22-20261210   # T22's prompts (data/) and reward shim (verl_jpeg_reward.py), shared
STEPS=${STEPS:-100}
# 16 training prompts at 8 per step: 2 steps per epoch (as T22)
EPOCHS=$(( (STEPS + 1) / 2 ))
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-18000}   # seconds; the train command is stopped after this
EXTRA=${EXTRA:-}                        # extra Hydra overrides, empty on H100 (the B200 dry run sets the rollout's memory share)
VERL_SHA=2b4ed6826a39205838d0ca004bdd942334dbe4b6
VOMNI_SHA=1a22fec2f2f6fbcc65aea8aebf7fa8f9f8d9847b   # fork branch rl-kernel/h3-image-rr (README: push pending)
RLK_SHA=829fbd0caf992509cea2b5f49679379bdbefb7a9     # merge of 251c3f79c (#1030) and e03148e13 (#886), README
PY=$VO/bin/python
mkdir -p $OUT
[ -z "$(ls -A $OUT 2>/dev/null)" ] || { echo "OUT must be empty: $OUT"; exit 1; }
[ "$(git -C $VERL rev-parse HEAD)" = $VERL_SHA ] && [ "$(git -C $VOMNI rev-parse HEAD)" = $VOMNI_SHA ] \
  && [ "$(git -C $RLK rev-parse HEAD)" = $RLK_SHA ] \
  || { echo "VERL must be at $VERL_SHA, VOMNI at $VOMNI_SHA and RLK at $RLK_SHA"; exit 1; }
{ echo "verl $VERL_SHA dirty_before=$(git -C $VERL status --porcelain --untracked-files=no | wc -l)"
  echo "verl-omni $VOMNI_SHA dirty_before=$(git -C $VOMNI status --porcelain --untracked-files=no | wc -l)"
  echo "rl-kernel $RLK_SHA dirty_before=$(git -C $RLK status --porcelain --untracked-files=no | wc -l)"; } > $OUT/commits.txt
grep -q 'dirty_before=[1-9]' $OUT/commits.txt && { echo "a checkout is modified"; cat $OUT/commits.txt; exit 1; }
[ -f $IMGV/model_index.json ] && [ -d $IMGV/transformer_diffusers ] && [ -d $IMGV/text_encoder ] \
  || { echo "IMGV needs model_index.json, transformer_diffusers/ and text_encoder/"; exit 1; }
[ -f $T22_DIR/data/train.parquet ] && [ -f $T22_DIR/verl_jpeg_reward.py ] \
  || { echo "T22's folder (data/train.parquet, verl_jpeg_reward.py) must sit next to this one"; exit 1; }
[ -x $CUDA13/bin/ptxas ] && [ -x $CUDA13/bin/nvcc ] || { echo "CUDA13 needs bin/nvcc and bin/ptxas"; exit 1; }
echo "STEPS=$STEPS EPOCHS=$EPOCHS TRAIN_TIMEOUT=$TRAIN_TIMEOUT EXTRA=$EXTRA" > $OUT/argv.txt
free -g > $OUT/host-memory.txt

# never expandable segments: the TP collectives share their buffers by CUDA IPC
unset PYTORCH_CUDA_ALLOC_CONF RAY_ADDRESS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES RL_KERNEL_H3_BASE_GEMM
export PATH=$VO/bin:$CUDA13/bin:$PATH CUDA_HOME=$CUDA13 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn

# RL-Kernel's extensions, built in place for the visible GPUs (as T21's build stage); skipped if already built here
ext() {
  (cd $RLK && PYTHONPATH=$RLK $PY -c "import os, rl_engine._C as c, rl_engine._H3_C as h; from vllm.vllm_flash_attn.cute.interface import flash_attn_func; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$RLK')) and p(h.__file__).startswith(p('$RLK')), h.h3_attention_build_info()['profile'], 'fa4 import ok')" 2>&1 | tail -n 1)
}
echo "build start $(date +%s)" > $OUT/phases.txt
if [ "$(ext)" != "ext True h3-cuda-strict-v1 fa4 import ok" ]; then
  (cd $RLK && RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 $PY setup.py build_ext --inplace > $OUT/build.log 2>&1)
  echo "build exit=$?" > $OUT/build_rc.txt
fi
ext | tee $OUT/ext.txt
grep -qx "ext True h3-cuda-strict-v1 fa4 import ok" $OUT/ext.txt \
  || { echo "RLK does not import its own built extensions, or FA4 does not import: see ext.txt and build.log"; exit 1; }

export PYTHONPATH=$VOMNI:$VERL RL_KERNEL_ROOT=$RLK   # the launcher puts RL_KERNEL_ROOT first on PYTHONPATH
# short node-local temp folder: vLLM's IPC socket paths fail when TMPDIR is long
export TMPDIR=${T23_TMP:-/tmp}/t23.$$; mkdir -p $TMPDIR; export RAY_TMPDIR=$TMPDIR
trap 'rm -rf "${TMPDIR:?}"' EXIT
# one ptxas for every process (vLLM's FlashInfer import pins Triton to the PATH's ptxas: the actor must use the same
# one, or the strict Triton kernels' bits can differ between actor and rollout); node-local Triton cache
export TRITON_PTXAS_PATH=$CUDA13/bin/ptxas TRITON_PTXAS_BLACKWELL_PATH=$CUDA13/bin/ptxas TRITON_CACHE_DIR=$TMPDIR/triton
export MODEL_PATH=$IMGV ACTOR_PATH=$IMGV/transformer_diffusers
export TRAIN_FILES=$T22_DIR/data/train.parquet VAL_FILES=$T22_DIR/data/test.parquet OUTPUT_DIR=$TMPDIR/run
export NUM_DEVICES=4 ROLLOUT_TP=2 TOTAL_TRAINING_STEPS=$STEPS

# the environment: versions, and verl / verl-omni / RL-Kernel read from the checkouts (not from an installed copy)
(cd $TMPDIR && PYTHONPATH=$RLK:$VOMNI:$VERL $PY - > $OUT/env.txt 2>&1 <<PY
import os, torch, diffusers, vllm, vllm_omni, transformers, peft, ray, verl, verl_omni, rl_engine, rl_engine._C as c
p = os.path.realpath
print("torch", torch.__version__, "diffusers", diffusers.__version__, "vllm", vllm.__version__,
      "vllm_omni", vllm_omni.__version__, "transformers", transformers.__version__, "peft", peft.__version__,
      "ray", ray.__version__)
print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "count", torch.cuda.device_count(),
      "total_gib", round(torch.cuda.mem_get_info()[1] / 2**30, 2))
print("verl_from_checkout", p(verl.__file__).startswith(p("$VERL")))
print("verl_omni_from_checkout", p(verl_omni.__file__).startswith(p("$VOMNI")))
print("rl_engine_from_checkout", p(rl_engine.__file__).startswith(p("$RLK")) and p(c.__file__).startswith(p("$RLK")))
print("ptxas_is_cuda13", p(os.environ["TRITON_PTXAS_PATH"]) == p("$CUDA13/bin/ptxas"))
PY
)
for k in verl_from_checkout verl_omni_from_checkout rl_engine_from_checkout ptxas_is_cuda13; do
  grep -q "$k True" $OUT/env.txt || { echo "$k is not True"; cat $OUT/env.txt; exit 1; }
done
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
(while true; do free -m | awk -v t=$(date +%s) '/^Mem:/ {print t "," $3}'; sleep 30; done) > $OUT/host-used-mib.csv &
host=$!

echo "train start $(date +%s)" >> $OUT/phases.txt
(cd $VOMNI && timeout $TRAIN_TIMEOUT bash examples/flowgrpo_trainer/minimax_h3_image/run_minimax_h3_image_lora_rl_kernel_rr.sh \
  actor_rollout_ref.rollout.pipeline.height=512 actor_rollout_ref.rollout.pipeline.width=512 \
  trainer.test_freq=-1 trainer.save_freq=-1 trainer.val_before_train=False trainer.total_epochs=$EPOCHS \
  reward.custom_reward_function.path=$T22_DIR/verl_jpeg_reward.py $EXTRA > $OUT/train.log 2>&1)
echo "train exit=$?" > $OUT/train_rc.txt
echo "train end $(date +%s)" >> $OUT/phases.txt
kill $smi $host 2>/dev/null
{ echo "verl dirty_after=$(git -C $VERL status --porcelain --untracked-files=no | wc -l)"
  echo "verl-omni dirty_after=$(git -C $VOMNI status --porcelain --untracked-files=no | wc -l)"
  echo "rl-kernel dirty_after=$(git -C $RLK status --porcelain --untracked-files=no | wc -l)"; } >> $OUT/commits.txt
$PY -I $THIS_DIR/summary.py $OUT $STEPS | tee $OUT/summary.txt
