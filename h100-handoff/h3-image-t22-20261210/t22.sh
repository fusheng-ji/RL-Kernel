#!/bin/bash
# T22: RFC #738 H3-Image stock arm, 100 steps. verl-omni's own MiniMax-H3-Image FlowGRPO LoRA recipe (upstream
# verl-omni #912, commit 197444136), unmodified, through its own launcher, on one node of 4 H100. No RL-Kernel code.
# Recipe defaults: rollout vLLM-Omni DiT TP2 + text encoder TP2 x 2 workers, actor FSDP2 with param and optimizer
# offload, LoRA r64 / alpha 128, 512 x 512, 8 prompts x 4 samples per step, six PDD steps, CPS window 2, JPEG
# compressibility reward. Nothing is installed: verl and verl-omni are read from clean checkouts on PYTHONPATH.
#   bash t22.sh
#   STEPS=4 bash t22.sh          # a short check first, if wanted (OUT must then be a different folder)
set -u
: "${VO:?vLLM-Omni 6039984e venv (T13-b)}" "${IMGV:?vLLM-Omni serving view of the H3-Image download (T13-b)}"
: "${VERL:?clean checkout of verl at 2b4ed6826}" "${VOMNI:?clean checkout of verl-omni at 197444136}"
: "${OUT:?results folder, e.g. <OUT>/T22}" "${THIS_DIR:?this handoff folder}"
STEPS=${STEPS:-100}
# 16 training prompts at 8 per step: 2 steps per epoch. The launcher's total_training_steps alone stops at the
# last epoch, so the epoch count is raised to cover STEPS.
EPOCHS=$(( (STEPS + 1) / 2 ))
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-18000}   # seconds; the train command is stopped after this
EXTRA=${EXTRA:-}                        # extra Hydra overrides, empty on H100 (the B200 dry run sets the rollout's memory share)
VERL_SHA=2b4ed6826a39205838d0ca004bdd942334dbe4b6
VOMNI_SHA=19744413618daff71ff4aaa335949dd53d8c6cf1
PY=$VO/bin/python
mkdir -p $OUT
[ -z "$(ls -A $OUT 2>/dev/null)" ] || { echo "OUT must be empty: $OUT"; exit 1; }
[ "$(git -C $VERL rev-parse HEAD)" = $VERL_SHA ] && [ "$(git -C $VOMNI rev-parse HEAD)" = $VOMNI_SHA ] \
  || { echo "VERL must be at $VERL_SHA and VOMNI at $VOMNI_SHA"; exit 1; }
{ echo "verl $VERL_SHA dirty_before=$(git -C $VERL status --porcelain --untracked-files=no | wc -l)"
  echo "verl-omni $VOMNI_SHA dirty_before=$(git -C $VOMNI status --porcelain --untracked-files=no | wc -l)"; } > $OUT/commits.txt
grep -q 'dirty_before=[1-9]' $OUT/commits.txt && { echo "a checkout is modified"; cat $OUT/commits.txt; exit 1; }
[ -f $IMGV/model_index.json ] && [ -d $IMGV/transformer_diffusers ] && [ -d $IMGV/text_encoder ] \
  || { echo "IMGV needs model_index.json, transformer_diffusers/ and text_encoder/"; exit 1; }
echo "STEPS=$STEPS EPOCHS=$EPOCHS TRAIN_TIMEOUT=$TRAIN_TIMEOUT EXTRA=$EXTRA" > $OUT/argv.txt

unset PYTORCH_CUDA_ALLOC_CONF RAY_ADDRESS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PATH=$VO/bin:$PATH PYTHONPATH=$VOMNI:$VERL PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
# short node-local temp folder: vLLM's IPC socket paths fail when TMPDIR is long
export TMPDIR=${T22_TMP:-/tmp}/t22.$$; mkdir -p $TMPDIR; export RAY_TMPDIR=$TMPDIR
trap 'rm -rf "${TMPDIR:?}"' EXIT
export MODEL_PATH=$IMGV ACTOR_PATH=$IMGV/transformer_diffusers
export TRAIN_FILES=$THIS_DIR/data/train.parquet VAL_FILES=$THIS_DIR/data/test.parquet OUTPUT_DIR=$TMPDIR/run
export NUM_DEVICES=4 ROLLOUT_TP=2 TOTAL_TRAINING_STEPS=$STEPS

# the environment: versions, and verl / verl-omni read from the checkouts (not from an installed copy)
(cd $TMPDIR && $PY - > $OUT/env.txt 2>&1 <<PY
import os, torch, diffusers, vllm, vllm_omni, transformers, peft, ray, verl, verl_omni
p = os.path.realpath
print("torch", torch.__version__, "diffusers", diffusers.__version__, "vllm", vllm.__version__,
      "vllm_omni", vllm_omni.__version__, "transformers", transformers.__version__, "peft", peft.__version__,
      "ray", ray.__version__)
print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "count", torch.cuda.device_count(),
      "total_gib", round(torch.cuda.mem_get_info()[1] / 2**30, 2))
print("verl_from_checkout", p(verl.__file__).startswith(p("$VERL")))
print("verl_omni_from_checkout", p(verl_omni.__file__).startswith(p("$VOMNI")))
PY
)
grep -q 'verl_from_checkout True' $OUT/env.txt && grep -q 'verl_omni_from_checkout True' $OUT/env.txt \
  || { echo "verl / verl-omni not read from the checkouts"; cat $OUT/env.txt; exit 1; }
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
(while true; do free -m | awk -v t=$(date +%s) '/^Mem:/ {print t "," $3}'; sleep 30; done) > $OUT/host-used-mib.csv &
host=$!

echo "train start $(date +%s)" > $OUT/phases.txt
(cd $VOMNI && timeout $TRAIN_TIMEOUT bash examples/flowgrpo_trainer/minimax_h3_image/run_minimax_h3_image_lora.sh \
  actor_rollout_ref.rollout.pipeline.height=512 actor_rollout_ref.rollout.pipeline.width=512 \
  trainer.test_freq=-1 trainer.save_freq=-1 trainer.val_before_train=False trainer.total_epochs=$EPOCHS \
  reward.custom_reward_function.path=$THIS_DIR/verl_jpeg_reward.py $EXTRA > $OUT/train.log 2>&1)
echo "train exit=$?" > $OUT/train_rc.txt
echo "train end $(date +%s)" >> $OUT/phases.txt
kill $smi $host 2>/dev/null
{ echo "verl dirty_after=$(git -C $VERL status --porcelain --untracked-files=no | wc -l)"
  echo "verl-omni dirty_after=$(git -C $VOMNI status --porcelain --untracked-files=no | wc -l)"; } >> $OUT/commits.txt
$PY -I $THIS_DIR/summary.py $OUT $STEPS | tee $OUT/summary.txt
