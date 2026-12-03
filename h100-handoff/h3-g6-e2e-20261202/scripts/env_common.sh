# Sourced on every node (before Ray starts there, so the Ray workers inherit it) and by the driver.
# Needs the site file's variables: PY_BIN, CUDA_HOME, RLK_W, FORK_W, MODEL_PATH, ACTOR_CONFIG_PATH, DATA_DIR,
# CLAP_MODEL_PATH, IMAGEBIND_MODEL_PATH, WORK; optional OVERLAY (extra site-packages dir, e.g. the reward packages).
export PATH=$PY_BIN:$CUDA_HOME/bin:$PATH
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KERNEL_ALIGN_USE_FAST_MATH=0
export PYTHONPATH=$FORK_W:$RLK_W${OVERLAY:+:$OVERLAY} RL_KERNEL_ROOT=$RLK_W
# the site file only assigns; child scripts (run_arm.sh, build_check.sh) need these too
export RLK_W FORK_W OVERLAY WORK MODEL_PATH ACTOR_CONFIG_PATH DATA_DIR CLAP_MODEL_PATH IMAGEBIND_MODEL_PATH
export VLLM_WORKER_MULTIPROC_METHOD=spawn ROLLOUT_TRUST_REMOTE_CODE=True
# LoRA sync files: shared storage, so a rollout replica on either node reads the actor's export (never /tmp)
export RL_KERNEL_H3_SYNC_DIR=$RUN/lora-sync
# short node-local paths: vLLM's IPC socket paths have a length limit
export TMPDIR=/tmp/g6$SLURM_JOB_ID RAY_TMPDIR=/tmp/r$SLURM_JOB_ID
mkdir -p "$TMPDIR" "$RAY_TMPDIR" "$RL_KERNEL_H3_SYNC_DIR"
# SLURM sets ROCR_VISIBLE_DEVICES with the GPU allocation; verl's workers refuse it next to CUDA_VISIBLE_DEVICES
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
[[ -n ${HF_HOME:-} ]] && export HF_HOME   # the Hub cache with the FA3 kernel (pp-fa3), if not the default
if [[ -n ${NCCL_EXTRA:-} ]]; then export $NCCL_EXTRA; fi
