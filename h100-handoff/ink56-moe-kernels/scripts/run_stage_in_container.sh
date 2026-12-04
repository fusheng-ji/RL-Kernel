#!/bin/bash
# Run one stage inside a running miles-image container step.  usage (inside the container):
#   WORK=<WORK> REPO=<REPO> TAG=<tag> CUDA_VISIBLE_DEVICES=<k> [SGL=<file>] [BUILD_C=1] \
#     bash <REPO>/h100-handoff/ink56-moe-kernels/scripts/run_stage_in_container.sh m0_env|m1_tests|m2_determinism|m3_bench
# Several stages may run at once in one multi-GPU step, each with its own CUDA_VISIBLE_DEVICES.
set -u
: "${WORK:?}" "${REPO:?}" "${TAG:?}" "${CUDA_VISIBLE_DEVICES:?pin one GPU with CUDA_VISIBLE_DEVICES=<k>}"
STAGE=$1
HOME_DIR=$WORK/runs/container-home-$TAG-$STAGE
mkdir -p "$HOME_DIR"
unset WANDB_API_KEY HF_TOKEN
W=$REPO PY=$(command -v python3) HOME=$HOME_DIR HF_HUB_OFFLINE=1 \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*' \
  bash "$REPO/h100-handoff/ink56-moe-kernels/scripts/$STAGE.sh"
rc=$?
rm -rf "$HOME_DIR"
echo "stage $STAGE rc=$rc"
exit $rc
