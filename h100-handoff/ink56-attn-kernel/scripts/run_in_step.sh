#!/bin/bash
# Run one stage on one GPU of an already running miles-image step (1x4 or 2x4 node), without
# --overlap.  Several stages can run at the same time on different GPUs of the step.
# usage (inside the step):
#   WORK=<WORK> THIS=<THIS_DIR> REPO=<REPO> TAG=<tag> CUDA_VISIBLE_DEVICES=<k> \
#       bash <THIS_DIR>/scripts/run_in_step.sh <THIS_DIR>/scripts/<stage>.sh
# Optional: EXPECT_CC (default 9.0).  The stage's output is also written to <run dir>/stage.log;
# give that file to collect.sh as the job log.
set -u
: "${WORK:?}" "${THIS:?}" "${REPO:?}" "${TAG:?}" "${CUDA_VISIBLE_DEVICES:?pin one GPU}"
STAGE=$1
export EXPECT_CC=${EXPECT_CC:-9.0}
export RUN=$WORK/runs/ink56-attn/$(basename "$STAGE" .sh)-$TAG
if [ -e "$RUN" ]; then echo "run dir exists, rerun with a new TAG: $RUN"; exit 97; fi
mkdir -p "$RUN/home" "$RUN/tmp"
{
  echo "head $(git -c safe.directory='*' -C "$REPO" rev-parse HEAD)"
  echo "tree $(git -c safe.directory='*' -C "$REPO" rev-parse 'HEAD^{tree}')"
  echo "status_porcelain_uno_begin"
  git -c safe.directory='*' -C "$REPO" status --porcelain -uno
  echo "status_porcelain_uno_end"
} > "$RUN/git.txt" 2>&1
unset WANDB_API_KEY HF_TOKEN
export WORK THIS REPO HOME=$RUN/home TMPDIR=$RUN/tmp TRITON_CACHE_DIR=$RUN/triton-cache \
       TORCHINDUCTOR_CACHE_DIR=$RUN/inductor-cache XDG_CACHE_HOME=$RUN/xdg-cache \
       PYTHONPATH=$REPO HF_HUB_OFFLINE=1
cd "$REPO" || exit 1
bash "$STAGE" > "$RUN/stage.log" 2>&1
rc=$?
echo "stage rc=$rc" >> "$RUN/stage.log"
echo "$(basename "$STAGE" .sh) on CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES: rc=$rc ($RUN/stage.log)"
exit $rc
