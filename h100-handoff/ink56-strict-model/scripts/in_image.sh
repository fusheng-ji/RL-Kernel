#!/bin/bash
# Run one run_stage.sh stage inside the Miles image (torch 2.14.1+cu130, Triton 3.8.0) with pyxis.
# Same environment variables as run_stage.sh (W, WORK, THIS, TAG, ARITH, P2OUT) plus:
#   IMAGE  the Miles image squashfs (the miles handoff's H0 import of radixark/miles:inkling-2-mini)
# <W> and <WORK> are mounted at the same paths. If models/Inkling-2-Mini-bf16 is a symlink out of
# <WORK>, add its target directory as EXTRA_MOUNTS=<dir>:<dir> (comma-separated pyxis mounts).
# Usage (inside a 1-GPU allocation): in_image.sh P0|P1|P2|P3
set -u
: "${IMAGE:?}" "${W:?}" "${WORK:?}" "${THIS:?}" "${TAG:?}"
export PY=python3 HOME=$WORK/home XDG_CACHE_HOME=$WORK/xdg TORCHINDUCTOR_CACHE_DIR=$WORK/inductor
mkdir -p "$HOME" "$XDG_CACHE_HOME"
exec srun -n1 --container-image="$IMAGE" --container-remap-root --no-container-mount-home \
  --container-mounts="$W:$W,$WORK:$WORK${EXTRA_MOUNTS:+,$EXTRA_MOUNTS}" bash "$THIS/scripts/run_stage.sh" "$@"
