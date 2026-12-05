#!/bin/bash
# Run one stage inside an already running Miles-image container step (no new srun), pinned to one GPU.
# Use it when the step already holds several GPUs (pyxis exposes all of them): several stages may run in
# parallel, one per GPU (P2 peaks at about 51 GiB: never two on one GPU). No --overlap step is needed.
# Usage (inside the container): W=<W> WORK=<WORK> THIS=<THIS_DIR> TAG=<tag> [ARITH=v1|v2|v3] [P2OUT=...] \
#   bash in_step.sh <gpu> P0|P1|P2|P3
#   <gpu>: the GPU's index as nvidia-smi numbers it (PCI bus order)
# run_stage.sh pins it (CUDA_DEVICE_ORDER=PCI_BUS_ID, CUDA_VISIBLE_DEVICES=<gpu>) and, before P0-P2, checks that
# torch sees exactly one GPU and that the pinned GPU (matched by PCI bus id) holds less than 1 GiB; otherwise
# rc 96 and nothing runs (not a result: rerun later with a new TAG).
set -u
: "${W:?}" "${WORK:?}" "${THIS:?}" "${TAG:?}"
GPU=${1:?usage: in_step.sh <gpu> <stage>}; STAGE=${2:?usage: in_step.sh <gpu> <stage>}
unset WANDB_API_KEY HF_TOKEN
export PY=python3 PIN_GPU=$GPU HOME=$WORK/home XDG_CACHE_HOME=$WORK/xdg TORCHINDUCTOR_CACHE_DIR=$WORK/inductor
mkdir -p "$HOME" "$XDG_CACHE_HOME"
exec bash "$THIS/scripts/run_stage.sh" "$STAGE"
