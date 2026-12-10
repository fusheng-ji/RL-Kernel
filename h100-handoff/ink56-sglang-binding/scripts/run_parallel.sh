#!/bin/bash
# Inside one multi-GPU step of the Miles image: run several stages at once, one GPU each.
# Each argument is <stage>:<slot>; slot j is the j-th GPU of this step (the j-th entry of the
# step's CUDA_VISIBLE_DEVICES, else physical index j). Stages given as one argument separated by
# "+" run one after another on their slot, e.g.  run_parallel.sh S0+S1:0 S2:1 S3:2
# Needs W, WORK, THIS, TAG like stage.sh. Prints one "stage <s> gpu <g> rc=<rc>" line per stage.
set -u
: "${W:?}" "${WORK:?}" "${THIS:?}" "${TAG:?}"
IFS=, read -r -a ALLOC <<< "${CUDA_VISIBLE_DEVICES:-}"
pids=()
for spec in "$@"; do
  stages=${spec%%:*}; slot=${spec##*:}
  gpu=${ALLOC[$slot]:-$slot}
  (
    for st in ${stages//+/ }; do
      CUDA_VISIBLE_DEVICES=$gpu INK_PORT=$((31000 + 211 * gpu)) bash "$THIS/scripts/stage.sh" "$st" \
        > "$WORK/runs/ink56-sglang-$st-$TAG.console" 2>&1
      echo "stage $st gpu $gpu rc=$?"
    done
  ) &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
