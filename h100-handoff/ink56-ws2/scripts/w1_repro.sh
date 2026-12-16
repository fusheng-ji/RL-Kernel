#!/bin/bash
# W1 (INK-35 / INK-21): run-to-run reproducibility of 2 training steps on fixed input, hooks off vs on.
# Trainer-only replays (--load-debug-rollout-data; rollout 0 of a B200 native run serves as rollout 0 and 1, so both
# steps see the same input). Every arm runs twice (a, b) with per-step gradient/parameter digests on every rank.
#   n0 native, hooks off  (256 samples)      n1 native, hooks on   (256 samples)
#   s0 strict, hooks off  (16-sample slice)  s1 strict, hooks on   (16-sample slice)
# Gate: s1a == s1b bitwise (all ranks, both steps, gradients and parameters). The others are measured, not gated:
# native Miles keeps its own non-deterministic kernels (flex-attention backward), which the hooks do not replace.
# WS2_ARMS (default "n0a n0b n1a n1b s0a s0b s1a s1b"; spaces, commas or colons) selects arms.
set -x
source $THIS/scripts/lib_train.sh
mkdir -p $RUN/data $RUN/data16
REF_ROLLOUT=${REF_ROLLOUT:-$RLK/h100-handoff/ink56-miles-binding/reference/b200-rollout0.pt}
cp $REF_ROLLOUT $RUN/data/0.pt && ln -sf 0.pt $RUN/data/1.pt
python3 $THIS/scripts/slice_rollout.py $RUN/data/0.pt $RUN/data16/0.pt 16 --mixed && ln -sf 0.pt $RUN/data16/1.pt
sha256sum $RUN/data/0.pt $RUN/data16/0.pt > $RUN/data_sha256.txt
FULL="--load-debug-rollout-data $RUN/data/{rollout_id}.pt"
SLICE="--load-debug-rollout-data $RUN/data16/{rollout_id}.pt --rollout-batch-size 2 --global-batch-size 16"
for arm in $(echo ${WS2_ARMS:-n0a n0b n1a n1b s0a s0b s1a s1b} | tr ",:" "  "); do
  case $arm in n*) mode=native; data=$FULL ;; s*) mode=strict; data=$SLICE ;; esac
  case $arm in ?0?) det=off ;; ?1?) det=on ;; esac
  ( [ $mode = strict ] && READBACK=$RUN/$arm/readback; source $THIS/scripts/ws2_env.sh $mode $det $RUN/$arm/digests
    run_miles 2 "$data" $arm ); echo "$arm rc=$?"
done
for pair in "n0a n0b" "n1a n1b" "s0a s0b" "s1a s1b" "n0a n1a" "s0a s1a"; do
  set -- $pair
  [ -d $RUN/$1/digests ] && [ -d $RUN/$2/digests ] && python3 $THIS/scripts/cmp_digests.py $RUN/$1/digests $RUN/$2/digests $RUN/cmp_$1_$2.json
done
python3 $THIS/scripts/gates.py $RUN | tee $RUN/gates.txt
