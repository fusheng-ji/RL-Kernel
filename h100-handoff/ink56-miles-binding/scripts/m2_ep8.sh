#!/bin/bash
# M2 (2 nodes x 4 H100, EP8 / FSDP2 over both nodes; run by node_entry.sh on node 0). Trainer-only replays use
# the fixed B200 rollout (reference/b200-rollout0.pt) through --load-debug-rollout-data; the arms differ only in
# the RL_KERNEL_INKLING2_* environment (strict_env.sh).
#  a native   : native replay, all 256 samples
#  b pass     : RL-Kernel package in passthrough mode, same replay          -> bitwise equal to a
#  c native16 : native replay of a 16-sample slice (2 prompts x 8)
#  d bound16  : strict replay of the slice, with readback                   -> 48 visits, no fallback, finite
#  e bound_real: one real GRPO step (SGLang rollout of 16 samples) strict   -> finishes, finite loss, readback
#  f parity   : bound16 trainer old_log_probs vs forward_full, 1 GPU      -> bitwise equal
set -x
# ARITH (v2 or v3) is passed on the sbatch line; strict_env.sh defaults to v2. m2_gates.py checks that every strict
# readback line and the parity report carry it.
export ARITH=${ARITH:-v2}
echo "ARITH=$ARITH" > $RUN/arith.txt
source $THIS/scripts/lib_train.sh
mkdir -p $RUN/data $RUN/data16
cp $THIS/reference/b200-rollout0.pt $RUN/data/0.pt
python3 $THIS/scripts/slice_rollout.py $RUN/data/0.pt $RUN/data16/0.pt 16
EXTRA="--load-debug-rollout-data $RUN/data/{rollout_id}.pt"
SLICE="--rollout-batch-size 2 --global-batch-size 16"
run_miles 1 "$EXTRA --dump-details $RUN/native/dump" native; echo "native rc=$?"
( source $THIS/scripts/strict_env.sh passthrough; run_miles 1 "$EXTRA --dump-details $RUN/pass/dump" pass ); echo "pass rc=$?"
python3 $THIS/scripts/cmp_dumps.py $RUN/native/dump $RUN/pass/dump $RUN/cmp_native_pass.json
run_miles 1 "--load-debug-rollout-data $RUN/data16/{rollout_id}.pt $SLICE --dump-details $RUN/native16/dump" native16; echo "native16 rc=$?"
( READBACK=$RUN/bound16/readback; source $THIS/scripts/strict_env.sh strict
  run_miles 1 "--load-debug-rollout-data $RUN/data16/{rollout_id}.pt $SLICE --dump-details $RUN/bound16/dump" bound16 ); echo "bound16 rc=$?"
python3 $THIS/scripts/cmp_dumps.py $RUN/native16/dump $RUN/bound16/dump $RUN/cmp_native16_bound16.json
( READBACK=$RUN/bound_real/readback; source $THIS/scripts/strict_env.sh strict
  run_miles 1 "$SLICE --dump-details $RUN/bound_real/dump" bound_real ); echo "bound_real rc=$?"
( source $THIS/scripts/strict_env.sh strict; cd /root/miles
  CUDA_VISIBLE_DEVICES=0 python3 -m rl_engine.validation.models.inkling2.miles_strict_parity --dump $RUN/bound16/dump \
    --checkpoint $WORK/models/Inkling-2-Mini-bf16 --samples 16 --pack 1 --out $RUN/parity_bound16.json > $RUN/parity.log 2>&1
  echo "parity rc=$?" )
python3 $THIS/scripts/m2_gates.py $RUN | tee $RUN/gates.txt
