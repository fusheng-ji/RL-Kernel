#!/bin/bash
# W2 (INK-41 / INK-58 / INK-60): real GRPO steps with colocated SGLang rollout; after every Miles weight update each
# trainer rank rebuilds the tensors its engine must hold, digests them with SGLang's GPU checksum, reads the engine's
# per-parameter GPU checksums back, compares, flushes the engine cache and publishes the version.
#   sync   : native arm, hooks on, WEIGHT_SYNC_CHECK=enforce (a mismatch fails the run)
#   sync_s : strict arm (strict SGLang package if the checkout has it), hooks on, WEIGHT_SYNC_CHECK=record
# 3 rollouts of 4 prompts x 8 samples (global batch 32): Miles pushes weights after every training step but
# the last, so 2 checked updates per run.
# WS2_ARMS (default "sync sync_s"; spaces, commas or colons) selects arms.
set -x
source $THIS/scripts/lib_train.sh
SMALL="--rollout-batch-size 4 --global-batch-size 32"
ARMS=" $(echo ${WS2_ARMS:-sync sync_s} | tr ",:" "  ") "
if [[ $ARMS == *" sync "* ]]; then
  ( source $THIS/scripts/ws2_env.sh native on $RUN/sync/digests enforce; run_miles 3 "$SMALL" sync ); echo "sync rc=$?"
fi
if [[ $ARMS == *" sync_s "* ]]; then
  ( READBACK=$RUN/sync_s/readback; source $THIS/scripts/ws2_env.sh strict on $RUN/sync_s/digests record
    run_miles 3 "$SMALL" sync_s ); echo "sync_s rc=$?"
fi
python3 $THIS/scripts/gates.py $RUN | tee $RUN/gates.txt
