#!/bin/bash
# M1 (1 H100, ~10 min): the Miles model built through the RL-Kernel package in strict mode vs the shared strict
# model's forward_full, bit for bit. (a) tiny random model with backward, ARITH=v1 (the v2 kernels need the released
# geometry: head_dim 128, d_rel 16); (b) the real checkpoint without grad for ARITH=v1, v2 and v3, each in two
# processes (Miles strict model, then the strict model): both 50 GB models do not fit one 80 GB card.
set -x
cd /root/miles
CK=$WORK/models/Inkling-2-Mini-bf16
( ARITH=v1; source $THIS/scripts/strict_env.sh strict
  python3 -m rl_engine.validation.models.inkling2.miles_binding_check --tiny --grad \
    --workdir $RUN/tiny --out $RUN/tiny.json > $RUN/tiny.log 2>&1; echo "tiny rc=$?"
  tail -4 $RUN/tiny.log )
for A in v1 v2 v3; do
  ( ARITH=$A; source $THIS/scripts/strict_env.sh strict
    python3 $THIS/scripts/m1_two_phase.py miles --checkpoint $CK --tokens-from $THIS/reference/b200-rollout0.pt \
      --samples 2 --pack 1 --out $RUN/real_miles_$A.pt > $RUN/real_miles_$A.log 2>&1; echo "real $A miles rc=$?"
    python3 $THIS/scripts/m1_two_phase.py strict --checkpoint $CK --miles $RUN/real_miles_$A.pt \
      --out $RUN/real_$A.json > $RUN/real_strict_$A.log 2>&1; echo "real $A strict rc=$?"
    tail -3 $RUN/real_strict_$A.log )
done
