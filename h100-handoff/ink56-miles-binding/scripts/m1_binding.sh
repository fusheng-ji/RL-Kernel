#!/bin/bash
# M1 (1 H100, ~30 min): the Miles model built through the RL-Kernel package in strict mode vs the shared strict
# model's forward_full, bit for bit. (a) tiny random model with backward; (b) the real checkpoint without grad,
# in two processes (Miles strict model, then the strict model): both 50 GB models do not fit one 80 GB card.
set -x
source $THIS/scripts/strict_env.sh strict
cd /root/miles
python3 -m rl_engine.validation.models.inkling2.miles_binding_check --tiny --grad \
  --workdir $RUN/tiny --out $RUN/tiny.json > $RUN/tiny.log 2>&1; echo "tiny rc=$?"
tail -4 $RUN/tiny.log
CK=$WORK/models/Inkling-2-Mini-bf16
python3 $THIS/scripts/m1_two_phase.py miles --checkpoint $CK --tokens-from $THIS/reference/b200-rollout0.pt \
  --samples 2 --pack 1 --out $RUN/real_miles.pt > $RUN/real_miles.log 2>&1; echo "real miles rc=$?"
python3 $THIS/scripts/m1_two_phase.py strict --checkpoint $CK --miles $RUN/real_miles.pt \
  --out $RUN/real.json > $RUN/real_strict.log 2>&1; echo "real strict rc=$?"
tail -4 $RUN/real_strict.log
