#!/bin/bash
# W3 (INK-36): SGLang TP1 / TP2 / TP4 readback of the BF16 checkpoint. One server at a time on GPUs 0..tp-1; each
# TP rank's per-parameter GPU checksums are compared with the shard layout rebuilt from the checkpoint (expected side
# on GPU 0 after the server exits). TP2 / TP4 clean -> qualify_tp_ep "qualified".
set -x
cd /root/miles
export PYTHONPATH=$RLK${PYTHONPATH:+:$PYTHONPATH}
MEM=${SG_MEM:-0.80}
for tp in ${WS2_TPS:-1 2 4}; do
  python3 -m rl_engine.integrations.common.inkling2_sglang_readback --checkpoint $WORK/models/Inkling-2-Mini-bf16 \
    --tp $tp --mem-fraction $MEM --expected-device cuda:0 --out $RUN/tp$tp.json > $RUN/tp$tp.log 2>&1
  echo "tp$tp rc=$?"; tail -1 $RUN/tp$tp.log
  pkill -9 -f "[s]glang.launch_server"; sleep 5
done
python3 $THIS/scripts/gates.py $RUN | tee $RUN/gates.txt
