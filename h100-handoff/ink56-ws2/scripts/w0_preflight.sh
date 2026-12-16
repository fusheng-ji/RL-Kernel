#!/bin/bash
# W0 (one node, all its GPUs, no Ray): identity of image / checkout / checkpoint, CPU unit tests, the multi-GPU
# EP and FSDP2 tests (fixed-tree reduce-scatter, slot-ordered dispatch backward, INK-21 visit fold vs an untied
# reference), and the reduce-scatter micro-benchmark. In the image rl_engine._C is not built, so the IPC variants
# skip and the reduce-scatter runs the all_to_all path (same tree, same bits).
set -x
cd $RLK
export PYTHONPATH=$RLK${PYTHONPATH:+:$PYTHONPATH}
N=$(nvidia-smi -L | wc -l)
{
  echo "rlk_head $(git -c safe.directory=$RLK -C $RLK rev-parse HEAD 2>/dev/null || cat $RLK/SNAP_BASE)"
  echo "rlk_tree $(git -c safe.directory=$RLK -C $RLK rev-parse HEAD^{tree} 2>/dev/null)"
  echo "rlk_status [$(git -c safe.directory=$RLK -C $RLK status --porcelain 2>/dev/null | tr '\n' ' ')]"
  echo "miles $(git -C /root/miles rev-parse HEAD 2>/dev/null)"
  python3 -c "import torch, sglang; print('torch', torch.__version__, 'sglang', sglang.__version__)"
  nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader | sort | uniq -c
  echo "gpus $N"
  sha256sum $WORK/models/Inkling-2-Mini-bf16/model.safetensors.index.json $WORK/models/Inkling-2-Mini-bf16/config.json
} > $RUN/identity.txt 2>&1
cat $RUN/identity.txt
T="tests/distributed/ep/test_inkling2_ep.py tests/distributed/dp/test_inkling2_fsdp.py tests/integrations/inkling2/test_weight_sync.py"
python3 -m pytest -q $T -p no:cacheprovider -rs > $RUN/pytest_cpu.txt 2>&1; echo "pytest cpu rc=$?"; tail -1 $RUN/pytest_cpu.txt
# one test file per torchrun (each file owns its process group); per-rank logs; 15 min cap each
for n in $N 2 1; do
  for t in ep/test_inkling2_ep.py dp/test_inkling2_fsdp.py; do
    name=$(basename $t .py)_$n
    timeout 900 python3 -m torch.distributed.run --standalone --nproc-per-node $n --redirects 3 --log-dir $RUN/logs_$name \
      -m pytest -q tests/distributed/$t -k "distributed_gpu or inkling2_fsdp" -p no:cacheprovider -rs > $RUN/pytest_$name.txt 2>&1
    echo "pytest $name rc=$?"; cat $(find $RUN/logs_$name -name stdout.log | sort | head -1) 2>/dev/null | grep -E "passed|failed|error" | tail -1
  done
done
python3 -m torch.distributed.run --standalone --nproc-per-node $N $THIS/scripts/bench_rs.py > $RUN/bench_rs.txt 2>&1; echo "bench rc=$?"; tail -1 $RUN/bench_rs.txt
