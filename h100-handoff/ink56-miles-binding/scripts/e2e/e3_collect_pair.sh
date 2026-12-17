#!/bin/bash
# Collector reports for one E-pair job (h6_pair_strict.sh <N>): arm B with e3_collect_steps.sh N, then arm A from
# $RUN/native the same way, then the same-node comparison. Called by h6_pair_strict.sh on node 0 inside the container;
# can be rerun by hand there with WORK and RUN set.
# usage: e3_collect_pair.sh <N>
# Output in $RUN/reports: h100_strict_<N>_{perf,e2e}.json, h100_native_<N>_{perf,e2e}.json,
#   compare_<N>.json (performance.compare_performance(native, strict): step time, tok/s, prefill, decode, peak memory),
#   consistency_<N>.json (miles_ab_summary.arm_consistency per arm: rollout/trainer bit and value mismatches).
set -u
N=${1:?usage: e3_collect_pair.sh <steps>}
RLK=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=$RUN/reports
A=$RUN/native
bash "$E2E/e3_collect_steps.sh" "$N"
cd "$RLK"   # python -m puts the working directory first on sys.path: import rl_engine from <RLK>, not from elsewhere
# Identity as in e3_collect.sh (same image, weights, dataset and recipe file).
COMMON=(--platform cuda --hardware H100 --gpu-count 8 --ep 8 --rollout-tp 1 --miles-revision 1e1d3fe8
        --sglang-revision 99f0be56+partial-load-patch
        --checkpoint-sha256 10cb747ebae84b26f35740159a4ba880bc33ffd78e92610af1367320aacc3480
        --dataset "$WORK/datasets/dapo-math-17k/dapo-math-17k.jsonl" --recipe /root/miles/scripts/run_inkling2_mini.py)
# e3_view.py reads the samplers from the stage directory: arm A shares the job's per-node files
for p in "$RUN"/gpu_mem_node*.csv "$RUN"/sglang_metrics_node*.jsonl; do ln -sfn "$p" "$A/$(basename "$p")"; done
rm -rf "$OUT/view_native"
python3 "$E2E/e3_view.py" "$A" "$OUT/view_native"
PYTHONPATH=$RLK python3 -m rl_engine.validation.models.inkling2.miles_run_report "$OUT/view_native" \
  --out "$OUT/h100_native_$N" --mode native "${COMMON[@]}" --dump "$A/run/dump"
echo "native report rc=$?"
PYTHONPATH=$RLK python3 -m rl_engine.validation.models.inkling2.performance \
  "$OUT/h100_native_${N}_perf.json" "$OUT/h100_strict_${N}_perf.json" > "$OUT/compare_$N.json"
echo "compare rc=$?"
PYTHONPATH=$RLK python3 -c "
import json, sys
from rl_engine.validation.models.inkling2.miles_ab_summary import arm_consistency
out = {arm: arm_consistency(json.load(open(f'{sys.argv[1]}/h100_{arm}_{sys.argv[2]}_e2e.json')))
       for arm in ('native', 'strict')}
json.dump(out, open(f'{sys.argv[1]}/consistency_{sys.argv[2]}.json', 'w'), indent=1)
" "$OUT" "$N"
echo "consistency rc=$?"
ls -la "$OUT"
