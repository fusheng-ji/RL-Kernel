#!/bin/bash
# Collector report for one E3 ladder run (h6_short_strict.sh <N>): e3_collect.sh's strict half with the step count in
# the output names (e3_collect.sh writes h100_strict_100_* and pairs with arm A's 100-step H6). No arm A report here:
# the native H100 short runs (H5) have no dump. Called by h6_short_strict.sh on node 0 inside the container; can be
# rerun by hand there with WORK and RUN set.
# usage: e3_collect_steps.sh <N>     Output: $RUN/reports/h100_strict_<N>_{perf,e2e}.json
set -u
N=${1:?usage: e3_collect_steps.sh <steps>}
RLK=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=$RUN/reports
mkdir -p "$OUT"
# Identity as in e3_collect.sh (same image, weights, dataset and recipe file).
COMMON=(--platform cuda --hardware H100 --gpu-count 8 --ep 8 --rollout-tp 1 --miles-revision 1e1d3fe8
        --sglang-revision 99f0be56+partial-load-patch
        --checkpoint-sha256 10cb747ebae84b26f35740159a4ba880bc33ffd78e92610af1367320aacc3480
        --dataset "$WORK/datasets/dapo-math-17k/dapo-math-17k.jsonl" --recipe /root/miles/scripts/run_inkling2_mini.py)
cd "$RLK"   # python -m puts the working directory first on sys.path: import rl_engine from <RLK>, not from elsewhere
rm -rf "$OUT/view_strict"
python3 "$E2E/e3_view.py" "$RUN" "$OUT/view_strict" --readback "$RUN/readback"
PYTHONPATH=$RLK python3 -m rl_engine.validation.models.inkling2.miles_run_report "$OUT/view_strict" \
  --out "$OUT/h100_strict_$N" --mode strict "${COMMON[@]}" --dump "$RUN/run/dump" --readback "$OUT/view_strict/readback"
echo "strict report rc=$?"
ls -la "$OUT"
