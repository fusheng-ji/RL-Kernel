#!/bin/bash
# Gate reports for E3 with the #1048 collector (rl_engine/validation/models/inkling2/miles_run_report.py), and the
# same reports for arm A's H6 run when its dump is still on disk. Called by h6_strict.sh on node 0 inside the
# container; can be rerun by hand there with WORK and RUN set (ARM_A overrides arm A's stage directory).
# e3_view.py puts every time source on one clock first (the nodes log local time; see its docstring).
# Output: $RUN/reports/h100_strict_100_{perf,e2e}.json and, if found, h100_native_100_{perf,e2e}.json.
set -u
RLK=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
ARM_A=${ARM_A:-$WORK/runs/h6_run100-r0}
OUT=$RUN/reports
mkdir -p "$OUT"
# Identity as in #879's B200 reports: same image (Miles 1e1d3fe8, SGLang 99f0be56 + partial-load patch), same BF16
# weights (digest of the tensor-hash list), same dataset and recipe file.
COMMON=(--platform cuda --hardware H100 --gpu-count 8 --ep 8 --rollout-tp 1 --miles-revision 1e1d3fe8
        --sglang-revision 99f0be56+partial-load-patch
        --checkpoint-sha256 10cb747ebae84b26f35740159a4ba880bc33ffd78e92610af1367320aacc3480
        --dataset "$WORK/datasets/dapo-math-17k/dapo-math-17k.jsonl" --recipe /root/miles/scripts/run_inkling2_mini.py)
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
rm -rf "$OUT/view_strict" "$OUT/view_native"
python3 "$E2E/e3_view.py" "$RUN" "$OUT/view_strict" --readback "$RUN/readback"
PYTHONPATH=$RLK python3 -m rl_engine.validation.models.inkling2.miles_run_report "$OUT/view_strict" \
  --out "$OUT/h100_strict_100" --mode strict "${COMMON[@]}" --dump "$RUN/run/dump" --readback "$OUT/view_strict/readback"
echo "strict report rc=$?"
if [ -d "$ARM_A/run/dump" ]; then
  python3 "$E2E/e3_view.py" "$ARM_A" "$OUT/view_native"
  PYTHONPATH=$RLK python3 -m rl_engine.validation.models.inkling2.miles_run_report "$OUT/view_native" \
    --out "$OUT/h100_native_100" --mode native "${COMMON[@]}" --dump "$ARM_A/run/dump"
  echo "native report rc=$?"
else
  echo "arm A dump not found ($ARM_A/run/dump): arm A reports skipped"
fi
ls -la "$OUT"
