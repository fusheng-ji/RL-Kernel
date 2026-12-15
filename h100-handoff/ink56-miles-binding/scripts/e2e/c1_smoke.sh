#!/bin/bash
# C1: arm C smoke, 10 steps with --dump-details (no exports, no checkpoints), native launch layer, strict trainer AND
# strict SGLang rollout. After the run (any rc): e3c_gates.py with E3_STEPS=10, then the #1048 collector report for
# this run only (per-step bit mismatches; arm A is not paired here). Exit code = the run's.
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$E2E/strictc_stage.sh"
( set -x; source "$THIS/scripts/lib_train.sh"; mkdir -p "$RUN/run"; run_miles 10 "--dump-details $RUN/run/dump" run ); rc=$?
echo "c1 rc=$rc" | tee "$RUN/c1_rc.txt"
E3_STEPS=10 python3 "$E2E/e3c_gates.py" "$RUN" | tee "$RUN/e3_gates.txt"
OUT=$RUN/reports; mkdir -p "$OUT"
python3 "$E2E/e3_view.py" "$RUN" "$OUT/view_strict" --readback "$RUN/readback" > "$OUT/view.log" 2>&1
PYTHONPATH=$RLK python3 -m rl_engine.validation.models.inkling2.miles_run_report "$OUT/view_strict" \
  --out "$OUT/h100_strictC_10" --mode strict --platform cuda --hardware H100 --gpu-count 8 --ep 8 --rollout-tp 1 \
  --miles-revision 1e1d3fe8 --sglang-revision 99f0be56+partial-load-patch \
  --checkpoint-sha256 10cb747ebae84b26f35740159a4ba880bc33ffd78e92610af1367320aacc3480 \
  --dataset "$WORK/datasets/dapo-math-17k/dapo-math-17k.jsonl" --recipe /root/miles/scripts/run_inkling2_mini.py \
  --dump "$RUN/run/dump" --readback "$OUT/view_strict/readback" > "$OUT/collect.log" 2>&1
echo "collect rc=$?" | tee -a "$OUT/collect.log"
exit $rc
