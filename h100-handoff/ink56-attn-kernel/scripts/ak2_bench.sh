#!/bin/bash
# AK2: single-layer timing and cross-checks against flex (Miles relative_attention) and FA4 (SGLang).
source "$THIS/scripts/common.sh"
python benchmarks/inkling2_strict_attention_bench.py --json "$RUN/bench.json" 2>&1 | tee "$RUN/bench.log"
python "$THIS/scripts/check_gates.py" AK2 "$RUN"
