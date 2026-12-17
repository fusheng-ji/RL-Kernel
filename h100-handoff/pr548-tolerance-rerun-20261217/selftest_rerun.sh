#!/usr/bin/env bash
# Selftest for the PR #548 FP32 rerun: no tensors needed, about 1 min.
#   bash selftest_rerun.sh <src> <trainer-python>
# 1. <src> is the clean proposal commit;
# 2. the proposal's own unit tests pass on CPU in the trainer environment (rule, scalars,
#    negative controls, contract guards);
# 3. the summarizer passes its own selftest.
set -uo pipefail
src=$1 python_bin=$2
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
expected=0f2cc3e05afff146c406d2d7ae086c345b194c91
ok=1
check() { if "$@"; then echo "ok   $label"; else echo "FAIL $label"; ok=0; fi; }
cd "$src" || exit 2
label="<src> at $expected"; check test "$(git rev-parse HEAD)" == "$expected"
label="<src> clean"; check test -z "$(git status --porcelain --untracked-files=no)"
label="proposal unit tests (CPU)"
check env PYTHONPATH="$src" PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" "$python_bin" -m pytest -q \
  -p no:cacheprovider tests/validation/models/test_qwen3_fixed_update_rule.py \
  tests/validation/models/test_qwen3_fixed_contract_guards.py
label="summarizer selftest"; check "$python_bin" "$here/summarize_rerun.py" --selftest
if (( ok )); then echo PASS; else echo FAIL; exit 1; fi
