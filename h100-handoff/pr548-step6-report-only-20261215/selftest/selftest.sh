#!/usr/bin/env bash
# Control-flow self-test of run_step6_report_only.sh and summarize_report_only.py with a fake
# trainer Python (no GPU, no model, a few seconds). Needs git, python3 and nvidia-smi or a stub.
# Usage: bash selftest.sh   (from anywhere inside this handoff checkout); prints PASS or FAIL.
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
handoff=$(dirname "$here")
repo=$(git -C "$here" rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'git -C "$repo" worktree remove --force "$tmp/src" >/dev/null 2>&1; rm -rf "$tmp"' EXIT
git -C "$repo" worktree add -q --detach "$tmp/src" HEAD
command -v nvidia-smi >/dev/null || { mkdir -p "$tmp/bin"; printf '#!/bin/sh\necho stub\n' > "$tmp/bin/nvidia-smi"; chmod +x "$tmp/bin/nvidia-smi"; export PATH="$tmp/bin:$PATH"; }
# Call the fake trainer through a generated wrapper, so the test does not depend on the
# execute bit of fake_python.py in the checkout.
mkdir -p "$tmp/bin"
printf '#!/bin/sh\nexec python3 "%s" "$@"\n' "$here/fake_python.py" > "$tmp/bin/fake-python"
chmod +x "$tmp/bin/fake-python"
py="$tmp/bin/fake-python"
# The fake runs write a few KB, so the 150 GB disk guard of the real run would only measure
# the free space of the temp disk. Case 7 sets its own MIN_FREE_GB to test the guard.
export MIN_FREE_GB="${SELFTEST_MIN_FREE_GB:-1}"
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

# A small frozen reference: three tensors per bounds file.
ref="$tmp/ref"; mkdir -p "$ref"
echo '{"status": "frozen"}' > "$ref/acceptance.json"
for f in actor-fp32-repeat-bounds actor-cross-precision-bounds actor-bf16-repeat-bounds \
         critic-fp32-repeat-bounds critic-cross-precision-bounds critic-bf16-repeat-bounds; do
  echo '{"bounds": {"0/scores": {"max_abs": 1e-4}, "0/update/w": {"max_abs": 1e-6}, "1/update/w": {"max_abs": 1e-6}}}' > "$ref/$f.json"
done
run() { bash "$handoff/run_step6_report_only.sh" "$tmp/src" "$py" "$py" "$tmp/overlay" "$tmp/ck" "$ref" "$1" > "$1.out" 2>&1; }
verdict() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['frozen_bound_verdict'])" "$1/summary.json"; }
count() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['counts'].get(sys.argv[2], 0))" "$1/summary.json" "$2"; }

# 1. Everything within the bounds: 13 runs, 5 TP comparisons, 2 tiny; every row pruned.
r="$tmp/all-pass"; run "$r"
check "all-pass exit 0" "[[ \$? == 0 ]]"
check "all-pass verdict PASS" "[[ \$(verdict $r) == PASS ]]"
check "all-pass 20 rows PASS" "[[ \$(count $r PASS) == 20 ]]"
check "all-pass tensors pruned" "[[ -z \$(find $r -name '*.pt') ]]"

# 2. One training run fails, one comparison and one TP comparison over a bound: no stop.
r="$tmp/failures"
FAKE_FAIL_RUN=megatron-fp32-critic-tp2 \
FAKE_FAIL_COMPARE=deepspeed-fp32-actor-tp4,megatron-bf16-critic-tp-comparison run "$r"
check "failures run to the end" "[[ -f $r/DONE ]]"
check "failures verdict FAIL" "[[ \$(verdict $r) == FAIL ]]"
check "failures 2 FAIL" "[[ \$(count $r FAIL) == 2 ]]"
check "failures 1 RUN_FAILED" "[[ \$(count $r RUN_FAILED) == 1 ]]"
check "failures: TP comparison of the failed row not run" "[[ \$(count $r NOT_RUN) == 1 ]]"
check "failures: tiny ran after them" "[[ \$(cat $r/deepspeed-tiny.rc) == 0 ]]"
check "failures: failing rows keep tensors" "[[ -f $r/deepspeed-fp32-actor-tp2/x.pt && -f $r/deepspeed-fp32-actor-tp4/x.pt && -f $r/megatron-bf16-critic-tp4/x.pt && -f $r/megatron-fp32-critic-tp4/x.pt ]]"
check "failures: passing rows pruned" "[[ ! -f $r/megatron-fp32-actor-tp2/x.pt && ! -f $r/deepspeed-bf16-actor-tp4/x.pt ]]"

# 3. Resume: only the step whose .rc was removed runs again.
rm "$r/deepspeed-tiny.rc"
run "$r"
check "resume reruns only the removed step" "[[ \$(grep -c '^\[.*\] begin' $r.out) == 1 && \$(grep -c 'begin deepspeed-tiny' $r.out) == 1 ]]"

# 4. Explained-update rule is an extra column only: an explained FP32 update still FAILs.
r="$tmp/explained"
FAKE_FAIL_COMPARE=megatron-fp32-actor-tp4 FAKE_EXPLAINED=1 run "$r"
check "explained verdict FAIL" "[[ \$(verdict $r) == FAIL ]]"
check "explained: PR-head compare says passed, rule column says explained" \
  "python3 -c \"import json,sys; s=json.load(open('$r/summary.json')); x=[q for q in s['runs'] if q['name']=='megatron-fp32-actor-tp4'][0]; sys.exit(not (x['verdict']=='FAIL' and x['pr_head_status']=='passed' and x['rule_explained']==['0/update/w']))\""

# 5. Per-step cap: a training run over CAP_RUN is recorded as rc 124 (RUN_CAPPED).
r="$tmp/capped"
FAKE_SLEEP=3 CAP_RUN=1 run "$r"
check "capped runs recorded" "[[ \$(count $r RUN_CAPPED) == 13 ]]"

# 6. Total cap: the script stops cleanly and says why.
r="$tmp/total"
FAKE_SLEEP=2 CAP_TOTAL=64 run "$r"
check "total cap stops with exit 3" "[[ \$(cat $r/STOPPED) == total-cap && ! -f $r/DONE ]]"

# 7. Disk guard: stops before a training run when free space is below MIN_FREE_GB.
r="$tmp/disk"
MIN_FREE_GB=999999999 run "$r"
check "disk guard stops" "[[ \$(cat $r/STOPPED) == disk ]]"

if (( fail )); then echo FAIL; exit 1; fi
echo PASS
