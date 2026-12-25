#!/bin/bash
# RFC #1408 17a, 17b, 17c on one H100. Usage: bash run.sh <OUT> [python]
# Run it from the root of a clean checkout of this branch. It builds the extension inside that
# checkout and installs nothing. The last line of <OUT>/summary.txt is RESULT PASS or RESULT FAIL.
# DRY=1 skips the build, the GPU checks and the timings; it only tests this script and always FAILs.
set -uo pipefail
OUT=${1:?output directory}
PY=${2:-python}
DRY=${DRY:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
cd "$ROOT" || exit 2
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd)
[ -z "$(ls -A "$OUT")" ] || { echo "$OUT is not empty"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the checkout has changes"; exit 2; }
WORK=$(mktemp -d /tmp/hy41-XXXXXX)
export PYTHONPATH=$ROOT PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=$WORK/triton TMPDIR=$WORK
PREFIX=$($PY -c 'import sys; print(sys.prefix)')

redact() { # paths, user, host and GPU ids never leave the machine
  local f
  find "$OUT" -type f | while read -r f; do
    ROOT="$ROOT" WORK="$WORK" PREFIX="$PREFIX" OUT="$OUT" "$PY" - "$f" <<'PYEOF'
import getpass, os, re, socket, sys
text = open(sys.argv[1], errors="replace").read()
names = [(os.environ[k], f"<{k}>") for k in ("WORK", "OUT", "ROOT", "PREFIX")]
names += [(os.path.realpath(p), n) for p, n in names]
names += [(os.path.expanduser("~"), "<HOME>")]
for value, name in sorted(set(names), key=lambda v: -len(v[0])):
    if len(value) > 3:
        text = text.replace(value, name)
host = socket.gethostname()
for value in {host, host.split(".")[0], getpass.getuser()}:
    if len(value) > 2:
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", "<REDACTED>", text)
text = re.sub(r"GPU-[0-9a-f-]{36}", "<GPU>", text)
open(sys.argv[1], "w").write(text)
PYEOF
  done
}
trap 'redact; rm -rf "$WORK"' EXIT

fail=0
say() { echo "$*" | tee -a "$OUT/summary.txt"; }
CODE=68eb304e62f3c6854515c66efdb0e7cbedf0d977
say "code $CODE, handoff $(git rev-parse HEAD)"
git diff --quiet $CODE HEAD -- . ':!h100-handoff' ||
  { say "the tree is not $CODE plus this folder"; say "RESULT FAIL"; exit 1; }

$PY - >"$OUT/env.txt" 2>&1 <<'PYEOF'
import torch, triton
print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(), "SM%d%d" % torch.cuda.get_device_capability())
PYEOF
cat "$OUT/env.txt"
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-gpu=name,driver_version --format=csv >"$OUT/nvidia-smi.txt" 2>&1
  $PY -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1' ||
    { say "need exactly one visible GPU"; say "RESULT FAIL"; exit 1; }
  # The other sources may be built for another torch, so this checkout needs its own extension.
  rm -f rl_engine/_C*.so
  if ! RL_KERNEL_REQUIRE_EXT=1 $PY setup.py build_ext --inplace >"$OUT/build.txt" 2>&1; then
    say "build failed, see build.txt"; say "RESULT FAIL"; exit 1
  fi
  tail -n 5 "$OUT/build.txt" >"$WORK/tail" && mv "$WORK/tail" "$OUT/build.txt"
  $PY -c "import os, rl_engine._C as c; assert os.path.realpath(c.__file__).startswith(os.path.realpath('$ROOT')), c.__file__" ||
    { say "the wrong extension was loaded"; say "RESULT FAIL"; exit 1; }
fi

for f in ops/moe/test_hy41_latent_proj ops/moe/test_hy41_route_plan ops/moe/test_route_plan \
  distributed/ep/test_ep_plan; do
  t=$(basename "$f")
  $PY -m pytest "tests/$f.py" -v -rfs -p no:cacheprovider >"$OUT/$t.txt" 2>&1 || fail=1
  last=$(tail -n 1 "$OUT/$t.txt")
  say "$t: $last"
  # A skipped GPU test would be a false pass.
  case "$last" in *skipped*) say "$t: skipped tests count as a failure"; fail=1 ;; esac
done

if [ "$DRY" != 1 ]; then
  $PY "$HERE/batch_probe.py" >"$OUT/batch_probe.txt" 2>&1 || fail=1
  say "batch probe: $(tail -n 1 "$OUT/batch_probe.txt")"
  grep -q '^ROWS EQUAL$' "$OUT/batch_probe.txt" || fail=1
  # The fallback kernel is not part of the PR. Its result is reported, not gated.
  $PY "$HERE/fallback_probe.py" >"$OUT/fallback_probe.txt" 2>&1
  say "fallback probe (not gated): $(tail -n 1 "$OUT/fallback_probe.txt")"
  # Timings are reported, not gated. A crash is a failure.
  $PY -m benchmarks.benchmark_hy41_latent_proj >"$OUT/bench_17a.txt" 2>&1 || { say "bench 17a crashed"; fail=1; }
  $PY -m benchmarks.benchmark_hy41_moe_combine >"$OUT/bench_17bc.txt" 2>&1 || { say "bench 17bc crashed"; fail=1; }
fi
[ -z "$(git status --porcelain --untracked-files=no)" ] || { say "the run changed the checkout"; fail=1; }
[ "$DRY" = 1 ] && { say "dry run, no H100 evidence"; fail=1; }
[ $fail = 0 ] && say "RESULT PASS" || say "RESULT FAIL"
exit $fail
