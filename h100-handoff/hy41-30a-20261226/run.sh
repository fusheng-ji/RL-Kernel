#!/bin/bash
# RFC #1408 row 30a on H100. Usage: bash run.sh <OUT> [python]
# Run it on the first node of the allocation, from the root of a clean checkout of this branch. It
# builds the extension inside that checkout and installs nothing.
# NODES=2 adds the EP sizes that need two nodes; it starts them with srun. An EP size that does not
# fit is reported as NOT RUN.
# <OUT>/return goes on the results branch; <OUT>/raw keeps the full logs on the machine.
# The last line of <OUT>/return/summary.txt starts with RESULT PASS or RESULT FAIL.
# DRY=1 needs no GPU: it runs the CPU tests and a small gloo check. It tests this script and always FAILs.
# ANY_GPU=1 accepts another GPU type, for a rehearsal; the summary then says so.
set -uo pipefail
OUT=${1:?output directory}
PY=$(command -v "${2:-python}") || { echo "no python"; exit 2; }
DRY=${DRY:-0} NODES=${NODES:-1}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
cd "$ROOT" || exit 2
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd) || exit 2
[ -z "$(ls -A "$OUT")" ] || { echo "$OUT is not empty"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the checkout has changes"; exit 2; }
CODE=59543d74a5e34371ca2fcbd4ac83dba76911c301
RET=$OUT/return RAW=$OUT/raw
mkdir "$RET" "$RAW"
WORK=$(mktemp -d /tmp/hy41-XXXXXX)
export ROOT PY RAW PYTHONPATH=$ROOT PYTHONDONTWRITEBYTECODE=1 TMPDIR=$WORK
export RLK_GIT_SHA=$CODE NCCL_DEBUG=WARN
PREFIX=$("$PY" -c 'import sys; print(sys.prefix)')
HOSTS=""
[ -n "${SLURM_JOB_NODELIST:-}" ] && HOSTS=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd' ')
export HOSTS

redact() { # paths, user, host, addresses and device ids never leave the machine
  find "$RET" -type f | while read -r f; do
    WORK="$WORK" PREFIX="$PREFIX" OUT="$OUT" CUDA="${CUDA_HOME:-}" "$PY" - "$f" <<'PYEOF'
import getpass, os, re, socket, sys
text = open(sys.argv[1], errors="replace").read()
names = [(os.environ[k], f"<{k}>") for k in ("WORK", "OUT", "ROOT", "PREFIX", "CUDA")]
names += [(os.path.realpath(p), n) for p, n in names if p]
names += [(os.path.expanduser("~"), "<HOME>")]
for value, name in sorted(set(names), key=lambda v: -len(v[0])):
    if len(value) > 3:
        text = text.replace(value, name)
hosts = [socket.gethostname(), *os.environ["HOSTS"].split()]
for value in {getpass.getuser(), *hosts, *(h.split(".")[0] for h in hosts)}:
    if len(value) > 2:
        text = re.sub(  # with the domain, if there is one
            rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])(\.[a-z][a-z0-9-]*)*", "<REDACTED>", text)
text = re.sub(r"GPU-[0-9a-f-]{36}", "<GPU>", text)
text = re.sub(r"\b\d{1,3}(\.\d{1,3}){3}\b(?!\.\d)", lambda m: "<IP>" if all(
    int(x) < 256 for x in m[0].split(".")) else m[0], text)
text = re.sub(r"\b([0-9A-Fa-f]{8}|[0-9A-Fa-f]{4}):[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]\b", "<PCI>", text)
open(sys.argv[1], "w").write(text)
PYEOF
  done
}
trap 'redact; rm -rf "$WORK"' EXIT

fail=0 ran="" notrun=""
say() { echo "$*" | tee -a "$RET/summary.txt"; }
stop() { say "$*"; say "RESULT FAIL"; exit 1; }
say "code $CODE, handoff $(git rev-parse HEAD)"
git diff --quiet $CODE HEAD -- . ':!h100-handoff' || stop "the tree is not $CODE plus this folder"

"$PY" - >"$RET/env.txt" 2>&1 <<'PYEOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print(torch.cuda.device_count(), "GPUs on this node")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(), "SM%d%d" % torch.cuda.get_device_capability())
    print("NCCL", ".".join(map(str, torch.cuda.nccl.version())))
PYEOF
echo "nodes: $NODES" >>"$RET/env.txt"
cat "$RET/env.txt"

# srun can give a step fewer GPUs than this shell sees. Find that out now, not at EP8.
check_nodes() {
  local seen
  [ "$(wc -w <<<"$HOSTS")" -ge "$NODES" ] || stop "NODES=$NODES needs a Slurm allocation with that many nodes"
  # shellcheck disable=SC2016,SC2086
  seen=$(timeout 300 srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 ${SRUN_ARGS:-} bash -c \
    '[ -d "$RAW" ] && cd "$ROOT" && "$PY" -c "import torch; print(\"gpus\", torch.cuda.device_count())"' \
    2>"$RAW/srun.txt" | grep '^gpus ' | sort | uniq -c | awk '{print $1 "x" $3}' | paste -sd' ')
  [ "$seen" = "${NODES}x$GPUS" ] ||
    stop "srun must see $GPUS GPUs, the checkout and <OUT> on $NODES nodes; got '$seen' (nodes x GPUs), see SRUN_ARGS"
  say "srun: $GPUS GPUs on each of $NODES nodes"
}

GPUS=0
if [ "$DRY" != 1 ]; then
  GPUS=$("$PY" -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null) || GPUS=0
  case "$GPUS" in 2 | 4 | 8) ;; *) stop "need 2, 4 or 8 visible GPUs, found $GPUS" ;; esac
  if ! "$PY" -c 'import torch; assert torch.cuda.get_device_capability()[0] == 9' 2>/dev/null; then
    [ "${ANY_GPU:-0}" = 1 ] || stop "need H100"
    say "rehearsal on another GPU type, no H100 evidence"
  fi
  nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv >"$RET/nvidia-smi.txt" 2>&1
  [ "$NODES" = 1 ] || check_nodes
  # The extension of another checkout may be on the path, so build and check this one.
  rm -f rl_engine/_C*.so
  RL_KERNEL_REQUIRE_EXT=1 "$PY" setup.py build_ext --inplace >"$RAW/build.txt" 2>&1 ||
    { tail -n 30 "$RAW/build.txt" >"$RET/build.txt"; stop "build failed, see build.txt"; }
  "$PY" - <<'PYEOF' || stop "the wrong extension was loaded"
import os, rl_engine._C as c
assert os.path.realpath(c.__file__).startswith(os.path.realpath(os.environ["ROOT"]) + os.sep), c.__file__
assert hasattr(c, "moe_route_plan_top16") and hasattr(c, "k31_moe_combine")
PYEOF
  say "build: ok [${SECONDS} s]"
fi

# path, expected number of passed tests. A skipped GPU test would be a false pass.
tests() {
  local name last
  name=$(basename "$1" .py)
  timeout 900 "$PY" -m pytest "$1" -v -rfs -p no:cacheprovider --tb=short >"$RAW/$name.txt" 2>&1
  last=$(tail -n 1 "$RAW/$name.txt" | tr -d '=' | sed 's/^ *//; s/ *$//')
  { grep -E '^(FAILED|ERROR|SKIPPED|E  )' "$RAW/$name.txt" | cut -c1-400; echo "$last"; } >"$RET/$name.txt"
  case "$last" in
    "$2 passed in "* | "$2 passed, "*" warning"*) say "$name: $last" ;;
    *) say "$name: $last [NOT AS EXPECTED, want $2 passed]"; fail=1 ;;
  esac
}
tests tests/distributed/ep/test_hy41_moe_ep.py 29
tests tests/models/hy41_flash/test_reference_experts.py 5
tests tests/distributed/ep/test_ep_exchange.py 27
tests tests/distributed/ep/test_ep_expert.py 12
tests tests/distributed/ep/test_ep_plan.py 48
tests tests/ops/moe/test_hy41_route_plan.py 138
tests tests/ops/moe/test_route_plan.py 133

# One EP size per step, so one failure does not stop the others.
ep() {
  local n=$1 nodes=1 code
  shift
  if [ "$n" -gt "$GPUS" ]; then
    nodes=$((GPUS > 0 ? n / GPUS : 0))
    if [ "$nodes" = 0 ] || [ "$nodes" -gt "$NODES" ]; then
      say "EP$n: NOT RUN, does not fit on $NODES node(s) with $GPUS GPUs"
      notrun="$notrun EP$n"
      return
    fi
  fi
  if [ "$nodes" = 1 ]; then
    timeout 900 "$PY" -m torch.distributed.run --standalone --nproc-per-node "$n" \
      scripts/check_hy41_moe_ep.py --out-dir "$RAW" "$@" >"$RAW/ep$n.txt" 2>&1
    code=$?
  else
    local hosts
    hosts=$(tr ' ' '\n' <<<"$HOSTS" | head -n "$nodes" | paste -sd,)
    export NN=$nodes G=$GPUS N=$n HEAD=${hosts%%,*} PORT=$((${PORT_BASE:-29500} + n))
    # The checkout and <OUT> must be on a file system that all nodes share.
    # shellcheck disable=SC2016,SC2086
    timeout 900 srun --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 --nodelist="$hosts" \
      --kill-on-bad-exit=1 ${SRUN_ARGS:-} bash -c '
      cd "$ROOT" || exit 2
      TMPDIR=$(mktemp -d /tmp/hy41-XXXXXX); export TMPDIR
      trap "rm -rf \"$TMPDIR\"" EXIT
      export NCCL_RUNTIME_CONNECT=${NCCL_RUNTIME_CONNECT:-0}
      "$PY" -m torch.distributed.run --nnodes "$NN" --nproc-per-node "$G" \
        --rdzv-backend c10d --rdzv-endpoint "$HEAD:$PORT" --rdzv-id "hy41-$N" \
        scripts/check_hy41_moe_ep.py --out-dir "$RAW" "$@"' _ "$@" >"$RAW/ep$n.txt" 2>&1
    code=$?
  fi
  grep -E '^\[ep[0-9]+\] [a-z_]+: pass=' "$RAW/ep$n.txt" >"$RET/ep$n.txt"
  if [ $code = 0 ] && [ -f "$RAW/ep${n}_report.json" ]; then
    cp "$RAW/ep${n}_report.json" "$RET/"
    say "EP$n: pass on $nodes node(s) [$SECONDS s]"
    ran="$ran EP$n"
  else
    grep -vE 'Warning|^ *return func' "$RAW/ep$n.txt" | tail -n 40 | cut -c1-400 >>"$RET/ep$n.txt"
    [ -f "$RAW/ep${n}_report.json" ] && cp "$RAW/ep${n}_report.json" "$RET/"
    say "EP$n: FAILED, exit code $code [$SECONDS s]"
    fail=1
  fi
}
if [ "$DRY" = 1 ]; then
  [ "$NODES" = 1 ] || check_nodes
  GPUS=4
  export OMP_NUM_THREADS=2
  for n in 2 4 8 16 32; do ep $n --backend gloo --ffn 8 --tokens 32 --timing-iters 1; done
else
  for n in 2 4 8 16 32; do ep $n; done
fi

"$PY" "$HERE/collect.py" "$RAW" >"$RET/numbers.txt" 2>&1 || { say "collect.py: see numbers.txt"; fail=1; }
cat "$RET/numbers.txt"
case "$ran" in *" EP2 EP4"*) ;; *) say "EP2 and EP4 are the minimum for a PASS"; fail=1 ;; esac
[ -z "$(git status --porcelain --untracked-files=no)" ] || { say "the run changed the checkout"; fail=1; }
[ "$DRY" = 1 ] && { say "dry run, no H100 evidence"; fail=1; }
say "NOT RUN:${notrun:- none}"
[ $fail = 0 ] && say "RESULT PASS for$ran" || say "RESULT FAIL"
exit $fail
