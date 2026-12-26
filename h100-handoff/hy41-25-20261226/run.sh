#!/bin/bash
# RFC #1408 row 25, native vLLM rollout with LoRA, on one node with four H100.
# Usage: bash run.sh <OUT> <ENV>      <ENV> comes from setup_env.sh
# Run it from the root of a clean checkout of this branch. It builds and installs nothing.
# <OUT>/return is what goes on the results branch; <OUT>/raw keeps the full logs on the machine.
# The last line of <OUT>/return/summary.txt is RESULT PASS or RESULT FAIL.
# DRY=1 only runs the CPU tests and collects the GPU tests; it tests this script and always FAILs.
# ANY_GPU=1 accepts another GPU type, for a rehearsal; the summary then says so.
set -uo pipefail
OUT=${1:?output directory}
ENV=${2:?environment directory}
DRY=${DRY:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
cd "$ROOT" || exit 2
ENV=$(cd "$ENV" && pwd) || exit 2
PY=$ENV/venv/bin/python
[ -x "$PY" ] && [ -d "$ENV/ref/transformers/models/hy_v4_flash" ] || { echo "run setup_env.sh first"; exit 2; }
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd)
[ -z "$(ls -A "$OUT")" ] || { echo "$OUT is not empty"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the checkout has changes"; exit 2; }
RET=$OUT/return RAW=$OUT/raw
mkdir "$RET" "$RAW"
# Short on purpose: vLLM's IPC sockets fail under a long TMPDIR.
WORK=$(mktemp -d /tmp/hy41-XXXXXX)
export TMPDIR=$WORK PYTHONDONTWRITEBYTECODE=1 PATH=$ENV/venv/bin:${CUDA_HOME:+$CUDA_HOME/bin:}$PATH
export VLLM_CACHE_ROOT=$WORK/vllm TRITON_CACHE_DIR=$WORK/triton XDG_CACHE_HOME=$WORK/xdg
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 RL_KERNEL_HY41_REFERENCE=$ENV/ref
unset PYTHONPATH RL_KERNEL_HY41_RELEASE RL_KERNEL_HY41_ROLLOUT

redact() { # paths, user, host, addresses and device ids never leave the machine
  find "$RET" -type f | while read -r f; do
    ROOT="$ROOT" WORK="$WORK" ENVDIR="$ENV" OUT="$OUT" CUDA="${CUDA_HOME:-}" "$PY" - "$f" <<'PYEOF'
import getpass, os, re, socket, sys
text = open(sys.argv[1], errors="replace").read()
names = [(os.environ[k], f"<{k}>") for k in ("WORK", "OUT", "ROOT", "ENVDIR", "CUDA")]
names += [(os.path.realpath(p), n) for p, n in names if p]
names += [(os.path.expanduser("~"), "<HOME>")]
for value, name in sorted(set(names), key=lambda v: -len(v[0])):
    if len(value) > 3:
        text = text.replace(value, name)
host = socket.gethostname()
for value in {host, host.split(".")[0], getpass.getuser()}:
    if len(value) > 2:
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", "<REDACTED>", text)
text = re.sub(r"GPU-[0-9a-f-]{36}", "<GPU>", text)
text = re.sub(r"\b\d{1,3}(\.\d{1,3}){3}\b(?!\.\d)", lambda m: "<IP>" if all(
    int(x) < 256 for x in m[0].split(".")) else m[0], text)
text = re.sub(r"\b([0-9A-Fa-f]{8}|[0-9A-Fa-f]{4}):[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]\b", "<PCI>", text)
open(sys.argv[1], "w").write(text)
PYEOF
  done
}
trap 'redact; rm -rf "$WORK"' EXIT
trap 'kill $(jobs -p) 2>/dev/null; exit 143' TERM INT

fail=0
say() { echo "$*" | tee -a "$RET/summary.txt"; }
CODE=33f6e55afaa88df7c7e16b2e95a7112c9c5af54d
say "code $CODE, handoff $(git rev-parse HEAD)"
git diff --quiet $CODE HEAD -- . ':!h100-handoff' ||
  { say "the tree is not $CODE plus this folder"; say "RESULT FAIL"; exit 1; }
"$PY" - >"$RET/env.txt" 2>&1 <<'PYEOF'
import importlib.metadata as m
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
for p in ("vllm", "triton", "flashinfer-python", "transformers"):
    print(p, m.version(p))
print(torch.cuda.device_count(), "GPUs")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(), "SM%d%d" % torch.cuda.get_device_capability())
PYEOF
echo "nvcc: $(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' || echo none)" >>"$RET/env.txt"
cat "$RET/env.txt"
if [ "$DRY" != 1 ]; then
  nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv >"$RET/nvidia-smi.txt" 2>&1
  "$PY" -c 'import torch; assert torch.cuda.device_count() == 4' ||
    { say "need exactly four visible GPUs"; say "RESULT FAIL"; exit 1; }
  if ! "$PY" -c 'import torch; assert torch.cuda.get_device_capability()[0] == 9' 2>/dev/null; then
    [ "${ANY_GPU:-0}" = 1 ] || { say "need H100"; say "RESULT FAIL"; exit 1; }
    say "rehearsal on another GPU type, no H100 evidence"
  fi
  command -v nvcc >/dev/null || { say "need nvcc: set CUDA_HOME"; say "RESULT FAIL"; exit 1; }
fi

T=tests/integrations/engines/rollout/vllm
t0=$SECONDS
# name, expected result line, visible GPUs, test file, -k expression
stage() {
  local name=$1 want=$2 gpus=$3 file=$4 pick=$5 code last
  local extra=()
  [ -n "$pick" ] && extra=(-k "$pick")
  [ "$DRY" = 1 ] && [ -n "$gpus" ] && extra+=(--collect-only -q)
  CUDA_VISIBLE_DEVICES=$gpus RL_KERNEL_HY41_REPORT=$RAW/report-$name.json timeout 1200 \
    "$PY" -m pytest -p no:cacheprovider -W ignore -rsfP --tb=short -v --basetemp="$WORK/$name" \
    "$T/$file" "${extra[@]}" >"$RAW/$name.txt" 2>&1
  code=$?
  { grep -E '^(FAILED|ERROR|SKIPPED|E  )|PASSED|FAILED' "$RAW/$name.txt" | cut -c1-400; tail -n 1 "$RAW/$name.txt"; } >"$RET/$name.txt"
  last=$(tail -n 1 "$RAW/$name.txt" | tr -d '=' | sed 's/^ *//')
  case "$last" in "$want in "* | "$want, "*" deselected in "*) ;; *) code=1 ;; esac
  # The one test for the released weights must be the only thing that is skipped.
  [ -n "$gpus" ] && [ "$DRY" != 1 ] && [ "$(grep -c '^SKIPPED.*random weights' "$RAW/$name.txt")" != 1 ] && code=1
  echo "$name: $last" >"$WORK/$name.line"
  return $code
}
finish() { # name, pid
  local ok=ok
  wait "$2" || { ok="NOT AS EXPECTED"; fail=1; }
  say "$(cat "$WORK/$1.line" 2>/dev/null || echo "$1: died") [$ok, $((SECONDS - t0)) s]"
}
G="30 passed, 1 skipped"
VL="not (text or tp2 or ep2 or tp4 or ep4 or release_ep8 or release_tp8)" # "vl" would match the folder "vllm"
F=test_hy41_flash_gpu.py
stage vl "$G" 0 $F "$VL" & a=$!
stage text "$G" 1 $F text & b=$!
stage tp2 "$G" 2,3 $F tp2 & c=$!
stage checks "55 passed" "" test_hy41_flash_checks.py "" & d=$!
stage vllm_lora "57 passed" "" test_hy41_flash_vllm_lora.py "" & e=$!
finish checks $d; finish vllm_lora $e; finish vl $a; finish text $b; finish tp2 $c
for name in ep2 tp4 ep4; do
  gpus=0,1,2,3; [ $name = ep2 ] && gpus=0,1
  stage $name "$G" $gpus $F $name & finish $name $!
done
"$PY" "$HERE/collect.py" "$RAW" >"$RET/numbers.txt" 2>&1 || { say "collect.py failed"; fail=1; }
cat "$RET/numbers.txt"
# Which kernels vLLM chose here; B200 uses other ones for the experts.
(cd "$RAW" && grep -oE 'Using [A-Za-z0-9_]+ .*(backend|MoE|[Aa]ttention).*' ./*.txt) | cut -c1-200 | sort | uniq -c >"$RET/kernels.txt"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { say "the run changed the checkout"; fail=1; }
[ "$DRY" = 1 ] && { say "dry run, no H100 evidence"; fail=1; }
[ $fail = 0 ] && say "RESULT PASS" || say "RESULT FAIL"
exit $fail
