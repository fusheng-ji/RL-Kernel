#!/bin/bash
# Shared setup for the INK-56 MoE kernel stages. Source it; do not run it.
# Needs: W (detached worktree), WORK (scratch + results), PY (<E>/bin/python),
# TAG (new for every attempt), STAGE (set by the stage script).
set -uo pipefail
: "${W:?set W=<W>, the detached worktree}"
: "${WORK:?set WORK=<WORK>}"
: "${PY:?set PY=<E>/bin/python}"
: "${TAG:?set TAG, a new one for every attempt}"
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$WORK/runs/moe-$STAGE-$TAG"
if [ -e "$OUT" ]; then echo "$OUT exists: use a new TAG"; exit 92; fi
mkdir -p "$OUT"
exec 3>&1 4>&2
exec > >(tee "$OUT/stage.log") 2>&1
TEE_PID=$!
echo "stage moe-$STAGE tag $TAG start $(date -u +%FT%TZ)"
cd "$W" || exit 90
export PYTHONPATH="$W"
export OMP_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
# Keep Triton's cache inside the run so nothing from another tree is reused.
export TRITON_CACHE_DIR="$OUT/.triton-cache"
export TMPDIR="${TMPDIR_RUN:-$OUT/.tmp}"
mkdir -p "$TMPDIR"

# Expected code: blob / tree ids at fdaac3df7 (the kernels, their wrapper, the
# modules they import, the tests and the benchmark).
check_code() {
  local bad=0
  while read -r want path; do
    got=$(git rev-parse "HEAD:$path" 2>/dev/null)
    if [ "$got" != "$want" ]; then echo "CODE_MISMATCH $path want $want got $got"; bad=1; fi
  done < "$THIS_DIR/reference/code-ids.txt"
  [ "$(git status --porcelain --untracked-files=no | wc -l)" = 0 ] || { echo "TREE_DIRTY"; git status --porcelain --untracked-files=no | head; bad=1; }
  [ $bad = 0 ] && echo CODE_OK
  return $bad
}

# Replace local paths and names in every file of the stage (literal strings,
# longest first; also the symlink-resolved forms). Run by finish().
sanitize() {
  rm -rf "$OUT/.triton-cache" "$OUT/.tmp"
  local env_root
  env_root="$(dirname "$(dirname "$PY")")"
  case "$env_root" in /|/usr|/usr/local|.|"") env_root="" ;; esac  # system python: nothing to hide
  SAN_OUT="$OUT" SAN_W="$W" SAN_WORK="$WORK" SAN_E="$env_root" \
  SAN_USER="$(id -un)" SAN_HOST="$(hostname)" SAN_HOSTS="$(hostname -s)" "$PY" - <<'PY'
import os
from pathlib import Path
env = os.environ
pairs = []
for key, label in (("SAN_OUT", "<WORK>/runs/" + Path(env["SAN_OUT"]).name), ("SAN_W", "<W>"),
                   ("SAN_WORK", "<WORK>"), ("SAN_E", "<E>"), ("HOME", "<HOME>")):
    if not env[key]:
        continue
    for value in {env[key], os.path.realpath(env[key])}:
        pairs.append((value, label))
pairs.sort(key=lambda p: -len(p[0]))
pairs += [(env["SAN_HOST"], "node-a"), (env["SAN_HOSTS"], "node-a"), (env["SAN_USER"], "<USER>")]
for path in Path(env["SAN_OUT"]).rglob("*"):
    if not path.is_file():
        continue
    try:
        text = path.read_text()
    except UnicodeDecodeError:
        print(f"binary, not sanitized: {path.name}")
        continue
    new = text
    for old, label in pairs:
        if old:
            new = new.replace(old, label)
    if new != text:
        path.write_text(new)
PY
}

# The GPU used must be idle for the timing stage.  The stage may run in a
# multi-GPU step (pyxis exposes every GPU of the step) with one GPU pinned by
# CUDA_VISIBLE_DEVICES: torch must see exactly one device, and that device
# (found by its UUID, never by an index guess) must use under 1 GiB with no
# compute process.  The UUID is not written to any output.
gpu_idle() {
  local n uuid used procs
  n=$("$PY" -c "import torch; print(torch.cuda.device_count())")
  if [ "$n" != 1 ]; then
    echo "need exactly one visible GPU (pin it with CUDA_VISIBLE_DEVICES); torch sees $n" | tee "$OUT/gpu_idle.txt"; return 1
  fi
  uuid=$("$PY" -c "import torch; print('GPU-' + str(torch.cuda.get_device_properties(0).uuid))")
  used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)
  procs=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
  if ! [[ "$used" =~ ^[0-9]+$ ]]; then
    echo "nvidia-smi cannot query the pinned GPU" | tee "$OUT/gpu_idle.txt"; return 1
  fi
  echo "visible=$n used_mib=$used compute_procs=$procs" | tee "$OUT/gpu_idle.txt"
  [ "$used" -lt 1024 ] && [ "$procs" = 0 ]
}

# End of a stage: restore stdout, let tee flush, then sanitize every text file.
finish() {
  echo "stage moe-$STAGE ${1:-done} $(date -u +%FT%TZ)"
  exec 1>&3 2>&4
  wait "$TEE_PID" 2>/dev/null
  sanitize
  echo "moe-$STAGE outputs: <WORK>/runs/moe-$STAGE-$TAG"
}
