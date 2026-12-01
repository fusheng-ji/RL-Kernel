#!/usr/bin/env bash
# Build rl_engine._C in the t17 tree on an H100 (sm90) and tag the tree with RLK_TREE_ID.
# The native arm does not call _C, but the tree is the same one later strict runs use, and the
# round-1 native runs also had _C built; keeping that identical removes one difference.
# usage (login shell): bash t17_build.sh JOB          -> runs itself as one step on node-a
#        (inside the step) bash t17_build.sh --inner
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t17_env.sh"

if [ "${1:-}" != "--inner" ]; then
  J=${1:?job id}; mapfile -t N < <(nodes_of "$J"); CPN=$(job_cpus_per_node "$J")
  [ -n "$CPN" ] || { log "STOP: cannot read NumCPUs/NumNodes (2 nodes expected)"; exit 1; }
  mkdir -p "$T17_OUT/build"
  srun --jobid="$J" --overlap -w "${N[0]}" --ntasks=1 -c "$CPN" -J t17_build \
    bash "$D/t17_build.sh" --inner > "$T17_OUT/build/build.log" 2>&1
  rc=$?; log "t17_build exit=$rc (log: build/build.log)"; exit $rc
fi

B=$T17_OUT/build
fail() { echo "BUILD STOP: $*" | tee -a "$B/build-check.txt"; exit 1; }
: > "$B/build-check.txt"
head=$(git -C "$T17_TREE" rev-parse --short=9 HEAD) || fail "no git tree at T17_TREE"
[ -z "$(git -C "$T17_TREE" status --porcelain --untracked-files=no)" ] || fail "t17 tree has local changes"
[ "$(git -C "$T17_TREE" rev-parse --abbrev-ref HEAD)" = handoff/h100-rfc872-t17-baseline-20261201 ] \
  || fail "t17 tree is not on handoff/h100-rfc872-t17-baseline-20261201"
# The RL-Kernel kernels and runtime are the joint re-run's round-1 code; this package only adds files.
git -C "$T17_TREE" diff --quiet 9e06492bc HEAD -- csrc setup.py build_tools rl_engine/backends rl_engine/integrations/engines rl_engine/integrations/common \
  || fail "kernel/runtime code differs from the round-1 code base 9e06492bc"
echo "t17 tree: $head (kernels/runtime = round-1 code 9e06492bc)" >> "$B/build-check.txt"

t17_bundle_env
export PYTHONPATH=   # build against the tree in place, not an installed copy
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sort | uniq -c >> "$B/build-check.txt"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "cc", torch.cuda.get_device_capability())' >> "$B/build-check.txt" 2>&1
command -v ninja >/dev/null && echo "ninja: yes" >> "$B/build-check.txt" || echo "ninja: no (slow build)" >> "$B/build-check.txt"
cd "$T17_TREE" || fail "cd t17 tree"
t0=$SECONDS
MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace || fail "build_ext failed"
echo "build seconds: $((SECONDS - t0))" >> "$B/build-check.txt"
ls rl_engine/_C*.so >/dev/null 2>&1 || fail "no rl_engine/_C*.so after build"
echo "t17 $head" > "$T17_TREE/RLK_TREE_ID"
(cd "$B" && PYTHONPATH="$T17_TREE" python -c '
import pathlib, hashlib, rl_engine, rl_engine._C as c
root = pathlib.Path(rl_engine.__file__).resolve().parents[1]
import rl_engine.integrations.orchestrators.areal.launch as launch
import rl_engine.integrations.orchestrators.areal.experiments.outcome.run_arm as run_arm
print((root / "RLK_TREE_ID").read_text().strip(), "_C sha256", hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()[:16], "prototype launcher + outcome package import OK")
') >> "$B/build-check.txt" 2>&1 || fail "import check failed"
echo "BUILD OK" >> "$B/build-check.txt"
