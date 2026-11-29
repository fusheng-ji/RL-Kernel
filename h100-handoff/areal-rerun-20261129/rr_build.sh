#!/usr/bin/env bash
# Prepare the two RL-Kernel trees of the joint re-run: check their revisions, build rl_engine._C once
# on an H100 (sm90) and copy it into the before tree, and tag each tree with RLK_TREE_ID.
# csrc/, setup.py and build_tools/ are identical in the two trees, so one build serves both.
# usage (login shell): bash rr_build.sh JOB          -> runs itself as one step on node-a
#        (inside the step) bash rr_build.sh --inner
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
BEFORE_SHA=05bf54f31
R1_CODE_BASE=9e06492bc

if [ "${1:-}" != "--inner" ]; then
  J=${1:?job id}; mapfile -t N < <(nodes_of "$J"); CPN=$(job_cpus_per_node "$J")
  mkdir -p "$RR_OUT/build"
  srun --jobid="$J" --overlap -w "${N[0]}" --ntasks=1 -c "$CPN" -J rr_build \
    bash "$D/rr_build.sh" --inner > "$RR_OUT/build/build.log" 2>&1
  rc=$?; log "rr_build exit=$rc (log: build/build.log)"; exit $rc
fi

B=$RR_OUT/build
fail() { echo "BUILD STOP: $*" | tee -a "$B/build-check.txt"; exit 1; }
: > "$B/build-check.txt"
r1_head=$(git -C "$RR_TREE_R1" rev-parse --short=9 HEAD) || fail "no git tree at RR_TREE_R1"
be_head=$(git -C "$RR_TREE_BEFORE" rev-parse --short=9 HEAD) || fail "no git tree at RR_TREE_BEFORE"
git -C "$RR_TREE_R1" diff --quiet "$R1_CODE_BASE" HEAD -- rl_engine csrc setup.py build_tools pyproject.toml \
  || fail "round 1 tree code differs from $R1_CODE_BASE"
[ "$be_head" = "$BEFORE_SHA" ] || fail "before tree is at $be_head, expected $BEFORE_SHA"
for t in "$RR_TREE_R1" "$RR_TREE_BEFORE"; do
  [ -z "$(git -C "$t" status --porcelain --untracked-files=no)" ] || fail "$t has local changes"
done
git -C "$RR_TREE_BEFORE" diff --quiet "$R1_CODE_BASE" HEAD -- csrc setup.py build_tools \
  || fail "csrc/setup differ between the trees; build each tree separately"
{ echo "round1 tree: $r1_head (code = $R1_CODE_BASE)"; echo "before tree: $be_head"; } >> "$B/build-check.txt"

for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH PYTHONPATH
# shellcheck disable=SC1091
source "$RR_BUNDLE_SCRIPTS/cluster_env.sh"
# shellcheck disable=SC1091
source "$AREAL_BUNDLE/activate.sh"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sort | uniq -c >> "$B/build-check.txt"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "cc", torch.cuda.get_device_capability())' >> "$B/build-check.txt" 2>&1
command -v ninja >/dev/null && echo "ninja: yes" >> "$B/build-check.txt" || echo "ninja: no (slow build)" >> "$B/build-check.txt"

cd "$RR_TREE_R1" || fail "cd round 1 tree"
t0=$SECONDS
MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace || fail "build_ext failed"
echo "build seconds: $((SECONDS - t0))" >> "$B/build-check.txt"
so=$(ls rl_engine/_C*.so 2>/dev/null | head -1); [ -n "$so" ] || fail "no rl_engine/_C*.so after build"
cp -f "$so" "$RR_TREE_BEFORE/$so"
echo "round1 $r1_head" > "$RR_TREE_R1/RLK_TREE_ID"
echo "before $be_head" > "$RR_TREE_BEFORE/RLK_TREE_ID"
for t in "$RR_TREE_R1" "$RR_TREE_BEFORE"; do
  (cd "$B" && PYTHONPATH="$t" python -c '
import pathlib, hashlib, rl_engine, rl_engine._C as c
root = pathlib.Path(rl_engine.__file__).resolve().parents[1]
print((root / "RLK_TREE_ID").read_text().strip(), "_C sha256", hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()[:16],
      "round1_fast_path", "def forward_packed_with_lse" in (root / "rl_engine/backends/cuda/attention/strict_runtime.py").read_text())
') >> "$B/build-check.txt" 2>&1 || fail "import check failed for $t"
done
echo "BUILD OK" >> "$B/build-check.txt"
