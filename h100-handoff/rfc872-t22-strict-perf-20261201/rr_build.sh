#!/usr/bin/env bash
# Prepare the two RL-Kernel trees of the task-22 A/B: check their revisions, build rl_engine._C in each
# tree on an H100 (sm90; csrc/ differs between the trees, so each tree gets its own build), tag each
# tree with RLK_TREE_ID and check what each import exposes.
# usage (login shell): bash rr_build.sh JOB          -> runs itself as one step on node-a
#        (inside the step) bash rr_build.sh --inner
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
BEFORE_SHA=75d229a58   # handoff/h100-areal-rerun-20261129 (round 1, code = 9e06492bc)
ROUND1_CODE=9e06492bc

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
af_head=$(git -C "$RR_TREE_AFTER" rev-parse --short=9 HEAD) || fail "no git tree at RR_TREE_AFTER"
be_head=$(git -C "$RR_TREE_BEFORE" rev-parse --short=9 HEAD) || fail "no git tree at RR_TREE_BEFORE"
[ "$be_head" = "$BEFORE_SHA" ] || fail "before tree is at $be_head, expected $BEFORE_SHA"
git -C "$RR_TREE_BEFORE" diff --quiet "$ROUND1_CODE" HEAD -- rl_engine csrc setup.py build_tools pyproject.toml \
  || fail "before tree code differs from round 1 ($ROUND1_CODE)"
git -C "$RR_TREE_AFTER" merge-base --is-ancestor "$BEFORE_SHA" HEAD || fail "after tree does not contain $BEFORE_SHA"
for t in "$RR_TREE_AFTER" "$RR_TREE_BEFORE"; do
  [ -z "$(git -C "$t" status --porcelain --untracked-files=no)" ] || fail "$t has local changes"
done
{ echo "after tree: $af_head"; echo "before tree: $be_head (code = $ROUND1_CODE)";
  echo "after vs before, code files changed:"; git -C "$RR_TREE_AFTER" diff --stat "$BEFORE_SHA" HEAD -- rl_engine csrc | tail -1; } >> "$B/build-check.txt"

for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH PYTHONPATH RL_KERNEL_DET_ALL_REDUCE_TWO_SHOT_MIN_BYTES
# shellcheck disable=SC1091
source "$RR_BUNDLE_SCRIPTS/cluster_env.sh"
# shellcheck disable=SC1091
source "$AREAL_BUNDLE/activate.sh"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sort | uniq -c >> "$B/build-check.txt"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "cc", torch.cuda.get_device_capability())' >> "$B/build-check.txt" 2>&1
command -v ninja >/dev/null && echo "ninja: yes" >> "$B/build-check.txt" || echo "ninja: no (slow build)" >> "$B/build-check.txt"

for pair in "after:$RR_TREE_AFTER:$af_head" "before:$RR_TREE_BEFORE:$be_head"; do
  name=${pair%%:*}; rest=${pair#*:}; tree=${rest%%:*}; head=${rest#*:}
  cd "$tree" || fail "cd $name tree"
  t0=$SECONDS
  MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace > "$B/build-$name.log" 2>&1 || fail "build_ext failed ($name)"
  echo "$name build seconds: $((SECONDS - t0))" >> "$B/build-check.txt"
  ls rl_engine/_C*.so >/dev/null 2>&1 || fail "no rl_engine/_C*.so after the $name build"
  echo "$name $head" > "$tree/RLK_TREE_ID"
done
for t in "$RR_TREE_AFTER" "$RR_TREE_BEFORE"; do
  (cd "$B" && PYTHONPATH="$t" python -c '
import pathlib, hashlib, rl_engine, rl_engine._C as c
root = pathlib.Path(rl_engine.__file__).resolve().parents[1]
coll = (root / "rl_engine/distributed/algorithms/collectives.py").read_text()
print((root / "RLK_TREE_ID").read_text().strip(), "_C sha256", hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()[:16],
      "round1_fast_path", "def forward_packed_with_lse" in (root / "rl_engine/backends/cuda/attention/strict_runtime.py").read_text(),
      "task22_python", "TWO_SHOT_MIN_BYTES_ENV" in coll,
      "task22_c_ext", hasattr(c, "deterministic_collective_two_shot_min_bytes"))
') >> "$B/build-check.txt" 2>&1 || fail "import check failed for $t"
done
grep -q "^after .*round1_fast_path True task22_python True task22_c_ext True$" "$B/build-check.txt" || fail "after tree import check"
grep -q "^before .*round1_fast_path True task22_python False task22_c_ext False$" "$B/build-check.txt" || fail "before tree import check"
echo "BUILD OK" >> "$B/build-check.txt"
