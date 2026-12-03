#!/usr/bin/env bash
# Prepare the t18 tree on node-a: prove it is the t17 tree plus added files, give it t17's built
# rl_engine._C (byte-identical, so B1 runs the very kernels t17 built for this bundle), tag it and
# check the imports. No compilation.
# usage (login shell): bash t18_build.sh JOB          -> runs itself as one step on node-a
#        (inside the step) bash t18_build.sh --inner
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t18_env.sh"

if [ "${1:-}" != "--inner" ]; then
  J=${1:?job id}; mapfile -t N < <(nodes_of "$J"); CPN=$(job_cpus_per_node "$J")
  [ -n "$CPN" ] || { log "STOP: cannot read NumCPUs/NumNodes (2 nodes expected)"; exit 1; }
  mkdir -p "$T18_OUT/build"
  srun --jobid="$J" --overlap -w "${N[0]}" --ntasks=1 -c "$CPN" -J t18_build \
    bash "$D/t18_build.sh" --inner > "$T18_OUT/build/build.log" 2>&1
  rc=$?; log "t18_build exit=$rc (log: build/build.log)"; exit $rc
fi

B=$T18_OUT/build
fail() { echo "BUILD STOP: $*" | tee -a "$B/build-check.txt"; exit 1; }
: > "$B/build-check.txt"
head=$(git -C "$T18_TREE" rev-parse --short=9 HEAD) || fail "no git tree at T18_TREE"
[ -z "$(git -C "$T18_TREE" status --porcelain --untracked-files=no)" ] || fail "t18 tree has local changes"
[ "$(git -C "$T18_TREE" rev-parse --abbrev-ref HEAD)" = handoff/h100-rfc872-t18-pilot-a-20261203 ] \
  || fail "t18 tree is not on handoff/h100-rfc872-t18-pilot-a-20261203"
grep -q "BUILD OK" "$T17_OUT/build/build-check.txt" 2>/dev/null || fail "t17 build missing (run t17_build.sh first)"
t17_head=$(git -C "$T17_TREE" rev-parse HEAD) || fail "no git tree at T17_TREE"
[ -z "$(git -C "$T17_TREE" status --porcelain --untracked-files=no)" ] || fail "t17 tree has local changes"
git -C "$T18_TREE" merge-base --is-ancestor "$t17_head" HEAD || fail "t18 tree does not contain the t17 tree's head"
# The kernels/runtime are the round-1 code, as for t17.
git -C "$T18_TREE" diff --quiet "$T18_ROUND1_BASE" HEAD -- "${T18_KERNEL_PATHS[@]}" \
  || fail "kernel/runtime code differs from the round-1 code base $T18_ROUND1_BASE"
# Relative to the t17 tree, t18 only adds files (and edits documentation).
changed=$(git -C "$T18_TREE" diff --name-status "$t17_head" HEAD | awk '$1 != "A" && $2 !~ /\.md$/')
[ -z "$changed" ] || fail "t18 changes files of the t17 tree: $changed"
echo "t18 tree: $head = t17 $(git -C "$T17_TREE" rev-parse --short=9 HEAD) + $(git -C "$T18_TREE" diff --name-only --diff-filter=A "$t17_head" HEAD | wc -l) added files (kernels/runtime = round-1 code $T18_ROUND1_BASE)" >> "$B/build-check.txt"

src=$(ls "$T17_TREE"/rl_engine/_C*.so 2>/dev/null | head -1)
[ -n "$src" ] || fail "no rl_engine/_C*.so in the t17 tree"
cp -f "$src" "$T18_TREE/rl_engine/" || fail "copy _C"
a=$(sha256sum "$src" | cut -c1-16); b=$(sha256sum "$T18_TREE/rl_engine/$(basename "$src")" | cut -c1-16)
[ "$a" = "$b" ] || fail "_C copy differs"
echo "_C: copied from the t17 tree, sha256 $a" >> "$B/build-check.txt"
echo "t18 $head" > "$T18_TREE/RLK_TREE_ID"

t18_bundle_env
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sort | uniq -c >> "$B/build-check.txt"
(cd "$B" && PYTHONPATH="$T18_TREE" python -c '
import pathlib, hashlib, rl_engine, rl_engine._C as c
root = pathlib.Path(rl_engine.__file__).resolve().parents[1]
import rl_engine.integrations.orchestrators.areal.launch as launch
import rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_a as pilot_a
import rl_engine.integrations.orchestrators.areal.experiments.outcome.pilot_a_report as pilot_a_report
print((root / "RLK_TREE_ID").read_text().strip(), "_C sha256", hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()[:16], "_C file", pathlib.Path(c.__file__).parent == root / "rl_engine", "prototype launcher + pilot_a import OK")
') >> "$B/build-check.txt" 2>&1 || fail "import check failed"
echo "BUILD OK" >> "$B/build-check.txt"
