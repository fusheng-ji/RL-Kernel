#!/usr/bin/env bash
# Prepare the one RL-Kernel tree of the task-23 probe: check its revision, build rl_engine._C on an
# H100 (sm90), tag the tree with RLK_TREE_ID and check what its import exposes.
# The tree is round 1 (code = 9e06492bc, the tree of the 2026-11-29 joint re-run) plus this directory.
# usage (login shell): bash rr_build.sh JOB          -> runs itself as one step on node-a
#        (inside the step) bash rr_build.sh --inner
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/rr_env.sh"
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
head=$(git -C "$RR_TREE" rev-parse --short=9 HEAD) || fail "no git tree at RR_TREE"
git -C "$RR_TREE" diff --quiet "$ROUND1_CODE" HEAD -- rl_engine csrc setup.py build_tools pyproject.toml \
  || fail "tree code differs from round 1 ($ROUND1_CODE)"
[ -z "$(git -C "$RR_TREE" status --porcelain --untracked-files=no)" ] || fail "$RR_TREE has local changes"
echo "tree: $head (code = $ROUND1_CODE)" >> "$B/build-check.txt"

for v in $(env | cut -d= -f1 | grep -E '^SLURM_' || true); do unset "$v"; done
unset CUDA_HOME CUDA_PATH PYTHONPATH RL_KERNEL_STRICT_CANONICAL_TP RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE
# shellcheck disable=SC1091
source "$RR_BUNDLE_SCRIPTS/cluster_env.sh"
# shellcheck disable=SC1091
source "$AREAL_BUNDLE/activate.sh"
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | sort | uniq -c >> "$B/build-check.txt"
python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "cc", torch.cuda.get_device_capability())' >> "$B/build-check.txt" 2>&1
command -v ninja >/dev/null && echo "ninja: yes" >> "$B/build-check.txt" || echo "ninja: no (slow build)" >> "$B/build-check.txt"

cd "$RR_TREE" || fail "cd tree"
t0=$SECONDS
MAX_JOBS=${MAX_JOBS:-32} python setup.py build_ext --inplace > "$B/build-t23.log" 2>&1 || fail "build_ext failed"
echo "build seconds: $((SECONDS - t0))" >> "$B/build-check.txt"
ls rl_engine/_C*.so >/dev/null 2>&1 || fail "no rl_engine/_C*.so after the build"
echo "t23 $head" > "$RR_TREE/RLK_TREE_ID"
(cd "$B" && PYTHONPATH="$RR_TREE" python -c '
import pathlib, hashlib, rl_engine, rl_engine._C as c
root = pathlib.Path(rl_engine.__file__).resolve().parents[1]
ffn = (root / "rl_engine/backends/cuda/ffn/ffn.py").read_text()
logp = (root / "rl_engine/backends/cuda/logprob/linear_logp.py").read_text()
print((root / "RLK_TREE_ID").read_text().strip(), "_C", pathlib.Path(c.__file__).resolve().relative_to(root),
      "sha256", hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()[:16],
      "round1_fast_path", "def forward_packed_with_lse" in (root / "rl_engine/backends/cuda/attention/strict_runtime.py").read_text(),
      "canonical_tp_ffn", "RL_KERNEL_STRICT_CANONICAL_TP" in ffn,
      "canonical_vocab_logp", "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE" in logp)
') >> "$B/build-check.txt" 2>&1 || fail "import check failed"
grep -qE "^t23 .* round1_fast_path True canonical_tp_ffn True canonical_vocab_logp True$" "$B/build-check.txt" \
  || fail "import check: _C must load from the tree and carry the round 1 and canonical-TP code"
echo "BUILD OK" >> "$B/build-check.txt"
