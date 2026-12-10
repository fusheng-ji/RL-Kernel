#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# RFC #924 item 40 on H100: G0-G8 of the strict Kimi-K3.1 SGLang check at TP4 at the PR
# head, inside the Miles Kimi-K3.1 image. One call = one complete run (build, unit tests,
# eight SGLang servers, recompute, gates).
#   W        self-contained detached checkout of the handoff tip (git init + fetch; README)
#   WORK     holds runs/ (about 150 GB free during the run; the capture files are deleted
#            after the recompute, the kept run directory is about 200 MB)
#   TAG      run tag; a rerun always gets a new TAG
#   SGLANG_EXTRA  extra SGLang flags (README: only the listed fallback values)
#   IDLE_MAX_MIB  idle check per GPU (default 1024; change it only for the B200 dry run)
set -u
: "${W:?}" "${WORK:?}" "${TAG:?}"
OUT=$WORK/runs/k31-40-g08-$TAG
if [ -e "$OUT" ]; then echo "refusing to overwrite $OUT: use a new TAG"; exit 2; fi
mkdir -p "$OUT"
# SGLang binds its ZMQ IPC sockets under TMPDIR, and a socket path longer than 107
# characters kills every server at startup: keep TMPDIR short and node-local.
# The compile caches (Triton, Inductor, everything under XDG_CACHE_HOME) live in the same
# run-unique node-local directory: a cache on a shared file system, or one shared with
# another run, can lose .cubin / .llir files mid-compile when two processes write it.
# Nothing is reused from an earlier run; the directory is deleted at exit.
TMPDIR=$(mktemp -d /tmp/k31-40g.XXXXXX) || exit 2
trap 'rm -rf "$TMPDIR"' EXIT
mkdir -p "$TMPDIR/triton" "$TMPDIR/inductor" "$TMPDIR/xdg"
export TMPDIR TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor \
  XDG_CACHE_HOME=$TMPDIR/xdg
exec > >(tee "$OUT/stage.log") 2>&1
date -u
TREE=$(git -C "$W" rev-parse HEAD)
echo "tag=$TAG tree=$TREE sglang_extra='${SGLANG_EXTRA:-}'"
echo "node-local caches: triton inductor xdg under a fresh mktemp dir (deleted at exit)"
dirty=$(git -C "$W" status --porcelain --untracked-files=no)
if [ -n "$dirty" ]; then echo "worktree not clean:"; echo "$dirty" | head; exit 2; fi

# four idle GPUs, nothing else on them
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,compute_cap --format=csv | tee "$OUT/gpu.txt"
count=$(python3 -c "import torch; print(torch.cuda.device_count())")
if [ "$count" != 4 ]; then echo "torch sees $count GPUs: this stage needs exactly 4"; exit 2; fi
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v m="${IDLE_MAX_MIB:-1024}" '$2 > m')
if [ -n "$busy" ]; then echo "gpu busy ($busy MiB): not a result, rerun on idle GPUs with a new TAG"; exit 96; fi

# the image the B200 reference ran in (radixark/miles:kimi-k31); install nothing
python3 - <<'EOF' | tee "$OUT/identity.txt"
import importlib.metadata as md, subprocess, sys, torch, triton
def git(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception as exc:
        return f"error: {exc}"
got = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "triton": triton.__version__,
    "sglang_commit": git("/sgl-workspace/sglang"),
    "sglang_kernel": md.version("sglang-kernel") if any(d.metadata["Name"] == "sglang-kernel" for d in md.distributions()) else md.version("sgl-kernel"),
    "miles_commit": git("/root/miles"),
}
want = {
    "torch": "2.14.1+cu130",
    "cuda": "13.0",
    "triton": "3.8.0",
    "sglang_commit": "35708f76dfb720f831f7028ddb68250b6caa8f12",
    "sglang_kernel": "0.4.10",
    "miles_commit": "921999cc037adad1eb8f7d10216e7aa8ae52e95b",
}
for k, v in got.items():
    print(f"{k}={v}")
bad = [k for k in want if got[k] != want[k]]
print("IMAGE_IDENTICAL" if not bad else f"IMAGE_DIFFERS {bad}")
for d in ("/sgl-workspace/sglang", "/root/miles"):
    print(d, "local changes:", subprocess.run(["git", "-C", d, "status", "--porcelain", "--untracked-files=no"],
                                               capture_output=True, text=True).stdout.count("\n"))
EOF
if ! grep -q IMAGE_IDENTICAL "$OUT/identity.txt"; then echo "not the reference image: stop, report identity.txt"; exit 3; fi
for tool in "ninja --version" "python3 -m pytest --version"; do
  if ! $tool > /dev/null 2>&1; then echo "missing in the image: $tool (install nothing; report)"; exit 3; fi
done

cd "$W"
RL_KERNEL_SOURCE_COMMIT=$TREE RUN=$OUT TP=4 LAYERS=4 K31_PORT=${K31_PORT:-31400} MAX_JOBS=${MAX_JOBS:-32} \
  SGLANG_EXTRA=${SGLANG_EXTRA:-} bash scripts/kimi_k31_sglang_strict_run.sh
rc=$?
echo "run rc=$rc"

python3 - "$OUT" <<'EOF' | tee "$OUT/summary.txt"
import json, os, sys
out = sys.argv[1]
path = os.path.join(out, "gates.json")
if not os.path.exists(path):
    print("K31_40_NO_GATES (see stage.log and the last server-*.log)")
    sys.exit(0)
g = json.load(open(path))
ok = {k: v["ok"] for k, v in g.items() if isinstance(v, dict) and "ok" in v}
for k, v in ok.items():
    print(f"{k} {v}")
for name, t in g.get("throughput", {}).items():
    print(f"tput {name} {t['tokens_per_s']:.1f} tok/s")
need = {"G0_outputs_react_to_update", "G1_passthrough_eq_native", "G2_ledger_and_provenance",
        "G3_strict_seams_bitwise", "G4_noop_control_detected", "G5_kda_state_continuity",
        "G6_strict_graph_eq_eager", "G7_strict_top_logprobs_served",
        "G8_strict_decode_batch_shrink"}
missing = sorted(need - set(ok))
failed = sorted(k for k, v in ok.items() if not v)
print("K31_40_ALL_PASS" if not missing and not failed else f"K31_40_FAIL failed={failed} missing={missing}")
EOF
date -u
exit $rc
