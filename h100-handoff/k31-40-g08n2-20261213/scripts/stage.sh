#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# RFC #924 item 40 on 2 x 4 H100: G0-G8 of the strict Kimi-K3.1 SGLang check at 13 layers, one
# SGLang engine of TP8 across both nodes, at the PR head, inside the Miles Kimi-K3.1 image.
# Run once per node (run_2x4.sbatch: one task per node). Node 0 builds, tests, runs the eight
# servers, recomputes and gates; node 1 starts its half of each server and serializes the
# weight-update buckets on its own GPUs.
#   W        self-contained detached checkout of the handoff tip, on a file system both nodes see
#   WORK     holds runs/, on a file system both nodes see (README: about 1.8 TB free)
#   TAG      run tag; a rerun always gets a new TAG
#   MEMFRAC  SGLang --mem-fraction-static (default 0.96; README: only the listed fallback)
#   KV_TOKENS  SGLang --max-total-tokens, the KV pool cap (default 32768)
#   LOGPROB_CHUNK  SGLANG_LOGPROB_CHUNK_SIZE, rows per logprob chunk (default 256)
#   SGLANG_EXTRA  extra SGLang flags (empty; README)
#   IFNAME   network interface both nodes reach each other on (default: the default route's)
#   IDLE_MAX_MIB  idle check per GPU (default 1024; change it only for the B200 dry run)
set -u
: "${W:?}" "${WORK:?}" "${TAG:?}"
NODE=${SLURM_NODEID:-${NODE_RANK:-0}}
OUT=$WORK/runs/k31-40-g08n2-$TAG
SYNC=$OUT/.sync
if [ "$NODE" = 0 ]; then
  if [ -e "$OUT" ]; then echo "refusing to overwrite $OUT: use a new TAG"; exit 2; fi
  mkdir -p "$SYNC"
else
  t0=$(date +%s)
  while [ ! -d "$SYNC" ]; do
    [ $(( $(date +%s) - t0 )) -gt 600 ] && { echo "node 0 never created $SYNC"; exit 2; }
    sleep 2
  done
fi
fail() {  # tell the other node, then stop
  echo "$1"; echo "$1" > "$SYNC/fail-node$NODE"; exit "$2"
}
# SGLang binds its ZMQ IPC sockets under TMPDIR (a socket path over 107 characters kills every
# server at startup), and the compile caches must be node-local and unique to this run: keep
# all of them in one fresh node-local directory, deleted at exit.
TMPDIR=$(mktemp -d /tmp/k31-40n.XXXXXX) || exit 2
trap 'rm -rf "$TMPDIR"' EXIT
mkdir -p "$TMPDIR/triton" "$TMPDIR/inductor" "$TMPDIR/xdg"
export TMPDIR TRITON_CACHE_DIR=$TMPDIR/triton TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor \
  XDG_CACHE_HOME=$TMPDIR/xdg
exec > >(tee "$OUT/stage-node$NODE.log") 2>&1
date -u
TREE=$(git -C "$W" rev-parse HEAD)
MEMFRAC=${MEMFRAC:-0.96}
KV_TOKENS=${KV_TOKENS:-32768}
# 13 layers leave about 2.7 GiB per H100 after the weights, the pool and the decode graphs:
# rows per logprob chunk 256 instead of SGLang's 2048 (each vocab-wide FP32 logits buffer of
# a 1024-token prefill chunk is 640 MiB), on every server of the run and on both nodes
export SGLANG_LOGPROB_CHUNK_SIZE=${LOGPROB_CHUNK:-256}
echo "node=$NODE tag=$TAG tree=$TREE memfrac=$MEMFRAC kv_tokens=$KV_TOKENS logprob_chunk=$SGLANG_LOGPROB_CHUNK_SIZE sglang_extra='${SGLANG_EXTRA:-}'"
dirty=$(git -C "$W" status --porcelain --untracked-files=no)
if [ -n "$dirty" ]; then echo "$dirty" | head; fail "worktree not clean" 2; fi

# four idle GPUs on this node, nothing else on them
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,compute_cap --format=csv \
  | tee "$OUT/gpu-node$NODE.txt"
count=$(python3 -c "import torch; print(torch.cuda.device_count())")
[ "$count" = 4 ] || fail "node $NODE: torch sees $count GPUs, this stage needs exactly 4 per node" 2
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v m="${IDLE_MAX_MIB:-1024}" '$2 > m')
[ -z "$busy" ] || fail "node $NODE: gpu busy ($busy MiB): not a result, rerun on idle GPUs with a new TAG" 96

# the image the B200 reference ran in (radixark/miles:kimi-k31); install nothing
python3 - <<'EOF' | tee "$OUT/identity-node$NODE.txt"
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
grep -q IMAGE_IDENTICAL "$OUT/identity-node$NODE.txt" || fail "node $NODE: not the reference image: stop, report identity-node$NODE.txt" 3
for tool in "ninja --version" "python3 -m pytest --version"; do
  $tool > /dev/null 2>&1 || fail "node $NODE: missing in the image: $tool (install nothing; report)" 3
done

# the address both nodes reach each other on: SGLang's distributed init (node 0's address),
# NCCL and Gloo bootstrap
# (the default route's interface: the source address of a UDP socket "connected" to a public
# address, which sends nothing; the image has no `ip` tool)
IFNAME=${IFNAME:-$(python3 -c "
import psutil, socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.connect(('1.1.1.1', 53))
src = s.getsockname()[0]
print(next((n for n, addrs in psutil.net_if_addrs().items() for a in addrs if a.address == src), ''))
")}
echo "interface: $IFNAME"
IP=$(python3 -c "import psutil; print([a.address for a in psutil.net_if_addrs()['$IFNAME'] if a.family == 2][0])") \
  || fail "node $NODE: no IPv4 address on interface '$IFNAME': set IFNAME" 2
export NCCL_SOCKET_IFNAME=$IFNAME GLOO_SOCKET_IFNAME=$IFNAME NCCL_RUNTIME_CONNECT=0
echo "interface pinned: NCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME set; NCCL_RUNTIME_CONNECT=0"
echo ready > "$SYNC/ready-node$NODE"
if [ "$NODE" = 0 ]; then
  echo "$IP" > "$SYNC/.addr"
  t0=$(date +%s)
  until [ -f "$SYNC/ready-node1" ]; do
    [ -f "$SYNC/fail-node1" ] && { echo "node 1 failed its checks: $(cat "$SYNC/fail-node1")"; touch "$SYNC/all.done"; exit 2; }
    [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "node 1 never got ready"; touch "$SYNC/all.done"; exit 2; }
    sleep 2
  done
  echo "both nodes ready"
  DIST_ADDR=$IP
else
  t0=$(date +%s)
  until [ -f "$SYNC/.addr" ]; do
    [ -f "$SYNC/fail-node0" ] && { echo "node 0 failed its checks: $(cat "$SYNC/fail-node0")"; exit 2; }
    [ $(( $(date +%s) - t0 )) -gt 900 ] && { echo "node 0 never got ready"; exit 2; }
    sleep 2
  done
  DIST_ADDR=$(cat "$SYNC/.addr")
fi

cd "$W"
RL_KERNEL_SOURCE_COMMIT=$TREE RUN=$OUT TP=8 LAYERS=13 NNODES=2 NODE_RANK=$NODE DIST_ADDR=$DIST_ADDR \
  SYNC=$SYNC RECOMPUTE_EACH=1 K31_PORT=${K31_PORT:-31400} MAX_JOBS=${MAX_JOBS:-32} \
  IDLE_MAX_MIB=${IDLE_MAX_MIB:-1024} SGLANG_EXTRA="--mem-fraction-static $MEMFRAC --max-total-tokens $KV_TOKENS ${SGLANG_EXTRA:-}" \
  bash scripts/kimi_k31_sglang_strict_run.sh
rc=$?
echo "node $NODE run rc=$rc"
if [ "$NODE" != 0 ]; then date -u; exit $rc; fi

# capture files are named by process id: every rank of a capture server must have its own
python3 - "$OUT" <<'EOF' | tee "$OUT/pids.txt"
import glob, os, re, sys
out = sys.argv[1]
for d in sorted(glob.glob(os.path.join(out, "readback-*"))):
    files = [os.path.basename(f) for f in glob.glob(os.path.join(d, "rollout-r*-p*.jsonl"))]
    ranks = sorted(int(re.match(r"rollout-r(\d+)-p", f).group(1)) for f in files)
    pids = [re.search(r"-p(\d+)\.jsonl$", f).group(1) for f in files]
    ok = ranks == list(range(8)) and len(set(pids)) == len(pids)
    print(f"{os.path.basename(d)} ranks={ranks} distinct_pids={len(set(pids))} {'PIDS_OK' if ok else 'PIDS_BAD'}")
EOF
python3 - "$OUT" <<'EOF' | tee "$OUT/summary.txt"
import json, os, sys
out = sys.argv[1]
path = os.path.join(out, "gates.json")
if not os.path.exists(path):
    print("K31_40_NO_GATES (see stage-node0.log, stage-node1.log and the last server-*.log)")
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
pids_bad = "PIDS_BAD" in open(os.path.join(out, "pids.txt")).read()
if pids_bad:
    print("K31_40_PID_COLLISION: two ranks of one capture server share a process id (not a result; rerun with a new TAG)")
elif not missing and not failed:
    print("K31_40_N2_ALL_PASS")
else:
    print(f"K31_40_N2_FAIL failed={failed} missing={missing}")
EOF
date -u
exit $rc
