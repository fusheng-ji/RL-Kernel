#!/bin/bash
# RFC #924 item 40 H100 handoff: the strict SGLang ledger across weight updates without SGLang's base host
# copy, on row 54's multi-update harness. One stage per call, inside the Miles Kimi-K3.1 image:
#   W=<W> WORK=<WORK> TAG=<tag> bash <W>/h100-handoff/k31-40-ledger-20261210/scripts/stage.sh f0|l4o|s3n2
# f0: 1 node x 1 GPU. Builds _C, checks the tokenizer files and the 4- and 13-layer fixtures (kept if present).
# l4o: 1 node x 4 GPUs. 4 layers, strict, 3 updates, base host copy off.
# s3n2: 2 nodes x 4 GPUs (optional). Row 54's S3N2 strict cell: 13 layers, 3 updates, score centering.
# Output: <WORK>/runs/k31-40-<stage>-<TAG>/ with gates.json and summary.txt (K31_40_<STAGE>_PASS|FAIL).
# A cell whose log shows an SGLang scheduler exception is stopped early and gets rc 97 in <cell>.rc.
set -u
STAGE=${1:?f0|l4o|s3n2}
: "${W:?}" "${WORK:?}" "${TAG:?}"
THIS=$W/h100-handoff/k31-40-ledger-20261210
MILES=$WORK/src/miles-e48b551
FIX=$WORK/fixtures
RUN=$WORK/runs/k31-40-$STAGE-$TAG
NGPU=${GPUS_PER_NODE:-4}
HW=${HARDWARE:-H100}
PROC=${SLURM_PROCID:-0}
NNODES=${SLURM_NNODES:-1}
case $STAGE in
  f0) WANT_NODES=1; NGPU=1 ;;
  l4o) WANT_NODES=1 ;;
  s3n2) WANT_NODES=2 ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
[ "$NNODES" = "$WANT_NODES" ] || { echo "stage $STAGE wants $WANT_NODES node(s), the allocation has $NNODES"; exit 96; }

# cells: name:layers:rollouts:arm:control[:extra runner args joined by ~]
# Both stages run with SGLang's base host copy off: a weights release / resume then hands SGLang's `weights`
# memory region back as fresh pages and SGLang restores only parameters and registered buffers. Item 40's
# ledger counters must come back with them (#1008 57923ab32, the port of row 54's fix).
case $STAGE in
  # 1 node x 4 GPUs: 4 layers, strict, 3 updates (4 rollouts)
  l4o) CELLS="l4-strict-off-u3:4:4:strict:none:--lora-base-cpu-backup~off" ;;
  # 2 nodes x 4 GPUs: row 54's S3N2 strict cell (13 layers, trainer TP8 / EP8, one rollout engine of TP8)
  s3n2) CELLS="n2-l13-strict-sc-u3:13:4:strict:none:--tp~8~--ep~8~--rollout-tp~8~--lora-base-cpu-backup~off" ;;
esac

if [ "$PROC" = 0 ]; then
  [ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
  mkdir -p "$RUN"
else
  for i in $(seq 120); do [ -d "$RUN" ] && break; sleep 5; done
fi
exec > >(tee "$RUN/stage-node$PROC.log") 2>&1
# private values, used only by collect.py to refuse residue; never collected
{ hostname; hostname -s; hostname -I 2>/dev/null; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}";
  echo "${SLURM_JOB_ID:-}" "${SLURM_JOBID:-}"; echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; } >> "$RUN/.private"

# compile caches and temp files on node-local /tmp, unique to this run and node: a shared-FS Triton/Inductor
# cache races when ranks compile at the same time ("CUDA driver error: file not found", missing .llir/.cubin)
CACHE=$(mktemp -d "${K31_54_LOCAL_TMP:-/tmp}/k31-40-$STAGE-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
trap 'rm -rf "$CACHE"' EXIT
export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor XDG_CACHE_HOME=$CACHE/xdg
export TMPDIR=$CACHE HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
unset WANDB_API_KEY HF_TOKEN

python3 "$THIS/scripts/preflight.py" --w "$W" --miles "$MILES" --ngpu $NGPU \
  --expected "$THIS/reference/expected_identity.json" --out "$RUN/identity-node$PROC.json"
rc=$?
if [ $rc != 0 ]; then echo "preflight rc=$rc"; touch "$RUN/done"; exit $rc; fi

cd "$W"
if [ "$PROC" = 0 ]; then
  if ! PYTHONPATH=$W python3 -c "import os, sys; from rl_engine import _C; sys.exit(not os.path.realpath(_C.__file__).startswith(os.path.realpath('$W') + '/'))" 2>/dev/null \
     || [ "$STAGE" = f0 ]; then
    MAX_JOBS=${MAX_JOBS:-32} python3 setup.py build_ext --inplace > "$RUN/build.log" 2>&1 \
      || { echo "build failed"; tail -30 "$RUN/build.log"; touch "$RUN/done"; exit 1; }
  fi
  PYTHONPATH=$W python3 -c "import os; from rl_engine import _C; print(os.path.realpath(_C.__file__)); \
print(all(hasattr(_C, s) for s in ('k31_miles_adapter_shard_audit', 'k31_miles_base_weight_freeze_guard')))" \
    | tee "$RUN/rl_engine_C.txt"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c > "$RUN/gpu.txt"
  git -c safe.directory="$MILES" -C "$MILES" rev-parse HEAD > "$RUN/miles_rev.txt"
  git -c safe.directory="$W" -C "$W" rev-parse HEAD > "$RUN/rlk_rev.txt"
fi

if [ "$STAGE" = f0 ]; then
  (cd "$WORK/hf" && sha256sum config.json configuration_kimi_k3.py encoding_k3.py generation_config.json kimi_k3_processor.py \
     kimi_k3_vision_processing.py media_utils.py preprocessor_config.json tiktoken.model tokenization_kimi.py \
     tokenizer_config.json) > "$RUN/hf_sha256.txt" 2>&1
  mkdir -p "$FIX"
  for L in 4 13; do
    d=$FIX/k31-${L}l-896e
    if [ -f "$d/fixture_manifest.json" ]; then echo "fixture $L layers exists, kept"; else
      PYTHONPATH=$W:$MILES python3 -m rl_engine.validation.kimi_k31.hf_fixture --layers $L \
        --tokenizer-dir "$WORK/hf" --out "$d" > "$RUN/fixture-${L}l.log" 2>&1 || { echo "fixture $L failed"; tail -20 "$RUN/fixture-${L}l.log"; }
    fi
    for f in encoding_k3.py kimi_k3_processor.py kimi_k3_vision_processing.py media_utils.py preprocessor_config.json; do
      [ -f "$d/$f" ] || cp "$WORK/hf/$f" "$d/"
    done
    cp "$d/fixture_manifest.json" "$RUN/fixture-${L}l-manifest.json" 2>/dev/null
    du -sh "$d"
  done
  PYTHONPATH=$W python3 "$THIS/scripts/check.py" f0 "$RUN" --reference "$THIS/reference/b200-reference.json"
  echo "stage f0 done: $RUN"
  exit 0
fi

for L in 4 13; do
  [ -f "$FIX/k31-${L}l-896e/fixture_manifest.json" ] || { echo "fixture k31-${L}l-896e missing: run f0 first"; touch "$RUN/done"; exit 5; }
done

# Ray: an external cluster per stage, with free agent ports (a node with a leftover Ray otherwise refuses
# job submits with "No available agent"), and a probe job before the first cell
export MILES_SCRIPT_EXTERNAL_RAY=1
free_port() { python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1])"; }
if [ "$NNODES" -gt 1 ]; then
  IFNAME=${IFNAME:-$(ip -o route get 1.1.1.1 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p')}
  IP=$(python3 -c "import psutil, sys; print([a.address for a in psutil.net_if_addrs()['$IFNAME'] if a.family == 2][0])") \
    || { echo "no IPv4 address on interface '$IFNAME': set IFNAME"; touch "$RUN/done"; exit 2; }
  export NCCL_SOCKET_IFNAME=$IFNAME GLOO_SOCKET_IFNAME=$IFNAME NCCL_RUNTIME_CONNECT=0
  echo "interface pinned: NCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME set; NCCL_RUNTIME_CONNECT=0"
else
  IP=127.0.0.1
fi
export MASTER_ADDR=$IP
HEADF=$RUN/.ray-head
if [ "$PROC" != 0 ]; then
  for i in $(seq 720); do [ -f "$HEADF" ] && break; [ -f "$RUN/done" ] && exit 0; sleep 5; done
  ray start --address "$(cat "$HEADF"):6379" --node-ip-address "$IP" --num-gpus $NGPU --disable-usage-stats \
    --dashboard-agent-listen-port $(free_port) --dashboard-agent-grpc-port $(free_port) \
    --metrics-export-port $(free_port) > "$RUN/ray-node$PROC.log" 2>&1
  while [ ! -f "$RUN/done" ]; do sleep 10; done
  ray stop --force > /dev/null 2>&1
  exit 0
fi
ray stop --force > /dev/null 2>&1
ray start --head --node-ip-address "$IP" --num-gpus $NGPU --disable-usage-stats \
  --dashboard-agent-listen-port $(free_port) --dashboard-agent-grpc-port $(free_port) \
  --metrics-export-port $(free_port) > "$RUN/ray-node0.log" 2>&1 || { echo "ray start failed"; tail -20 "$RUN/ray-node0.log"; touch "$RUN/done"; exit 1; }
echo "$IP" > "$HEADF"
for i in $(seq 120); do
  n=$(python3 -c "import ray; ray.init(address='auto', logging_level='ERROR'); print(sum(1 for x in ray.nodes() if x['Alive']))" 2>/dev/null)
  [ "$n" = "$NNODES" ] && break; sleep 5
done
echo "ray nodes alive: $n of $NNODES"
ok=0
for i in $(seq 60); do
  if ray job submit --address http://127.0.0.1:8265 -- true > "$RUN/ray-probe.log" 2>&1; then ok=1; break; fi
  sleep 10
done
echo "ray job agent ready: $ok"
[ $ok = 1 ] && [ "$n" = "$NNODES" ] || { tail -20 "$RUN/ray-probe.log"; touch "$RUN/done"; ray stop --force > /dev/null 2>&1; exit 1; }

FAILFAST_PATTERN=${FAILFAST_PATTERN:-Scheduler hit an exception}
stop_ray_jobs() {
  python3 - > "$RUN/ray-stop-jobs.log" 2>&1 <<'PY'
from ray.job_submission import JobStatus, JobSubmissionClient
c = JobSubmissionClient("http://127.0.0.1:8265")
for j in c.list_jobs():
    if j.status in (JobStatus.PENDING, JobStatus.RUNNING) and j.submission_id:
        print("stop", j.submission_id, c.stop_job(j.submission_id))
PY
  # the next cell needs the GPUs back: wait until every GPU of this node holds under 1 GiB (10 min at most)
  for i in $(seq 60); do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${m:-0}" -lt 1024 ] && break; sleep 10
  done
  echo "after stop: max GPU memory used ${m:-?} MiB" >> "$RUN/ray-stop-jobs.log"
}

for spec in $CELLS; do
  IFS=: read -r name L N arm ctl extra <<< "$spec"
  echo "=== cell $name $(date +%T)"
  t0=$(date +%s)
  (cd "$MILES" && exec timeout ${CELL_TIMEOUT:-10800} python3 "$W/scripts/kimi_k31_multiupdate_run.py" \
     --fixture "$FIX/k31-${L}l-896e" --layers $L --num-rollout $N --arm $arm --control $ctl \
     --out "$RUN/$name" --nodes $NNODES --gpus-per-node $NGPU --hardware $HW ${extra//\~/ }) > "$RUN/$name.log" 2>&1 &
  cpid=$!
  # Fail fast: once an SGLang scheduler has died the Miles driver retries /generate until CELL_TIMEOUT
  # (the first H100 S3 attempt hung that way). Keep the traceback, stop the Ray job, end the cell.
  while kill -0 $cpid 2>/dev/null; do
    sleep 30
    if grep -q -m1 "$FAILFAST_PATTERN" "$RUN/$name.log" 2>/dev/null; then
      sleep 60
      grep -n -m40 -E "$FAILFAST_PATTERN|Error|error:|cannot be accessed|Traceback|torch_memory_saver" \
        "$RUN/$name.log" > "$RUN/$name.failfast" 2>/dev/null
      echo "cell $name: SGLang scheduler exception, stopping the cell (see $name.failfast)"
      stop_ray_jobs
      sleep 20; kill -TERM $cpid 2>/dev/null; sleep 30; kill -KILL $cpid 2>/dev/null
      break
    fi
  done
  wait $cpid
  rc=$?
  [ -f "$RUN/$name.failfast" ] && rc=97
  echo "$rc $(( $(date +%s) - t0 ))" > "$RUN/$name.rc"
  echo "cell $name rc=$rc seconds=$(( $(date +%s) - t0 ))"
  if [ -d "$RUN/$name/evidence" ]; then
    PYTHONPATH=$W timeout 3600 python3 -m rl_engine.validation.kimi_k31.multiupdate_evidence "$RUN/$name" > "$RUN/$name.evidence.log" 2>&1
    echo "evidence $name rc=$?"
  fi
done
touch "$RUN/done"; sleep 5; ray stop --force > /dev/null 2>&1
PYTHONPATH=$W python3 "$THIS/scripts/check.py" $STAGE "$RUN" --reference "$THIS/reference/b200-reference.json" --nodes $NNODES --gpus-per-node $NGPU
git -c safe.directory="$W" -C "$W" status --porcelain --untracked-files=no | head -5 > "$RUN/tree_after.txt"
[ -s "$RUN/tree_after.txt" ] && echo "WARNING: tracked files changed during the run (tree_after.txt)"
echo "stage $STAGE done: $RUN"
