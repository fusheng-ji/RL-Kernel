#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# One row 55 cell inside the Miles Kimi-K3.1 image: native arm then strict arm, same job, same
# node(s), each arm with its own cold node-local compile caches; then post (#992, #994) and gates.
# Runs once per node (srun task); task 0 is the Ray head + Miles launcher.
# env: W WORK TAG CELL LAYERS NODES LOSS [IFNAME (NODES=2 only)] [STEPS=6] [IDLE_MAX_MIB=1024]
# EXPECT_CC (default 9.0) exists only for the B200 dry run of these scripts (10.0); leave it unset on H100.
set -uo pipefail
: "${W:?}" "${WORK:?}" "${TAG:?}" "${CELL:?}" "${LAYERS:?}" "${NODES:?}" "${LOSS:?}"
THIS=$W/h100-handoff/k31-55-perf-20261208
RUN=$WORK/runs/k31-55-$CELL-$TAG; SNAP=$RUN/src; SYNC=$RUN/sync; RANK=${SLURM_PROCID:-0}
MILES_SRC=$WORK/src/miles-e48b551; FIX=$WORK/fixtures/k31-${LAYERS}l-896e; DATA=$WORK/data
STEPS=${STEPS:-6}; GPN=4; EP=$((NODES * GPN))
export HOME=/root HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TMPDIR=/tmp
unset WANDB_API_KEY HF_TOKEN
if [ "$NODES" = 2 ]; then
  : "${IFNAME:?IFNAME (the inter-node interface) is required for NODES=2}"
  export NCCL_SOCKET_IFNAME=$IFNAME GLOO_SOCKET_IFNAME=$IFNAME NCCL_RUNTIME_CONNECT=0 MILES_SCRIPT_EXTERNAL_RAY=1
fi
waitfor() { local n=0; until [ -f "$1" ]; do [ -f $SYNC/abort ] && exit 3; sleep 2; n=$((n+1)); [ $n -gt 5400 ] && { echo "timeout waiting $1"; exit 4; }; done; }
myip() { python3 -c "import socket,fcntl,struct,sys;s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);print(socket.inet_ntoa(fcntl.ioctl(s.fileno(),0x8915,struct.pack('256s',sys.argv[1].encode()))[20:24]))" "$1"; }

if [ $RANK -eq 0 ]; then
  [ -e $RUN ] && { echo "$RUN exists: use a new TAG"; exit 2; }
  mkdir -p $RUN $SYNC
  exec > >(tee -a $RUN/stage.log) 2>&1
  date; echo "cell=$CELL layers=$LAYERS nodes=$NODES loss=$LOSS steps=$STEPS"
  python3 $THIS/scripts/preflight.py --w $W --work $WORK --layers $LAYERS --gpus $GPN \
    --idle-max-mib ${IDLE_MAX_MIB:-1024} --capability ${EXPECT_CC:-9.0} --out $RUN/preflight-r0.json > $RUN/preflight-r0.txt 2>&1
  rc=$?; tail -3 $RUN/preflight-r0.txt; [ $rc -ne 0 ] && { touch $SYNC/abort; exit $rc; }
  rsync -a --exclude .git --exclude build --exclude '*.so' --exclude __pycache__ $W/ $SNAP/
  git -C $W rev-parse HEAD > $RUN/commit.txt
  cd $SNAP
  (MAX_JOBS=32 python3 setup.py build_ext --inplace) > $RUN/build.log 2>&1 || { echo "build failed"; tail -30 $RUN/build.log; touch $SYNC/abort; exit 3; }
  python3 - > $RUN/env.json <<'PY'
import json, hashlib, torch, rl_engine._C as c
import sglang, triton
print(json.dumps({"c_file": c.__file__, "c_sha256": hashlib.sha256(open(c.__file__,"rb").read()).hexdigest(),
  "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__, "sglang": sglang.__version__,
  "capability": list(torch.cuda.get_device_capability())}, indent=1))
PY
  cat $RUN/env.json
  python3 - > $RUN/revisions.json <<PY
import json, subprocess, os
def rev(d):
    r = subprocess.run(["git","-C",d,"rev-parse","HEAD"],capture_output=True,text=True)
    return r.stdout.strip() if r.returncode == 0 else "unavailable"
print(json.dumps({"rl_kernel": rev("$W"), "miles": rev("$MILES_SRC"),
  "miles_dirty": subprocess.run(["git","-C","$MILES_SRC","status","--porcelain"],capture_output=True,text=True).stdout != "",
  "image_miles": rev("/root/miles"), "megatron": rev("/root/Megatron-LM"),
  "sglang": rev(os.path.dirname(__import__("sglang").__file__))}, indent=1))
PY
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > $RUN/gpu-inventory.csv
  [ "$NODES" = 2 ] && myip $IFNAME > $SYNC/head_ip
  touch $SYNC/built
else
  waitfor $SYNC/built
  exec > >(tee -a $RUN/stage-r$RANK.log) 2>&1
  python3 $THIS/scripts/preflight.py --w $W --work $WORK --layers $LAYERS --gpus $GPN --node-only \
    --idle-max-mib ${IDLE_MAX_MIB:-1024} --capability ${EXPECT_CC:-9.0} --out $RUN/preflight-r$RANK.json > $RUN/preflight-r$RANK.txt 2>&1
  rc=$?; tail -3 $RUN/preflight-r$RANK.txt; [ $rc -ne 0 ] && { touch $SYNC/abort; exit $rc; }
  cd $SNAP
fi
# secrets for collect.py (never copied): host names, interface addresses, user, job id
{ hostname; hostname -s; hostname -f 2>/dev/null; hostname -I 2>/dev/null | tr ' ' '\n'; echo "${SLURM_JOB_ID:-}"; echo "${SECRET_USER:-}"; } | grep -v '^$' > $RUN/.secrets-r$RANK
nvidia-smi -L > $RUN/gpus-r$RANK.txt
# Miles starts Ray on fixed ports (6379, 8265); another tenant's Ray on this node makes every arm fail
python3 - <<'PORTS' || { echo "Ray ports busy"; touch $RUN/PORT_CONFLICT $SYNC/abort; exit 6; }
import socket, sys
busy = []
for port in (6379, 8265):
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try: s.bind(("0.0.0.0", port))
    except OSError: busy.append(port)
    finally: s.close()
sys.exit(1 if busy else 0)
PORTS
BOOT=$SNAP/rl_engine/integrations/orchestrators/miles/kimi_k31_megatron/bootstrap
HEAD_IP=""; [ "$NODES" = 2 ] && HEAD_IP=$(cat $SYNC/head_ip) && MYIP=$(myip $IFNAME)

for ARM in native strict; do
  # one cold cache per arm, node-local, the same path on every node (Miles forwards the launcher's
  # value to every Ray actor); a shared-FS cache loses fresh cubins, a shared cache warms the 2nd arm
  C=/tmp/k31-55-$CELL-$TAG-$ARM; rm -rf "${C:?}"; mkdir -p $C/t $C/i $C/x
  export TRITON_CACHE_DIR=$C/t TORCHINDUCTOR_CACHE_DIR=$C/i XDG_CACHE_HOME=$C/x
  OUT=$RUN/$ARM; mkdir -p $OUT/perf $OUT/mem $OUT/readback
  ARMENV=""
  [ $ARM = strict ] && ARMENV="RL_KERNEL_KIMI_K31_STRICT=1 RL_KERNEL_KIMI_K31_READBACK_DIR=$OUT/readback"
  python3 -m tools.validation.kimi_k31_node_sampler --out $OUT/mem --interval 0.1 & SP=$!
  ENVV="$ARMENV RL_KERNEL_KIMI_K31_PERF_DIR=$OUT/perf PYTHONPATH=$BOOT:$MILES_SRC:$SNAP"
  if [ $RANK -eq 0 ]; then
    if [ "$NODES" = 2 ]; then
      env $ENVV ray start --head --node-ip-address $HEAD_IP --port 6379 --num-gpus $GPN --disable-usage-stats > $OUT/ray-head.log 2>&1
      touch $SYNC/head-$ARM
      python3 -c "
import ray,time
ray.init(address='auto')
for _ in range(300):
    if sum(1 for n in ray.nodes() if n.get('Alive'))>=2: break
    time.sleep(2)
else: raise SystemExit('worker did not join')" > $OUT/ray-nodes.log 2>&1 || echo "arm $ARM: worker missing"
    fi
    CMD=(python3 $SNAP/scripts/kimi_k31_miles_perf_arm.py --miles-src $MILES_SRC --model $FIX --layers $LAYERS
         --data-dir $DATA --out $OUT --run-id $(basename $RUN)-$ARM --num-nodes $NODES --hardware H100 --gpus-per-node $GPN
         --tp 4 --ep $EP --rollout-tp 4 --num-rollout $STEPS --rollout-batch-size 8 --n-samples 8
         --max-response-len 3072 --seed 1234 --loss $LOSS)
    echo "$ENVV ${CMD[*]}" > $OUT/command.txt
    date +%s > $OUT/t_start
    if [ "$NODES" = 2 ]; then
      env $ENVV MASTER_ADDR=$HEAD_IP "${CMD[@]}" > $OUT/runtime.log 2>&1
    else
      env $ENVV "${CMD[@]}" > $OUT/runtime.log 2>&1
    fi
    rc=$?; date +%s > $OUT/t_end; echo $rc > $OUT/rc
    echo "arm $ARM rc=$rc"; tail -3 $OUT/runtime.log
    touch $SYNC/done-$ARM
  else
    waitfor $SYNC/head-$ARM
    env $ENVV ray start --address $HEAD_IP:6379 --node-ip-address $MYIP --num-gpus $GPN --disable-usage-stats > $OUT/ray-worker-r$RANK.log 2>&1
    waitfor $SYNC/done-$ARM
  fi
  kill $SP; wait $SP 2>/dev/null
  ray stop --force >/dev/null 2>&1; pkill -9 sglang >/dev/null 2>&1; sleep 10
  rm -rf "${C:?}"
done

if [ $RANK -eq 0 ]; then
  bash $THIS/scripts/post_cell.sh $RUN $SNAP $WORK $LOSS $STEPS
  EXPECT_CC=${EXPECT_CC:-9.0} python3 $THIS/scripts/gates.py $RUN $LOSS $STEPS
  rc=$?; date; tail -20 $RUN/summary.txt; exit $rc
fi
