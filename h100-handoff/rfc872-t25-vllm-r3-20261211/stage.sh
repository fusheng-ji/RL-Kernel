#!/bin/bash
# #872 task 25 vLLM R3 handoff: one stage on one 8-GPU node. Nothing is built or installed.
# usage: bash stage.sh <RLK> <AREAL> <OUT> <MODEL> <GSM8K> <STAGE> [<CLUSTER_ENV>]
#   <RLK>    clean checkout of this branch        <AREAL>  AReaL clone with areal-vllm-r3.patch applied
#   <OUT>    output root                          <MODEL>  Marco-Nano-Instruct directory
#   <GSM8K>  GSM8K dataset directory (openai/gsm8k, config "main")
#   <STAGE>  H1 | H2 | H3 | ALL (H1 and H2 side by side on GPUs 0 and 1, then H3 on all 8; one 8-GPU node)
#            H12 (H1 and H2 side by side on GPUs 0 and 1; one node with >= 2 GPUs)
#            H3X (H3 on two 4-GPU nodes: run on the first node of a 2-node allocation; stage.sh starts
#                 a fresh Ray cluster per arm, head here and a worker on the other node via srun)
#            H3R (R3 control, same two-node layout as H3X: seeds 1-3 x native/strict x R3 on/off,
#                 12 arms, 30 min cap each; see rfc872-t25-r3-control-20261215/README.md)
#   <CLUSTER_ENV>  optional file sourced first on every node (the bundle's cluster_env.sh: CUDA, NCCL
#                  and network settings of the H100 cluster); stage.sh's own settings come after it
# Runs with the `python` first on PATH (the bundle's AReaL venv: vLLM 0.19.1, Megatron).
# T25_DRY_RUN=1 (off-Hopper dry runs only) sets RL_KERNEL_STRICT_MOE_DRY_RUN=1, and T25_H3_ARGS adds
# AReaL overrides to both H3 arms (dry runs on fewer GPUs only). Leave both unset on H100.
set -u
RLK=$(cd "$1" && pwd)
AREAL=$(cd "$2" && pwd)
OUT=$3
MODEL=$(cd "$4" && pwd)
GSM8K=$(cd "$5" && pwd)
STAGE=$6
CLUSTER_ENV=${7:-}
if [ -n "$CLUSTER_ENV" ]; then
  CLUSTER_ENV=$(cd "$(dirname "$CLUSTER_ENV")" && pwd)/$(basename "$CLUSTER_ENV")
  # shellcheck disable=SC1090
  source "$CLUSTER_ENV"
fi
HERE=$RLK/h100-handoff/rfc872-t25-vllm-r3-20261211
LAYERS=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['num_hidden_layers'])" "$MODEL/config.json")
H3_CAP=${T25_H3_CAP:-45m}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

unset WANDB_API_KEY HF_TOKEN RL_KERNEL_STRICT_MOE_DRY_RUN RL_KERNEL_VLLM_STRICT_MOE RL_KERNEL_MEGATRON_STRICT_MOE
unset RL_KERNEL_VLLM_INTEGRATION VLLM_ENABLE_V1_MULTIPROCESSING
[ "${T25_DRY_RUN:-0}" = 1 ] && export RL_KERNEL_STRICT_MOE_DRY_RUN=1
# Node-local scratch: vLLM's IPC socket paths must stay short, and a shared Triton cache races.
SCRATCH=/tmp/t25r3-$(id -u)-$$
mkdir -p "$SCRATCH"
export HOME=${HOME:-/root} TMPDIR=$SCRATCH TRITON_CACHE_DIR=$SCRATCH/triton
export PYTHONPATH=$AREAL:$RLK:$HERE:$HERE/plugin
export VLLM_PLUGINS=t25_r3 T25_RLK=$RLK
export CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1
export RL_KERNEL_VLLM_STRICT_MOE=0 RL_KERNEL_MEGATRON_STRICT_MOE=0
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Megatron pipeline parallel (pp > 1): NCCL's lazy runtime connect has hung PP p2p setup before.
export NCCL_RUNTIME_CONNECT=0
H3_CONFIG=$HERE/h3.yaml
RAY_PORT=${T25_RAY_PORT:-26391}
RAY_TMP=/tmp/rt25-$(id -u)
TWO_NODE=0
H3DIR=$OUT/H3
# the venv may not put Ray's console script on PATH; the module always works
RAY_CLI="python -m ray.scripts.scripts"
# Ray's daemons must not carry the Slurm step's variables: every process Ray spawns inherits them, and
# AReaL's RPC server takes SLURM_PROCID over --worker-index, so all workers would register as index 0.
# Ray's logical "memory" resource is not left to its default (available RAM minus an object store of
# min(30 %, 186 GiB)): with 256 GiB free that gives about 179 GiB, less than the 4 x 64 GiB one role's
# bundle asks for, and AReaL's placement then fails after 300 s. It is a scheduling label only; RAM
# actually used is far lower (see README). The object store gets a fixed size too.
RAY_MEM=$(( ${T25_RAY_MEMORY_GIB:-288} * 1024 * 1024 * 1024 ))
RAY_OSM=$(( ${T25_RAY_OBJECT_STORE_GIB:-16} * 1024 * 1024 * 1024 ))
RAY_RES="--num-cpus=${T25_RAY_CPUS:-32} --num-gpus=4 --memory=$RAY_MEM --object-store-memory=$RAY_OSM"
ray_cli() { env $(env | cut -d= -f1 | grep '^SLURM_' | sed 's/^/-u /') $RAY_CLI "$@"; }

identity() {
  local out=$1
  {
    for t in HEAD HEAD:rl_engine HEAD:tests HEAD:scripts HEAD:h100-handoff; do
      echo "rlk $t $(git -c safe.directory="$RLK" -C "$RLK" rev-parse $t)"
    done
    echo "rlk status [$(git -c safe.directory="$RLK" -C "$RLK" status --porcelain | tr '\n' ' ')]"
    echo "areal HEAD^{tree} $(git -c safe.directory="$AREAL" -C "$AREAL" rev-parse 'HEAD^{tree}')"
    echo "areal HEAD^ $(git -c safe.directory="$AREAL" -C "$AREAL" rev-parse 'HEAD^')"
    echo "areal status [$(git -c safe.directory="$AREAL" -C "$AREAL" status --porcelain | tr '\n' ' ')]"
    python -c 'import torch; print("torch", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.device_count())'
    python -c 'import vllm; print("vllm", vllm.__version__)'
    python -c 'import megatron.core as m; print("megatron", m.__version__)'
    python -c 'import areal, rl_engine, os, sys; t = sys.argv[1:]; print("imports areal_from_clone", areal.__file__.startswith(t[0]), "rl_engine_from_rlk", rl_engine.__file__.startswith(t[1]))' "$AREAL" "$RLK"
    python -c 'import json, sys; c = json.load(open(sys.argv[1])); print("model", c["model_type"], c["hidden_size"], c["num_hidden_layers"], c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"])' "$MODEL/config.json"
    echo "dry_run ${RL_KERNEL_STRICT_MOE_DRY_RUN:-0} h3_args [${T25_H3_ARGS:-}]"
  } > "$out"/env.txt 2> "$out"/env.err
}

stage_h1() {
  # H1: tests (RL-Kernel strict MoE + AReaL R3), the strict layer's row invariance at the model's
  # shape, and AReaL's vLLM server with routes, native and strict. One GPU.
  local O=$OUT/H1
  mkdir -p "$O"; : > "$O"/exits.txt; identity "$O"
  local tests=(tests/backends/cuda/test_strict_moe.py tests/backends/cuda/test_router_projection.py
               tests/backends/cuda/test_grouped_expert_gemm.py
               tests/integrations/engines/train/megatron/test_megatron_strict_moe.py)
  (cd "$RLK" && timeout 10m python -m pytest -q -rs -p no:cacheprovider "${tests[@]}") > "$O"/tests-rlk.txt 2>&1
  echo "TA exit=$?" >> "$O"/exits.txt
  (cd "$AREAL" && timeout 10m python -m pytest -q -rs -p no:cacheprovider tests/test_vllm_r3_capture.py \
     tests/test_r3_preprocess.py tests/test_remote_inf_engine_r3.py tests/test_vllm_generation_request.py \
     tests/test_r3_config_discovery.py tests/test_r3_engine_validation.py tests/test_r3_layout.py \
     tests/test_r3_native_router_replay.py tests/test_r3_orchestration.py tests/test_ppo_actor_r3.py) \
     > "$O"/tests-areal.txt 2>&1
  echo "TB exit=$?" >> "$O"/exits.txt
  timeout 10m python "$HERE"/h1_layer_invariance.py --model "$MODEL" --out "$O"/layer-invariance.json \
    > "$O"/layer-invariance.log 2>&1
  echo "L exit=$?" >> "$O"/exits.txt
  RL_KERNEL_VLLM_STRICT_MOE=0 timeout 15m python "$HERE"/h1_server_check.py --model "$MODEL" \
    --out "$O"/server-native > "$O"/server-native.log 2>&1
  echo "SN exit=$?" >> "$O"/exits.txt
  RL_KERNEL_VLLM_STRICT_MOE=1 timeout 15m python "$HERE"/h1_server_check.py --model "$MODEL" \
    --out "$O"/server-strict > "$O"/server-strict.log 2>&1
  echo "SS exit=$?" >> "$O"/exits.txt
  echo "rlk status after [$(git -c safe.directory="$RLK" -C "$RLK" status --porcelain | tr '\n' ' ')]" >> "$O"/env.txt
  echo "areal status after [$(git -c safe.directory="$AREAL" -C "$AREAL" status --porcelain | tr '\n' ' ')]" >> "$O"/env.txt
  sed 's/^/H1 /' "$O"/exits.txt
}

stage_h2() {
  # H2: the strict layer in vLLM's in-process engine on the real model, R3 capture on: captured
  # routes == strict ids recomputed from the block inputs (eager), and capture under
  # torch.compile + CUDA graphs. One GPU.
  local O=$OUT/H2
  mkdir -p "$O"; : > "$O"/exits.txt; identity "$O"
  for mode in eager compiled; do
    (cd "$RLK" && VLLM_ENABLE_V1_MULTIPROCESSING=0 timeout 20m python scripts/check_vllm_strict_moe.py \
       --model "$MODEL" --mode $mode --routed-experts --out "$O"/$mode-r3.json) > "$O"/$mode-r3.log 2>&1
    echo "$mode exit=$?" >> "$O"/exits.txt
  done
  echo "rlk status after [$(git -c safe.directory="$RLK" -C "$RLK" status --porcelain | tr '\n' ' ')]" >> "$O"/env.txt
  sed 's/^/H2 /' "$O"/exits.txt
}

h3_arm() {
  # h3_arm <run name> <arm: native|strict> <r3: on|off> [AReaL overrides...]
  local name=$1 arm=$2 r3=$3; shift 3
  local strict=0; [ "$arm" = strict ] && strict=1
  local R=$H3DIR/$name
  mkdir -p "$R"
  export H3_RUN=$R H3_MODEL=$MODEL H3_GSM8K=$GSM8K H3_PYTHONPATH=$PYTHONPATH T25_R3_STATS=$R/stats.jsonl
  export RL_KERNEL_VLLM_STRICT_MOE=$strict RL_KERNEL_MEGATRON_STRICT_MOE=$strict
  local r3args=""
  [ "$r3" = off ] && r3args="rollout.return_routed_experts=false actor.megatron.enable_router_replay=false"
  local t0=$(date +%s)
  if [ "$TWO_NODE" = 1 ] && ! ray_up; then
    # start-up failure outside the arm: one more try, then give up on this arm
    node_clean; ray_down; sleep 30
    if ! ray_up; then
      echo "H3-$name exit=ray seconds=$(( $(date +%s) - t0 ))" >> "$H3DIR"/exits.txt
      node_clean; ray_down
      return
    fi
    echo "H3-$name ray_retry=1" >> "$H3DIR"/exits.txt
  fi
  (cd "$AREAL" && timeout --kill-after=60 "$H3_CAP" python "$HERE"/h3_run.py --config "$H3_CONFIG" \
     trial_name="${name//\//-}" $r3args "$@" ${T25_H3_ARGS:-}) > "$R"/run.log 2>&1
  echo "H3-$name exit=$? seconds=$(( $(date +%s) - t0 ))" >> "$H3DIR"/exits.txt
  # leftovers of a timed-out run hold GPUs; this stage owns the node(s)
  node_clean
  [ "$TWO_NODE" = 1 ] && ray_down
  sleep 20
  python "$HERE"/h3_check.py "$R" --arm "$arm" --r3 "$r3" --layers "$LAYERS" > "$R"/check.log 2>&1
  echo "H3-$name check=$?" >> "$H3DIR"/exits.txt
  export RL_KERNEL_VLLM_STRICT_MOE=0 RL_KERNEL_MEGATRON_STRICT_MOE=0
}

node_clean() {
  $RAY_CLI stop --force > /dev/null 2>&1
  pkill -u "$(id -u)" -f "areal.infra.rpc.rpc_server|areal_vllm_server|vllm.entrypoints|raylet|gcs_server" 2>/dev/null
}

# Two-node H3 (H3X): a fresh Ray cluster per arm. The head runs here (node A, with the driver); the
# worker runs on node B in an `srun --overlap` step that executes this script's _rayworker stage, so
# both nodes get the same environment. Each AReaL role asks for 4 one-GPU workers, which Ray packs
# into one 4-GPU bundle, so rollout takes one whole node and the actor the other.
other_node() {
  scontrol show hostnames "$SLURM_JOB_NODELIST" | grep -v -x "$(hostname -s)" | head -1
}

ray_up() {
  local nodeb ip
  nodeb=$(other_node)
  ip=$(python -c 'import socket; print(socket.gethostbyname(socket.gethostname()))')
  mkdir -p "$RAY_TMP"
  ray_cli start --head --port="$RAY_PORT" $RAY_RES --temp-dir="$RAY_TMP" --disable-usage-stats \
    > "$H3DIR"/ray-head.log 2>&1
  srun --overlap -N 1 -n 1 -w "$nodeb" bash "$0" "$RLK" "$AREAL" "$OUT" "$MODEL" "$GSM8K" _rayworker \
    "$CLUSTER_ENV" "$ip:$RAY_PORT" > "$H3DIR"/ray-worker.log 2>&1 &
  RAY_WORKER_STEP=$!
  export RAY_ADDRESS=$ip:$RAY_PORT
  # each probe gets its own timeout: ray.init against a head that is not up can block forever
  local t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt 300 ]; do
    timeout 30 python -c 'import ray, sys; ray.init(address="auto", logging_level="ERROR"); sys.exit(0 if ray.cluster_resources().get("GPU", 0) >= 8 else 1)' \
      > /dev/null 2>&1 && {
        echo "ray up: 2 nodes, 8 GPUs ($(( $(date +%s) - t0 )) s)" >> "$H3DIR"/ray.txt
        timeout 30 python -c 'import ray; ray.init(address="auto", logging_level="ERROR")
for n in ray.nodes():
    r = n["Resources"]; print("ray node cpu %s gpu %s memory %.0f GiB object_store %.0f GiB" % (r.get("CPU"), r.get("GPU"), r.get("memory", 0) / 2**30, r.get("object_store_memory", 0) / 2**30))' \
          >> "$H3DIR"/ray.txt 2>&1
        return 0; }
    kill -0 "$RAY_WORKER_STEP" 2> /dev/null || { echo "ray up: worker step exited (ray-worker.log)" >> "$H3DIR"/ray.txt; return 1; }
    sleep 5
  done
  echo "ray up: worker did not join within 300 s" >> "$H3DIR"/ray.txt
  return 1
}

ray_down() {
  srun --overlap -N 1 -n 1 -w "$(other_node)" bash "$0" "$RLK" "$AREAL" "$OUT" "$MODEL" "$GSM8K" _nodeclean \
    "$CLUSTER_ENV" > /dev/null 2>&1
  kill "$RAY_WORKER_STEP" 2> /dev/null
  wait "$RAY_WORKER_STEP" 2> /dev/null
  unset RAY_ADDRESS
}

stage_h3() {
  # H3: AReaL GRPO, vLLM rollout, Megatron actor, R3 on; native arm, then strict arm.
  # H3: one 8-GPU node (h3.yaml); H3X: two 4-GPU nodes (h3_2x4.yaml).
  H3DIR=$OUT/H3
  mkdir -p "$H3DIR"; : > "$H3DIR"/exits.txt; identity "$H3DIR"
  h3_arm native native on
  h3_arm strict strict on
  status_after "$H3DIR"
  sed 's/^/H3 /' "$H3DIR"/exits.txt
}

status_after() {
  echo "rlk status after [$(git -c safe.directory="$RLK" -C "$RLK" status --porcelain | tr '\n' ' ')]" >> "$1"/env.txt
  echo "areal status after [$(git -c safe.directory="$AREAL" -C "$AREAL" status --porcelain | tr '\n' ' ')]" >> "$1"/env.txt
}

stage_h3r() {
  # H3R (#872 task 25 R3 control, two 4-GPU nodes): for each seed, the native and the strict MoE
  # arm, each with R3 on and with R3 off (h3_2x4.yaml plus seed=<s>). Then h3_compare.py.
  H3DIR=$OUT/H3R
  # exits.txt is appended to, so seeds run in separate allocations into one <OUT> keep every line
  mkdir -p "$H3DIR"; echo "H3R start seeds [${T25_H3R_SEEDS:-1 2 3}] $(date -u +%FT%TZ)" >> "$H3DIR"/exits.txt
  identity "$H3DIR"
  local seed arm r3
  for seed in ${T25_H3R_SEEDS:-1 2 3}; do
    for arm in native strict; do
      for r3 in on off; do
        h3_arm "s$seed/$arm-$r3" "$arm" "$r3" seed="$seed"
      done
    done
  done
  python "$HERE"/h3_compare.py "$H3DIR" --seeds "$(echo ${T25_H3R_SEEDS:-1 2 3} | tr ' ' ,)" \
    > "$H3DIR"/compare.log 2>&1
  echo "H3R compare=$?" >> "$H3DIR"/exits.txt
  status_after "$H3DIR"
  sed 's/^/H3R /' "$H3DIR"/exits.txt
}

case $STAGE in
  H1) stage_h1 ;;
  H2) stage_h2 ;;
  H3) stage_h3 ;;
  H3X) H3_CONFIG=$HERE/h3_2x4.yaml; TWO_NODE=1; node_clean; stage_h3 ;;
  H3R) H3_CONFIG=$HERE/h3_2x4.yaml; TWO_NODE=1; H3_CAP=${T25_H3_CAP:-30m}; node_clean; stage_h3r ;;
  H12)
    (export CUDA_VISIBLE_DEVICES=0; stage_h1) & p1=$!
    (export CUDA_VISIBLE_DEVICES=1; stage_h2) & p2=$!
    wait $p1 $p2 ;;
  _rayworker)
    # internal (H3X): Ray worker on the other node, same environment as the head
    mkdir -p "$RAY_TMP"
    exec env $(env | cut -d= -f1 | grep '^SLURM_' | sed 's/^/-u /') $RAY_CLI start --address="$8" $RAY_RES --temp-dir="$RAY_TMP" --disable-usage-stats --block ;;
  _nodeclean) node_clean ;;
  ALL)
    (export CUDA_VISIBLE_DEVICES=0; stage_h1) & p1=$!
    (export CUDA_VISIBLE_DEVICES=1; stage_h2) & p2=$!
    wait $p1 $p2
    stage_h3 ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
rm -rf "$SCRATCH"
