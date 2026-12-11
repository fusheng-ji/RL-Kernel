#!/bin/bash
# #872 task 25 vLLM R3 handoff: one stage on one 8-GPU node. Nothing is built or installed.
# usage: bash stage.sh <RLK> <AREAL> <OUT> <MODEL> <GSM8K> <STAGE>
#   <RLK>    clean checkout of this branch        <AREAL>  AReaL clone with areal-vllm-r3.patch applied
#   <OUT>    output root                          <MODEL>  Marco-Nano-Instruct directory
#   <GSM8K>  GSM8K dataset directory (openai/gsm8k, config "main")
#   <STAGE>  H1 | H2 | H3 | ALL (H1 and H2 side by side on GPUs 0 and 1, then H3 on all 8)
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
  local arm=$1 strict=$2
  local R=$OUT/H3/$arm
  mkdir -p "$R"
  export H3_RUN=$R H3_MODEL=$MODEL H3_GSM8K=$GSM8K H3_PYTHONPATH=$PYTHONPATH T25_R3_STATS=$R/stats.jsonl
  export RL_KERNEL_VLLM_STRICT_MOE=$strict RL_KERNEL_MEGATRON_STRICT_MOE=$strict
  local t0=$(date +%s)
  (cd "$AREAL" && timeout --kill-after=60 "$H3_CAP" python "$HERE"/h3_run.py --config "$HERE"/h3.yaml \
     trial_name=$arm ${T25_H3_ARGS:-}) > "$R"/run.log 2>&1
  echo "H3-$arm exit=$? seconds=$(( $(date +%s) - t0 ))" >> "$OUT"/H3/exits.txt
  # leftovers of a timed-out run hold GPUs; this stage owns the node
  pkill -u "$(id -u)" -f "areal.infra.rpc.rpc_server|areal_vllm_server|vllm.entrypoints" 2>/dev/null
  sleep 20
  python "$HERE"/h3_check.py "$R" --arm $arm --layers "$LAYERS" > "$R"/check.log 2>&1
  echo "H3-$arm check=$?" >> "$OUT"/H3/exits.txt
  export RL_KERNEL_VLLM_STRICT_MOE=0 RL_KERNEL_MEGATRON_STRICT_MOE=0
}

stage_h3() {
  # H3: AReaL GRPO, vLLM rollout, Megatron actor, R3 on; native arm, then strict arm. 8 GPUs.
  mkdir -p "$OUT"/H3; : > "$OUT"/H3/exits.txt; identity "$OUT"/H3
  h3_arm native 0
  h3_arm strict 1
  echo "rlk status after [$(git -c safe.directory="$RLK" -C "$RLK" status --porcelain | tr '\n' ' ')]" >> "$OUT"/H3/env.txt
  echo "areal status after [$(git -c safe.directory="$AREAL" -C "$AREAL" status --porcelain | tr '\n' ' ')]" >> "$OUT"/H3/env.txt
  sed 's/^/H3 /' "$OUT"/H3/exits.txt
}

case $STAGE in
  H1) stage_h1 ;;
  H2) stage_h2 ;;
  H3) stage_h3 ;;
  ALL)
    (export CUDA_VISIBLE_DEVICES=0; stage_h1) & p1=$!
    (export CUDA_VISIBLE_DEVICES=1; stage_h2) & p2=$!
    wait $p1 $p2
    stage_h3 ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
rm -rf "$SCRATCH"
