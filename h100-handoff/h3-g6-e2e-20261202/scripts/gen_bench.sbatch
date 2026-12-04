#!/bin/bash
#SBATCH --job-name=exp
#SBATCH --nodes=1
#SBATCH --ntasks=1
# P6, rollout generation benchmark on one node's 4 GPUs: each ARM x SHAPE in turn (gen_bench.py).
# usage: sbatch [--partition/--account/--time/--output] --gres=gpu:4 --exclusive --mem=0 \
#          --export=ALL,THIS_DIR=<this scripts dir>,SITE=<site env file>,TAG=<tag>[,ARMS="...",SHAPES="..."] gen_bench.sbatch
# Defaults: ARMS="omni-stock omni-recipe rlk sglang", SHAPES="g6 768p" (sglang runs 768p only).
# Optional SGLANG_SERVE_ARGS: the sglang arm's residency flags in place of "--performance-mode speed" (gen_bench.py).
set -u
: "${THIS_DIR:?}" "${SITE:?}" "${TAG:?}"
source "$SITE"
ARMS=${ARMS:-omni-stock omni-recipe rlk sglang}
SHAPES=${SHAPES:-g6 768p}
export RUN=$WORK/runs/p6-gen-$TAG SLURM_JOB_ID
mkdir -p "$RUN"
busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024' | wc -l)
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv,noheader > "$RUN/gpus.txt"
[[ $busy == 0 ]] || { echo "GPUs in use at start; not started" | tee "$RUN/summary.txt"; exit 96; }
if [[ " $ARMS " == *" rlk "* ]]; then
  bash "$THIS_DIR/build_check.sh" > "$RUN/build_check.log" 2>&1 || { echo "build/env check failed" | tee -a "$RUN/summary.txt"; exit 3; }
fi
source "$THIS_DIR/env_common.sh"
for shape in $SHAPES; do
  for arm in $ARMS; do
    [[ $arm == sglang && $shape == g6 ]] && continue
    out=$RUN/$arm-$shape; mkdir -p "$out"
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > "$out/smi.csv" & smi=$!
    (while :; do free -m | awk '/^Mem:/ {print $3}'; sleep 2; done) > "$out/host_mem_used_MiB.txt" & hostmem=$!
    if [[ $arm == sglang ]]; then
      (export PATH=$SGLANG_BIN:$PATH HF_HOME=$SGLANG_HF_HOME HF_HUB_OFFLINE=1 PYTHONPATH=; \
       timeout ${ARM_TIMEOUT:-5400} "$SGLANG_BIN/python" "$THIS_DIR/gen_bench.py" --arm sglang --shape "$shape" \
         --prompts "$DATA_DIR/train.parquet" --out "$out" --sglang-model "${SGLANG_MODEL:-MiniMaxAI/MiniMax-H3}" \
         --sglang-port $((30000 + SLURM_JOB_ID % 2000))) > "$out/run.log" 2>&1
    else
      (cd "$RLK_W" && timeout ${ARM_TIMEOUT:-5400} python "$THIS_DIR/gen_bench.py" --arm "$arm" --shape "$shape" \
         --model "$MODEL_PATH" --transformer "$ACTOR_CONFIG_PATH" --prompts "$DATA_DIR/train.parquet" --out "$out") \
        > "$out/run.log" 2>&1
    fi
    rc=$?
    kill $smi $hostmem 2>/dev/null
    peak=$(awk -F', ' '{if ($2 > m) m = $2} END {print m}' "$out/smi.csv")
    hostpeak=$(sort -n "$out/host_mem_used_MiB.txt" | tail -1)
    extra=; [[ $arm == sglang ]] && extra="serve_args=\"${SGLANG_SERVE_ARGS:---performance-mode speed}\" "
    echo "$arm $shape exit=$rc peak_MiB=$peak host_used_peak_MiB=$hostpeak $extra$(tail -1 "$out/run.log" | cut -c1-200)" \
      | tee -a "$RUN/summary.txt"
    sleep 20  # let the previous engine's processes go before the next arm starts
  done
done
for W in "$RLK_W" "$FORK_W"; do echo "after $(basename "$W"): $(git -C "$W" status --porcelain --untracked-files=no | wc -l)" >> "$RUN/summary.txt"; done
