#!/bin/bash
#SBATCH --job-name=exp
#SBATCH <site-specific>
#SBATCH <site-specific>
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:b200:8
#SBATCH --exclusive
#SBATCH <site-specific>
#SBATCH --mem=1400G
#SBATCH --time=03:00:00
#SBATCH <site-specific>
# Perf round 5 layouts (2026-12-06): the actor as DP replicas of TP1 / TP2 / TP4 on 8 x B200, rollout replicas
# of the actor's TP size, with the chunk-owner gradient exchange. One node, one part after another:
#   G5 rows (h3_grid_train_step.py, every rank against its own single-GPU run, bit for bit):
#     tp1dp8 / tp2dp4 at 928 rows with fast, then (after the G6 arms) the recipe size, ieee, the injected
#     negative control and tp4dp2 with the new exchange.
#   G6 R/R arms (the launcher with ACTOR_TP / ACTOR_DP; fast, FA4 Ulysses, the G6 workload, 8 steps):
#     tp1dp8, tp2dp4, tp4dp2, and tp1dp8_prof (engine phase times, not a timing arm).
# Every G6 arm must keep every gate at 0.
set -uo pipefail
D=<DATA>
RLK_W=${RLK_W:?}
FORK_W=${FORK_W:?}
ARMS=${ARMS-tp1dp8 tp2dp4 tp4dp2 tp1dp8_prof}
G5_FIRST=${G5_FIRST-tp1dp8_928_fast tp2dp4_928_fast}
G5_LAST=${G5_LAST-tp1dp8_recipe_fast tp2dp4_recipe_fast tp1dp8_928 tp2dp4_928 inject_tp1dp8_928 inject_tp2dp4_928 tp4dp2_928_fast}
VENV=$D/final-run/venv-torch214
B=$D/rl-kernel-h3-b200
R=$D/final-run/rewards
OUT=<HOME>/<HANDOFF>/jobs/final-run/lay-$SLURM_JOB_ID; mkdir -p "$OUT"
export BUILD_TMP=$D/t/lay$SLURM_JOB_ID; mkdir -p "$BUILD_TMP/bin"
export CUDA_HOME=/usr/local/cuda-13.0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 KERNEL_ALIGN_USE_FAST_MATH=0
ln -sf $VENV/bin/ninja "$BUILD_TMP/bin/ninja"
export PATH=$VENV/bin:$BUILD_TMP/bin:$CUDA_HOME/bin:$PATH
for W in "$RLK_W" "$FORK_W"; do
  [[ $(git -C "$W" status --porcelain --untracked-files=no | wc -l) == 0 ]] || { echo "$W dirty" > "$OUT/summary.txt"; exit 3; }
  echo "$(basename $W) $(git -C "$W" log -1 --format='%H %s')" >> "$OUT/commits.txt"
done
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader > "$OUT/gpus.txt"
for W in "$RLK_W"; do
  cd "$W"
  TMPDIR=$BUILD_TMP RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=64 python setup.py build_ext --inplace > "$OUT/build-$(basename $W).log" 2>&1 \
    || { echo "build failed in $W" >> "$OUT/summary.txt"; exit 3; }
  PYTHONPATH=$FORK_W:$W python - >> "$OUT/env.txt" 2>&1 <<PY || { echo "env check failed for $W" >> "$OUT/summary.txt"; exit 3; }
import os, sys, torch, diffusers, vllm, vllm_omni, verl_omni
from rl_engine.backends.extension import _C
print("torch", torch.__version__, "diffusers", diffusers.__version__, "vllm", vllm.__version__, "cc", torch.cuda.get_device_capability(0))
print("_C", os.path.realpath(_C.__file__)); print("verl_omni", os.path.realpath(verl_omni.__file__))
ok = os.path.realpath(_C.__file__).startswith(os.path.realpath("$W") + "/") and os.path.realpath(verl_omni.__file__).startswith(os.path.realpath("$FORK_W") + "/")
sys.exit(0 if ok else 3)
PY
done
export TMPDIR=/tmp/lay$SLURM_JOB_ID; mkdir -p "$TMPDIR"   # short: vLLM's IPC paths
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export MODEL_PATH=$D/h3-fl2va/FL2VA ACTOR_CONFIG_PATH=$B/checkpoint/transformer
export DATA_DIR=$D/final-run/prompts/g6 CLAP_MODEL_PATH=$R/larger_clap_general IMAGEBIND_MODEL_PATH=$R/imagebind_huge.pth
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export ACTOR_ATTN_BACKEND=native ROLLOUT_ATTN_BACKEND=TORCH_SDPA ROLLOUT_TRUST_REMOTE_CODE=True
A=actor_rollout_ref.actor.rl_kernel_h3
COMMON="$A.attention=fa4 $A.cp_mode=ulysses $A.lora_gemm=fast"
arm() {  # NAME ACTOR_TP ACTOR_DP extra-overrides...
  local name=$1 rlk=$RLK_W; export ACTOR_TP=$2 ACTOR_CP=1 ACTOR_DP=$3 ROLLOUT_TP=${RTP:-$2}; shift 3   # RTP: rollout TP when not the actor's
  local o=$OUT/$name; mkdir -p "$o"
  export PYTHONPATH=$FORK_W:$rlk RL_KERNEL_ROOT=$rlk
  export OUTPUT_DIR=$D/final-run/g6/lay-$SLURM_JOB_ID-$name; mkdir -p "$OUTPUT_DIR"
  export RL_KERNEL_H3_SYNC_DIR=${SYNC_ROOT:-$D/t}/laysync$SLURM_JOB_ID-$name; mkdir -p "$RL_KERNEL_H3_SYNC_DIR"   # SYNC_ROOT=/dev/shm: the launcher's default place
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > "$o/smi.csv" &
  local smi=$!
  cd "$FORK_W"
  timeout ${ARM_TIMEOUT:-2400} bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_rl_kernel_rr.sh $COMMON "$@" > "$o/train.log" 2>&1
  local rc=$?
  kill $smi 2>/dev/null
  echo "$name train exit=$rc" >> "$OUT/summary.txt"
  grep -E 'rlk_(velocity|mean)_mismatch|rlk_digests_compared|logprob_abs_diff|step:' "$o/train.log" | tail -n 60 > "$o/gate-lines.txt"
  awk -F', ' '{if ($2 > m[$1]) m[$1] = $2} END {for (i in m) printf "%s %s ", i, m[i]}' "$o/smi.csv" | sed "s/^/$name peak_MiB_per_gpu: /" >> "$OUT/summary.txt"
  echo >> "$OUT/summary.txt"
  rm -rf "${RL_KERNEL_H3_SYNC_DIR:?}"
  ray stop --force > /dev/null 2>&1   # hand the GPUs back before the next arm
  for i in $(seq 60); do
    [[ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024' | wc -l) == 0 ]] && break
    sleep 5
  done
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$o/gpus-after.txt"
}
port=$((29600 + SLURM_JOB_ID % 300))
g5() {  # NAME TP DP extra-args...
  local name=$1 tp=$2 dp=$3; shift 3
  port=$((port + 1))
  mkdir -p "$OUT/g5-$name"
  cd "$RLK_W"
  PYTHONPATH=$RLK_W TMPDIR=$BUILD_TMP TRITON_CACHE_DIR=$BUILD_TMP/triton TORCH_KERNEL_CACHE_PATH=$BUILD_TMP/tk MASTER_ADDR=<IP> MASTER_PORT=$port \
    timeout 1500 srun --ntasks=8 --cpus-per-task=12 --cpu-bind=none --kill-on-bad-exit=1 \
    python tools/validation/models/h3_grid_train_step.py --checkpoint "$B/checkpoint" --tp $tp --cp 1 --dp $dp --sp \
    --provider-boundaries --refiner-lora --repeat --passes 11 --optimizer-steps 2 --attention fa4 --cp-mode ulysses --out "$OUT/g5-$name" "$@" \
    > "$OUT/g5-$name/run.log" 2>&1
  echo "g5 $name exit=$? $(tail -1 "$OUT/g5-$name/run.log" | cut -c1-400)" >> "$OUT/summary.txt"
}
g5rows() {
  for r in "$@"; do
    case $r in
      tp1dp8_928_fast)     g5 $r 1 8 --size 928 --lora-gemm fast ;;
      tp2dp4_928_fast)     g5 $r 2 4 --size 928 --lora-gemm fast ;;
      tp4dp2_928_fast)     g5 $r 4 2 --size 928 --lora-gemm fast ;;
      tp1dp8_928)          g5 $r 1 8 --size 928 ;;
      tp2dp4_928)          g5 $r 2 4 --size 928 ;;
      inject_tp1dp8_928)   g5 $r 1 8 --size 928 --max-norm 1e9 --inject 17.attn.to_v.A:5 ;;
      inject_tp2dp4_928)   g5 $r 2 4 --size 928 --max-norm 1e9 --inject 17.attn.to_v.A:5 ;;
      tp1dp8_recipe_fast)  g5 $r 1 8 --size recipe --lora-gemm fast ;;
      tp2dp4_recipe_fast)  g5 $r 2 4 --size recipe --lora-gemm fast ;;
      tp4dp2_928_fast_cap8)      g5 $r 4 2 --size 928 --lora-gemm fast --collective-mib 8 ;;    # capacity split (needs 7cf70fc32)
      tp2dp4_recipe_fast_cap16)  g5 $r 2 4 --size recipe --lora-gemm fast --collective-mib 16 ;;
      tp4dp2_recipe_fast)        g5 $r 4 2 --size recipe --lora-gemm fast ;;
      *) echo "unknown g5 row $r" >> "$OUT/summary.txt" ;;
    esac
  done
}
g5rows $G5_FIRST
for a in $ARMS; do
  case $a in
    tp1dp8)      arm tp1dp8 1 8 ;;
    tp2dp4)      arm tp2dp4 2 4 ;;
    tp4dp2)      arm tp4dp2 4 2 ;;
    tp1dp8_r2)   RTP=2 arm tp1dp8_r2 1 8 ;;   # actor TP1 x DP8, 4 rollout replicas of TP2 (needs 10489e3e1 + fork rollout_tp)
    tp1dp8_r4)   RTP=4 arm tp1dp8_r4 1 8 ;;   # actor TP1 x DP8, 2 rollout replicas of TP4
    tp1dp8_r2_prof) RTP=2 RL_KERNEL_H3_PHASE_TIMES=1 arm tp1dp8_r2_prof 1 8 '+ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_PHASE_TIMES="1"' ;;
    tp1dp8_r2_nosleep) RTP=2 arm tp1dp8_r2_nosleep 1 8 actor_rollout_ref.rollout.free_cache_engine=False ;;
    # stock switch: old_log_probs := rollout_log_probs, no recompute pass (the 192 rollout digests are not compared)
    tp1dp8_r2_nosleep_bypass) RTP=2 arm tp1dp8_r2_nosleep_bypass 1 8 actor_rollout_ref.rollout.free_cache_engine=False algorithm.rollout_correction.bypass_mode=True ;;
    tp1dp8_nosleep) arm tp1dp8_nosleep 1 8 actor_rollout_ref.rollout.free_cache_engine=False ;;  # rollout servers stay awake (no sleep / wake per step)
    tp2dp4_nosleep) arm tp2dp4_nosleep 2 4 actor_rollout_ref.rollout.free_cache_engine=False ;;
    tp4dp2_nosleep) arm tp4dp2_nosleep 4 2 actor_rollout_ref.rollout.free_cache_engine=False ;;
    tp1dp8_prof) RL_KERNEL_H3_PHASE_TIMES=1 arm tp1dp8_prof 1 8 '+ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_PHASE_TIMES="1"' ;;
    tp2dp4_prof) RL_KERNEL_H3_PHASE_TIMES=1 arm tp2dp4_prof 2 4 '+ray_kwargs.ray_init.runtime_env.env_vars.RL_KERNEL_H3_PHASE_TIMES="1"' ;;
    *) echo "unknown arm $a" >> "$OUT/summary.txt" ;;
  esac
done
g5rows $G5_LAST
for W in "$RLK_W" "$FORK_W"; do echo "after $(basename $W): $(git -C "$W" status --porcelain --untracked-files=no | wc -l)" >> "$OUT/summary.txt"; done
rm -rf "$TMPDIR"
