#!/usr/bin/env bash
# RFC #954 row 04: VIME/Megatron train trace and vLLM rollout trace of the l4 / l8 fixtures, one H100.
# usage: bash run.sh <RLK> <CKPT> <SQSH> <OUT>    (from the batch shell of a one-GPU allocation)
#   RLK   checkout of RL-Kernel at the pinned commit (see README.md)
#   CKPT  directory with the pinned checkpoint files listed in README.md
#   SQSH  the VIME image of row 03 as a squashfs file
#   OUT   empty results directory on a filesystem the container can mount
set -u
RLK=$(readlink -f "$1")
CKPT=$(readlink -f "$2")
SQSH=$(readlink -f "$3")
OUT=$(readlink -f "$4")
mkdir -p "$OUT/S0" "$OUT/S1" "$OUT/S2" "$OUT/S3" "$OUT/logs"
cd "$RLK" || exit 2
export PYTHONPATH="$RLK" PYTHONDONTWRITEBYTECODE=1
W=$(mktemp -d /tmp/rfc954-XXXXXX)   # node-local; holds the materialized fixtures

echo "== S0: environment"
nvidia-smi --query-gpu=index,name,memory.used --format=csv > "$OUT/S0/gpus-before.txt"
git rev-parse HEAD > "$OUT/S0/head.txt"
git status --porcelain > "$OUT/S0/tree-before.txt"
python - > "$OUT/S0/env.txt" 2>&1 <<'PY'
import torch, transformers, safetensors
import transformers.models.qwen3_5
print("torch", torch.__version__, "transformers", transformers.__version__,
      "safetensors", safetensors.__version__)
print("device", torch.cuda.get_device_name(), "capability", torch.cuda.get_device_capability())
PY
echo "env rc=$?"
cat "$OUT/S0/env.txt"

echo "== S1: tests with the real checkpoint"
RLK_QWEN38_CHECKPOINT_DIR="$CKPT" RLK_QWEN38_REQUIRE_REAL=1 \
  python -m pytest tests/models/qwen3_5 -p no:cacheprovider -rfEs -q \
  --junitxml="$OUT/S1/junit.xml" > "$OUT/S1/tests.txt" 2>&1
echo "S1 rc=$?"
tail -3 "$OUT/S1/tests.txt"

echo "== S2: rebuild both fixtures; reference (transformers) trace"
for f in l4 l8; do
  python -m rl_engine.validation.fixtures.qwen3_8_slices materialize \
    --checkpoint-dir "$CKPT" --fixture $f --out-dir "$W/$f" > "$OUT/logs/materialize_$f.json" 2>&1
  echo "materialize_$f rc=$?"
  python -m rl_engine.models.qwen3_8.reference_trace \
    --fixture-dir "$W/$f" --out-dir "$OUT/S2/$f" --tokens 64 > "$OUT/S2/trace_$f.txt" 2>&1
  echo "trace_$f rc=$?"
  tail -2 "$OUT/S2/trace_$f.txt"
  python -m rl_engine.models.qwen3_8.operator_sites --num-layers ${f#l} \
    "$OUT/S2/$f/train.json" "$OUT/S2/$f/rollout.json" --mode strict > "$OUT/logs/strict_reference_$f.txt" 2>&1
  echo "strict_reference_$f rc=$? (1 is expected)"
done

echo "== S3: engine traces inside the VIME image"
cat > "$OUT/logs/engine.sh" <<'IN'
export HOME=/tmp/rfc954-home HF_HUB_OFFLINE=1 VLLM_ALLOW_INSECURE_SERIALIZATION=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/rlk:/root/vime:/root/Megatron-LM
mkdir -p $HOME; cd /tmp
python3 -c "import torch,vllm,transformer_engine as te,fla,transformers,flashinfer;print('torch',torch.__version__,'vllm',vllm.__version__,'te',te.__version__,'fla',fla.__version__,'transformers',transformers.__version__,'flashinfer',flashinfer.__version__)" 2>/out/logs/versions.err | tail -1 > /out/S3/versions.txt
for f in l4 l8; do
  python3 -m rl_engine.models.qwen3_8.megatron_trace --fixture-dir /w/$f --out-dir /out/S3/$f > /out/logs/meg_$f.log 2>&1
  echo "meg_$f rc=$?"
  grep -E "^grad_norm|^records|^absent|^  (train/|unexpected)" /out/logs/meg_$f.log | tee /out/S3/meg_$f.txt
  python3 -m rl_engine.models.qwen3_8.vllm_trace --fixture-dir /w/$f --work-dir /w/vllm-$f --out-dir /out/S3/$f > /out/logs/vllm_$f.log 2>&1
  echo "vllm_$f rc=$?"
  grep -E "^records|^absent|^  (rollout/|unexpected)" /out/logs/vllm_$f.log | tee /out/S3/vllm_$f.txt
  grep -hoE "Using [A-Za-z0-9_]+ (GDN prefill kernel|attention backend).*" /out/logs/vllm_$f.log | sort -u > /out/S3/vllm_backends_$f.txt
  cat /out/S3/vllm_backends_$f.txt
done
IN
srun --overlap -n1 --gres=gpu:1 --container-image="$SQSH" \
  --container-mounts="$RLK:/rlk:ro,$W:/w,$OUT:/out" --container-workdir=/tmp --no-container-mount-home \
  bash /out/logs/engine.sh
echo "S3 container rc=$?"
cat "$OUT/S3/versions.txt"
for f in l4 l8; do
  python -m rl_engine.models.qwen3_8.operator_sites --num-layers ${f#l} \
    "$OUT/S3/$f/train.json" "$OUT/S3/$f/rollout.json" --mode strict > "$OUT/logs/strict_engine_$f.txt" 2>&1
  echo "strict_engine_$f rc=$? (1 is expected)"
  grep -m1 -A3 "OperatorTraceError:" "$OUT/logs/strict_engine_$f.txt" | tee "$OUT/S3/strict_$f.txt"
done
rm -rf "$W"

git status --porcelain > "$OUT/S0/tree-after.txt"
echo "== done"
