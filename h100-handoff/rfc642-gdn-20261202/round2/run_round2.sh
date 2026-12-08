#!/bin/bash
# RFC #642 GDN round 2 (see README "Round 2"). Runs inside the miles image, one GPU.
# Required: W (worktree at 1a48beb2d), SGL (full sglang checkout at 297e54fd), OUT (new results dir).
# Optional: REF (reference round2.json for the reported flag diffs; default: the B200 dry run file
# shipped next to this script).
set -x
HERE=$(dirname "$(readlink -f "$0")")
REF=${REF:-$HERE/reference/b200-round2.json}
mkdir -p "$OUT/R0" "$OUT/R1" "$OUT/R2"
# Node-local Triton cache, one per run (a shared-FS cache can lose files mid-compile).
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/rlk-gdn-r2-triton}
rm -rf "$TRITON_CACHE_DIR"; mkdir -p "$TRITON_CACHE_DIR"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONPATH=$SGL/python:$W
GIT="git -c safe.directory=*"
VIS=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | head -1)}
export CUDA_VISIBLE_DEVICES=${VIS%%,*}

# R0: environment, heads, clean tree, idle GPU.
{ echo "visible: $CUDA_VISIBLE_DEVICES"; nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
  python -c "import torch, triton; print('torch', torch.__version__, torch.version.cuda, 'triton', triton.__version__, torch.cuda.get_device_name(0))"
  pip list 2>/dev/null | grep -iE '^(torch|triton|sglang|sglang-kernel|sgl-kernel|vllm|flash-linear-attention|transformers) '
  $GIT -C "$W" log -1 --format='W %H'; $GIT -C "$SGL" log -1 --format='SGL %H'
  echo "status W: [$($GIT -C "$W" status --porcelain --untracked-files=no)]"
} > "$OUT/R0/env.txt" 2>&1
BUSY=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024' | wc -l)
if [ "$BUSY" != 0 ]; then echo "R0: the GPU already uses more than 1 GiB; stop" | tee -a "$OUT/R0/env.txt"; exit 96; fi

# R1: RL-Kernel tests of the tree in this environment (Triton of the image).
cd "$W"
python -m pytest -q -p no:cacheprovider -rfs tests/ops/linear_attn tests/reference/linear_attn > "$OUT/R1/tests.txt" 2>&1
echo "tests rc=$?" | tee "$OUT/R1/rc.txt"; tail -1 "$OUT/R1/tests.txt"

# R2: survey rows (RL-Kernel vs SGLang 297e54fd), charts, verdict.
python "$HERE/round2_survey.py" "$W" "$OUT/R2/round2.json" > "$OUT/R2/survey.log" 2>&1
echo "survey rc=$?" | tee "$OUT/R2/rc.txt"
python benchmarks/operators/linear_attn/gdn_prior_art.py --plot "$OUT/R2/round2.json" --figdir "$OUT/R2/figs" \
    > "$OUT/R2/plot.log" 2>&1; echo "plot rc=$?" | tee -a "$OUT/R2/rc.txt"
if [ -f "$REF" ]; then python "$HERE/compare_round2.py" "$OUT/R2/round2.json" "$OUT/R2/verdict.json" "$REF"
else python "$HERE/compare_round2.py" "$OUT/R2/round2.json" "$OUT/R2/verdict.json"; fi
echo "verdict rc=$?" | tee -a "$OUT/R2/rc.txt"
(cd "$OUT" && find . -type f \( -name '*.png' -o -name '*.json' \) -print0 | sort -z | xargs -0 sha256sum) > "$OUT/binaries.sha256"
$GIT -C "$W" status --porcelain --untracked-files=no > "$OUT/R0/status-after.txt"
