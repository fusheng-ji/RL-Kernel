#!/bin/bash
# RFC #642 Task 46 H100 round 3: the four adapter commits made after round 2 (tree C = d94c10077).
# Runs inside the miles image (torch 2.14.1+cu130). Required environment (see README, round 3):
# C (worktree at d94c10077), SGL (sglang checkout at 297e54fd), FIX (round 1's 4-layer slice),
# OUT (a new results dir). Uses the first two GPUs this job was given.
set -x
ATTN=${ATTN:-triton}
EA=(--engine-arg "attention_backend=\"$ATTN\"")
T=tools/validation/models/qwen3_5_moe_sglang_rollout.py
HERE=$(dirname "$(readlink -f "$0")")
REF=$HERE/../reference
OVERLAY=$SGL/python
IMAGE_SGLANG=${IMAGE_SGLANG:-/sgl-workspace/sglang/python/sglang}
export TRITON_CACHE_DIR=$OUT/tmpwork/triton-cache HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
unset WANDB_API_KEY HF_TOKEN
mkdir -p $OUT/S0 $OUT/S1 $OUT/S2 $OUT/S3 $OUT/tmpwork
VIS=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
IFS=, read -r -a GPUS <<< "$VIS"
GIT="git -c safe.directory=*"   # the container user differs from the worktree owner; read-only use

# S0: environment, GPUs idle.
{ echo "visible: $VIS"; nvidia-smi; nvidia-smi topo -m; nproc
  python -c "import torch, triton; print('torch', torch.__version__, torch.version.cuda, 'triton', triton.__version__, torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
  pip list 2>/dev/null | grep -iE '^(torch|triton|sglang|sglang-kernel|sgl-kernel|flashinfer-python|transformers|safetensors) '
  $GIT -C $C log -1 --format='C %H'; $GIT -C $SGL log -1 --format='SGL %H'
  echo "status C: [$($GIT -C $C status --porcelain --untracked-files=no)]"
} > $OUT/S0/env.txt 2>&1
BUSY=$(nvidia-smi -i "$VIS" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024' | wc -l)
if [ "$BUSY" != 0 ]; then echo "S0: a visible GPU already uses more than 1 GiB; stop" | tee -a $OUT/S0/env.txt; exit 96; fi
if [ ${#GPUS[@]} -lt 2 ]; then echo "S0: round 3 needs 2 GPUs (TP2), got: $VIS" | tee -a $OUT/S0/env.txt; exit 95; fi

use() { cd $1; export PYTHONPATH=$OVERLAY:$1; }

# S1: the fixture entry point (7fe53d3af) on round 1's slice, weights hashed against fixture.json.
use $C
python -c "import json, sys; from pathlib import Path; from tools.validation.models import qwen3_5_moe_fixture as f; print(json.dumps(f.load(Path(sys.argv[1]), verify_weights=True), indent=1))" \
    $FIX > $OUT/S1/fixture-load.json 2> $OUT/S1/fixture-load.stderr.log
echo "fixture load rc=$?"

# S2: the C++20 build fix (f8de475a0). rl_engine._C is built from an UNPATCHED export of C (round
# 1/2 patched -std=c++17 by hand; this round must not). The .so is copied into C as an untracked,
# git-ignored file, so the worktree does not change. No pip install.
rm -rf $OUT/tmpwork/build-c && mkdir -p $OUT/tmpwork/build-c
$GIT -C $C archive HEAD | tar -x -C $OUT/tmpwork/build-c
rm -f $C/rl_engine/_C*.so
cd $OUT/tmpwork/build-c && PATH=/opt/sglang/bin:/usr/local/cuda/bin:$PATH MAX_JOBS=16 \
    CUDA_VISIBLE_DEVICES=${GPUS[0]} python setup.py build_ext --inplace > $OUT/S2/build.log 2>&1
echo "build rc=$?" | tee $OUT/S2/build-rc.txt; tail -3 $OUT/S2/build.log
{ echo "host -std=c++20 lines: $(grep -c -- '-std=c++20' $OUT/S2/build.log)"
  echo "host -std=c++17 lines: $(grep -c -- '-std=c++17' $OUT/S2/build.log)"; } > $OUT/S2/std-flags.txt
cp $OUT/tmpwork/build-c/rl_engine/_C*.so $C/rl_engine/
sha256sum $C/rl_engine/_C*.so | awk '{print $1}' > $OUT/S2/so.sha256
use $C; python -c "import rl_engine.backends.extension as e; print('_C available', e._EXT_AVAILABLE)" > $OUT/S2/c_check.txt 2>&1
use $C; CUDA_VISIBLE_DEVICES=${GPUS[0]},${GPUS[1]} python -m pytest -v -rfs -p no:cacheprovider \
    tests/integrations/engines/rollout/sglang tests/validation/models/test_qwen3_5_moe_fixture.py tests/build \
    > $OUT/S2/tests-C.txt 2>&1
echo "tests rc=$?"; tail -1 $OUT/S2/tests-C.txt

# S3a: the SGLang pin and check-sglang (01019a6aa, d94c10077). stdout and stderr are kept apart:
# stdout must parse as JSON on its own. The overlay must match the pin (rc 0); the image's own
# SGLang must not (rc 1). A failing overlay check stops the round (rc 97) before any engine starts.
use $C
python $T check-sglang --root $OVERLAY/sglang > $OUT/S3/check-overlay.json 2> $OUT/S3/check-overlay.stderr.log
echo "rc=$?" > $OUT/S3/check-overlay.rc.txt
python $T check-sglang --root $IMAGE_SGLANG > $OUT/S3/check-image.json 2> $OUT/S3/check-image.stderr.log
echo "rc=$?" > $OUT/S3/check-image.rc.txt
cat $OUT/S3/check-overlay.rc.txt $OUT/S3/check-image.rc.txt
if [ "$(cat $OUT/S3/check-overlay.rc.txt)" != "rc=0" ]; then
  echo "S3: check-sglang does not accept the <SGL> overlay; no engine run started (S3/check-overlay.*)"; exit 97
fi

# S3b: one TP1 and one TP2 partial run (RoPE bound, capture on), as round 2's tp1-partial/tp2-partial.
R=$OUT/tmpwork/runs; mkdir -p $R
use $C
export CUDA_VISIBLE_DEVICES=${GPUS[0]}
python $T run --model $FIX --out $R/tp1-partial "${EA[@]}" --mode partial --tp 1 --shadow --verify-fixture-weights; echo "rc partial tp1=$?"
export CUDA_VISIBLE_DEVICES=${GPUS[0]},${GPUS[1]}
python $T run --model $FIX --out $R/tp2-partial "${EA[@]}" --mode partial --tp 2 --shadow; echo "rc partial tp2=$?"
python $HERE/summarize.py $R $OUT/S3/summary.json
for d in $R/*/; do n=$(basename $d); [ -f $d/run.json ] || echo "$n: no run.json" >> $OUT/S3/missing.txt; done

# Verdict: every must-hold of the README (round 3) against round 2's H100 summary.
python $HERE/compare_r3.py --out $OUT --reference ${R3_REFERENCE:-$REF/h100-r2-summary.json} --forwards ${FORWARDS:-48} \
    > $OUT/S3/verdict.json; echo "verdict rc=$?"; cat $OUT/S3/verdict.json | head -60
$GIT -C $C status --porcelain --untracked-files=no > $OUT/S0/status-after-C.txt
