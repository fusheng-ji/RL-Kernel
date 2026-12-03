#!/bin/bash
# RFC #642 Task 46 H100 round. Runs inside the miles image (torch 2.14.1+cu130, SGLang 99f0be56).
# Required environment (see README): A, B (the two worktrees), SGL (sglang checkout at 297e54fd),
# FIX (the 4-layer slice, written by step S1 if missing), CKPT (downloads), OUT (results dir),
# TPS ("1 2", or "1" / "2" for a split run).
set -x
TPS=${TPS:-"1 2"}
# Round 2: pin SGLang's full-attention backend to Triton. B200 resolved it to TritonAttnBackend on its
# own; on SM90 SGLang's default is FA3, which the miles image cannot load (no sgl_kernel.flash_attn).
ATTN=${ATTN:-triton}
EA=(--engine-arg "attention_backend=\"$ATTN\"")
T=tools/validation/models/qwen3_5_moe_sglang_rollout.py
OVERLAY=$SGL/python
export TRITON_CACHE_DIR=$OUT/tmpwork/triton-cache HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
unset WANDB_API_KEY HF_TOKEN
mkdir -p $OUT/S0 $OUT/S1 $OUT/S2 $OUT/S3 $OUT/tmpwork
# The GPUs this job was given (Slurm's CUDA_VISIBLE_DEVICES); TP1 uses the first, TP2 the first two.
VIS=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
IFS=, read -r -a GPUS <<< "$VIS"
GIT="git -c safe.directory=*"   # the container user differs from the worktree owner; read-only use

# S0: environment, GPUs idle, topology.
{ echo "visible: $VIS"; nvidia-smi; nvidia-smi topo -m; nproc
  python -c "import torch, triton; print('torch', torch.__version__, torch.version.cuda, 'triton', triton.__version__, torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
  pip list 2>/dev/null | grep -iE '^(torch|triton|sglang|sglang-kernel|sgl-kernel|flashinfer-python|transformers|safetensors) '
  $GIT -C $A log -1 --format='A %H'; $GIT -C $B log -1 --format='B %H'; $GIT -C $SGL log -1 --format='SGL %H'
  echo "status A: [$($GIT -C $A status --porcelain --untracked-files=no)]"
  echo "status B: [$($GIT -C $B status --porcelain --untracked-files=no)]"
} > $OUT/S0/env.txt 2>&1
BUSY=$(nvidia-smi -i "$VIS" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1024' | wc -l)
if [ "$BUSY" != 0 ]; then echo "S0: a visible GPU already uses more than 1 GiB; stop" | tee -a $OUT/S0/env.txt; exit 96; fi

# S1: the slice (once; deterministic, compare fixture.json with reference/b200-fixture.json).
if [ ! -f $FIX/fixture.json ]; then
  cd $A && PYTHONPATH=$A python $T slice --shards $CKPT --out $FIX \
      --manifest configs/models/qwen3_6_35b_a3b.json --layers 4 > $OUT/S1/slice.log 2>&1
  echo "slice rc=$?"
fi
cp $FIX/fixture.json $OUT/S1/fixture.json

# S2: rl_engine._C for the TP2 capture, built in a throwaway export of tree A with -std=c++20
# (RL-Kernel builds with C++17; torch 2.14.1 needs C++20). The worktrees are not changed: the
# built .so is copied into both as an untracked, git-ignored file.
if ! ls $A/rl_engine/_C*.so > /dev/null 2>&1; then
  rm -rf $OUT/tmpwork/build-c && mkdir -p $OUT/tmpwork/build-c
  $GIT -C $A archive HEAD | tar -x -C $OUT/tmpwork/build-c
  cd $OUT/tmpwork/build-c && sed -i "s/-std=c++17/-std=c++20/g" build_tools/extensions.py
  PATH=/opt/sglang/bin:/usr/local/cuda/bin:$PATH MAX_JOBS=16 CUDA_VISIBLE_DEVICES=${GPUS[0]} \
      python setup.py build_ext --inplace > $OUT/S2/build.log 2>&1
  echo "build rc=$?"; tail -3 $OUT/S2/build.log
  cp $OUT/tmpwork/build-c/rl_engine/_C*.so $A/rl_engine/ && cp $OUT/tmpwork/build-c/rl_engine/_C*.so $B/rl_engine/
fi
sha256sum $A/rl_engine/_C*.so $B/rl_engine/_C*.so | awk '{print $1}' > $OUT/S2/so.sha256
use() { cd $1; export PYTHONPATH=$OVERLAY:$1; }
use $A; python -c "import rl_engine.backends.extension as e; print('_C available', e._EXT_AVAILABLE)" > $OUT/S2/c_check.txt 2>&1

# S2 tests: tree A without the GDN operators, tree B with them.
use $A; CUDA_VISIBLE_DEVICES=$VIS python -m pytest -v -rfs -p no:cacheprovider tests/integrations/engines/rollout/sglang > $OUT/S2/tests-A.txt 2>&1
use $B; CUDA_VISIBLE_DEVICES=${GPUS[0]} python -m pytest -v -rfs -p no:cacheprovider tests/integrations/engines/rollout/sglang > $OUT/S2/tests-B.txt 2>&1

HERE=$(dirname "$(readlink -f "$0")")

# S3 preflight 1: the SGLang Python imports is the <SGL> overlay with the validated source digest
# (the image's pip version string differs and is not used). Stops with rc 97 otherwise.
use $A
python $HERE/preflight_gate.py $SGL > $OUT/S3/preflight-gate.txt 2>&1
GATE=$?; cat $OUT/S3/preflight-gate.txt
if [ $GATE != 0 ]; then echo "S3 preflight: source gate failed (rc $GATE), no engine run started; see S3/preflight-gate.txt"; exit 97; fi

# S3 preflight 2: one engine (TP1, observe, attention backend $ATTN) must start and serve before the
# 19 runs. Stops with rc 98 otherwise; the engine error is in this log just above the message.
export CUDA_VISIBLE_DEVICES=${GPUS[0]}
python $T run --model $FIX --out $OUT/tmpwork/preflight "${EA[@]}" --mode observe --tp 1 --new-tokens 2 > $OUT/S3/preflight-engine.log 2>&1
python - "$OUT/tmpwork/preflight/run.json" > $OUT/S3/preflight-engine.txt 2>&1 <<'PY'
import json, sys
run = json.load(open(sys.argv[1]))
ranks = run.get("ranks") or {}
config = (ranks.get("rank0") or {}).get("engine_config") or {}
print(json.dumps({"engine_started": run["checks"].get("engine_started"),
                  "full_attn_backend_class": config.get("full_attn_backend_class"),
                  "readback_clean": run["checks"].get("readback_clean")}))
sys.exit(0 if run["checks"].get("engine_started") else 1)
PY
PRE=$?; cat $OUT/S3/preflight-engine.txt; tail -40 $OUT/S3/preflight-engine.log
if [ $PRE != 0 ]; then echo "S3 preflight: the engine did not start (see S3/preflight-engine.log); the 19 runs were not started"; exit 98; fi

# S3: the engine runs, exactly the B200 set.
R=$OUT/tmpwork/runs; mkdir -p $R
for TP in $TPS; do
  if [ $TP = 1 ]; then export CUDA_VISIBLE_DEVICES=${GPUS[0]}; else export CUDA_VISIBLE_DEVICES=${GPUS[0]},${GPUS[1]}; fi
  use $A
  python $T run --model $FIX --out $R/tp$TP-observe "${EA[@]}" --mode observe --tp $TP; echo "rc observe tp$TP=$?"
  python $T run --model $FIX --out $R/tp$TP-partial "${EA[@]}" --mode partial --tp $TP --shadow; echo "rc partial tp$TP=$?"
  python $T run --model $FIX --out $R/tp$TP-strict "${EA[@]}" --mode strict --tp $TP --expect-refusal "strict mode needs an RL-Kernel operator" --expect-refusal "gdn_recurrence (Task 23, 24"; echo "rc strict tp$TP=$?"
  SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV=0 python $T run --model $FIX --out $R/tp$TP-observe-splitproj "${EA[@]}" --mode observe --tp $TP; echo "rc observe-splitproj tp$TP=$?"
  python $T run --model $FIX --out $R/tp$TP-observe-nooverlap "${EA[@]}" --mode observe --tp $TP --engine-arg disable_radix_cache=true --engine-arg disable_overlap_schedule=true; echo "rc observe-nooverlap tp$TP=$?"
  python $T run --model $FIX --out $R/tp$TP-observe-noradix "${EA[@]}" --mode observe --tp $TP --engine-arg disable_radix_cache=true; echo "rc observe-noradix tp$TP=$?"
  use $B
  python $T run --model $FIX --out $R/tp$TP-partial-gdn "${EA[@]}" --mode partial --tp $TP --shadow --engine-arg disable_radix_cache=true; echo "rc partial-gdn tp$TP=$?"
  python $T run --model $FIX --out $R/tp$TP-partial-gdn-nooverlap "${EA[@]}" --mode partial --tp $TP --engine-arg disable_radix_cache=true --engine-arg disable_overlap_schedule=true; echo "rc partial-gdn-nooverlap tp$TP=$?"
  python $T run --model $FIX --out $R/tp$TP-strict-gdn "${EA[@]}" --mode strict --tp $TP --engine-arg disable_radix_cache=true --expect-refusal "strict mode needs an RL-Kernel operator" --expect-refusal "projection (Task 12"; echo "rc strict-gdn tp$TP=$?"
done
if [[ " $TPS " == *" 1 "* ]]; then
  # The image's own SGLang (no overlay) must be refused by the source gate.
  export CUDA_VISIBLE_DEVICES=${GPUS[0]}; cd $A; export PYTHONPATH=$A
  python $T run --model $FIX --out $R/tp1-observe-image-sglang "${EA[@]}" --mode observe --tp 1 --expect-refusal "is not a validated revision"; echo "rc image-gate=$?"
fi
python $HERE/summarize.py $R $OUT/S3/summary.json
for d in $R/*/; do n=$(basename $d); [ -f $d/run.json ] || echo "$n: no run.json" >> $OUT/S3/missing.txt; done
$GIT -C $A status --porcelain --untracked-files=no > $OUT/S0/status-after-A.txt
$GIT -C $B status --porcelain --untracked-files=no > $OUT/S0/status-after-B.txt
