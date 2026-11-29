#!/bin/bash
# V2, inside the container, one GPU. Same commands as the B200 round; OUT gets one log per item.
set -x; OUT=$1
export PYTHONNOUSERSITE=1 HOME=/tmp/home PYTHONDONTWRITEBYTECODE=1; mkdir -p $HOME
export XDG_CACHE_HOME=$W/jitcache VLLM_CACHE_ROOT=$W/jitcache/vllm TILELANG_CACHE_DIR=$W/jitcache/tilelang TRITON_CACHE_DIR=/tmp/triton-cache
rm -f $OUT/V2-verdict.txt
# the GPU must be free: another process on it makes the smokes OOM and the result meaningless
python3 -c "import torch;f,t=torch.cuda.mem_get_info();u=(t-f)/2**30;print(f'gpu_used_gib={u:.2f} gpu_total_gib={t/2**30:.1f}');exit(u>2)" > $OUT/gpu-free.txt 2>&1 || { cat $OUT/gpu-free.txt; echo "FAIL gpu_not_free $(cat $OUT/gpu-free.txt)" > $OUT/V2-verdict.txt; exit 3; }
# a. preflight (capability, cuDNN DSA, DeepGEMM scale format, FP8 grid) and the grad-norm kernel check
PYTHONPATH=$W/src/vime-fix-run:$W/src/Megatron-run:$H/probe V4_ALLOW_NUMPY2=1 python3 $H/preflight.py $W/ckpt/v4-4l > $OUT/preflight.json 2> $OUT/preflight.err; tail -3 $OUT/preflight.err
python3 $H/l2test.py > $OUT/l2test.log 2>&1
# b. the PR's own checks, on the clean PR head and clean Megatron
( cd $W/src/vime; export PYTHONPATH=$W/src/vime:$W/src/Megatron-LM DSV4_CHECKPOINT=$W/ckpt/v4-4l
  python3 -m pytest -q -p no:cacheprovider tests/test_deepseek_v4_weights.py tests/test_hf_to_megatron.py tests/test_deepseek_v4_native_mapping.py tests/test_deepseek_v4_routing_replay.py tests/test_stateless_adam.py tests/test_megatron_argument_validation.py tests/test_vllm_weight_checker.py -rs > $OUT/pr-pytest.log 2>&1; echo rc=$? >> $OUT/pr-pytest.log
  # --num-layers 4 builds the whole 4-layer slice (27.4B params) in BF16 on one card without EP: weights + grads
  # alone are >= 102 GiB, so on cards below 110 GiB (H100 94 GB) it is recorded as skipped, not run
  TOT=$(grep -o 'gpu_total_gib=[0-9.]*' $OUT/gpu-free.txt | cut -d= -f2)
  for a in "--layer-index 2" "--layer-index 3" "--num-layers 4"; do
    if [ "$a" = "--num-layers 4" ] && awk -v t="$TOT" 'BEGIN{exit !(t<110)}'; then
      echo "SKIPPED: card has ${TOT} GiB; BF16 weights+grads of the 4-layer slice need >= 102 GiB on one card" > "$OUT/smoke${a// /_}.log"; echo rc=skip_card_too_small >> "$OUT/smoke${a// /_}.log"; continue; fi
    python3 tools/dsv4_checkpoint_layer_smoke.py $DSV4_CHECKPOINT $a > "$OUT/smoke${a// /_}.log" 2>&1; echo rc=$? >> "$OUT/smoke${a// /_}.log"; done
  python3 tools/dsv4_rollout_smoke.py $DSV4_CHECKPOINT --tensor-parallel-size 1 --return-routed-experts > $OUT/rollout_smoke.log 2>&1; echo rc=$? >> $OUT/rollout_smoke.log
  python3 tools/dsv4_runtime_checks.py $DSV4_CHECKPOINT > $OUT/runtime_checks.log 2>&1; echo rc=$? >> $OUT/runtime_checks.log
  git status --porcelain --untracked-files=no > $OUT/pr-tree-status.txt )
# c. unit tests on the fix branch (+ 0002) with patched Megatron
( cd $W/src/vime-fix-run; export PYTHONPATH=$W/src/vime-fix-run:$W/src/Megatron-run V4_ALLOW_NUMPY2=1
  # the same 4-layer smoke with the fix branch's tool: gradients are checked and freed one by one (~60 GiB peak)
  python3 tools/dsv4_checkpoint_layer_smoke.py $W/ckpt/v4-4l --num-layers 4 > $OUT/smoke-fix--num-layers_4.log 2>&1; echo rc=$? >> $OUT/smoke-fix--num-layers_4.log
  python3 -m pytest -q -p no:cacheprovider tests/test_vllm_cli_args_compat.py tests/test_optimizer_grad_norm_guards.py tests/test_deepseek_v4_weights.py tests/test_hf_to_megatron.py tests/test_deepseek_v4_routing_replay.py tests/test_stateless_adam.py tests/test_megatron_argument_validation.py tests/test_vllm_weight_checker.py -rs > $OUT/fix-pytest.log 2>&1; echo rc=$? >> $OUT/fix-pytest.log )
python3 -m pip list --format=freeze > $OUT/pip-list.txt 2>/dev/null
# verdict: every item with an rc= line must be rc=0 and the PR tree clean. preflight, l2test and the
# cuDNN DSA probe are recorded, not judged here (README V2). Exit 1 if any item failed.
v=0; for f in pr-pytest smoke--layer-index_2 smoke--layer-index_3 smoke--num-layers_4 rollout_smoke runtime_checks smoke-fix--num-layers_4 fix-pytest; do
  r=$(grep -h '^rc=' $OUT/$f.log 2>/dev/null | tail -1); echo "$f ${r:-rc=missing}" >> $OUT/V2-verdict.txt; case "$r" in rc=0|rc=skip_card_too_small) ;; *) v=1;; esac; done
[ -s $OUT/pr-tree-status.txt ] && { echo "pr-tree-status not_empty" >> $OUT/V2-verdict.txt; v=1; }
[ $v = 0 ] && echo "PASS" >> $OUT/V2-verdict.txt || echo "FAIL" >> $OUT/V2-verdict.txt
for f in $OUT/*.log; do echo "== $(basename $f)"; tail -3 $f; done
cat $OUT/V2-verdict.txt; exit $v
