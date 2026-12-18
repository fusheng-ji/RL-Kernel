#!/bin/bash
# RV: #882 review round on one node of 4 GPUs: the FP64 reference test and the gate tests on SM90, the step
# inputs captured with their SHA-256, and the canonical run of t2i steps 0 and 4 on this GPU's inputs and on
# the B200 inputs shipped here. See README.md.
#   sbatch --nodes=1 --ntasks=1 --gres=gpu:4 --exclusive --mem=0 --time=02:00:00 --no-requeue <site options> \
#     --export=ALL,WRV=<WRV>,HANDOFF=<HANDOFF>,OUT=<OUT>,E1=<E1>,V=<V>,IMG=<IMG>,CKPT=<CKPT> run_rv.sh
# Optional: TAG (default RV).
set -u
: "${WRV:?}" "${HANDOFF:?}" "${OUT:?}" "${E1:?}" "${V:?}" "${IMG:?}" "${CKPT:?}"
HEAD_SHA=de4ce622eb64034aefa96fae255e756944797b7c
HEAD_TREE=5f3af4b8a4ee10354ccb704bec300e31f3640ee6
THIS=$HANDOFF/h100-handoff/h3-image-lora-gate-review-20261218
O=$OUT/${TAG:-RV}
mkdir -p "$O"
rm -f "$O/exits.txt"
exec > >(tee -a "$O/job.txt") 2>&1
note () { echo "$1" >> "$O/exits.txt"; }
RUN=tools/validation/models/h3_image_lora_gate.py
T=tests/models/minimax_h3_image

unset PYTORCH_CUDA_ALLOC_CONF
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=$WRV
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers \
  RL_KERNEL_H3_IMAGE_TEXT_ENCODER_ROOT=$CKPT

# a. hardware, checkout, build ------------------------------------------------------------------------------
nvidia-smi > "$O/nvidia-smi.txt" 2>&1
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
echo "gpus=$gpus busy=$busy" | tee "$O/gpus.txt"
[ "$gpus" = 4 ] && [ "$busy" = 0 ] || { echo "needs 4 idle GPUs"; exit 96; }
cd "$WRV" || exit 97
git status --porcelain --untracked-files=no > "$O/status-before.txt"
{ echo "head $(git rev-parse HEAD)"; echo "tree $(git rev-parse 'HEAD^{tree}')"; } > "$O/checkout.txt"
[ "$(git rev-parse HEAD)" = $HEAD_SHA ] && [ "$(git rev-parse 'HEAD^{tree}')" = $HEAD_TREE ] && [ ! -s "$O/status-before.txt" ] \
  || { echo "WRV is not a clean checkout of $HEAD_SHA"; exit 97; }
PATH="$E1/bin:$PATH" CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 "$E1/bin/python" setup.py build_ext --inplace > "$O/build.log" 2>&1
rc=$?; echo "build exit=$rc" >> "$O/build.log"; note "build exit=$rc"
[ $rc = 0 ] || exit 98
"$V/bin/python" -c "import os, rl_engine._C as c, rl_engine._H3_C as h, triton, torch; p=os.path.realpath; print(p(c.__file__).startswith(p('$WRV')), h.h3_attention_build_info()['profile'], triton.__version__, torch.__version__, torch.cuda.get_device_name())" > "$O/ext.txt" 2>&1
cat "$O/ext.txt"

# b. the FP64 reference test (one GPU) and the gate tests (4 GPUs) -------------------------------------------
CUDA_VISIBLE_DEVICES=0 timeout 1800 "$V/bin/python" -m pytest -q -p no:cacheprovider -rs $T/test_h3_image_grad_reference.py \
  > "$O/pytest-reference.txt" 2>&1
note "pytest-reference exit=$?"
timeout 2700 "$V/bin/python" -m pytest -q -p no:cacheprovider -rs $T/test_h3_image_lora_gate.py > "$O/pytest-gate.txt" 2>&1
note "pytest-gate exit=$?"
tail -3 "$O/pytest-reference.txt" "$O/pytest-gate.txt"

# c. capture both requests' step inputs on GPU 0 and hash every tensor ---------------------------------------
CUDA_VISIBLE_DEVICES=0 "$V/bin/python" tools/validation/models/h3_image_step.py capture --root "$IMG" --text-encoder-root "$CKPT" \
  --fixtures t2i_upscaled,edit_two_refs --out "$O/inputs" > "$O/capture.log" 2>&1
rc=$?; note "capture exit=$rc"
"$V/bin/python" "$THIS/inputs_sha.py" "$O/inputs" "$THIS/reference/b200-inputs-sha256.json" "$O/inputs-sha256.json" \
  > "$O/inputs-vs-b200.txt" 2>&1
cat "$O/inputs-vs-b200.txt"

# d. canonical t2i steps 0 and 4 (one GPU, no controls) on this GPU's inputs and on the B200 inputs -----------
canon () {  # canon <inputs dir> <run name> <port>
  CUDA_VISIBLE_DEVICES=0 timeout 1800 "$V/bin/python" -m torch.distributed.run --standalone --nproc_per_node=1 --master_port=$3 \
    $RUN --root "$IMG" --inputs "$1" --steps "t2i_upscaled:0,4" --tp 1 --cp 1 --local-size 4 --no-controls --out "$O/$2" \
    < /dev/null > "$O/$2.log" 2>&1
  note "$2 exit=$?"
}
[ $rc = 0 ] && canon "$O/inputs" canonical-own-inputs 29961
canon "$THIS/reference/b200-inputs" canonical-b200-inputs 29962

git status --porcelain --untracked-files=no > "$O/status-after.txt"
"$V/bin/python" "$THIS/check_rv.py" "$O" "$HANDOFF/results/LG" "$THIS/reference" > "$O/check.txt" 2>&1
echo "check exit=$?" >> "$O/check.txt"
cat "$O/exits.txt" "$O/check.txt"
