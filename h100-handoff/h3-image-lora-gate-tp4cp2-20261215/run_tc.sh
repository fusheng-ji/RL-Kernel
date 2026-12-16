#!/bin/bash
# TC: #882's TP4 x CP2 ring (8 ranks) on two nodes of 4 GPUs, against the H100 canonical digests of LG.
# This is the batch script of one 2 x 4 job; it runs on the job's first node. See README.md.
#   sbatch --nodes=2 --ntasks-per-node=4 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 <site options> \
#     --export=ALL,WLG=<WLG>,HANDOFF=<HANDOFF>,OUT=<OUT>,E1=<E1>,V=<V>,IMG=<IMG>,CKPT=<CKPT> run_tc.sh
# Optional: CANONICAL (another canonical.json; default LG's), NO_FALLBACK=1 (skip step f), TAG (default TC).
set -u
: "${WLG:?}" "${HANDOFF:?}" "${OUT:?}" "${E1:?}" "${V:?}" "${IMG:?}" "${CKPT:?}"
HEAD_SHA=a1ca4b230f482e2ab349f6b8f05e6583a09502bb
HEAD_TREE=02fe0bfd5625ce702a514d8b5910a9a1400158ff
LG_CANONICAL_SHA256=29a48f05579bc55042ef05204c6d9899c89fcb8a069c92a80aecf2d695e48284
THIS=$HANDOFF/h100-handoff/h3-image-lora-gate-tp4cp2-20261215
LG=$HANDOFF/results/LG
O=$OUT/${TAG:-TC}
mkdir -p "$O"
rm -f "$O/exits.txt"  # a requeued job starts its record again
exec > >(tee -a "$O/job.txt") 2>&1
note () { echo "$1" >> "$O/exits.txt"; }
STEPS="t2i_upscaled:0,1,2,3,4,5;edit_two_refs:0,5"
RUN=tools/validation/models/h3_image_lora_gate.py

echo "nodes=${SLURM_JOB_NUM_NODES:-?} tasks=${SLURM_NTASKS:-?} cpus_on_node=${SLURM_CPUS_ON_NODE:-?}"
echo "NCCL / Gloo variables set: $(env | grep -o -E '^(NCCL|GLOO)_[A-Z_]+=[^ ]*' | tr '\n' ' ')"
[ "${SLURM_JOB_NUM_NODES:-0}" = 2 ] && [ "${SLURM_NTASKS:-0}" = 8 ] || { echo "needs 2 nodes x 4 tasks"; exit 95; }

# a launcher may leave its own CPU / memory limits in the environment; srun would apply them to each step
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SLURM_CPUS_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
unset PYTORCH_CUDA_ALLOC_CONF
CPT=$(( ${SLURM_CPUS_ON_NODE:-64} / 4 ))
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=$WLG
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers \
  RL_KERNEL_H3_IMAGE_TEXT_ENCODER_ROOT=$CKPT
step1 () { srun --nodes=2 --ntasks-per-node=1 --cpus-per-task=1 --kill-on-bad-exit=0 "$@" < /dev/null; }

# a. hardware, checkout, build ------------------------------------------------------------------------------
step1 bash -c 'echo "== node $SLURM_NODEID"; nvidia-smi' > "$O/nvidia-smi.txt" 2>&1
step1 bash -c 'echo "$SLURM_NODEID $(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l) $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"' \
  | sort > "$O/gpus.txt" 2>&1
echo "gpus per node / busy processes:"; cat "$O/gpus.txt"
awk '$2 != 4 || $3 != 0 {bad=1} END {exit bad}' "$O/gpus.txt" || { echo "not 2 x 4 idle GPUs"; exit 96; }

cd "$WLG" || exit 97
git status --porcelain --untracked-files=no > "$O/status-before.txt"
{ echo "head $(git rev-parse HEAD)"; echo "tree $(git rev-parse 'HEAD^{tree}')"; } > "$O/checkout.txt"
[ "$(git rev-parse HEAD)" = $HEAD_SHA ] && [ "$(git rev-parse 'HEAD^{tree}')" = $HEAD_TREE ] && [ ! -s "$O/status-before.txt" ] \
  || { echo "WLG is not a clean checkout of $HEAD_SHA"; exit 97; }
PATH="$E1/bin:$PATH" CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 "$E1/bin/python" setup.py build_ext --inplace > "$O/build.log" 2>&1
rc=$?; echo "build exit=$rc" >> "$O/build.log"; note "build exit=$rc"
[ $rc = 0 ] || exit 98
# the extension as each node imports it from the shared checkout
export WLG V
step1 bash -c 'cd "$WLG" && echo "$SLURM_NODEID $("$V"/bin/python -c "import os, rl_engine._C as c, rl_engine._H3_C as h, triton; p=os.path.realpath; print(p(c.__file__).startswith(p(os.environ[\"WLG\"])), h.h3_attention_build_info()[\"profile\"], triton.__version__)")"' \
  | sort > "$O/ext.txt" 2>&1
cat "$O/ext.txt"

# b. rank layout of the grid launch: rank r on node r // 4, local GPU r % 4, all 4 GPUs visible ---------------
SRUN8=(srun --nodes=2 --ntasks-per-node=4 --distribution=block --cpus-per-task=$CPT --kill-on-bad-exit=1)
"${SRUN8[@]}" bash -c 'echo "$SLURM_PROCID $SLURM_NODEID $SLURM_LOCALID ${CUDA_VISIBLE_DEVICES:-unset}"' < /dev/null \
  | sort -n > "$O/layout.txt" 2>&1
cat "$O/layout.txt"
awk '{ if ($2 != int($1 / 4) || $3 != $1 % 4 || $4 != "0,1,2,3") bad = 1; n++ } END { exit (bad || n != 8) }' "$O/layout.txt" \
  || { echo "rank layout is not block 4 + 4 with all GPUs visible: TP4 would leave its node"; exit 99; }

# c. canonical digests (LG's H100 one-GPU run unless CANONICAL is given) --------------------------------------
cp "${CANONICAL:-$LG/canonical/canonical.json}" "$O/canonical-used.json"
sha256sum "$O/canonical-used.json" | awk '{print $1}' > "$O/canonical-used.sha256"
if [ -z "${CANONICAL:-}" ] && [ "$(cat "$O/canonical-used.sha256")" != $LG_CANONICAL_SHA256 ]; then
  echo "LG canonical.json does not have the expected sha256"; exit 99
fi

# d. capture the two requests' step inputs on node 0, GPU 0 (as LG) --------------------------------------------
CUDA_VISIBLE_DEVICES=0 "$V/bin/python" tools/validation/models/h3_image_step.py capture --root "$IMG" --text-encoder-root "$CKPT" \
  --fixtures t2i_upscaled,edit_two_refs --out "$O/inputs" > "$O/capture.log" 2>&1
rc=$?; note "capture exit=$rc"; [ $rc = 0 ] || exit 98
for f in t2i_upscaled edit_two_refs; do
  if cmp -s "$O/inputs/$f.inputs.json" "$LG/inputs/$f.inputs.json"; then echo "$f same as LG"; else echo "$f DIFFERS from LG"; fi
done > "$O/inputs-vs-lg.txt"
cat "$O/inputs-vs-lg.txt"

# e. TP4 x CP2 ring on 2 x 4 GPUs: TP4 inside each node (CUDA IPC), the CP2 ring across the nodes --------------
MASTER_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export MASTER_ADDR=$(getent ahostsv4 "$MASTER_HOST" | awk 'NR==1{print $1}')
tc () {  # tc <canonical.json> <run name> <port>
  MASTER_PORT=$3 timeout --signal=TERM 5400 "${SRUN8[@]}" /usr/bin/env -u RANK -u WORLD_SIZE -u LOCAL_RANK MASTER_PORT=$3 \
    "$V/bin/python" $RUN --root "$IMG" --inputs "$O/inputs" --steps "$STEPS" --tp 4 --cp 2 --cp-mode ring --local-size 4 \
    --canonical "$1" --out "$O/$2" < /dev/null > "$O/$2.log" 2>&1
  local rc=$?; note "$2 exit=$rc"; return $rc
}
tc "$O/canonical-used.json" tp4-cp2-ring $((20000 + ${SLURM_JOB_ID:-0} % 20000))
tc_rc=$?

# f. only if e ran to the end and differs (summary written, not ok): a fresh one-GPU canonical run from this
#    job's inputs, then TC again against it. Tells a grid difference (f fails too) from inputs or environment
#    that differ from LG (f passes). A bring-up failure, a hang or an out of memory does not start f.
if [ $tc_rc != 0 ] && [ -s "$O/tp4-cp2-ring/summary.json" ] && [ "${NO_FALLBACK:-0}" != 1 ]; then
  CUDA_VISIBLE_DEVICES=0 "$V/bin/python" -m torch.distributed.run --standalone --nproc_per_node=1 --master_port=29950 \
    $RUN --root "$IMG" --inputs "$O/inputs" --steps "$STEPS" --tp 1 --cp 1 --local-size 4 --out "$O/canonical-fresh" \
    < /dev/null > "$O/canonical-fresh.log" 2>&1
  rc=$?; note "canonical-fresh exit=$rc"
  [ $rc = 0 ] && tc "$O/canonical-fresh/canonical.json" tp4-cp2-ring-fresh $((20001 + ${SLURM_JOB_ID:-0} % 20000))
fi

git status --porcelain --untracked-files=no > "$O/status-after.txt"
"$V/bin/python" "$THIS/check_tc.py" "$O" "$LG" "$THIS/reference" > "$O/check.txt" 2>&1
echo "check exit=$?" >> "$O/check.txt"
cat "$O/exits.txt" "$O/check.txt"
exit $tc_rc
