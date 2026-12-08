#!/bin/bash
# RFC #924 item 39 H100 handoff: one stage inside the Miles Kimi-K3.1 image.
#
#   W=<W> WORK=<WORK> TAG=<tag> [GPUS=<idx,...>] bash <W>/h100-handoff/k31-39-miles-megatron-20261208/scripts/stage.sh g1|g2
#
# g1: 1 GPU.  _C build for the visible GPU, 58 unit tests, logprob-path probe, 17 fixture arms
#     (4 layers: 64 experts, 4096 tokens; 13 layers: 16 experts, 1024 tokens; policy and score_centering loss), comparisons, gates.
# g2: 4 GPUs. strict score-centering logp at TP2 and TP4 vs TP1 and vs Miles (torchrun, one node).
#
# Exit codes: 0 stage ran (the verdict is in summary.txt), 3 identity check failed, 4 run dir exists,
# 96 GPUs not idle or not the requested count (not a result: rerun with a new TAG).
set -u
STAGE=${1:?g1 or g2}
: "${W:?}" "${WORK:?}" "${TAG:?}"
THIS=$W/h100-handoff/k31-39-miles-megatron-20261208
MILES=$WORK/src/miles-e48b551
RUN=$WORK/runs/k31-39-$STAGE-$TAG
case $STAGE in g1) NGPU=1 ;; g2) NGPU=4 ;; *) echo "unknown stage $STAGE"; exit 2 ;; esac
[ -e "$RUN" ] && { echo "$RUN exists: use a new TAG"; exit 4; }
mkdir -p "$RUN/tmp"
exec > >(tee "$RUN/stage.log") 2>&1
# private values, used only by collect.py to refuse residue; never collected
{ hostname; hostname -s; echo "${SLURM_JOB_USER:-}" "${USER:-}" "${LOGNAME:-}"; echo "${SLURM_JOB_ID:-}" "${SLURM_JOBID:-}"; echo "${SLURMD_NODENAME:-}" "${SLURM_NODELIST:-}"; } > "$RUN/.private"

if [ -n "${GPUS:-}" ]; then export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPUS; fi
# compile caches on node-local /tmp, unique to this run: a shared-FS Triton/Inductor cache races when ranks
# compile at the same time (FileNotFoundError on .llir/.cubin, "CUDA driver error: file not found")
CACHE=$(mktemp -d "${K31_39_LOCAL_TMP:-/tmp}/k31-39-$STAGE-$TAG-XXXXXX") || { echo "no node-local cache dir"; exit 2; }
trap 'rm -rf "$CACHE"' EXIT
export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor XDG_CACHE_HOME=$CACHE/xdg
export TMPDIR=$RUN/tmp HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
unset WANDB_API_KEY HF_TOKEN

python3 "$THIS/scripts/preflight.py" --w "$W" --miles "$MILES" --ngpu $NGPU \
  --expected "$THIS/reference/expected_identity.json" --out "$RUN/identity.json"
rc=$?
[ $rc = 0 ] || { echo "preflight rc=$rc"; exit $rc; }

cd "$W"
if [ $STAGE = g1 ]; then
  # 13-layer arms at 16 experts and 768+256 packed tokens: B200 peak 71 GiB reserved (the gate script's
  # defaults, 32 experts and 3072+1024 tokens, peak near 155 GiB and do not fit in 80 GB)
  export EXPERTS13=${EXPERTS13:-16} SEQLENS13=${SEQLENS13:-768,256}
  echo "sizes: 4 layers ${EXPERTS4:-64} experts 3072,1024 tokens; 13 layers $EXPERTS13 experts $SEQLENS13 tokens"
  MILES_SRC=$MILES OUT=$RUN/gates bash scripts/run_kimi_k31_miles_megatron_gates.sh | tee "$RUN/gates.txt"
else
  export PYTHONPATH=$MILES:$W:/root/Megatron-LM
  if ! python3 -c "from rl_engine.backends.extension import _C; import sys; sys.exit(not _C.__file__.startswith('$W/'))" 2>/dev/null; then
    MAX_JOBS=${MAX_JOBS:-32} python3 setup.py build_ext --inplace > "$RUN/build.log" 2>&1 || { echo "build failed"; }
  fi
  python3 -c "from rl_engine.backends.extension import _C; print(_C.__file__)" | tee "$RUN/rl_engine_C.txt"
  for tp in 2 4; do
    torchrun --standalone --nproc-per-node $tp -m rl_engine.validation.kimi_k31.score_centering_tp_check \
      > "$RUN/tp$tp.json" 2> "$RUN/tp$tp.log"
    echo "tp$tp rc=$?"
  done
fi
PYTHONPATH=$W python3 "$THIS/scripts/check.py" $STAGE "$RUN" --reference "$THIS/reference/b200-reference.json"
git -c safe.directory="$W" -C "$W" status --porcelain --untracked-files=no | head -5 > "$RUN/tree_after.txt"
[ -s "$RUN/tree_after.txt" ] && echo "WARNING: tracked files changed during the run (tree_after.txt)"
echo "stage $STAGE done: $RUN"
