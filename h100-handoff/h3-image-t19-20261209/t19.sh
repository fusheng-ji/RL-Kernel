#!/bin/bash
# T19: RFC #738 ws2_image_arbitrary_geometry (#880) at its head 3583b8dd1 on 2 x 4 H100 (one allocation).
# The row's own runner (h3_image_pdd_cp.py) on the three fixtures, on the grids B200 ran (CP 3/5/6/7 ring,
# TP2 x CP3 ring), on TP8 across the two nodes (hierarchical TP collective), and on the three grids the
# geometry plan refuses. Every accepted grid must equal its own one-GPU canonical Grid(1, 1) bit for bit.
# Run from the first node of the allocation (the batch step), with the worktree on a file system both
# nodes see:
#   bash t19.sh                       # all stages
#   STAGES="grids collect" bash t19.sh   # resume (grids already in grids.txt with exit=0 are skipped)
#
#   build    node 1        _C and _H3_C in <W19> with <E1> (targets the visible GPU: build on an H100 node)
#   test     node 1, 4 GPU the geometry and parallel tests (B200 at 3583b8dd1, 4 GPUs: 35 passed, 4 skipped)
#   capture  node 1, GPU 0 the six step inputs of t2i_example, edit_example, edit_three_refs
#   grids    srun steps    one runner per grid, ranks 0-3 on node 1, ranks 4-7 on node 2
#   collect  CPU           collect.py: every grid's checks, refusal codes and canonical records
set -u
: "${W19:?worktree at 3583b8dd1}" "${OUT:?results folder, e.g. <OUT>/T19}" "${THIS_DIR:?this handoff folder}"
: "${IMG:?MiniMax-H3-Image download}" "${CKPT:?MiniMax-H3 checkpoint (text encoder)}"
: "${E1:?torch 2.13 env (build)}" "${V:?Diffusers 875373ac venv}" "${CUDA13:?CUDA 13.0 toolkit}"
STAGES=${STAGES:-"build test capture grids collect"}
FIXTURES=${FIXTURES:-t2i_example,edit_example,edit_three_refs}
GPN=${GPN:-4}           # GPUs per node
NNODES=${NNODES:-2}
# tp:cp:mode[:sp]; accepted grids first (largest first), then TP8 across nodes, then the refused grids
GRIDS=${GRIDS:-"1:7:ring 1:6:ring 1:5:ring 2:3:ring 1:3:ring 8:1:ulysses 1:7:ulysses 2:3:ring:sp 2:2:ring:sp"}
RUNNER=tools/validation/models/h3_image_pdd_cp.py
mkdir -p $OUT/grids
unset PYTORCH_CUDA_ALLOC_CONF   # never expandable segments: the TP collective shares its buffer by CUDA IPC
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 MAX_JOBS=32 CUDA_HOME=$CUDA13
export RL_KERNEL_H3_IMAGE_ROOT=$IMG RL_KERNEL_H3_IMAGE_DIR=$IMG RL_KERNEL_H3_IMAGE_VAE_DIR=$IMG/vae_diffusers
export RL_KERNEL_H3_IMAGE_TEXT_ENCODER_ROOT=$CKPT
export PYTHONPATH=$W19
export NCCL_RUNTIME_CONNECT=0   # cross-node: connect eagerly (the lazy connect hung in the H3 pipeline round)
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
stamp() { echo "$1 $(date +%s)" >> $OUT/phases.txt; }
cd $W19
echo "dirty_before=$(git status --porcelain --untracked-files=no | wc -l) head=$(git rev-parse HEAD) tree=$(git rev-parse 'HEAD^{tree}')" >> $OUT/dirty.txt
nvidia-smi > $OUT/nvidia-smi.txt
free -g > $OUT/host-memory.txt

if has build; then
  stamp build
  CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 $E1/bin/python setup.py build_ext --inplace > $OUT/build.log 2>&1
  echo "build exit=$?" >> $OUT/build.log
  $V/bin/python -c "import os, rl_engine._C as c, rl_engine._H3_C as h, torch, triton; p=os.path.realpath; print('ext', p(c.__file__).startswith(p('$W19')), h.h3_attention_build_info()['profile'], torch.__version__, triton.__version__)" 2>&1 | grep '^ext ' > $OUT/ext.txt
fi

if has test; then
  stamp test
  CUDA_VISIBLE_DEVICES=0,1,2,3 $V/bin/python -m pytest -q -p no:cacheprovider -rs \
    tests/models/minimax_h3_image/test_h3_image_geometry.py tests/models/minimax_h3_image/test_h3_image_parallel.py \
    > $OUT/pytest.txt 2>&1
  echo "pytest exit=$?" >> $OUT/pytest.txt
fi

if has capture; then
  stamp capture
  CUDA_VISIBLE_DEVICES=0 $V/bin/python tools/validation/models/h3_image_step.py capture --root $IMG \
    --text-encoder-root $CKPT --fixtures $FIXTURES --out $OUT/inputs > $OUT/capture.log 2>&1
  echo "capture exit=$?" >> $OUT/capture.log
fi

if has grids; then
  srun -N$NNODES --ntasks-per-node=1 nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader > $OUT/nodes-gpus.txt 2>&1
  # Each grid step takes whole nodes: GPN tasks per node. Ranks 0-3 are on node 1 and ranks 4-7 on node 2, so a
  # TP group (consecutive ranks) stays inside a node unless TP > 4. Tasks past the grid's rank count exit at
  # once. Every rank sees all GPUs of its node (Slurm may bind one GPU per task through CUDA_VISIBLE_DEVICES;
  # the runner picks cuda:LOCAL_RANK and the TP collective opens its peers' buffers by CUDA IPC). Each rank
  # gets a node-local Triton cache: a cache on the shared file system loses files when ranks compile at once.
  cat > $OUT/rank.sh <<'EOF'
#!/bin/bash
[ "$SLURM_PROCID" -ge "$T19_WORLD" ] && exit 0
export RANK=$SLURM_PROCID WORLD_SIZE=$T19_WORLD LOCAL_RANK=$SLURM_LOCALID
# rank 0 runs on the step's first node (block distribution); a one-node step may land on either node of the job
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -1)
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((T19_GPN - 1)))
export TRITON_CACHE_DIR=${TMPDIR:-/tmp}/t19-triton-${SLURM_JOB_ID}-${SLURM_STEP_ID}-${SLURM_PROCID}
mkdir -p $TRITON_CACHE_DIR
"$@"; rc=$?
rm -rf $TRITON_CACHE_DIR
exit $rc
EOF
  chmod +x $OUT/rank.sh
  export T19_GPN=$GPN
  # what each rank's torch sees on a full 2-node step: "rank local_rank CUDA_VISIBLE_DEVICES device_count"
  T19_WORLD=$((NNODES*GPN)) srun -N$NNODES -n$((NNODES*GPN)) --ntasks-per-node=$GPN --gres=gpu:$GPN \
    --distribution=block --gpu-bind=none $OUT/rank.sh $V/bin/python -c \
    "import os, torch; print(os.environ['RANK'], os.environ['LOCAL_RANK'], os.environ['CUDA_VISIBLE_DEVICES'], torch.cuda.device_count())" \
    2>&1 | sort -n > $OUT/tasks-gpus.txt
  port=29900
  for g in $GRIDS; do
    IFS=: read tp cp mode sp <<< "$g"; n=$((tp*cp)); port=$((port+1))
    name=tp$tp-cp$cp-$mode${sp:+-sp}; spflag=${sp:+--sp}
    grep -q "^$name exit=0" $OUT/grids.txt 2>/dev/null && continue
    if [ $n -le $GPN ]; then nodes=1; else nodes=$(( (n + GPN - 1) / GPN )); fi
    stamp "grid-$name"
    MASTER_PORT=$port T19_WORLD=$n srun -N$nodes -n$((nodes*GPN)) --ntasks-per-node=$GPN --gres=gpu:$GPN \
      --distribution=block --gpu-bind=none --kill-on-bad-exit=1 \
      $OUT/rank.sh $V/bin/python $RUNNER --root $IMG --inputs $OUT/inputs --fixtures $FIXTURES \
      --tp $tp --cp $cp --cp-mode $mode $spflag --local-size $GPN --out $OUT/grids/$name > $OUT/grids/$name.log 2>&1
    echo "$name exit=$? ranks=$n nodes=$nodes" >> $OUT/grids.txt
  done
fi

if has collect; then
  stamp collect
  CUDA_VISIBLE_DEVICES= $V/bin/python -I $THIS_DIR/collect.py $OUT $THIS_DIR/reference/b200 > $OUT/collect.log 2>&1
  echo "collect exit=$?" >> $OUT/collect.log
fi
echo "dirty_after=$(git status --porcelain --untracked-files=no | wc -l)" >> $OUT/dirty.txt
stamp end
