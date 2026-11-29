# H100 handoff T12: output gather + PDD head under TP / CP (2026-11-28)

## Why

Two new RFC #738 rows, stacked on #870 (`feat/h3-image-ws1-full`):

- `image_transformer_output_gather` (`feat/h3-image-output-gather`): the PDD head runs on the rows a rank holds, and the image rows are gathered by their sequence-wide positions (references first).
- `ws2_image_pdd_cp` (`feat/h3-image-pdd-cp`): the 50 image blocks on an H3 TP / CP grid with the rows sharded once (`h3_tp.run_tp_block_rows`), then the head on held rows and the gather.

Each grid must equal the same transformer on one GPU (`Grid(1, 1, 0, 0)`) bit for bit: step-0 velocity, every block, the head output, the six step records and the final rows, on the released weights, for T2I (`t2i_upscaled`, 4,383 rows) and edit (`edit_two_refs`, 17,203 rows). On B200 all 12 grids pass (`reference/b200/`). H100 is needed because SM90 binds rows that B200 runs as interim: the head projection (`video_output_projection_fp32`, #646) and the H3 GEMM rows inside the TP block. T12-b also runs TP8 across two nodes, which takes the hierarchical TP collective (B200 ran TP8 inside one node).

Head: `feat/h3-image-pdd-cp` at `c4c53fc20` (on `4cfa3cbfc`, the T10 head, plus `9a5310ea1` lint, `bc115ca8b` output gather, `ed68357e9` PDD CP, and `c4c53fc20`, a tools-only prior-art probe; the B200 grids ran at `ed68357e9`, the same code).

Placeholders and rules are those of `../h3-image-20261123/README.md`: `<REPO>`, `<THIS_DIR>`, `<OUT>`, `<E1>`, `<V>`, `<IMG>`, `<CKPT>`. Detached clean worktree, change no file, report failures as they are, redact, `git commit -s`, no AI attribution.

**Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** (T10 did; T12 must not). The TP collective shares its staging buffer between processes by CUDA IPC, which fails on expandable segments with `cudaErrorInvalidValue` in `deterministic_collective_ipc_meta` (B200 jobs failed every TP grid this way before the flag was removed).

## Hardware and time

One 2 x 4 H100 exclusive allocation. Peak memory per rank on B200 is 62-68 GiB (the full weights are about 62 GiB on every rank), so 80 GB cards are enough.

| Job | Nodes | What | B200 time |
|---|---|---|---|
| T12-a | 1 node, 4 GPUs | build, capture, new tests (4 GPUs), image suite (1 GPU), 7 grids, Diffusers probe | capture not timed; tests 3 min, suite 8 min, grids 2 h 10, probe 40 min |
| T12-b | 2 nodes x 4 GPUs | build on node 2 checkout if separate, 5 grids of 8 ranks | 1 h 15 |

Give T12-a at least 8 hours and T12-b at least 5 hours. T12-b needs the inputs T12-a captures, so run it after T12-a step b (or copy `<OUT>/T12/inputs` to it).

## Code

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-image-pdd-cp
git rev-parse FETCH_HEAD        # must be c4c53fc20ed036ffc66224af707d8db2ed44f90f
git worktree add --detach <W12> FETCH_HEAD
cd <W12>
git rev-parse HEAD^{tree}       # must equal reference/tree.txt
mkdir -p <OUT>/T12
CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 <E1>/bin/python setup.py build_ext --inplace > <OUT>/T12/build.log 2>&1
PYTHONPATH=<W12> <V>/bin/python -c "import os, rl_engine._C as c, rl_engine._H3_C as h, triton; p=os.path.realpath; print(p(c.__file__).startswith(p('<W12>')), h.h3_attention_build_info()['profile'], triton.__version__)" > <OUT>/T12/ext.txt
```

Build on an allocated H100 node, never on a login node (the build targets the visible GPU). **Run every command below from `<W12>`.** If the second node of T12-b does not see `<W12>` on a shared file system, make the same worktree and build there too.

Common environment for both jobs:

```bash
cd <W12>
export RL_KERNEL_H3_IMAGE_ROOT=<IMG> RL_KERNEL_H3_IMAGE_DIR=<IMG> RL_KERNEL_H3_IMAGE_VAE_DIR=<IMG>/vae_diffusers RL_KERNEL_H3_IMAGE_TEXT_ENCODER_ROOT=<CKPT>
unset PYTORCH_CUDA_ALLOC_CONF
export PYTHONPATH=<W12> OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
RUNNER=tools/validation/models/h3_image_pdd_cp.py
```

## T12-a (one node, 4 GPUs)

```bash
O=<OUT>/T12/a; mkdir -p $O
nvidia-smi > $O/nvidia-smi.txt
# a. the two new test files on 4 GPUs, then the image suite on one
<V>/bin/python -m pytest -q -p no:cacheprovider -rs tests/models/minimax_h3_image/test_h3_image_output_gather.py tests/models/minimax_h3_image/test_h3_image_parallel.py > $O/pytest-new.txt 2>&1
CUDA_VISIBLE_DEVICES=0 <V>/bin/python -m pytest -q -p no:cacheprovider -rs --durations=15 tests/models/minimax_h3_image > $O/pytest-suite.txt 2>&1
# b. step inputs of the released pipeline (the T10-a capture command)
CUDA_VISIBLE_DEVICES=0 <V>/bin/python tools/validation/models/h3_image_step.py capture --root <IMG> --text-encoder-root <CKPT> --out <OUT>/T12/inputs > $O/capture.log 2>&1; echo "exit=$?" >> $O/capture.log
# c. the grids, tp:cp:mode; tp2-cp1-ring also reports the distance to the WS1 strict loop (--ws1)
port=29600
for g in 2:1:ring 1:2:ulysses 1:2:ring 2:2:ring 4:1:ulysses 1:4:ring 2:2:ulysses; do
  IFS=: read tp cp mode <<< "$g"; n=$((tp*cp)); name=tp$tp-cp$cp-$mode; port=$((port+1))
  extra=""; [ "$name" = tp2-cp1-ring ] && extra=--ws1
  <V>/bin/python -m torch.distributed.run --standalone --nproc_per_node=$n --master_port=$port $RUNNER \
    --root <IMG> --inputs <OUT>/T12/inputs --tp $tp --cp $cp --cp-mode $mode $extra --out $O/$name > $O/$name.log 2>&1
  echo "$name exit=$?" >> $O/grids.txt
done
# d. prior art: Diffusers under its own CP / TP plans against itself on one GPU (reported, not a gate)
port=29800
for n in 2 4; do for mode in ulysses ring tp; do
  port=$((port+1)); name=$mode$n
  <V>/bin/python -m torch.distributed.run --standalone --nproc_per_node=$n --master_port=$port \
    tools/validation/models/h3_image_diffusers_parallel_probe.py --root <IMG> --inputs <OUT>/T12/inputs \
    --mode $mode --out $O/probe/$name > $O/probe-$name.log 2>&1
  echo "$name exit=$?" >> $O/probe.txt
done; done
```

## T12-b (two nodes x 4 GPUs, 8 ranks)

One process per GPU, ranks 0-3 on the first node. TP groups are consecutive ranks, so TP4 stays inside a node and only CP crosses nodes; TP8 crosses nodes and runs the hierarchical collective (`--local-size 4`).

```bash
O=<OUT>/T12/b; mkdir -p $O
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export NCCL_RUNTIME_CONNECT=0     # cross-node: connect eagerly (the lazy connect hung in the H3 pipeline round)
srun -N2 --ntasks-per-node=1 nvidia-smi > $O/nvidia-smi.txt
port=29700
for g in 4:2:ring 4:2:ulysses 2:4:ring 1:8:ring 8:1:ulysses; do
  IFS=: read tp cp mode <<< "$g"; name=tp$tp-cp$cp-$mode; port=$((port+1))
  MASTER_PORT=$port srun -N2 --ntasks-per-node=4 --kill-on-bad-exit=1 \
    <V>/bin/python $RUNNER --root <IMG> --inputs <OUT>/T12/inputs --tp $tp --cp $cp --cp-mode $mode \
    --local-size 4 --out $O/$name > $O/$name.log 2>&1
  echo "$name exit=$?" >> $O/grids.txt
done
```

Each srun task must see all 4 GPUs of its node (the runner picks `cuda:SLURM_LOCALID`); if your srun binds one GPU per task, add `--gpu-bind=none`. `torchrun --nnodes=2 --nproc_per_node=4` with the same arguments is fine instead.

## Expected

- **ext.txt.** `True h3-cuda-strict-v1` and a Triton version.
- **pytest-new.** B200 with 4 GPUs: `47 passed, 1 skipped` (the skip needs 8 GPUs). No failure; in particular the head-on-held-rows tests (`test_the_head_on_held_rows_is_the_full_heads_rows`, the NCCL gather) pass with the SM90 projection row.
- **pytest-suite.** B200 at `ed68357e9`, one GPU visible: `567 passed, 16 skipped` (`reference/b200-tests.txt`; the skips need more GPUs). No failure.
- **capture.** `exit=0`.
- **Every grid** (`grids.txt`: `exit=0`). In `<grid>/summary.json` `ok` is true; for both fixtures every `per_rank` flag is true (`step0_velocity_equal`, `step0_no_block_drift`, `records_equal`, `final_rows_equal`, `six_calls` and the `metadata_*` checks), and `step0_first_drift` / `first_record_drift` are null. `grid.collective_bytes` is 370147328 on TP-only grids (CP 1), 268435456 on TP x CP grids and null on CP-only grids (no TP collective). B200 values: `reference/b200/<grid>/summary.json`.
- **tp2-cp1-ring `ws1_vs_canonical`.** Reported, not a gate: on B200 the six-step latent distance of the WS1 strict loop to the canonical grid ends at 1.13e-1 (T2I) and 9.22e-2 (edit). H100 values may differ; report them.
- **probe** (`probe.txt`: `exit=0`). Reported, not a gate. On B200 every mode has `parallel_repeat_equal` and `ranks_agree` true and `parallel_equal_single` false, with the generated-row distance 1.1e-2 to 3.8e-2 at step 0 (`reference/b200-probe/`). If `_native_cudnn` is not available on H100, rerun the probe with `--attention-backend native` and say so (ring then reports an error per step; that is expected).
- Timings and peaks are reported, not compared.

A grid that differs from the canonical run, a rank that hangs, or the hierarchical TP8 failing is a finding: send it as it is, with the log.

## Sending results back

Add `results/T12/` on top of `handoff/h100-h3-image-results-20261123`; fetch its tip first (it is now `afe55a57e`) and never force-push. Include `ext.txt`, `build.log`, every `*.log`, `grids.txt`, the pytest files, `nvidia-smi.txt` per job, every `summary.json` and `*.records.json` under the grid and probe folders, and `inputs/*.json`. Not the `*.safetensors` files. One T12 line in `SUMMARY.md`. Redact as before: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included; replace job ids only in job-id fields, and check that every JSON still parses. Push only that branch. No PR, no comment.
