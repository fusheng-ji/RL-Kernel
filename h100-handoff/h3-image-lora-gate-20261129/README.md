# H100 handoff LG: `h3_image_lora_gradient_gate` (#882) on Hopper (2026-11-29)

## Why

#882 (RFC #738 row `h3_image_lora_gradient_gate`, stacked on #880) trains through the strict image transformer on H3 TP / CP grids. It sends LoRA and selected full-parameter gradients back through the PDD head of each of the six steps:
- the recipe LoRA (r 64, alpha 128) on the six targets of all 50 blocks;
- the projection shards of blocks 0 and 49;
- the step's head, `proj_in`, the text projection and both inputs.

That is 671 gradient tensors per step. Every grid must equal the one-GPU run (`Grid(1, 1)`) bit for bit: each rank's gradients are its cut of the one-GPU gradients, and the one-GPU run writes the SHA-256 of every cut for TP 1 / 2 / 4 / 8.

On B200 this holds on 7 grids, two released requests and 8 steps: 1,600 rank checks, none false (`reference/b200/`). But on B200 the backward runs through interim operators in places where H100 binds SM90-only rows:
- the head projection `video_output_projection_fp32` (#646);
- `proj_in`;
- the block O, gate-up and down GEMMs (`o_gemm`, `gate_up_gemm`, `down_gemm` in the readback; T12 showed them bound on H100).

This round checks the same gate with those rows in the forward and the backward:
- gradients finite and nonzero;
- base weights frozen;
- training velocity equal to the rollout of the same LoRA;
- every grid that fits on one 4-GPU node bitwise equal to the H100 one-GPU run.

## Code

This branch is `#882`'s head plus one commit, this folder. The code under test is the parent commit:

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-image-lora-gate-20261129
git rev-parse FETCH_HEAD^            # must be a1ca4b230f482e2ab349f6b8f05e6583a09502bb (#882 head)
git worktree add --detach <WLG> FETCH_HEAD^
cd <WLG>
git rev-parse HEAD^{tree}            # must be 02fe0bfd5625ce702a514d8b5910a9a1400158ff (reference/tree.txt)
git show FETCH_HEAD:h100-handoff/h3-image-lora-gate-20261129/README.md | head -1   # this file
mkdir -p <OUT>/LG
git status --porcelain --untracked-files=no > <OUT>/LG/status-before.txt          # must be empty
CUDA_VISIBLE_DEVICES=0,1 RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 <E1>/bin/python setup.py build_ext --inplace > <OUT>/LG/build.log 2>&1; echo "build exit=$?" >> <OUT>/LG/build.log
PYTHONPATH=<WLG> <V>/bin/python -c "import os, rl_engine._C as c, rl_engine._H3_C as h, triton; p=os.path.realpath; print(p(c.__file__).startswith(p('<WLG>')), h.h3_attention_build_info()['profile'], triton.__version__)" > <OUT>/LG/ext.txt
```

`<THIS_DIR>` is `h100-handoff/h3-image-lora-gate-20261129/` of `FETCH_HEAD`. The worktree `<WLG>` is at the parent and does not contain this folder. Read `reference/` from the branch, or from a second checkout of `FETCH_HEAD`.

- **Where to build.** Build on the allocated H100 node, never on a login node: the build targets the visible GPU. It takes about 1 min with ninja on `PATH`, about 15 min without.
- **Where to run.** Run every command below from `<WLG>`.

## Environment

No new environment, and nothing installed:
- **`<E1>`** for the build (torch 2.13.0+cu130).
- **`<V>`** for everything else: the Diffusers `875373ac` venv with `accelerate`, exactly as T6–T13 left it.

**Weights.** `<IMG>` as T6–T13 left it (`transformer_diffusers/`, `vae_diffusers/`, `examples/`, `assets/showcase/photo.jpg`), and `<CKPT>` for the text encoder (only the capture uses it). Nothing needs the network.

Placeholders and rules are those of `../h3-image-20261123/README.md` and T13:
- `<REPO>`, `<THIS_DIR>`, `<OUT>`, `<E1>`, `<V>`, `<IMG>`, `<CKPT>`, plus the worktree `<WLG>`;
- detached clean worktree, change no file;
- report failures as they are;
- `git commit -s`, no AI attribution.

**Do not export any `NCCL_*` variable or `PYTORCH_CUDA_ALLOC_CONF`.** The TP collective shares its staging buffer through CUDA IPC, which fails on expandable segments (T12). Every grid here stays inside one node.

## Hardware and time

**Hardware.** One exclusive node with 4 H100s (93.6 GiB per card), inside the 12 h job after T13-e and T13-b. Plan for **about 3 h, at most 4.5 h**, including the build.

**Memory (B200).**
- The one-GPU run peaks at 68.2 GiB on `t2i_upscaled` and 84.8 GiB on `edit_two_refs`.
- Grids peak at 65.7–81.3 GiB per rank; the highest is TP2 on edit.
- Each rank holds the full ~62 GiB of weights.

So H100 has room, but the one-GPU edit run is the tightest. Use idle cards; out of memory is a finding.

**H100 speed.** T12 measured the same transformer's forward on H100 at 1.2–1.3x the B200 time (TP2, `t2i_upscaled` 40.7 vs 32.9 s, `edit_two_refs` 608.5 vs 474.4 s). The estimate below uses 1.3–1.5x for the forward plus backward.

| Step | GPUs | B200 wall time | H100 estimate |
|---|---|---|---|
| a. build | — | 1 min | 1–15 min |
| b. gate tests, then parallel / gather / geometry tests | 4 | 3 + 6 min (8 GPUs) | 15 min |
| c. capture inputs (GPU 0) ‖ image suite (GPU 1) | 1 + 1 | 5 min ‖ 8 min | 15 min (T12 suite on H100: 15 min) |
| d. one-GPU canonical run with controls | 1 | 21.4 min | 30 min |
| e1. TP2 (GPUs 0, 1) ‖ CP2 ring (GPUs 2, 3) | 4 | 11.3 ‖ 14.3 min | 21 min |
| e2. CP2 Ulysses | 2 | 11.6 min | 17 min |
| e3. CP3 ring | 3 | 12.8 min | 19 min |
| e4. CP4 ring | 4 | 12.1 min | 18 min |
| e5. TP2 x CP2 ring | 4 | 8.8 min | 13 min |
| e6. TP4 (Ulysses, CP 1) | 4 | not run on B200 with released weights (about 9 min est.) | 14 min |

**Total.** About 2.9 h on the node, 4.5 h at worst. That is about 12 GPU-hours allocated (18 at 4.5 h), about 8 GPU-hours busy.

**What runs and what is deferred.**
- **Runs here (4 ranks or fewer):** TP2, CP2 ring, CP2 Ulysses, CP3 ring, CP4 ring, TP2 x CP2 ring (all six as on B200), plus TP4. TP4 is new on the released weights; the B200 TP4 x CP2 run covers the TP4 cuts.
- **Deferred: TP4 x CP2 ring** (8 ranks; green on B200). It needs:
  - one 2 x 4 allocation, `srun -N2 --ntasks-per-node=4` (the runner takes its rank from `SLURM_PROCID` / `SLURM_LOCALID` as in T12-b, with `MASTER_ADDR` / `MASTER_PORT` set);
  - `--local-size 4`, which keeps each TP4 group inside a node, so CP2 crosses nodes through the ring;
  - this round's `<OUT>/LG/canonical/canonical.json` readable from both nodes;
  - about 15–25 min (B200: 6 min inside one node).
- **Also deferred:** the toy-weight test `tp4-cp2-ring-edit` of `test_h3_image_lora_gate.py`, which skips with "needs 8 GPUs" on this node.
- **Not part of this row on any hardware:** TP8 has digests in `canonical.json` but no grid run, on B200 too.

## Commands

```bash
cd <WLG>
export RL_KERNEL_H3_IMAGE_ROOT=<IMG> RL_KERNEL_H3_IMAGE_DIR=<IMG> RL_KERNEL_H3_IMAGE_VAE_DIR=<IMG>/vae_diffusers RL_KERNEL_H3_IMAGE_TEXT_ENCODER_ROOT=<CKPT>
unset PYTORCH_CUDA_ALLOC_CONF
export PYTHONPATH=<WLG> OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
O=<OUT>/LG; T=tests/models/minimax_h3_image; RUN=tools/validation/models/h3_image_lora_gate.py
STEPS="t2i_upscaled:0,1,2,3,4,5;edit_two_refs:0,5"
nvidia-smi > $O/nvidia-smi.txt
# b. tests on all 4 GPUs
<V>/bin/python -m pytest -q -p no:cacheprovider -rs --durations=10 $T/test_h3_image_lora_gate.py > $O/pytest-gate.txt 2>&1; echo "pytest-gate exit=$?" >> $O/exits.txt
<V>/bin/python -m pytest -q -p no:cacheprovider -rs $T/test_h3_image_parallel.py $T/test_h3_image_output_gather.py $T/test_h3_image_geometry.py > $O/pytest-parallel.txt 2>&1; echo "pytest-parallel exit=$?" >> $O/exits.txt
# c. capture the two requests' step inputs (released pipeline, GPU 0) while the image suite runs on GPU 1
( CUDA_VISIBLE_DEVICES=1 <V>/bin/python -m pytest -q -p no:cacheprovider -rs $T > $O/pytest-suite.txt 2>&1; echo "pytest-suite exit=$?" >> $O/exits.txt ) &
suite=$!
CUDA_VISIBLE_DEVICES=0 <V>/bin/python tools/validation/models/h3_image_step.py capture --root <IMG> --text-encoder-root <CKPT> \
  --fixtures t2i_upscaled,edit_two_refs --out $O/inputs > $O/capture.log 2>&1; echo "capture exit=$?" >> $O/exits.txt
# d. the one-GPU canonical run: digests of every cut, norms, checks, controls
CUDA_VISIBLE_DEVICES=0 <V>/bin/python -m torch.distributed.run --standalone --nproc_per_node=1 --master_port=29950 \
  $RUN --root <IMG> --inputs $O/inputs --steps "$STEPS" --tp 1 --cp 1 --local-size 4 --out $O/canonical < /dev/null > $O/canonical.log 2>&1
echo "canonical exit=$?" >> $O/exits.txt
wait $suite
# e. grids against the canonical digests. tp:cp:mode:gpus
grid () {
  IFS=: read tp cp mode gpus <<< "$1"; local name=tp$tp-cp$cp-$mode n=$((tp*cp))
  CUDA_VISIBLE_DEVICES=$gpus <V>/bin/python -m torch.distributed.run --standalone --nproc_per_node=$n --master_port=$2 \
    $RUN --root <IMG> --inputs $O/inputs --steps "$STEPS" --tp $tp --cp $cp --cp-mode $mode --local-size 4 \
    --canonical $O/canonical/canonical.json --out $O/$name < /dev/null > $O/$name.log 2>&1
  echo "$name exit=$?" >> $O/exits.txt
}
grid 2:1:ring:0,1 29961 & grid 1:2:ring:2,3 29962 & wait            # e1
grid 1:2:ulysses:0,1 29963                                          # e2
grid 1:3:ring:0,1,2 29964                                           # e3
grid 1:4:ring:0,1,2,3 29965                                         # e4
grid 2:2:ring:0,1,2,3 29966                                         # e5
grid 4:1:ulysses:0,1,2,3 29967                                      # e6
cat $O/exits.txt
git status --porcelain --untracked-files=no > $O/status-after.txt   # must be empty
```

- **Output files.** Every runner process writes `$O/<run>/summary.json`, and the canonical run also writes `canonical/canonical.json` (about 8 MB, the cut digests). It prints one line per fixture and step, then `ok True|False`, and exits 0 only when every check holds.
- **If you wrap the launchers in `srun`.** Inside a loop or a function, keep `< /dev/null` on every `srun` as well.
- **If the node is short of host memory** with two grids at once in e1, run TP2 and CP2 ring one after the other and say so. Each rank maps the full weights.

## Expected

The B200 values are in `reference/`:
- `b200/canonical/summary.json` and `b200/grids/<grid>/summary.json`;
- `b200/inputs/*.inputs.json` and `b200/tests.txt`;
- `expected.json` and `expected.txt`, which hold the gates and the reported values in one place.

The H100 grids are compared with the H100 canonical run, never with B200.

**Gates** (must hold on H100):
- **Build and checkout.** `build exit=0`. `ext.txt` shows `True h3-cuda-strict-v1 3.7.1`. `status-before.txt` and `status-after.txt` are empty.
- **`pytest-gate`, 4 GPUs: `25 passed, 1 skipped`.** The skip is `tp4-cp2-ring-edit`, "needs 8 GPUs". B200 at `a1ca4b230` with 8 GPUs: `26 passed`.
- **`pytest-parallel`, 4 GPUs: no failure.** Expected about `64 passed, 4 skipped`; the skips need 5, 6, 7 and 8 GPUs. B200 with 8 GPUs: `68 passed`. A different split is fine if every skip names more than 4 GPUs.
- **`pytest-suite`, one GPU visible: no failure.** B200 at `737a0a3c6`: `595 passed, 33 skipped, 1 failed`. The failure was the head-record test fixed at `a1ca4b230`, so the head predicts about `596 passed, 33 skipped`. A count that differs because of SM90-gated tests is fine; list it.
- **`capture exit=0`.** In `inputs/<fixture>.inputs.json`, `sequence_length` and `layout_sha256` equal B200:
  - `t2i_upscaled`: 4,383, `5254cd8c…`;
  - `edit_two_refs`: 17,203, `7e78b8df…`.
- **`canonical exit=0`, `ok True`.** In `canonical/summary.json`:
  - **`controls`:** `repeat_bitwise`, `no_lora_training_equals_rollout`, `recipe_init_dA_zero`, `recipe_init_dB_nonzero` and `recipe_init_velocity_equals_rollout` are all true.
  - **Every `fixtures.<f>.steps.<k>`** (8 steps): `gradients` is 671, `not_finite` and `zero` are empty, `base_frozen` is true, and every `per_rank` flag is true (`finite`, `nonzero`, `base_frozen`, `head_is_step`, `train_equals_rollout`, `same_plan_on_every_rank`).
  - **`structure.head`** equals B200 field for field (`expected.json` → `gates.head_per_step`): step, head, sigma, sigma_next, timestep, and the released head's `weight_sha256` / `bias_sha256`.
- **Every grid `exit=0`, `ok True`.** In `<grid>/summary.json`, for all 8 steps:
  - `first_differing` is empty;
  - every rank's 8 flags are true: `finite`, `nonzero`, `base_frozen`, `head_is_step`, `train_equals_rollout`, `same_plan_on_every_rank`, **`gradients_equal_canonical`** and **`velocity_equals_canonical`**.

  The counts: 2 ranks x 8 steps x 8 flags on TP2 / CP2 ring / CP2 Ulysses, 3 ranks on CP3, 4 ranks on CP4 / TP2 x CP2 / TP4. That is 1,344 rank checks, none false.

**Reported, compared here** (not gates; send as they are):
- **SM90 rows bound.** In `canonical/summary.json` → `readback.kernels`:
  - H100 is expected to show `o_gemm` (`H3AttentionOGemmOp`), `gate_up_gemm` (`H3FFNGateUpGemmOp`) and `down_gemm`, as in T12. B200 has none of the three.
  - If they are missing, the backward did not go through the SM90 rows. That is a finding.
- **Velocity digests.** `velocity_sha256` per step is expected to differ from B200, because the BF16 rows are hardware-specific. Send them; they are the H100 reference for any later run.
- **Timestep digests.** `structure.unique_timesteps` / `timestep_indices` and `num_reference_rows` (0 for t2i, 6,528 for edit) are expected to equal B200. A difference is a finding.
- **Gradient norms per group** (`norms`). They should be close to B200, not equal:
  - B200 `lora_A` at t2i step 0 is 5,433.9;
  - B200 `lora_A` at edit step 0 is 21,652.7;
  - all values are in `expected.txt`.
- **Times and peaks.** `seconds` and `peak_memory_gib` per step and grid, and `load_seconds`. Out of memory is a finding.

**Findings.** Send each with its log:
- a non-finite or zero gradient;
- a grid that differs from the H100 canonical run (`first_differing` names the tensors);
- `train_equals_rollout` false;
- a hang;
- out of memory.

## Results

Push a **new** branch `handoff/h100-h3-image-lora-gate-results-20261129`, made from this branch's tip. Add `results/LG/`, and never force-push. Include:
- `build.log`, `ext.txt`, `nvidia-smi.txt`, `exits.txt`, both `status-*.txt`;
- the three pytest files, `capture.log`, every `*.log`;
- `inputs/*.inputs.json`;
- `canonical/summary.json` and `canonical/canonical.json`;
- every `<grid>/summary.json`.

Leave out `inputs/*.safetensors` (about 100 MB).

Add one LG line to a `SUMMARY.md` with:
- every exit code;
- the test counts;
- the canonical `ok` and controls;
- per grid: `ok` and the number of rank checks;
- whether the three SM90 rows show in `readback.kernels`;
- peak memory and step-5 seconds per run.

**Redact everything sent back,** logs and tracebacks included:
- no user name, project or account, node names or numbers, job ids, IPs, GPU UUIDs, PCI ids, absolute paths, or UID / GID;
- check that every JSON still parses.

The summaries carry no host field by design; `build.log` and tracebacks do contain paths. Push only that branch: no PR, no comment.
