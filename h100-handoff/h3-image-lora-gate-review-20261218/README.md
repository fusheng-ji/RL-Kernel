# H100 handoff RV: #882 review round on one H100 node (2026-12-18)

## Why

#882 (RFC #738 row `h3_image_lora_gradient_gate`) got a review that asks for three things on H100:
- an independent check of the image block-path gradients on SM90 as well as SM100;
- the SHA-256 of the inputs in the evidence;
- an explanation of why the H100 and B200 gradient norms differ.

`de4ce622e` (the new #882 head) adds:
- `h3_image_grad_reference`: FP64 eager autograd of the Diffusers transformer;
- `test_h3_image_grad_reference.py`: strict `Grid(1, 1)` against it on toy weights, with a bound and planted faults;
- input and upstream digests in every runner record.

On B200 the test passes (5 passed). RV runs it on H100 and separates the two causes of the norm gap:
- **inputs captured on each GPU**: the capture runs the text encoder and the native denoising steps on the device;
- **BF16 rounding on each GPU.**

## Code

This branch is TC's results branch (`handoff/h100-h3-image-lora-gate-tp4cp2-results-20261215`, tip `6afaa6dbf`) plus one commit, this folder. The code under test is #882's head `de4ce622e`.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-image-lora-gate-review-20261218
git rev-parse FETCH_HEAD^            # must be 6afaa6dbf56bc2c5d33f174ea99185233b74da00 (TC results)
git worktree add --detach <HANDOFF> FETCH_HEAD        # this folder and LG's results, read only
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-image-lora-gradient-gate
git worktree add --detach <WRV> de4ce622eb64034aefa96fae255e756944797b7c   # the code under test
git -C <WRV> rev-parse HEAD^{tree}   # must be 5f3af4b8a4ee10354ccb704bec300e31f3640ee6
```

`run_rv.sh` checks the head, the tree and a clean status itself, and builds the extension in place.

## Environment, weights, rules

Same as LG and TC; nothing new and nothing installed:
- `<E1>` for the build (torch 2.13.0+cu130; its `bin/` comes first on `PATH`, so its ninja is used);
- `<V>`, the Diffusers `875373ac` venv, for everything else;
- `<IMG>`, the H3-Image release;
- `<CKPT>`, the text-encoder checkpoint.

**Do not export** `PYTORCH_CUDA_ALLOC_CONF` (the script unsets it) or any `NCCL_*` variable.

**General rules.** Report failures as they are; an out of memory is a result. Change no file in `<WRV>`. Results commit: `git commit -s`, no AI attribution.

## Hardware and time

One node, **4 H100 80 GB**, exclusive, all idle (the script exits 96 otherwise). The script is the job's batch script:

```bash
sbatch --nodes=1 --ntasks=1 --gres=gpu:4 --exclusive --mem=0 --time=02:00:00 --no-requeue <site options> \
  --export=ALL,WRV=<WRV>,HANDOFF=<HANDOFF>,OUT=<OUT>,E1=<E1>,V=<V>,IMG=<IMG>,CKPT=<CKPT> \
  <HANDOFF>/h100-handoff/h3-image-lora-gate-review-20261218/run_rv.sh
```

| Step | GPUs | B200 dry run | H100 estimate |
|---|---|---|---|
| a. idle check, checkout check, build | 2 | 2 min | 1–15 min |
| b. `test_h3_image_grad_reference.py` (1 GPU), then `test_h3_image_lora_gate.py` (4 GPUs) | 1, 4 | 4 min (1.6 + 2.5): 5 passed; 25 passed, 1 skipped | 10–15 min |
| c. capture both requests' inputs on GPU 0; SHA-256 of every tensor against the B200 capture | 1 | 3 min: all 40 tensors equal to the stored B200 hashes | 15 min |
| d. canonical t2i steps 0 and 4 (one GPU, no controls) on this GPU's inputs, then on the B200 inputs shipped in `reference/b200-inputs/` | 1 | 2 x 3 min | 2 x 3 min |

**Total.** B200 dry run 15 min; H100 about 30-45 min, with a 2 h limit: at most 0.75 node-hours, so about 3 GPU-hours allocated.

**Memory.** The FP64 test holds about 17 GiB (FP64 two-block model) plus the strict toy weights. The canonical runs peak about 68 GiB (LG: 68.3 GiB at t2i).

## Gates and defaults (`check_rv.py`, PASS / FAIL)

| Gate | Default |
|---|---|
| `build` | exit 0 |
| `reference_test_5_passed` | 5 passed, none failed (toy strict vs FP64: per tensor < 5e-2, per family < 4e-2; FP64 vs central difference < 1e-6; planted faults fail) |
| `gate_tests_none_failed` | as LG: 25 passed, 1 skipped (the 8-process TP4 x CP2 test needs 8 GPUs) |
| `capture` | exit 0 |
| `layouts_equal_lg` | both `*.inputs.json` byte-equal to LG's |
| `canonical_own_inputs_ok`, `canonical_b200_inputs_ok` | `ok` true (finite, nonzero, base frozen, head, train = rollout) |
| `own_velocity_equals_lg` | t2i steps 0 and 4: velocity SHA-256 equal to LG's canonical run (same GPU type, same inputs) |

**Report only.**
- Which input tensors equal the B200 capture. Expected: `prompt_embeds` and `image_rows` 1–5 differ, since they are computed on the GPU; the timesteps and the step-0 noise are equal.
- The gradient norms per group at t2i steps 0 and 4, for four runs:
  - LG;
  - this run on its own inputs;
  - this run on the B200 inputs;
  - B200 on the B200 inputs (`reference/b200/`).
  The two "B200 inputs" rows differ only by the GPU.

## Output (`<OUT>/RV/`)

- **Step a.** `nvidia-smi.txt`, `gpus.txt`, `checkout.txt`, `status-before.txt`, `build.log`, `ext.txt`.
- **Step b.** `pytest-reference.txt`, `pytest-gate.txt`.
- **Step c.** `inputs/` (both captures), `capture.log`, `inputs-sha256.json`, `inputs-vs-b200.txt`.
- **Step d.** `canonical-own-inputs/`, `canonical-b200-inputs/` (`summary.json`, `canonical.json`), with their logs.
- **Every step.** `exits.txt`, `status-after.txt`, `check.txt`, `job.txt`.

## Return

Commit `<OUT>/RV/` as `results/RV/` on a branch `handoff/h100-h3-image-lora-gate-review-results-20261218` from this branch. Keep only `inputs/t2i_upscaled.*` of the captures (about 13 MB), so B200 can run on H100's inputs; drop `inputs/edit_two_refs.inputs.safetensors` (93 MB).

Redact first: no host names, job ids, user names, paths, IPs or GPU UUIDs. `nvidia-smi.txt` carries GPU UUIDs and bus ids, so keep only its GPU name and memory lines.

## Files here

- `run_rv.sh`: the batch script.
- `inputs_sha.py`: input hashes against the B200 capture.
- `check_rv.py`: the gates and the report.
- `reference/b200-inputs/`: the B200 capture of `t2i_upscaled`.
- `reference/b200-inputs-sha256.json`: SHA-256 of every B200 input tensor.
- `reference/b200/`: this script's B200 dry run at `de4ce622e`: both canonical summaries, `inputs-vs-b200.txt`, `check.txt`. Every gate passed there except `own_velocity_equals_lg`, which compares with LG's H100 digests and fails on B200 by design; the B200 capture equals the stored hashes, and the norms equal the B200 canonical run of #882.
