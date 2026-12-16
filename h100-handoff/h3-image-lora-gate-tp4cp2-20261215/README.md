# H100 handoff TC: #882's TP4 x CP2 ring on two H100 nodes (2026-12-15)

## Why

#882 (RFC #738 row `h3_image_lora_gradient_gate`) sends LoRA and selected full-parameter gradients through the strict image transformer on H3 TP / CP grids. Every grid must equal the one-GPU run (`Grid(1, 1)`) bit for bit: 671 gradient tensors and the velocity, at 8 steps of two released requests.

- **B200:** green on 7 grids, 1,600 rank checks, including **TP4 x CP2 ring** (8 ranks, one 8-GPU node).
- **H100 round LG** (`../h3-image-lora-gate-20261129/`, results in `results/LG/` of this branch): green on one 4-GPU node. That was the one-GPU canonical run with its controls and the 7 grids of 4 ranks or fewer: 1,344 rank checks, none false.
- **Missing on H100: TP4 x CP2 ring.** LG deferred it because it needs two H100 nodes.

TC runs only that grid, on two nodes of 4 H100s:
- each TP4 group stays inside its node (CUDA IPC fixed tree, as in LG's TP4);
- the CP2 ring crosses the two nodes;
- the gradients are compared with **LG's H100 canonical digests** (`results/LG/canonical/canonical.json` of this branch), so the new grid joins the same reference as LG's 7 grids.

## Code

This branch is LG's results branch (`handoff/h100-h3-image-lora-gate-results-20261129`, tip `1a9b5259e`) plus one commit, this folder. The code under test is #882's head `a1ca4b230`, the same commit LG ran.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-image-lora-gate-tp4cp2-20261215
git rev-parse FETCH_HEAD^            # must be 1a9b5259e753daee82d30650e886e2e8f2f2b85d (LG results)
git worktree add --detach <HANDOFF> FETCH_HEAD        # this folder and LG's results, read only
git worktree add --detach <WLG> a1ca4b230f482e2ab349f6b8f05e6583a09502bb   # the code under test (#882 head)
git -C <WLG> rev-parse HEAD^{tree}   # must be 02fe0bfd5625ce702a514d8b5910a9a1400158ff
```

If LG's `<WLG>` still exists and is clean at `a1ca4b230`, reuse it. `run_tc.sh` checks the head, the tree and a clean status itself, and rebuilds the extension in place.

## Environment, weights, rules

Same as LG, with nothing new and nothing installed:
- **`<E1>`** for the build (torch 2.13.0+cu130).
- **`<V>`**, the Diffusers `875373ac` venv, for everything else.
- **`<IMG>` and `<CKPT>`** as in LG.

**Shared filesystem.** `<WLG>`, `<HANDOFF>`, `<OUT>` and the weights must be readable from both nodes under the same paths. `<OUT>/TC/inputs/` is written on the first node and read on both.

**Do not export `PYTORCH_CUDA_ALLOC_CONF` or any `NCCL_*` variable.** The TP collective shares its staging buffer through CUDA IPC, which fails on expandable segments; the script unsets the first. Two exceptions, each run once with a new `TAG`, and both attempts reported:
- **A hang in a collective** (`tp4-cp2-ring exit=124`, the 90-min timeout): rerun with `NCCL_P2P_PXN_LEVEL=0`, as the 2026-11-28 two-node round on these nodes needed.
- **"No route to host" at the two-node bring-up:** rerun with `NCCL_SOCKET_IFNAME=<if> GLOO_SOCKET_IFNAME=<if>`, where `<if>` is the interface the nodes reach each other on.

**General rules.**
- Report failures as they are; an out of memory is a result.
- Change no file in `<WLG>`.
- `git commit -s`, no AI attribution.

## Hardware and time

One job of **two nodes x 4 H100s**, both exclusive, all 8 GPUs idle (the script exits 96 otherwise). The script is the job's batch script and runs on the first node:

```bash
sbatch --nodes=2 --ntasks-per-node=4 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --no-requeue <site options> \
  --export=ALL,WLG=<WLG>,HANDOFF=<HANDOFF>,OUT=<OUT>,E1=<E1>,V=<V>,IMG=<IMG>,CKPT=<CKPT> \
  <HANDOFF>/h100-handoff/h3-image-lora-gate-tp4cp2-20261215/run_tc.sh
```

| Step | Where | LG / B200 | H100 estimate |
|---|---|---|---|
| a. nvidia-smi, idle check, checkout check, build (`<E1>/bin` first on `PATH`, so its ninja is used), extension on both nodes | node 0 | 1 min with ninja, 15 without | 1–15 min |
| b. rank layout (`srun` 2 x 4, block) | both | — | < 1 min |
| c. LG canonical digests, sha256 checked | — | — | — |
| d. capture the two requests' step inputs | node 0, GPU 0 | LG: within 15 min | 15 min |
| e. **TP4 x CP2 ring**, 8 ranks, against LG's digests | both | B200 one node: about 6 min of steps, plus about 1.5 min load | 15–25 min |
| f. **only if e ran to the end and differs** (summary written, not `ok`): a fresh one-GPU canonical run, then e again against it | node 0, then both | LG canonical: about 30 min | 30 + 25 min |

**Total.** About 1 h, at most 1.6 h with step f, or 3 h with a timeout in e. That is about 8 GPU-hours allocated (13 with f).

**Memory.** B200 TP4 x CP2 peaked at 65.7 GiB per rank (t2i) and 73.7 GiB (edit), against 93.6 GiB per H100. Each rank maps the full ~62 GiB of weights in host memory: 4 ranks per node, as in LG's CP4 and TP4.

**Not in TC:** the toy-weight test `tp4-cp2-ring-edit` of `test_h3_image_lora_gate.py`. It spawns 8 processes on one node, so on H100 it would need an 8-GPU node.

## What the script does

`run_tc.sh` writes everything to `<OUT>/TC/` (`TAG` changes the folder name):
- **Step a.** `nvidia-smi.txt` and `gpus.txt` per node; `checkout.txt` and `status-before.txt`; `build.log`; `ext.txt`, one line per node.
- **Step b.** `layout.txt`: `rank node local CUDA_VISIBLE_DEVICES` per rank. Ranks 0–3 must be on node 0 and 4–7 on node 1, with local GPU = rank % 4. Otherwise TP4 would cross nodes, and the script stops (exit 99).
- **Step c.** `canonical-used.json`, `canonical-used.sha256`.
- **Step d.** `inputs/` (`*.safetensors` and `*.inputs.json`), `capture.log`, `inputs-vs-lg.txt`.
- **Step e.** `tp4-cp2-ring.log`, `tp4-cp2-ring/summary.json`. `MASTER_ADDR` is the first node; the port is derived from the job id. Each rank takes its rank from `SLURM_PROCID` / `SLURM_LOCALID` through `srun`, with `--local-size 4`.
- **Step f, if run.** `canonical-fresh/` and `.log`, `tp4-cp2-ring-fresh/` and `.log`.
- **At the end.** `status-after.txt`, `exits.txt`, `job.txt`, and `check.txt` from `check_tc.py`: one PASS / FAIL line per gate, then the reported values.

The job exits with step e's code.

## Expected

**Gates** (`check.txt` checks them all; `check exit=0` means every one passed):
- **Build and checkout.** `build exit=0`. `ext.txt` shows `True h3-cuda-strict-v1 3.7.1` on both nodes. `status-before.txt` and `status-after.txt` are empty.
- **Layout.** `layout.txt` is block 4 + 4, as above.
- **Canonical.** `canonical-used.sha256` is `29a48f05579bc550…`, LG's `canonical.json`.
- **Inputs.** `capture exit=0`, and both `inputs/*.inputs.json` equal LG's: `t2i_upscaled` 4,383 rows, `5254cd8c…`; `edit_two_refs` 17,203 rows, `7e78b8df…`.
- **TP4 x CP2 ring.** `exit=0` and `ok True`. For all 8 steps:
  - 671 gradients, none non-finite or zero;
  - `first_differing` empty;
  - all 8 ranks with all 8 flags true: `finite`, `nonzero`, `base_frozen`, `head_is_step`, `train_equals_rollout`, `same_plan_on_every_rank`, **`gradients_equal_canonical`**, **`velocity_equals_canonical`**.

  That is 512 rank checks, none false. With LG's 1,344, H100 then has 1,856, every B200 grid included.
- **Environment.** `environment` in the summary equals LG's canonical run (GPU, torch, CUDA, Diffusers, Triton 3.7.1, Python, extension in checkout), except `world_size` 8.

**Reported, compared here** (not gates):
- **SM90 rows.** Whether `o_gemm`, `gate_up_gemm` and `down_gemm` show in `readback.kernels`, as in LG. Also `tp_collective`, expected `cuda_ipc_fixed_tree` with `local_size` null.
- **Times and peaks.** `seconds` and `peak_memory_gib` (rank 0) per step, and `load_seconds`, against B200 (`reference/b200/tp4-cp2-ring/summary.json`: step 5 t2i 6.3 s / 65.7 GiB, edit 82.6 s / 73.7 GiB) and LG's TP4 (step 5 t2i 9.6 s, edit 125.9 s).

**If step e fails, step f decides.**
- **f passes** (the fresh canonical run, then TC against it): the grid is bitwise. What differs from LG is the inputs or the environment. Compare `inputs-vs-lg.txt`, the environment and `canonical-fresh/summary.json` with LG.
- **f fails too:** a real finding. Send `first_differing` with its log.

**Findings.** Send each with its log:
- a non-finite or zero gradient;
- a difference from the canonical run;
- `train_equals_rollout` false;
- a hang (exit 124);
- out of memory;
- a layout that is not block.

**Dry run on B200 at `a1ca4b230`, one 2 x 4 job (2026-12-16).** This script ran with `CANONICAL` set to #882's B200 canonical run (`TAG=TC-b200`). It was green across two nodes:
- the build, extension, layout, inputs and grid gates passed;
- 512 rank checks true, `first_differing` empty, `ok True`;
- step 5: t2i 6.9 s, edit 86.2 s (one node: 6.3 / 82.6 s); same peaks, 65.7 / 73.7 GiB.

The canonical-sha and environment gates fail there by design (B200 digests, B200 GPU). The bring-up needed the interface pin from the Environment section ("No route to host" without it). See `reference/b200-dry-run.txt` and `reference/b200/tp4-cp2-ring-2x4/summary.json`.

## Results

Push a **new** branch `handoff/h100-h3-image-lora-gate-tp4cp2-results-20261215`, made from this branch's tip, and never force-push. Add `results/TC/` with every file the script wrote, except `inputs/*.safetensors` (about 100 MB). That includes:
- `canonical-used.json` (about 8 MB, the same bytes as LG's);
- `canonical-fresh/canonical.json` if step f ran.

Add one TC line to `results/SUMMARY.md` with:
- every exit code;
- `check exit` and any FAIL line;
- the 512 rank checks;
- the SM90 rows;
- step-5 seconds and peaks.

**Redact everything sent back,** logs and tracebacks included:
- no user name, project or account, node names or numbers, job ids, IPs (`MASTER_ADDR` is printed in no file, but tracebacks can carry it), GPU UUIDs, PCI ids (`nvidia-smi.txt` has bus ids), absolute paths, or UID / GID;
- check that every JSON still parses.

Push only that branch: no PR, no comment.
