# H100 handoff T14c: the FP32 chunk-merge fix for T14 (#895) failure 1, on one node of 4 H100 (2026-12-05)

## Why

T14b (`results/T14b/`) found where failure 1 comes from on H100. Diffusers strict arms run under torch 2.13 (Triton 3.7.1) do not replay in torch 2.14 (Triton 3.8.0).

The step-0 trace shows the two builds equal through `norm_out` and first different at `pdd_proj_out`, with the TF32 pin on and off. On SM90 the PDD head runs `TritonVideoOutputProjectionFP32Op`, which B200 does not run (B200 uses the interim GEMM). That op is two kernels: the chunk GEMM (`_det_gemm_fp32_kernel`, 128-term K chunks) and a merge of the chunk partials (`_det_gemm_fp32_chunk_merge_kernel`).

Compiling both kernels for sm_90 under each Triton and running the PTX on the same inputs showed:
- the chunk GEMM's partials are bit-equal between Triton 3.7.1 and 3.8.0;
- the merge is not. It summed the partials with `tl.sum`, whose reduction tree is chosen by Triton's lowering, and Triton 3.8.0 builds a different tree (different warp-shuffle and cross-warp steps). On the same partials, 177,342 of 393,216 head outputs differ, by about one ulp.

The fix (below) sums each element in the thread that holds it, chunk 0, 1, …, in a fixed order with Kahan compensation. Run off-H100 (sm_90 PTX), the head path gives identical bytes under both Tritons, and its worst-case error against FP64 is lower than before (5.4e-8 vs 1.1e-7 relative to the maximum).

T14c checks this on H100 itself:

- **H. Head check.** In each torch build, run the real chunk GEMM on fixed inputs, then merge the same partials twice: with the fixed merge, and with a verbatim copy of the replaced `tl.sum` merge (`headcheck.py`). The fixed merge should give the same bytes in both builds. The `tl.sum` copy should not, which reproduces the bug on the same node.
- **A. Op trace.** T14b's step-0 trace of `t2i_upscaled` R/R in both builds, pin on and off. It should now find no differing node.
- **B. Replay.** Diffusers runs all 16 arms under torch 2.13 and their strict arms replay under torch 2.14, as in T14 and T14b. The replay should now be equal.
- **Tests.** The fix's tests and the video input/output projection tests, most of which need SM90, in both venvs.

The text-encoder question (failure 2) is not part of T14c.

## Code

Head: `diag/h3-image-t14c` at `8c996fbe29524dee884b138840c8913b6a9601f5` (tree `c8a610ac3cdb847bf4f76aa4f6a91b4be7c6d89c`, `reference/tree.txt`). It is T14b's head `24b57ee3c` plus one commit:
- `8c996fbe2`, `fix(gemm): merge FP32 chunk partials in a fixed, compensated order`. The same change is proposed for `test-h3`, where the merge kernel lives.

This branch is for this check only; it is not a PR.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git diag/h3-image-t14c
git rev-parse FETCH_HEAD        # must be 8c996fbe29524dee884b138840c8913b6a9601f5
git worktree add --detach <W14C> FETCH_HEAD
git worktree add --detach <W14CV> FETCH_HEAD
git -C <W14C> rev-parse HEAD^{tree}    # must be c8a610ac3cdb847bf4f76aa4f6a91b4be7c6d89c
```

Use two worktrees of the same commit, as in T14b:
- `<W14C>` is built with `<E1>` (torch 2.13) and runs Diffusers and the 2.13 trace;
- `<W14CV>` is built with `<VO>` (torch 2.14) and runs the replay and the 2.14 trace.

Build on the allocated H100 node, because the build targets the visible GPU. Use detached clean worktrees and change no file.

## Environment and weights

Nothing new. T14c reuses what T14b used (no vLLM-Omni serving, no SGLang):

| `t14c.sh` variable | What | From |
|---|---|---|
| `E1` | torch 2.13 build env | T6 (`<E1>`) |
| `V` | Diffusers `875373ac` venv | T13-a (`<V>`) |
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14) | T13-b (`<VO>`) |
| `IMG` | MiniMax-H3-Image download | T6 (`<IMG>`) |
| `IMGV` | vLLM-Omni serving view of `IMG` (the replay loads from it) | T13-b (`<IMGV>`) |
| `CKPT` | MiniMax-H3 checkpoint (text encoder) | T4 (`<CKPT>`) |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W14C`, `W14CV` | the two worktrees above | this task |
| `OUT` | `<OUT>/T14c` (a new folder) | this task |
| `THIS_DIR` | this folder | this task |

`t14c.sh` runs T14b's `op_trace.py` and `t14b_compare.py` from `../h3-image-t14b-20261203/` (same branch), unchanged.

**Never set `PYTORCH_CUDA_ALLOC_CONF`**, in particular not `expandable_segments:True`. `t14c.sh` unsets it. No NCCL variables are needed.

## Hardware and time

**One node with 4 idle H100**, exclusive.

| Stage | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| `build` | `_C`, torch 2.13 | (same) | `_C`, torch 2.14 | (same) |
| `diffusers` | Diffusers, all 16 arms (torch 2.13) | | | tests in both venvs, then the head check in both |
| `replay`, `trace` | Diffusers strict arms replayed in torch 2.14 | op trace, torch 2.13, pin on then off | op trace, torch 2.14, pin on then off | |
| `compare` | CPU: `summary.json` | | | |

**Memory.** At most T14b's: Diffusers on one GPU (T14b on H100: 84,451 MiB peak), one strict transformer per trace GPU. The head check's largest buffer is under 100 MiB. B200 peaks: 75,238 MiB on GPU 0, 66,236 MiB on GPUs 1 and 2, 1,190 MiB on GPU 3 (`reference/b200/peak-memory.txt`).

**Time.** T14b on H100 took 5 min for the build, 49 min for the Diffusers stage and 23 min for replay and trace. T14c drops the 32-min encoder stage: expect about 1.5 h, and ask for `--time=03:00:00` (12 GPU-hours). On B200 T14c took 62 min: build 138 s, Diffusers 2,417 s, replay and trace 1,174 s (`reference/b200/phases.txt`).

## Commands

```bash
export W14C=<W14C> W14CV=<W14CV> OUT=<OUT>/T14c THIS_DIR=<THIS_DIR>
export IMG=<IMG> IMGV=<IMGV> CKPT=<CKPT> E1=<E1> V=<V> VO=<VO> CUDA13=<CUDA13>
mkdir -p $OUT
bash $THIS_DIR/t14c.sh > $OUT/T14c.log 2>&1
```

To resume after a failure, run only the remaining stages, for example `STAGES="trace compare" bash $THIS_DIR/t14c.sh`. The stages are `build diffusers replay trace compare`. The head check runs inside `diffusers`.

## Expected

The B200 values are in `reference/b200/` (dry run of this exact commit, all exits 0, both worktrees clean). On B200 the head check gives `merge_equal` true and `merge_tl_sum_equal` false for both cases, and all four replays are equal. B200 does not run the SM90 head, so its run shows the harness working, not the fix. Only the head check (H) exercises the merge on B200, through the same kernels.

- **Build.** `ext.txt` has two lines `... ext True h3-cuda-strict-v1 <torch> triton <version>`: 2.13.0+cu130 with Triton 3.7.1, and 2.14.0+cu130 with Triton 3.8.0.
- **Exits.** Every line of `exits.txt` ends `exit=0`: `diffusers`, `replay-stack-in-vllm-build`, the four `trace` runs, and `compare`. `tests.summary` also has `head 213 exit=0` and `head 214 exit=0`.
- **Tests.** `tests.summary` gives each venv's pytest result. On B200 the torch 2.14 venv passes everything it runs. The torch 2.13 venv has 12 failures, all `test_shared_fp32_default_index_accuracy_and_invariance[...-bf16-...]`, which fail the same way on `test-h3` without the fix. Report any other failure. On H100 the projection tests that need SM90 run instead of skipping.
- **`summary.json`**, the result:
  - `H_head_check`, per case (`head_forward`, `ragged_default_tile`): `partials_equal` true, `merge_equal` true, `wrapper_equal` true, `wrapper_is_merge` [true, true]. The fix holds on H100 if `merge_equal` is true. `merge_tl_sum_equal` false reproduces the bug; true would mean that this shape does not hit it on H100.
  - `A_op_trace`: for pin on and pin off, `velocity_equal` true and `first_differing_node` null (T14b: false, `pdd_proj_out`). On B200, pin off differs at `refiner.0`, as in T14b's B200 run: without the pin, B200's interim GEMM is an FMA chain that each Triton compiles differently. H100 does not take that path, so on H100 pin off should be equal too.
  - `B_candidate_replay`: every `replay` entry `equal` true with `first_drift` null (T14b: all four false at step 0), and every Diffusers repeat true.

If A or B still differ, `first_differing_node` and `first_drift` name the next op. Report them as they are.

## Sending results back

Add `results/T14c/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `T14c.log`, `summary.json`, `compare.log`;
- `exits.txt`, `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `host-memory.txt`, `build-213.log`, `build-214.log`, `pytest-*-venv.txt` and `tests.summary`;
- `head-213.json`, `head-214.json`, `head-*.log`;
- `op-*.json` and `op-*.log`;
- `replay-stack-in-vllm-build.json` and `.log`, `diffusers.log`, and every `diffusers/arms/*.json`.

Leave out every `.safetensors`, `.pt` and `bundles/`, but list each one with its size in `results/T14c/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
