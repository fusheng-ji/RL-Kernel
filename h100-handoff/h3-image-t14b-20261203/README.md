# H100 handoff T14b: diagnostics for the two T14 (#895) gate failures, on one node of 4 H100 (2026-12-03)

## Why

T14 ran #895 (`final_e2e_h3_image_cuda`) on H100 (`results/T14/`). Everything passed except two gate entries, both true on B200:

1. **The Diffusers strict arms do not replay in the other torch build.** The Diffusers arms ran under torch 2.13 (Triton 3.7.1). Their replay under torch 2.14 (Triton 3.8.0) differs from the first velocity, at step 0 (`replay-stack-in-vllm-build.json`, both fixtures, P/R and R/R).

   On B200 the same gap came from one op. The strict interim GEMM (`_triton_gemm_fp32` on BF16 operands) is lowered to a TF32 MMA by Triton 3.7.1 and to an FP32 FMA chain by Triton 3.8.0. #894 pins that GEMM to the TF32 MMA, but only on compute capability 10.x. On SM90 the strict path runs the old IEEE dot. It also binds the O, gate-up and down GEMMs to the H3 projection kernels, which B200 runs as interim. So the op that differs on H100 is not known yet.
2. **vLLM-Omni TP 4: P/P and P/R start from different text states.** Of the three start inputs, only `prompt_embeds` differs; start rows and text token tags are equal. The text encoder (Qwen3-VL, TP 4) runs in the engine and is the same in both processes. Its output differs between the observe process (P/P) and the strict process (P/R), while each process repeats its own bits. The recorded encoder settings are the same in both processes.

T14b finds where each one comes from and tests a fix for the first:

- **A. Op trace (failure 1).** Step 0 of `t2i_upscaled` R/R runs on one GPU under each torch build, with the strict pin on and off. It records the digest of every node: the stream before block 0, every block's output, and every node of blocks 0 and 1. Also the PTX instruction mix of the interim GEMM. The first node whose digest differs between the builds is the op to fix.
- **B. Candidate replay (failure 1).** The code below extends the pin to SM90 (candidate). Diffusers runs all 16 arms under torch 2.13 and their strict arms replay under torch 2.14, as in T14. If the pinned GEMM is the only op that differs, the replay is equal.
- **C. Text encoder in four processes (failure 2).** vLLM-Omni TP 4 serves `t2i_upscaled` once per process: observe P/P twice and strict P/R twice, in four processes. A read-only diagnostic records:
  - the input and output digest of every encoder layer, and of every submodule of the first layer;
  - for each row-parallel linear in the first layer, its local product before the all-reduce;
  - for the first 16 all-reduces of the encoder's own TP group (an NCCL all-reduce in vLLM-Omni's `GroupCoordinator`), the digest of the input and of the reduced output;
  - the process state: matmul, cuDNN and SDPA flags, preferred BLAS library, NCCL version, environment variables, and the encoder group (class, size, backend).

  This tells whether two observe processes already differ (process-to-process) or only observe and strict do (something the strict install changes). It also shows where the encoder first differs: a GEMM, the all-reduce, or attention.

## Code

Head: `diag/h3-image-t14b` at `24b57ee3ca06933874186eddf251938dc34fe470` (tree `31c4197275343c0ff39b278dde526543be22d757`, `reference/tree.txt`). It is T14's head `41ad5617c` plus five commits:
- `9889879ff`, the candidate: `_bf16_tf32_mma_applies` also returns True on compute capability 9.x, so the interim GEMM names the Hopper TF32 MMA (`wgmma ... .tf32`). Its test runs on SM90 too.
- `764f43499`, the diagnostic: `h3_image_encoder_diag.EncoderDiag`, two worker methods, and `h3_image_final_e2e.py vllm` calling them when `RLK_DIAG_ENCODER=1`. Without the variable nothing changes.
- `53096d1b7`: the diagnostic records an environment value that holds a path as `<path>`.
- `c5b1f752d`: the diagnostic records the all-reduces of the encoder's own group. The encoder reduces there, not through vLLM's TP communicator.
- `24b57ee3c`: the diagnostic counts encoder forwards at the token embedding. vLLM-Omni calls `text_encoder.encode_ids`, which bypasses the encoder module's own `__call__`, so without this nothing was recorded per call.

This branch is for this diagnosis only; it is not a PR.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git diag/h3-image-t14b
git rev-parse FETCH_HEAD        # must be 24b57ee3ca06933874186eddf251938dc34fe470
git worktree add --detach <W14B> FETCH_HEAD
git worktree add --detach <W14BV> FETCH_HEAD
git -C <W14B> rev-parse HEAD^{tree}    # must be 31c4197275343c0ff39b278dde526543be22d757
```

Use two worktrees of the same commit:
- `<W14B>` is built with `<E1>` (torch 2.13) and runs Diffusers and the 2.13 trace;
- `<W14BV>` is built with `<VO>` (torch 2.14) and runs vLLM-Omni, the replay and the 2.14 trace.

Build on the allocated H100 node, because the build targets the visible GPU. Use detached clean worktrees and change no file.

## Environment and weights

Nothing new. T14b reuses what T14 used (no SGLang):

| `t14b.sh` variable | What | From |
|---|---|---|
| `E1` | torch 2.13 build env | T6 (`<E1>`) |
| `V` | Diffusers `875373ac` venv | T13-a (`<V>`) |
| `VO` | vLLM-Omni `6039984e` venv | T13-b (`<VO>`) |
| `IMG` | MiniMax-H3-Image download | T6 (`<IMG>`) |
| `IMGV` | vLLM-Omni serving view of `IMG` | T13-b (`<IMGV>`) |
| `CKPT` | MiniMax-H3 checkpoint (text encoder) | T4 (`<CKPT>`) |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W14B`, `W14BV` | the two worktrees above | this task |
| `OUT` | `<OUT>/T14b` (a new folder; T14's stays as it is) | this task |
| `THIS_DIR` | this folder | this task |

**Never set `PYTORCH_CUDA_ALLOC_CONF`**, in particular not `expandable_segments:True`. `t14b.sh` unsets it. No NCCL variables are needed.

## Hardware and time

**One node with 4 idle H100**, exclusive.

| Stage | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| `build` | `_C`, torch 2.13 | (same) | `_C`, torch 2.14 | (same) |
| `encoder` | vLLM-Omni TP 4, one request per process: observe-1, strict-1, observe-2, strict-2 | (same) | (same) | (same) |
| `diffusers` | Diffusers, all 16 arms (torch 2.13, candidate) | | | tests in both venvs |
| `replay`, `trace` | Diffusers strict arms replayed in torch 2.14 | op trace, torch 2.13, pin on then off | op trace, torch 2.14, pin on then off | |
| `compare` | CPU: `summary.json` | | | |

**Memory.** B200 peaked at 85,778 MiB per GPU (`reference/b200/peak-memory.txt`). On H100, same as T14 or less: one vLLM-Omni process at a time (T14: 87 GiB per GPU), Diffusers on one GPU (T14: 74 GiB), and each op trace holds one strict transformer on one GPU (below the Diffusers peak).

**Time.** B200 took 84 min (`reference/b200/phases.txt`): build 2.5 min, encoder 23 min, Diffusers 40 min, replay and trace 20 min. In T14, H100 ran the Diffusers stage in about 1 h and the replay in about 23 min. Expect about 2 h; ask for `--time=04:00:00` (16 GPU-hours).

## Commands

```bash
export W14B=<W14B> W14BV=<W14BV> OUT=<OUT>/T14b THIS_DIR=<THIS_DIR>
export IMG=<IMG> IMGV=<IMGV> CKPT=<CKPT> E1=<E1> V=<V> VO=<VO> CUDA13=<CUDA13>
mkdir -p $OUT
bash $THIS_DIR/t14b.sh > $OUT/T14b.log 2>&1
```

To resume after a failure, run only the remaining stages, for example `STAGES="trace compare" bash $THIS_DIR/t14b.sh`. The stages are `build encoder diffusers replay trace compare`.

## Expected

The B200 values are in `reference/b200/`: `summary.json`, `exits.txt`, `ext.txt`, `tests.summary`, `phases.txt`, `peak-memory.txt`, `dirty.txt`, and each encoder run's diagnostic as `c/<name>-diag-encoder.json` (16 all-reduces per rank). On B200 (compute capability 10.x) both failures are absent, so the B200 run shows what "no difference" looks like.

- **Build.** `ext.txt` has two lines `... ext True h3-cuda-strict-v1 <torch> triton <version>`: 2.13.0+cu130 with Triton 3.7.1, and 2.14.0+cu130 with Triton 3.8.0.
- **Exits.** Every line of `exits.txt` ends `exit=0`:
  - the four `encoder-*` runs;
  - `diffusers` and `replay-stack-in-vllm-build`;
  - the four `trace` runs;
  - `compare`.

  `tests.summary` reports no failures in either venv. The pin test runs on H100 (it is skipped on neither SM90 nor SM100).
- **Nothing here is a gate.** `summary.json` holds the findings; send it with everything below:
  - `A_op_trace`: for pin on and pin off, whether the two builds give the same velocity and the first node that differs. Also the interim GEMM's PTX in each build (`wgmma` kinds, `fma.rn.f32` count). On B200: pin on, equal; pin off, the first differing node is `refiner.0`, and the interim GEMM is a TF32 MMA (`tcgen05 ... kind::tf32`) with the pin and an FMA chain without it, with a different `fma.rn.f32` count in each build.
  - `B_candidate_replay`: whether each Diffusers strict arm replays equal in torch 2.14, and whether the Diffusers repeats are equal. On B200 all are true.
  - `C_encoder`: `prompt_embeds` of the four processes. For each pair (observe-1 vs observe-2, strict-1 vs strict-2, observe-1 vs strict-1) it gives:
    - the first encoder record that differs (module, call, and which of `in` / `partial` / `out`);
    - the number of all-reduces recorded in each process (16 is expected) and the first one whose `in` or `out` differs;
    - the process-state fields that differ.

    If `partial` is equal and the all-reduce's `out` differs, the difference is in the reduce. On B200 all four `prompt_embeds` are equal.

## Sending results back

Add `results/T14b/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `T14b.log`, `summary.json`, `compare.log`;
- `exits.txt`, `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `host-memory.txt`, `build-213.log`, `build-214.log`, `pytest-*-venv.txt` and `tests.summary`;
- `op-*.json` and `op-*.log`;
- `replay-stack-in-vllm-build.json` and `.log`, `diffusers.log`, and every `diffusers/arms/*.json`;
- for each of the four encoder runs, `c/<name>.log`, `c/<name>/diag-encoder-*.json`, `c/<name>/process-*.json` and `c/<name>/arms/*.json`.

Leave out every `.safetensors`, `.pt` and `bundles/`, but list each one with its size in `results/T14b/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included. The diagnostic records environment variables: check `diag-encoder-*.json` in particular. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
