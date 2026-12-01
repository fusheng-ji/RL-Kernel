# H100 handoff T14: `final_e2e_h3_image_cuda` (#895) on one node of 4 H100 (2026-12-01)

## Why

#895 is the RFC #738 row `final_e2e_h3_image_cuda`. It runs MiniMax-H3-Image end to end through three production runtimes on two fixtures:
- **Diffusers** `875373ac`, one GPU;
- **SGLang** `7716b0de`, one GPU per process;
- **vLLM-Omni** `6039984e`, DiT TP4 + text-encoder TP4.

The two fixtures are `t2i_upscaled` (T2I, 4,383 rows) and `edit_two_refs` (edit with two references, 17,203 rows).

Every runtime serves four arms, each twice:
- **P/P:** the runtime's own preprocessing and its own transformer (observe);
- **P/R:** the runtime's own preprocessing and the RL-Kernel strict transformer;
- **R/P:** the reference start bundle and the runtime's transformer;
- **R/R:** the reference start bundle and the strict transformer.

`merge --profile vllm-omni-tp4` gates the run and seals it into one artifact; `verify` rechecks it in a second process. The gate checks five things:
- every arm is complete and well-formed;
- the repeats are equal;
- the inputs are matched across arms;
- the strict arms replay bit for bit on the stack (and across the torch 2.13 / 2.14 builds);
- the three runtimes' R/R arms are equal.

On B200 the gate and verify pass, with every working GPU limited to the free memory of an H100 card (`reference/b200/`).

H100 matters for two reasons:
- **On SM90 the strict path binds rows that B200 runs as interim.** These are the head projection (`video_output_projection_fp32`), `proj_in` (`video_input_projection_fp32`) and the O, gate-up and down GEMMs (`h3_attention_o_gemm`, `h3_ffn_gate_up_gemm`, `h3_ffn_down_gemm`), as in T13. The B200 seal records all of them as `"status": "interim"`.
- **This is the first time the three runtimes run side by side on one H100 node.** T13-a, -b and -c ran them one at a time.

## Code

Head: `feat/h3-image-final-e2e` at `41ad5617c9ac0fd8b587207ac28e7da22c3dbb46` (tree `18fe9d58a8b61c00113b8e51a755329747eec288`, `reference/tree.txt`). This is #895 plus one tool commit: `--master-port` for the SGLang subcommand. On B200, two SGLang processes started together both took SGLang's default port 30005, and one of them failed with `EADDRINUSE`. `t14.sh` gives each lane its own port.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-image-final-e2e
git rev-parse FETCH_HEAD        # must be 41ad5617c9ac0fd8b587207ac28e7da22c3dbb46
git worktree add --detach <W14> FETCH_HEAD
git worktree add --detach <W14V> FETCH_HEAD
git -C <W14> rev-parse HEAD^{tree}    # must be 18fe9d58a8b61c00113b8e51a755329747eec288
```

Use two worktrees of the same commit: `t14.sh` builds `_C` in `<W14>` with `<E1>` (torch 2.13, for Diffusers and SGLang) and in `<W14V>` with `<VO>` (torch 2.14, for vLLM-Omni). Build on the allocated H100 node; the build targets the visible GPU. Detached clean worktrees, change no file.

## Environment and weights

Nothing new. T14 reuses what T13 left on the H100 cluster:

| `t14.sh` variable | What | From |
|---|---|---|
| `E1` | torch 2.13 build env | T6 (`<E1>`) |
| `V` | Diffusers `875373ac` venv | T13-a (`<V>`) |
| `V13C` | SGLang `7716b0de` venv with sgl-fa3 | T13-c (`<V13c>`) |
| `VO` | vLLM-Omni `6039984e` venv | T13-b (`<VO>`) |
| `IMG` | MiniMax-H3-Image download | T6 (`<IMG>`) |
| `IMGV` | vLLM-Omni serving view of `IMG` | T13-b (`<IMGV>`) |
| `M` | SGLang model folder | T13-c (`<M>`) |
| `CKPT` | MiniMax-H3 checkpoint (text encoder) | T4 (`<CKPT>`) |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W14`, `W14V` | the two worktrees above | this task |
| `OUT` | `<OUT>/T14` | this task |
| `THIS_DIR` | this folder | this task |

**Never set `PYTORCH_CUDA_ALLOC_CONF`**, and in particular not `expandable_segments:True`. The strict TP collective shares its staging buffer by CUDA IPC, which fails on expandable segments (T12). `t14.sh` unsets it. No NCCL variables are needed: nothing crosses nodes.

## Hardware and time

**One node with 4 idle H100**, exclusive. The node needs no second node.

`t14.sh` runs in three phases:

| Phase | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| A | Diffusers, all 16 arms | SGLang lane `t2i_upscaled` (8 processes) | SGLang lane `edit_two_refs` (8 processes) | the new test file in the three venvs |
| B | vLLM-Omni TP4: observe (P/P, R/P) x2, then strict (P/R, R/R) x2 | (same) | (same) | (same) |
| C | replay of the SGLang strict arms (stack, torch 2.13) | replay of the vLLM-Omni strict arms on `Grid(1, 1)` (torch 2.14) | the Diffusers strict arms in the vLLM-Omni build (torch 2.14) | the stack's VAE decode of every engine arm |

Then, on the CPU: merge (gate and seal), verify, and `start_diff.py`.

**Memory per GPU on B200, with ballast leaving 93.00 GiB free per card** (`reference/b200/memory-and-time.txt`):
- Diffusers: 74.1 GiB;
- SGLang: 90.5 GiB on the T2I lane, 91.7 GiB on the edit lane;
- vLLM-Omni TP4: 87.3 GiB per GPU.

Nothing ran out of memory. The SGLang edit lane leaves 1.3 GiB on the B200 run, the least of any GPU. An out-of-memory error on H100 is the main finding: send it with `smi.csv` and the log.

**Host memory.** Each SGLang process pins about 61 GiB of host memory (T13-c), so the two lanes together need about 125 GiB. If the node has less, run `SGL_LANES=1 bash t14.sh`: both lanes then run one after the other on GPU 1, and phase A takes about 2 h longer.

**Time.** On B200 the whole run took 95 min. The SGLang edit lane dominates phase A at 72 min; the T2I lane took 41 min. Estimate about 3 h on H100 and ask for `--time=05:00:00`. Budget: one node, 5 hours, 20 GPU-hours.

## Commands

From `<W14>` on the allocated node (any directory works; the script changes into each worktree itself):

```bash
export W14=<W14> W14V=<W14V> OUT=<OUT>/T14 THIS_DIR=<THIS_DIR>
export IMG=<IMG> IMGV=<IMGV> M=<M> CKPT=<CKPT>
export E1=<E1> V=<V> V13C=<V13c> VO=<VO> CUDA13=<CUDA13>
bash <THIS_DIR>/t14.sh > <OUT>/T14.log 2>&1
```

To resume after a failure, run only the remaining stages: for example `STAGES="replay merge" bash <THIS_DIR>/t14.sh`. Each stage reads the files of the stages before it. The stages are `build test diffusers sglang vllm replay merge`.

## Expected

The B200 values are in `reference/b200/`.

- **Builds.** All three lines of `ext.txt` read `ext True h3-cuda-strict-v1`: torch `2.13.0+cu130` for the Diffusers and SGLang venvs, `2.14.0+cu130` for vLLM-Omni (`reference/b200/ext.txt`).
- **Tests.** `tests.summary` shows `42 passed` in each of the three venvs (B200: 42 passed, about 60 s each).
- **Exits.** Every `*.exit` reads 0: `diffusers`, the 16 `sglang-*` lines, `vllm-tp4-observe`, `vllm-tp4-strict`, the three replays, `decode`, `merge`, `verify` and `start_diff`.
- **Gate.** `merge.log` ends `gate True seal <digest>`; `final.json` has `gate.ok` true and `profile` `vllm-omni-tp4`. The seal digest depends on the hardware and differs from B200 (`314742dc37c6b4f3…`). Within `gate`:
  - `missing_arms` is empty for both fixtures in `fixtures` and in `topology_fixtures`;
  - every `matched_inputs`, `observe_repeats`, `strict_repeats`, `pr_replay` and `rr_across_runtimes` entry is true, with `first_drift` null;
  - every `topology_replays` entry has `equal` true with calls `[0..5]`;
  - every entry in `arms` and `topology_arms` has `ok` true.
- **Verify.** `verify.log` ends `verify True`; `verify.json` has `ok`, `gate_ok`, `gate_recomputed_equal`, `bundles_ok`, `rehash_ok` and `seal_ok` true, and all 48 `rehash` lists are empty.
- **Rows bound on SM90.** In the strict arms' provenance, the five rows listed under Why change from `"status": "interim"` (B200) to `"row"`. Report any of them that stays `interim`, and any other row whose status differs from B200 (`reference/b200/final.json`); neither fails this task.
- **Reported, not gates:**
  - the transformer seconds per arm in `final.json` `timing` (B200 R/R, repeat 1: Diffusers 39.7 s / 507.7 s, SGLang 40.5 s / 497.9 s, vLLM-Omni TP4 12.0 s / 165.2 s for T2I / edit);
  - `starts.json` from `start_diff.py`: each runtime's own preprocessing against the R bundle;
  - the charts in `charts/`.

## Sending results back

Add `results/T14/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `T14.log`;
- every `*.exit`, `*.log` and `*.json` at the top of `<OUT>/T14`;
- `tests.summary`, `pytest-*-venv.txt`, `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `host-memory.txt`;
- `charts/`;
- `diffusers/process.json`, `sglang/process-*.json`, `vllm_omni_tp4/process-*.json` and the `arms/*.json` of `diffusers/`, `sglang/` and `vllm_omni_tp4/` (16 records each on B200).

Leave out the `.pt` and `.safetensors` tensors and `bundles/`, but list them with their sizes in `results/T14/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included; check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
