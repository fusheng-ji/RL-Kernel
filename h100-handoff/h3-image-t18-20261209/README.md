# H100 handoff T18: `final_e2e_h3_image_cuda` (#895) at its head with both T14 fixes (2026-12-09)

## Why

T14 ran #895 on one node of 4 H100 at `41ad5617c`. The row gate was false on two entries (`results/T14/`, `SUMMARY.md`):

1. `rr_across_runtimes`: the Diffusers stack loop replayed in the torch 2.14 build drifted from step 0.
2. `vllm_omni_tp4` matched inputs "P/P = P/R" was false.

T14b found the two causes:

1. The FP32 PDD head projection merged its chunk partials with `tl.sum`, whose order on SM90 differs between Triton 3.7.1 and 3.8.0.
2. The vLLM-Omni text encoder ran cuDNN SDPA, whose plan cuDNN picks per process.

Each fix was then checked on H100 on its own branch: T14c (merge order) and T14d (text encoder). T16 ran both with the strict arms on FA4, and its row gate was true.

#895 now carries both fixes: `e5ed9fd96` (text encoder) and `34af49455` (merge order, a cherry-pick of `8c996fbe2`). Their files are byte-identical to T16's tree, apart from the lines that add FA4. **T18 is T14 again at this head:**
- strict arms on `h3_full`, as in T14;
- the same runner, venvs, fixtures and gate profile.

The row gate should now be true on H100.

## Code

Head: `feat/h3-image-final-e2e` at `34af49455b7a26a8e556eed825c8392ba3f6c1d8` (tree `382b5dbece43e14168268d70ec6188dbd210f6be`, `reference/tree.txt`). It is T14's `41ad5617c` plus the two fix commits.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-image-final-e2e
git rev-parse FETCH_HEAD        # must be 34af49455b7a26a8e556eed825c8392ba3f6c1d8
git worktree add --detach <W18> FETCH_HEAD
git worktree add --detach <W18V> FETCH_HEAD
git -C <W18> rev-parse HEAD^{tree}    # must be 382b5dbece43e14168268d70ec6188dbd210f6be
```

As in T14:
- Use two worktrees of the same commit.
- `t18.sh` builds `_C` in `<W18>` with `<E1>` (torch 2.13, for Diffusers and SGLang) and in `<W18V>` with `<VO>` (torch 2.14, for vLLM-Omni).
- Build on the allocated H100 node: the build targets the visible GPU.
- Keep both worktrees detached and clean; change no file.

## Environment and weights

Nothing new: T14's environment, unchanged.

| `t18.sh` variable | What | From |
|---|---|---|
| `E1` | torch 2.13 build env | T6 (`<E1>`) |
| `V` | Diffusers `875373ac` venv | T13-a (`<V>`) |
| `V13C` | SGLang `7716b0de` venv with sgl-fa3 | T13-c (`<V13c>`) |
| `VO` | vLLM-Omni `6039984e` venv | T13-b (`<VO>`) |
| `IMG`, `IMGV`, `M`, `CKPT`, `CUDA13` | as in T14 | T6, T13-b, T13-c, T4 |
| `W18`, `W18V` | the two worktrees above | this task |
| `OUT` | `<OUT>/T18` | this task |
| `THIS_DIR` | this folder | this task |
| `T14OUT` | optional: `results/T14` of `handoff/h100-h3-image-results-20261123` (its `final.json`) | T14 |

**Never set `PYTORCH_CUDA_ALLOC_CONF`**, in particular not `expandable_segments:True`. The strict TP collective shares its staging buffer by CUDA IPC, which fails on expandable segments (T12). `t18.sh` unsets it. No NCCL variables are needed.

## Hardware and time

**One node with 4 idle H100**, exclusive. The phases are T14's: Diffusers on GPU 0, the two SGLang lanes on GPUs 1-2 and the tests on GPU 3; then vLLM-Omni TP4; then the replays and decode. The run ends on the CPU with merge, verify, `start_diff.py` and, with `T14OUT` set, `vs_t14.py`. Phase times on B200 (`reference/b200/memory-and-time.txt`): A 73 min (SGLang edit lane), B 25 min (vLLM-Omni), C 20 min (replays).

**Memory per GPU on B200, with ballast leaving 93.00 GiB free per card** (`reference/b200/memory-and-time.txt`): Diffusers 74.1 GiB; SGLang 90.5 GiB on the T2I lane and 90.9 GiB on the edit lane; vLLM-Omni TP4 87.3 GiB per GPU (T14 on B200: the same within 0.8 GiB). Nothing ran out of memory. As in T14, an out-of-memory error on H100 is the main finding: send it with `smi.csv` and the log.

**Host memory.** As in T14: about 125 GiB for the two SGLang lanes. With less, run `SGL_LANES=1`.

**Time.** On B200 the run took 120 min; T14 on H100 took about 2.4 h (146 min). Ask for `--time=05:00:00`. Budget: one node, 5 hours, 20 GPU-hours.

## Commands

```bash
export W18=<W18> W18V=<W18V> OUT=<OUT>/T18 THIS_DIR=<THIS_DIR> T14OUT=<results>/T14
export IMG=<IMG> IMGV=<IMGV> M=<M> CKPT=<CKPT>
export E1=<E1> V=<V> V13C=<V13c> VO=<VO> CUDA13=<CUDA13>
bash <THIS_DIR>/t18.sh > <OUT>/T18.log 2>&1
```

To resume after a failure, run only the remaining stages, e.g. `STAGES="replay merge" bash <THIS_DIR>/t18.sh`. The stages are `build test diffusers sglang vllm replay merge`.

## Expected

The B200 values are in `reference/b200/`.

- **Builds.** All three lines of `ext.txt` read `ext True h3-cuda-strict-v1`: torch `2.13.0+cu130` for the Diffusers and SGLang venvs, `2.14.0+cu130` for vLLM-Omni.
- **Tests.** `tests.summary` shows `43 passed` (B200, about 60 s each; one more than T14, the vLLM-Omni text-encoder test from `e5ed9fd96`) in each of the three venvs (T14 on H100: 42 passed).
- **Exits.** Every `*.exit` reads 0: `diffusers`, the 16 `sglang-*` lines, `vllm-tp4-observe`, `vllm-tp4-strict`, the three replays, `decode`, `merge`, `verify`, `start_diff` and `vs_t14`.
- **Gate.** `merge.log` ends `gate True seal <digest>`, and `final.json` has `gate.ok` true and `profile` `vllm-omni-tp4`. The seal digest depends on the hardware (B200: `26816d3b19162d81…`). Within `gate`:
  - `missing_arms` is empty for both fixtures, in `fixtures` and in `topology_fixtures`.
  - Every `matched_inputs`, `observe_repeats`, `strict_repeats`, `pr_replay` and `rr_across_runtimes` entry is true, with `first_drift` null. On H100 these are the two T14 failures: `rr_across_runtimes` (the Diffusers stack loop in the torch 2.14 build) and `vllm_omni_tp4` "P/P = P/R".
  - Every `topology_replays` entry has `equal` true with calls `[0..5]`.
  - Every entry in `arms` and `topology_arms` has `ok` true.
- **Verify.** `verify.log` ends `verify True`; `verify.json` has `ok`, `gate_ok`, `gate_recomputed_equal`, `bundles_ok`, `rehash_ok` and `seal_ok` true, and all 48 `rehash` lists are empty.
- **Process settings.** In `vllm_omni_tp4/process-*.json`, every rank's `text_encoder_cudnn_sdp` is false. The vLLM stage refuses to run otherwise.
- **Reported, not gates:**
  - **`vs-t14.json`** (with `T14OUT`): every arm's final rows and decoded image against T14's on the same hardware. On B200, against T14's B200 run (`reference/b200/vs-t14.json`), 40 of 48 arms are equal. The 8 that differ are vLLM-Omni P/P and P/R: their prompt embeddings come from the text encoder, now off cuDNN SDPA. The vLLM-Omni R/P and R/R arms, which take the bundle's embeddings, are equal. On H100, expect:
    - the runtimes' own transformers equal (Diffusers and SGLang P/P and R/P, vLLM-Omni R/P);
    - vLLM-Omni P/P and P/R different (text encoder);
    - the other strict arms (Diffusers and SGLang P/R and R/R, vLLM-Omni R/R) possibly different. On B200 the head projection runs the interim path, which the merge-order fix does not touch. On SM90 it runs the FP32 projection whose merge order changed, so these arms may move once against T14. That is expected, not a failure; report which ones moved.
  - **Rows bound on SM90** in the strict arms' provenance, as in T14.
  - **Time:** the transformer seconds per arm in `final.json` `timing`. T14 on H100, R/R repeat 1, T2I / edit: Diffusers 40.3 s / 654.2 s, SGLang 41.2 s / 605.3 s, vLLM-Omni TP4 14.3 s / 186.0 s.
  - `starts.json` from `start_diff.py`.

## Sending results back

Add `results/T18/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `T18.log`;
- every `*.exit`, `*.log` and `*.json` at the top of `<OUT>/T18`, including `vs-t14.json`;
- `tests.summary`, `pytest-*-venv.txt`, `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `host-memory.txt`;
- `diffusers/process.json`, `sglang/process-*.json`, `vllm_omni_tp4/process-*.json` and the `arms/*.json` of `diffusers/`, `sglang/` and `vllm_omni_tp4/`.

Leave out the `.pt` and `.safetensors` tensors and `bundles/`, but list them with their sizes in `results/T18/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
