# H100 handoff T14d: the text-encoder fix for T14 (#895) failure 2, on one node of 4 H100 (2026-12-05)

## Why

T14 failure 2: on H100, `vllm_omni_tp4` "P/P = P/R" was false for both fixtures. The observe (P/P) and strict (P/R) processes encoded the same prompt to different text states. T14b (`results/T14b/`) recorded the vLLM-Omni TP 4 text encoder, layer by layer and rank by rank, in four processes. Compared on all four ranks:

- strict-1 and strict-2 are equal on every rank;
- the observe processes first differ at the input of layer 0's `o_proj`, which is the attention output. Between observe-1 and observe-2 it differs on rank 0 only. Ranks 1–3 give the same output in both observe processes, but not the strict one;
- the encoder group's all-reduces are reproducible: every time all four ranks fed the same inputs in two processes, the outputs were equal;
- on B200 (T14b's `reference/b200/`), all four processes are equal on every rank.

vLLM-Omni `6039984e` runs this attention with cuDNN SDPA by default (`MiniMaxH3Qwen3VLEncoder.cudnn_sdp`). Its own comment says cuDNN "picks its execution plan per process, so a request can encode to slightly different states after a restart". T14's reports show it on. The process state T14b recorded differs between observe and strict only in free GPU memory: 59.9 GiB per GPU in observe, 11.7 GiB in strict, which loads the strict transformer first.

The fix turns the text encoder's cuDNN SDPA off, with vLLM-Omni's own switch (`text_encoder_cudnn_sdp`), so the encoder uses PyTorch's other SDPA backends. `final_e2e` refuses to run the vLLM stage unless every rank reports it off.

T14d runs T14b's encoder stage again with the fix:

- **Setting.** Every rank of every process reports `text_encoder_cudnn_sdp` false, and cuDNN SDPA was off at the encoder's first forward.
- **Equality.** All four processes give the same `prompt_embeds`, and on every rank the same encoder records and all-reduces.
- **Cost.** How far the states move from T14b's (cuDNN SDPA on) and from T14b's Diffusers reference encoder (`cost.py`), if T14b's output folder is still on the node. vLLM-Omni's comment calls it "a small cost in agreement with the reference".
- **Tests.** The final_e2e and encoder-diagnostic tests in the vLLM-Omni venv.

The cross-build replay (failure 1) is T14c, not T14d.

## Code

Head: `diag/h3-image-t14d` at `969b2374f2321510ccb5fbe2c3774ab62f5349f9` (tree `1a19cfd7307ae50920e1e53e7ebb8399dd996a7e`, `reference/tree.txt`). It is T14c's head `8c996fbe2` (T14b's diagnostics plus the FP32 merge fix) plus one commit:
- `969b2374f`, `fix(minimax_h3_image): run the vLLM-Omni text encoder off cuDNN SDPA in final_e2e`. The same change is proposed for #895's branch.

This branch is for this check only; it is not a PR.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git diag/h3-image-t14d
git rev-parse FETCH_HEAD        # must be 969b2374f2321510ccb5fbe2c3774ab62f5349f9
git worktree add --detach <W14D> FETCH_HEAD
git -C <W14D> rev-parse HEAD^{tree}    # must be 1a19cfd7307ae50920e1e53e7ebb8399dd996a7e
```

One worktree, built with `<VO>` (torch 2.14) on the allocated H100 node, because the build targets the visible GPU. Use a detached clean worktree and change no file.

## Environment and weights

Nothing new. T14d reuses what T14b's encoder stage used:

| `t14d.sh` variable | What | From |
|---|---|---|
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14) | T13-b (`<VO>`) |
| `IMGV` | vLLM-Omni serving view of the MiniMax-H3-Image download | T13-b (`<IMGV>`) |
| `CKPT` | MiniMax-H3 checkpoint (text encoder) | T4 (`<CKPT>`) |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W14D` | the worktree above | this task |
| `OUT` | `<OUT>/T14d` (a new folder) | this task |
| `THIS_DIR` | this folder | this task |
| `T14B_OUT` | optional: T14b's output folder on this node, `<OUT>/T14b` (its `bundles/` and `c/*/arms/*.start.safetensors`), for the cost | T14b |

If T14b's folder is gone, leave `T14B_OUT` unset: the cost then has only T14d's own pairs.

**Never set `PYTORCH_CUDA_ALLOC_CONF`**, in particular not `expandable_segments:True`. `t14d.sh` unsets it. No NCCL variables are needed.

## Hardware and time

**One node with 4 idle H100**, exclusive. All four GPUs take part in each encoder process.

| Stage | GPUs | What |
|---|---|---|
| `build` | 0, 1 | `_C`, torch 2.14 |
| `tests` | 0 | final_e2e and encoder-diagnostic tests |
| `encoder` | 0–3 | four processes, one after the other: observe P/P, strict P/R, observe P/P, strict P/R |
| `cost`, `compare` | CPU | `cost.json`, `summary.json` |

**Memory.** As T14b's encoder stage: at most 84,451 MiB per GPU on H100 (B200: 85,778 MiB, `reference/b200/peak-memory.txt`).

**Time.** T14b on H100 took 5 min for the build and 32 min for the encoder stage. Expect about 45 min and ask for `--time=01:30:00` (6 GPU-hours). On B200 T14d took 26 min: build 129 s, tests 69 s, encoder stage 1,337 s (`reference/b200/phases.txt`).

## Commands

```bash
export W14D=<W14D> OUT=<OUT>/T14d THIS_DIR=<THIS_DIR>
export IMGV=<IMGV> CKPT=<CKPT> VO=<VO> CUDA13=<CUDA13>
export T14B_OUT=<OUT>/T14b    # only if T14b's output folder is still there
mkdir -p $OUT
bash $THIS_DIR/t14d.sh > $OUT/T14d.log 2>&1
```

To resume after a failure, run only the remaining stages, for example `STAGES="cost compare" bash $THIS_DIR/t14d.sh`. The stages are `build tests encoder cost compare`.

If an `encoder-*` run exits 1 with `FileNotFoundError` in `multiprocessing ... SemLock._rebuild` before the model loads, vLLM-Omni's workers lost the parent's shared-memory semaphore (on B200 this happened once on a node shared with other jobs). Move `$OUT/c` and `$OUT/exits.txt` aside and run `STAGES="encoder cost compare"` again; report it.

## Expected

The B200 values are in `reference/b200/` (dry run of this exact commit: all exits 0, worktree clean, `cudnn_sdpa_off_everywhere` and `all_four_processes_equal_on_every_rank` true). B200 was already equal in T14b, so its run shows the harness and the setting working, not the fix. H100 is where the fix is tested.

B200 cost: turning cuDNN SDPA off changed 1,354,632 of 1,602,560 elements of `prompt_embeds` (largest 7.0, mean 0.021, against values up to about 15,000). Against the Diffusers reference, 1,379,140 elements differ with cuDNN SDPA on (mean 0.0228) and 1,378,777 with it off (mean 0.0226).

- **Build.** `ext.txt` has one line `ext True h3-cuda-strict-v1 2.14.0+cu130 triton 3.8.0`.
- **Exits.** Every line of `exits.txt` ends `exit=0`: the four `encoder-*` runs, `cost` and `compare`. `tests.summary` has `pytest vllm-omni-venv exit=0`.
- **`summary.json`**, the result:
  - `cudnn_sdpa_off_everywhere` true: in `setting`, every process has `text_encoder_cudnn_sdp` [false, false, false, false] and `cudnn_sdpa_at_first_forward` [false, false, false, false];
  - `all_four_processes_equal_on_every_rank` true: every pair has `prompt_embeds_equal` true, and on every rank `first_differing_record` null and `differing_all_reduces` empty (T14b on H100: observe vs strict and observe-1 vs observe-2 differed at `text_model.layers.0.self_attn.o_proj`).
  - `cost`: the pairs "t14d … vs t14b …" show how far the states moved when cuDNN SDPA was turned off; "… vs reference (Diffusers bundle)" shows each against the reference encoder, cuDNN SDPA on (t14b) and off (t14d). Report the numbers as they are.

If any pair still differs, `first_differing_record` names the first module per rank. Report it as it is.

## Sending results back

Add `results/T14d/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `T14d.log`, `summary.json`, `compare.log`, `cost.json`, `cost.log`;
- `exits.txt`, `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `host-memory.txt`, `build.log`, `pytest-vllm-omni-venv.txt` and `tests.summary`;
- `c/*.log`, and per process `c/<name>/diag-encoder-*.json`, `c/<name>/process-*.json` and `c/<name>/arms/*.json`.

Leave out every `.safetensors`, `.pt` and `bundles/`, but list each one with its size in `results/T14d/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
