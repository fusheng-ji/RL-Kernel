# H100 handoff T17b: why T17's rollout differs from T15's, on one node of 4 H100 (2026-12-08)

## Why

T17 passed every gate except one: `rollout-vs-t15.json` has `ok` false. Each of T17's four rollout captures differs from T15's. The first differing tensor is `prompt_embeds`, the text encoder's output, and everything after it differs too. The inputs are the same in both runs (layouts, text token hashes and seeds in `rollout.json`). On B200 the same two heads gave equal captures.

The text encoder is vLLM-Omni's Qwen3-VL encoder, and it runs its attention with cuDNN SDPA. cuDNN picks its plan per process, so two processes can encode the same prompt to different bytes. T14b showed this on H100: ranks with different free memory chose different plans. T15 and T17 ran in different jobs on different nodes. Neither tree changes the text encoder, and neither turns cuDNN SDPA off: that fix (`text_encoder.cudnn_sdp=False`) is on the final-E2E branch only.

T17b tests the claim directly. With cuDNN SDPA off in the text encoder, the two trees' rollouts must be equal tensor for tensor, `prompt_embeds` included, in every process and on either pair of GPUs.

## Code

Nothing new is built or installed. T17b runs T17's two built worktrees:

| Variable | Worktree | Head |
|---|---|---|
| `W17` | T17's head, built by T17 | `feat/h3-image-grid-speed` `95039b3eb3c412479d44b047577b5fccd7282f1d` |
| `W15` | T15's head, built by T15 | `feat/h3-image-perf-closeout` `1a593a2468bcc3e75f2d2b3f60649a8780f1c0c7` |

`t17b.sh` checks both heads and that each tree imports its own built extension. Use them as they are and change no file.

`encoder_rollout.py` runs each tree's own `tools/validation/models/h3_image_rl_components.py rollout` with T17's arguments. It changes one thing: every vLLM-Omni engine is built with `additional_config["text_encoder_cudnn_sdp"]` set. That is vLLM-Omni's own knob, and the pipeline copies it to `text_encoder.cudnn_sdp` on every rank. The script also records each rank's readback of that flag from the tool's own `rlk_h3_image_report` call, in `encoder.json` beside the capture.

## Environment

| `t17b.sh` variable | What | From |
|---|---|---|
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, vLLM 0.33) | T13-b |
| `IMG` | MiniMax-H3-Image download | T6 |
| `IMGV` | vLLM-Omni serving view of `IMG` | T13-b |
| `W17`, `W15` | the two built worktrees above | T17, T15 |
| `T17OUT`, `T15OUT` (optional) | T17's and T15's results folders, if their `rr-h3_full/rollout-strict-a/tensors.pt` are still on disk | T17, T15 |
| `OUT` | `<OUT>/T17b` | this task |
| `THIS_DIR` | this folder. The prompts are T17's: `../h3-image-t17-20261208/reference/train.parquet` | this task |

**Never set `PYTORCH_CUDA_ALLOC_CONF`.** `t17b.sh` unsets it. No NCCL variables are needed.

## Hardware and time

**One node with 4 idle H100**, exclusive. Each rollout is T17's `rollout-strict-a`: 4 prompts × 4 samples, DiT TP 2, text encoder TP 2, strict, `--keep-steps`.

| Stage | GPU 0, 1 | GPU 2, 3 |
|---|---|---|
| `off`, `h3_full`, round 1 | `W15` | `W17` |
| `off`, `h3_full`, round 2 | `W17` | `W15` |
| `off`, `fa4`, rounds 1 and 2 | as for `h3_full` | |
| `on` (control) | `W15`, `h3_full` | `W17`, `h3_full` |
| `compare` | CPU | |

That is 10 rollouts, 2 at a time. **Time:** 35 min on B200 (`reference/b200/phases.txt`). Expect about 1.5x that on H100, since T17's `rr` stage took about 1.5x as long on H100, so about 55 min. Ask for `--time=02:00:00`. Budget: one node, 2 hours, 8 GPU-hours.

## Commands

```bash
export W17=<W17> W15=<W15> OUT=<OUT>/T17b THIS_DIR=<THIS_DIR>
export T17OUT=<OUT>/T17 T15OUT=<OUT>/T15      # each optional: leave unset if its tensors.pt are gone
export IMG=<IMG> IMGV=<IMGV> VO=<VO>
mkdir -p $OUT
bash $THIS_DIR/t17b.sh > $OUT/T17b.log 2>&1
```

To resume, run only the remaining stages, for example `STAGES="on compare" bash $THIS_DIR/t17b.sh`. The stages are `off on compare`.

## Expected

The B200 values are in `reference/b200/`.

- **Extension.** `ext.txt` has two lines, `ext-t15 True h3-cuda-strict-v1 2.14.0+cu130 vllm 0.33.0` and the same line starting `ext-t17`.
- **Exits.** Every line of `exits.txt` ends `exit=0`:
  - 8 lines `off-<attention>/<tree>-<gpus>` and 2 lines `on-h3_full/<tree>-<gpus>`;
  - `compare-h3_full` and `compare-fa4`.
- **Gate: with cuDNN SDPA off, the two trees' rollouts are equal.** In `compare-h3_full.json` and `compare-fa4.json`:
  - `ok` is true;
  - in `gate`, all three pairs have `equal` true. They compare `t15-01` with `t17-23`, `t17-01` and `t15-23`: both trees, both GPU pairs, four processes;
  - in `encoders`, every run has `requested_text_encoder_cudnn_sdp` false, `readback_cudnn_sdp` `["False"]` and `ok` true.
- **Reported, not gates** (`info` in `compare-h3_full.json`):
  - `on_t15_vs_on_t17`: the two trees with cuDNN SDPA on, in this job. Equal or not, this is the per-process cuDNN plan, not the trees;
  - `on_t15_vs_T15` and `on_t17_vs_T17`: this job's cuDNN-on capture against T15's and T17's own;
  - `off_t17_vs_on_t17`: cuDNN SDPA off against on, in this job. Expected to differ from `prompt_embeds` on.

  On B200 (`reference/b200/compare-h3_full.json`): `on_t15_vs_on_t17`, `on_t15_vs_T15` and `on_t17_vs_T17` are all equal, because B200 happened to pick the same cuDNN plan in every job, which is why B200 never showed the difference. `off_t17_vs_on_t17` differs in 224 of 256 tensors, starting at `prompt_embeds`.

If the gate fails, that is the finding. Send the results as they are, with `compare-*.json`: the `differ` lists show which tensor differs first.

## Sending results back

Add `results/T17b/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `T17b.log`;
- `exits.txt`, `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv` and `nvidia-smi.txt`;
- for each run: `<stage>-<attention>/<tree>-<gpus>.log`, `rollout.json` and `encoder.json`;
- `compare-*.json` and `compare-*.log`.

Leave out `tensors.pt`, but list each one with its size in `results/T17b/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
