# H100 handoff T20: `image_perf_closeout` (#1030) at its head, on one node of 4 H100 (2026-12-09)

## Why

#1030 is the H3-Image grid speed stack. T17 ran it on H100 at `95039b3eb`, and T17b showed that its rollout is byte-identical across trees and jobs once the text encoder runs with cuDNN SDPA off. Three commits came after T17, and #1030's body lists them as not run on H100:

| Commit | What | Claim |
|---|---|---|
| `1de92b922` | `lora_gemm` option for the image actor (`"ieee"` default, `"fast"` opt-in) | default unchanged: no byte change unless set |
| `2f115e84a` | the blocks' AdaLN tables kept per timestep set (50 launches per pass fewer) | same bytes (B200: equal) |
| `b83bdd64b` | the rollout sets `text_encoder_cudnn_sdp=False` itself and reads every rank back into `rollout.json` | the rollout T17b checked with the setting forced off |

T20 checks the three claims on SM90:

- **tests:** the three test files these commits change, on 4 GPUs (the new tests include `fast` on TP / CP / SP grids, the AdaLN memo, the rollout readback);
- **rollout:** the head's rollout, with its own default, against T17's tree with cuDNN SDPA forced off (T17b's wrapper), in the same job, on swapped GPU pairs, with `h3_full` and with `fa4` attention. All four captures of an attention must be equal tensor for tensor (256 tensors: prompt embeddings, every step's rows and velocity, the final rows), and every rank must read back cuDNN SDPA off.

## Code

Head: `feat/h3-image-grid-speed` at `b83bdd64b144a5339e915baa98be788be7ad27a5` (tree `42474a540130586eca5848870a5efd38eaf35938`).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-image-grid-speed
git rev-parse FETCH_HEAD        # must be b83bdd64b144a5339e915baa98be788be7ad27a5
git worktree add --detach <W20> FETCH_HEAD
git -C <W20> rev-parse HEAD^{tree}    # must be 42474a540130586eca5848870a5efd38eaf35938
```

`<W17>` is T17's worktree at `95039b3eb3c412479d44b047577b5fccd7282f1d`, as T17 built it (T17b used it too). Do not rebuild it. If it is gone, make it again at that commit and build it with `<VO>` the way `t17.sh` does, and say so.

Use detached clean worktrees and change no file. `t20.sh` builds `_C` in `<W20>` with `<VO>` on the allocated node (the build targets the visible GPU) and checks that each tree imports its own extension.

## Environment and weights

Nothing new: T17 / T17b's environment.

| `t20.sh` variable | What | From |
|---|---|---|
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, vLLM 0.33 with its FA4 CuTe build) | T13-b |
| `IMG` | MiniMax-H3-Image download | T6 |
| `IMGV` | vLLM-Omni serving view of `IMG` | T13-b |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W20` | the worktree above | this task |
| `W17` | T17's built worktree | T17 |
| `OUT` | `<OUT>/T20` | this task |
| `THIS_DIR` | this folder; the script also reads `../h3-image-t17b-20261208/` (`encoder_rollout.py`, `encoder_compare.py`) and `../h3-image-t17-20261208/reference/train.parquet` (the 16 recipe prompts) | this task |

Install nothing. **Never set `PYTORCH_CUDA_ALLOC_CONF`** (`t20.sh` unsets it). Each rollout gets a short node-local `TMPDIR`, as in T17b (vLLM's distributed init fails on a long one).

## Hardware and time

**One node with 4 idle H100**, exclusive. Stages: build (about 5 min), tests on GPUs 0-3, then 4 rollout pairs (two per attention, each pair runs on GPUs 0,1 and 2,3 at once), then the comparison on the CPU.

**Time.** The B200 dry run of this script took about 40 min: tests 9 min, build 2 min, the two `h3_full` pairs 15 min and the two `fa4` pairs 13 min (`reference/b200/phases.txt`). On H100, T17b ran five rollout pairs in 51 min. Ask for `--time=02:30:00`. Budget: one node, 2.5 hours, 10 GPU-hours at most.

**Memory.** T17b's identical rollout peaked at 93,919 MiB per H100. The B200 dry run ran without ballast, because vLLM sizes its pool as a share of the card's total memory: with a ballast limiting a 178 GiB B200 to 93 GiB free, both trees ran out of memory alike at engine start. Its peak (97 GiB per GPU) is therefore no prediction for H100. An out-of-memory error on H100 is a finding: send it with `smi.csv` and the log.

## Commands

```bash
export W20=<W20> W17=<W17> OUT=<OUT>/T20 THIS_DIR=<THIS_DIR>
export IMG=<IMG> IMGV=<IMGV> VO=<VO> CUDA13=<CUDA13>
bash <THIS_DIR>/t20.sh > <OUT>/T20.log 2>&1
```

Stages: `build test rollout compare`. To resume, run the remaining ones, e.g. `STAGES="rollout compare" bash <THIS_DIR>/t20.sh`.

## Expected

B200 values are in `reference/b200/`: the B200 dry run of this script passed every gate (`compare-h3_full.json` and `compare-fa4.json` `ok` true, 256 of 256 tensors equal in each of the six pairs, every rank of every run reads back cuDNN SDPA off).

- **Build.** `ext.txt`: both lines `ext-t20 True h3-cuda-strict-v1 2.14.0+cu130 vllm 0.33.0` and `ext-t17 True …`.
- **Tests.** `pytest.txt` ends `pytest exit=0`. B200 with 4 GPUs: `109 passed, 5 skipped` (`reference/b200/pytest-tail.txt`). No failure.
- **Rollouts.** `exits.txt`: all 8 rollouts `exit=0`, and `compare-h3_full exit=0`, `compare-fa4 exit=0`.
- **Gate.** `compare-h3_full.json` and `compare-fa4.json` have `ok` true:
  - in `gate`, `t20-01` equals `t20-23`, `t17-23` and `t17-01`: `equal` true, `differ_count` 0, 256 tensors;
  - in `encoders`, every run has `ok` true: `t20-*` from the tool's own `rollout.json` (`readback-<attention>.log`), `t17-*` from T17b's wrapper.
- **Reported, not gated:** `peak-memory.txt` (T17b on H100: 93,919 MiB per GPU), the rollout seconds in each `rollout.json`.

A rollout that differs, a rank that reads back cuDNN SDPA on, or an out-of-memory error is a finding: send it as it is, with the log.

## Sending results back

Add `results/T20/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include `T20.log`, `ext.txt`, `build.log`, `pytest.txt`, `exits.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `compare-*.json`, `compare-*.log`, `readback-*.log`, and for every run `<attention>/<run>.log`, `<attention>/<run>/rollout.json` and `<attention>/<run>/encoder.json`. Leave out the `tensors.pt` files, but list them with size and sha256 in `results/T20/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
