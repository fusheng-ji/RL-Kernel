# H100 handoff T15: `image_perf_closeout` step 1, FA4 attention for the H3-Image grid, on one node of 4 H100 (2026-12-02)

## Why

RFC #738 `image_perf_closeout` makes the strict H3-Image path faster once its correctness gates are closed. H3 did the same for video in #889 (RFC #420 `cuda_perf_closeout`): #553's attention took 47–73 % of the grid's GPU time. FlashAttention 4 with its deterministic backward replaced it, and G6 R/R went from 444 s to 147 s per step, still bitwise.

The image transformer runs the same grid block (`h3_tp.run_tp_block_rows`), with the same attention shape (56 heads x 128). T15 brings #889's `attention="fa4"` to images and measures what it changes on H100:

- **R/R stays bitwise with FA4.** The strict rollout (vLLM-Omni, DiT TP 2) and the actor's replay of every saved step (`Grid(1, 1)`) are compared bit for bit:
  - without LoRA;
  - in `old_log_prob` (LoRA, B = 0, `no_grad`);
  - in `update_actor` (checkpointed forward and backward);
  - in the sampler's next rows.

  The workload is verl-omni's H3-Image recipe: 512 x 512, 2 engines x 4 prompts x 4 samples, 32 samples x 6 steps = 192 pairs. Both attentions run: `h3_full` (#553, today's default) and `fa4`. On B200 this is 192/192 in all four for both attentions (see `reference/b200/`).
- **Where the time goes.** For each attention, GPU time per operator of the strict image transformer on one GPU, in three phases: rollout forward, `old_log_prob` forward, training pass. It runs at four sizes: one recipe request (269 rows; the recipe's requests have 268–276), and three #888 fixtures (4,409 / 8,473 / 18,867 rows).
- **Attention candidates at the image row counts.** #889's candidate tool at 276 (the largest recipe request), 4,409, 8,473 and 18,867 rows, with 56 heads (one GPU) and 14 heads (TP 4). It checks repeatability, batch invariance and head-shard invariance, error against FP64, time and memory. #889 measured only 4,296 rows on H100.

H100 matters because FA4 runs different kernels on SM90 than on SM100, through vLLM's CuTe build. #889 found FA4 deterministic invariant on H100 at the H3 video shape; T15 checks the image shapes and the image R/R loop.

## Code

Head: `feat/h3-image-perf-closeout` at `1a593a2468bcc3e75f2d2b3f60649a8780f1c0c7` (tree `5357f2fe8971b7a973e31db0af0ee46f76adb704`, `reference/tree.txt`). It is the image RL-component branch, plus:
- #889's profile and candidate tools and its FA4 commits, cherry-picked;
- `tools/validation/models/h3_image_profile.py`;
- `rlk_h3_image_install(attention=...)`.
- five fixes from the B200 dry runs of `t15.sh`: an FA4 rollout without CP builds its grid with `cp_mode="ulysses"`; the profile skips operators the image bundle does not have and gives its training pass a gradient sink; #889's candidates tool computes its FP64 reference one head at a time (all 14 heads at 18,867 rows ran out of memory), and its test restores TF32 by hand under torch 2.14.

With `h3_full`, nothing on the image path changes.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-image-perf-closeout
git rev-parse FETCH_HEAD        # must be 1a593a2468bcc3e75f2d2b3f60649a8780f1c0c7
git worktree add --detach <W15> FETCH_HEAD
git -C <W15> rev-parse HEAD^{tree}    # must be 5357f2fe8971b7a973e31db0af0ee46f76adb704
```

Use a detached clean worktree and change no file. `t15.sh` builds `_C` in `<W15>` with `<VO>`. Build on the allocated H100 node, because the build targets the visible GPU.

## Environment and weights

Nothing new: T15 reuses what T13 left on the H100 cluster.

| `t15.sh` variable | What | From |
|---|---|---|
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, vLLM 0.33 with its FA4 CuTe build) | T13-b |
| `IMG` | MiniMax-H3-Image download with `transformer_diffusers/` | T6 |
| `IMGV` | vLLM-Omni serving view of `IMG` | T13-b |
| `REF` | #888 one-GPU reference folder (`seal.json`, `<fixture>.start.safetensors`) | T13-f-a: `<OUT>/T13/f/reference` |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W15` | the worktree above | this task |
| `OUT` | `<OUT>/T15` | this task |
| `THIS_DIR` | this folder (`reference/train.parquet` holds the 16 recipe prompts) | this task |

The build step checks that FA4 imports: `from vllm.vllm_flash_attn.cute.interface import flash_attn_func` in `<VO>`. If it fails, `t15.sh` stops; send `ext.txt` and `build.log`.

**Never set `PYTORCH_CUDA_ALLOC_CONF`.** In particular, do not set `expandable_segments:True`. `t15.sh` unsets it. No NCCL variables are needed: nothing crosses nodes.

## Hardware and time

**One node with 4 idle H100**, exclusive.

| Stage | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| `build` | `_C` build | | | |
| `rr` | lane `h3_full`: rollout engine A, then B (TP 2) | (same) | lane `fa4`: rollout engine A, then B (TP 2) | (same) |
| | consistency, torchrun 2 | (same) | consistency, torchrun 2 | (same) |
| `profile`, `candidates`, `test` | profile `h3_full` | profile `fa4` | candidates, 4 row counts | tests |

The profiles use the `h3_full` lane's capture (`rr-h3_full/rollout-strict-a/tensors.pt`) as the `rl` case, so `rr` runs first.

**B200 reference.** The same script ran at the head above on one node of 4 B200 with this layout (`GPUS=4`, the default). Every gate passed. Times and peak memory are in `reference/b200/`. On a node with only 2 GPUs, `GPUS=2` runs the two lanes one after the other, then the profiles, then candidates next to the tests.

**Memory.** Each H100 card has 93.6 GiB. The actor replay and the profiles hold the full transformer on one GPU: on B200 the profiles peaked at 62.8 GiB (the recipe request) to 72.8 GiB (18,867 rows), training pass included. The B200 per-GPU peak in `reference/b200/peak-memory.txt` (94.8 GiB) is the `rr` stage's rollout engines, which size their cache to the card. The candidates' FP64 reference runs one head at a time, about 14 GB at 18,867 rows.

An out-of-memory error is a finding: send the log and `smi.csv`. If only the profile's training pass at 4,409 rows runs out of memory, rerun with `STAGES=profile TRAIN_CASES=rl` and report both runs.

**Time.** On B200 (`reference/b200/phases.txt`): `build` 2 min, `rr` 17 min (both lanes at once), `profile` + `candidates` + `test` 20 min, 41 min in all; the `h3_full` profile is the longest part of the last stage (its 18,867-row forward takes 94 s per call). H100 ran the image chains 2–2.5x slower than B200 in T13, so expect about 1.5–2 h. Ask for `--time=04:00:00`. Budget: one node, 4 hours, 16 GPU-hours. T15 can follow T14 in the same 12 h job if at least 4 h are left.

## Commands

```bash
export W15=<W15> OUT=<OUT>/T15 THIS_DIR=<THIS_DIR>
export IMG=<IMG> IMGV=<IMGV> REF=<OUT>/T13/f/reference VO=<VO> CUDA13=<CUDA13>
mkdir -p $OUT
bash $THIS_DIR/t15.sh > $OUT/T15.log 2>&1
```

To resume after a failure, run only the remaining stages, for example `STAGES="profile candidates test" bash $THIS_DIR/t15.sh`. The stages are `build rr profile candidates test`.

## Expected

The B200 values are in `reference/b200/`.

- **Build.** `ext.txt` reads `ext True h3-cuda-strict-v1 2.14.0+cu130 vllm 0.33.0 fa4 import ok`.
- **Exits.** Every line of `exits.txt` ends `exit=0`:
  - `build`;
  - for each lane (`h3_full`, `fa4`): `rollout-strict-a`, `rollout-strict-b` and `consistency`;
  - `profile-h3_full` and `profile-fa4`;
  - the four `candidates-<rows>` lines;
  - `test`.
- **Gate: R/R bitwise, both attentions.** In `rr-h3_full/consistency/consistency.json` and `rr-fa4/consistency/consistency.json`:
  - `totals` has `equal` = `pairs` = 192 for `no_lora`, `old_log_prob`, `update_actor` and `rows_after_update`;
  - `errors` is empty;
  - `attention` names the lane.

  Each `rollout.json` has `captured_requests` 16 and `engine_rows_mismatches` 0.
- **Gate: FA4 deterministic is invariant at every image row count.** In each `candidates-<rows>/report.json`, the `fa4_deterministic` candidate has these fields true, as on B200 (`reference/b200/candidates-*.json`):
  - `ok`;
  - `repeat_bitwise`;
  - `batch_bitwise`;
  - every `head_shard_bitwise` entry.
- **Tests.** `tests.summary` reports no failures. The B200 count is in `reference/b200/tests.summary`.
- **Reported, not gates:**
  - `profile-<attention>/profile.json`: for each case and phase, the wall time and the GPU time by category (attention, gemm, gemm + lora, norm, ...), plus peak MiB;
  - the candidate timings and errors against FP64;
  - `peak-memory.txt` and `phases.txt`.

  B200 values are in `reference/b200/` (`profile-<attention>.json`, `candidates-<rows>.json`, `rr-<attention>-consistency.json`, `rr-<attention>-rollout-strict-{a,b}.json`). The main ones, wall time per call on one B200 (median), with the attention's share of GPU time:

  | Case (rows) | Phase | `h3_full` | `fa4` |
  |---|---|---|---|
  | recipe request (269) | rollout forward | 0.13 s (attention 0.02 s) | 0.12 s (attention < 0.01 s) |
  | recipe request (269) | training pass | 1.25 s (0.10 s) | 1.18 s (< 0.01 s) |
  | `t2i_square_2048` (4,409) | rollout forward | 5.49 s (4.96 s) | 0.55 s (0.03 s) |
  | `t2i_square_2048` (4,409) | training pass | 24.8 s (21.4 s) | 3.51 s (0.06 s) |
  | `t2i_uhd_16x9` (8,473) | rollout forward | 19.3 s (18.4 s) | 1.09 s (0.11 s) |
  | `edit_example` (18,867) | rollout forward | 93.9 s (91.9 s) | 2.84 s (0.53 s) |

  Attention alone (candidate tool, forward + backward, 56 heads): #553 1.76 / 328 / 1,198 / 5,973 ms and FA4 deterministic 0.52 / 2.01 / 6.65 / 34.2 ms at 276 / 4,409 / 8,473 / 18,867 rows. Relative L2 error of the output against FP64: #553 1.66e-3, FA4 deterministic 2.32e-3 to 2.35e-3.

## Sending results back

Add `results/T15/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `T15.log`;
- `exits.txt`, `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `host-memory.txt`, `build.log`, `pytest.txt` and `tests.summary`;
- for each lane: `rr-<attention>/*.log`, `rr-<attention>/rollout-strict-{a,b}/rollout.json` and `rr-<attention>/consistency/consistency.json`;
- `profile-*/profile.json` and `profile-*.log`;
- `candidates-*/` and `candidates-*.log`.

Leave out `tensors.pt`, but list each one with its size in `results/T15/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included; check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
