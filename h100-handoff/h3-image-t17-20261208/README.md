# H100 handoff T17: `image_perf_closeout` step 2, the grid speed stack for H3-Image, on one node of 4 H100 (2026-12-08)

## Why

T15 brought FlashAttention 4 to the H3-Image grid. With FA4 the attention is no longer the cost: on B200 the base GEMMs take 65–75 % of a forward and the GEMMs with LoRA 77–93 % of `old_log_prob`. The video stack has already cut that work (RFC #420 `cuda_perf_closeout`, #933 and #934); none of it was on the image branch.

T17 measures the image branch with that work on H100:

- **Sync.** `test-h3` at `4c42ca5ec` is merged into the image stack as one commit. The grid block now runs Q/K RoPE on the `h3_mm_rope_3axis_partial` row. Forward bytes do not change; the row rounds its input gradient once from FP32, so the LoRA gradients change once.
- **Same-bytes grid commits**, cherry-picked from #933 and #934: fewer launches in the projections and collectives, a reduce-scatter + all-gather all-reduce for large tensors, sequence parallelism chosen per sequence, the base GEMMs on quack where it gives the same bytes (SM100 only), the AdaLN projection sharded over TP, and `lora_gemm="fast"` as an option (not the default, and not used here).
- **Image opt-in.** In a block whose base is frozen, only the LoRA tensors are gradient leaves, so the backward no longer computes the base's weight gradients.

On B200 the stack gives the same bytes as the sync-only commit in all 32 one-GPU digests, R/R stays 192/192, and with FA4 a forward takes about half the time (`reference/b200/`).

H100 matters for two reasons. The byte claims rest on Triton and FA4 kernels that differ between SM90 and SM100. And the largest B200 gain, quack for the base GEMMs, does not apply on H100: `base_gemm` keeps the Triton launch outside SM100, so the H100 gain is expected to be smaller. T17 reports what is left, and whether quack would give the same bytes on SM90 (stage `quack`, not a gate).

## Code

Head: `feat/h3-image-grid-speed` at `95039b3eb3c412479d44b047577b5fccd7282f1d` (tree `ebd51d35b8064fa2b08ed0e0a143bfd73df455fa`, `reference/tree.txt`). It is T15's head `1a593a246` plus 19 commits: two same-bytes commits of #933, the sync commit `4cb72583f56f909b2b02d50e408ec4844d1492ea`, 15 more commits of #933 and #934, and the image opt-in.

Two worktrees of the one branch, and T15's if it is still there:

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-image-grid-speed
git rev-parse FETCH_HEAD        # must be 95039b3eb3c412479d44b047577b5fccd7282f1d
git worktree add --detach <W17> FETCH_HEAD
git -C <W17> rev-parse HEAD^{tree}    # must be ebd51d35b8064fa2b08ed0e0a143bfd73df455fa
git worktree add --detach <W17S> 4cb72583f56f909b2b02d50e408ec4844d1492ea
git -C <W17S> rev-parse HEAD^{tree}   # must be 3fcde1cb7c00f5fb9914b20f31cccf28ef344e5b
```

Use detached clean worktrees and change no file. `t17.sh` builds `_C` in `<W17>` with `<VO>` and copies the two extension files into `<W17S>` (the two commits have the same native sources; the script checks that). Build on the allocated H100 node, because the build targets the visible GPU.

`<W15>` (optional) is T15's worktree at `1a593a2468bcc3e75f2d2b3f60649a8780f1c0c7`, already built by T15. With it the probe also compares the sync-only commit against T15's head. If it is gone, leave `W15` unset; do not rebuild it for T17.

## Environment and weights

Nothing new: T17 reuses what T13 and T15 left on the H100 cluster.

| `t17.sh` variable | What | From |
|---|---|---|
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, vLLM 0.33 with its FA4 CuTe build) | T13-b |
| `IMG` | MiniMax-H3-Image download with `transformer_diffusers/` | T6 |
| `IMGV` | vLLM-Omni serving view of `IMG` | T13-b |
| `REF` | #888 one-GPU reference folder (`seal.json`, `<fixture>.start.safetensors`) | T13-f-a: `<OUT>/T13/f/reference` |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W17`, `W17S` | the two worktrees above | this task |
| `W15` (optional) | T15's built worktree | T15 |
| `T15OUT` (optional) | T15's results folder, if its four `rr-*/rollout-strict-*/tensors.pt` are still on disk | T15: `<OUT>/T15` |
| `OUT` | `<OUT>/T17` | this task |
| `THIS_DIR` | this folder (`reference/train.parquet` holds the 16 recipe prompts) | this task |

Install nothing. quack is optional: if `<VO>` has no `quack-kernels`, stage `quack` writes `{"quack": "absent"}` and exits 0, which is a valid result.

**Never set `PYTORCH_CUDA_ALLOC_CONF`.** In particular, do not set `expandable_segments:True`. `t17.sh` unsets it. No NCCL variables are needed: nothing crosses nodes.

## Hardware and time

**One node with 4 idle H100**, exclusive. Do not run it on a node that runs another image job (T14c, T14d, T16) at the same time.

| Stage | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| `build` | `_C` build | | | |
| `rr` | lane `h3_full`: rollout engine A, then B (TP 2) | (same) | lane `fa4`: rollout engine A, then B (TP 2) | (same) |
| | consistency, torchrun 2 | (same) | consistency, torchrun 2 | (same) |
| `probe` | head | sync only | T15's head (with `W15`) | |
| `profile`, `test`, `quack` | profile `h3_full` | profile `fa4` | tests, then the quack probe | tests (the second set) |

The probes and the profiles use the `h3_full` lane's capture (`rr-h3_full/rollout-strict-a/tensors.pt`), so `rr` runs first.

**Memory.** As T15: the actor replay, the probes and the profiles hold the full transformer on one GPU. T15 on H100 peaked at 62.6 GiB (the recipe request) to 72.8 GiB (18,867 rows) in the profiles, training pass included; on B200 the stack's profiles peak at 62.8 to 72.9 GiB, the same as at T15's head. The per-GPU peak in `peak-memory.txt` is the `rr` stage's rollout engines, which size their cache to the card.

An out-of-memory error is a finding: send the log and `smi.csv`.

**B200 reference.** The same script ran at the head above on one node of 4 B200, with `W15` and `T15OUT` set. Every gate passed. `reference/b200/NOTE.md` says which files come from the full run and which from two stage reruns with the final script.

**Time.** On B200 (`reference/b200/phases.txt`): `build` 3 min, `rr` 19 min (both lanes at once), `probe` 3 min, `profile` + `test` + `quack` 20 min, 44 min in all. T15 took 54 min on H100 against 41 min on B200, so expect about 1 to 1.5 h. Ask for `--time=03:00:00`. Budget: one node, 3 hours, 12 GPU-hours.

## Commands

```bash
export W17=<W17> W17S=<W17S> OUT=<OUT>/T17 THIS_DIR=<THIS_DIR>
export W15=<W15> T15OUT=<OUT>/T15      # each optional: leave unset if it is gone
export IMG=<IMG> IMGV=<IMGV> REF=<OUT>/T13/f/reference VO=<VO> CUDA13=<CUDA13>
mkdir -p $OUT
bash $THIS_DIR/t17.sh > $OUT/T17.log 2>&1
```

To resume after a failure, run only the remaining stages, for example `STAGES="profile test quack" bash $THIS_DIR/t17.sh`. The stages are `build rr probe profile test quack`.

## Expected

The B200 values are in `reference/b200/`.

- **Build.** `ext.txt` has `ext True h3-cuda-strict-v1 2.14.0+cu130 vllm 0.33.0 fa4 import ok`, the same line starting `ext-sync` and, with `W15`, `ext-t15`.
- **Exits.** Every line of `exits.txt` ends `exit=0`:
  - `build`;
  - for each lane (`h3_full`, `fa4`): `rollout-strict-a`, `rollout-strict-b` and `consistency`;
  - `probe-head`, `probe-sync`, `probe-compare` and, with `W15`, `probe-t15`; with `T15OUT`, `rollout-vs-t15`;
  - `profile-h3_full` and `profile-fa4`;
  - `test-t15-files`, `test-new-files` and `quack`.
- **Gate: R/R bitwise, both attentions.** In `rr-h3_full/consistency/consistency.json` and `rr-fa4/consistency/consistency.json`:
  - `totals` has `equal` = `pairs` = 192 for `no_lora`, `old_log_prob`, `update_actor` and `rows_after_update`;
  - `errors` is empty;
  - `attention` names the lane.

  Each `rollout.json` has `captured_requests` 16 and `engine_rows_mismatches` 0.
- **Gate: the stack gives the sync-only commit's bytes.** In `probe-compare.json`:
  - `ok` is true;
  - `head_equals_sync` is true: all 32 digests of the two trees are equal (forward twice, `old_log_prob`, the training output and the LoRA gradients, for `h3_full` and `fa4`, at the recipe request and at 4,409 rows), and so are the FA4 digests;
  - `forward_repeats` is true and `errors` is empty;
  - with `W15`: `sync_vs_t15_only_lora_gradients` is true. On B200 `sync_vs_t15` lists exactly the four `train_grads` entries; every forward, `old_log_prob` and training output is equal.
- **Gate, with `T15OUT`: the rollout did not change.** `rollout-vs-t15.json` has `ok` true: every tensor of the four rollout captures equals T15's (256 tensors each on B200).
- **Tests.** Both lines of `tests.summary` report no failures: T15's five files on one GPU, then the six files this stack adds or changes on two. The B200 counts are in `reference/b200/tests.summary`; the quack tests of `test_h3_base_gemm.py` skip outside SM100.
- **Reported, not gates:**
  - `base_gemm` in `probe-compare.json`: expected backend `triton` with setting `auto` on H100 (`quack` on B200);
  - `base-gemm-probe.json`: with quack forced on this GPU, how many of the 112 launches ran quack, how many of those gave the Triton launch's bytes, any error, and the time of each backend. On B200: 88 ran quack and all 88 gave the Triton launch's bytes, with no error (the other 24 have a transposed A whose M is not a multiple of 8 and take the Triton launch, as designed); quack ran 1.1 to 3.4x as fast as the rows' fixed launch and 0.9 to 1.4x as fast as the projection launch. An error or a mismatch here is a result, not a failure of T17;
  - `profile-<attention>/profile.json`: wall time and GPU time by category for each case and phase, plus peak MiB;
  - `peak-memory.txt` and `phases.txt`.

  Wall time per call with FA4 (median, s). The H100 column is T15's result at T15's head; T17 fills in the H100 value at the new head.

  | Case (rows) | Phase | B200, T15's head | B200, this head | H100, T15's head |
  |---|---|---|---|---|
  | recipe request (269) | rollout forward | 0.119 | 0.094 | 0.192 |
  | recipe request (269) | `old_log_prob` | 0.361 | 0.264 | 0.387 |
  | recipe request (269) | training pass | 1.184 | 0.974 | 1.579 |
  | `t2i_square_2048` (4,409) | rollout forward | 0.551 | 0.279 | 0.798 |
  | `t2i_square_2048` (4,409) | `old_log_prob` | 0.964 | 0.675 | 1.332 |
  | `t2i_square_2048` (4,409) | training pass | 3.509 | 2.184 | 4.826 |
  | `t2i_uhd_16x9` (8,473) | rollout forward | 1.088 | 0.541 | 1.616 |
  | `t2i_uhd_16x9` (8,473) | `old_log_prob` | 1.648 | 1.131 | 2.613 |
  | `edit_example` (18,867) | rollout forward | 2.838 | 1.481 | 4.596 |
  | `edit_example` (18,867) | `old_log_prob` | 3.901 | 2.648 | 6.541 |

## Sending results back

Add `results/T17/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `T17.log`;
- `exits.txt`, `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `host-memory.txt`, `build.log`, `pytest-t15-files.txt`, `pytest-new-files.txt` and `tests.summary`;
- for each lane: `rr-<attention>/*.log`, `rr-<attention>/rollout-strict-{a,b}/rollout.json` and `rr-<attention>/consistency/consistency.json`;
- `probe-*.json`, `probe-*.log` and, if written, `rollout-vs-t15.json` and its log;
- `profile-*/profile.json` and `profile-*.log`;
- `base-gemm-probe.json` and its log.

Leave out `tensors.pt`, but list each one with its size in `results/T17/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included; check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
