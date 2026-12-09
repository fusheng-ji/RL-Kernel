# H100 handoff T21: `image_perf_closeout`, the grid-perf5 stack for H3-Image, on one node of 4 H100 (2026-12-09)

## Why

T20 checks the H3-Image grid speed stack at `b83bdd64b`. Fourteen commits on top of it make the RL-size grid faster and claim the same bytes. On B200 they do: R/R stays 192 of 192 in all four phases with both attentions, and the 32 probe digests equal T17's. Against `b83bdd64b` they also make the RL-size `old_log_prob` 2.73x faster and the RL train step 2.45x faster. None of them has run on H100.

| Commits | What | Claim |
|---|---|---|
| `cb69f610d` … `d623512ef` (7) | ported from the video stack's grid work: `z Bᵀ` from a contiguous FP32 `Bᵀ`; no gradients for a frozen norm weight or AdaLN table; each rank's rows kept between the blocks; the AdaLN index range-checked once per pass; host time in `h3_grid_profile`; the FP32 unit sum and the LoRA epilogue as one CUDA kernel each; a narrow RMSNorm row launched with the warps it uses | same bytes |
| `bb0093b66` | the image grid passes the once-per-pass AdaLN index check | same bytes |
| `1c81fe94f` | the base GEMM looks up the device's compute capability once, not per call | same bytes |
| `6c1d89e3a` | a row-parallel projection's K-units in one batched quack launch | same bytes; **quack only**, so on H100 only when quack is forced |
| `9c8e2e2f7` | the LoRA `x Aᵀ` (IEEE) from a contiguous FP32 `Aᵀ`, on tiles sized for its 64-wide output | same bytes |
| `40322b10b` | the LoRA backward `dz` and `dA` (IEEE) on tiles sized for their narrow outputs | same bytes |
| `d8bd6bec6` | the row-parallel LoRA `x Aᵀ` (IEEE): all K-units in one Triton launch (`units_gemm_f32`), and one copy per FP32 transpose of A or B | same bytes |
| `251c3f79c` | a column-parallel `dX`: each weight's K-units in one launch (base: batched quack, **quack only**; LoRA `dz`: `units_gemm_f32`) | same bytes |

The byte claims rest on Triton tiles chosen on B200: an FP32 `ieee` `tl.dot` keeps one FMA chain per output element in ascending K whatever the tile, and BLOCK_K stays 32. SM90 lowers these kernels differently, so H100 has to show it.

T21 also measures quack on SM90. T17 found quack equal to the Triton GEMM on H100 for every shape it tried, but `base_gemm` still keeps Triton outside SM100. T21 runs the same gates with quack forced (`RL_KERNEL_H3_BASE_GEMM=quack`); that arm is the only one where the batched quack K-unit launches run on H100 (the LoRA's batched Triton launch runs in every arm). Its results are reported, not a gate: they decide whether SM90 can join quack's list.

## Code

Head: `feat/h3-image-grid-perf5` at `251c3f79c6a4532233e3e0b3c1d5d4939a8017ad` (tree `efb580dba1ae45c6a3a92d9c3c94e7f622c9754d`).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-image-grid-perf5
git rev-parse FETCH_HEAD        # must be 251c3f79c6a4532233e3e0b3c1d5d4939a8017ad
git worktree add --detach <W21> FETCH_HEAD
git -C <W21> rev-parse HEAD^{tree}    # must be efb580dba1ae45c6a3a92d9c3c94e7f622c9754d
```

The base for the timings is T20's tree at `b83bdd64b`:

- If T20 has run, set `W20` to its worktree, as T20 built it. Do not rebuild it.
- If not, make a clean detached worktree `<W21B>` at `b83bdd64b144a5339e915baa98be788be7ad27a5` and set `W21B` instead of `W20`. `t21.sh` then builds it too (about 5 more minutes).

The head's native sources differ from the base's (the two new CUDA kernels), so the head is built on its own. `t21.sh` builds `_C` in `<W21>` with `<VO>` on the allocated node (the build targets the visible GPU) and checks that each tree imports its own extension. Use detached clean worktrees and change no file.

## Environment and weights

Nothing new: T17's environment.

| `t21.sh` variable | What | From |
|---|---|---|
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, vLLM 0.33 with its FA4 CuTe build, quack 0.6.5) | T13-b |
| `IMG` | MiniMax-H3-Image download with `transformer_diffusers/` | T6 |
| `IMGV` | vLLM-Omni serving view of `IMG` | T13-b |
| `REF` | #888 one-GPU reference folder | T13-f-a: `<OUT>/T13/f/reference` |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W21` | the worktree above | this task |
| `W20` or `W21B` | the base, see Code | T20, or this task |
| `T17OUT` (optional) | T17's results folder, if its four `rr-*/rollout-strict-*/tensors.pt` are still on disk | T17: `<OUT>/T17` |
| `OUT` | `<OUT>/T21` | this task |
| `THIS_DIR` | this folder; the script also reads `../h3-image-t17-20261208/` (`grid_probe.py`, `reference/train.parquet`) | this task |

Without `T17OUT`, stage `rr` first makes four new captures at the head (T17's strict rollout, two per attention), which adds about 30 minutes. The gate stays the same.

Install nothing. **Never set `PYTORCH_CUDA_ALLOC_CONF`** (`t21.sh` unsets it, and also `RL_KERNEL_H3_BASE_GEMM`: only the quack arm sets that one). No NCCL variables are needed: nothing crosses nodes.

## Hardware and time

**One node with 4 idle H100**, exclusive. Do not run it beside another image job on the same node: the host and profile stages time the GPU and the host.

**Time.** The B200 dry run of this script took 40 min with T17's captures: build 2 min, tests 10 min, quack tests under 1 min, R/R 5 min, probe 3 min, host 12 min, profile 7 min (`reference/b200/phases.txt`). T17 took about 1.3 times as long on H100 as on B200 (59 min against 44 min), so expect about an hour, or 1.5 hours if stage `rr` has to make new captures. Ask for `--time=03:00:00`. Budget: one node, 3 hours, 12 GPU-hours at most.

**Memory.** T17 on H100 peaked at 93,919 MiB per GPU, in its vLLM rollouts. T21 runs rollouts only when T17's captures are gone. Its other stages peaked at 83,520 MiB per GPU on B200 (`reference/b200/peak-memory.txt`). An out-of-memory error is a finding: send it with `smi.csv` and the log.

## Commands

```bash
export W21=<W21> W20=<W20> T17OUT=<OUT>/T17 OUT=<OUT>/T21 THIS_DIR=<THIS_DIR>   # or W21=<W21B> in place of W20
export IMG=<IMG> IMGV=<IMGV> REF=<REF> VO=<VO> CUDA13=<CUDA13>
bash <THIS_DIR>/t21.sh > <OUT>/T21.log 2>&1
```

Stages: `build test quack-test rr probe host profile`. To resume, run the remaining ones, e.g. `STAGES="probe host profile" bash <THIS_DIR>/t21.sh`. Each stage reads the earlier ones' files; `summary.py` runs at the end of every call.

## Expected

B200 values are in `reference/b200/`. The B200 dry run of this script passed every gate (`summary.json` `ok` true), and the quack arm passed as well. On B200 the probe compares against T17's B200 digests (`T17PROBE`); on H100 leave `T17PROBE` unset: it defaults to T17's H100 digests in `reference/h100-t17/`.

- **Build.** `ext.txt`: `ext-t21 True h3-cuda-strict-v1 2.14.0+cu130 vllm 0.33.0 fa4 import ok`, and the same line for `ext-base`.
- **Gate: tests.** `pytest-base-gemm.txt`, `pytest-units.txt` and `pytest-image.txt` pass with no failure (B200: 112 passed, 24 skipped / 23 passed / 111 passed, 5 skipped). On H100 the quack tests in `test_h3_base_gemm.py` skip (pinned on SM100); the LoRA tile tests run.
- **Gate: R/R.** `rr-h3_full-default/consistency.log` and `rr-fa4-default/consistency.log` end with `totals` of 192 equal out of 192 in `no_lora`, `old_log_prob`, `update_actor` and `rows_after_update`, and no errors.
- **Gate: probe.** `probe-compare-head.json` has `ok` true: the head's 32 digests equal T17's H100 `probe-head.json` (`reference/h100-t17/`).
- **Reported, not gated:**
  - the quack arm: `pytest-quack-base-gemm.txt`, `pytest-quack-units.txt`, `rr-*-quack/`, `probe-compare-head-quack.json`. All equal on B200. On H100 a difference is a finding, not a failure;
  - `probe-compare-base.json` (T20's tree against T17: equal on B200);
  - timings: `host-<tree>-<round>.txt` (median wall of the 269-row forward and `old_log_prob`) and `profile-<tree>/profile.json`, collected in `summary.json`. On B200, head against base: host, the 269-row forward 75 → 41 ms and `old_log_prob` 245 → 76 ms; profile, RL `old_log_prob` 258 → 95 ms and train 966 → 395 ms, `t2i_square_2048` `old_log_prob` 669 → 340 ms and train 2,175 → 1,183 ms, `edit_example` `old_log_prob` 2,640 → 1,753 ms. Forcing quack changes nothing on B200, where it is already the default. On H100 the base GEMMs stay on Triton unless quack is forced, so expect a smaller gain.

`summary.json` has `ok` true when every gate holds. A difference in a gate, a failing test or an out-of-memory error is a finding: send it as it is, with the log.

## Sending results back

Add `results/T21/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include `T21.log`, `ext.txt`, `build*.log`, `pytest-*.txt`, `exits.txt`, `dirty.txt`, `phases.txt`, `captures.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `host-memory.txt`, `summary.json`, `summary.log`, every `rr-*/consistency.log` and `rr-*/consistency/*.json`, `probe-*.json`, `probe-*.log`, `host-*.txt`, `host-*.log`, `profile-*.log` and `profile-*/profile.json`. If stage `rr` made new captures, also send `captures/rr-*/*.log` and `captures/rr-*/*/rollout.json`. Leave out every `tensors.pt`, but list the new ones with size and sha256 in `results/T21/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
