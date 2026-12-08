# H100 handoff: INK-56 MoE kernels for Inkling 2 Mini, 1 H100 (2026-12-04; r3 2026-12-08)

## Revision r3 (2026-12-08): dense BF16 forward and dX back on Triton on SM90. Run this round with `TAG=r3`

r2 passed on H100 (results `af894506a`): every gate was green, and the hashes were equal to H100 r1 and to B200. Its timings showed that on H100 the dense layers are slower on `torch._grouped_mm` than on the Triton kernel: +31–34% GPU time for wq/wo at 16k rows. So the dense BF16-output forward and input gradient now use the Triton kernel on SM90 and stay on `torch._grouped_mm` on SM100. The bits are the same either way.

- **Code:** PR #1026 head `f83cbb8ee`, cherry-picked here.
- **Changed files:** `dense_linear.py`, its test and two benchmark docstrings.
- **Unchanged:** MoE experts, dense dW and FP32 outputs.
- **Code ids:** `reference/code-ids.txt` is updated, so r2 trees no longer pass `CODE_OK`.
- **Kernel id:** the dense id's suffix is now `+bf16-fwd-dx[sm100]=torch._grouped_mm[cutlass,no-split-k]`.

Same four stages, one GPU each, same rules, setup, launch lines and time caps as r1/r2, with `TAG=r3`. What is new per stage:

| Stage | New in r3 | Gate |
| --- | --- | --- |
| M0 | nothing (Triton kernels and launch configs unchanged) | as r1 |
| M1 | `test_bf16_forward_and_dx_dispatch_by_arch[9\|10]` (2 new tests). `test_bf16_grouped_mm_reuse_matches_triton_kernel` now calls the grouped_mm helpers directly, so it still compares `torch._grouped_mm` with Triton on H100. Also `dispatch.txt` (`scripts/dense_paths.py check`), which on this GPU: counts `torch._grouped_mm` calls in a dense forward + backward and in an MoE forward + backward; checks the kernel id; compares the dense outputs and both gradients bitwise across shipped / forced grouped_mm / forced Triton, for the 8 BF16 dense layers at 1 / 513 / 5000 rows. Expect r2's 17 skips and 2 more passes than r2 | **0 failed** and `dispatch.txt` ends with `DISPATCH_OK arch=sm_90 dense=triton moe=grouped_mm bits=identical` |
| M2 | nothing new: same fingerprints and comparison as r2 | `RUNS_IDENTICAL` **and** `SAME_AS_H100_R1` |
| M3 | `dense_paths.jsonl` / `dense_paths_table.md` (`scripts/dense_paths.py time`): the 8 BF16 dense layers at 1k / 4k / 16k rows, shipped vs forced `torch._grouped_mm` vs forced Triton. It records eager autograd forward + backward (CUDA events) and the direct forward + dX + dW replayed from a CUDA graph (GPU time). On SM90, shipped should equal triton. In `dense_*.jsonl`, `fast` (the model path) is now the Triton kernel on SM90, the same as the `triton` row | no gate; idle GPU as before |

A `DISPATCH_FAIL`, a `DIFFERS_FROM_H100_R1` line or any failed M1 test is a finding. Keep the attempt as it is under `not-green-attempts/`, and report it. Results go to the same results branch, under `results/moe-M*-r3/`.

B200 dry run of r3 in the image (`TAG=img-r3`, this branch's code), all gates green:
- **M0:** `CODE_OK`, `VERSIONS_AS_IMAGE`, compile gate true.
- **M1:** 138 passed, 2 skipped (no `_C`); `DISPATCH_OK arch=sm_100 dense=grouped_mm moe=grouped_mm bits=identical`.
- **M2:** `RUNS_IDENTICAL`, `SAME_AS_H100_R1`.
- **M3:** every step rc 0 on an idle GPU.

`reference/b200-image-r3/` holds the B200 `dispatch.txt` and `dense_paths.*` to compare with. On H100, `dispatch.txt` must say `dense=triton`.

## Revision r2 (2026-12-06): library reuse. Run this round with `TAG=r2`

Round r1 (handoff `da765fdce`) passed on H100: every gate was green and the bits were equal to B200. Since then the code follows the RFC #420 reuse rule. Where a batch-invariant library GEMM gives the same bits, the model now uses it:

- **Experts:** the BF16 gate/up and down GEMMs (forward, dX, dW) now run on `torch._grouped_mm` (CUTLASS grouped GEMM, no split-K).
- **Dense layers:** the BF16-output forward and input gradient run on `torch._grouped_mm` with one group.
- **Still on the INK-56 Triton kernels:** the FP32 router (forward and backward), the softcapped SwiGLU and its backward, the route plan and combine, every FP32 output (LM head, router), and the dense weight gradient. The dense weight gradient's ≥ 1024-row chunk fold is part of the strict v2/v3 gradient contract.
- **Code:** `6d6765479`. Benchmarks: `57d67cea6` (prior-art runner), `461cdb714` (reuse vs Triton) and a docstring. `reference/code-ids.txt` is updated, so r1 trees no longer pass `CODE_OK`.
- **Kernel ids:** the Triton id stays and gets a suffix naming the library: `+bf16-experts=torch._grouped_mm[cutlass,no-split-k]` and `+bf16-fwd-dx=torch._grouped_mm[cutlass,no-split-k]`.

On B200 the reuse path gives the Triton kernels' bits everywhere:
- op level;
- the strict model's v2/v3 P2;
- all 670 weight gradients.

This round checks the same on H100. Run the same four stages, one GPU each, with the same rules, setup and launch lines as r1, and a new `TAG=r2`. What is new per stage:

| Stage | New in r2 | Gate |
| --- | --- | --- |
| M0 | nothing (the Triton kernels and launch configs are unchanged) | as r1 |
| M1 | `test_grouped_mm_reuse_matches_triton_kernels` (3 cases: experts fwd/dX/dW13/dW2, incl. one expert holding all 3000 tokens) and `test_bf16_grouped_mm_reuse_matches_triton_kernel` (36 cases: every dense shape at 1/513/5000 rows). The r1 xfail candidate `test_forward_matches_torch_grouped_mm_bitwise` is gone. Expect r1's 17 skips, nothing else | **0 failed** |
| M2 | `h100_r1_compare.txt`: the reuse-path hashes against `reference/h100-r1-hashes.json` (r1 on H100, every GEMM on Triton) | `RUNS_IDENTICAL` **and** `SAME_AS_H100_R1` |
| M3 | `reuse.jsonl` / `reuse.txt`: `reuse_vs_triton_inkling2.py`, which reports the reuse path vs every GEMM on Triton (fwd+bwd ms, peak MiB) for MoE EP1 / EP8 rank and the 8 dense layers, plus the bit checks behind the reuse. Also, `dense_*.jsonl` now has a `triton` row next to `fast` (`fast` is the reuse path). In `bench.json` the `triton_*` columns now time the model's path, with `torch._grouped_mm` expert GEMMs; only `triton_bwd_gemms_ms` calls the Triton GEMMs directly | no gate; idle GPU as before |

A `DIFFERS_FROM_H100_R1` line or any failed M1 test is a finding: keep it as it is under `not-green-attempts/`, and report it. Results go to the same results branch, under `results/moe-M*-r2/`.

The rest of this file is the r1 runbook. Its stage commands, rules and redaction apply unchanged.


## Why

INK-56 (RFC #736) makes Miles training and SGLang rollout of Inkling-2-Mini agree bit for bit. Both sides run the same RL-Kernel forward. This part adds the MoE path's tensor-core Triton kernels:

- router gate GEMM, 2304 → 128, FP32 output;
- grouped gate/up GEMM with the softcapped SwiGLU `4·tanh(g/4) · sigmoid(g) · 25·tanh(u/25)`;
- grouped down GEMM;
- a deterministic backward with no atomics.

They replace the scalar `_C` kernels, which compute one output per thread.

The same kernels in dense mode are the strict model's tensor-core GEMM backend (`rl_engine/models/inkling2/dense_linear.py`). It is registered in `strict.ops` as `"tc"` and selected by `ARITH=v2`. It covers every dense linear of the strict model:
- QKV and the rel, gate and sink projections, and wo;
- the message controllers and the dynamic-conv projections;
- the router and the experts;
- the 2304 → 200058 FP32 LM head.

It replaces the FP32-FFMA `det_gemm` tile and has the same row-independence contract. Its bits differ from det.

The kernels must be **row independent**: a token's output on an expert depends only on that token's input and the weights. It must not depend on how many rows share the expert, where the row sits, or the batch size. Then EP8 training and EP1 inference give the same bits. Two runs of the backward must also give identical bits.

On B200 (SM100) all of this holds. This round proves it on H100 (SM90). It also measures speed against `torch._grouped_mm`, SGLang's `grouped_gemm_triton` and the scalar `_C` path.

Code: commit `fdaac3df7`, made of:
- the kernels (`2ae43a53b`);
- the SM90 fixes (`875fff8f4`);
- the faster router backward and the CUDA-context fix (`391338306`);
- the dense GEMM backend (`0bcb26dc0`);
- a per-thread context bind (`d6038218e`);
- the benchmark (`87f51de3a`);
- narrow-output tiles, deeper pipelines and leaner launches (`796876ffd`);
- `FAST_LINEAR_OPS`, the dense linear with the cast in the epilogue (`fdaac3df7`).

The tile width is chosen from the weight's output width N and the dtype (the next power of two ≥ N, from 32 up). The pipeline depth is chosen from the tile width, the dtype and the architecture. Neither ever depends on the row count. `reference/code-ids.txt` lists the blob and tree ids of every file these stages use. Every stage checks them first, so the round can run from any branch that contains those files unchanged.

## SM90 differences (checked on B200 by cross-compiling for sm_90a; never run on an H100)

Cross-compiling showed three problems, all fixed in `875fff8f4`:

1. **TMA gather needs SM100.** ptxas rejects `tile::gather4` on sm_90a. On SM90 the fused token gather becomes `index_select` plus a plain TMA load. Every row still does the same arithmetic.
2. **4 warps spill on SM90.** The 128×256 FP32 accumulator lives in registers there: about 2.1 KB of spill stores for the GEMM and 2.7 KB for the weight gradient. On SM90 these kernels use 8 warps, which gives 0 spills; the GEMM needs 229408 B of shared memory, the limit is 232448 B. Warp specialisation is Blackwell-only and is off on SM90.
3. **The router forward did not fit SM90 shared memory.** With FP32 output and BLOCK_N=256 it needed 327712 B. FP32-output GEMMs now use BLOCK_N=128 on every architecture, chosen by dtype and never by row count (196640 B on sm_90a).

The tile shapes and the K order are otherwise unchanged. The test `test_sm90_code_path_gives_the_same_bits` runs the SM90 branch on B200 and gets the same bits as the default branch. Whether the SM90 MMA (wgmma) gives the same bits as SM100 is unknown. Different bits from B200 are therefore **not** a failure; every gate below compares H100 with H100.

## Toolchain: Triton 3.7.1 vs 3.8.0

The kernels were developed under torch 2.13.0 + Triton 3.7.1. The end-to-end runs use the image, with torch 2.14.1 + Triton 3.8.0. Triton 3.8 is known to change the code generation of some floating-point chains elsewhere in INK-56, so this was checked on B200 with torch 2.14.0 + Triton 3.8.0:
- all MoE/dense/router/merge tests pass (98 passed);
- the M2 fingerprints are identical to the 3.7.1 reference for every tensor (router, routes, MoE rows, merge, `d_x`, `d_w13`, `d_w2`, router gradients);
- forward, dX and dW hashes of every strict dense layer shape are identical between the two versions;
- both compile gates (sm_100, sm_90a) pass.

No inline-PTX hardening was needed. The activation's elementwise chain has no multiply-add pair that could be contracted. `reference/b200-image-e99be2ebb/` holds the four stage outputs of the B200 dry run inside the image, on this branch's code. M0 passed (VERSIONS_AS_IMAGE, CODE_OK, compile gate); M1 had 98 passed and 2 skipped (no `_C`); M2 was RUNS_IDENTICAL and every fingerprint equals the 3.7.1 reference; M3 ran on an idle GPU. Compare H100 against those files. The older `reference/b200-*.json*` files are the 3.7.1 runs; the fingerprints are the same.

## Stages

| Stage | What | Hardware | Time (B200 dry run) | Upper bound |
| --- | --- | --- | --- | --- |
| **P** | fetch the pinned SGLang file (login node, internet) | none | 1 min | 5 min |
| **M0** | environment, code ids, optional in-place `_C` build, SM90 compile probe | 1 H100 | 2 min (+1–15 min build) | 30 min |
| **M1** | tests | 1 H100 | 2 min | 20 min |
| **M2** | fixed-input fingerprints in two processes, tile probe | 1 H100 | 3 min | 15 min |
| **M3** | timings (MoE + dense) | 1 H100, **idle** (nothing else on that GPU) | about 10 min | 60 min |

Run all four stages on one GPU, in order, in any free single-GPU slot. They do not need a whole node or the 2×4 queue. M3 needs the GPU to itself; the other GPUs of the node may be busy.

## Rules

- **Detached worktree, no edits.** `git status --porcelain --untracked-files=no` must be empty (the stages check it). Change no file, test, bound or script.
- **Run inside the Miles image, unchanged.** It ships **torch 2.14.1+cu130 and Triton 3.8.0**, the toolchain of the end-to-end runs.
  - Use `<WORK>/images/miles-inkling2-mini.sqsh`. It is the image of the miles handoff `handoff/h100-miles-inkling2-20261126`, H0 digest `amd64 sha256:0a106222fae2ac646cbd8ca69b2d883dcd1da866b29d0b322e1bcbbbd8f789fa`. Reuse the imported file; don't import it again.
  - No `pip install`, inside or outside the image. The repo is used through `PYTHONPATH` only.
  - M0 stops (rc 94) if the versions differ. Report that and run nothing else.
- **`_C` is optional.** It is needed only for the scalar baseline and one comparison test, and is off by default. If wanted, M0 builds it in place in `<REPO>` (`BUILD_C=1`) for the visible GPU's architecture; never `pip install -e`. Without it, M1 skips that one test and M3 has no scalar rows.
- **Failures as they are.** A failed or interrupted attempt is copied unchanged to `not-green-attempts/moe-<stage>-<TAG>/`. Rerun only with a new `TAG`; the scripts refuse an existing run directory (rc 92). Never change code to make a gate pass.
- **Push only the results branch.** No PR, no comment. `git commit -s`, no AI attribution lines.

## Setup

Placeholders:
- `<REPO>`: a clean **clone** of this handoff branch head (the code is in it). Don't use a `git worktree`: its `.git` points into another repository that isn't mounted in the container, so the code-id check fails with rc 93;
- `<WORK>`: working directory with `images/`, `inputs/`, `runs/` and `jobs/`, about 2 GB free;
- `<PART>`, `<ACCOUNT>`: your Slurm partition and account. Job names stay `exp`.

Every stage is one job on one GPU inside the image: `scripts/run_1gpu.sbatch <stage>`.
- The container mounts only `<WORK>` and `<REPO>`.
- HOME and the Triton cache live in the run directory, so every run compiles fresh for SM90.
- Git's `safe.directory` comes in through environment variables, so the code-id check works on the mounted repo.
- The launcher asks for `--gres=gpu:1 --cpus-per-task=8 --mem=64G`. If your cluster names GPUs differently, change only the resource lines and report it.

```bash
SB="sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/jobs/exp-%j.out"
mkdir -p <WORK>/jobs
X="--export=ALL,WORK=<WORK>,REPO=<REPO>,TAG=r1"
R=<REPO>/h100-handoff/ink56-moe-kernels/scripts/run_1gpu.sbatch
```

### Alternative: inside a 1×4 or 2×4 step, one GPU per stage

The four stages need only one GPU each and can run at the same time in one container step that holds several GPUs. Each stage is pinned to one GPU with `CUDA_VISIBLE_DEVICES=<k>`; don't use `--overlap`.
- pyxis sets `NVIDIA_VISIBLE_DEVICES=all`, so the step sees all of its GPUs.
- A stage only requires that torch sees exactly one device after the pin.
- M3's idle check queries only the pinned GPU. It finds that GPU by the UUID torch reports, through `nvidia-smi -i <UUID>`, so CUDA and nvidia-smi numbering cannot be mixed up. The UUID is not written to any output.
- Give M3 a GPU nothing else uses. The other stages may run on the other GPUs meanwhile.

```bash
srun --jobid=<step job> --container-image=<WORK>/images/miles-inkling2-mini.sqsh --container-remap-root \
     --no-container-mount-home --container-mounts=<WORK>:<WORK>,<REPO>:<REPO> --container-workdir=/root \
     bash -c 'S=<REPO>/h100-handoff/ink56-moe-kernels/scripts/run_stage_in_container.sh
       export WORK=<WORK> REPO=<REPO> TAG=r1 SGL=<WORK>/inputs/sglang_inkling_moe.py
       (CUDA_VISIBLE_DEVICES=1 bash $S m0_env; CUDA_VISIBLE_DEVICES=1 bash $S m3_bench) > <WORK>/jobs/moe-gpu1-r1.log 2>&1 &
       (CUDA_VISIBLE_DEVICES=0 bash $S m1_tests; CUDA_VISIBLE_DEVICES=0 bash $S m2_determinism) > <WORK>/jobs/moe-gpu0-r1.log 2>&1 &
       wait'
```

Gates, outputs and run directories are the same as with `run_1gpu.sbatch`, which calls the same `run_stage_in_container.sh`. M0's `env.txt` lists every GPU of the step; only the pinned one is used.

 (login node with internet)

This is SGLang `99f0be56` (the commit in the Miles image), a single file. The benchmark imports it with stubs, so no SGLang install is needed.

```bash
mkdir -p <WORK>/inputs
curl -sSfL -o <WORK>/inputs/sglang_inkling_moe.py \
  https://raw.githubusercontent.com/sgl-project/sglang/99f0be56153d55b79b08301543ab046583890ccc/python/sglang/kernels/ops/moe/inkling_moe.py
sha256sum <WORK>/inputs/sglang_inkling_moe.py   # e958f503548dc57d48cbdcae0cdf02f9bcbdf788c79c24448294d6d56e945686
```

## M0: environment, code, compile probe

```bash
$SB $X --time=00:30:00 $R m0_env            # add ,BUILD_C=1 to X to build _C
```

Outputs go to `<WORK>/runs/moe-M0-<TAG>/`: `env.txt`, `code_check.txt`, `version_check.txt`, `build_c.log`, `c_extension.txt`, `compile_probe.jsonl` and `stage.log`.

**Gate:** `CODE_OK`, `VERSIONS_AS_IMAGE`, and the last line of `compile_probe.jsonl` has `"gate": true` and `"arch": "sm_90"`. The gate requires every kernel config the library launches on SM90 to:

- compile (ptxas rc 0);
- fit shared memory;
- have **0 spill stores**.

Expected values, from cross-compiling on B200:

| kernel (SM90 launch config) | shared memory (B) | registers | spill stores |
| --- | --- | --- | --- |
| grouped GEMM, nk and kn, 8 warps | 229408 | 185 / 202 | 0 |
| router forward, BN=128 | 196640 | 122 | 0 |
| router / LM-head dX, hi/mid/lo pieces (3 TMA loads, 2 stages) | 163872 | 104 | 0 |
| wgrad (experts and hi/mid/lo row blocks), 8 warps | 98336 | 162 | 0 |
| split3 / row-block split | 0 | 32 | 0 |
| dense N=24 (sink), BN=32, 8 stages; odd output stride | 172096 | 96 | 0 |
| dense N=64 (controller), BN=64, 8 stages | 213056 | 128 | 0 |
| dense N=128 BF16 / FP32 (router), BN=128, 4 stages | 163872 / 196640 | 192 / 168 | 0 |
| dense N=200058 FP32 (LM head), BN=128, 4 stages | 196640 | 168 | 0 |
| router dW chunk sum | 0 | 32 | 0 |
| activation forward / backward | 0 | 48 | 0 |

The row `grouped_gemm nk=True gather=True` is **expected to fail** on SM90 (`tile::gather4 ... requires sm_100`). It has `"in_gate": false`: it records why the library avoids that path on SM90.

If `build_c rc` is not 0, keep `build_c.log` and continue. M1 then skips one test, and M3 has no scalar rows.

## M1: tests

```bash
$SB $X --time=00:30:00 $R m1_tests
```

**Gate:** `tests.txt` has **0 failed**.

On B200 all passed. Without `_C` the cluster run had 77 passed and 1 skipped in `test_moe_triton.py` + `test_dense_linear.py`; with `_C` that skip passes too. The files:

- 26 in `test_moe_triton.py`;
- `test_dense_linear.py`, about 51 tests. It checks every strict dense layer shape (N 24 … 200058, K 64 … 4608) for row invariance, a deterministic backward, accuracy against FP64, and the three call patterns of the strict model's GEMM registry. It also covers the concat API and CUDA-graph capture;
- 10 in `test_router.py` and `test_expert_merge.py`.

On SM90, expect:

- **3 skipped**: `test_tile_shape_does_not_change_bits_on_sm100[*]`, which is SM100-only.
- **1 more skipped** if `_C` was not built: `test_grouped_expert_gemm_triton_vs_native_c`.
- **Possibly 1 xfail**: `test_forward_matches_torch_grouped_mm_bitwise` xfails if `torch._grouped_mm` gives other bits on H100. Report it; it is not a failure.

Every invariance test must pass on H100. Each one is bitwise:

- sub-batch, single token, permutation and a crowded expert;
- EP8 shards vs EP1;
- stacked vs interleaved `w13`;
- the backward run three times;
- the router's row invariance and backward determinism, including the chunked router dW (1024 / 5000 / 70001 rows);
- the SM90 path;
- a launch from a fresh thread with no CUDA context. This guards a bug seen on B200 (`invalid device context` when encoding a TMA descriptor), fixed in `391338306`.

A failure in any of them is a real finding: keep the log.

## M2: determinism fingerprints and tile probe

```bash
$SB $X --time=00:20:00 $R m2_determinism
```

`determinism_hashes.py` builds fixed inputs from a CPU generator, so the bytes are the same everywhere. It records the sha256 of:

- the router logits and both router gradients;
- the routes;
- the routed rows and the merged output;
- `d_x`, `d_w13` and `d_w2`.

It runs twice, in two separate processes.

**Gate:** `runs_compare.txt` says `RUNS_IDENTICAL`, and every non-`info_` check in `hashes_run*.json` is `true`. Those checks are all bitwise: sub-batch, single token, permutation, interleaved layout and EP8 shards.

Informational, not gates:

- `same_as_reference`: equality with B200 (`reference/b200-hashes.json`), per tensor;
- `info_equal_torch_grouped_mm`;
- `tile_probe.jsonl`: whether other tile shapes give the pinned bits on SM90. On B200 all of them did.

## M3: timings (idle GPU)

```bash
$SB --export=ALL,WORK=<WORK>,REPO=<REPO>,TAG=r1,SGL=<WORK>/inputs/sglang_inkling_moe.py --time=01:00:00 $R m3_bench
```

- rc 96 means the GPU was not idle (`gpu_idle.txt`). That is not a result: rerun with a new `TAG`.
- rc 95 means the SGLang file's sha256 does not match.

The benchmark covers these cases (Inkling 2 Mini: D 2304, F 1152, top-8):

- EP1 with 128 experts at T = 64, 1024, 4096 and 16384 tokens;
- one EP8 rank with 16 experts at T = 4096 and 16384.

For each case it times:

- the full forward, and forward plus backward;
- the GEMMs alone: Triton vs `torch._grouped_mm` vs SGLang `grouped_gemm_triton`;
- the router, against TorchTitan's `HiMidLoLinear` backward (`hi_mid` and `hi_mid_lo` pieces) and the FP32 fallback;
- the scalar `_C` path, up to T = 4096 (on B200 the scalar forward plus backward at T = 4096 takes 18 s per call).

M3 also times the dense backend (`benchmark_inkling2_fast_linear.py`) against det-GEMM and cuBLAS on the strict model's layer shapes:
- training sizes T = 4096 / 16384 (LM head 1024 rows), and decode sizes T = 1 / 16 / 256;
- forward, and forward plus dX plus dW, as direct calls;
- `*_gpu_ms` is the same work replayed from a CUDA graph, so it is GPU time only.

`dense_*_table.md` puts H100 next to the idle-B200 reference (`reference/b200-dense-*.jsonl`, measured on an idle B200 at `796876ffd`). B200 GPU-only ms, fast / det / cuBLAS:

| layer, T | forward | forward + dX + dW |
| --- | --- | --- |
| wq or wo, 16384 | 0.15 / 1.41 / 0.140 | 0.533 / 7.12 / 0.436 |
| sink (N=24), 16384 | 0.014 / 0.046 / 0.012 | 0.074 / 0.731 / 0.052 |
| router, 16384 | 0.019 / 0.078 / 0.015 | 0.199 / 0.766 / 0.322 (cuBLAS = HiMidLoLinear hi_mid) |
| LM head, 1024 | 1.04 / 5.45 / 3.03 | 10.2 / 33.6 / 22.0 |
| wq, decode T=1 | 0.019 / 0.030 / 0.009 | - |

Wall time adds about 45 µs of launch overhead per fast call on B200; `torch.mm` adds about 12 µs. The overhead is Triton's launcher, and it disappears under CUDA graphs.

`bench_table.md` puts the H100 numbers next to `reference/b200-bench.json`, measured on an idle B200 with the kernels of `2ae43a53b`. Since then `875fff8f4` changed the router forward tile and the SM90 path, and `391338306` made the router backward faster, so the router rows of that reference are slower than the current code. Selected B200 values (ms):

| case | Triton fwd | torch fwd | Triton fwd+bwd | torch fwd+bwd | scalar `_C` fwd+bwd |
| --- | --- | --- | --- | --- | --- |
| EP1 T=1024 | 0.44 | 0.66 | 1.79 | 2.33 | 4175 |
| EP1 T=4096 | 0.72 | 1.34 | 2.56 | 4.76 | 18041 |
| EP1 T=16384 | 2.15 | 5.00 | 7.30 | 15.33 | - |
| EP8 rank T=16384 | 1.84 (1132 TFLOPS) | 4.45 | 6.15 | 12.17 | - |

No gate; report the table. One bitwise field is worth a line in the report: `triton_vs_torch_bitwise`.

## Return

Branch `handoff/h100-ink56-strict-results-<date>` on the fork (shared by all INK-56 parts). Directory layout:

- `results/moe-M0/` … `results/moe-M3/`: the green run directories, copied unchanged;
- `not-green-attempts/moe-<stage>-<TAG>/`: every other attempt.

Contents:

- **M0:** `env.txt`, `code_check.txt`, `version_check.txt`, `build_c.log`, `c_extension.txt`, `compile_probe.jsonl`, `stage.log`.
- **M1:** `tests.txt`, `stage.log`.
- **M2:** `hashes_run1.json`, `hashes_run2.json`, both `.log` files, `runs_compare.txt`, `tile_probe.jsonl`, `stage.log`.
- **M3:** `bench.json`, `bench.txt`, `bench_table.md`, `dense_{train,decode}.jsonl` / `.txt` / `_table.md`, `gpu_idle.txt`, `gpu_before.txt`, `gpu_after.txt`, `compute_procs_after.txt`, `sglang_sha.txt`, `stage.log`.
- **Summary:** a `SUMMARY.md` with one line per stage (gate pass/fail), the M3 table, and the timing comparison with B200.

Redaction before pushing:

- `finish` in every stage already replaces `<W>`, `<WORK>` (the run directory), `<E>`, `$HOME`, the user name and the host name (written as `node-a`).
- Then run `bash $H/leak_scan.sh <results dir>`. Fix every hit by hand until it prints `LEAK_SCAN_CLEAN`.
- Nothing may remain that names the cluster, a job, a partition, a node, a user, a path, an IP, an email, a UID/GID, a PCI id or a GPU UUID. Hosts become `node-a` / `node-b`.
- `git add -f` the `*.log` files.

There are no binary outputs (JSON, text and Markdown only). If you add one, copy it byte for byte and check that it loads before committing.

## What has not been run on any H100

Nothing here has run on SM90 hardware. What was checked on B200:

- M0, M1 and M2 ran end to end from these scripts (`TAG=dry1`), all gates green.
- M3 stopped correctly at the idle check (rc 96) on the shared B200.
- `compile_probe.py --target 90` cross-compiled every SM90 launch config, with the numbers in the M0 table.
- The SM90 code path ran on B200 and gave the same bits.

Not covered: Hopper's runtime behaviour and its MMA bits, and whether `torch._grouped_mm` or SGLang agree with these kernels on H100.
