# H100 results: #635 DeepSeek-V4 batch-invariant stack (handoff `13413e022`, code `7377e0b3d`)

Data only; the conclusions are the owner session's. **S0 is done** (with enroot, README "S0 on this cluster"). R1 is done (2 failures). **R2 (the gate) did not pass**, so R3a and later were not started (README).

## Head check
- Code under test: `7377e0b3df232ce4fdad1647daf53ddc3171093a`, equal to upstream `refs/pull/635/head` (checked with `git ls-remote` on 2026-11-29 at 03:09Z, 14:01Z and before each update).
- The handoff tree was fast-forwarded `51c4c96c0` -> `ecb7c5128` -> `e567b2850` -> `13413e022`; each step changed only `h100-handoff/pr635-dsv4-cuda-20261129/` (`README.md`, `enroot_run.sh`).

## Hardware
- GPU node of the S0b step: node-a of `<JOB_4>`, 4 × NVIDIA H100, 95830 MiB, driver 580.173.02 (`S0/s0b-nvidia-smi-host.txt`); only this job on the node at the start (`S0/s0b-exclusive.txt`).

## S0
- **First attempt (03:09–04:32Z and 14:01Z):** stopped at README step 2: glibc 2.35 on the login node and the GPU nodes, no singularity / apptainer (`not-green-attempts/S0-glibc-2.35-no-singularity/`). The handoff then moved S0 into an enroot container.
- **S0a (login node, 14:15–14:25Z):** download env `<E2E>/envs/dl` (Python 3.12.16, huggingface_hub 2.5.0; `S0/dl-env.log`). `LAYERS=2` and `LAYERS=4 bash setup.sh data`: `missing shards []`; layer types `[0, 0]` and `[0, 0, 4, 128]` (`S0/data-L2.log`, `S0/data-L4.log`). Checkpoint 149 GB. Downloads ran without `HF_TOKEN`.
- **S0b image (15:28–15:30Z):** `nvidia/cuda:13.0.2-devel-ubuntu24.04` imported, `git curl ca-certificates patch procps` added, exported to `<E2E>/enroot/cuda13-u2404-tools.sqsh` (`S0/image/`). Reused afterwards, not re-imported.
- **S0b attempt 1** (`enroot_run.sh` `ecb7c5128`): `setup.sh rlkernel` stopped after 2 s with `need conda (or mamba) on PATH` (`not-green-attempts/S0b-setup-no-conda-on-PATH/`).
- **S0b attempt 2** (`e567b2850`): "rlkernel env ok", but the env was written into the container's own filesystem because no host variable reaches the container on this cluster (`not-green-attempts/S0b-env-in-container-rootfs/`).
- **S0b attempt 3** (`13413e022`, 18:44–19:26Z): `enroot remove -f pr635` first (`S0/s0b3-enroot-remove.txt`). `S0/container.txt`: glibc 2.39, Ubuntu 24.04.3, `CUDA_VERSION=13.0.2`, nvcc 13.0 V13.0.88, 4 × H100 visible, git / curl / patch / procps, sha256 of both `.sqsh`; environment check `LORA_E2E_ROOT=<E2E> HOME=<E2E>/home PYTHONNOUSERSITE=1`, `PATH` starting with `<CONDA_ROOT>/bin`, `conda` found, `CONTAINER`, `PYTHONPATH`, `CUDA_HOME` unset.
  - `setup.sh rlkernel` exit 0 in 40 min (`S0/setup-rlkernel.log`):
    `torch 2.13.0+cu130 13.0 | vllm 20260817.dev33+g1a6542cde | deep_gemm 2.6.1+e21c821 | flash_mla 1.0.0+a8f794d | gpus 4 NVIDIA H100`, `rlkernel env ok`.
  - pip printed one dependency conflict: `pyvers 0.1.0 requires packaging<26.0,>=25.0, but you have packaging 26.4`.
  - The env is on `<E2E>` (`<E2E>/envs/rlk/bin/python` exists); `<HOME>/dsv4-lora-e2e` does not exist inside the container; no file left under `<E2E>/home/.enroot_run/` (`S0/s0b3-env-location.txt`).
- No package was installed at a nearest version.

## R1: single-GPU regression (node-a of `<JOB_4>`, GPU 0, 19:28–19:43Z)
- Inside the container (`bash $HO/enroot_run.sh bash -c '…'`, the README's exports, the `python -c` check and `pytest`). Only this job on the node and no other step of it there (`R1/exclusive.txt`); the #635 setup had ended, grid-fa4 F1 ran on node-b of the same job.
- `R1/ext-check.txt`: `_C` inside `<RLK>`, `sm90_moe_fc1_swiglu_quant_forward` present, SM count `132`.
- `R1/pytest.txt`: **`2 failed, 1181 passed, 72 skipped`** in 884.7 s (H200: 1217 passed, 72 skipped).
  - `tests/ops/mhc/test_dsv4_mhc_golden.py::test_batch_invariant[cpu]` (line 188): `torch.equal(a[2:4], b)` is false; the CPU mHC pre-op over rows 2–3 of a batch of 6 differs bitwise from the same rows alone (the printed values agree to 4 digits).
  - `tests/models/deepseek_v4/test_dsv4_model.py::test_load_from_directory`: `torch.OutOfMemoryError` in `sm90_moe_expand_w8` (`rl_engine/moe/backends/sm90_fused_mlp.py:243`), allocating 4.00 GiB with 1.87 GiB free of 93.09 GiB; the pytest process held 91.21 GiB at that point.
  - Skip reasons (`-rs`): Ascend NPU required (48), requires at least two CUDA devices (20; R1 has one GPU visible), `triton_kernels` and `torchao` optional baselines (1 each), `DSV4_REF` not set (1), `DSV4_META` not set (1).
- Not rerun. On the user's go-ahead, R2 started anyway (the README gates on R2).
- Count: 2 + 1181 + 72 = 1255 collected (H200: 1217 + 72 = 1289). Per-directory counts cannot be taken from this log: `pytest -q` prints progress dots, no per-test lines (`grep -oE '^tests/[^:]+'` only finds the three traceback lines of the two failures).
- **Isolation checks, diagnostic data only** (`R1/diag/`; node-a of `<JOB_4>`, GPU 0, 19:47–19:48Z, same container and R1 exports, each test in its own process; R1 stays at 2 failed):
  - `test_dsv4_model.py::test_load_from_directory` alone: **1 passed** in 26.1 s (`load-alone.txt`).
  - `test_dsv4_mhc_golden.py::test_batch_invariant[cpu]` alone: **1 failed** (`mhc-cpu-alone.txt`); with `OMP_NUM_THREADS=1`: **1 failed** (`mhc-cpu-omp1.txt`).
  - `cpu.txt`: AMD EPYC 9254 24-Core, 2 sockets × 24 cores × 2 threads, 2 NUMA nodes; torch CPU capability `AVX512`; ATen OpenMP backend, 46 threads (`OMP_NUM_THREADS` not set), MKL 2024.2, oneDNN v3.12.0.

## R2: gate on the real checkpoint (`LAYERS=2 GATE_GPU_UTIL=0.8 bash run.sh gate`, node-a of `<JOB_3>`, 19:43–19:54Z) — NOT PASSED
- Inside the container; only this job on the node and no other step of it there (`R2/exclusive.txt`). `run.sh gate` exited 0 (each check runs through `tee`); `R2/gate-verdict.txt` is the check of the five outputs.
- `R2/run/` holds the run directory's logs and JSON reports (`dump/` is removed by `run.sh`); `run_info.txt`: rl-kernel `13413e022` tree, torch 2.13.0+cu130, vllm 20260817.dev33+g1a6542cde, verl 8c047f4d, deep_gemm 2.6.1+e21c821, flash_mla 1.0.0+a8f794d, 4 × H100.

| check | result |
|---|---|
| `vllm_gate` | **failed in its vLLM phase, no JSON**: `RuntimeError: dsv4_q_norm_rope: cache must be uint8 [blocks, >= block_size * 584]`, raised in `rl_engine/kernels/ops/cuda/attention/dsv4_attention.py:252` (`q_norm_rope_kv_insert`), called from `rl_engine/integrations/dsv4/vllm_model.py:595` inside vLLM's `deepseek_v4/attention.py:386` |
| `vllm_gate_lora` (`--lora 16,32,7`) | **failed the same way, no JSON** |
| `vllm_ablation` (`--non-bi --lora 16,32,7`) | **failed, no JSON**: `ValueError: Mismatched k_cache.shape[2]` in vLLM's `dequantize_and_gather_k_cache_cutedsl` (`k_cache: Tensor([n2, 64, 584], uint8)`) |
| `layerwise_gate` | **GATE PASS (2108 tokens)** |
| `verl_engine` | **VERL ENGINE PASS** |

- Not rerun, no setting changed. Per the README, R3a, R4, R3b and R5 were not started.
- **Diagnostic, data only** (`R2/diag/`; node-a of `<JOB_3>`, GPU 0, 20:08Z): the `vllm_gate` vLLM phase alone, R2's settings plus `VLLM_LOGGING_LEVEL=DEBUG` (`check_dsv4_vllm_gate.py --ckpt <L2> --gpu-util 0.8 --phase vllm`, `--dump`/`--out` under `R2/diag/`, `use_rlk_env`'s variables and `PYTHONPATH=<RLK>` as in `run.sh gate`). It failed the same way (`exit=1`, `RuntimeError: dsv4_q_norm_rope: cache must be uint8 [blocks, >= block_size * 584]`), during the sparse MLA warm-up inside `_initialize_kv_caches` (`Warming up DeepSeek V4 sparse MLA attention for mixed tokens=16`).
  - KV cache lines in `vllm_gate-debug.log`: `Setting kv cache block size to 256 for DEEPSEEK_SPARSE_SWA backend`; `Initial free memory: 92.54 GiB; Requested memory: 0.800000 (util), 74.47 GiB`; `Available KV cache memory: 52.72 GiB`; `GPU KV cache size: 281,488,290 tokens, Maximum concurrency for 4,096 tokens per request: 68722.73x`.
  - The debug log has no line listing the KV cache groups or each group's block size / page size (no `kv_cache_config` / `KVCacheSpec` output at this log level).

## Steps

| Step | Verdict |
|---|---|
| S0 preflight, data, image, `setup.sh rlkernel` | done (third S0b attempt) |
| R1 | **2 failed**, 1181 passed, 72 skipped |
| R2 | **not passed**: the three vLLM gate runs fail on the KV cache shape; layerwise gate and verl engine pass |
| R3a, R4, R3b, R5 | not started (R2 gate) |
