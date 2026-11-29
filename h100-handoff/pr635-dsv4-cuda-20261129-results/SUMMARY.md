# H100 results: #635 DeepSeek-V4 batch-invariant stack (handoff `13413e022`, code `7377e0b3d`)

Data only; the conclusions are the owner session's. **S0 is done** (with enroot, README "S0 on this cluster"); the R steps follow and are added as they finish.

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

## Steps

| Step | Verdict |
|---|---|
| S0 preflight, data, image, `setup.sh rlkernel` | done (third S0b attempt) |
| R1, R2, R3a, R4, R3b, R5 | to follow |
