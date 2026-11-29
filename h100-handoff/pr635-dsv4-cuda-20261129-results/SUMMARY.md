# H100 results: #635 DeepSeek-V4 batch-invariant stack (handoff `51c4c96c0`, code `7377e0b3d`)

Data only; the conclusions are the owner session's. **The round stopped at S0 step 2 (glibc), as the README says to.** Nothing was built or downloaded, and no GPU step ran.

## Head check
- `handoff/h100-pr635-dsv4-cuda-20261129` is at `51c4c96c0`; its parent is `7377e0b3df232ce4fdad1647daf53ddc3171093a`, equal to upstream `refs/pull/635/head` (checked with `git ls-remote` on 2026-11-29 at 03:09Z and again at 14:01Z).

## Hardware (GPU-node preflight, 2026-11-29 03:32Z)
- node-a and node-b (the two nodes of a 2 × 4 allocation), 4 × NVIDIA H100 each, 95830 MiB, driver 580.173.02, NV6 between every GPU pair; 755 GiB RAM. SM count not read (no Python env was built).

## S0 findings (`not-green-attempts/S0-glibc-2.35-no-singularity/preflight.txt`)
- **glibc:** `ldd (Ubuntu GLIBC 2.35-0ubuntu3.14) 2.35`, Ubuntu 22.04.5 LTS, on the login node and on both GPU nodes; the guide needs ≥ 2.38.
- **Containers:** `singularity` and `apptainer` not found on any of them; `enroot` is at `/usr/bin/enroot` on the GPU nodes only (not on the login node). The scripts support only Singularity (`CONTAINER`). Not in the README, checked additionally: `module avail` has no apptainer, singularity, charliecloud or podman.
- **Network:** GitHub, PyPI, download.pytorch.org, the verl wheelhouse (`VERL_WHEELHOUSE` of `env.sh`, `cu130/torch2.13/simple/`) and Hugging Face all answer `HTTP/2 200`, from the login node and from both GPU nodes (the GPU-node check at 03:32Z did not include the wheelhouse).
  - The first <CLUSTER> block (03:09Z) has an empty wheelhouse line: that curl went to a placeholder URL, not the wheelhouse. The second block (14:01Z) uses the URL of `env.sh`.
- **Disk:** `<E2E>` is on the shared scratch filesystem (not under home), 5.8 TB free (filesystem 96 % used).
- `nproc`, `free -g`, `ulimit -u` are in the file (the GPU-node `nproc 4` is the CPU count of the check step, not of the node).
- No package was installed, at any version.

## Steps

| Step | Verdict |
|---|---|
| S0 preflight | done (`preflight.txt`) |
| S0 glibc / container check | **STOP**: glibc 2.35, no singularity / apptainer |
| S0 `setup.sh rlkernel`, `setup.sh data` | not run |
| R1, R2, R3a, R4, R3b, R5 | not run |
