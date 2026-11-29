# H100 results: #867 DeepSeek-V4.1 single-GPU checks (handoff `b48f3d0ae`, code `befbe9e15`)

Data only; the conclusions are the owner session's.

## Head check and setup
- `git ls-remote`: `handoff/h100-pr867-dsv41-cuda-20261129b` at `b48f3d0aec751c63fe389fc1afe5d03658cdba82`; its parent `befbe9e158dcda0e142b41797441eac9eeca3a2f` equals upstream `refs/pull/867/head`. `<RLK867>` is a fresh clone of the handoff branch.
- GPU: node-b of `<JOB_3>`, one NVIDIA H100 (95830 MiB, driver 580.173.02; `Q/nvidia-smi*.txt`), GPU 0 of a step holding one GPU; only this job on the node and no other step of it there (`Q/exclusive-*.txt`). node-a ran #635's R2 and its diagnostic meanwhile, on its own GPUs.
- Env reused: the #635 round's `<E2E>/envs/rlk` (`rlkernel env ok`: `torch 2.13.0+cu130 13.0 | vllm 20260817.dev33+g1a6542cde | deep_gemm 2.6.1+e21c821 | flash_mla 1.0.0+a8f794d | gpus 4 NVIDIA H100`), inside its container (#635 `S0/container.txt`: `ldd (Ubuntu GLIBC 2.39-0ubuntu8.6) 2.39`), through #635's `enroot_run.sh` (`13413e022`) after sourcing `envset.sh`; `<RLK867>` mounted and first on `PYTHONPATH`. #867 was not installed into the env.
- Metadata (login node, S0a download env): `deepseek-ai/DeepSeek-V4.1-Flash`, revision `314113f8` (resolves to `314113f8a7dadb388215396ba5fbee2c610a04d6`), `config.json`, `tokenizer.json`, `inference/*`, 6.6 MB (`Q/meta-download.log`, `Q/meta-files.txt`). The README's `huggingface-cli` is a broken stub in huggingface_hub 2.5.0, and `hf download` takes one value per `--include`; both first attempts are in `not-green-attempts/`; the files came with `hf download … --include config.json --include tokenizer.json --include 'inference/*'` (user's go-ahead).

## Steps

| step | result |
|---|---|
| Q0 build and import (19:43–19:46Z) | `Q/build.log` `exit=0`; `Q/ext.txt`: both paths inside `<RLK867>`, `True True`; `Q/git-status.txt` empty |
| Q1 DSv4 regression on #867's tree (20:01–20:05Z) | **2 failed, 1333 passed, 72 skipped** (`Q/dsv4-regression.txt`) |
| Q2 DSv4.1 tests (20:05–20:07Z) | **1 failed, 202 passed, 1 skipped** (`Q/dsv41-tests.txt`) |
| Q3 toy layerwise gate (20:07–20:09Z) | **`exit=0`, GATE PASS (2108 tokens)**: 0 differing tokens at all 7 layers, final hidden states and log-probs identical, for rollout vs actor and rollout vs train (`Q/layerwise-toy.log`, `.json`) |

- **Q1 failures**, the same two as the #635 round's R1:
  - `tests/ops/mhc/test_dsv4_mhc_golden.py::test_batch_invariant[cpu]`: `torch.equal(a[2:4], b)` false (CPU mHC pre-op, bitwise);
  - `tests/models/deepseek_v4/test_dsv4_model.py::test_load_from_directory`: `torch.OutOfMemoryError` in `sm90_moe_expand_w8`, 4.00 GiB with 1.87 GiB free; the process held 91.21 GiB. In the #635 round this test passed when run alone.
  - Skips: Ascend NPU required (48), requires at least two CUDA devices (20), `triton_kernels` and `torchao` optional baselines (1 each), `DSV4_REF` not set (1), `DSV4_META` not set (1).
- **Q2 failure:** the same `test_dsv4_mhc_golden.py::test_batch_invariant[cpu]` (Q2 includes `tests/ops/mhc`).
  - The one skip: `tests/integrations/test_dsv4_verl_provider.py` as a whole, `needs RL-Align/verl with the engine provider boundary` (the env's verl is #635's `8c047f4d`). The branch was not installed.
  - **Differs from the README:** `tests/models/deepseek_v41/test_dsv41_act_quant.py::test_equals_the_reference_kernel` did not skip: `tilelang` is importable in `<E2E>/envs/rlk` (its deprecation warnings come from `envs/rlk/.../site-packages/tilelang`), and the test ran and passed against `DSV41_META`'s `inference/kernel.py`.
- `git status --porcelain --untracked-files=no` empty before Q0, after Q0, before the re-run and after Q3.

## The first Q run (not a test result)
- `not-green-attempts/Q1-cancelled-by-other-script/`: the Q step was cancelled at 19:55:09Z while Q1 was at about 92 %, by another session's script that took its driver for one left over after the maintenance (`<JOB_3>` was still running and the maintenance had not started). Q0 had passed; Q1–Q3 were re-run on the user's go-ahead with the same `<RLK867>` and build.
