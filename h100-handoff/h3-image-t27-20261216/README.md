# H100 handoff T27: #1176 on one H100 (strict GEMM lowering fingerprint, `enable_fp_fusion=False`) (2026-12-16)

## Why

RFC #738 (MiniMax-H3-Image). #1176 makes two changes and says H100 was not run:

- `enable_fp_fusion=False` on the full-K FP32 GEMM (`det_gemm._triton_gemm_fp32`) and the H3 projection kernel (`h3_projection.gemm`) on NVIDIA. It claims the flag changes no byte: neither kernel has a multiply outside `tl.dot`. That was shown by compiling for sm_90 and by running on B200 (sm_100); it has not been run on an sm_90 GPU.
- A tool, `tools/validation/operators/triton_lowering_fingerprint.py`, that compiles or runs every strict GEMM entry and records its FP instruction sequence and output digest, with tests.

T27 checks both on one H100:

- **A. The flag changes no output byte on sm_90.** The tool runs all 16 entries natively (`emit --execute`) at #1176's base `34af49455` and head `1bd4b9d3f`, in the torch 2.13 / Triton 3.7.1 venv (`V`) and the torch 2.14 / Triton 3.8.0 venv (`VO`). The base run uses the head's tool file with the base's `rl_engine`. Every output digest must be equal at base and head. On H100 this includes the four wgmma entries, which cannot run on B200.
- **B. Tests.**
  - At the head: the fingerprint test file, then `test_det_gemm_fp32.py` and `test_det_gemm.py` in the same pytest process. That order is what caught the cache leak #1176 fixes.
  - At the base: the two GEMM files.
  - Gates: the fingerprint file has no failure, and the GEMM files fail at the head exactly as at the base.

Reported, not gated:
- the head's outputs in `V` against `VO` (do the two Tritons give the same bytes natively on sm_90?);
- a compile-only emit for sm_90 and sm_100 in each venv. It should match B200's `reference/b200/compile-*.json`, since it uses the same Triton and a forced target.

No build and nothing installed. One GPU.

## Code

```bash
# #1176's base (#895's head) and head, both on the fork; shallow clean checkouts
git init -q <BASE1176> && git -C <BASE1176> fetch --depth 1 https://github.com/fusheng-ji/RL-Kernel.git 34af49455b7a26a8e556eed825c8392ba3f6c1d8 && git -C <BASE1176> checkout -q FETCH_HEAD
git init -q <HEAD1176> && git -C <HEAD1176> fetch --depth 1 https://github.com/fusheng-ji/RL-Kernel.git 1bd4b9d3f7a97080bccbfb0c50c7b84b61cbd1a4 && git -C <HEAD1176> checkout -q FETCH_HEAD
git -C <BASE1176> rev-parse HEAD   # must be 34af49455b7a26a8e556eed825c8392ba3f6c1d8
git -C <HEAD1176> rev-parse HEAD   # must be 1bd4b9d3f7a97080bccbfb0c50c7b84b61cbd1a4
```

## Environment

| `t27.sh` variable | What | From |
|---|---|---|
| `V` | Diffusers `875373ac` venv (torch 2.13, Triton 3.7.1) | T13-a (`<V>`) |
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, Triton 3.8.0) | T13-b (`<VO>`) |
| `CUDA13` | CUDA 13.0 toolkit (`bin/ptxas`; every run uses this ptxas) | T21 |
| `BASE1176`, `HEAD1176` | the two checkouts above | this task |
| `OUT` | `<OUT>/T27`, empty | this task |
| `THIS_DIR` | this folder | this task |

Optional: `T27_TMP` (default `/tmp`), a short node-local folder for Triton caches. **Never set `PYTORCH_CUDA_ALLOC_CONF`.**

## Allocation

One H100 (the script sets `CUDA_VISIBLE_DEVICES=0`), not exclusive. On B200 the whole script took 8.3 min. Ask for **1 h**; each pytest call has a 60 min `timeout`.

## Run

```bash
export V=<V> VO=<VO> CUDA13=<CUDA13> BASE1176=<BASE1176> HEAD1176=<HEAD1176> OUT=<OUT>/T27 THIS_DIR=<this folder>
bash $THIS_DIR/t27.sh
```

`t27.sh` refuses to start if `OUT` is not empty, or if a checkout is at another commit or modified. It writes:
- per venv and side: `import-*.json` (which `rl_engine`, torch, Triton, capability), `exec-*.json` and the logs, and `tests-*.log` / `.txt`;
- per venv: `compile-*.json`;
- `diff-exec-V-VO.json` and `diff-compile-V-VO.json`;
- `nvidia-smi.txt`, `phases.txt` and `commits.txt` (clean before and after);
- `summary.json` / `summary.txt`, written by `compare.py`.

**Stop rules:** if something fails, do not change any setting and do not retry; report it and collect everything as below.

## What is a pass

`summary.json` `ok: true`, i.e. every gate true:

- `a_V_sm90`, `a_VO_sm90`: base and head ran on compute capability 9.x;
- `a_V_checkouts_used`, `a_VO_checkouts_used`: `rl_engine` was imported from the checkout on `PYTHONPATH` on both sides;
- `a_V_no_entry_error`, `a_VO_no_entry_error`: all 16 entries ran at both sides (on H100 the wgmma entries run too);
- **`a_V_base_equals_head`, `a_VO_base_equals_head`: every entry's output digest is equal at base and head** (the claim of #1176);
- `tests_V_fingerprint_pass`, `tests_VO_fingerprint_pass`: the fingerprint test file has no failure (14 tests);
- `tests_V_gemm_no_new_failure`, `tests_VO_gemm_no_new_failure`: `test_det_gemm_fp32.py` + `test_det_gemm.py` fail at the head exactly as at the base. On B200 the same 27 (Triton 3.7.1) and 25 (Triton 3.8.0) fail at both; that run uses the source tree without the native extension built.

Please also report `V_vs_VO_outputs` from `summary.json`. It is not a gate, but it is the cross-Triton answer on sm_90.

## What to commit

Under `results/T27/` on `handoff/h100-h3-image-results-20261123`, as a fast-forward from its current tip:
- everything in `<OUT>/T27`;
- `launch.txt` (how it was started, any deviation);
- a `SUMMARY.md` line without site or allocation names.

Redact as usual (paths, node names, job ids, IPs), and keep every JSON parseable.

## Reference (B200)

`reference/b200/` holds the B200 dry run of this `t27.sh`: summary, `exec-*`, `compile-*`, `import-*`, `diff-*` and the test summaries. It is `ok: false` on purpose:

- `a_*_sm90` are false (capability 10.0);
- every other gate is true:
  - all 16 entries ran in both venvs, and base equals head for every output;
  - the fingerprint tests passed: 108 / 110 passed at the head against 94 / 96 at the base, which is 14 more;
  - the GEMM failures are the same 27 / 25 at base and head;
  - the checkouts were clean before and after.
- Reported: `V_vs_VO_outputs` on native sm_100. 14 entries are equal; `fp32_full_k.bf16_promoted` (the known interim-GEMM case #894 pins) and `tree.fp32` differ.
- Compile-only:
  - On sm_90, the FP32 chunk kernels and the tree kernels have the same instruction mix in another order under the two Tritons. Every other entry's FP sequence is identical.
  - On sm_100, every FP32 entry lowers differently.

On H100 every gate must be true.
