# H100 handoff T26: #894 inert on sm_90, and #1155's grid suites, on 1 x 4 H100 (2026-12-15)

## Why

RFC #738 (MiniMax-H3-Image). Two open image PRs say parts of their evidence were not run on H100:

- **A. #894** (pin the TF32 tensor-core MMA for BF16 operands of the strict interim GEMM on sm_100). Its body says H100 is "unchanged by construction" and "not run on H100": the pin applies only on compute capability 10.x, so on sm_90 the kernel should launch exactly as before. T26 checks that: the six strict interim GEMM rows (attention out, FFN gate-up, FFN down, at the token refiner's 313 rows and transformer block 0's 4,383 rows), forward, dX and dW through `h3_block._InterimLinear`, must have the same sha256 at #894's base `3583b8dd1` and head `a63d1903a`. It is checked in both venvs the strict runtimes use: torch 2.13 / Triton 3.7.1 (`V`) and torch 2.14 / Triton 3.8.0 (`VO`). #894's GEMM tests also run in both venvs: `test_det_gemm_fp32.py` at base and head (no new failure at the head), and the new `test_det_gemm_bf16_tf32_mma.py` at the head.
- **C. #1155** (`forward_batch`: a prompt's samples share one TP grid pass). T25 ran its new batch tests on H100 (24 passed) and the 100-step R/R run; the image grid and LoRA-gate suites ran on B200 only. T26 runs the three suites on 4 H100 at T25's checkout.

No build and nothing installed: part A's GEMM is a Triton kernel, and part C reuses T25's built RL-Kernel checkout.

## Code

```bash
# A: #894's base (#880's head) and head, both on the fork; shallow clean checkouts
git init -q <BASE894> && git -C <BASE894> fetch --depth 1 https://github.com/fusheng-ji/RL-Kernel.git 3583b8dd1e8135cad2e513e15f39fda2ac969f34 && git -C <BASE894> checkout -q FETCH_HEAD
git init -q <HEAD894> && git -C <HEAD894> fetch --depth 1 https://github.com/fusheng-ji/RL-Kernel.git a63d1903a972d5bfe9ce410bf5e4df1eceafe477 && git -C <HEAD894> checkout -q FETCH_HEAD
git -C <BASE894> rev-parse HEAD   # must be 3583b8dd1e8135cad2e513e15f39fda2ac969f34
git -C <HEAD894> rev-parse HEAD   # must be a63d1903a972d5bfe9ce410bf5e4df1eceafe477
# C: T25's <RLK> as it is (b45cfe0b265bd18b4d64cf8705e9e55ae0889563, with T25's build in place)
```

If T25's `<RLK>` is gone, recreate it with T25's README (the merge command) and build it as `t25.sh` does (`RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 python setup.py build_ext --inplace` with `CUDA_HOME=<CUDA13>`, on the H100 node), and note that in `launch.txt`.

## Environment

| `t26.sh` variable | What | From |
|---|---|---|
| `V` | Diffusers `875373ac` venv (torch 2.13, Triton 3.7.1) | T13-a (`<V>`) |
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, Triton 3.8.0) | T13-b (`<VO>`) |
| `CUDA13` | CUDA 13.0 toolkit (`bin/ptxas`; every run uses this ptxas) | T21 |
| `BASE894`, `HEAD894` | the two checkouts above | this task |
| `RLK25` | T25's RL-Kernel checkout | T25 |
| `OUT` | `<OUT>/T26`, empty | this task |
| `THIS_DIR` | this folder | this task |

Optional: `T26_TMP` (default `/tmp`), a short node-local folder for Triton caches. **Never set `PYTORCH_CUDA_ALLOC_CONF`.**

## Allocation

One node, 4 H100 (part A uses GPU 0 only; part C uses all four). Not exclusive is fine (no vLLM). On B200 the whole script took 12.5 min (part A 2 min, part C 10.5 min); ask for **2 h** (part C's `timeout` is 90 min).

## Run

```bash
export V=<V> VO=<VO> CUDA13=<CUDA13> BASE894=<BASE894> HEAD894=<HEAD894> RLK25=<RLK> OUT=<OUT>/T26 THIS_DIR=<this folder>
bash $THIS_DIR/t26.sh
```

`t26.sh` refuses to start if `OUT` is not empty or a checkout is at another commit or modified. It writes the four digest JSONs and logs, the test logs, `nvidia-smi.txt`, `phases.txt`, `commits.txt` (clean before and after), then `summary.json` / `summary.txt` with `compare.py`.

**Stop rules:** if something fails, do not change any setting and do not retry; report it and collect everything as below.

## What is a pass

`summary.json` `ok: true`, i.e. every gate true:

- `a_V_sm90`, `a_VO_sm90`: the digests ran on compute capability 9.x;
- `a_V_checkouts_used`, `a_VO_checkouts_used`: `rl_engine` was imported from the checkout on `PYTHONPATH`;
- **`a_V_base_equals_head`, `a_VO_base_equals_head`: all six rows, forward, dX and dW, equal at base and head** (the claim of #894);
- `tests_a_V_no_new_failure`, `tests_a_VO_no_new_failure`: `test_det_gemm_fp32.py` fails at the head exactly as at the base (B200: 12 known mixed-dtype failures in the Triton 3.7.1 venv at both, triton-lang/triton#10176; 0 in the Triton 3.8.0 venv), and the new file has no failure;
- `tests_c_exit_0`: #1155's suites pass (B200: 86 passed, 5 deselected).

## What to commit

Under `results/T26/` on `handoff/h100-h3-image-results-20261123` (fast-forward from its current tip), everything in `<OUT>/T26`, plus `launch.txt` (how it was started, any deviation) and a `SUMMARY.md` line without site or allocation names. Redact as usual (paths, node names, job ids, IPs); keep every JSON parseable.

## Reference (B200)

`reference/b200/`: the B200 dry run of this `t26.sh` (digest JSONs, test summaries, `summary.json`). It is `ok: false` on purpose, as #894 predicts for sm_100:

- `a_*_sm90` false (capability 10.0);
- torch 2.13 / Triton 3.7.1: base = head for all six rows (Triton 3.7.1 already lowers this dot to the TF32 MMA, the pin names it);
- torch 2.14 / Triton 3.8.0: base != head for all six rows (the pin replaces the FMA chain with the TF32 MMA). So the check sees a change where there is one;
- every other gate true: `test_det_gemm_fp32.py` 12 failed / 22 passed at base and 12 failed / 25 passed at head in the Triton 3.7.1 venv (the same 12), 34 / 37 passed in the Triton 3.8.0 venv; part C 86 passed, 5 deselected; checkouts clean before and after.

On H100 every gate must be true, the two `base_equals_head` gates included.
