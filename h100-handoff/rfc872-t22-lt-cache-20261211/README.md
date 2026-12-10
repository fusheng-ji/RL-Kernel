# RFC #872 task 22 on H100: the cached cuBLASLt op in the strict vLLM rollout (LT_CACHE, 2026-12-11)

Task 22 is RL-Align/RL-Kernel#907. The eager-step profile (`rfc872-t22-eager-profile-20261210`, attempts 2 and 3, on two nodes) found where the strict rollout loses time:
- async rollout: strict / native = 1.73-1.75x;
- about 2/3 of that gap comes from the mixed prefill + decode steps, which run eagerly and are bound by host time;
- the largest host terms in those steps are the strict GEMM and attention.

The strict GEMM (`cublaslt_nosplitk`) is `torch.mm` under the cuBLASLt contract environment, and costs 115-120 µs of host time per call on torch 2.10:
- torch < 2.13 re-parses `CUBLAS_WORKSPACE_CONFIG` with a new `std::regex` on every handle and workspace lookup;
- an eager step makes 150 such calls.

RL-Align/RL-Kernel#1070 (head `17dcb07f1`) adds `rl_engine._C.det_gemm_cublaslt_cached_mm`, opt-in with `RL_KERNEL_DET_GEMM_LT_CACHE=1`:
- it is the same cuBLASLt call, made with its own handle and workspace and a cached plan;
- on H100 it takes 13 µs per call, with bits equal to `torch.mm`'s.

It also covers the direct-output GEMMs that write into the all-reduce staging buffer, which the SM90 backend refuses (attempt 3, X1).

This run measures it in the rollout: arm L1 is the strict arm with the cached op.

It also covers the one untested risk: vLLM's `FULL_DECODE_ONLY` CUDA-graph capture through the cached op. The op takes its workspace from the caching allocator, so the first captured call takes it from the graph's pool. #1070's tests do not run vLLM capture.

Nothing in this directory changes RL-Kernel code. The tree is this branch:
- the code is `9dc039b46` = the round-3 fix tree `60ff15493` (#907 at `684e4cdbd` on round 1) merged with #1070 at `17dcb07f1`;
- the merge has one resolved conflict, in `_report_strict_route_once`, where #1070's side was taken (the same early return, split in two).

## What it runs

The runner is the eager-profile runner of attempt 2, unchanged in what it times:
- the offline vLLM 0.19.1 engine with AReaL's rollout-server arguments of rounds 1-3. Qwen3-8B, TP4, mp executor, bf16, seed 1, `max_model_len` 32768, block 16, no prefix caching, `max_num_seqs` 128, `max_num_batched_tokens` 8192, `gpu_memory_utilization` 0.9, LoRA limits 16 / 8 with LoRA off, `--optimization-level 0`, `FULL_DECODE_ONLY` graphs at sizes 1..128;
- the arm environment from `launch.arm_environment()` of the same tree;
- the step recorder of `rr_ep_ext.py`, with the same phases: `warm-0/1`, `sync-0/1`, `async-0/1`, `prof-torch`, `prof-cprofile`.

| order | arm | what | est. min |
| --- | --- | --- | ---: |
| build | | the tree, `KERNEL_ALIGN_DET_GEMM_SM90=1` as before (2.5 min with `ninja`) | 3 |
| tests | | GPU 0: #1070's tests under the contract env (`CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`), including its CUDA-graph replay and side-stream bit checks; the T22 fast-path and SM90 linear tests as in round 3 | 2 |
| N1 | native | | 3 |
| S1 | strict | as in attempts 2 and 3 | 5.5 |
| L1 | strict + `RL_KERNEL_DET_GEMM_LT_CACHE=1` | the cached cuBLASLt op for every strict GEMM, including CUDA-graph capture | 5.5 |
| S2 | strict | | 5.5 |
| N2 | native | | 3 |

**About 29 min. It needs one 1 x 4 H100 allocation of 45 min**, or one node of a 2 x 4 one (`RR_EP_NODE`). Nothing else may run on that node: the numbers are host times. Every arm has a 40-minute timeout.

New in this run:
- **`bits` phase.** It runs in every arm, after the timed phases and before the profiles:
  - 192 requests, more than `max_num_seqs`, so it has both eager mixed steps and graph decode steps, with outputs of 32-256 tokens;
  - each request has its own sampling seed (`seed = 1000 + i`), so a token depends only on that request's logits, not on how requests were batched;
  - each request's tokens and the sampled tokens' logprobs (exact, as `float.hex`) go to `arms/<id>/bits.json`, with a digest.
- **Cached-op probe** (`t22_lt_probe`). On every rank, after engine init, after warm-up, after the timed phases and at the end, it records:
  - whether the cached op is enabled in the worker;
  - plans cached, heuristic queries and cache hits;
  - own handles and own workspaces per (device, stream).

  Engine init includes vLLM's graph capture. A capture that goes through the cached op leaves:
  - more than 128 plans, since capture runs decode sizes 1..128 and each size has several GEMM shapes;
  - a second workspace, for the capture stream.
- **Gates** (`rr_lt_gate.py`, `gate.json`), in two scopes:
  - **lane** (build, the T22 tests, N1, S1, S2, N2): every arm exits 0, the scheduler is 8192 / async, the forced output lengths hold, the strict routes and readback are present, the S arms have the cached op off, and S2's bits equal S1's (the control). A lane failure makes `rr_lt.sh` exit 1.
  - **L1**: #1070's tests pass with none skipped, and L1 exits 0, with:
    - strict routes, its GEMM route line ending in `lt_cache=on`, and readback;
    - the cached op enabled in all 4 workers;
    - capture through the cached op (plans and workspaces after init);
    - cache hits growing during the timed phases;
    - **L1's bits equal to S1's: 0 differing requests, tokens or logprobs.**

    A failure here, including a capture failure at engine init, is a **finding** (`"L1": "FINDING"` in `gate.json`), not a failure of the run. `rr_lt.sh` still runs S2 and N2, the table and the gates, and its exit code does not depend on L1.

  "Same-version mismatch" is the AReaL trainer-vs-rollout count, and this offline engine has no trainer. Its equivalent here is bit equality of every generated token and logprob with the strict arm S1.

## Step 0: prepare (login node, no GPU)

1. Set `AREAL_BUNDLE` and `RR_BUNDLE_SCRIPTS` as in round 3, and a **new** `RR_OUT` on the shared filesystem. The bundle's `cluster_env.sh` / `activate.sh` set `MODEL`.
2. Check out the tree:
   ```bash
   git clone -b handoff/h100-rfc872-t22-lt-cache-20261211 https://github.com/fusheng-ji/RL-Kernel.git "$RR_OUT/trees/rlk-lt"
   ```
   Run the scripts from `$RR_OUT/trees/rlk-lt/h100-handoff/rfc872-t22-lt-cache-20261211/`.

## Step 1: run (in the allocation, from a plain login shell in tmux)

```bash
bash rr_lt.sh <JOB>                     # 1 x 4 job: build, N1 S1 L1 S2 N2, table, gates
RR_EP_NODE=<node> bash rr_lt.sh <JOB>   # 2 x 4 job: run on <node>, e.g. the one the other task leaves free
```

`rr_lt.sh` runs as one step (`rr_lt`) on one node of the job with all of that node's CPUs: `RR_EP_NODE` if set (it must be a node of the job), else the first. Cancel only the `rr_lt` step; never touch other users' processes. Tell the coordinator when it starts and when it ends.

Expected output:
- `$RR_OUT/build/build-check-lt.txt` ends with `BUILD OK`, after the line `lt <tree> review_fix True task22_c_ext True det_gemm_sm90 True lt_cache_op True`. If the build or import check fails, the script stops before any arm.
- `rr-lt.log`: a `tests: lt exit=0 t22 exit=0` line, then one start and one exit line per arm.
- `tests/pytest-lt.log`, `tests/pytest-t22.log`: pytest summaries, `passed` with no `skipped` on H100. Expect about 38 and 42 passed. On B200 the same runs give 37 passed + 1 skipped and 40 passed + 2 skipped: those skips are the SM90-only cases, which run on H100. Round 3 had the 42 T22 tests all passing on H100.
- `table.md`:
  - the step table per arm and phase;
  - three comparisons: strict vs native, strict + LT_CACHE vs native, strict + LT_CACHE vs strict;
  - the bits table;
  - the probe table;
  - the profile listing.
- `gate.md` / `gate.json`: `lane: PASS   L1: PASS` (or `FINDING`), then one row per gate.
- Last line: `rr_lt rc=0`.

What a healthy L1 looks like:
- `arms/L1/routes.txt` has `... requested=cublaslt_nosplitk actual=rlkernel.det_gemm.cublaslt_nosplitk.v1 fallback=false lt_cache=on`;
- `arms/L1/run.log` has `lt_probe init [...]` with `"lt_cache_enabled": true` and `"plans"` in the hundreds on every rank;
- in `table.md`, L1's `bits` row shows 0 differing requests against S1.

S1 and S2 show the same route line without `lt_cache=on`, and plans 0.

## Step 2: return the results

On `handoff/h100-rfc872-t22-lt-cache-results-20261211`, created from the tip of this branch, add `h100-handoff/rfc872-t22-lt-cache-20261211-results/`:
- `SUMMARY.md`:
  - the allocation (node as node-a, NumCPUs, start and end in UTC);
  - `build/build-check-lt.txt`;
  - `table.md` and `gate.md`, pasted unchanged;
  - any deviations. Data only.
- `rr-lt.log`, `rr-lt-inner.log`, `gate.json`, `table.md`, `gate.md`, `build/`, `tests/`.
- `arms/<id>/`, every file:
  - `arm.json`, `run.log`, `status.txt`, `routes.txt`, `bits.json`, `readback/`;
  - `steps/`, with the step rows of all ranks, plus `prof-torch/` and `prof-cprofile/`.
- `not-green/<id>/` for failed attempts of the whole run, each with a one-line reason. An L1 finding is not a failed attempt: keep it under `arms/L1/`.

Redact as in round 3 and the eager profile, with the same placeholders:
- user, group, paths, job ids, node names, GPU UUIDs, host hashes;
- the work directory name, as `<WORK>`;
- private IPs, as `<ip>`. That means 10.x, 172.16-31.x and 192.168.x, also when URL-encoded (`10%2E...`) or wrapped in ANSI codes (Ray prints `[1m10.a.b.c[22m`). Match with `(?<![0-9.])10\.` (not `\b10\.`, which misses the ANSI form). Four-part version strings (nvidia-curand's, for example) match too and are not IPs.

The traces and tables also need the path rules:
- the Chrome traces (`torch-trace.json.gz`): gunzip, apply the rules, gzip again with `gzip -n`;
- the `cprofile-*.txt` tables: apply the rules directly.

Leave out `cprofile.prof`: it is a binary that cannot be redacted.

`bits.json` holds token ids and hex floats only, so it needs no redaction.

Commit with `git commit -s`, without AI attribution. Push fast-forward only, never force.

## Known pitfalls

- vLLM's worker processes print to the arm's `run.log`, interleaved; the step rows are in `steps/`.
- The first strict arm compiles the FA4 CuTe kernels into the node-local cache `/tmp/rlk-lt-<uid>/fa4-strict`. `warm-*` absorbs the compilation; L1 and S2 reuse the cache.
- If `/tmp` on the node is small, set `RR_EP_LOCAL` to another node-local directory. Never use the shared filesystem: a shared Triton or FA4 cache loses files when two processes compile at once.
- If L1 stops at engine init, keep its `run.log`: the traceback is the finding. The gate row `L1 engine init and capture` quotes the last error line.
