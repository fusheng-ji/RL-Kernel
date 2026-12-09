# RFC #872 task 22 on H100: eager-step profile of the strict vLLM rollout (2026-12-10)

Task 22 is RL-Align/RL-Kernel#907. Its three H100 rounds left one gap open: the strict arm's rollout is slower than fused native's.
- Sync rollout: 13.5 s vs 11.6 s.
- Async rollout: 7.25 s vs 4.61 s, where rollout bounds the step.

The #907 body lists this as a follow-up, and all of its candidate causes are host-side:
- cuBLASLt heuristic queries on every strict GEMM;
- FA4 CuTe Python dispatch;
- the strict wrappers;
- the eager LM head, sampler and logp path.

None of them shows in the training profiles. No rollout-side profile exists yet, and this round measures one.

Everything here is measurement; nothing in this directory changes RL-Kernel code. The tree is this branch: the round-3 fix tree with the same code (`60ff15493`, #907 at `684e4cdbd` on round 1), plus this directory.

## What it runs

Each arm is one offline vLLM engine on 4 H100 of one node, set up like AReaL's rollout server in rounds 1-3. The server arguments are:
- Qwen3-8B, TP4, mp executor, bf16, seed 1;
- `max_model_len` 32768, block 16, no prefix caching;
- `max_num_seqs` 128, `gpu_memory_utilization` 0.9;
- `--optimization-level 0` and `cudagraph_mode=FULL_DECODE_ONLY`, captured at sizes 1..128.

The arm's environment comes from `launch.arm_environment()` of the same tree, the function AReaL's launcher uses, after AReaL's scrubbing. For the strict arm this means the `rl_kernel` plugin, R/R cases, `cublaslt_nosplitk` and the cuBLASLt contract variables. For native it means no plugin.

A vLLM worker extension (`rr_ep_ext.py`) records every engine step on every rank:
- the batch: requests, tokens, and decode-only or mixed;
- host time in `execute_model` and in `sample_tokens`;
- GPU time from CUDA events;
- the step period.

Decode-only steps replay a CUDA graph. Mixed steps, which carry a prefill chunk, run eagerly.

Workloads use synthetic prompts of 80-220 tokens. Output lengths are forced and drawn from a fixed seed, so both arms do the same work:
- `sync`: 85% of requests at 1024 tokens and the rest 200-1024, close to the ~1000 tokens per sequence of the AReaL runs.
- `async`: lengths uniform in 128-1024, so requests finish one by one and admissions spread over the run, as in AReaL's async mode, where rollouts start at staggered times.

| phase | requests | what it shows |
| --- | ---: | --- |
| `warm-0`, `warm-1` | 32 each | JIT warm-up (FA4 CuTe, Triton); not used |
| `sync-<r>` | 128 at once | the sync rollout: admitted at once, then CUDA-graph decode steps |
| `async-<r>` | 384 at once, 128 running | the async pattern ("Running: 128, Waiting: N"): every admission makes a mixed, eager step |
| `prof-torch`, `prof-cprofile` | 384 | rank 0 only: a torch.profiler window, then a cProfile window, each over 24 steps starting at the first mixed step at or after step 150. These timings are not used. |

Each engine runs `sync` and `async` twice (`--repeat 2`).

| order | arm | est. min |
| --- | --- | ---: |
| build | the tree, `KERNEL_ALIGN_DET_GEMM_SM90=1` as in round 3 (3 min with `ninja`, 30 without; reused if already built) | 3 |
| N1 | native | 7 |
| S1 | strict | 8 |
| S2 | strict | 8 |
| N2 | native | 7 |
| X1 (optional) | strict with `RL_KERNEL_DET_GEMM_BACKEND=sm90` (RL-Kernel's own SM90 GEMM, no cuBLASLt heuristics); recorded only, may fail | 8 |

**About 35 min, or 45 min with X.** It needs **one 1 x 4 H100 allocation of 60 min**, or the first node of a 2 x 4 one. Nothing else may run on the node: the numbers are host times. Every arm has a 40-minute timeout.

## Step 0: prepare (login node, no GPU)

1. Set `AREAL_BUNDLE` and `RR_BUNDLE_SCRIPTS` as in round 3, and a **new** `RR_OUT` on the shared filesystem. The bundle's `cluster_env.sh` / `activate.sh` set `MODEL`.
2. Check out the tree:
   ```bash
   git clone -b handoff/h100-rfc872-t22-eager-profile-20261210 https://github.com/fusheng-ji/RL-Kernel.git "$RR_OUT/trees/rlk-ep"
   ```
   Run the scripts from `$RR_OUT/trees/rlk-ep/h100-handoff/rfc872-t22-eager-profile-20261210/`.

## Step 1: run (in the allocation, from a plain login shell in tmux)

```bash
bash rr_ep.sh <JOB>       # build, N1 S1 S2 N2, table
bash rr_ep.sh <JOB> X     # the same plus the optional X1, if the allocation has 60 min
```

`rr_ep.sh` runs as one step (`rr_ep`) on the first node with all of its CPUs. It stops before any arm if the build check fails. `$RR_OUT/build/build-check-ep.txt` must end with `BUILD OK` and show `review_fix True task22_c_ext True det_gemm_sm90 True`.

An arm fails when its engine exits non-zero, or when a phase generates a token count other than the forced lengths. The script still runs the remaining arms and the table, and exits 1. Cancel only the `rr_ep` step; never touch other users' processes. Tell the coordinator when it starts and when it ends.

**Checks for the owner session (not gated here):**
- every arm's `status.txt` says `exit=0`;
- strict arms: `routes.txt` shows `requested=cublaslt_nosplitk actual=rlkernel.det_gemm.cublaslt_nosplitk.v1 fallback=false`, and `readback/` has the RL-Kernel route records;
- native arms show no `[RL-Kernel][route]` line.

## Step 2: return the results

On `handoff/h100-rfc872-t22-eager-profile-results-20261210`, created from the tip of this branch, add `h100-handoff/rfc872-t22-eager-profile-20261210-results/`:
- `SUMMARY.md`: the allocation (node as node-a, NumCPUs, start and end in UTC), `build/build-check-ep.txt`, the output of `python3 rr_ep_table.py "$RR_OUT/arms"` pasted unchanged, and any deviations. Data only.
- `rr-ep.log`, `rr-ep-inner.log`, `build/`.
- `arms/<id>/`, every file: `arm.json`, `run.log`, `status.txt`, `routes.txt`, `readback/`, and `steps/`, which holds the step rows of all ranks plus `prof-torch/` and `prof-cprofile/` with the torch.profiler tables, the gzipped Chrome trace and the cProfile files.
- `not-green/<id>/` for failed attempts, each with a one-line reason.

Redact as in round 3: user, group, paths, job ids, node names, IPs, GPU UUIDs and host hashes, with the same placeholders. The Chrome traces (`torch-trace.json.gz`), the `cprofile-*.txt` tables and `cprofile.prof` contain file paths. Apply the path rules to the tables; for the trace, gunzip it, apply the rules, and gzip it again. Leave out `cprofile.prof`, a binary that cannot be redacted; the tables are enough. Commit with `git commit -s`, without AI attribution. Push fast-forward only, never force.

## Known pitfalls

- vLLM's worker processes print to the arm's `run.log`, interleaved; the step rows are in `steps/`.
- The first strict arm compiles the FA4 CuTe kernels into the node-local cache `/tmp/rlk-ep-<uid>/fa4-strict`. `warm-*` absorbs that compilation, and S2 reuses the cache.
- If `/tmp` on the node is small, set `RR_EP_LOCAL` to another node-local directory (never the shared filesystem: a shared Triton or FA4 cache loses files when two processes compile at once). The caches take under 2 GB.
