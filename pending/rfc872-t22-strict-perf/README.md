# RFC #872 task 22: strict-path performance evidence

Evidence for the task 22 PR (base `areal-dev`, head `perf/areal-strict-path`).

| file | what |
| --- | --- |
| `task22-before-after.png` | chart in the PR body: all-reduce time per call vs message size (TP4), and host time of the strict vLLM wrappers per decoder layer |
| `ATTRIBUTION.md` | where the strict arm's step time goes in the round-1 H100 re-run, written before any code change |
| `b200-allreduce/bench-tp4.json`, `bench-tp2.json` | `benchmarks/distributed/benchmark_deterministic_all_reduce.py` on 4 x B200 (NVLink), BF16: one-shot, two-shot, NCCL all-reduce, NCCL reduce-scatter + all-gather; `bitwise_two_shot_equals_one_shot` per size |
| `b200-allreduce/bench-tp4.log`, `bench-tp2.log` | console output of the same runs (environment path replaced by `<ENV>`) |
| `b200-allreduce/test-two-shot.log` | `tests/distributed/collectives/test_deterministic_all_reduce_two_shot.py` on the same 4 x B200: TP2 and TP4 passed, TP8 skipped |
| `b200-allreduce/gpus.txt` | GPU model and driver |
| `host/<tree>-<n>.json` | `benchmarks/integrations/benchmark_vllm_strict_host_overhead.py`, 5 runs per tree, 100 forwards of 36 layers each; `per_layer_host_us_median` is the chart value |
| `host/dispatch.json` | the same harness with `--dispatch`: per-op time through `torch.library` vs the eager fast path |

## Trees

- `areal-dev`: upstream `areal-dev` at `632357659`.
- `task22`: this PR's head.
- `round1`: fork branch `perf/areal-training-overhead-round1` at `798345491` (round 1, hihaluemen/RL-Kernel#1).
- `round1+task22`: fork branch `handoff/h100-rfc872-t22-strict-perf-20261201` (round 1 at `75d229a58`,
  same `rl_engine/` and `csrc/` as `798345491`, merged with this PR; the H100 "after" tree).

The B200 all-reduce runs used the PR's two-shot kernel before its default threshold was raised from
1 MiB to 8 MiB. That constant is the only code difference, which is why the JSON shows
`default_two_shot_min_bytes: 1048576`. The benchmark forces each schedule explicitly, so the
timings do not depend on the default.

The host harness drives the real wrapper code of one decoder layer with stub kernels under
`torch.inference_mode()`. It measures host time only, because the strict GEMM and RoPE kernels are
SM90-only and do not run on B200 or the local GPUs.
