# Gated norm GPU kernel time

`benchmarks/benchmark_kimi_k31_kda_norm.py --warmup 30 --iters 200 --out latN.json`, 5 runs in one job,
1x B200 in the Miles Kimi-K3.1 image (torch 2.14.1+cu130, fla 0.5.2). Code: the head's tree of
`32794f377` (the run used its parent snapshot, identical except one docstring line).

`fwd_bwd_ms` is wall time (CUDA events, median), so it includes host launch gaps. `fwd_bwd_gpu_ms` is the
sum of kernel device time per call (`torch.profiler`, mean of 20 calls).

| run | v3 wall | v3 GPU | v2 wall | v2 GPU | fla wall | fla GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.809 | 0.331 | 11.345 | 11.038 | 0.957 | 0.028 |
| 2 | 0.727 | 0.331 | 11.330 | 11.067 | 0.857 | 0.028 |
| 3 | 0.740 | 0.331 | 11.350 | 11.049 | 0.605 | 0.028 |
| 4 | 0.719 | 0.332 | 11.330 | 11.055 | 0.837 | 0.028 |
| 5 | 0.730 | 0.332 | 11.320 | 11.038 | 0.866 | 0.028 |
