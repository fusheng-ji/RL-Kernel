# H100 results: RFC #420 H3 G6-C (handoff `bd55d49d5`, `h100-handoff/h3-g6-c-20261210/`)

Run 2026-12-10 in the 2 x 4 H100 holder `<JOB_10>` (node-a, node-b; NumCPUs 184), both nodes held by this task only while it ran;
C3 (attempt 2) in another 2 x 4 H100 holder of the same cluster, `<JOB_9>` (its own node-a, node-b: other nodes than C1's), 11:26-11:56 UTC.
Each cell ran `g6_2node.sbatch` unchanged in a driver step on node-a with the holder's node list (`outs/g6-JOB_10-c<n>.out`), `g6_clean.sh`
before every cell, the order of the README (C1 -> C3 -> C2 -> C5 -> C4). Trees: `<RLK8>` = `f9ff5b920` (C1, C2, C4), `<RLK3>` = `f073b239c`
(C5), verl-omni `<VO3>` = `d87ba1393`; every tree clean before and after (`G6-C-status-before.txt`, `G6-C-status-after.txt`). Site files:
`site-c.env` / `site-c-triton.env` differ from `site-perf5.env` only in `RLK_W`, the cache folders and (C2) `RL_KERNEL_H3_BASE_GEMM=triton`
(`G6-C-site-diffs.txt`). No NCCL variable set (`nccl_env_node*.txt`), `PYTORCH_CUDA_ALLOC_CONF` not set. Times UTC.

| Task | Time (UTC) | Result |
|---|---|---|
| **C1** rr-fast, #1064's head (`auto`: quack) | 02:35:17-03:06:33 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true on every step (velocity / mean mismatch 0, train velocity / mean mismatch 0, 192 rollout and 96 training digests compared on every step, `logprob_abs_diff_max` 0); launcher `rl_kernel_h3.tp=4 cp=1 dp=2 rollout_tp=0`; `C1-gemm-env.txt` empty. Medians steps 2-8: step 72.1 s, gen 28.51, old_log_prob 8.28, update_actor 27.77, update_weights 5.72. Peak 80,079 MiB |
| **C3** pp-fa3 (stock arm) | attempt 2: 11:26:33-11:56:38 in `<JOB_9>` | **green**: `train exit=0`, steps 1-8 (P/P has no R/R gate: `rr_gate_pass` null in `summary.json`). `logprob_abs_diff_max` per step 1-8: 2.10e-05, 1.25e-04, 6.19e-05, 1.10e-04, 4.62e-05, 6.20e-05, 4.89e-05, 6.28e-05. Median over steps 2-8: step 74.53 s (gen 28.42, old_log_prob 13.20, update_actor 24.89, update_weights 5.47); round 2's P3 72.3 s, the 100-step L2 74.99 s. Same trees as C1 (`G6-C-C3-status-*.txt`), `site.env`, `C3-gemm-env.txt` empty, `outs/g6-JOB_9-c3.out`. Attempt 1 (03:06:51-03:06:52 in `<JOB_10>`) never ran: our runner's bug (empty `EXP` gave `TAG=c3; ; env`, bash syntax error, exit 2, before `g6_2node.sbatch`; `not-green-attempts/C3-attempt1-runner-bug/`) |
| **C2** C1 with `RL_KERNEL_H3_BASE_GEMM=triton` | 03:07:10-03:34:22 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true on every step (velocity / mean mismatch 0, train velocity / mean mismatch 0, 192 rollout and 96 training digests compared on every step, `logprob_abs_diff_max` 0); launcher `rl_kernel_h3.tp=4 cp=1 dp=2 rollout_tp=0`; `C2-gemm-env.txt`: `RL_KERNEL_H3_BASE_GEMM=triton`. Medians steps 2-8: step 87.34 s, gen 34.87, old_log_prob 9.96, update_actor 34.09, update_weights 7.11. Peak 79,895 MiB |
| **C5** perf round 5's E2 (`<RLK3>`, `site-perf5.env`) | 03:34:44-04:02:31 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true on every step (velocity / mean mismatch 0, train velocity / mean mismatch 0, 192 rollout and 96 training digests compared on every step, `logprob_abs_diff_max` 0); launcher `rl_kernel_h3.tp=4 cp=1 dp=2 rollout_tp=0`; `C5-gemm-env.txt` empty. Medians steps 2-8: step 90.83 s, gen 39.12, old_log_prob 10.09, update_actor 33.74, update_weights 5.35. Peak 78,899 MiB |
| **C4** C1 with `free_cache_engine=False` | 04:02:50-04:25:57 | **green**: `train exit=0`, steps 1-8, `rr_gate_pass` true on every step (velocity / mean mismatch 0, train velocity / mean mismatch 0, 192 rollout and 96 training digests compared on every step, `logprob_abs_diff_max` 0); launcher `rl_kernel_h3.tp=4 cp=1 dp=2 rollout_tp=0`; `free_cache_engine=False` in the launcher's command line; `C4-gemm-env.txt` empty. Medians steps 2-8: step 65.87 s, gen 25.99, old_log_prob 8.12, update_actor 28.18, update_weights 1.94. Peak 80,313 MiB |

**Peak MiB per GPU** (GPU 0 / 1 / 2 / 3, `summary.json` `peak_mib`, of 95,830):

- C1: node-a 75,119 / 80,079 / 72,303 / 71,887; node-b 71,847 / 72,263 / 72,223 / 71,847
- C2: node-a 75,013 / 79,895 / 72,305 / 71,889; node-b 71,161 / 71,585 / 71,585 / 71,169
- C5: node-a 73,941 / 78,899 / 71,579 / 71,145; node-b 71,585 / 72,001 / 72,001 / 71,585
- C4: node-a 75,103 / 80,313 / 72,537 / 72,121; node-b 72,041 / 72,457 / 72,457 / 72,041
- C3 (`<JOB_9>`): node-a 60,613 / 65,293 / 58,605 / 58,061; node-b 57,541 / 58,505 / 58,605 / 58,061

**Same-day ratios** (median step time over steps 2-8):

- C1 / C3: 72.1 / 74.53 = 0.967 (same day, but C3 on another allocation's nodes, see Deviations)
- C1 / C2: 72.1 / 87.34 = 0.826 (base GEMMs on quack against Triton)
- C1 / C5: 72.1 / 90.83 = 0.794 (#1064's head against perf round 5's E2; E2 there 88.89 s, C5 today 90.83 s)
- C4 / C1: 65.87 / 72.1 = 0.914 (rollout servers kept awake; E4 / E2 in perf round 5: 82.46 / 88.89 = 0.928)

**Against B200** (README, 2 steps, step 2): C1 50.26 s, C2 60.50 s; peak 80,918 / 80,910 MiB. H100 C2 is slower than C1 as on B200 (the site variable reached the workers).

**Deviations:** one launch per cell as in the README (driver step on node-a). C1, C2, C5, C4 ran back to back in `<JOB_10>`; C3 attempt 1 there took 1 s (runner bug). C3 attempt 2 ran about 7 h later in `<JOB_9>` on other nodes (the README pairs C3 with C1 on the same nodes and day: same day, not the same nodes), with the same trees and site file, `g6_clean.sh` before it.
