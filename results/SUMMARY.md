# H100 results: RFC #420 H3 G6 round D (handoff `bd55d49d5`, `h100-handoff/h3-g6-c-20261210/`, round C's README and scripts)

Run 2026-12-10 in one 2 x 4 H100 holder (node-a, node-b; NumCPUs 184), the pair held by this task only while it ran. Round D is round
C's commands with new parameters, four tasks in order on the same pair: D1 = C1's command with `ARM=rr-fast ACTOR_DP=2 SITE=site-c.env`,
D2 = C3's command with `ARM=pp-fa3 SITE=site.env` (the R/R vs stock pair on the same nodes; round C's C3 ran 7 h later on other nodes),
D3 = D1 with `STEPS=100 G6_EXTRA=trainer.total_epochs=25`, D4 = D2 with the same. Each task ran `g6_2node.sbatch` unchanged in a driver
step on node-a with the holder's node list (`outs/g6-d<n>.out`), `g6_clean.sh` before every task. Trees as in round C: `<RLK8>` =
`f9ff5b920` (#1064's head), verl-omni `<VO3>` = `d87ba1393`; every tree clean before and after (`G6-D-status-before.txt`, `G6-D-status-after.txt`). Site files as in round C
(`site-c.env` = `site-perf5.env` with `RLK_W` and the cache folders changed; `site.env` the stock arm's). `D<n>-gemm-env.txt` is empty:
`RL_KERNEL_H3_BASE_GEMM` not set (`auto`). No NCCL variable set (`nccl_env_node*.txt`), `PYTORCH_CUDA_ALLOC_CONF` not set. Times UTC.
`node0` in `summary.json` / `smi_node0.csv` is node-a (the head node), `node1` node-b.

| Task | Time (UTC) | Result |
|---|---|---|
| **D1** rr-fast, `ACTOR_DP=2`, 8 steps | 18:22:39-18:50:24 | **green**: exit 0, steps 1-8, `rr_gate_pass` true on every step (velocity / mean mismatch 0, train velocity / mean mismatch 0, 192 rollout and 96 training digests compared per step, `logprob_abs_diff_mean` / `_max` 0) |
| **D2** pp-fa3 (stock arm), 8 steps | 18:50:42-19:17:06 | **green**: exit 0, steps 1-8 (P/P has no R/R gate: `rr_gate_pass` null). `logprob_abs_diff_max` per step 1-8: 3.55e-05, 1.15e-04, 4.39e-05, 9.72e-05, 8.68e-05, 3.93e-05, 8.49e-05, 3.73e-05 (gap not 0) |
| **D3** rr-fast, `ACTOR_DP=2`, 100 steps | 19:17:24-21:40:01 | **green**: exit 0, steps 1-100, `rr_gate_pass` true on every step (velocity / mean mismatch 0, train velocity / mean mismatch 0, 192 rollout and 96 training digests compared per step, `logprob_abs_diff_mean` / `_max` 0) |
| **D4** pp-fa3 (stock arm), 100 steps | 21:40:19-00:07:10 (12-11) | **green**: exit 0, steps 1-100 (P/P has no R/R gate: `rr_gate_pass` null). `logprob_abs_diff_max` per step 8.11e-06 to 1.92e-04, `_mean` 2.95e-06 to 3.31e-05, not 0 on any step |
| **D4b** = D4 with `TAG=d4b`, on **another pair** (`<JOB_10>`, its own node-a / node-b; D1-D4 ran in `<JOB_9>`), at the same time as D4 | 22:08:48-00:38:24 (12-11) | **green**: exit 0, steps 1-100 (`rr_gate_pass` null). `logprob_abs_diff_max` per step 9.12e-06 to 2.00e-04, `_mean` 3.06e-06 to 3.89e-05, not 0 on any step. Site file `site-d4b.env` = `site.env` plus node-local Triton / vLLM / inductor / FlashInfer cache folders, so that no writable folder was shared with D4 (`G6-D4b-site-diff.txt`; the folders were removed after the run, `G6-D4b-cachedir.txt`) |

**Median over steps 2-8 (D1, D2) and 2-100 (D3, D4, D4b)** (s; `summary.json` `median_steps_2_on_s`):

| Task | step | gen | old_log_prob | update_actor | update_weights |
|---|---:|---:|---:|---:|---:|
| D1 (R/R) | 71.76 | 28.17 | 8.11 | 28.41 | 4.95 |
| D2 (stock) | 74.71 | 28.63 | 13.25 | 25.00 | 5.50 |
| D3 (R/R, 100 steps; median over steps 2-100) | 74.94 | 29.41 | 8.12 | 30.14 | 5.89 |
| D4 (stock, 100 steps; median over steps 2-100) | 77.11 | 30.10 | 13.19 | 25.10 | 6.30 |
| D4b (stock, 100 steps, other pair; median over steps 2-100) | 76.14 | 29.52 | 13.26 | 25.20 | 5.91 |

D1 / D2 step: 71.76 / 74.71 = 0.961, on the same pair, back to back.
D3 / D4 step (100 steps each, same pair, back to back): 74.94 / 77.11 = 0.972. D4b, the same stock command on another pair at the same time: 76.14 (D3 / D4b = 0.984).

**Peak MiB per GPU** (GPU 0 / 1 / 2 / 3, `summary.json` `peak_mib`, of 95,830):

- D1: node-a 71,889 / 72,303 / 72,303 / 71,887; node-b 75,035 / 79,999 / 72,223 / 71,807
- D2: node-a 60,715 / 62,747 / 55,523 / 52,057; node-b 52,013 / 58,275 / 56,677 / 55,597
- D3: node-a 75,119 / 80,079 / 72,303 / 71,887; node-b 71,807 / 72,225 / 72,225 / 71,809
- D4: node-a 61,837 / 66,635 / 59,111 / 58,543; node-b 58,747 / 58,811 / 59,061 / 58,517
- D4b (`<JOB_10>`): node-a 61,903 / 66,751 / 59,155 / 58,409; node-b 58,757 / 58,983 / 59,149 / 58,613

**Deviations:** none from round C's commands beyond the parameters above; D4b ran outside the holder of D1-D4 with its own site file (cache folders only), as asked.
