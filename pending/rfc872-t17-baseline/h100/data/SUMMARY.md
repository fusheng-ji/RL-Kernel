# H100 results: RFC #872 Task 17 baseline (B0) under the task 16 protocol, handoff `d2b12a2f3`

Run 2026-12-04/05 in the 2 x 4 holder `<JOB_6>` (node-a, node-b), tree `t17` = `d2b12a2f3`, AReaL bundle and
Qwen3-8B-Base as the README. Collected with `t17_collect.py` (`REDACTION OK`) plus our usual redaction pass.

| Run / stage | Time (CET) | Result |
|---|---|---|
| S0 smoke | 12-04 -02:10, eval -02:16 | TRUSTED, eval 12 result files |
| C0 calibration | 12-04 -02:32 | TRUSTED |
| PA pilot_a, first attempt | 12-04 01:51-03:44 | **cancelled at update 112 of 300** by our mistake (killing the queue bash ended its tmux lane, SIGHUP cancelled the driver); not a gate, software or hardware failure. `not-green/pilot_a-B0-s1-cancelled112/` (no checkpoints; `STOP.txt`, `run_record.json` status `running` as left) and `reports/pilot_a-B0-s1-cancelled112/` |
| PA pilot_a (rerun, 400 min limit, recover `mode: disabled`, from `global_step` 0) | 12-04 03:51-08:56 | **TRUSTED**, 300 of 300 updates |
| EA evaluation | 08:57-10:31 | 93 result files |
| SC full_sync_control (by hand, 360 min limit) | 12-04 22:51 - 12-05 02:41 | **TRUSTED**, 150 of 150 (recover `mode: disabled`, `global_step` 0-149) |
| ES evaluation | 12-05 02:41-03:35 | 48 result files |
| R report | 12-05 03:35 | `reports/baseline/REPORT.md` |

SC ran by hand with a 360 min limit instead of the queue's SC stage (owner 2026-12-04); ES and R through `t17_queue.sh`.
