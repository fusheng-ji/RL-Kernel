# K3.1 item 33 (PP) on H100, handoff `752da82722884a938d3503c57afd77a7cce44ada`

One 2 x 4 H100 (94 GB) allocation, node-a and node-b; `run.sh` as handed off. Times CET, 2026-12-08. Tree clean (`dirty=0`) before and after.

| stage | where | time | result |
|---|---|---|---|
| H0 build + tests | node-a, 1 GPU | 17:33–17:38 | build exit 0; `_C` inside `<RLK>`, no missing ops; pp tests **33 passed** (`rc=0`); kernel tests **444 passed, 2 skipped** (`rc=0`); `run.sh H0 exit=0` |
| H1 single node | node-a, 4 GPUs | 17:38–17:45 | 19 cells, all `rc=0`; every `pp*` cell `BITWISE`; the 6 controls as expected (below); `run.sh H1 exit=0` |
| H2 2 x 4 | node-a + node-b | 17:52–17:55 | 7 cells, `rc=0` on both nodes; `run.sh H2 exit=0` on both |
| H2cmp | node-a | 17:55 | 7 of 7 lines `BITWISE`; `run.sh H2cmp exit=0` |

Gates as corrected by the owner on 2026-12-08 (the README numbers were wrong; same handoff SHA):
- H0 pp tests: 33 (20 stage-map + 13 split), not 53; `rc=0`. Met.
- H0 kernel tests: `rc=0`; the only skips are the 2 prior-art comparisons in `test_kda_strict.py` that cannot import `fla` (`could not import 'fla.ops.kda': No module named 'fla'`). No other skip. Met.
- H1 controls: `run.sh` passes no row, so row 0 is perturbed (not 5 / 3 as in the README table). `ctl_stage_hidden` first drift `layer.7` row 0 (eval and train); `ctl_stage_grad` first drift in train `layer.11.grad` row 0. Met. The others refuse as in the README table: `ctl_wire_dtype` `WireSpecError ... hidden sent torch.float32 != expected torch.bfloat16`; `ctl_drop_state` `WireSpecError ... entries sent 0 != expected 1`; `ctl_wire_hidden` forward `HandoffError ... hidden arrived changed`; `ctl_wire_grad` backward `HandoffError ... hidden arrived changed`.

Deviation: H2 ran with the interface pinned from the start (`NCCL_SOCKET_IFNAME=<IFACE>` on both nodes, `logs/H2-launch_env.txt`), as allowed for this site; no other NCCL variable.

Files: `H0/`, `H1/`, `H2/` as written by `redact.py` (`H0/*.txt`, every `rank*.json`, every `summary.{json,md}`; 107 files, `redact.py` reported 0 strings to check); `logs/` with `H0.log`, `H1.log`, `H2.node0.log`, `H2.node1.log`, `H2cmp.log` (whole files, 8–37 lines each), `H0-build.tail200.log` (last 200 lines of the build log), `H2-launch_env.txt`. No `.pt`.
