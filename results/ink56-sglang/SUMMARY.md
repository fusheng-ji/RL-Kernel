# INK-56 SGLang strict binding v1 on H100 (S0/S1 handoff `76337b693`, S2-S7 handoff `c75ebf46f`; code `6fd194038`), TAG r1

Run on the 2 x 4 holder `<JOB_6>` inside the Miles image (SGLang `99f0be56` + Miles' partial-load patch, the only local change,
`S0/sglang-local.diff`). Placement: slots of one 4-GPU image step per node (no `--overlap`), one stage per GPU,
`CUDA_VISIBLE_DEVICES=<k>` and port `31000 + 211 x k` given explicitly to `stage.sh` (stages on one card ran one after
the other). S0/S1: node-a card 3, 12-04 22:15-22:27 CET (runbook `76337b693`). S2-S7: node-b, 12-05 03:38-04:26 CET
(runbook `c75ebf46f`; S2/S3 `ARITH=v1`, S4/S5 v2, S6/S7 v3 as `stage.sh` sets them).

Versions (`S0/env.txt`): `3.12.16 2.14.1+cu130 13.0 3.8.0 NVIDIA H100 (9, 0)`; `sglang 99f0be56153d55b79b08301543ab046583890ccc`. S0: `CHECKPOINT_IDENTICAL` (`checkpoint.diff` empty).

| Stage | Runbook | Placement | Gate | Decode CUDA graphs replayed | Throughput tok/s (first entries of gate.txt) |
|---|---|---|---|---|---|
| S1 | 76337b693 | node-a card 3 (12-04) | ALL_PASS (7 PASS, 0 FAIL) | - | 522.9, 523.7 |
| S2 | c75ebf46f | node-b card 2 | ALL_PASS (19 PASS, 0 FAIL) | - | 6.0 |
| S3 | c75ebf46f | node-b card 3 | ALL_PASS (16 PASS, 0 FAIL) | - | 3.0 |
| S4 | c75ebf46f | node-b card 3 | ALL_PASS (19 PASS, 0 FAIL) | - | 58.5 |
| S5 | c75ebf46f | node-b card 3 | ALL_PASS (20 PASS, 0 FAIL) | yes | 241.8 |
| S6 | c75ebf46f | node-b card 0 | ALL_PASS (19 PASS, 0 FAIL) | - | 72.8 |
| S7 | c75ebf46f | node-b card 0 | ALL_PASS (20 PASS, 0 FAIL) | yes | 302.3 |

Seconds per stage (start-end, CET): S1 22:17-22:27, S2 03:38-04:26, S3 03:38-03:56, S4 03:56-04:14, S5 04:14-04:25, S6 03:38-03:59, S7 03:59-04:10; S0 22:15-22:17 (12-04).
Peak memory: in each stage's `stage.log` / `server_*.log`. `routes/` is sent whole (under 200 MB per stage).
Deviations: `--mem-fraction-static 0.80` (the README's default; B200 used 0.55); stages started directly with `stage.sh`
in a 4-GPU step (README's pinned way) rather than `run_parallel.sbatch`; S2/S3 on the newer runbook `c75ebf46f` (same
code); `.console` files are the stdout of each `stage.sh` call.
