# RFC #924 row 54 (`cuda_multiupdate_strict`): evidence

Real Miles RL runs on reduced Kimi-K3.1-Pro fixtures (4 and 13 layers, synthetic weights). Trainer: item 39
(#1003). Rollout: item 40 (#1008). Each run has row 54's report (`row54/report.json`), #993's checker verdict
(`row54/checker.json`), the steps manifest, the token captures (raw FP32 logprob bits, gzipped), the per-sync
digest summary and the last readback of every trainer and rollout process. Paths, hosts and job ids are
redacted.

## Charts

| file | what |
|---|---|
| `row54_13l_*.png` | B200, 13 layers, 1 node: strict and native, 10 updates |
| `row54_4l_*.png` | B200, 4 layers, 1 node: strict, native, policy loss, both controls |
| `row54_nodes_*.png` | B200, strict on 1 and 2 nodes, 4 and 13 layers |
| `row54_13l_rerun_*.png` | B200, 13 layers, 1 node, on #1003 7f503b458 + #1008 64f10a981 (policy loss) |
| `row54_h100_*.png` | H100, every H100 cell: 4 layers on 1 and 2 nodes, 13 layers with score centering on 2 nodes, both controls |

`*_logp_per_step.png`: mean |trainer recompute - rollout| of the selected-token logprob per rollout step, and
the share of tokens whose FP32 bits differ. `*_weight_checksum.png`: per step, whether every SGLang rank
installed the adapter the trainer streamed, and per update the share of LoRA elements #979's shard audit saw
change.

## `b200/`: B200 runs

8 x B200 per node; 2-node runs use 16 GPUs. Score-centering loss unless the name says `policy`.

| dir | run | code |
|---|---|---|
| `l13-1n-strict` | 13 layers, 1 node, strict, 10 updates | row 54 591278a6f |
| `l13-1n-native` | 13 layers, 1 node, native, 10 updates | row 54 591278a6f |
| `l13-2n-strict` | 13 layers, 2 nodes, strict, 10 updates | row 54 591278a6f |
| `l4-1n-strict` | 4 layers, 1 node, strict, 10 updates | row 54 591278a6f |
| `l4-1n-native` | 4 layers, 1 node, native, 10 updates | row 54 591278a6f |
| `l4-2n-strict` | 4 layers, 2 nodes, strict, 10 updates | row 54 591278a6f |
| `l4-1n-policy` | 4 layers, 1 node, strict, policy loss, 3 updates | row 54 591278a6f |
| `l4-1n-stale_adapter` | control: stale adapter from sync 2 | row 54 591278a6f |
| `l4-1n-skip_sync` | control: skipped sync from sync 2 | row 54 591278a6f |
| `l13-1n-strict-v3-policy` | 13 layers, 1 node, strict, policy loss, 3 updates | #1003 7f503b458 + #1008 64f10a981, ARITH v3 |
| `l13-1n-native-policy` | 13 layers, 1 node, native, policy loss, 3 updates | same |

`l13-1n-strict-v3-policy` step 2 has one diverging sample after a decode batch shrink. That was #1008's
`kda_conv` pad-row bug, fixed in #1008 4577efc9b; the H100 runs are on that head.

The planned B200 13-layer score-centering rerun on #1008 4577efc9b was cancelled; score centering under
strict was run on H100 instead (`h100/k31-54-s3n2-r4`).

## `h100/`: H100 runs

4 x H100 94 GB per node, copied unchanged from the H100 results (`SUMMARY.md` lists every stage). Each stage
dir has `summary.txt` (gates and the `K31_54_<STAGE>_PASS|FAIL` line), `gates.json`, the identity records
(code trees, Miles commit, module versions) and one dir per cell. All cells use score centering.

| dir | cells | result |
|---|---|---|
| `k31-54-f0-r1` .. `r4` | fixtures and extension build, once per checkout | pass |
| `k31-54-s1-r1` | 4 layers, 1 x 4, strict and native, 10 updates | pass |
| `k31-54-s2-r1` | 4 layers, 1 x 4, `stale_adapter` and `skip_sync` controls | pass (both refused, reported as lag) |
| `k31-54-s4-r1` | 4 layers, 2 x 4, strict, 10 updates | pass |
| `k31-54-s3n2-r4` | 13 layers, 2 x 4 (trainer TP8 EP8, one SGLang engine TP8 over both nodes), strict and native, 3 updates | pass |

`not-green-attempts/` keeps the three earlier 13-layer attempts:
- `k31-54-s3-r1`: 1 node, SGLang's host copy of the base on. Releasing that copy outlasted Miles' 120 s
  engine tick; no summary.
- `k31-54-s3-r2`: 1 node, host copy off. The first weight sync ran out of GPU memory in SGLang's LoRA stash.
- `k31-54-s3n2-r3`: 2 nodes. Every gate passed except the strict cell's rollout readback: after the first
  weight sync SGLang's dispatch ledger read 0. Its counters were not registered as buffers, so SGLang did not
  restore them after a weights release without host copy. Fixed by registering them (row 54 c640a6208);
  `k31-54-s3n2-r4` runs with the fix.

Note: `SUMMARY.md` describes the S3N2 rollout as "TP4 over both"; the cells' `launch.json` record the actual
layout, one engine at TP8 over both nodes.
