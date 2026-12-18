# Row 55 evidence (redacted)

RFC #924 row 55 compares native Miles with Miles + RL-Kernel strict (items 39 #1003 and 40 #1008): per step and
phase, throughput, and memory. It runs a reduced Kimi-K3.1 fixture (4 or 13 layers, 896 experts) on Miles
`e48b551` for 6 steps, with step 0 excluded. Rows 53 / 57 (#992, #994, #995) are used as written.

## What is where, newest first

| Path | Hardware, code | Contents | Use for |
| --- | --- | --- | --- |
| `b200-bundle-v4-8d0425203/` | B200, 1 x 8 (TP8 = EP8). RL-Kernel `8d0425203` (fork branch `k31/row57-run-build`): this stack plus #1008, #1062 and the strict v4 seams | Row 57 cell `l4-n1`: 4 layers, `score_centering`, 11 rollouts (10 updates), native + strict **v4**, with row 54's checker output per arm (`*/consistency.json`, `*/row54/`). #995 `create` accepted: `bundle-full.json` (`cuda-bundle.v1`, 48 artifacts) and `bundle-create.txt`. Raw memory samples are gzipped (`raw/mem-node0.jsonl.gz`). `SUMMARY.md` | **Row 57 / #995 full bundle**: strict v4 0 / 2,116,782 tokens mismatched. Correctness, not a performance result (strict SGLang without CUDA graphs) |
| `b200-bdf36a1e5/` | B200, 8 per node (TP8 = EP8 per node). RL-Kernel `bdf36a1e5`, the same tree as `h100-r2/` | The fixed-head B200 matrix: 4L / 13L on 1 / 2 nodes, `score_centering` and `policy_loss` (`l4-n1`, `l4-n1-policy`, ... `l13-n2-policy`). `SUMMARY.md`, `decode.tsv` and `report/` over all eight cells | **The current B200 numbers** |
| `h100-r2/` | H100, 4 per node. RL-Kernel `bdf36a1e5` (#1063): row 55 with #1008 `ae3fc5730` (adds `84b313ca8`, fewer seam kernels per decode step), handoff `6fc177d85` | Round 2: the four 4-layer cells of `h100/` again (`*-r2`), plus 13 layers on 2 x 4 (`l13-n2-sc-r2`, `l13-n2-policy-r2`). Same layout as `h100/`; `SUMMARY.md` and `report/` over all six cells | **The current numbers** |
| `dryrun-ae3fc5730/` | B200, 4 of 8 GPUs (TP4 / EP4). The round 2 handoff, same code as `h100-r2/` | Round 2's dry run: `l4-n1-policy`, **3 steps** (2 measured), `K31_55_CELL_PASS` | Checks that the scripts run. Not a result |
| `h100/` | H100, 4 per node. RL-Kernel `c2a940cc3`: row 55 `f0faf43f1` with #1008 `4577efc9b` (strict top-128, `kda_conv` pad-slot fix, logp host-sync fix) | Cells `l4-n1-sc-r1` and `l4-n1-policy-r1` (1 x 4, TP4 / EP4); `l4-n2-sc-r1` and `l4-n2-policy-r1` (2 x 4, TP4 / EP8, one rollout engine per node). Also `p0/prep.log` and `SUMMARY.md`. Every cell has `K31_55_CELL_PASS`, `gates.json`, a preflight record per node, `post/` (#992 / #994 / #995 logs and rc) and `cell/` in the B200 layout. `report/cells.json` and `report/charts/` come from `tools.validation.kimi_k31_perf_cells`. | Round 1, on the previous #1008 head |
| `dryrun-4577efc9b/` | B200, 4 of 8 GPUs (TP4 / EP4). RL-Kernel `ae0d32bd2`, the same code as `h100/` | The H100 handoff's own dry run: `l4-n1-policy`, **3 steps** (2 measured), `K31_55_CELL_PASS` | Checks that the H100 scripts run. A 3-step dry run, not a result |
| `nsys-64f10a981/` | B200, 1 x 8. RL-Kernel at item 40 `64f10a981` | `nsys stats` exports of one 8 s strict rollout window per arm (native / strict / strict with native logp), and `summary.json` | Why rollout was 2x before the logp host-sync fix. Profiling only |
| `item40-64f10a981/` | B200, 8 per node. Item 40 `64f10a981` | The four `policy_loss` cells rerun after strict top-128 and the pad-slot fix, but before the logp host-sync fix (rollout about 2x). `item40-caveat.json` notes the `kda_conv` pad-row bug in this revision. | Performance and memory only, not logp or consistency |
| `l4-n1/`, `l13-n1/`, `l4-n2/`, `l13-n2/` | B200, 8 per node (TP8 = EP8 per node). RL-Kernel `8be4935ac`, before the pad-slot fix and strict top-128 | The first matched matrix, recipe `score_centering`: 4L / 13L on 1 / 2 nodes | **Pre-fix**; superseded by `b200-bdf36a1e5/` |
| `l4-n1-policy/`, `l13-n1-policy/`, `l4-n2-policy/`, `l13-n2-policy/` | As above | The same layouts with Miles' `policy_loss` in both arms | **Pre-fix** |
| `report/` | As the eight B200 cells | `cells.json`, per-cell charts and `perf-cells-ratio.png` over the eight `8be4935ac` cells. `seam-latency.json` / `.png` from `benchmarks/benchmark_kimi_k31_miles_seams.py` on 1 B200 at `8be4935ac` (ARITH v3) | Pre-fix |
| `shared-cache/` | B200, earlier round | Both arms shared one JIT cache and native ran first, so their **perf numbers are NOT comparable**. Their conditions and provenance are valid. Also holds `l4-n1/aligned-sgldet/UNSUPPORTED.json` | Conditions only |
| `flink-53-57-note.md` | | How #992 / #994 / #995 behaved on these runs | |

Each cell folder, on either GPU, has the same parts:
* `comparison.json`: #992 in its labelled scope mode. `score_centering` cells have a `comparison-check.v1`; `policy_loss` cells have a conditions-only record (loss substituted).
* `performance.json` / `.png`: #994 `perf_report`. `score_centering` cells only.
* Per arm: `run.json`, `command.txt`, `runtime.log`, `launch.json`, `perf.jsonl` (+ meta), and `raw/` probe and memory traces.
* Per cell: `env.json`, `revisions.json` and `gpu-inventory.csv`; on B200 also `cotenant-jobs-per-node.txt`.
* `bundle-probe.json`: #995 `create-probe`, verified.
* `bundle-create-refusal.txt`: #995 `create` refused because no matching row 54 report exists.

Not run:
* 13 layers on 1 x 4 H100: they do not fit. The 13-layer 1-node cells exist on B200 only (`b200-bdf36a1e5/`). The 2 x 4 13-layer cells ran in round 2 only (`h100-r2/`).

## H100 round 2, the current numbers

Strict / native, medians of steps 1-5, on #1008 `ae3fc5730` (`h100-r2/SUMMARY.md`). Peak HBM is the per-GPU maximum
over steps 1-5.

| Cell | step | rollout | train | decode tok/s (native → strict) | peak HBM GiB (native → strict) |
| --- | ---: | ---: | ---: | --- | --- |
| 4L, 1 x 4, `score_centering` | 1.05 | 1.19 | 1.01 | 3319 → 2632 (0.79) | 53.0 → 47.6 |
| 4L, 1 x 4, `policy_loss` | 1.05 | 1.20 | 1.01 | 4172 → 3474 (0.83) | 52.7 → 47.8 |
| 4L, 2 x 4, `score_centering` | 1.06 * | 1.21 | 0.99 * | 3263 → 2533 (0.78) | 35.9 → 34.5 |
| 4L, 2 x 4, `policy_loss` | 0.98 * | 1.20 | 0.84 * | 4159 → 3472 (0.83) | 35.9 → 34.5 |
| 13L, 2 x 4, `score_centering` | 1.03 | 1.19 | 0.96 | 1312 → 1096 (0.84) | 81.6 → 80.5 |
| 13L, 2 x 4, `policy_loss` | 1.00 | 1.18 | 0.93 | 1329 → 1114 (0.84) | 81.6 → 80.5 |

\* Native noise on 2 nodes, as in round 1 (below).

## B200, #1008 `ae3fc5730`

Strict / native, medians of steps 1-5, on RL-Kernel `bdf36a1e5` (the same tree as H100 round 2;
`b200-bdf36a1e5/SUMMARY.md`). 8 x B200 per node, TP8 = EP8, rollout batch 8 x 8, max response 3072. Decode is
SGLang's batch throughput at 16 running requests, CUDA graphs on in both arms.

| Cell | step | rollout | train | decode tok/s (native → strict) | peak HBM GiB (native → strict) |
| --- | ---: | ---: | ---: | --- | --- |
| 4L, 1 x 8, `score_centering` | 1.12 | 1.22 | 0.97 | 4099 → 3231 (0.79) | 44.8 → 39.2 |
| 4L, 1 x 8, `policy_loss` | 1.14 | 1.31 | 1.07 | 5641 → 4257 (0.75) | 44.6 → 38.9 |
| 4L, 2 x 8, `score_centering` | 1.04 | 1.17 | 0.92 | 3921 → 3244 (0.83) | 45.1 → 39.0 |
| 4L, 2 x 8, `policy_loss` | 0.97 | 1.30 | 0.79 | 5402 → 4123 (0.76) | 45.1 → 39.1 |
| 13L, 1 x 8, `score_centering` | 1.11 | 1.34 | 1.02 | 2575 → 1838 (0.71) | 68.5 → 62.7 |
| 13L, 1 x 8, `policy_loss` | 1.11 | 1.41 | 1.01 | 2697 → 1889 (0.70) | 68.8 → 62.8 |
| 13L, 2 x 8, `score_centering` | 1.10 | 1.29 | 1.03 | 2533 → 1827 (0.72) | 68.4 → 62.5 |
| 13L, 2 x 8, `policy_loss` | 1.07 | 1.40 | 0.95 | 2703 → 1901 (0.70) | 68.7 → 62.7 |

Strict saves 5.5-6.1 GiB of peak HBM per GPU in every cell, and 1.35-1.45 GiB of trainer CUDA allocator peak. Host
memory per node is within 3 %.

Strict decode is slower than in the first B200 matrix (`l4-n1/` ...; strict / native 0.86-1.03 there, 0.70-0.83
here), while native is unchanged (4L 1-node rollout 55.5 → 55.2 s). Those cells ran row 55 `8be4935ac`, whose
item 40 predates #1008 `64f10a981` ("every contract group bound"), so fewer SGLang seams were bound. It is not a
regression of `ae3fc5730`: the B200 dry runs give strict / native decode 0.741 at `4577efc9b` and 0.747 at
`ae3fc5730` (`dryrun-*/`).

## H100 round 1

Strict / native, medians of steps 1-5, on #1008 `4577efc9b`. Decode is SGLang's batch throughput at 16 running requests, with CUDA graphs
on in both arms. HBM is the per-GPU peak over all processes (NVML).

| Cell | step | rollout | train | decode tok/s (native → strict) | peak HBM GiB (native → strict) |
| --- | ---: | ---: | ---: | --- | --- |
| 4L, 1 x 4, `score_centering` | 1.07 | 1.27 | 1.02 | 3463 → 2582 (0.75) | 53.1 → 47.8 |
| 4L, 1 x 4, `policy_loss` | 1.02 | 1.20 | 0.96 | 4174 → 3444 (0.83) | 52.8 → 47.8 |
| 4L, 2 x 4, `score_centering` | 1.00 | 1.23 | 0.85 * | 3346 → 2538 (0.76) | 35.6 → 34.5 |
| 4L, 2 x 4, `policy_loss` | 0.97 | 1.21 | 0.52 * | 4172 → 3430 (0.82) | 35.6 → 34.5 |

\* Not a strict speedup. On 2 nodes the native arm's train phase jumps between 36 s and 70-110 s from step to step,
while the strict arm stays at 36-37 s. In the steps where native is at its floor, the two arms match (`perf.jsonl`
per arm).

Compared with B200: rollout was about 2x at `64f10a981` (`item40-64f10a981/`, `nsys-64f10a981/`) and 1.33x in the
4-GPU dry run on the fixed code. On H100 it is 1.20-1.27x in round 1 and 1.18-1.21x in round 2.

## Provenance and redaction

Every run builds `rl_engine._C` in its own source copy and loads that build (`env.json` `c_file`, preflight `G2`).
Each arm has its own cold Triton / Inductor / XDG cache on node-local storage.

The B200 cells were packed by `stages/pack_evidence.py`; `b200-bdf36a1e5/` by its version that applies the handoff's `collect.py` (`47318ffaf`) rules. `h100/` and `dryrun-4577efc9b/` were packed by the
handoff's `collect.py` (`c271a176b`); `h100-r2/` and `dryrun-ae3fc5730/` by its round 2 version (`47318ffaf`). It
also re-creates and verifies the #995 probe on the redacted bytes.
Placeholders:
* paths: `<WORK>`, `<W>`, `<RES>`;
* host names: `node0..`; DNS domains are removed;
* private IPs: `<ip>`, also inside URL-encoded URLs;
* the user: `user`; job IDs: `JOB`;
* network devices: `<IFACE>`.

The remaining `/data/` strings are `<WORK>/data/...` or Miles' module path `training_utils/data/rollout.py`.
