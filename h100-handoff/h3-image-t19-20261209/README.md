# H100 handoff T19: `ws2_image_arbitrary_geometry` (#880) on 2 x 4 H100 (2026-12-09)

## Why

#880 adds the image geometry plan: which requests an H3 TP / CP grid accepts, which rows each rank holds, and the refusal codes for the rest. On B200 its runner (`tools/validation/models/h3_image_pdd_cp.py`) ran three fixtures on five accepted grids (CP3, CP5, CP6 and CP7 ring, TP2 x CP3 ring), bit for bit equal to the one-GPU canonical `Grid(1, 1)`, and on three grids the plan refuses (CP7 Ulysses, TP2 x CP2 ring + SP, TP2 x CP3 ring + SP). On H100 only the row's tests ran so far, inside #882's run (LG, one node of 4 GPUs). #880's body lists what is missing:

- **the row's runner**, on all eight grids. CP5, CP6, CP7 and TP2 x CP3 need more than one 4-GPU node;
- **TP8 across two nodes at `3583b8dd1`**. The head reads the TP collective's buffer through the cross-node `HierarchicalCollective` (`collective_capacity`); T12 ran TP8 across two nodes before that rule existed.

The fixtures are the largest requests of the stack: `t2i_example` (16,741 rows), `edit_example` (18,867 rows) and `edit_three_refs` (three references of different shapes, 21,653 rows). None of the CP degrees divides these lengths, so shard boundaries fall inside a reference or the target.

## Code

Head: `feat/h3-image-arbitrary-geometry` at `3583b8dd1e8135cad2e513e15f39fda2ac969f34` (tree `213923f9c877912d07ef034e79a17c5e7cd649ec`). The B200 accepted grids ran at `59da7d353` and the refused grids at `3d4e2d673`. `3583b8dd1` changes only the cross-node capacity rule, so single-node grids give the same result.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-image-arbitrary-geometry
git rev-parse FETCH_HEAD        # must be 3583b8dd1e8135cad2e513e15f39fda2ac969f34
git worktree add --detach <W19> FETCH_HEAD
git -C <W19> rev-parse HEAD^{tree}    # must be 213923f9c877912d07ef034e79a17c5e7cd649ec
```

Use a detached clean worktree and change no file. `<W19>` must be on a file system that both nodes see (as in T12-b). `t19.sh` builds `_C` and `_H3_C` in `<W19>` with `<E1>` on the first node (the build targets the visible GPU, so build on an H100 node, never on a login node).

## Environment and weights

Nothing new: the T12 / T18 environment.

| `t19.sh` variable | What | From |
|---|---|---|
| `E1` | torch 2.13 build env | T6 (`<E1>`) |
| `V` | Diffusers `875373ac` venv (torch 2.13, Triton 3.7.1) | T13-a (`<V>`) |
| `IMG` | MiniMax-H3-Image download | T6 |
| `CKPT` | MiniMax-H3 checkpoint (text encoder, for the capture) | T4 |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W19` | the worktree above | this task |
| `OUT` | `<OUT>/T19` | this task |
| `THIS_DIR` | this folder | this task |

Install nothing. **Never set `PYTORCH_CUDA_ALLOC_CONF`.** In particular, do not set `expandable_segments:True`: the TP collective shares its staging buffer by CUDA IPC. `t19.sh` unsets it. It sets `NCCL_RUNTIME_CONNECT=0` for the cross-node grids, as in T12-b.

If NCCL cannot connect across the nodes (`No route to host` while the process group starts), set `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` to the nodes' data interface before running the script and say so. T12-b needed neither on this cluster; on B200 the dry run needed `bond0`.

Each rank gets its own node-local Triton cache (`$TMPDIR`, else `/tmp`). A cache on the shared file system loses files when ranks on different nodes compile at once. The script removes it after each grid.

## Hardware and time

**One allocation of 2 nodes x 4 idle H100, exclusive**, with 4 tasks per node (`--nodes=2 --ntasks-per-node=4`, 4 GPUs per node). Run `t19.sh` from the batch step on the first node. Each grid is one `srun` step over whole nodes (`--ntasks-per-node=4 --gres=gpu:4`): ranks 0-3 on node 1, ranks 4-7 on node 2, so a TP group stays inside a node unless TP is 8. Grids of up to 4 ranks run on node 1 only. Tasks past the grid's rank count exit at once (`rank.sh`). Every rank sees all 4 GPUs of its node: Slurm may bind one GPU per task through `CUDA_VISIBLE_DEVICES`, so `rank.sh` sets it to `0,1,2,3`; the runner picks `cuda:LOCAL_RANK`. Before the grids the script records what each rank sees (`tasks-gpus.txt`: rank, local rank, `CUDA_VISIBLE_DEVICES`, torch device count, 8 lines ending in `4`).

| Grid | Ranks | Nodes | B200 |
|---|---|---|---|
| CP7 ring, CP6 ring, CP5 ring | 7, 6, 5 | 2 | accepted, bitwise |
| TP2 x CP3 ring | 6 | 2 | accepted, bitwise |
| CP3 ring | 3 | 1 | accepted, bitwise |
| TP8 (`--local-size 4`: hierarchical TP collective) | 8 | 2 | `t2i_example` accepted, bitwise (dry run below); the two edits refused: `collective_capacity` |
| CP7 Ulysses | 7 | 2 | refused: `ulysses_heads` |
| TP2 x CP3 ring + SP | 6 | 2 | refused: `sp_split` |
| TP2 x CP2 ring + SP | 4 | 1 | refused: `sp_split` |

**Time.** Every accepted grid first reruns the canonical one-GPU loop on every rank, then the grid. On B200 the canonical loops of the three fixtures take 448 + 569 + 757 s (30 min) per grid. On H100, T12's canonical `edit_two_refs` (17,203 rows) took 608 s. Expect about 45-50 min per accepted grid, 6 accepted grids, a few minutes per refused grid (weights load, then every rank refuses before any collective; CP7 Ulysses is refused before the weights load), plus build, tests and capture: **about 5.5 h. Ask for `--time=08:00:00`.** Budget: 2 nodes, 8 hours, 64 GPU-hours at most.

**Memory.** B200 peak 63.2-65.6 GiB per rank (the full weights are on every rank), so the H100 cards are enough.

## Commands

```bash
export W19=<W19> OUT=<OUT>/T19 THIS_DIR=<THIS_DIR>
export IMG=<IMG> CKPT=<CKPT> E1=<E1> V=<V> CUDA13=<CUDA13>
bash <THIS_DIR>/t19.sh > <OUT>/T19.log 2>&1
```

Stages: `build test capture grids collect`. To resume, run the remaining stages, e.g. `STAGES="grids collect" bash <THIS_DIR>/t19.sh`. A grid already in `grids.txt` with `exit=0` is skipped; delete its folder and its `grids.txt` line before rerunning it.

## Rerun after attempt 2 (2026-12-10)

Attempt 2 on H100 passed 7 of 9 grids. `tp1-cp3-ring` and `tp2-cp2-ring-sp` failed at the rendezvous (`DistNetworkError`, timed out after 600 s; step cancelled, exit 143). Both are one-node grids, and Slurm placed each step on the job's second node, while `t19.sh` exported `MASTER_ADDR` as the job's first node for every step. The cause was the script, not the operator. `rank.sh` now sets `MASTER_ADDR` per step to the step's own first node, where rank 0 runs. A B200 check on two nodes (`reference/b200/rendezvous.txt`) ran one-node steps on each node and a two-node step with the new `rank.sh`. The old one reproduced the timeout on the second node.

To rerun only these two grids, use attempt 2's `W19` as built and its `OUT` (its tests, inputs and the other seven grids stay) with this handoff's `t19.sh` and the same environment variables. One node of 4 H100 is enough: both grids are one-node grids.

```bash
cd <OUT>/T19
mkdir -p not-green-attempt2
for g in tp1-cp3-ring tp2-cp2-ring-sp; do mv grids/$g grids/$g.log not-green-attempt2/ 2>/dev/null; done
cp grids.txt collect.log collect.json not-green-attempt2/ 2>/dev/null
NNODES=1 GRIDS="1:3:ring 2:2:ring:sp" STAGES="grids collect" bash <THIS_DIR>/t19.sh >> <OUT>/T19.log 2>&1
```

The script skips grids already in `grids.txt` with `exit=0` and appends the two new lines; the collector reads the last line of each grid. `collect` then gates all nine grids. Time: `tp1-cp3-ring` is accepted (about 45-50 min), `tp2-cp2-ring-sp` is refused (a few minutes). Ask for `--time=01:30:00`. Send `not-green-attempt2/` with the results.

## Expected

B200 values are in `reference/b200/<grid>/summary.json`. The step-input metadata of the three fixtures is in `reference/b200/inputs/`.

- **Build.** `ext.txt` reads `ext True h3-cuda-strict-v1 2.13.0+cu130 3.7.1`; `build.log` ends `build exit=0`.
- **Tests.** `pytest.txt`: B200 at `3583b8dd1` with 4 GPUs gave `35 passed, 4 skipped` (the skips need 5 to 8 GPUs; the cross-node capacity test is included). No failure.
- **Capture.** `capture.log` ends `capture exit=0`. The `layout_sha256` and `sequence_length` in `inputs/<fixture>.inputs.json` equal `reference/b200/inputs/`: they depend only on the request.
- **Grids.** Every line of `grids.txt` reads `exit=0`. `collect.log` ends `ok True`, and `collect.json` has `ok` true. Its gates:
  - every grid wrote `summary.json` with `ok` true;
  - every accepted fixture has every rank's flags true (`step0_velocity_equal`, `step0_no_block_drift`, `records_equal`, `final_rows_equal`, `six_calls`, the `metadata_*` checks) and `step0_first_drift` / `first_record_drift` null;
  - every grid B200 ran makes the same decision on H100: accepted, or refused with the same codes;
  - the canonical records of each fixture are the same file in every accepted grid (the one-GPU loop is repeatable across jobs).
- **TP8 across the two nodes.** `collective_bytes` is the hierarchical collective's in-node buffer, 360,710,144 on B200. The plan refuses a TP request whose reduction needs more (`3583b8dd1`): `t2i_example` needs 359,998,464 bytes and is accepted (then bitwise like every accepted grid); `edit_example` (405,715,968) and `edit_three_refs` (465,626,112) are refused with `collective_capacity` on every rank before any collective. The collector reports this grid but has no B200 run of all three fixtures to gate it against: check these three decisions by hand. A different `collective_bytes` on H100 is a finding.
- **Reported, not gated:** `canonical_seconds`, `grid_seconds`, `grid_peak_memory_gib` per grid and fixture.

A grid that differs from its canonical run, a rank that hangs, or a grid whose decision differs from B200's is a finding: send it as it is, with the log.

## B200 dry run of this script

Job on 2 x 4 B200 (`--nodes=2 --ntasks-per-node=4`, `t19.sh` unchanged, `FIXTURES=t2i_example` to save time, `NCCL_SOCKET_IFNAME=bond0`), results in `reference/b200-dryrun-2x4/`:

- `tasks-gpus.txt`: 8 ranks, ranks 0-3 on node 1 and 4-7 on node 2, each with `CUDA_VISIBLE_DEVICES=0,1,2,3` and 4 devices.
- `grids.txt`: all 9 grids `exit=0`; `collect.log` ends `ok True (39/39 gates true)`.
- Accepted and bitwise: CP7, CP6, CP5 and TP2 x CP3 ring across the two nodes, CP3 ring on one node, TP8 across the two nodes (88 of 88 rank checks). Refused as on B200: CP7 Ulysses (`ulysses_heads`), TP2 x CP3 and TP2 x CP2 ring + SP (`sp_split`).
- The canonical records of `t2i_example` are the same file in all six accepted grids, and the same file as in the original B200 run of #880 (`59da7d353`, one node).
- About 13 min per accepted grid with one fixture (7.5 min of it the canonical loop), 1-2 min per refused grid; the run took 87 min.

Two launcher problems were found and fixed by the dry run before this job: tasks that saw one GPU each (`invalid device ordinal`), and a 3 + 3 placement of a 6-rank grid that would have split TP pairs across nodes.

## Sending results back

Add `results/T19/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include `T19.log`, `ext.txt`, `build.log`, `pytest.txt`, `capture.log`, `dirty.txt`, `phases.txt`, `nvidia-smi.txt`, `nodes-gpus.txt`, `tasks-gpus.txt`, `host-memory.txt`, `grids.txt`, `collect.log`, `collect.json`, `inputs/*.json`, every `grids/<grid>.log`, and every `grids/<grid>/summary.json` and `grids/<grid>/*.records.json`. Leave out `inputs/*.safetensors` and `rank.sh`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included. Check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
