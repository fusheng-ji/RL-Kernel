# H100 handoff T13: six H3-Image rows on #880 (2026-11-29)

## Why

Six RFC #738 rows are open as PRs against `test-h3-image`, each stacked on #880 (`3583b8dd1`). All of them are green on B200 and none has a Hopper run. On H100 the strict path binds rows that B200 runs as interim: the head projection (`video_output_projection_fp32`), `proj_in`, and the O, gate-up and down GEMMs of the blocks and the refiner. Each task checks its row with those SM90 rows in place.

| Task | PR | Row | File | Code head |
|---|---|---|---|---|
| T13-a | #883 | `h3_image_runtime_adapter_diffusers` | `T13-a.md` | `feat/h3-image-runtime-adapter-diffusers` @ `56d18cccd` |
| T13-b | #884 | `h3_image_runtime_adapter_vllm` | `T13-b.md` | `feat/h3-image-runtime-adapter-vllm` @ `f0791a686` |
| T13-c | #885 | `h3_image_runtime_adapter_sglang` | `T13-c.md` | `feat/h3-image-runtime-adapter-sglang` @ `ca42c27c1` |
| T13-d | #886 | `h3_image_training_adapter` | `T13-d.md` | `feat/h3-image-training-adapter` @ `7c002a892` |
| T13-e | #887 | `h3_image_ablation_overlay` | `T13-e.md` | `feat/h3-image-ablation-overlay` @ `e6dc54a62` |
| T13-f | #888 | `final_distributed_h3_image_run` | `T13-f.md` | `feat/h3-image-final-distributed` @ `28d28ea81` |

Each task file has its own Why, Code (full commit and tree hashes), Environment, Hardware and time, Commands, Expected (gates and reported values) and Results. The B200 values each task compares against are in `reference/<letter>/`.

Placeholders and rules are those of `../h3-image-20261123/README.md`: `<REPO>`, `<THIS_DIR>` (this folder), `<OUT>`, `<E1>`, `<V>`, `<IMG>`, `<CKPT>`. Each task adds its own worktree `<W13x>`; T13-b and T13-c add their own environments (listed in their files). Detached clean worktrees, change no file, report failures as they are, redact, `git commit -s`, no AI attribution.

**Do not set `PYTORCH_CUDA_ALLOC_CONF`** in any T13 task (T12 rule: the TP collective shares its staging buffer by CUDA IPC, which fails on expandable segments).

## Before the allocation (no GPU needed)

- **Two new environments.** Build them on a login node beforehand; both need the network.
  - T13-b: the vLLM-Omni `6039984e` venv `<VO>`, from the frozen list in `reference/b/` (`uv pip install --no-deps`; about 4 min and 11 GB of downloads on the B200 cluster).
  - T13-c: the SGLang `main` `7716b0de` venv, from its pinned lists in `reference/c/` (prebuilt wheels, nothing compiled). Its torch must equal `<E1>`'s (`2.13.0+cu130`); a mismatch is a stop-and-report.
- **Weights.** T13-b also needs the native `transformer/` and `vae/` of MiniMax-H3-Image (about 64 GiB, `<IMGV>` in `T13-b.md`). T13-c needs the SGLang model folder `<M>` (links into `<IMG>`, see `T13-c.md`). The other tasks use `<IMG>` as T6–T12 left it.
- **Six worktrees, six builds.** Each task builds `_C` in its own worktree on an allocated H100 (about 1 min with ninja on PATH, about 15 min without). T13-b builds against its own torch (2.14).

## Hardware and schedule

One exclusive 2 x 4 H100 allocation (93.6 GiB per card). Nothing crosses nodes except T13-e (eight independent processes over both nodes) and T13-f-b (8 ranks). Suggested order, about 15 hours in all; ask for `--time=18:00:00`:

| Phase | Node 1 (4 GPUs) | Node 2 (4 GPUs) | Wall time |
|---|---|---|---|
| 1 | T13-f-a: one-GPU reference, tests, four-rank grids (at least 4 h) | T13-a (about 1 h, ask 2 h), then T13-b (about 1.5 h) | about 4 h |
| 2 | T13-f-b: 8 ranks over both nodes (at least 5 h; needs the T13-f-a reference) | (same job) | about 5 h |
| 3 | T13-e on one node, edit arms as `k/3` (about 3.5 h, ask 6 h) | T13-d on 2 GPUs (2 h), T13-c on the other 2 (under 1 h after its build) | about 6 h |

If two separate allocations are easier, T13-e can instead run over both nodes in 4 hours (see `T13-e.md`), and T13-c / T13-d then follow on any free GPUs.

Memory notes that change how a task runs:
- **T13-b** fits only at `f0791a686`, with the DiT and the text encoder both at TP4: 86.7 GiB per GPU on B200 (97.3 GiB at the earlier head).
- **T13-c** runs one SGLang process per fixture; both fixtures in one process run out of memory at 93 GiB. Each process pins about 61 GiB of host memory, so two at once need about 125 GiB of host RAM; otherwise run them one after the other.
- **T13-d** edit training peaks at 81.6 GiB on B200: use an idle card.
- **T13-e** arm `I16:untiled` (edit) allocates 93.8 GiB on B200 and is expected to run out of memory on H100. It runs last on its own, is not a gate, and its log is sent as it is.

GPU-hours busy, roughly: a 2, b 6, c 2, d 1.7, e 14, f 30.

## Sending results back

Add `results/T13/<letter>/` for each task on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first (it is now `d158f2eda`) and never force-push. Each task file lists what to include. Add one line per task to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included; check that every JSON still parses. A task that is blocked or fails is reported as it is; the others go on. Push only that branch. No PR, no comment.
