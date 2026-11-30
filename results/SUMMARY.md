# H100 results: MiniMax-H3-Image rows of RFC #738 (handoff 44a2b97b5; T1–T4 run from 1a7c454c3, whose T1–T4 text is unchanged)

Hardware: NVIDIA H100 (95830 MiB, driver 580.173.02), GPU 0 of an otherwise idle node for every task:
- T1 on node-a;
- T3, T4 and T2 on node-b (one after another);
- T5 on node-c.

Every node showed 0 MiB used at the start of each task (`env.txt`). torch 2.13.0+cu130, CUDA 13.0, Python 3.12.15.
Environment:
- `<V>` was built exactly as in the README: `<E1>/bin/python -m venv --system-site-packages <V>`, then `pip install --no-deps` of Diffusers `875373ac`, which gives `0.42.0.dev0` (`pip-list.txt`).
- Because `<E1>` is itself a venv, `<V>` inherits E1's conda base environment, not E1's own layer:
  - `<V>` has transformers 5.17.0 (like B200), Pillow 13.0.0 (B200 12.3.0) and tokenizers 0.23.3 (B200 0.23.2);
  - E1's own layer has Diffusers 0.41.0 and transformers 5.13.1. This matters for T1 b and d.
- Weights:
  - `<IMG>` is the README `snapshot_download` at `8ced6006`; the VAE sha256 is `5bb28096…`, as required;
  - `<CKPT>` is the MiniMax-H3 checkpoint at `42ed227e`.
- Code:
  - both bundles verified;
  - all 11 refs match `refs.txt`;
  - upstream `test-h3` is now `fc4989f7` and contains `3f93cae8b`; `<B>` is `3f93cae8b` as written.
- Every worktree's tracked status was empty before and after each step.

| Task | Command (README) | Exit | Headline |
|---|---|---|---|
| T1 build | `setup.py build_ext --inplace` in `<W>` and `<B>` (E1) | 0 / 0 | `_C` inside each checkout (`T1/c-file-*.txt`) |
| T1 a | pytest `tests/models/minimax_h3_image`, `<V>` | 0 | **320 passed, 0 skipped**, as on B200 |
| T1 b | the same pytest with `<E1>` | 1 | **3 failed**, 267 passed, 50 skipped (B200: 264 passed, 56 skipped); see below |
| T1 c | `h3_image_fingerprint.py check` | 0 | `ok: 0eefe73a8ffa69ac3a4cf8bebcf3b770d3bbf48c21320df1fe72f2ec5ad02579` |
| T1 d | pytest `tests/models` at `<W>` and `<B>` (E1, `RL_KERNEL_H3_WEIGHTS` set) | 1 / 1 | head: 4 failed, 1694 passed, 207 skipped; base: 1 failed, 1427 passed, 157 skipped. Fails only at head: the same 3 tests as T1 b |
| T2 | `h3_image_cross_env_probe.py --compare probe-b200-89061319.json` | **1** | `hardware-independent digests differing: 1` (`canvas.plans`); Pillow resize digests differing: 1; all 30 `cuda_equals_cpu` / `cuda_round_trip` True; drift `repeat_bitwise_equal` true, max_abs fp64 4.4e-16 (B200 3.3e-16), fp32 2.4e-7 (B200 2.4e-7) |
| T3 pytest | pytest `tests/models/minimax_h3_image` at `<W3>` | 0 | 92 passed |
| T3 evidence | `h3_image_vae_evidence.py --verify-sha256 --timing-repeats 7`, then `--check-manifest` | 0 / 0 | all verdicts equal B200's (only `diffusers_batched_batch_invariant_default_flags` false); tiled decode 2150 ms (B200 1486), untiled 1168 ms (860); encode tiled 344 ms (264), untiled 141 ms (103); peak 9.37 GiB (9.36); `manifest up to date` |
| T4 evidence | `h3_image_text_presentation.py evidence --verify-weights` | 0 | `all_equal_diffusers` True (full model and 50-layer stack, all 4 cases), `all_cpu_digests_match_sealed` True, `--verify-weights` checked 23 text-encoder files against the pin `h3-qwen3vl-layer50-v1` without error, stack peak 50.6 GiB (B200 50.59) |
| T4 pytest | pytest `tests/models/minimax_h3_image` at `<W4>` | 0 | 95 passed, 0 skipped (`test_release_fixtures_bitwise_against_diffusers` ran and passed) |
| T5 build | `setup.py build_ext --inplace` in `<W5>` (E1) | 0 | `ext.txt`: path inside `<W5>`, `True` |
| T5 a | pytest `test_h3_image_reference_conditioning.py` | 0 | **46 passed, 0 skipped** |
| T5 b | `h3_image_reference_conditioning.py --device cuda` | 0 | `arms not equal to the CPU reference or failing the fixed-row loop: none`; CPU-generator arms equal B200 for all 4 fixtures; `probes` equal B200 exactly |
| T5 c | `h3_image_refcond_real_vae_check.py` | 0 | `all_green True`; all 4 arms bitwise equal to Diffusers, rows fixed over 6 steps |
| T6 | `h3_image_full_chain.py --root <IMG> --text-encoder-root <CKPT> --out <OUT>/T6/run --repeat`, then pytest `test_h3_image_full_chain.py` (`<V>` + accelerate 1.16.0) | 0 / 0 | `exit=0`, `all_gates_pass True`; all 4 fixtures: `gate`, `secondary_equal`, `run_to_run_equal` true, `first_drift` null, all 11 stages equal; **26 passed**; peak memory 64.9 / 67.0 / 67.0 / **67.3** GiB (`t2i_upscaled` / `t2i_example` / `edit_two_refs` / `edit_example`); seconds per fixture, RL-Kernel chain / Diffusers: 4.6 / 6.4, 21.7 / 28.8, 17.3 / 19.1, 23.0 / 29.8 |
| T11 | T10-edit second process: `h3_image_trajectory.py --fixtures edit_two_refs,edit_example --strict-only --against results/T10/edit/run-a` (from `9991f16fa`), in `<W10>` at `4cfa3cbfc` as is (no rebuild) | 0 | `ok True`, `six_in_order` true for both; `binding_counts` row 30 / interim 6 / reference 3; `equal_to_other_process` **true** for `edit_two_refs` and `edit_example`; `fixed_reference_rows.fixed` true for both; peak 69.3 / 69.8 GiB, 608.8 / 730.3 s; status before/after 0 / 0; node-b GPU 0 (0 MiB at start, chosen as the first idle card) (`T11/`) |
| T12 | `h3_image_pdd_cp.py` grids from `c4c53fc20` in `<W12>` (built strict, `ext.txt` `True h3-cuda-strict-v1 3.7.1`): a, node-a with 4 GPUs: pytest new + suite, `h3_image_step.py capture`, 7 grids (`tp2-cp1-ring --ws1`, `tp1-cp2-ulysses`, `tp1-cp2-ring`, `tp2-cp2-ring`, `tp4-cp1-ulysses`, `tp1-cp4-ring`, `tp2-cp2-ulysses`), Diffusers probe (ulysses/ring/tp x 2/4); b, 8 ranks over node-a + node-b, `NCCL_RUNTIME_CONNECT=0`: 5 grids (`tp4-cp2-ring`, `tp4-cp2-ulysses`, `tp2-cp4-ring`, `tp1-cp8-ring`, `tp8-cp1-ulysses`) | 0 | build 0; pytest new **47 passed, 1 skipped**, suite **567 passed, 16 skipped**; capture 0; all 12 grids `exit=0`, `ok True`; probe 6/6 exit 0; status before/after a/after b 0 / 0 / 0. `ws1_vs_canonical` final latent rel 0.2104 (t2i) / 0.1556 (edit), first drift at step 0 velocity. Probe (`_native_cudnn`): every mode `parallel_repeat_equal` and `ranks_agree` true, `parallel_equal_single` false, step-0 generated rel_l2 0.0132–0.0398. `collective_bytes`: 370147328 for tp2-cp1 and tp4-cp1, 268435456 for every tp>1 with cp>1, null for the tp1 grids and for **tp8-cp1-ulysses** (`T12/`) |
| T13-a | #883 `h3_image_runtime_adapter_diffusers`, `56d18cccd` in `<W13a>` (built strict on an H100 of `<JOB_3>`, `ext.txt` `True h3-cuda-strict-v1 3.7.1`); node-b of the 8 h allocation, 4 GPUs, commands of `T13-a.md`: pytest new (GPU 0), image suite + `test_h3_runtime_integration.py` (GPU 1), `h3_image_runtime_adapter.py` per fixture (audit on `t2i_upscaled`, `edit_two_refs`) | 0 | build 0; pytest new **20 passed**, suite **608 passed, 26 skipped** (as B200; skips: GPU count, `VERL_OMNI_PATH`); all 4 fixtures `exit=0`, `ok True`, `heads_released` True; `binding_counts` **31 row / 6 interim / 2 reference** (as expected for H100). P/R == R/R in bytes on every fixture, and equal to the H100 #870 run: `t2i_upscaled` `823fbda1…` / `ee3963f5…`, `t2i_example` `cdb3579e…` / `067eff9b…`, `edit_two_refs` `708e26e4…` / `b832b89f…`, `edit_example` `d2483f04…` / `9a58998d…` (final latent / decoded, full hashes equal `expected.json`). P/P equals the T6 pinned run on all 4 (`be2f259d…`/`d38897a4…`, `07ae5241…`/`8e144e40…`, `2f9fc820…`/`4f12906f…`, `ba378601…`/`94cca3bc…`). Audit: `bound` True, `fell_back` null, `equal_to_strict` True on both. `strict_vs_pinned` step-5 latent rel-L2 0.295 / 0.290 / 0.118 / 0.0372, decoded PSNR 17.8 / 18.2 / 28.7 / 39.6 dB. P/R seconds 95.8 / 783.5 / 813.0 / 952.8 (R/R 65.0 / 771.8 / 809.4 / 944.1), peak 65.4 / 69.2 / 69.4 / 69.9 GiB; status before/after empty (`T13/a/`) |
| T13-f-a | #888 `final_distributed_h3_image_run`, `28d28ea81` in `<W13f>` (built strict on an H100 of `<JOB_3>`, `ext.txt` `True h3-cuda-strict-v1 3.7.1`); node-a of the 8 h allocation, 4 GPUs, commands of `T13-f.md`: one-GPU reference (8 canvases, 4 `prepare` processes at once), merge, CPU verify, H100-vs-B200 report, pytest new + image suite (GPU 0), 4 four-rank grids + CPU verify | 0 | `prepare fail=0`, `merge exit=0`, `verify reference exit=0` (`ok` True, all 8 `step_tensors` `match`), reference seal `89be6b08…`; pytest new **26 passed**, suite **604 passed, 25 skipped** (the predicted count; skips need 2–8 GPUs). Grids `tp1-cp4-ring`, `tp1-cp4-ulysses`, `tp2-cp2-ring`, `tp4-cp1-ulysses`: every run and verify `exit=0`; `ok` True, `mode` `against_reference`, no `environment_mismatches`, all 8 canvases `first_drift` null; all 320 per-rank flags per seal true. `collective_bytes` null / null / 268435456 / 405798912, `tp_collective` `DeterministicCollective` on TP2/TP4. H100 vs B200 reference (reported, `exit=1` as expected): `environment_mismatches` `gpu`, `compute_capability`, `python` (3.12.15 here, 3.12.14 on B200), `source_commit`; first drift at `inputs` `references[0]` (+ `layout.conditioned_reference_rows_sha256`) on both edit canvases, at step 0 velocity (`pdd_head` 0, all image rows) on the 6 T2I canvases. R/P arm: first drift at step 0 velocity on every canvas, latent rel-L2 after step 0 7e-4 to 1.5e-3, after step 5 4.55e-2 to 0.351. Reference strict transformer seconds (6 calls): `t2i_square_2048` 41.1, `t2i_wide_16x9` 40.9, `t2i_tall_9x16` 40.9, `t2i_ultrawide_21x9` 41.4, `t2i_uhd_16x9` 144.6, `t2i_example` 572.7, `edit_wide_two_refs` 605.3, `edit_example` 725.9; peaks 66.2–73.1 GiB. Reference wall 28 min, grids 12–14 min each; status before/after empty. `*.safetensors` left out (digests in the seals); no seal was changed by redaction. T13-f-b: next row (`T13/f/`) |
| T13-f-b | #888, the same `<W13f>` build on both nodes (shared file system); 8 ranks, `srun` 4 per node over node-a + node-b of the 8 h allocation, `NCCL_RUNTIME_CONNECT=0` (the README exception; no other NCCL variable, `nccl-env.txt`), against the T13-f-a H100 reference | 0 | `placement.txt`: ranks 0–3 `node_index=0`, ranks 4–7 `node_index=1`. Grids `tp1-cp8-ring`, `tp1-cp8-ulysses`, `tp2-cp4-ring`, `tp4-cp2-ulysses`, `tp8-cp1-ring` and the repeat `tp1-cp8-ring-repeat` (`--keep-tensors`): **all 6 runs and all 6 second-process verifies `exit=0`**; every verify `ok` True, `mode` `against_reference`, no `environment_mismatches`, all 8 canvases `first_drift` null and `ok`; every seal: all 640 per-rank flags true (8 ranks x 8 canvases x 10) and one `steps_sha256` per canvas over the 8 ranks, so 4,224 per-rank checks over the 6 runs, none false (B200: 4,224, none false). Repeat: second `against` entry `mode` `repeat`, `identical_artifact` true on every canvas, every `step_tensors` `match`. `tp8-cp1-ring`: every rank `tp_collective` `HierarchicalCollective` (`hierarchical_ipc_nccl_tree`, `groups` 2, `local_size` 4); `DeterministicCollective` on `tp2-cp4-ring` / `tp4-cp2-ulysses`, null on the CP-only grids. `collective_bytes` 405798912 (TP8), 268435456 (TP x CP), null (CP only), as on B200. Rank-0 strict transformer seconds (6 calls), `edit_example` / `t2i_example` / `t2i_square_2048`: CP8 ring 100.2 / 80.2 / 8.0, CP8 ulysses 111.4 / 87.8 / 7.1, TP2xCP4 96.9 / 77.0 / 7.2, TP4xCP2 113.3 / 89.4 / 7.3, TP8 130.2 / 104.4 / 10.9 (B200 one node: CP8 ring 74.1 / 57.5 / 5.0, TP8 105.7 / 82.6 / 6.4); 8–10 min per run; status after empty (`T13/f/b/`) |
| T13-d | #886 `h3_image_training_adapter`, `7c002a892` in `<W13d>` (built strict on an H100 of `<JOB_3>`, `ext.txt` `True h3-cuda-strict-v1 3.7.1`); node-b of the 8 h allocation, d1 on GPU 0 and d2 on GPU 1 at once, commands of `T13-d.md` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (T13-d only, as written there) | 0 / 0 (runs); pytest 1 | **d1** (`t2i_upscaled`): `run.log` `exit=0`, `ok True`; `summary.json` `ok`, `heads_released` true, `compute_capability` `[9, 0]`; `replay_ok` true; all 6 training steps `ok` and `forward_matches_rollout`, peak 67.9 GiB, 27.9 s per step (43.8 s the first); refusals, `bypass.ok`, `state.ok` / `artifact_equal`, `loop.ok` true. **pytest new 1 failed, 20 passed; suite 1 failed, 598 passed, 25 skipped** (B200: 21 passed; 599 passed, 25 skipped): the same CPU test both times, `test_a_batch_row_replays_alone[1]` (`test_h3_image_training.py:155`, `provider.replay(toy)` not bitwise when our start is the second row of a two-row batch; `position=0` passes). The test runs a CPU toy model (`_Toy`, device cpu), not the SM90 rows; host CPU AMD EPYC 9254. Kept as it is, not rerun. **d2** (`edit_two_refs`, 17,203 rows): `exit=0`, `ok True`; `replay_ok` true; training steps 0 and 5 `ok` and `forward_matches_rollout`, **peak 81.8 GiB** (B200 81.6), 423.6 / 421.8 s; `bypass.ok`, `state.ok` true; no out-of-memory. `dirty-after` empty for both (`T13/d/`) |
| T13 not green | `not-green-attempts/T13-*`, each with `REASON.txt` | — | **T13-c-sgl_fa3-missing-and-port-clash**: first T13-c run, both fixtures failed (`No module named 'sgl_fa3'` on SM90 in `MiniMaxH3TextEncodingStage`; edit strict also `EADDRINUSE` on SGLang's default `master_port` 30005, two processes on one node); **T13-c-sgl_fa3-0.1.0-wheel-torch-2.14.1**: the PyPI wheel, built for torch 2.14.1, undefined symbol on torch 2.13, removed again; **T13-c-sgl_fa3-build-attempt1-torch-not-found**: first source build, CMake did not find Torch; **T13-b-vo-venv-uv-0.10.8**: uv 0.10.8 could not resolve `torchcodec==0.17.0+cu130` (rebuilt without uv) |

## Findings

**T1 b (not green).** The 3 failures are:
- `test_h3_image_packed_layout.py::test_consistent_permutation_preserves_the_transformer_output`
- `test_h3_image_packed_layout.py::test_partial_permutation_changes_the_transformer_output`
- `test_h3_image_trajectory.py::test_loop_matches_pinned_scheduler_and_timestep_plan`

All three fail with `TypeError: MiniMaxH3Scheduler.__init__() got an unexpected keyword argument 'shift_provided_sigmas'`.
- `<E1>` is not a Diffusers-free environment: its own layer has Diffusers 0.41.0, which ships an older `MiniMaxH3Scheduler`.
- So these tests are not skipped as in the B200 CI view; they run against the old scheduler and fail.
- T1 d fails at head only on these same 3 tests, since they do not exist at the base, for the same reason.
- The other failure, `tests/models/minimax_h3/test_h3_report_timing.py::test_the_reported_medians_come_from_the_stored_samples`, fails at both head and base.
- The files are under `T1/` and, unchanged, under `not-green-attempts/T1-b-and-d-e1-diffusers-0.41/`.

**T2 (exit 1).** The one hardware-independent digest that differs is `canvas.plans`.
- The probe hashes `resolve_canvas(...).artifact()["sha256"]` for each of the 46,117 plans.
- `artifact()` in `rl_engine/models/minimax_h3_image/canvas.py` puts `"pillow": _pillow_version()` into the hashed body whenever the plan needs a resize.
- So this digest depends on the Pillow version (13.0.0 here, 12.3.0 on B200), although the probe lists only `canvas.resize` as Pillow-dependent.
- No other hardware-independent digest differs. The one differing resize digest (`48x1000@1024`) is the expected Pillow difference.

**T3 digests.** 4 of 14 output digests differ from B200: `decode.uint8`, `decode.unit`, and the two reference `sha256`. The other 10 match: the latent and parameter stats, the LUT, the tiling plans and the generator draws. Latency is 1.3–1.4x B200's.

**T5.**
- `rows_sha256` of the CUDA-generator arms equals B200 for `edit1`–`edit3` but not for `hires2` (reported only, as the README allows).
- Within H100, `cuda-cuda_generator` and `cuda_kernel-cuda_generator` are equal for all four fixtures.
- In c, `rows_sha256` differs from B200 in all 4 arms. This is reported only: it depends on the GPU's VAE convolutions.

## Notes on the harness (not on the results)
- `T1/rc.txt`: the `build …` and `d …` lines record `rc=$?` after a `$(basename …)` substitution in the same `echo`, so they show the substitution's status 0, not the command's. The exit codes in this table come from the logs: all builds completed, and both `tests/models` runs had failures, so pytest's exit code was 1.
- `T3/c-file-v.txt` and `T4/c-file-v.txt` say `inside`, but `<W3>`/`<W4>` are not built: `import rl_engine._C` raised `ModuleNotFoundError`, and the `inside` refers to the last printed line, `rl_engine/__init__.py` in the checkout. No `_C` was used there; the image rows do not need it.
- T2 was run on node-b while T1 was still running on node-a. The node-a script, which had T2 queued after T1, was cancelled right after `T1 end`, during T2's setup and before the probe started. Its partial files (nvidia-smi, commit, env, host) are in `not-green-attempts/T2-node-a-cancelled-before-probe/`.

**T6 (full chain on the released weights).**
- Everything the README expects holds: the exit code, the gates, the 26 tests, `first_drift` null at every stage, and the digests of the two arms agree stage by stage on the same GPU.
- Peak memory is within 0.2 GiB of B200's on every fixture. `edit_example` peaks at 67.3 GiB, 0.1 GiB above the README's "at most 67.2 GiB" (B200 measured 67.2); it fits on the 80 GB card.
- Time: the whole runner took about 10 minutes (B200: 8 minutes). Per fixture, the RL-Kernel chain takes 1.5–1.7x B200's time (4.6–23.0 s vs 3.0–14.6 s), and the Diffusers arm takes 1.5–1.7x B200's (6.4–29.8 s vs 4.2–18.5 s).
- `final_latent_sha256` and `output_sha256` differ from B200's for all four fixtures, as the README expects for BF16 matmuls (the comparison is made elsewhere).
- Setup: `accelerate==1.16.0` installed into `<V>` only (`<E1>` still sees 1.15.0); `transformer_diffusers/`, `examples/` and `assets/showcase/photo.jpg` were added to `<IMG>` (28 files, `T6/setup/files-added.txt`).
- Hosts: T6 ran on node-c, GPU 0, which showed 0 MiB and no other job at the start.
- The first launch of T6 on node-a was stopped within a minute of starting, because another job of the same allocation had just started on that node and the GPU was no longer guaranteed idle. Its partial records are in `not-green-attempts/T6-aborted-on-node-a/`; it produced no result.
- The 8 PNG files are not committed, as the README asks.
| T7 | mix, $GPU not 0; mem 95G/8CPU; other busy in env | evidence exit=0; data logged |
| T8 | mix node-a, $GPU not hardcoded 0; 95G/8CPU; run-t2i exit=0; run-edit ValueError ffn_down row count; run-b exit=2 | partial |
| T9-t2i | mix; ext True h3-cuda-strict-v1; run-a/b exit=0; pytest-suite 530 passed 1 failed | ok |
| T9-edit | job time limit 12:00; run-a started 17:14 terminated before complete | not-green |
