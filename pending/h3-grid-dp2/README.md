# H3 grid data-parallel replicas (RFC #420 `cuda_perf_closeout`, TP4 x DP2): B200 evidence (2026-12-04 to 2026-12-05)

Code: RL-Kernel `feat/h3-grid-dp2` on #934's head `32a0c7a76`: `7fc56b192` (`make_grid(dp=...)`, `H3GridActor`
deferred passes + `exchange`, G5 `--dp`), `ce220c9e7` (G5 `--inject` names a global rank), `43cb1f84f` (the
inject-target tests set that rank), `1d27ead82` (docs). The G5 and G6 runs checked out `ce220c9e7`; the two later
commits change tests and docs only. verl-omni fork: `rl-kernel/h3-dp2` @ `9fd2b47` (engine `dp` option) on `b20eaef`; the G6 run checked out
`efd087e` / `26586f7`, the same trees before one earlier commit's message was reworded (`git rev-parse <c>^{tree}`
equal for all three). The probes ran #934's head `32a0c7a76` without DP code (two independent grids). Paths are placeholders
(`<E>` the torch 2.14 + vLLM 0.33 environment, `<TREE>` the RL-Kernel checkout under test, `<FORK>` the verl-omni
fork, `<CKPT>` the H3 checkpoint and provider, `<DATA>` / `<HOME>` / `<USER>` the user's data directory, home and
name, `<TMP>` the job's scratch directory, `<JOB>` a job id). Process ids (`pid=...`) are left as logged. One
8 x B200 node per job.

| Folder | What |
|---|---|
| `b200/dp-probe-alone/` | `h3_grid_profile.py` at the recipe size (FA4, Ulysses, `lora_gemm="fast"`, refiner LoRA): the actor's train and forward pass on TP4 x CP2 (8 GPUs, `tp4_cp2/`) and on TP4 x CP1 (4 GPUs, `tp4_cp1/`). `summary.txt` also lists that job's first attempt at the pair (`dp_a`, `dp_b`, exit 143: the job script gave both the same port), not uploaded; the pair was rerun in `dp-probe-pair/` |
| `b200/dp-probe-pair/` | the same TP4 x CP1 row twice at once on the two halves of the node (`dp_a/`, `dp_b/`): what two independent replicas cost when they share a node |
| `b200/g5-dp2/` | `h3_grid_train_step.py --tp 4 --cp 1 --dp 2 --sp --provider-boundaries --refiner-lora --repeat --passes 3 --optimizer-steps 2 --attention fa4 --cp-mode ulysses`: `dp2_928` (`--size 928`), `dp2_928_fast` (`--lora-gemm fast`), `dp2_recipe_fast` (`--size recipe --lora-gemm fast`) and the control `inject_dp2_928` (`--inject 17.attn.to_v.A:5 --max-norm 1e9`); each row's `report.json` (per rank: grid vs its one-GPU run, the repeat, the export) and `run.log`; `pytest-actor.log` = `tests/models/minimax_h3/test_h3_grid_actor.py` with the job's build (4 failures = the inject-target tests before `43cb1f84f`) |
| `b200/g6-cp2-vs-dp2/` | G6 R/R (`final_distributed_h3_run` workload, 8 steps, FA4 + Ulysses, `lora_gemm="fast"`) on one node, one arm after the other: `base/` actor TP4 x CP2, `dp2/` actor TP4 x DP2 (`rl_kernel_h3.cp=1`, `rl_kernel_h3.dp=2`); per arm one metrics line per step (`gate-lines.txt`), `smi.csv`, `overrides.txt` (the launcher's Hydra overrides); `summary.txt` has the peak MiB per GPU. `b200/g6-steps.txt` = `tools/g6_steps.py` over both arms |
| `b200/tests/` | the grid test files (`tests/models/minimax_h3/test_h3_*.py` of the grid: FA4 attention, grid actor, LoRA GEMM fast, omni model, parallel, parallel LoRA, parallel model, pipeline, ring attention, strict scheduler) with `pytest -v -rfEs`, `head/` = `1d27ead82`, `base/` = #934's head `32a0c7a76`, each built in its job; three parts per side, one job each (short QoS, 25-min pytest limit): `a/` every file but the pipeline (stopped at the limit inside `test_h3_ring_attention.py` on both sides, exit 124), `b/` `test_h3_pipeline.py`, `c/` `test_h3_ring_attention.py` and `test_h3_strict_scheduler.py`. `diff.txt` = `tools/diff_dp2_suite.py head base`: head 520 passed, base 513 passed, the 7 only on head are `TestDataParallel`, no outcome differs |
| `tools/` | `g6_steps.py` (as in `pending/h3-grid-gemm-fast/tools/`), `diff_dp2_suite.py` (the suite's three parts, ring attention from part c) |
