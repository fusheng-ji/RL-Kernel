# RFC #872 task 17 on H100: native AReaL baseline (B0) under the task 16 protocol

This package runs the reference arm of the RFC #872 training-outcome experiments as the
training-quality protocol (`configs/integrations/orchestrators/areal/protocol_v0.yaml`, task 16)
defines it: native AReaL with fused kernels (B0) on DAPO-Math-17k, Qwen3-8B-Base, the 300-update
asynchronous `pilot_a` run, and the 150-update `full_sync_control` run, with MATH500 (primary),
AIME 2024 and GSM8K evaluated offline every 10 updates. Every number in the report is computed
from the run artefacts by the outcome package; nothing is copied by hand.

Everything here is measurement. Nothing in this directory changes RL-Kernel kernels or runtime code.

## Branches

| branch | content |
|---|---|
| `handoff/h100-rfc872-t17-baseline-20261201` (this one) | `75d229a58` (the joint re-run's runbook branch: RL-Kernel round-1 code + prototype launcher) + the task 16 protocol (`protocol_v0.yaml`, `experiments/protocol.py`) + the task 17 outcome package (`experiments/outcome/`) + this directory; all added files |
| `handoff/h100-rfc872-t17-baseline-results-20261201` | expected back: the redacted results (step 5), fast-forward on this branch |

`t17_build.sh` refuses a tree whose kernels/runtime differ from the round-1 code base `9e06492bc`,
so B0 runs the same RL-Kernel code as the joint re-run's fused-native runs (S2, Y3).

## What runs

| stage | run id | what | pass |
|---|---|---|---|
| S0 | `S0-smoke-B0` | B0, 3 updates, 16 prompts x 4 samples, 1024 tokens, a checkpoint after every update; then eval of base + 3 checkpoints with the smoke protocol (1 sample, 1024 tokens), capture, report | run TRUSTED, 12 eval files, `reports/smoke/REPORT.md` |
| C0 | `C0-calibration-B0-s1` | the protocol's calibration: B0, full settings, `budget_rules.calibration.steps` (20) updates, no checkpoints | TRUSTED; projected pilot_a time <= `max_projected_hours` (16 h), else the queue stops |
| PA | `pilot_a-B0-s1` | **the baseline**: protocol phase `pilot_a`, B0, seed 1, 300 async updates, checkpoint every 10 | starts only if the projection + 105 min fit; TRUSTED |
| EA | | eval of PA: base + 30 checkpoints, 8 GPUs | 93 files (3 benchmarks x 31) |
| SC | `full_sync_control-B0-s1` | protocol phase `full_sync_control`, B0, seed 1, 150 sync updates (offpolicyness 0) | skipped (logged) if it does not fit |
| ES | | eval of SC (base results copied from PA) | 48 files |
| R | | `reports/baseline/`: REPORT.md, report.json, per_eval.csv, per_step.csv, figures/ | written |

**Settings.** All training keys come from the protocol through `arm_overrides(protocol, "B0",
phase, 1)`: 32 prompts x 8 samples, 8192 new tokens, prompts <= 1024 tokens, Adam lr 1e-6, weight
decay 0.1, betas 0.9/0.98, warm-up 10, 4 PPO minibatches, clip 0.2/0.28, overlong penalty over the
last 1024 tokens, no KL, B0 without the decoupled loss, `max_head_offpolicyness` 1 (0 in the sync
control). The run's `config.yaml` is checked by AReaL's own parser before launch. Layout and engines
(`configs/integrations/orchestrators/areal/baseline_v0.yaml`): Megatron TP4 on node-a, vLLM TP4 on
node-b, Megatron `apply_rope_fusion=True` (checked on all 4 actor ranks at the first step, else
the run stops), vLLM CUDA graphs FULL_DECODE_ONLY up to 128, no torch.compile, as in the joint
re-run. Training entry point: the outcome package's `train_dapo.py` (AReaL `RLVRWorkflow`,
plain-text DAPO answer-line prompts followed by the protocol's `prompt_suffix` (a blank line), no
chat template, reward +1/-1 from the pinned training grader `dapo_answer_line_v1`).

**Held-out evaluation** (`eval_heldout.py`): offline after each run, one native vLLM engine per GPU
(`VLLM_PLUGINS=""`), the protocol's sampling (temperature 1.0, top_p 0.7, 8192 tokens, seed 0):
MATH500 avg@4, AIME 2024 avg@32, GSM8K avg@1 (smoke), scored by the protocol's held-out grader
`dapo_answer_line_math_verify_v1` (the same answer-line extraction; correct if the strict rule
matches or math-verify 0.8.0 finds it equivalent); the strict score is reported alongside. The
bundle must have `math-verify==0.8.0` (AReaL pins it); `t17_prepare.sh` and every evaluation
check it and stop otherwise. Checkpoints are
deleted once evaluated, except every 50th update and the last (`budget_rules.checkpoint_keep_every_steps`).

## Allocation and time

One 2 x 4 H100 allocation, `--exclusive`, held by this account only (as for the joint re-run).

| stage | estimate | basis |
|---|---:|---|
| build | 2–15 min | joint re-run (139 s with ninja) |
| S0 | 30 min | start-up ~7 min, 3 short updates + 3 saves, eval of 4 models x 1849 short prompts |
| C0 | 30–60 min | start-up + 20 updates at full length |
| PA | **6–12 h** | 256 responses x up to 8192 tokens per update; Qwen3-8B-Base starts with short answers; C0 replaces this guess with a measurement, and the protocol caps the projection at 16 h |
| EA | ~1–2 h | 31 models x (2000 MATH500 + 960 AIME + 1319 GSM8K generations) over 8 GPUs |
| SC + ES | ~4–7 h | 150 sync updates (~1.5x the async step) + 16 models |

**Ask for 24 h.** The queue checks the remaining time before every stage. If C0's projection
exceeds the protocol's 16 h, it stops (exit 3): the protocol owner then applies the protocol's
fallback (6144 tokens) as a new protocol version. The queue never shortens a run on its own.

**Disk:** up to ~0.6 TB under `$T17_OUT` (31 checkpoints of ~16 GB before EA deletes all but 7).

## Step 0: prepare (login node, no GPU)

1. Check out the tree on the shared filesystem (fresh clone, not a `pip install -e` tree):
   ```bash
   git clone -b handoff/h100-rfc872-t17-baseline-20261201 https://github.com/fusheng-ji/RL-Kernel.git "$T17_OUT/trees/rlk-t17"
   ```
   Run the scripts from `$T17_OUT/trees/rlk-t17/h100-handoff/rfc872-t17-baseline-20261201/`.
2. Set, and keep for the whole package:
   - `AREAL_BUNDLE`: the bundle of the joint re-run (same `activate.sh`, `AReaL/`);
   - `T17_BUNDLE_SCRIPTS`: its directory with `start_ray.sh` and `cluster_env.sh` (the re-run's `RR_BUNDLE_SCRIPTS`);
   - `T17_OUT`: a new output root on the shared filesystem;
   - `T17_MODEL`: a local **Qwen3-8B-Base** checkpoint (`Qwen/Qwen3-8B-Base`, the protocol's
     `model.name`). This is not the Qwen3-8B the joint re-run used; download it if the cluster
     has none. Use the post-trained Qwen3-8B only if the owner session says the protocol changed
     (protocol open question Q1).
   - Optional: `T17_AREAL_ROOT` (default `$AREAL_BUNDLE/AReaL`), `T17_PROTOCOL` (default: the
     tree's `protocol_v0.yaml`), `T17_START_RAY` (as the re-run's `RR_START_RAY`).
3. The bundle PYTHONPATH check of the joint re-run (its README, step 0.3) applies unchanged.
4. Data: `t17_prepare.sh` downloads four public sources from Hugging Face (DAPO-Math-17k,
   MATH-500, Maxwell-Jia/AIME_2024, openai/gsm8k test). Without internet on the login node,
   place them in `$T17_DATA/raw/` as `dapo-math-17k.parquet`, `math500.jsonl`,
   `aime_2024.parquet`, `gsm8k_test.parquet`. The converted files must match
   `expected_data.json` (17,788 training prompts after deduplication and decontamination,
   129 removed; MATH500 500, AIME 2024 30, GSM8K 1319); the script stops if they differ.

## Step 1: build (in the allocation)

```bash
bash t17_build.sh <JOB>
```

`$T17_OUT/build/build-check.txt` must end with `BUILD OK` and show `t17 <head>`, the `_C` hash and
"prototype launcher + outcome package import OK".

## Step 2: protocol, data and pins (login node)

```bash
bash t17_prepare.sh
```

Prints the protocol validation (`OK rlkernel.areal.training_protocol.v0 …`), `data checksums: OK`,
the model check, `graders: OK`, `smoke protocol written`, and the pinned revisions (AReaL commit, RL-Kernel commit
and tree id, model config hash, vLLM / torch / Megatron-Core / TE versions) in `$T17_OUT/pins.json`.
Every run refuses to start if its revisions differ from these pins.

## Step 3: run

```bash
bash t17_queue.sh <JOB>                 # S0 C0 PA EA SC ES R
bash t17_queue.sh <JOB> EA SC ES R      # resume after a stop; TRUSTED runs and finished eval files are skipped
```

- Start it from a plain login shell, in tmux; no `SLURM_*` step variables in the launching shell.
- One run at a time; the job must have no other steps when a run starts. Every step is named `t17_*`
  and a run cancels only its own steps. No `ray stop`, no `pkill`.
- Tell the coordinator when the queue starts, and when it ends or stops (with the last lines of
  `$T17_OUT/t17.log`).

Each training run (`t17_run.sh`): fresh Ray (head node-a, worker node-b, t17 tree first on PYTHONPATH),
probe (8 GPUs, t17 tree with `_C` on both nodes), driver (`run_arm`: protocol overrides, config validated
by AReaL's parser, revisions checked against the pins), snapshots until the second stats row, early
stop if fused RoPE is not on all 4 actor ranks, a per-run time limit, then capture and
`t17_check.py` (`check.json`).

## Step 4: what to look at

| file | expected |
|---|---|
| `runs/*/check.json` | `"verdict": "TRUSTED"` for S0, C0, PA (and SC if run) |
| `runs/pilot_a-B0-s1/run_record.json` | `status completed`, `steps_completed 300`, `realized_staleness` filled |
| `runs/pilot_a-B0-s1/eval/{math500,aime2024,gsm8k}/step_*.json` | 31 each (0, 10, …, 300) |
| `runs/*/fusion-early.txt` | `fused_thd=4 te_thd_check=4 other_path=0` |
| `reports/baseline/REPORT.md` | groups `pilot_a (async)` and `full_sync_control (sync)`; the MATH500 / AIME targets from B0's gain (or "uninformative" if B0 gains less than `min_b0_gain`) |

A run that stops early is still captured (`status timeout` or `incomplete`); keep it, do not delete it.
Move a run that is not TRUSTED to `not-green/<id>/` with a one-line `REASON.txt` before rerunning it.

## Step 5: results back (redacted)

```bash
python3 t17_collect.py --out "$T17_OUT/results" --hosts <node-a host>,<node-b host> --job <JOB>
```

It copies the artefacts the report is built from (stats, evals, run records, checks, configs,
revisions, pins, snapshots, log tails, fusion lines, reports and figures) and replaces the output
root, tree, bundle and model paths, `$HOME` and any `/home/<name>`, the user name, the job id, the two
host names (to node-a, node-b), IPv4 addresses and Ray session directories by placeholders. It never
copies checkpoints, rollout dumps or name_resolve. It must end with `REDACTION OK`; then apply the
coordinator's usual redaction review (cluster, partition and node names in free text) and commit
`$T17_OUT/results/` as `h100-handoff/rfc872-t17-baseline-20261201-results/` on
`handoff/h100-rfc872-t17-baseline-results-20261201` (fast-forward on this branch).

## Traps carried over from the joint re-run

- Give every srun step the job's full CPUs (`-c NumCPUs/NumNodes`); start from a plain login shell.
- Fresh Ray per run; unset `CUDA_HOME` (the bundle's `cluster_env.sh` picks its CUDA).
- AReaL's rpc workers put AReaL paths first on PYTHONPATH; the gate is where `rl_engine` resolves
  (probe and `driver-import.txt`), not the PYTHONPATH head.
- AReaL can exit 0 after a failed run: the verdict uses `run_record.json` status and step count.
- Snapshots and probes write role labels (node-a/node-b), never host names or host hashes.
- vLLM in the evaluation uses a short node-local `TMPDIR` (`/tmp/t17e-<job>-<gpu>`).
