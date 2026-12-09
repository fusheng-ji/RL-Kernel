# RFC #872 task 18 on H100: pilot a, arm B1 (RL-Kernel strict) against task 17's B0

Pilot a of the training-quality protocol (`configs/integrations/orchestrators/areal/protocol_v0.yaml`,
task 16, phase `pilot_a`) compares **B0** (native AReaL, fused kernels) with **B1** (RL-Kernel strict,
groups G1–G5 on training and rollout): Qwen3-8B-Base, DAPO-Math-17k, async, seed 1, 300 updates,
MATH500 (primary), AIME 2024 and GSM8K evaluated offline every 10 updates. Task 17's package
(`h100-handoff/rfc872-t17-baseline-20261201/`, in this tree too) runs B0. This package runs **only B1**,
on task 17's bundle, data, model, pins and RL-Kernel kernels, checks it against task 17's B0 run
before and after it, and writes the pilot-a report from both. Every number in the report is computed
from the run artefacts by the outcome package; nothing is copied by hand.

Everything here is measurement. Nothing in this directory changes RL-Kernel kernels or runtime code.

## Branches

| branch | content |
|---|---|
| `handoff/h100-rfc872-t17-baseline-20261201` | task 17: the B0 package (must have run first, see "Order") |
| `handoff/h100-rfc872-t18-pilot-a-20261203` (this one) | task 17's branch + the task 18 commit (`experiments/outcome/`: `matching.py`, `consistency_gate.py`, `pilot_a.py`, `pilot_a_report.py`, tests; added files only) + this directory |
| `handoff/h100-rfc872-t18-pilot-a-results-20261203` | expected back: the redacted results (step 5), fast-forward on this branch |

**Same code as B0.** `t18_build.sh` refuses a tree that is not task 17's tree plus added files, or whose
kernels/runtime differ from the round-1 code `9e06492bc`; it does not compile, it copies task 17's built
`rl_engine/_C*.so` byte for byte. `t18_prepare.sh` refuses pins that differ from task 17's anywhere
except the RL-Kernel tree identity (`rl_kernel.git.*`, `rl_kernel.tree_id`): same AReaL commit, vLLM /
torch / Megatron-Core / TE versions, model config hashes and `_C` hash.

## Order

1. Task 17's package through `t17_prepare.sh` (bundle, data, pins, smoke protocol) and at least
   `S0` (smoke) and `C0`, `PA`, `EA` (B0 pilot a and its evaluation). `SC`/`ES` (sync control) are not
   needed here.
2. This package: `t18_build.sh`, `t18_prepare.sh`, `t18_queue.sh` (`S1 PB EB R`).

The two packages can share one allocation (task 17's queue, then this one) or use two; nothing here
touches task 17's outputs except reading them.

## What runs

| stage | run id | what | pass |
|---|---|---|---|
| S1 | `S1-smoke-B1` | B1 with task 17's S0 settings (3 updates, 16 prompts x 4 samples, 1024 tokens, a checkpoint after every update), matched against `S0-smoke-B0`; eval of 3 checkpoints with the smoke protocol (base results copied from S0), smoke report | TRUSTED, 12 eval files, `reports/smoke/PILOT_A.md` |
| PB | `pilot_a-B1-s1` | **the strict arm**: protocol phase `pilot_a`, B1, seed 1, 300 async updates, checkpoint every 10, matched against `pilot_a-B0-s1` | starts only if B0's PA is TRUSTED and the projection + 105 min fit; TRUSTED |
| EB | | eval of PB: 30 checkpoints on 8 GPUs (updates-0 results copied from B0's EA: same base model, same evaluation code) | 93 files (3 benchmarks x 31) |
| R | | `reports/pilot_a/`: `PILOT_A.md`, `pilot_a.json`, `pilot_a_curves.csv`, `REPORT.md`, `report.json`, `per_eval.csv`, `per_step.csv`, `figures/` | written |

**Every B1 run is launched by `pilot_a.py`** (through `t18_driver.sh`):

1. *Preflight*: `run_arm --dry-run` writes B1's resolved run spec, AReaL config (checked by AReaL's
   parser) and revisions to `runs/<id>/preflight/`; `matching.py` compares them with the B0 run key by
   key and stops the launch (exit 2) unless they are equal on every protocol control (checkpoint, data
   order and split, reward and grader, algorithm and hyperparameters, rollout and eval sampling,
   optimizer, effective batch, staleness setting, hardware and layout, software revisions, CUDA graph
   mode, protocol) except the arm-only keys: the arm, and the per-arm worker environment and command
   (B1's `RL_KERNEL_*` strict route, `VLLM_PLUGINS=rl_kernel`, cuBLAS/NCCL settings; B0's fused-RoPE
   flag and observe mode). The data manifest checksums and the code fingerprints (protocol, graders,
   data preparation, launch, kernels and runtime) of both trees are part of the comparison.
2. `run_arm` exactly as task 17 runs B0, with the t18 pins.
3. After the run: `consistency.json` (the strict gate below) and `matching.json` (the launched config
   against B0 again).

**Strict gate** (`consistency_gate.py`, from the actor's `compute_logp/consistency/*` counts): every
update measured, at least one same-version token, zero same-version mismatching tokens, zero in
mixed-version sequences, zero non-finite differences, zero same-version max |Δlogp|, no RL-Kernel
readback fallback. `t18_run.sh` runs it on the updates so far every minute and **stops the run at the
first failure** (`STOP.txt`), so no hours are spent on a broken strict route. Round 1 passed it in sync
and async (0 of 528,199 same-version tokens differed in the async run); fused native fails it at the
first update (> 60 % of same-version tokens differ), which is what B0's `consistency.json` reports
(observe mode, no gate).

**Settings.** As task 17's B0 (its README, "Settings"), from the same protocol through
`arm_overrides(protocol, "B1", "pilot_a", 1)`: B1's protocol overrides equal B0's (no decoupled loss,
no rejection sampling). Layout and engines from `baseline_v0.yaml`: Megatron TP4 on node-a, vLLM TP4 on
node-b, vLLM CUDA graphs FULL_DECODE_ONLY up to 128, no torch.compile. B1's numerics: the round-1
prototype's `rlkernel` arm (`launch.arm_environment`): strict attention, FFN and logp (`R/R`), CUDA RoPE,
deterministic GEMM `cublaslt_nosplitk`, deterministic TP collectives, the vLLM `rl_kernel` plugin, FA4
(`FLASH_ATTN`), V1 model runner. Task 22's strict-path speed-ups (RL-Align/RL-Kernel#907) are **not** in
this tree: pilot a uses the same round-1 kernels as B0, and the speed-ups are re-timed later.

**Launcher.** B1 starts through the round-1 prototype launcher (`rl_engine/integrations/orchestrators/
areal/launch.py`, as task 17's B0), not the task 4 adapter, which has not merged yet. The coordinator
agreed on #872 (2026-12-03), on three conditions this package enforces: layout and versions the same
as B0 (the matched check), the launcher recorded (`arm.json` `launcher`, compared with B0's by the
matched check and listed in `PILOT_A.md`), and the zero same-version mismatch gate for strict.

## Allocation and time

One 2 x 4 H100 allocation, `--exclusive`, held by this account only (as for task 17).

| stage | estimate | basis |
|---|---:|---|
| build + prepare | 5–10 min | no compilation (`_C` copied) |
| S1 | 30–45 min | strict start-up ~8 min (round 1: 456 s incl. CUDA graph capture), 3 short updates + 3 saves, eval of 3 small checkpoints |
| PB | **~7 h, limit ~9 h** | B0's PA took 297 min; attempt 1 measured B1/B0 = 1.40 per update (updates 1–27), so ~420 min expected. The limit is B0's own `run_record.json` x `T18_PB_LIMIT_RATIO` (1.6, not the protocol's 1.27) +15 % = 545 min |
| EB | 1–2 h | 30 models x (2000 MATH500 + 960 AIME + 1319 GSM8K generations) over 8 GPUs |
| R | < 5 min | |

**Ask for 24 h** (about 9–12 h of use; start the queue only with ≥ 700 min left). The queue checks the remaining time before every stage. After
`T18_PROJECT_AT` (20) updates, `t18_run.sh` projects the whole run from B1's own steps and stops it if
the projection exceeds its limit, instead of letting it time out near the end. If PB does not fit
(B0's PA took near the protocol's 16 h cap, so B1 needs ~20 h), the queue stops before PB (exit 3):
ask the owner for a longer allocation or to run PB without S1. The queue never shortens a run on its own.

**Disk:** up to ~0.5 TB under `$T18_OUT` (30 checkpoints of ~16 GB before EB deletes all but 7).

## Step 0: prepare (login node, no GPU)

1. Check out the tree on the shared filesystem (fresh clone, not a `pip install -e` tree):
   ```bash
   git clone -b handoff/h100-rfc872-t18-pilot-a-20261203 https://github.com/fusheng-ji/RL-Kernel.git "$T18_OUT/trees/rlk-t18"
   ```
   Run the scripts from `$T18_OUT/trees/rlk-t18/h100-handoff/rfc872-t18-pilot-a-20261203/`.
2. Set task 17's variables **exactly as task 17 used them** (`AREAL_BUNDLE`, `T17_BUNDLE_SCRIPTS`,
   `T17_OUT`, `T17_MODEL`, and `T17_TREE`, `T17_AREAL_ROOT`, `T17_DATA` if task 17 set them), plus:
   - `T18_OUT`: a new output root on the shared filesystem (not `T17_OUT`);
   - optional: `T18_TREE` (default `$T18_OUT/trees/rlk-t18`), `T18_B0_RUNS` (default `$T17_OUT/runs`).
3. Task 17's tree (`$T17_TREE`) must still be clean and built (`$T17_OUT/build/build-check.txt` ends
   with `BUILD OK`).

## Step 1: build (in the allocation)

```bash
bash t18_build.sh <JOB>
```

`$T18_OUT/build/build-check.txt` must end with `BUILD OK` and show `t18 tree: <head> = t17 <head> + N
added files (kernels/runtime = round-1 code 9e06492bc)`, `_C: copied from the t17 tree, sha256 …` with
the same hash as task 17's build check, and "prototype launcher + pilot_a import OK".

## Step 2: protocol, data and pins (login node)

```bash
bash t18_prepare.sh
```

Prints the protocol validation (`OK rlkernel.areal.training_protocol.v0 …`), `data checksums (task 17
data): OK`, `graders: OK`, and

```
pins vs t17: allowed differences ['rl_kernel.git.commit', 'rl_kernel.git.describe', 'rl_kernel.git.tree', 'rl_kernel.tree_id']
pins vs t17: OK (same AReaL, engines, model, _C)
```

(also in `$T18_OUT/pins-vs-t17.txt`). Every B1 run refuses to start if its revisions differ from
`$T18_OUT/pins.json`.

## Step 3: run

```bash
bash t18_queue.sh <JOB>                 # S1 PB EB R
bash t18_queue.sh <JOB> EB R            # resume after a stop; TRUSTED runs and finished eval files are skipped
```

- Start it from a plain login shell, in tmux; no `SLURM_*` step variables in the launching shell.
- One run at a time; the job must have no other steps when a run starts. Every step is named `t18_*`
  and a run cancels only its own steps (never `t17_*`). No `ray stop`, no `pkill`.
- PB needs task 17's `pilot_a-B0-s1` TRUSTED. Only on the owner's word, `T18_ALLOW_PLAN_REFERENCE=1`
  runs PB against B0's plan instead (the report then repeats the matched check once B0 exists).
- Tell the coordinator when the queue starts, and when it ends or stops (with the last lines of
  `$T18_OUT/t18.log`).

## Step 4: what to look at

| file | expected |
|---|---|
| `runs/*/check.json` | `"verdict": "TRUSTED"` for S1 and PB |
| `runs/*/matching-preflight.json`, `runs/*/matching.json` | `"matched": true`; `allowed_revision_differences` only the four `rl_kernel` tree-identity keys |
| `runs/*/consistency.json` | `"verdict": "PASS"`, `same_version_mismatch` 0, `same_version_tokens` > 0 |
| `runs/pilot_a-B1-s1/run_record.json` | `status completed`, `steps_completed 300`, `realized_staleness` filled |
| `runs/pilot_a-B1-s1/eval/{math500,aime2024,gsm8k}/step_*.json` | 31 each (0, 10, …, 300) |
| `runs/pilot_a-B1-s1/projection.txt` | the projection after 20 updates, under the limit |
| `reports/pilot_a/PILOT_A.md` | no "Problems" block; time to target (or censored) for B0 and B1, step-time breakdown, realized staleness (confound flag none), same-version consistency (B0 observed, B1 PASS), matched controls, the partial decision row |

A run that stops early is still captured (`status timeout` or `incomplete`) with its `STOP.txt`; keep
it, do not delete it. Move a run that is not TRUSTED to `not-green/<id>/` with a one-line
`REASON.txt` before rerunning it. A strict-gate stop is a finding: report it to the owner with
`runs/<id>/consistency-early.json` before any rerun.

## Step 5: results back (redacted)

```bash
python3 t18_collect.py --out "$T18_OUT/results" --hosts <node-a host>,<node-b host> --job <JOB>
```

It applies task 17's redaction (`t17_collect.py`: output roots, trees, bundle, model and home paths, the
user name and UID, the job id, the two host names to node-a/node-b, IPv4 addresses, Ray session
directories), plus the t18 output root and tree, and a catch-all that replaces any other path on the
shared filesystems those roots live on by `<FS>/...`. It copies the artefacts the report is built from
(stats, evals, run records, checks, consistency and matching files, configs, revisions, pins, the pins
comparison, snapshots, log tails) and the reports and figures; never checkpoints, rollout dumps or
name_resolve, and not task 17's runs (task 17 returns those). It must end with `REDACTION OK`; then
apply the coordinator's usual redaction review (cluster, partition and node names in free text) and
commit `$T18_OUT/results/` as `h100-handoff/rfc872-t18-pilot-a-20261203-results/` on
`handoff/h100-rfc872-t18-pilot-a-results-20261203` (fast-forward on this branch).

## Another seed (seed 2 or 3)

The protocol's `no_gain` outcome is followed by a small multi-seed check (seeds 2, 3). Each seed is a
paired B0 + B1 run on the same tree, pins, data and model as seed 1. Only the seed and the output root
change. One 2 × 4 allocation per seed: about 16 h (B0 ~300 min + ~95 min evaluation, B1 ~420 min +
~125 min evaluation, ~20 min setup). Ask for at least 20 h; the limits are B0 446 min and B1 = B0's
own record × 1.6 + 15 %.

```bash
# task 17 variables exactly as before (T17_OUT = task 17's root: model, data, pins, pilot_a-B0-s1)
export T18_SEED=2
export T18_OUT=<new root, e.g. .../t18-seed2>            # fresh; not seed 1's T18_OUT
export T18_B0_OUT=$T18_OUT/b0                            # B0 of this seed (task 17 scripts and tree)
export T18_B0_RUNS=$T18_B0_OUT/runs                      # B1 is matched against this B0
git clone -b handoff/h100-rfc872-t18-pilot-a-20261203 https://github.com/fusheng-ji/RL-Kernel.git "$T18_OUT/trees/rlk-t18"
bash t18_build.sh <JOB> && bash t18_prepare.sh             # as steps 1-2: _C copied from task 17, pins vs t17
setsid nohup bash -c 'bash t18_b0.sh <JOB> PA && bash t18_queue.sh <JOB> PB && bash t18_b0.sh <JOB> EA && bash t18_queue.sh <JOB> EB R' \
  >> "$T18_OUT/seed.log" 2>&1 < /dev/null &   # both trainings first; PA EA, PB EB R if df < 1.2 TB
python3 t18_collect.py --out <results dir> --hosts HOST_A,HOST_B --job <JOB>   # also collects b0/
```

`t18_b0.sh` runs task 17's `t17_run.sh` / `t17_eval.sh` with `T17_OUT=$T18_B0_OUT`, task 17's pins
copied there and `T17_TREE` / `T17_DATA` kept, so `pilot_a-B0-s<seed>` is task 17's B0 with another
seed. S1 (seed 1's smoke) is not rerun. The per-seed report (`reports/pilot_a`) takes its targets from
that seed's B0; the protocol freezes the targets after pilot-a B0 (seed 1), so the multi-seed reading is
rebuilt offline with seed 1's targets.

**Protocol for seeds 2 and 3.** `protocol_v0.yaml` registers only seed 1 for `pilot_a` (the driver stops
with `seed 2 is not registered for phase pilot_a`). Both arms and the report of seeds 2 and 3 therefore
use `protocol_v0_pilot_a_seeds.yaml` (this directory): the tree's `protocol_v0.yaml` with
`phases.pilot_a.seeds` `[1]` → `[1, 2, 3]` and no other change (plus a `# t18-seeds:` header). Before
each stage `t18_b0.sh` / `t18_queue.sh` check exactly that against the running tree's
`protocol_v0.yaml` (exit 1 otherwise) and append both sha256 to `protocol-seeds.txt` (B0: `$T18_B0_OUT`,
B1: `$T18_OUT`; both collected). `T17_PROTOCOL` is ignored for seeds 2 and 3. The runs record the same
protocol label (`protocol_v0 …`) as seed 1, and the code fingerprint still hashes the tree's own
`protocol_v0.yaml`, so B0/B1 matching and the pins are unaffected.

**After a failed start, retry in a fresh `T18_OUT`** (e.g. `.../t18-seed2-a2`) and leave the failed root
as it is: the new tree has to be cloned anyway, and a fresh root costs only the ~20 min setup.

## Traps carried over from task 17 and the joint re-run

- Give every srun step the job's full CPUs (`-c NumCPUs/NumNodes`); start from a plain login shell.
- Fresh Ray per run; unset `CUDA_HOME` (the bundle's `cluster_env.sh` picks its CUDA).
- AReaL's rpc workers put AReaL paths first on PYTHONPATH; the gate is where `rl_engine` resolves
  (probe and `driver-import.txt`), not the PYTHONPATH head. The probe expects `t18 <head>` on both nodes.
- AReaL can exit 0 after a failed run: the verdict uses `run_record.json` status and step count.
- The FA4 CuTe cache (`FLASH_ATTENTION_CUTE_DSL_CACHE_DIR`, if the bundle sets it) is reused as in the
  joint re-run; the first strict start-up may compile kernels for a few extra minutes.
- Snapshots and probes write role labels (node-a/node-b), never host names or host hashes.
- vLLM in the evaluation uses a short node-local `TMPDIR` (`/tmp/t18e-<job>-<gpu>`).

## Not in this package

- B2 (relaxed preset `relaxed-dense-v0`): pilot b, task 19, after task 14's preset. The pilot decision
  table is filled only then; this report has B1's provisional row.
- The importance-ratio decomposition (task 13): the report's `ratio_deviation_numeric` /
  `ratio_deviation_policy_lag` stay "pending task 13"; same-version vs stale mismatch counts are
  reported meanwhile.
- Task 22's strict-path speed-ups (#907): a later re-time of B1, not pilot a.
