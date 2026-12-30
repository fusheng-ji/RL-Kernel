# RFC #872 task 20 on H100: the full comparison

**Everything is measured again on one tree.** This branch is `areal-dev` after RL-Align/RL-Kernel#1704
(main merged in twice since pilot a, `7fd0b52a8`) plus task 20's code (#1511). Those merges changed the C++ code,
the deterministic all-gather, the vLLM integration and the shared runtime, so pilot a's B0 and B1 are not reused as results: every arm and seed
below is a new run from this tree. Pilot a's records only give the frozen targets and the time limits.

**The tree also has `perf/areal-strict-fastpaths` (RL-Align/RL-Kernel#1665).** Pilot a's tree launched the training attention once per
pack and shared the RoPE tables between layers. `areal-dev` never got that work, so its strict arms would be
slower than the records behind the time limits. The branch brings it back and adds one RoPE launch for
Q and K. In rollout it also prepares the strict attention call once per forward instead of once per layer, and
runs the Q/K RMSNorm and RoPE of a layer in one kernel. On B200 the new paths give the old paths' bits. On
H100 they have not run: the build step compares the bits first and stops on any difference
(`build/fastpaths.txt`; the check line must say `32 passed`, with nothing skipped). In the rollout's run
record, `rope` must say `rlkernel.qk_norm_rope.fused_sm90.v1`; any other name means the fused kernel was not used.

If the vLLM log says the fused kernel "does not match F.rms_norm", the run is still valid, because the
separate strict operators take over, but it is slower. Report it.

**And the fix of RL-Align/RL-Kernel#1689.** vLLM pads a decode batch to the size of its CUDA graph. For the unused
slots the strict attention (B1, B2) read one page before the KV cache. On B200 that stops the engine; earlier
H100 runs did not stop, and vLLM ignores the output of these slots. They now read page 0. If B1 or B2 still
stops with an illegal memory access or a cuBLAS execution error, report it as a new problem.

**And the cached strict GEMM**, on in B1 and B2 (`RL_KERNEL_DET_GEMM_LT_CACHE=1`, set by the launcher; B2
only has it in the LM head). It is RL-Align/RL-Kernel#1070 plus a limit of 4,096 plans, so memory stays flat over a long
run. In the offline rollout test on H100 it took 11 % off strict's asynchronous workload with the same bits. It
has not run in AReaL training on H100: steps 1 and 2 below are its test. `build/gemm-cache.txt`
must say `32 passed`, with nothing skipped.

The arms are B1 and B2, next to B0 and B0+ (the owner's decision, 2026-12-29); `t20_env.sh` sets them.
The scripts refuse to start (exit 3) until the RL-Kernel commit is set.
Nothing here has run on H100. The build, prepare, queue, run,
evaluation and collect steps were rehearsed on a workstation with stand-ins for Slurm, Ray, training
and generation; the smoke stage is their first test with the real ones.

The comparison of the training protocol (`protocol_v0.yaml`, phases `full_async` and
`full_sync_control`): B0 (native), B0+ (native with the correction), B1 (strict) and B2 (relaxed),
seeds 1–3, async, 300 updates, every run paired with the B0 run of its seed. Then a sync control: B0, B1
and B2, seed 1, 150 updates. Every checkpoint is evaluated on MATH500, AIME 2024 and GSM8K.

Every arm runs through the AReaL adapter launcher with the `rl-kernel-pilot-b` checkout of AReaL. The
build, Ray start and import checks are those of the task 19 smoke package next to this one, unchanged.

## Order on this branch

| step | package | what it gives | allocation |
|---|---|---|---|
| 1 | `rfc872-t19-smoke-20261225` | B0, B1 and B2 start and train on this tree | 2 h |
| 2 | `rfc872-t19-retime-20261226` | B0's speed against pilot a's (do the time limits below hold?), and B1 without the cached GEMM | 3 h |
| 3 | this one | the comparison | 6 × 24 h |

There is no separate pilot b: B2's first 300 updates are seed 1 of this comparison, next to a B0 and a B1
of the same tree. When seed 1 is trained and evaluated, run stage `R` and report `comparison.json`;
go on with the queue unless the owner says otherwise.

Pilot a's result is `no_gain` on all three seeds and selects no arm, so the owner chose them on 2026-12-29:
B1 and B2. If step 2 says `RERUN`, B0 is not as fast as in pilot a: report it before step 3 starts.

## The gate

Set and `export` the first one; leave the others empty. `t20.sh` checks them at every step, and the plan is
written once: other values need a new `T20_OUT`.

| variable | value |
|---|---|
| `T20_TREE_COMMIT` | commit of the RL-Kernel tree all runs use. `T20_TREE` must be at it, without local changes |
| `T20_ARMS` and `T20_ARMS_REASON` | empty: `B1,B2`, the decision above. Other arms only on a new decision of the owner, with who decided it and where |
| `T20_PILOT_SUMMARY` | empty: pilot a's summary selects no arm |
| `T20_PRESET_SELECTION` | empty: `prepare` pins B2's preset from this tree and refuses any other than `relaxed-dense-v0`, sha256 `5d8f9dc8…` |
| `T20_ACCEPT_PROVISIONAL` | empty: only a pilot summary needs it |

The targets are frozen from pilot a's B0 seed 1 (MATH500 0.6635, AIME 0.1919).

## Allocation and time

2 × 4 H100, `--exclusive`, 24 h each. Limits come from measured runs: B0 from task 17, B1 from pilot a's
complete seed 1 (1.39 times B0's update time). B0+ (1.05) and B2 (1.40) are assumptions until measured.

| run | limit, min | expected, min | evaluation, min |
|---|---:|---:|---:|
| async B0, each seed | 397 | 305 | 91 |
| async B0+, each seed | 416 | 320 | 91 |
| async B1, each seed | 545 | 417 | 91 |
| async B2, each seed | 548 | 419 | 91 |
| sync B0 | 299 | 230 | 50 |
| sync B1 | 411 | 315 | 50 |
| sync B2 | 413 | 316 | 50 |

15 runs, 6 allocations, about 880 GPU-hours.

`plan-budget.txt` has the numbers of the actual plan. The queue starts a run only if its limit plus
15 minutes fits, else it stops with exit 3; the same command in the next allocation continues.

**Disk:** up to about 0.5 TB per run before its evaluation. A seed's runs are evaluated after all of them have
trained: keep 2 TB free.

## Step 0: checkouts and variables (login node)

Set task 17's values again: `AREAL_BUNDLE`, `T17_BUNDLE_SCRIPTS`, `T17_OUT`, `T17_MODEL`, and `T17_DATA`,
`T17_AREAL_ROOT` if they were set then. Add `T20_OUT` (a new directory on the shared file system),
the gate's variables, and

```bash
export T20_RATIO_RECORDS="B1=<pilot a>/runs/pilot_a-B1-s1/run_record.json"
mkdir -p "$T20_OUT/trees"
git clone -b handoff/h100-rfc872-t20-full-comparison-20261229 https://github.com/fusheng-ji/RL-Kernel.git "$T20_OUT/trees/rlk-t20"
git clone -b rl-kernel-pilot-b https://github.com/fusheng-ji/AReaL.git "$T20_OUT/trees/areal-pilot-b"
cd "$T20_OUT/trees/rlk-t20/h100-handoff/rfc872-t20-full-comparison-20261226"
```

`T17_OUT/runs/` must hold task 17's `pilot_a-B0-s1` and `full_sync_control-B0-s1`. Use a plain login shell
without `SLURM_*` step variables. If the smoke needed `T19S_START_RAY`, set it here too.

## Steps 1–3

```bash
bash t20.sh build <JOB>      # once for all allocations: build/build-check.txt ends with BUILD OK
bash t20.sh prepare <JOB>    # ends with PREPARE OK
setsid nohup bash t20.sh queue <JOB> >> "$T20_OUT/queue.out" 2>&1 < /dev/null &
```

`prepare` checks the gate, data, versions and model against pilot a's, pins the revisions, writes the
plan, and dry-runs every arm in both phases (`dry …: MATCHED`). If it prints `UNEXPECTED …`, the
environment changed since pilot a: report it, do not edit the expected files.

The queue has three stages. **S**, once: seed 1 of every async arm, 3 short updates each; all must end
`done`. **Q**: the runs and their evaluations. **R**: the matched checks over all runs.

## When the queue stops

The last lines of `$T20_OUT/t20.log` say why.

| exit | meaning | what to do |
|---|---|---|
| 0 | everything finished | collect |
| 3 | the next item does not fit, or something is not pinned | next allocation, same command |
| 4 | somebody has to look | see below |

| outcome of an attempt | what happens |
|---|---|
| `done` | evaluated |
| `failed` (crash, updates missing) | one rerun with the same seed; after a second failure the cell stays `exhausted`. Both are reported. A seed whose B0 failed twice stops with exit 4 before its other arms: they would have no pair |
| `cancelled` (stopped by hand) | a new attempt that does not use up the rerun |
| `timeout`, `gate_failed`, `not_matched`, `not_trusted` | exit 4 until the owner decides |
| ended before its first update | exit 4: fix the cause, start the queue again |

The owner's decision, always with a reason:

```bash
bash t20.sh owner status
bash t20.sh owner requeue --cell <cell> --reason "<who, date, why>" [--limit-min N]
bash t20.sh owner retain  --cell <cell> --reason "<who, date, why>"
```

For the smoke's cells, put `T20_ROOT="$T20_OUT/smoke"` in front. A cell still marked running without `t20_*`
steps in the job: `bash t20.sh owner finish --run-id <id>`.

- A failed zero-mismatch gate is a finding. Report `runs/<id>/consistency*.json` before any rerun.
- To stop a run: `echo "stopped: <reason>" > "$T20_OUT/runs/<id>/STOP.txt"`, then cancel its `t20_*` steps.
- Delete nothing, and change no code, setting or expected file to get a pass.
- The scripts cancel only their own steps (`t20_*`). No `ray stop`, no `pkill`.

## What to look at

| file | expected |
|---|---|
| `comparison.json` | every cell `done`, or `exhausted` / `retained` with a reason; `matched` true for every arm and seed |
| `runs/*/check.json` | `TRUSTED` for every `done` attempt |
| `runs/*/consistency.json` | B1: `PASS`. The others: observed counts |
| `runs/*/eval/*/step_*.json` | per benchmark 31 files for an async run, 16 for a sync run. The queue checks each (benchmark, update) by name; `comparison.json` lists missing and unexpected ones |
| `runs/*B2*/preset_evidence.json` | `as_preset` |

## Results back

```bash
bash t20.sh collect <JOB>[,<JOB>] <node-a>,<node-b>[,<node-a>,<node-b>]   # the hosts of each allocation in turn
```

It must end with `REDACTION OK`. After the usual second review, commit `$T20_OUT/results` as
`h100-handoff/rfc872-t20-full-comparison-20261226-results/` on a results branch on top of this one.
Failed and stopped attempts are included. The cost-to-quality report (task 21) is made from it.
