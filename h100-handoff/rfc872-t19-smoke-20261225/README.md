# RFC #872 task 19 on H100: smoke of the adapter launcher (B0, B1, B2)

Three short training runs, one after another, that show whether the new launcher works on GPUs before
any long run is booked. Nothing here has run on a GPU yet. The result is a yes or no per arm with its
evidence. It is not a performance or quality result.

| arm | what runs | must show |
|---|---|---|
| B0 | native AReaL with fused RoPE | three updates; fused RoPE confirmed on all four actor ranks |
| B1 | RL-Kernel strict, groups G1–G5 | as B0, plus: zero same-version mismatches before and after a weight update; every worker ran every group on RL-Kernel, no fallback |
| B2 | RL-Kernel relaxed: G1, G3, G4; G2 and G5 native | as B0, plus: every worker ran exactly those groups on RL-Kernel. Same-version mismatches are recorded, not judged |

Settings are those of pilot a's smoke (`S1`): Qwen3-8B-Base, DAPO-Math-17k, async, seed 1, 16 prompts ×
4 samples, 1024 new tokens, Megatron TP4 on node-a, vLLM TP4 on node-b. **Three updates, not two:**
in pilot a's smokes every token of update 2 was stale, so update 3 is the first one that compares
training with a rollout on synchronised weights. One checkpoint is saved after update 3; nothing is evaluated.

B2 runs the preset `relaxed-dense-v0` of this tree (RL-Align/RL-Kernel#1453), as the long run does.

This branch is `areal-dev` after RL-Align/RL-Kernel#1704 plus #1511, `perf/areal-strict-fastpaths` (#1665) and the bounded
GEMM cache (#1700). It replaces the packages of
`handoff/h100-rfc872-t19-smoke-20261225`, `…-t19-retime-20261226` and `…-t19-pilot-b-20261226`, which run
older code. The order of the steps is in `../rfc872-t20-full-comparison-20261226/README.md`.

## What differs from pilot a's packages

- **AReaL** is a git checkout of `rl-kernel-pilot-b` (pilot a's v2.1.1 plus three hook PRs), not the
  bundle's `AReaL/`. The bundle stays untouched. Every process must import `areal` from the checkout:
  the driver, a Ray worker on each node and the running processes are all checked.
- **`rl_engine._C` is compiled again** (the C++ code changed since pilot a), and `t19s_build.sh` writes
  the tree's egg-info: AReaL finds the RL-Kernel backend by entry point, and the bundle's older
  `rl_kernel` install does not have it.
- The launcher is the AReaL adapter (`--launcher adapter`) for all three arms.
- **The cached strict GEMM is on in B1 and B2.** `t19s_build.sh` compares its bits with `torch.mm` first
  (`build/gemm-cache.txt`), and `check.json` says per side whether every GEMM route line had `lt_cache=on`.

## Allocation and time

One 2 × 4 H100 allocation, `--exclusive`, for **2 hours**. Build and prepare: 10–15 min. Each arm:
estimated 15–20 min, most of it start-up (pilot a's strict smoke needed about 8 min to its first
update). An arm is stopped after 45 min. Disk: about 50 GB (three checkpoints).

## Step 0: checkouts and variables (login node)

Set task 17's and 18's values again: `AREAL_BUNDLE`, `T17_BUNDLE_SCRIPTS`, `T17_MODEL`, `T17_DATA`
(the prepared data, by default `$T17_OUT/data`), and `T17_AREAL_ROOT` if it was set then. Add
`T19S_OUT`, a new directory on the shared file system. Then:

```bash
mkdir -p "$T19S_OUT/trees"
git clone -b handoff/h100-rfc872-t20-full-comparison-20261229 https://github.com/fusheng-ji/RL-Kernel.git "$T19S_OUT/trees/rlk-t19s"
git clone -b rl-kernel-pilot-b https://github.com/fusheng-ji/AReaL.git "$T19S_OUT/trees/areal-pilot-b"
cd "$T19S_OUT/trees/rlk-t19s/h100-handoff/rfc872-t19-smoke-20261225"
```

No shallow clones (pilot a's AReaL commit is read from the history). `RAY_PORT` must be the bundle's
(default 26379). Use a plain login shell in tmux, without `SLURM_*` step variables.

If the bundle's `start_ray.sh` puts another AReaL or RL-Kernel ahead of `PYTHONPATH`, the probe stops
the run and names it in `probe.json`. Then copy that script, restore `PYTHONPATH` after its `source`
lines, and set `T19S_START_RAY` to the copy. Do not change the bundle.

## Steps 1–3

```bash
bash t19s_build.sh <JOB>      # build/build-check.txt ends with BUILD OK
bash t19s_prepare.sh <JOB>    # ends with PREPARE OK
bash t19s_queue.sh <JOB>      # B0 B1 B2
```

`t19s_prepare.sh` checks data, package versions and model against pilot a's, pins the revisions, then
plans the three arms with AReaL's own parser and compares B1 and B2 with B0. It prints `UNEXPECTED …`
and stops if the environment changed since pilot a: report that, do not edit the expected files.

It also prints whether pilot a's AReaL directory equals commit `b7ae40347`. Pilot a recorded no commit,
and the B2 comparison assumes this one. `False` does not stop the smoke; please report it with
`pilot-a-areal.json`.

## What to look at

`$T19S_OUT/t19s.log` ends with `QUEUE DONE: B0=TRUSTED B1=TRUSTED B2=TRUSTED`. Per arm, in `runs/<arm>/`:

| file | content |
|---|---|
| `check.json` | verdict, reasons, same-version counts per update, what each group ran on |
| `consistency.json` | B1: `PASS`. B0 and B2: observed counts |
| `matching.json` | B1 and B2 against B0; `unexpected_differences` is empty |
| `preset_evidence.json` | B2: `as_preset` |
| `probe.json`, `driver-imports.json`, `snap/` | which `areal`, `rl_engine` and `_C` were used |

## When something fails

- B0 not TRUSTED: the queue stops, because all arms share that path. B1 or B2 not TRUSTED: the other
  one still runs.
- A failure is a result. Keep the run directory: move it to `$T19S_OUT/not-green/<arm>-<n>/` with a
  one-line `REASON.txt`, and report before you rerun. One arm again: `bash t19s_queue.sh <JOB> B2`.
- `Ray head exited` or `Ray worker exited`: the run stops at once; the named log says why. A usual cause is
  another Ray on the node that holds a default port (10001, 52365), which `--exclusive` does not prevent.
- Change no code, setting or expected file to get a pass.
- Scripts cancel only their own steps (`t19s_*`). No `ray stop`, no `pkill`.

## Results back

```bash
python3 t19s_collect.py --out "$T19S_OUT/results" --hosts <node-a>,<node-b> --job <JOB>
```

It must end with `REDACTION OK`. After the usual second review, commit the directory as
`h100-handoff/rfc872-t19-smoke-20261225-results/` on `handoff/h100-rfc872-t19-smoke-results-20261225`,
on top of this branch. Failed runs are included.
