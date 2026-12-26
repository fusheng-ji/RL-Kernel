# RFC #872 task 19 on H100: pilot b (B2, 300 updates) and the pilot summary

One run: **B2**, RL-Kernel relaxed with task 14's preset `relaxed-dense-v0` (G1, G3, G4 on RL-Kernel;
G2, G5 native), at pilot a's budget, seed and mode: Qwen3-8B-Base, DAPO-Math-17k, async, seed 1, 300
updates, a checkpoint every 10. Then its evaluation (MATH500, AIME 2024, GSM8K) and the summary of
B0, B1 and B2. B0 and B1 are pilot a's finished seed-1 runs; they are not run again.

Nothing here has run on a GPU. The scripts were rehearsed with stand-ins for Slurm, Ray, training and vLLM.

## The gate

`t19b.sh` checks these at every step and stops with exit 3 if one does not hold:

| condition | where it looks |
|---|---|
| the smoke's B0, B1 and B2 are `TRUSTED` | `$T19B_SMOKE_OUT/runs/*/check.json` |
| the re-time says `KEEP` | `$T19B_RETIME_OUT/retime.json` |
| the kernel code equals the one the smoke and the re-time ran | git, against `7fb1de624` |
| the tree is this branch, without local changes | git |

After `RERUN`, B0 and B1 need a full rerun first. Do not start B2: it would have nothing to stand beside.

The preset is RL-Align/RL-Kernel#1453 at `f8c1e9a2a`, sha256 `5d8f9dc8…`. `prepare` and the verdict
refuse any other. The RL-Kernel tree is #1463 (`51e640de6`) plus that commit. It must **not** contain a
change of `eval_heldout.py`, `grader.py`, `capture.py` or `prepare_data.py`: these are compared with
pilot a's and not exempted for B2.

## Allocation

2 × 4 H100, `--exclusive`, the node type of pilot a, **12 h**. Expected: run 420 min (1.40 times B0's 305,
an assumption: B2's step time has not been measured), evaluation 91 min, setup 20 min, together about
70 GPU-hours. The run is stopped if it is projected to pass 548 min. Disk: about 0.5 TB.

If the evaluation no longer fits, the queue stops with exit 3 and continues in the next allocation.

## Steps

Set task 17's values again: `AREAL_BUNDLE`, `T17_BUNDLE_SCRIPTS`, `T17_OUT`, `T17_MODEL`, and `T17_DATA`,
`T17_AREAL_ROOT` if they were set then. If the smoke needed `T19S_START_RAY`, set it here too. Use a
plain login shell without `SLURM_*` step variables.

```bash
export T19B_SMOKE_OUT=<T19S_OUT of the smoke>
export T19B_RETIME_OUT=<T19S_OUT of the re-time>
export T19B_B1_RUN=<task 18's output root>/runs/pilot_a-B1-s1     # the complete run, not attempt 1
export T19B_OUT=<new directory on the shared file system>
mkdir -p "$T19B_OUT/trees"
git clone -b handoff/h100-rfc872-t19-pilot-b-20261226 https://github.com/fusheng-ji/RL-Kernel.git "$T19B_OUT/trees/rlk-t19b"
git clone -b rl-kernel-pilot-b https://github.com/fusheng-ji/AReaL.git "$T19B_OUT/trees/areal-pilot-b"
cd "$T19B_OUT/trees/rlk-t19b/h100-handoff/rfc872-t19-pilot-b-20261226"
bash t19b.sh build <JOB>      # build/build-check.txt ends with BUILD OK
bash t19b.sh prepare <JOB>    # ends with PREPARE OK
setsid nohup bash t19b.sh queue <JOB> >> "$T19B_OUT/queue.out" 2>&1 < /dev/null &
```

`T17_OUT/runs/pilot_a-B0-s1` and `T19B_B1_RUN` are only read. The clone must have all branches of the fork
(no `--single-branch`): `prepare` takes the code pilot a's B0 ran from its history.

## What `prepare` shows

| line | meaning |
|---|---|
| `versions, model, data, AReaL: OK` | the environment is pilot a's |
| `pilot_a-B0-s1: unchanged`, `pilot_a-B1-s1: unchanged` | `capture.py` changed after pilot a, so both runs are captured again into `reference/`; every published value came out the same |
| `B1 against B0: MATCHED` | pilot a's own check, written in the form the summary counts |
| `… (B0) vs pilot_b-B2-s1 (B2): MATCHED` | B2 differs from B0 only in what the pilot summary exempts and lists |
| `preset: OK` | the pinned preset |

If a check says no, report the lines. Do not edit an expected file or a setting. One case is foreseeable:
the **GPU driver** is a matched control (pilot a: 580.178.04). If the nodes have another one now, B2 is
refused, and the owner decides between a rerun of B0 and B1 and a stated amendment.

## When the queue stops

The last lines of `$T19B_OUT/t19b.log` say why.

| exit | meaning | what to do |
|---|---|---|
| 0 | run, evaluation and summary are finished | collect |
| 3 | not enough time left, or the gate | next allocation, same command |
| 4 | the run is not `TRUSTED`, or the evaluation or the summary failed | report `runs/pilot_b-B2-s1/check.json` and the log |

- An incomplete evaluation resumes with the same command.
- "was not launched" (`runs/pilot_b-B2-s1/start-failed.txt`: Ray, GPUs or imports): no training started.
  Fix the cause, move the directory aside as below and give the same command again.
- A run that was launched is **not** repeated without the owner's word. The protocol allows one rerun of a
  failed run, and both are reported. Move the first one aside and keep it; the summary and the collection
  read it there:

  ```bash
  mkdir -p "$T19B_OUT/not-green" && mv "$T19B_OUT/runs/pilot_b-B2-s1" "$T19B_OUT/not-green/pilot_b-B2-s1-$(date -u +%m%dT%H%M%S)"
  ```

- Same-version mismatches are the measurement here, not an error. Relaxed promises no equality.
- To stop the run: `echo "stopped: <reason>" > "$T19B_OUT/runs/pilot_b-B2-s1/STOP.txt"`, then cancel its
  `t19b_*` steps. The scripts cancel only their own steps. No `ray stop`, no `pkill`.

## Results back

| file | expected |
|---|---|
| `runs/pilot_b-B2-s1/check.json` | `TRUSTED` |
| `runs/pilot_b-B2-s1/preset_evidence.json` | `as_preset`: every worker, G1, G3, G4 on RL-Kernel, G2, G5 native, no fallback |
| `runs/pilot_b-B2-s1/eval/*/step_*.json` | 31 files per benchmark |
| `summary/PILOT_SUMMARY.md`, `summary/comment-872.md` | the decision over B0, B1 and B2, and a draft for the issue. The owner posts it, whatever it says |

```bash
bash t19b.sh collect <JOB>[,<JOB>] <node-a>,<node-b>[,<node-a>,<node-b>]   # the hosts of each allocation in turn
```

It must end with `REDACTION OK`. After the usual second review, commit `$T19B_OUT/results` as
`h100-handoff/rfc872-t19-pilot-b-20261226-results/` on a results branch on top of this one.
