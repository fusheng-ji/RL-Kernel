# H100 handoff: Kimi-K3.1 strict SGLang ledger across weight updates (RFC #924 item 40)

## Why

RFC RL-Align/RL-Kernel#924 item 40 (draft PR #1008) binds Kimi-K3.1's strict operators into SGLang. Its
dispatch ledger counts, per seam, how often the strict and the native path ran. A rollout readback is
`complete` only when every bound seam was visited.

On H100, row 54's S3N2 r3 (13 layers, rollout TP8, SGLang's base host copy off) found a bug. After the first
weight update every ledger counter read 0 and the forward count restarted from 1. The counters were plain
attributes allocated inside SGLang's `weights` memory-saver region. With the host copy off, a release / resume
hands that region back as fresh pages, and SGLang restores only parameters (by the weight update) and
registered buffers.

Row 54 fixed this on its own branch, and its r4 rerun passed. #1008 then ported the fix onto its own ledger,
which tallies a forward's calls on the host and adds them to the device counters with one add
(`57923ab32`, head `c81bf5a01`). The port registers the counters as non-persistent model buffers. A snapshot
also counts resets, and the strict verdict fails on any reset as lost counters. B200 has checked the port
only on a single server with no weight update. This handoff checks it on H100 across real weight updates
with the host copy off.

**H100 bits are compared with H100 bits only.** The gates check the ledger and the policy identity, not
logprob bits.

| Stage | What | Hardware | Limit to ask |
|---|---|---|---|
| **L4O** | 4 layers, strict, 3 updates, base host copy off | 1 node x 4 GPU | 2 h |
| **S3N2** (optional) | row 54's S3N2 strict cell on this code: 13 layers, trainer TP8 / EP8, one rollout engine of TP8, 3 updates, score centering, base host copy off | 2 nodes x 4 GPU | 4 h |

L4O is the check. Run S3N2 only if two nodes are free: it repeats the exact layout where the bug showed up.

## Tree

`<W>` is this branch's tip: row 54's handoff tree at `6963bc8e3` (its runner, observers, evidence builder,
#1003 at `7f503b458`) merged with #1008 at `c81bf5a01`. The strict SGLang package
(`rl_engine/integrations/engines/rollout/sglang/kimi_k31_strict/`) and its tests are #1008's exactly.
This folder copies row 54's scripts. It changes only the stage list, the run names (`k31-40-*`), the
verdict (`K31_40_*`), the pinned code trees and one new gate (`ledger_intact`).

## Rules

The rules of row 54's handoff apply unchanged (`h100-handoff/k31-54-multiupdate-20261208/README.md`,
"Rules"):
* use a new, self-contained checkout and change no file;
* install nothing (`preflight.py` exits 3 on any identity or tree difference);
* use whole nodes with idle GPUs (exit 96 is not a result: rerun with a new `TAG`);
* report failures as they are, keep a failed run's directory and rerun only with a new `TAG`. Out of memory
  is a result; `rc 97` with `<cell>.failfast` means an SGLang scheduler died;
* S3N2 only: pass `IFNAME=<if>`;
* push only the results branch `handoff/h100-k31-40-ledger-results-20261210`. No PR, no comment;
* redact as before (`collect.py` refuses residue). Commit with `git commit -s`, no AI attribution lines.

## Placeholders and inputs

* `<W>`: the handoff checkout (below).
* `<WORK>`: row 54's `<WORK>` can be reused as is. It needs `images/miles-kimi-k31.sqsh`,
  `src/miles-e48b551`, `hf/` and `fixtures/k31-{4,13}l-896e`. If you start from an empty `<WORK>`, follow
  row 54's README, "I0 and M0", then run `f0` here.
* `<RES>`: a checkout of the results branch, for `collect.py`.

The checkout:

```bash
git init -q <W>
git -C <W> fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-40-ledger-20261210
git -C <W> checkout -q --detach FETCH_HEAD
git -C <W> log -3 --format='%H %s'
```

## Stages

```bash
SB="sbatch <site partition/account/cpu options>"
S=<W>/h100-handoff/k31-40-ledger-20261210/scripts/run_stage.sbatch
$SB --nodes=1 --gres=gpu:4 --time=02:00:00 --export=ALL,W=<W>,WORK=<WORK>,STAGE=l4o,TAG=r1 $S
# optional, two nodes:
$SB --nodes=2 --gres=gpu:4 --time=04:00:00 --export=ALL,W=<W>,WORK=<WORK>,STAGE=s3n2,TAG=r1,IFNAME=<if> $S
```

A stage builds `_C` in `<W>` when the checkout has none. `f0` is needed only for a new `<WORK>`
(`STAGE=f0`, `--gres=gpu:1`, 1 h).

Output goes to `<WORK>/runs/k31-40-<stage>-<TAG>/`, laid out as in row 54's runs, with `gates.json` and
`summary.txt`.

### Pass

`summary.txt` ends with `K31_40_<STAGE>_PASS`. The gates are row 54's cell gates for a strict cell: `rc0`,
`report`, `observer_errors_none`, `updates`, `on_trainer_policy`, `checker_accepted`, `rollout_ranks`,
`updates_audited`, `no_outlier_sample`, `readback_strict`, and in S3N2 also `score_centering`. One gate is
new:

| Gate | Pass |
|---|---|
| `ledger_intact` | for every SGLang process, across all its readback records (not only the last), `ledger.resets` is 0 and the forward count never goes down; the last record's `ledger_verdict` is ok |

`readback_strict` catches the original bug too: a zeroed ledger makes the rollout readback not `complete`.
`ledger_intact` names the cause. `gates.json` reports, per process, the record count and the first and last
forward count.

## Return

```bash
python3 <W>/h100-handoff/k31-40-ledger-20261210/scripts/collect.py <WORK>/runs/k31-40-l4o-r1 <RES>/results/k31-40-l4o-r1
```

Collect S3N2 and any rerun the same way, under its own name. Push `<RES>` to
`handoff/h100-k31-40-ledger-results-20261210`, including failed or not-green runs.

## B200 dry run

L4O ran end to end on 1 node with 4 B200 GPUs, each held at 88 GiB free by a ballast process (an H100's
memory), from the scripts commit of this branch (`517dc6744`; later commits change only the README and a
docstring):
`K31_40_L4O_PASS` in 16.5 min, the cell itself 810 s.
* SGLang ran with `sglang_enable_weights_cpu_backup False` (`--lora-base-cpu-backup off`); the cell log has
  26 release / resume memory-occupation lines.
* `ledger_intact`: each of the 4 rollout ranks wrote 19 readback records; the forward count rose from 1 to
  6,928 without going down, `resets` 0, last verdict ok.
* `readback_strict`: complete and fallback free on both sides, the 9 bound seams.
* 3 / 3 updates valid, the checker accepts the run, step-0 mean logprob gap 0.0112.

Not run here: S3N2 (two nodes), and the gate on the code before the fix. On that code H100 r3 of row 54
already failed `readback_strict` the same way the new gate would.
