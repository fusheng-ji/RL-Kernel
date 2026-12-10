# RFC #872 task 23 r4 (tier M, mixed-version continuation) on H100: results (M1 to M6)

Scripts: `h100-handoff/rfc872-t23-hetero-tp-20261208/`. Two tree ids: `t23 b3facba7b` for M3 to M6 and `t23 605dde2de`
for M1 and M2 (code `9e06492bc` for both; `605dde2de` only adds `mixed` to `rr_run.sh`). Times are UTC.

All six runs TRUSTED, every expectation met. M1 and M2 did not run at `b3facba7b` (`rr_run.sh` rejected their new
expectation `mixed`, "bad EXPECT", exit 2, before it created a run directory); they were re-run at `605dde2de` in the
same allocation layout and the same `RR_OUT` (README "Re-run of M1/M2 (2026-12-10)"), M3 to M6 skipped as TRUSTED.

## Allocation

One allocation, 2 nodes x 4 H100 94 GB (node-a, node-b), NumCPUs 184 (92 per task), exclusive while T23 ran;
actor node = head (node-a). The re-run used the same allocation.

| part | tree | start | end |
|---|---|---|---|
| `rr_build.sh` | `b3facba7b` | 2026-12-10T08:25Z | 2026-12-10T08:27:55Z |
| `rr_queue.sh <JOB> M` (M1, M2 refused; M3 to M6) | `b3facba7b` | 2026-12-10T08:28:03Z | 2026-12-10T09:11:16Z |
| re-run step 1-2: build-check kept, `pull --ff-only`, build | `605dde2de` | 2026-12-10T15:08:46Z | 2026-12-10T15:09:08Z |
| re-run step 3: `rr_queue.sh <JOB> M` (M1, M2; M3 to M6 skipped) | `605dde2de` | 2026-12-10T15:27:27Z | 2026-12-10T15:50:08Z |

## Step 0

- New output root; fresh clone of `handoff/h100-rfc872-t23-hetero-tp-20261208` at its tip `b3facba7b`, clean.
- `grep -n "CANONICAL" "$AREAL_BUNDLE/activate.sh" "$RR_BUNDLE_SCRIPTS/cluster_env.sh"`: printed nothing.
- Leftover check on both nodes clean before the build.

## build/build-check.txt

At `b3facba7b` (kept as `build/build-check-b3facba7b.txt`, README re-run step 1):

```
tree: b3facba7b (code = 9e06492bc)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 cc (9, 0)
ninja: yes
build seconds: 139
t23 b3facba7b _C rl_engine/_C.cpython-312-x86_64-linux-gnu.so sha256 e6499d9f6e50dc64 round1_fast_path True canonical_tp_ffn True canonical_vocab_logp True
BUILD OK
```

At `605dde2de` (`build/build-check.txt`; ninja had no work, `build/build-t23.log` "ninja: no work to do"):

```
tree: 605dde2de (code = 9e06492bc)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 cc (9, 0)
ninja: yes
build seconds: 9
t23 605dde2de _C rl_engine/_C.cpython-312-x86_64-linux-gnu.so sha256 e6499d9f6e50dc64 round1_fast_path True canonical_tp_ffn True canonical_vocab_logp True
BUILD OK
```

`_C` sha256 `e6499d9f6e50dc64` at both trees, unchanged. Both nodes map the same `_C`, loaded from inside the tree
(checked on each node after each build):

```
node-a: rl_engine/_C.cpython-312-x86_64-linux-gnu.so e6499d9f6e50dc64
node-b: rl_engine/_C.cpython-312-x86_64-linux-gnu.so e6499d9f6e50dc64
```

## rr_queue.sh M (M1, M2) at b3facba7b

From `rr_queue.sh`'s output at `b3facba7b`:

```
bad EXPECT
2026-12-10T08:28:03Z M1-async-rev-t2r4-C4 not trusted; kept (policy go), queue continues
bad EXPECT
2026-12-10T08:28:03Z M2-async-cp-t2c2r4-C4 not trusted; kept (policy go), queue continues
```

At `605dde2de` (`rr.log`):

```
2026-12-10T15:27:28Z M1-async-rev-t2r4-C4 start: tree=t23 605dde2de actor_node=head cpus/task=92
2026-12-10T15:38:55Z M1-async-rev-t2r4-C4 done driver_exit=0 check_exit=0 TRUSTED expectation met []
2026-12-10T15:38:56Z M2-async-cp-t2c2r4-C4 start: tree=t23 605dde2de actor_node=head cpus/task=92
2026-12-10T15:50:07Z M2-async-cp-t2c2r4-C4 done driver_exit=0 check_exit=0 TRUSTED expectation met []
2026-12-10T15:50:08Z skip M5-c8-rev-t2r4-C8-tiny (trusted)
2026-12-10T15:50:08Z skip M6-c8-cp-t2c2r4-C8-tiny (trusted)
2026-12-10T15:50:08Z rr_queue done: tiers=M
```

## rr_table.py

`python3 rr_table.py "$RR_OUT/runs"` (all six runs):

| run | verdict | expect | expectation | mode | train TP/CP | rollout TP x DP | canonical TP / vocab | consistency | compared | mismatching | same-version | same-version mismatching | mixed-seq same-version | mixed mismatching | max abs diff | train_step s | startup s | step-1 reserved GiB | OOM in use GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1-async-rev-t2r4-C4 | TRUSTED | mixed | met | async | 2/1 | 4 x 1 | 4 / 151936 | PASS | 40621 | 6480 | 18411 | 0 | 14315 | 0 | 0.398 | 0.542 | 480 | 57.75 |  |
| M2-async-cp-t2c2r4-C4 | TRUSTED | mixed | met | async | 2/2 | 4 x 1 | 4 / 151936 | PASS | 40075 | 4656 | 16852 | 0 | 12756 | 0 | 0.658 | 1.02 | 450 | 42.42 |  |
| M3-async-rev-t2r4-noC | TRUSTED | diverge | met | async | 2/1 | 4 x 1 | unset | FAIL | 40494 | 19625 | 18572 | 9139 | 14476 | 7062 | 0.493 | 0.497 | 484 | 56.7 |  |
| M4-async-cp-t2c2r4-noC | TRUSTED | diverge | met | async | 2/2 | 4 x 1 | unset | FAIL | 40592 | 19664 | 15082 | 7925 | 10986 | 5823 | 0.527 | 1.65 | 459 | 41.87 |  |
| M5-c8-rev-t2r4-C8-tiny | TRUSTED | clean | met | sync | 2/1 | 4 x 1 | 8 / 151936 | PASS | 6144 | 0 | 6144 | 0 | 0 | 0 | 0 | 0.526 | 429 | 49.23 |  |
| M6-c8-cp-t2c2r4-C8-tiny | TRUSTED | clean | met | sync | 2/2 | 4 x 1 | 8 / 151936 | PASS | 6144 | 0 | 6144 | 0 | 0 | 0 | 0 | 0.996 | 442 | 37.99 |  |

M1 and M2 (canonical TP 4, expectation `mixed`): same-version rows match (0 of 18411 / 16852 mismatching, consistency
PASS) and so do mixed-sequence same-version rows (0 of 14315 / 12756); the mismatching rows (6480 / 4656) are the
cross-version ones, as `mixed` expects. M3 and M4 (no canonical TP, the controls for M1 and M2) diverge as expected; M5
and M6 (canonical TP 8) are clean.

## Deviations

- M1 and M2 missing at `b3facba7b` (above); re-run at `605dde2de` and added here.
- Re-run build (step 2): the same build command, `rr_build.sh`'s inner part, run on node-b while the other node of the
  allocation was still busy with another task; `rr_build.sh` itself would use the first node. ninja had no work and
  `_C` kept its sha256, checked on both nodes before `rr_queue.sh`. The pair started only after both nodes were free.
