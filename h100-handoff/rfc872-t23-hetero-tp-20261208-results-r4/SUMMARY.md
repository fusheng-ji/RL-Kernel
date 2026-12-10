# RFC #872 task 23 r4 (tier M, mixed-version continuation) on H100: results (partial: M3 to M6)

Scripts: `h100-handoff/rfc872-t23-hetero-tp-20261208/`, tree id `t23 b3facba7b` for M3 to M6 (code `9e06492bc`). Times are UTC.

**Partial.** M1 and M2 did not run at `b3facba7b`: `rr_run.sh` rejected their new expectation `mixed` ("bad EXPECT",
exit 2) before it created a run directory, and `rr_queue.sh` logged "not trusted; kept (policy go), queue continues"
for both. The handoff fixed `rr_run.sh` at `605dde2de` (README "Re-run of M1/M2 (2026-12-10)"). M1 and M2 are re-run
at `605dde2de` in the same `RR_OUT`, and added to this folder with that tree id; this SUMMARY is updated then.

## Allocation

One allocation, 2 nodes x 4 H100 94 GB (node-a, node-b), NumCPUs 184 (92 per task), exclusive while T23 ran;
actor node = head (node-a).

| part | start | end |
|---|---|---|
| `rr_build.sh` | 2026-12-10T08:25Z | 2026-12-10T08:27:55Z |
| `rr_queue.sh <JOB> M` (M1, M2 refused; M3 to M6) | 2026-12-10T08:28:03Z | 2026-12-10T09:11:16Z |

## Step 0

- New output root; fresh clone of `handoff/h100-rfc872-t23-hetero-tp-20261208` at its tip `b3facba7b`, clean.
- `grep -n "CANONICAL" "$AREAL_BUNDLE/activate.sh" "$RR_BUNDLE_SCRIPTS/cluster_env.sh"`: printed nothing.
- Leftover check on both nodes clean before the build.

## build/build-check.txt

```
tree: b3facba7b (code = 9e06492bc)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 cc (9, 0)
ninja: yes
build seconds: 139
t23 b3facba7b _C rl_engine/_C.cpython-312-x86_64-linux-gnu.so sha256 e6499d9f6e50dc64 round1_fast_path True canonical_tp_ffn True canonical_vocab_logp True
BUILD OK
```

`_C` sha256 `e6499d9f6e50dc64`. Both nodes map the same `_C`, loaded from inside the tree (checked on each node after
the build):

```
node-a: rl_engine/_C.cpython-312-x86_64-linux-gnu.so e6499d9f6e50dc64
node-b: rl_engine/_C.cpython-312-x86_64-linux-gnu.so e6499d9f6e50dc64
```

## rr_queue.sh M (M1, M2)

From `rr_queue.sh`'s output at `b3facba7b`:

```
bad EXPECT
2026-12-10T08:28:03Z M1-async-rev-t2r4-C4 not trusted; kept (policy go), queue continues
bad EXPECT
2026-12-10T08:28:03Z M2-async-cp-t2c2r4-C4 not trusted; kept (policy go), queue continues
```

## rr_table.py

`python3 rr_table.py "$RR_OUT/runs"` (M3 to M6), unchanged:

| run | verdict | expect | expectation | mode | train TP/CP | rollout TP x DP | canonical TP / vocab | consistency | compared | mismatching | same-version | same-version mismatching | mixed-seq same-version | mixed mismatching | max abs diff | train_step s | startup s | step-1 reserved GiB | OOM in use GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3-async-rev-t2r4-noC | TRUSTED | diverge | met | async | 2/1 | 4 x 1 | unset | FAIL | 40494 | 19625 | 18572 | 9139 | 14476 | 7062 | 0.493 | 0.497 | 484 | 56.7 |  |
| M4-async-cp-t2c2r4-noC | TRUSTED | diverge | met | async | 2/2 | 4 x 1 | unset | FAIL | 40592 | 19664 | 15082 | 7925 | 10986 | 5823 | 0.527 | 1.65 | 459 | 41.87 |  |
| M5-c8-rev-t2r4-C8-tiny | TRUSTED | clean | met | sync | 2/1 | 4 x 1 | 8 / 151936 | PASS | 6144 | 0 | 6144 | 0 | 0 | 0 | 0 | 0.526 | 429 | 49.23 |  |
| M6-c8-cp-t2c2r4-C8-tiny | TRUSTED | clean | met | sync | 2/2 | 4 x 1 | 8 / 151936 | PASS | 6144 | 0 | 6144 | 0 | 0 | 0 | 0 | 0.996 | 442 | 37.99 |  |

M3 and M4 (no canonical TP, the controls for M1 and M2) diverge as expected; M5 and M6 (canonical TP 8) are clean.

## Deviations

- None in the runs. M1 and M2 missing at `b3facba7b` (above); they are added after the re-run at `605dde2de`.
