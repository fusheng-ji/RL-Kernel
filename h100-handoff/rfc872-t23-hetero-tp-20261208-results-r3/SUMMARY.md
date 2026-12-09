# RFC #872 task 23 r3 (tier S, train TP2 at small micro-batches) on H100: results

Scripts: `h100-handoff/rfc872-t23-hetero-tp-20261208/` at `8dafad060` (code `9e06492bc`). Times are UTC.

## Allocation

One allocation, 2 nodes x 4 H100 94 GB (node-a, node-b), NumCPUs 176 (88 per task), exclusive while T23 ran;
actor node = head (node-a).

| part | start | end |
|---|---|---|
| `rr_build.sh` | 2026-12-09T17:48Z | 2026-12-09T17:51Z |
| `rr_queue.sh <JOB> S` (S1 to S8) | 2026-12-09T18:42Z | 2026-12-09T20:07Z |

Between the build and the queue the run stopped at our own pre-queue gate "`_C` sha256 equal to round 2"
(see Deviations); the queue started after the owner lifted that gate. Nothing was rebuilt in between.

## Step 0

- New output root; fresh clone of `handoff/h100-rfc872-t23-hetero-tp-20261208` at its tip `8dafad060`, clean.
- `grep -n "CANONICAL" "$AREAL_BUNDLE/activate.sh" "$RR_BUNDLE_SCRIPTS/cluster_env.sh"`: printed nothing.
- Before the queue: tree still `8dafad060` and clean, `build-check.txt` ends in `BUILD OK`, `_C` loaded from the tree.

## build/build-check.txt

```
tree: 8dafad060 (code = 9e06492bc)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 cc (9, 0)
ninja: yes
build seconds: 146
t23 8dafad060 _C rl_engine/_C.cpython-312-x86_64-linux-gnu.so sha256 75eae326ae2e2ac2 round1_fast_path True canonical_tp_ffn True canonical_vocab_logp True
BUILD OK
```

Round 2 (allocation 2, tree `6acf55733`), for comparison:

```
tree: 6acf55733 (code = 9e06492bc)
      4 NVIDIA H100, 9.0
torch 2.10.0+cu129 cuda 12.9 cc (9, 0)
ninja: yes
build seconds: 11
t23 6acf55733 _C rl_engine/_C.cpython-312-x86_64-linux-gnu.so sha256 dd86f8c986e10a1c round1_fast_path True canonical_tp_ffn True canonical_vocab_logp True
BUILD OK
```

Same code (`9e06492bc`), same toolchain lines (torch 2.10.0+cu129, CUDA 12.9, cc (9, 0), ninja). The `_C` sha256
differs: `75eae326ae2e2ac2...` here, `dd86f8c986e10a1c...` in round 2. Round 2's build log says
`ninja: no work to do.` (11 s, objects from an earlier build); this round's is a full build of 14 objects (146 s),
`build/build-t23.log`. Both files have the same size and both embed the build tree's paths.

## rr_table.py

`python3 rr_table.py "$RR_OUT/runs"`, unchanged:

| run | verdict | expect | expectation | mode | train TP/CP | rollout TP x DP | canonical TP / vocab | consistency | compared | mismatching | same-version | same-version mismatching | mixed-seq same-version | mixed mismatching | max abs diff | train_step s | startup s | step-1 reserved GiB | OOM in use GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1-rev-t2r4-C4-tiny | TRUSTED | clean | met | sync | 2/1 | 4 x 1 | 4 / 151936 | PASS | 6144 | 0 | 6144 | 0 | 0 | 0 | 0 | 0.468 | 503 | 49.4 |  |
| S2-cp-t2c2r4-C4-small | TRUSTED | clean | met | sync | 2/2 | 4 x 1 | 4 / 151936 | PASS | 12288 | 0 | 12288 | 0 | 0 | 0 | 0 | 1.23 | 455 | 43.08 |  |
| S3-ref-t4r1-C4-small | TRUSTED | clean | met | sync | 4/1 | 1 x 4 | 4 / 151936 | PASS | 12288 | 0 | 12288 | 0 | 0 | 0 | 0 | 0.528 | 505 | 31.39 |  |
| S4-rev-t2r4-noC-tiny | TRUSTED | diverge | met | sync | 2/1 | 4 x 1 | unset | FAIL | 6144 | 2534 | 6144 | 2534 | 0 | 0 | 0.499 | 0.425 | 424 | 48.28 |  |
| S5-cp-t2c2r4-noC-small | TRUSTED | diverge | met | sync | 2/2 | 4 x 1 | unset | FAIL | 12288 | 5348 | 12288 | 5348 | 0 | 0 | 0.472 | 1.15 | 439 | 42.05 |  |
| S6-ref-t4r1-C4-tiny | TRUSTED | clean | met | sync | 4/1 | 1 x 4 | 4 / 151936 | PASS | 6144 | 0 | 6144 | 0 | 0 | 0 | 0 | 0.367 | 502 | 25.58 |  |
| S7-cp-t2c2r4-C4-tiny | TRUSTED | clean | met | sync | 2/2 | 4 x 1 | 4 / 151936 | PASS | 6144 | 0 | 6144 | 0 | 0 | 0 | 0 | 1.18 | 450 | 38.06 |  |
| S8-rev-t2r4-C4-small | TRUSTED | record | recorded | sync | 2/1 | 4 x 1 | 4 / 151936 | PASS | 12288 | 0 | 12288 | 0 | 0 | 0 | 0 | 0.689 | 432 | 58.83 |  |

## Notes and deviations

- **`_C` gate.** Our scheduler stopped after the build because the `_C` sha256 differed from round 2's. The owner
  lifted only that gate; the queue then ran on the same build, unchanged.
- **S4-rev-t2r4-noC-tiny and S5-cp-t2c2r4-noC-small** (expect "diverge"): `verify run exit=1` (consistency FAIL), so
  `driver-exit.txt` says `driver_exit=1`; `rr_check.py` exit 0, TRUSTED, expectation met.
- **S8-rev-t2r4-C4-small** (expect "record"): ran to the end, no CUDA OOM; step-1 reserved 58.83 GiB.
- No run was re-queued; there is no `not-green/`.
- All 8 runs ran (the queue started before 23:30 CET, so the full tier).
