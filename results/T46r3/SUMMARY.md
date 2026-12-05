# H100 results: RFC #642 Task 46 round 3, handoff `18e83a30b` (tree C `d94c10077`)

Run 2026-12-04 21:40-21:47 CET on node-a of `<JOB_6>` (one node step, 2 H100, 16 cores, 64 GB, limit 1 h 30 min; node-a
held by this job only, node-b ran another task), the miles image read only, `<SGL>` = `297e54fd...`, a new `<OUT>`,
`run_r3.sh` as the README. Nothing installed, no file changed. Redacted with the README's `redact.sh` (0 leftover
lines, 0 binary files) plus our own pass.

- `S3/verdict.json`: `all_must_hold` **True** (S1 fixture load: weights verified, sha256 c407f1df, 3 GDN + 1 attention True, S2 unpatched _C build: rc 0, host -std=c++20, no -std=c++17 True, S2 _C available True, S2 tests: no failure or error True, S3 check-sglang stdout is pure JSON (overlay and image) True, S3 check-sglang overlay: rc 0, matches the pin 8a300d05 True, S3 check-sglang image SGLang: rc 1, digest 17e5b35b, refused True, tp1-partial: pass True, tp1-partial: readback clean on every rank True, tp1-partial: 48 forwards per rank True, tp1-partial: implementations as round 2 True, tp1-partial: sites per rank as round 2 True, tp1-partial: batch_repeat 64/64 bitwise True, tp1-partial: TritonAttnBackend on every rank True, tp1-partial: run.json records the fixture (c407f1df, 3 GDN + 1 attention) True, tp1-partial: fixture weights verified before the engine True, tp2-partial: pass True, tp2-partial: readback clean on every rank).
- `reported` (values that differ from round 2, timing excluded): tp1-partial 117 values equal, none differ; tp2-partial
  215 equal, none differ.
- First launch at 21:02:55 CET failed in our launcher before anything ran (`attempt0-launch.txt`).
