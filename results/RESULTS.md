# H100: RFC #1015 row 53, full 24-layer Avatar-Mini gate (2026-12-15)

Handoff `c70c074e36dd5a3e517071e78912d88cd0d971af` (`h100-handoff/rfc1015-53-full-mini-20261215`), README commands unchanged,
`TAG=r1`. torch 2.13.0+cu130, Triton 3.7.1, nothing installed, `_C` not built.

- **w0** (login node, no GPU, no token): `STAGE w0 PASS`, 8 of 8 files fetched and verified (size + SHA-256), 433 s.
- **f0** (one H100 of node-b, `GPUS=0`, SM 9.0): `STAGE f0 PASS`. Weights verified (37 s); pytest 2 passed; both repeats
  rc 0, SM90, 24/24 blocks, 8/8 runs pass, 9516 entries compared, the same set of runs as the B200 reference; the two
  repeats agree on every final-latent digest.
- NOTE lines (not gated): final-latent digests equal to B200 0/8 (per-architecture GEMM code); gate 99.1 s / 122.5 s; load
  83.8 s / 37.5 s; peak memory 66.4 GiB in both repeats (no out-of-memory).

**Files not collected:** `f0-r1/row53-rep0.log` and `f0-r1/row53-rep1.log` were refused by `collect.py` (`REFUSED`,
3 private values each: the user name and the home path, from the `_C unavailable` warning and from a cutlass DSL
`UserWarning` of a package under the user's `~/.local`). They are not here and were not edited; `collect.py` was not
changed. The gate verdict comes from `f0-r1/row53-rep*.json`, `f0-r1/verdict.txt` and `f0-r1/pytest.log`.
Weights are not collected (they stay on the cluster).
