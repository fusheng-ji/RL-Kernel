# Vidu S3 rows 18-20 real-weight cells on 1 H100

Handoff `handoff/h100-vs3-moe-weights-20261210` at `b0c54ec6d` (on #1051 head `ac35654bb`), results
commit `4244cb947`, collected with the handoff's `collect.py`. Environment, CUDA and node-local
cache paths are additionally masked as `<ENV>`, `<CUDA_HOME>` and `<CACHE>`.

- `w0-r1`: avatar-pro bf16 config, index and shards 1-2 from GensPI/Vidu-S3@7c4b7ba8 (12.7 GB), every
  SHA-256 matches the pin. VERDICT PASS (2/2). The weights were deleted after the run.
- `w1-r1`: row 18/19/20 gates with `--checkpoint` on 1 H100 (cc 9.0, torch 2.13.0+cu130, Triton 3.7.1).
  VERDICT PASS (18/18): 36 / 24 / 18 boolean checks, all true, of which 6 / 1 / 1 are in `real_block1`.
