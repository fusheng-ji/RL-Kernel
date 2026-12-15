# PR #548 step 6 report-only, step 1: reference present and unchanged (2026-12-15)

- `<ref>` = the round-1 reference run directory that round 2 used as `<reference run dir>` (unchanged, nothing moved or deleted).
- `sha256sum <ref>/acceptance.json` = `6b4d4fd9ae87d81f4546960d8036f031fae41db5139c4b663814fd720f0d4717`, as required (`sha256.txt`).
- `verify_reference(<ref>, <ref>/acceptance.json)` from `<src>` = `c54fe2fb` (`commit.txt`), `PYTHONPATH=<src>`, `timeout 7200`:
  printed `reference ok`, rc 0, wall 1739 s (`verify_reference.txt`). Run on node-a, CPU only.
