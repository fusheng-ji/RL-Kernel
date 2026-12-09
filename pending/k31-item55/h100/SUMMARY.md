# Row 55 (Kimi K3.1 perf cells) on H100

One job, 2 nodes x 4 H100 94 GB (node-a, node-b); cells run from handoff `c2a940cc3`; `<WORK>` shared with row 54 (F0's
4-layer fixture reused). Cell directories written by `collect.py` of `c271a176b` (domains and network-device names
redacted, `--ifname` given; every one `probe_verified: true`, rc 0), unchanged. Times CET (2026-12-09).

| Stage | Cell | Result | Wall time |
|---|---|---|---|
| P0 | inputs, `LAYERS=4` | `P0_DONE` (`p0/prep.log`): tokenizer files ok, dataset sha256 equal to B200, 4L fixture exists | ended 05:05 |
| C1 | `l4-n1-policy-r1` | `K31_55_CELL_PASS` | 80 min |
| C2 | `l4-n1-sc-r1` | `K31_55_CELL_PASS` | 83 min |
| C3 | `l4-n2-policy-r1` | `K31_55_CELL_PASS` | 59 min |
| C4 | `l4-n2-sc-r1` | `K31_55_CELL_PASS` | 59 min |

Reported, not gated (strict / native median of steps 1-5; HBM = strict - native peak, GiB):

| Cell | step | rollout | train | HBM |
|---|---:|---:|---:|---:|
| l4-n1-policy | 1.018 | 1.202 | 0.956 | -5.00 |
| l4-n1-sc | 1.072 | 1.267 | 1.018 | -5.30 |
| l4-n2-policy | 0.975 | 1.205 | 0.517 | -1.05 |
| l4-n2-sc | 0.999 | 1.233 | 0.853 | -1.05 |

Not run: C5 and C6 (optional 13-layer cells; P0 built only the 4-layer fixture).
