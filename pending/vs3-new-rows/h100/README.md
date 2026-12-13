# Vidu S3 (RFC #1015) new rows + rows 48-50 on H100: w0, s0, a1, s1, s2 on one commit, weights mode

Handoff `handoff/h100-vs3-abl-20261213` at `f52167d87` (`f52167d876f02bb9c1eb55d9a81570b5a7be94fd`); `<RLK>` = a new
detached clone at that commit, clean before and after every stage (`tree_before.txt` / `tree_after.txt` empty). Scripts:
the handoff's `stage.sh`, `fetch.py`, `check.py`, `collect.py`, unchanged. s0 / a1 / s1 / s2 all ran on `f52167d87`;
none had started on `8b00efda8`.

- **Mode:** weights. w0 downloaded the 29 files (all SHA-256 as pinned) to `<WEIGHTS>`, outside the checkout and `OUT`;
  s0, a1 and s1 ran with `VS3_WEIGHTS` set, s2 without it. w0 ran on the login node with the first handoff of this round
  (`8b00efda8`, `w0-r1/head.txt`) before the switch to `f52167d87`; the switch did not change `fetch.py`. `<WEIGHTS>` was
  deleted after a1 and s1 were collected (2026-12-13 06:59 CET); nothing from it is in these results.
- **GPU:** NVIDIA H100 (94 GB), cc 9.0, CUDA 13.0. s0 -> a1 -> s1 on one card (`GPUS=0`) of node-a, then s2 on the four
  cards of node-b, of one 2 x 4 allocation (the pair's two nodes, each held by Vidu only).
- **Environment:** as the earlier Vidu rounds: torch 2.13.0+cu130, Triton 3.7.1, the same two-line `torchrun` wrapper
  (`python -m torch.distributed.run` in the same env). `python` and `ninja` on PATH. Nothing installed. No NCCL variables.
- **Each stage ran once;** no exit 4 or 96, no cap reached.

| Stage | Start (UTC) | End (UTC) | stage.sh exit | Verdict |
|---|---|---|---|---|
| w0-r1 | 2026-12-12T18:07:19Z | 2026-12-12T18:15:09Z | 0 | STAGE w0 PASS |
| s0-r1 | 2026-12-13T05:27:27Z | 2026-12-13T05:38:12Z | 0 | STAGE s0 PASS |
| a1-r1 | 2026-12-13T05:38:12Z | 2026-12-13T05:42:40Z | 0 | STAGE a1 PASS |
| s1-r1 | 2026-12-13T05:42:40Z | 2026-12-13T05:54:39Z | 0 | STAGE s1 PASS |
| s2-r1 | 2026-12-13T05:53:36Z | 2026-12-13T05:54:51Z | 0 | STAGE s2 PASS |

## Coverage against the B200 reference (`reference/b200-reference.json`, weights)

All equal, no FINDING:

- **s0:** 543 passed, 0 skipped (B200 543 / 0); build PASS, `_C` in tree; fa4 available.
- **s1:** 17 gates, each PASS with the B200 count: row03 24, row06_07 17, row09 58, row10 204, row11_12 20, row13 19,
  row14 88, row15 14, row16 76, row17 68, row18 36, row19 24, row20 18, row26 24, row27 176, row28 54, row39 99.
- **a1:** rows 48, 49, 50 each PASS: reproducible in-process (2 repeats) and the two separate-process digests equal.
  Row 48 read real block 1. Digests are not compared with B200; real-weight digests are masked by `collect.py`.
- **s2:** 24 of 24 gated cells pass (B200 24).

## Reported, not gated (s2, `ws2.json`, the same on all 4 ranks)

- `strict-grad-vs-autograd` (layer 1): `SKIP cuda_oom` ("Tried to allocate 15.00 GiB").
- `strict-tp1-vs-golden`: layer 0 video max_abs 0.0625 (219,043 / 811,008 differ), audio 0.03125 (27,025 / 102,400);
  layer 1 video max_abs 1.699 (271,984 / 811,008), audio 0.03125 (27,316 / 102,400).
- `released-row-tp{1,2,4}` (`a_proj`): TP1 equal on both layers; TP2 max_abs 0.0156 / 0.0313 (38,305 / 38,295 of
  102,400 differ), TP4 0.0313 / 0.0313 (51,233 / 51,404), layer 0 / layer 1.

## collect.py

Run per stage with `RLK`, `OUT` and `VS3_WEIGHTS` set as in the runs. w0, a1, s1 and s2: exit 0, every file collected.
s0: exit 3, `pytest.log` refused (private residue) and not collected, as the README says for exit 3; it was not copied
by hand and `collect.py` was not changed. The other 12 files of s0 are collect.py's output. s0's numbers (543 passed,
0 skipped) are those of `s0-r1/verdict.txt`.
