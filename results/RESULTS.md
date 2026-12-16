# H100 results: RFC #1015 row 54, full 29-layer Avatar-Pro gate (handoff `abd61606`), 2026-12-16

| Stage | Verdict | Notes |
|---|---|---|
| w54 | `STAGE w54 PASS` | 59 files, 247.4 GiB, size + SHA-256 verified, public, no token; 2212 s |
| f54 | `STAGE f54 PASS` | one node (node-a), 4 x H100, REPEATS=2; weights verified, pytest 16 passed |

f54, per repeat: rc 0, compute capability 9.0, 4 cards, 29 / 29 blocks (8 / 7 / 7 / 7), 8 / 8 runs pass,
11640 compared entries, single-threaded autograd, the same runs as the B200 reference; the two repeats agree on
every final-latent digest (`repeats.same_final_latents PASS`). No `FINDING`, no out of memory.

NOTE (not gated): final-latent digests equal to the B200 reference 0 / 8; gate seconds 434.7 / 418.6; load
seconds 384.4 / 119.1; peak memory per card 74.5 / 71.5 / 71.5 / 71.2 GiB in both repeats (B200: 74.5 / 71.5 /
71.5 / 71.2).

Launch: stage.sh of the handoff unchanged, inside one Slurm step on a node already held (4 GPUs, all CPUs, all host
memory, step time 70 min), the H100 RL-Kernel env of the earlier rounds (torch 2.13.0+cu130, Triton 3.7.1).
A first f54 attempt did not start stage.sh (the wrapper's `env` was not executable on the node, exit 13, no GPU
work, no run directory); the relaunch used `/usr/bin/env`, nothing else changed.

`collect.py` printed `REFUSED (private residue, file not copied)` for `f54-r1/row54-rep0.log` and
`f54-r1/row54-rep1.log` (3 private values each). They are not included and were not edited by hand; their
results are in `row54-rep0.json` / `row54-rep1.json`, `rc.txt` and `verdict.txt`.
