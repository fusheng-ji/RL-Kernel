# H100 results: RFC #1015 row 53, Editing-Mini full 24-layer gate (handoff `cd99b4492`), 2026-12-17

- **w53e** (login node, no token): `STAGE w53e PASS` (fetch rc 0, size + SHA-256 verified), about 3 min, 24 GB.
- **e53** (node-a, 1 x NVIDIA H100): `STAGE e53 PASS`, about 6 min. README commands and settings unchanged. No `FINDING` line.
- `collect.py` printed no `REFUSED`. The two `*-srun.log` / `w53e-r1.log` wrapper logs are added next to the collected folders.

```
GATE weights_verified PASS
GATE pytest_rc0 PASS
GATE pytest_count PASS 5 passed
GATE rep0.report_exists PASS
GATE rep0.rc0 PASS
GATE rep0.variant PASS editing-mini
GATE rep0.sm90 PASS NVIDIA H100
GATE rep0.all_layers PASS 24/24
GATE rep0.all_runs_pass PASS 8/8
GATE rep0.same_runs_as_reference PASS
GATE rep0.entries_compared PASS 6056
GATE rep1.report_exists PASS
GATE rep1.rc0 PASS
GATE rep1.variant PASS editing-mini
GATE rep1.sm90 PASS NVIDIA H100
GATE rep1.all_layers PASS 24/24
GATE rep1.all_runs_pass PASS 8/8
GATE rep1.same_runs_as_reference PASS
GATE rep1.entries_compared PASS 6056
GATE repeats.same_final_latents PASS
NOTE final-latent digests equal to the B200 reference: 0/8
NOTE gate seconds: 98.7, 97.3
NOTE load seconds: 59.7, 26.5
NOTE peak memory GiB: 48.2, 48.2
STAGE e53 PASS
```

H100 digests, gate seconds and peak memory are NOTE lines, never gated; H100 digests are not compared with B200 for a verdict.
