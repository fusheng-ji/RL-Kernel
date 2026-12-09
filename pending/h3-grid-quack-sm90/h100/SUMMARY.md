# H3 grid base GEMMs on quack, same bytes on Hopper? 1 x 4 H100 (2026-12-09)

One node (<CLUSTER> node-a), 4 x H100, one Slurm step per stage. Tree `<RLK6>` = `1196b3409` (rlk-srs), `HW100` `fb358aba9`,
site file = `site-srs.env` plus `RL_KERNEL_H3_BASE_GEMM=quack` and its own vLLM / Triton cache directories
(`Q3/Q3-cache-env.txt`). Times CET; `times.txt` has them in UTC.

| Task | Time | Result |
|---|---|---|
| Q0 environment | 21:12 | torch 2.14.0+cu130, triton 3.8.0, quack-kernels 0.6.5, nvidia-cutlass-dsl 4.8.0, apache-tvm-ffi 0.1.11, einops 0.8.2, NVIDIA H100 (9, 0), `backend quack`; Q0b not needed (nothing installed) |
| Q1 kernel check | 21:12-21:13 | pytest 13 passed, 1 deselected, no skip; shapes: 336 cases, 0 mismatched, 0 errors, `quack_not_as_expected` 0, `quack_calls` 276, `all_bitwise` true |
| Q2 grid profile, TP4 forward | 21:13-21:16 | both exit 0; forward wall median 0.345 s (Triton) vs 0.260 s (quack); rank 0 "gemm + lora" 276.6 ms vs 198.5 ms; quack names with `Sm90`: 8 (quack), 0 (Triton); peak 18.5 GiB per GPU in both |
| Q3 H1 with quack | 21:16-21:23 | engine and canonical exit 0, `pass` true; `calls/*` sha256 = G1 / H1r2 (call0 `fb32878c2ac26cf3...`, call1 `5ad6ebcb4701ec98...`), video and audio bitwise per call; peak 47,645 MiB per GPU (H1r2 47,645); engine s: A alone 21.48, B alone 11.16, A+B 20.77 (H1r2 24.77 / 16.83 / 31.28) |
| Q4 generation benchmark, `TAG=q4quack` | 21:23-21:50 | gen_bench exit 0, no `RuntimeError` about `RL_KERNEL_H3_BASE_GEMM`; median s per request: rlk 768p 24.998, omni-stock 768p 21.784, rlk g6 2.343, omni-stock g6 2.108 |
| Q5 parallel suites with quack | 21:50-22:16 | 505 passed, 2 skipped (round 1 with Triton: 505 passed, 2 skipped) |

## Q4 node

Q4 ran on <CLUSTER> node-a, the node of round 1's H2 (`TAG=h2srs`, Triton), not on the node of round 2's H2r2. Same node,
median s per request, Triton (round 1 H2) -> quack (Q4):

| Arm | Shape | Triton, round 1 H2 | quack, Q4 |
|---|---|---|---|
| rlk | 768p | 48.847 | 24.998 |
| omni-stock | 768p | 21.87 | 21.784 |
| rlk | g6 | 2.956 | 2.343 |
| omni-stock | g6 | 2.104 | 2.108 |

## Notes

- `Q3/calls/` is not included; its sha256 are in `Q3/Q3-calls-sha256.txt`. No `.pt` in this folder.
- No stage failed; there is no `not-green-attempts/`.
- `outs/` holds the Q4 `.out` file; the job id in its name is replaced.
