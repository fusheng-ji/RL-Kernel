# H100 handoff P4b: RMSNorm timing recheck for P4 (2026-12-09)

## Why

P4 (`results/P4/`) was green on every gate. One reported number stood out: under Triton 3.8.0, the shared RMSNorm at H 4096 BF16 took 0.038 → 0.066 ms forward and 0.034 → 0.061 ms backward, base → head (1.71x / 1.76x). No other case moved by more than 1.18x, and B200 showed nothing similar.

The kernel does not explain it:
- Cross-compiled for sm_90 under Triton 3.8.0, the head's forward and backward have no spills and no local memory.
- Their instruction counts (352 / 672) are no higher than under Triton 3.7.1 (368 / 680), where the same case is 1.10x.
- The GPU work for 256 × 4096 BF16 is a few microseconds.

The measurement may explain it instead:
- `sum_probe.py` times one call plus a synchronize, median of 20. At this size that is launch-bound: on B200, even back-to-back launches take 14–15 µs each, whatever the shape.
- P4 ran the four probes at once, four Python processes on one host, which compile kernels while the others time.
- On B200, that same concurrent layout makes single cases jump (one run: 1.33x on H 1536 FP32 forward, 1.04x in the other run). Each tree run alone moves no case by more than 5% (`reference/b200/`).

P4b reruns the RMSNorm timing on H100 two ways, to tell the kernel from the timing:
1. each tree alone, with GPU-event time;
2. P4's concurrent layout, twice.

## Code and environment

Nothing new to build or install. P4b reuses P4's four worktrees as P4 left them (`WB8` and `WH8` built), its two venvs, and P4's `sum_probe.py`.

| Variable | What |
|---|---|
| `WB7`, `WH7`, `WB8`, `WH8` | P4's worktrees: base `ea0528a87`, head `c0f48e085` (`p4b.sh` writes their commits to `trees.txt`) |
| `V`, `VO` | P4's venvs: Triton 3.7.1 + torch 2.13, Triton 3.8.0 + torch 2.14 |
| `P4_DIR` | P4's handoff folder `h100-handoff/rlk-triton-sum-20261208` (for `sum_probe.py`) |
| `THIS_DIR` | this folder |
| `OUT` | `<OUT>/P4b` |

## Hardware and time

One node with 4 idle H100. The alone stage uses GPU 0; the concurrent stage uses GPUs 0–3, as P4 did. On B200 the whole script took 77 s. Budget: one node, 30 minutes.

## Commands

```bash
export WB7=<WB7> WH7=<WH7> WB8=<WB8> WH8=<WH8> V=<V> VO=<VO>
export OUT=<OUT>/P4b THIS_DIR=<THIS_DIR> P4_DIR=<P4 handoff folder>
bash <THIS_DIR>/p4b.sh > <OUT>/P4b.log 2>&1
```

## Expected

- **Exits.** `exits.txt`: the four `alone-*` and the eight `concurrent*-*` lines read `exit=0`.
- **Trees.** `trees.txt`: `b7` and `b8` at `ea0528a87`, `h7` and `h8` at `c0f48e085`, all `dirty=0`.
- **Reported, not gates.** The answer is in `alone-h8.json` against `alone-b8.json`, case `h4096_bf16/fwd` and `/bwd`:
  - Within about 10% on both `gpu_us` and `host_us`: P4's 1.7x was the timing, not the kernel.
  - Clearly slower at the head, on `gpu_us` or across all 7 rounds of `host_us`: the kernel or its launch really costs more on SM90 under Triton 3.8.0. That is the finding.

  B200 alone (`reference/b200/alone-*.json`), `h4096_bf16` forward / backward: base 14.83 / 14.74 µs GPU, 21.2 / 22.3 µs host; head 15.18 / 14.94 µs GPU, 21.8 / 22.8 µs host.

  Also report whether the `concurrent*` runs repeat the 1.7x, in either run.

## Sending results back

Add `results/P4b/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include `P4b.log`, `exits.txt`, `trees.txt`, `gpus.txt`, and every `alone-*` and `concurrent*-*` `.json` and `.log`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file. Check that every JSON still parses. Push only that branch. No PR, no comment.
