# Vidu S3 (RFC #1015) round 2 on H100: S2 rerun

Handoff `handoff/h100-vs3-rfc1015-r2-20261208` at `77df5382b`; `<RLK>` = a new detached worktree at that commit
(`git log -2` second line: `Merge branch 'vs3/ws2' into vs3/handoff-next`), clean before and after (`tree_before.txt` /
`tree_after.txt` empty). Round 1's `<RLK>` was not touched. Scripts: the handoff's `stage.sh` and `collect.py`, unchanged.

- **GPU:** NVIDIA H100 (94 GB), driver 580.178.04, CUDA 13.0; node-b of the same 2 x 4 allocation as round 1.
- **Environment:** as round 1: torch 2.13.0+cu130, Triton 3.7.1, cc 9.0, the same two-line `torchrun` wrapper
  (`python -m torch.distributed.run` in the same env). Nothing installed. No NCCL variables.
- **Placement:** S2 only, `GPUS=0,1,2,3`, `TAG=r2`, one step holding node-b's 4 GPUs. Ran once; no exit 96.
- **collect.py:** refused nothing, but left the environment's path in 4 lines of `s2-r2/run.log` (torch's
  `FutureWarning` lines, as `<HOME>/...` with the env's directory name). That prefix was replaced by hand with `<ENV>`;
  every other file is collect.py's output unchanged.

| Stage | Start (UTC) | End (UTC) | stage.sh exit | rc.txt | Verdict |
|---|---|---|---|---|---|
| s2-r2 | 2026-12-09T03:48:04Z | 2026-12-09T03:49:04Z | 0 | ws2 rc=0 | STAGE s2 PASS |

## verdict.txt (s2-r2)

```
ws2: gated 24/24, gated_pass=True
STAGE s2 PASS
```

## Reported, not gated (`ws2.json`, identical on all 4 ranks)

- `strict-grad-vs-autograd` (layer 1): `SKIP cuda_oom` ("Tried to allocate 15.00 GiB"), as expected.
- `strict-tp1-vs-golden`: layer 0 video max_abs 0.0625 (219,043 / 811,008 differ), audio 0.03125 (27,025 / 102,400);
  layer 1 video max_abs 1.699 (271,984 / 811,008), audio 0.03125 (27,316 / 102,400). Caption rows in `ws2.json`.
- `released-row-tp{1,2,4}` (`a_proj`): TP1 equal on both layers; TP2 max_abs 0.0156 / 0.0313 (38,305 / 38,295 of
  102,400 differ), TP4 0.0313 / 0.0313 (51,233 / 51,404), layer 0 / layer 1.
