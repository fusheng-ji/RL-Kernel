# H100 diagnostic: bisect the staged reduce-scatter's H1 mismatch, 1 x 4 H100 (2026-12-09)

## Why

`1196b3409` (the staged reduce-scatter) fails H1 on H100: the 4-GPU 768p rollout's outputs change (call0 video
max |diff| 0.178 against the one-GPU replay, which is unchanged). The previous diagnostic (`D1`, results
`d8fd999f6`) showed the staged reduce-scatter itself bitwise equal to the old one on H100 at this exact shape,
alone. On B200 the rollout passes on `1196b3409` with the H100 base-GEMM program too
(`RL_KERNEL_H3_BASE_GEMM=triton`, the 4-GPU rollout and the one-GPU replay pass). So the mismatch appears only
inside the H100 rollout. This round reruns H1 with one switch at a time.

`<RLK7>` = RL-Kernel `596951576` = `1196b3409` plus a diagnostic-only switch, `RL_KERNEL_H3_STAGED_RS`, read once
at import (`parallel.py`):

| Value | What the row-parallel reductions do | If H1 passes with it |
|---|---|---|
| `off` | the old path (sum materialized, `sp_scatter` / `all_reduce`), in the new call order | the staged path is the cause, not the call order |
| `sync` | the staged path with a device sync and a TP-group barrier around every reserve, fill and reduce | a race between ranks or streams |
| `copy` | the staged path, the sum written into a plain tensor and copied into the staging payload | the payload's writes by the kernel's own stores |
| `on` | the staged path as in `1196b3409` (the default) | (control: H1 should fail as before) |

**B200 (2026-12-09, `596951576`, Triton base GEMMs as on H100):** H1 with `off`, `sync` and `copy` each passes
(peak MiB per GPU: `off` 49,348 as `7f2969e80`, `sync` and `copy` 48,316 as `1196b3409`: the switch takes effect).

No C++ change since `1196b3409`. The switch is not for a PR.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **B0** | build `<RLK7>`, environment check (as H0) | 4 H100, node-a | 10-15 min |
| **B1** | H1 with `RL_KERNEL_H3_STAGED_RS=off` | 4 H100, node-a, exclusive | 15-40 min |
| **B2** | H1 with `RL_KERNEL_H3_STAGED_RS=sync` | 4 H100, node-a, exclusive | 15-40 min |
| **B3** | H1 with `RL_KERNEL_H3_STAGED_RS=copy` | 4 H100, node-a, exclusive | 15-40 min |
| **B4** (if time) | H1 with `RL_KERNEL_H3_STAGED_RS=on` (the control) | 4 H100, node-a, exclusive | 15-40 min |

Order: B0, B1, B2, B3, then B4. Each B runs whatever the others gave; a run over 60 min is a hang (keep its logs,
go on).

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-staged-rs-bisect-20261209
git worktree add --detach <RLK7> FETCH_HEAD~1          # = 596951576
git show FETCH_HEAD:h100-handoff/h3-staged-rs-bisect-20261209/README.md > <OUT>/README-bisect.md
```

B0 is H0 with `<RLK7>` in place of `<RLK6>`, output `<OUT>/B0/`; the same gate (`_C` inside `<RLK7>`, both
`hasattr` true).

## B1-B4

H1's commands exactly, with `<RLK7>`, the switch exported, and `<OUT>/B<n>` as the output (logs
`B<n>-engine.log`, `B<n>-canonical.log`, `B<n>-rc.txt`, `B<n>-smi.csv`):

```bash
cd <RLK7>
export PYTHONPATH=<RLK7> HF_HUB_OFFLINE=1 KERNEL_ALIGN_USE_FAST_MATH=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR=<a short node-local directory>
export RL_KERNEL_H3_STAGED_RS=off                     # B1; sync for B2, copy for B3, on for B4
# then H1's engine command (--out <OUT>/B1) and canonical command (--out <OUT>/B1), unchanged
```

**Report per B:** both exits; the canonical `"pass"`; for each call `video_bitwise`, `audio_bitwise`,
`video_digest`, `max_abs_video`; the peak MiB per GPU; and whether the engine's `calls/*` sha256 equal G1's
(uneven-SP round) or H1's. Not bitwise is a result here, not a failure: keep everything and go on.

## Return

Branch `handoff/h100-h3-staged-rs-bisect-results-20261209`: `B0/`, `B1/` ... `B4/` (`engine.json`, the canonical
report, the four logs; not `calls/`), the sha256 lists of every B's `calls/*`, the `.out` files, and a
`SUMMARY.md` with one line per task. Redacted as round 1.
