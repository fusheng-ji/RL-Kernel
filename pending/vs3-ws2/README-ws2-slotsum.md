# B200 reruns after the router slot_sum change (RFC #1015 rows 34-36)

#1044 head 22c34df17 and #1045 head d714a5e74: `tp_block.select_routes` renormalises
the top-8 weights with `ops.slot_sum` (the released CUDA order, from #1051), and the
#1045 router backward divides by the same `S`.

| Folder | Head | Run | Result |
|---|---|---|---|
| `b200-1x8-22c34df17/` | 22c34df17 | 1 node x 8 B200 | `gated_pass=True`, 14/14 |
| `b200-1x8-22c34df17-golden/` | 22c34df17 | 1 node x 8 B200, `--golden` | `gated_pass=True`, 14/14; strict-vs-golden reported |
| `b200-1x8-d714a5e74-golden/` | d714a5e74 | 1 node x 8 B200, `--golden` | `gated_pass=True`, 31/31; strict-vs-golden and strict-grad-vs-autograd reported |
| `b200-2x8-d714a5e74/` | d714a5e74 | 2 nodes x 8 B200, EP up to 16 | `gated_pass=True`, 48/48 |

Paths are masked (`<ENV>`, `<RLK>`, `<RUN>`, `<TMP>`).
