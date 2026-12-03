# H100 results: H3 grid same bytes, round 2 (model rows, refiner pinned to math SDPA), handoff `8904df2f4` — **green**

Run 2026-12-03 in the 2 x 4 holder `<JOB_6>`, both nodes held by this job only. Trees: `A2` = `a35427b76`
(#889 + the fix), `B2` = `b96b7a106` (#889 + PR A + the fix), detached and clean before and after (every `status-*`
file empty). Each built strict in place on node-a (`_C inside this tree: yes`, `env-{A2,B2}.txt`). `<E>`, `<CKPT>`,
`<PROVIDER>` as in round 1; no NCCL variable set (`R1/nccl-env.txt` empty); nothing installed; no file changed.

| Step | Allocation | Result |
|---|---|---|
| R1 | 2 x 4 (node-a + node-b, 8 ranks, 4 per node, contiguous), 23:41-00:15 CET | 7 of 7 rows exit 0 (`R1/rows.txt`) |
| R2 | CPU (login node) | `check_canonical.py` `VERDICT repeat` on both trees; `compare_digests.py` `VERDICT byte-equal` |

## R1 (every `report.json`)

| Tree | Row | `refiner_sdpa` | `all_bitwise` |
|---|---|---|---|
| A2 | `tp4_cp2_s925_lora` | `math` | true |
| A2 | `tp4_cp2_sp_s928_lora` | `math` | true |
| A2 | `tp4_cp2_s928_lora` | `math` | true |
| B2 | `tp4_cp2_s925_lora` | `math` | true |
| B2 | `tp4_cp2_sp_s928_lora` | `math` | true |
| B2 | `tp4_cp2_s928_lora` | `math` | true |
| B2 | `inject_block` (control) | `math` | **false**, as required |

## R2

- `canonical-A2.txt`: every row `ranks 8, one-GPU results 1, grid results 1`; `VERDICT repeat`.
- `canonical-B2.txt`: every row (the control included) `ranks 8, one-GPU results 1, grid results 1`; `VERDICT repeat`.
- `compare.txt`: `tp4_cp2_s925_lora`, `tp4_cp2_s928_lora`, `tp4_cp2_sp_s928_lora`: 34,000 values over 8 ranks,
  **0 differ** each; `VERDICT byte-equal`.

So with the refiner pinned to math SDPA the one-GPU reference repeats on H100, grid == one GPU on every model row, and
PR A's model rows are byte-equal to #889's head. No `not-green-attempts/`.
