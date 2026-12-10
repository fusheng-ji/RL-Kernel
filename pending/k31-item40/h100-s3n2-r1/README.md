# K3.1 item 40: ledger fix on H100, 2 nodes (S3N2 r1)

Row 54's multi-update harness (#1062) on 2 x 4 H100 (SM90), with the item 40 SGLang
strict package at `c81bf5a01` (the ledger fix `57923ab32`). Handoff code `c92436320`.

- Cell `n2-l13-strict-sc-u3`: 13 layers, score centering, trainer TP8/EP8, rollout TP8
  across both nodes, strict arm, 3 weight updates, SGLang weights region released and
  resumed with the base host copy off (`lora_base_cpu_backup: false`).
- Verdict `K31_40_S3N2_PASS` (`summary.txt`, `gates.json`).
- `ledger_intact`: on all 8 rollout ranks, 19 ledger readbacks, forwards 1 -> 6,928
  monotonic, `resets` 0, last verdict ok.
- `readback_strict`: `arith: v3`, complete, fallback free, all nine seams bound.
- 3/3 updates valid, every rollout on the trainer's policy (lag 0) on 8 ranks, checker
  accepted, score-centering gate pass.
