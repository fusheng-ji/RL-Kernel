# K3.1 item 40: ledger fix on H100 (L4O r1)

Row 54's multi-update harness (#1062) on 1 x 4 H100 (SM90), with the item 40 SGLang
strict package at `c81bf5a01` (the ledger fix `57923ab32`). Handoff code `c92436320`.

- Cell `l4-strict-off-u3`: 4 layers, trainer TP4/EP4, rollout TP4, strict arm, 3 weight
  updates, SGLang weights region released and resumed with the base host copy off
  (`lora_base_cpu_backup: false`).
- Verdict `K31_40_L4O_PASS` (`summary.txt`, `gates.json`).
- `ledger_intact`: on every rollout rank, 19 ledger readbacks, forwards 1 -> 6,928
  monotonic, `resets` 0, last verdict ok.
- `readback_strict`: `arith: v3`, complete, fallback free, all nine seams bound.
- 3/3 updates valid, every rollout on the trainer's policy (lag 0), checker accepted.
