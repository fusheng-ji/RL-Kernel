# RFC #923 QW4-14: Qwen4-35B-A3B GDN projection layout and causal conv (B200 evidence)

One B200, torch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0. Paths are redacted to `<VENV>` and `<WT>`.

| Folder | What | Tree |
|---|---|---|
| `b200-layers/` | `tests/ops/linear_attn` (`tests.txt`, 110 passed, 1 skipped) and `qwen4_gdn_projection_conv_check.py` on GDN layers 0 1 2 4 5 6 8 9 10 (`layer*.json` / `.log`, `summary.txt`: every layer exit 0, `gates.all` true) | `ba5605d09` (`commit.txt`) |
| `b200-conv-tile-sweep/` | forward conv kernel, BLOCK_C 32-256 x 1-8 warps at 4096/16384 tokens x 8192/2048 channels: time and bitwise equality to the default tile (`sweep.json`, script `conv_fwd_sweep.py`) | `5bcc9860c` (the sweep sets the tile itself) |
| `figs/` | PR charts and `make_figs.py` (`python make_figs.py ../b200-layers ../b200-conv-tile-sweep/sweep.json .`) | - |

Weights: `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`, shards 31-33; hashes in each `layer*.json`.
