# RFC #923 QW4-17: Qwen4-35B-A3B GDN in-place recurrent decode (B200 evidence)

One B200, torch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0. Paths are redacted to `<VENV>` and `<WT>`.

| Folder | What | Tree |
|---|---|---|
| `b200-layers/` | `tests/ops/linear_attn` (`tests.txt`, 130 passed, 1 skipped) and `qwen4_gdn_recurrent_decode_check.py` on GDN layers 0 1 2 4 5 6 8 9 10 (`layer*.json` / `.log`, `summary.txt`: every layer exit 0, `gates.all` true) | `626522112` (`commit.txt`) |
| `b200-tile-probes/` | why decode reuses the prefill binary: `tiles_vllm_timing` (V tile 4-128 x 1-4 warps vs the canonical BV32 one-warp launch, vLLM 0.33 packed decode, timing), `vllm_vs_tiles` (vLLM 0.33 FP32 state equals our kernel at BV4), `fma_variants` (explicit-FMA and no-FMA state updates per tile, CPU golden bit counts). Each `.py` is the script, run from the repo root with the tree on `PYTHONPATH` | `a0bd5c0c3` (`commit.txt`; the scripts patch tile globals or kernel source at runtime) |
| `b200-flashinfer/` | FlashInfer 0.7.2.post1 `gated_delta_rule_decode_pretranspose` vs `gated_delta_rule_decode_`: output and state bits, run to run, batch invariance (row alone vs batch of 8 / 64), timing on a 513-slot bank (`flashinfer_decode.py`; `<CACHE>` = FlashInfer's JIT cache) | `626522112` code (`commit.txt`) |
| `figs/` | PR charts and `make_figs.py` (`python make_figs.py ../b200-layers .`) | - |

Weights: `Qwen/Qwen4-35B-A3B` revision `849378c8db0d4537b7c6731738147378729d8920`, shards 31-33; hashes in each `layer*.json`.
