# Kimi-K3.1 sequence parallelism (RFC #924 item 35): B200 evidence

Measured at commit `7a2ef84b2` of the item 35 branch (`benchmarks/kimi_k31_sp_matrix.py`).

| Path | Content |
| --- | --- |
| `b200-1node/summary.json` | one node, 8 x B200, `--preset node1`: 162/162 strict runs bitwise vs the TP1 non-SP reference, controls, prior art, collective check, rejections, SP x CP layout cover |
| `b200-1node/run.log` | runner output (torch deprecation warnings removed) |
| `b200-1node/pytest.log` | `pytest tests/validation/distributed/test_k31_sp_matrix.py tests/validation/distributed/test_k31_tp_matrix.py`: 72 passed |
| `b200-2node/summary.json` | two nodes, 16 x B200, `--preset node2`: 148/148 strict runs bitwise; PP stage handoff across nodes |
| `b200-2node/run.log` | runner output |
| `charts/` | `sp-matrix-consistency.png`, `sp-matrix-controls.png`, `sp-matrix-latency-memory.png` (`benchmarks/plot_kimi_k31_sp_matrix.py` on both summaries) |

`nodes` in the summaries are node indices (0, 1). Per-rank tensors (`cells/*.pt`, 6 GB) are not
uploaded; the summaries hold their fingerprints and comparisons.
