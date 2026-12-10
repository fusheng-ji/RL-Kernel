# K3.1 item 40 G0-G8 at the #1008 head (TP4, 1 x 4 H100) — results

| TAG | summary.txt verdict | strict-graph tok/s | notes |
|---|---|---|---|
| r1 | `K31_40_ALL_PASS` (G0-G8 true) | 1698.8 | 56 min, no memory fallback. `stage.log`: `pytest failed` (104 passed, 1 failed: `test_kimi_k31_sglang_contract_seams.py::test_input_logprobs_strict_are_ws2_per_chunk_in_order`, a CPU test; `torch.equal` false between the chunked and the full reference logprobs, section in `r1/pytest.log`). CPU GEMM probe on the same node and image: `r1/cpu-gemm-probe.txt`. |
