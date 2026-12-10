# K3.1 item 40: G0-G8 on H100 at the PR head (r1)

The item 40 strict SGLang check (`scripts/kimi_k31_sglang_strict_run.sh`, `TP=4 LAYERS=4`,
`ARITH=v3`) on 1 x 4 H100 (SM90, 94 GB), in the Miles Kimi-K3.1 image (`IMAGE_IDENTICAL`).
Code: handoff `14aaf3ee8` = PR head `c81bf5a01` plus the handoff folder.

- Verdict `K31_40_ALL_PASS`: G0-G8 true (`summary.txt`, `gates.json`), 56 min, no memory fallback.
- G3: 81,580 captured calls over the nine seams, 0 mismatched. G4: the recompute rejects the
  `noop_control` calls on every seam. G5: 0 of 5,148 (layer, slot) step pairs per rank.
- G8 (gated, strict graph): 0 survivor values differ at both shrink positions. Ungated: strict
  eager 10 / 9 of 360 one ulp apart (the batch really shrinks in eager mode; a batch-size
  dependent kernel outside the bound seams).
- Readback: 4 ranks per server, `tp.size` 4, capability 9.0, `arith: v3`, complete, fallback
  free, `ledger.resets` 0.
- Unit tests: 104 passed, 1 failed: `test_input_logprobs_strict_are_ws2_per_chunk_in_order`, a
  CPU test whose reference used one 6-row matmul while SGLang computes the logits in 3-row
  chunks. On this host's CPU (AMD EPYC 9254) the two differ by 1.07e-6 even on one thread
  (`cpu-gemm-probe.txt`). The test is fixed in `42c212814`; the seam is unchanged.
- Throughput (16 x 128 tokens): native graph 1,934 tok/s, strict graph 1,699, native eager
  1,084, strict eager 942.
