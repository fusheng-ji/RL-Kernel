# K3.1 item 40: G0-G8 on H100 at 13 layers, one TP8 engine over 2 x 4 H100 (r1)

The item 40 strict SGLang check (`scripts/kimi_k31_sglang_strict_run.sh`, `TP=8 LAYERS=13`,
`NNODES=2`, `ARITH=v3`) on two nodes of 4 H100 (SM90, 94 GB): one SGLang engine, TP8 across
both nodes. Miles Kimi-K3.1 image. Code: handoff `90a5eff2d` = PR head `42c212814` (`rl_engine/`,
`csrc/`, `setup.py` unchanged) plus the multi-node harness and the handoff folder. Fixture:
the release config cut to 13 layers (10 KDA, 3 DSA), as in the B200 13-layer run.

13 layers need 87.3 GiB of weights per GPU at TP8, so the servers run with
`--mem-fraction-static 0.96 --max-total-tokens 32768` and `SGLANG_LOGPROB_CHUNK_SIZE=256`
(every server alike; launch in `launch.txt`). The smaller logprob chunks and KV pool change
the call counts per seam a little against the one-node B200 run.

- Verdict `K31_40_N2_ALL_PASS`: G0-G8 true (`summary.txt`, `gates.json`), 211 min, r1 only,
  no memory fallback.
- G0: the update changes 7,539 / 7,513 / 7,513 of 7,847 prefill logprobs (native / strict
  graph / strict eager).
- G1, G6: inside the DSA window 0 of 6,895 solo prefill and 0 of 128 solo decode logprobs
  differ, before and after the update.
- G3: 530,184 captured calls over the nine seams, 0 mismatched (rmsnorm 184,320, attn_res
  106,496, situ_glu 53,248, router_top16 49,152, kda / kda_conv / kda_norm 40,960 each,
  dsa_topk 9,312, logp 4,776). G4: the recompute rejects 244,977 of 530,160 `noop_control`
  calls.
- G5: 0 of 17,140 (layer, slot) step pairs on each of the 8 ranks.
- G7: 80 tokens per strict server; the 16 greedy candidates equal the returned logprobs bit
  for bit.
- G8: 0 of 360 survivor values differ at both shrink positions on all four servers, strict
  eager included.
- Readback: 8 ranks per capture server (4 per node, 8 distinct process ids, `pids.txt`),
  `tp.size` 8, `arith: v3`, `complete` and `fallback_free`, `ledger.resets` 0.
- Unit tests: 106 passed (`pytest.log`).
- Throughput (16 x 128 tokens, all-reduce across the two nodes): native graph 866 tok/s,
  passthrough 865, strict graph 724, native eager 394, strict eager 321.

Collected with the handoff's `collect.py`, which redacts paths, names and addresses and refuses
on any residue (gzip included).
