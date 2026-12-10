# K3.1 item 40: G0-G8 on B200 at 13 layers, TP8, at the PR head

The item 40 strict SGLang check (`scripts/kimi_k31_sglang_strict_run.sh`, `TP=8 LAYERS=13`,
`ARITH=v3`) on 1 x 8 B200 (SM100). Code: `c81bf5a01`, the PR head before the CPU-test fix
`42c212814` (test only). Fixture: the release config cut to 13 layers (10 KDA, 3 DSA).
It reruns the 13-layer column, last run at `5f5173f1a` (before top-k, the pad-row fix and
G7 / G8).

- G0-G8 true (`gates.json`), 3 h 10 min.
- G0: the update changes 7,486 / 7,459 / 7,459 of 7,847 prefill logprobs (native / strict
  graph / strict eager).
- G1, G6: inside the DSA window 0 of 6,895 solo prefill and 0 of 128 solo decode logprobs
  differ, before and after the update.
- G3: 526,448 captured calls over the nine seams, 0 mismatched, no required group missing.
  G4: the recompute rejects the `noop_control` calls on every seam.
- G5: 0 of 17,120 (layer, slot) step pairs on each of the 8 ranks.
- G7: 80 tokens per strict server; the 16 greedy candidates equal the returned logprobs bit
  for bit.
- G8: 0 of 360 survivor values differ at both shrink positions on all four servers, strict
  eager included.
- Readback: 8 ranks per server, `tp.size` 8, `arith: v3`, last line `complete` and
  `fallback_free`, `ledger.resets` 0 on all 9,392 readbacks (`ledger-resets.txt`).
- Native vs native repeat: 632 of 7,847 solo prefill logprobs differ, all past the window.
- Unit tests: 105 passed (`pytest.log`).
- Throughput (16 x 128 tokens): native graph 2,303 tok/s, passthrough 2,317, strict graph
  1,498, native eager 616, strict eager 481.

Collected with the G0-G8 H100 handoff's `collect.py` (`f1e346623`), which redacts paths,
names and addresses and refuses on any residue (gzip included).
