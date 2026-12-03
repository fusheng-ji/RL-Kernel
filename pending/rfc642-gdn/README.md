# RFC #642 Tasks 21-23: GDN operator evidence

- `b200-ops-8b7b055f1/`: operator commit 8b7b055f1 on one B200. Contains the prior-art survey
  (`gdn_prior_art.json`, `figs/`) and the test summary, including the identical-failure baseline
  check of `tests/ops` against upstream main 93384d0f5.
- `b200-qwen36-layers/`: Qwen3.6-35B-A3B GDN layers 0 and 1 on real weights, on one B200. Tree:
  6b10b90bd (layer check) + 8b7b055f1 (operators). Contains the per-layer reports and the test summary.
- `h100/`: the same checks on one H100. Tree 1a48beb2d = 6b10b90bd + c7094a661, the operators' head.
  Start with `SUMMARY.md`.
  - G1: tests.
  - G2: prior-art survey; SGLang and fla were not installed on this host.
  - G3: Qwen3.6 layers.

Bits are compared within each board, not across boards.

H100 charts (`h100/G2/figs/*.png`) were re-rendered from `h100/G2/gdn_prior_art.json` with the
survey's own `--plot` option (code at c7094a661). The PNGs that came back from the H100 run had been
through a text-mode copy: every non-UTF-8 byte, including the PNG signature byte, was replaced by
U+FFFD, so they could not be decoded. The JSON is unchanged.
