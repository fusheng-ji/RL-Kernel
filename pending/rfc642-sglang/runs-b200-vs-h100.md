# Per-run results, B200 vs H100

Same 19 runs, same 4-layer slice (sha256 `c407f1df…`), SGLang `sglang-miles` `297e54fd`.
B200: adapter `f9e74e5c0`. H100: adapter `3a1675b4a` (no runtime change after `f9e74e5c0`), round 2,
Triton attention. Forwards: 48 workload forwards; B200 counts 49 because SGLang's FlashInfer
TRT-LLM MoE runner autotunes with one extra forward at startup (H100 uses Triton fused MoE).

| Run | Board | Result | Forwards per rank | Readback (sites) | RoPE shadow = SGLang fused (q, k, gate calls) | Capture = SGLang sampler (rows, max abs diff) | Capture, TP ranks identical | Request 0 alone = in batch (rows) | Batch rerun bitwise (rows) | SGLang GDN extend kernel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tp1-observe | B200 | pass | 49 | clean (59) | – | 0/144 (0.0297) | – | 16/16 | 64/64 | TritonGDNKernel |
| tp1-observe | H100 | pass | 48 | clean (59) | – | 0/144 (0.0288) | – | 0/16 | 64/64 | FlashInferGDNKernel |
| tp1-observe-image-sglang | B200 | refused: source digest not validated |  |  |  |  |  |  |  |  |
| tp1-observe-image-sglang | H100 | refused: source digest not validated |  |  |  |  |  |  |  |  |
| tp1-observe-nooverlap | B200 | pass | 49 | clean (59) | – | 0/144 (0.0296) | – | 16/16 | 64/64 | TritonGDNKernel |
| tp1-observe-nooverlap | H100 | pass | 48 | clean (59) | – | 0/144 (0.0288) | – | 0/16 | 64/64 | FlashInferGDNKernel |
| tp1-observe-noradix | B200 | pass | 49 | clean (59) | – | 0/144 (0.0296) | – | 16/16 | 64/64 | TritonGDNKernel |
| tp1-observe-noradix | H100 | pass | 48 | clean (59) | – | 0/144 (0.0288) | – | 0/16 | 64/64 | FlashInferGDNKernel |
| tp1-observe-splitproj | B200 | pass | 49 | clean (59) | – | 0/144 (0.0297) | – | 16/16 | 64/64 | TritonGDNKernel |
| tp1-observe-splitproj | H100 | pass | 48 | clean (59) | – | 0/144 (0.0288) | – | 0/16 | 64/64 | FlashInferGDNKernel |
| tp1-partial | B200 | pass | 49 | clean (61) | 42/49, 47/49, 49/49 | 0/144 (0.0297) | – | 16/16 | 64/64 | TritonGDNKernel |
| tp1-partial | H100 | pass | 48 | clean (61) | 39/48, 46/48, 48/48 | 0/144 (0.0301) | – | 0/16 | 64/64 | FlashInferGDNKernel |
| tp1-partial-gdn | B200 | pass | 49 | clean (61) | 39/49, 46/49, 49/49 | 0/144 (0.0297) | – | 4/16 | 64/64 | TritonGDNKernel |
| tp1-partial-gdn | H100 | pass | 48 | clean (61) | 37/48, 48/48, 48/48 | 0/144 (0.0300) | – | 16/16 | 64/64 | FlashInferGDNKernel |
| tp1-partial-gdn-nooverlap | B200 | pass | 49 | clean (61) | – | 0/144 (0.0297) | – | 4/16 | 64/64 | TritonGDNKernel |
| tp1-partial-gdn-nooverlap | H100 | pass | 48 | clean (61) | – | 0/144 (0.0300) | – | 16/16 | 64/64 | FlashInferGDNKernel |
| tp1-strict | B200 | refused at install (16 families named) |  |  |  |  |  |  |  |  |
| tp1-strict | H100 | refused at install (16 families named) |  |  |  |  |  |  |  |  |
| tp1-strict-gdn | B200 | refused at install (12 families named) |  |  |  |  |  |  |  |  |
| tp1-strict-gdn | H100 | refused at install (12 families named) |  |  |  |  |  |  |  |  |
| tp2-observe | B200 | pass | 49/49 | clean (59) | – | 0/144 (0.0305) | yes | 0/16 | 64/64 | TritonGDNKernel |
| tp2-observe | H100 | pass | 48/48 | clean (59) | – | 0/144 (0.0294) | yes | 16/16 | 64/64 | FlashInferGDNKernel |
| tp2-observe-nooverlap | B200 | pass | 49/49 | clean (59) | – | 0/144 (0.0304) | yes | 0/16 | 64/64 | TritonGDNKernel |
| tp2-observe-nooverlap | H100 | pass | 48/48 | clean (59) | – | 0/144 (0.0294) | yes | 16/16 | 64/64 | FlashInferGDNKernel |
| tp2-observe-noradix | B200 | pass | 49/49 | clean (59) | – | 0/144 (0.0304) | yes | 0/16 | 64/64 | TritonGDNKernel |
| tp2-observe-noradix | H100 | pass | 48/48 | clean (59) | – | 0/144 (0.0294) | yes | 16/16 | 64/64 | FlashInferGDNKernel |
| tp2-observe-splitproj | B200 | pass | 49/49 | clean (59) | – | 0/144 (0.0305) | yes | 0/16 | 64/64 | TritonGDNKernel |
| tp2-observe-splitproj | H100 | pass | 48/48 | clean (59) | – | 0/144 (0.0294) | yes | 16/16 | 64/64 | FlashInferGDNKernel |
| tp2-partial | B200 | pass | 49/49 | clean (61) | 47/49, 49/49, 49/49 | 0/144 (0.0305) | yes | 0/16 | 64/64 | TritonGDNKernel |
| tp2-partial | H100 | pass | 48/48 | clean (61) | 46/48, 48/48, 48/48 | 0/144 (0.0294) | yes | 16/16 | 64/64 | FlashInferGDNKernel |
| tp2-partial-gdn | B200 | pass | 49/49 | clean (61) | 45/49, 49/49, 49/49 | 0/144 (0.0298) | yes | 0/16 | 64/64 | TritonGDNKernel |
| tp2-partial-gdn | H100 | pass | 48/48 | clean (61) | 41/48, 48/48, 48/48 | 0/144 (0.0293) | yes | 16/16 | 64/64 | FlashInferGDNKernel |
| tp2-partial-gdn-nooverlap | B200 | pass | 49/49 | clean (61) | – | 0/144 (0.0298) | yes | 0/16 | 64/64 | TritonGDNKernel |
| tp2-partial-gdn-nooverlap | H100 | pass | 48/48 | clean (61) | – | 0/144 (0.0293) | yes | 16/16 | 64/64 | FlashInferGDNKernel |
| tp2-strict | B200 | refused at install (17 families named) |  |  |  |  |  |  |  |  |
| tp2-strict | H100 | refused at install (17 families named) |  |  |  |  |  |  |  |  |
| tp2-strict-gdn | B200 | refused at install (13 families named) |  |  |  |  |  |  |  |  |
| tp2-strict-gdn | H100 | refused at install (13 families named) |  |  |  |  |  |  |  |  |
