# `h3_image_runtime_adapter_vllm` (#884) at `f0791a686`, B200

`f0791a686` is `4c4ac0d24` (the engine DiT is released before the strict transformer loads) plus a test-only commit. The strict runs are at `4c4ac0d24`; the observe runs are at `e4b8ac648` (that path is unchanged). The first head's evidence and chart are in `../vllm-adapter-e4b8ac648/`.

- `b200-tp4te4/`: DiT TP4 with the text encoder at TP4. `strict/{engine,replay,compare}.json` at `4c4ac0d24`, `observe/{engine,compare}.json` at `e4b8ac648`.
- `b200-tp1-tp2-usp2/`: the strict arms on 1 GPU, DiT TP2 and Ulysses SP2 at `4c4ac0d24`, and observe on 1 GPU at `e4b8ac648`.
- `b200-memory-and-time.txt`: memory per GPU and times for every arm, before and after `4c4ac0d24`.
- `b200-pytest-new.txt`: the tests at `f0791a686` (20 passed). `b200-ext.txt`: the extension check at `4c4ac0d24`.
- `tree.txt`: `HEAD^{tree}` of `f0791a686`. `venv-vllm-omni-requirements.txt`: the pinned vLLM-Omni venv.

`compare.json` holds the engine-against-stack comparison (reported, not a gate).
