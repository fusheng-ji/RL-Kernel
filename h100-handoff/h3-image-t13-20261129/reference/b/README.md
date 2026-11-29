# T13-b reference (B200)

- `tree.txt`: `HEAD^{tree}` of `f0791a68643e52987254447753f7c028e4954aaa`. That is `4c4ac0d24` plus a test-only commit; the strict runs are at `4c4ac0d24`.
- `venv-vllm-omni-requirements.txt`: the full pinned list of the vLLM-Omni venv (`--no-deps` install).
- `b200-tp4te4/`: the H100 configuration (DiT TP4, text-encoder TP4) on B200.
  - `strict/{engine,replay}.json`: run at `4c4ac0d24`; the reference for step c.
  - `observe/engine.json`: run at `e4b8ac648`. The observe path is unchanged; the reference for step b.
- `b200-tp1-tp2-usp2/`: the strict arms on 1 GPU, Ulysses SP2 and DiT TP2 at `4c4ac0d24`, and observe on 1 GPU at `e4b8ac648`. These are context only; they do not fit on H100.
- `b200-memory-and-time.txt`: memory per GPU and times for every arm, before and after `4c4ac0d24`.
- `b200-pytest-new.txt`: the tests at `f0791a686` (20 passed). `b200-ext.txt`: the extension check at `4c4ac0d24`.
- `compare.json` files hold the engine-against-stack comparison. They are reported only and not rerun on H100.
