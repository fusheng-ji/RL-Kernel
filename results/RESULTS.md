# Kimi-K3.1 item 17 strict DSA sparse attention forward: H100 results (2026-12-16)

Code `71d4a54bc`, handoff `0695470ff`. GPU: NVIDIA H100 (sm_90, capability (9, 0)), driver 580.178.04.
torch 2.13.0+cu130, CUDA 13.0. Op backend: `jit` (single `.cu` built by the loader; `rl_engine._C` not built).

| task | result | notes |
|---|---|---|
| S0 env + tests | 39 passed, 0 skipped | `env.txt`: capability (9, 0), `backend jit`; JIT build and 39 tests in about 1 min |
| S1 benchmark | strict checks true: 14 / 14 (nonabsorbed 7 / 7, absorbed 7 / 7) | strict max abs err vs FP64: nonabsorbed 3.168e-08, absorbed 2.538e-07; native baseline rows: nonabsorbed `row_alone_vs_batch` and `decode_equals_prefill` False, `bitwise_vs_strict` False in both layouts; no OOM (absorbed native at 512 rows ran) |

Launch: one card of a 4-GPU node next to another single-card job; `CUDA_VISIBLE_DEVICES` pointed at the idle card
(with `CUDA_DEVICE_ORDER=PCI_BUS_ID`), node-local `TORCH_EXTENSIONS_DIR` and `TMPDIR`. Bits are compared only with
the PyTorch golden run and the one-hot masked reference on the same GPU, never with B200.
