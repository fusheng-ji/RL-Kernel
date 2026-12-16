# H100 results: RFC #924 item 17 round 2, Kimi-K3.1 head-shared DSA sparse forward (handoff `ca696ac2d`, code `945311ae5`), 2026-12-16

GPU: NVIDIA H100 (sm_90), one card of node-b. torch 2.13.0+cu130, CUDA 13.0. Op built by JIT (`backend jit`); nothing installed.

| Task | Result | Notes |
|---|---|---|
| S0 | 44 passed, 0 skipped, 0 failed | capability (9, 0), `backend jit`; includes `test_head_shared_layouts` and `test_head_shared_token_chunks`; 1.5 min |
| S1 | strict checks 14 / 14 True | nonabsorbed and absorbed: bitwise vs golden (same GPU), bitwise vs masked reference, row alone vs batch, shuffled, doubled, run to run, decode = prefill; max abs err vs fp64 3.168e-08 / 2.538e-07; `native` rows are the baseline (some `False`, as allowed); 1.5 min |

Timings (ms, H100; not gated):

| layout | tokens | strict | native |
|---|---:|---:|---:|
| nonabsorbed | 1 | 0.418 | 0.152 |
| nonabsorbed | 16 | 0.596 | 0.466 |
| nonabsorbed | 128 | 1.726 | 3.389 |
| nonabsorbed | 512 | 6.684 | 13.407 |
| absorbed | 1 | 0.085 | 0.213 |
| absorbed | 16 | 0.205 | 0.332 |
| absorbed | 128 | 1.495 | 0.808 |
| absorbed | 512 | 5.554 | 2.857 |

Bits are compared only with the PyTorch golden on the same GPU and the masked reference, never with B200 bits.
Clean tree before and after; GPU idle at start. No OOM.
