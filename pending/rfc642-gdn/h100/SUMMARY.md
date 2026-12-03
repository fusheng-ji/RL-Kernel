# H100 results: RFC #642 GDN operators, Tasks 21–23 (handoff `0dd0d7e9c`, tree `1a48beb2d`)

Hardware: one NVIDIA H100 (GPU 0) of node-a of `<JOB_6>`, inside a node step that held all 4 GPUs, so no other task
shared the node or the card. Environment `<E1>` from the earlier rounds, nothing installed: torch 2.13.0+cu130,
CUDA 13.0, Triton 3.7.1, vLLM 0.30.0, transformers 5.13.1, safetensors 0.8.0 (`env.txt`); no SGLang and no fla in it.
Code: detached clean worktree at `1a48beb2d`; `git status --porcelain --untracked-files=no` empty before and after
(`status-before.txt`, `status-after.txt`). Weights: `Qwen/Qwen3.6-35B-A3B` at `345d467b…`, index and shards 1/2 equal
to the manifest's sha256 (`weights.sha256`). miles at `65feb4a6…` through `MILES_SRC` (read only). Ran 12-03.

| Gate | Result |
|---|---|
| **G1** tests | `241 passed` in 58 s, 0 failed, 0 skipped (`G1/tests.txt`); vLLM 0.30.0 is present, so the vLLM agreement test ran |
| **G2** survey | `rlk_canonical` (recurrence) and `rlk` (conv) true in all four bitwise columns: `eq_rlk_*`, `batch_invariant`, `chunk_invariant`, `prefill_equals_decode` (and conv `decode_eq_rlk_out`); `exit=0`, `plot exit=0` |
| **G3** Qwen3.6 layers 0 and 1 | both layers: `index_sha256_matches_manifest`, `layout_ok`, all 9 bitwise entries true, `miles_group_major_matches.qkv_rows_bitwise` true; `tests/models/qwen3_5_moe` `3 passed` |

Reported, not gates:
- **G2 recurrence, `rlk_canonical`:** max error vs FP64 output 2.2e-4, state 9.6e-8 (B200 the same); 14.9 ms for
  1x4096 tokens, 4.26 ms for 16x512, 0.76 ms for 128x1 decode (B200 8.9 / 2.7 / 0.36 ms). Equal to vLLM packed decode
  and to vLLM fused_recurrent + gates in every column, as on B200. `rlk_kernel_beta_rounded_survey` differs from
  `rlk` in 29.5 % of outputs (BF16-rounded beta).
- **G2 conv, `rlk`:** max error 3.4e-2; 0.82 ms for a 4096-token prefill, 1.30 ms for a 128x1 decode (B200 0.55 /
  0.75 ms). vLLM `conv1d_fn` + update: equal to `rlk` at prefill, but not chunk-invariant, decode differs and prefill
  differs from decode, as on B200 ("fla and vLLM differ").
- **G2 rows that are `error`:** the SGLang rows (`sglang_packed_decode`, both SGLang conv rows) and the fla rows
  (`fla_fused_recurrent_miles_gates`, `fla_chunk_miles_gates`, `fla_causal_conv1d_miles`): `ModuleNotFoundError`,
  because `<E1>` has neither package (the README allows this).
- **G3 relative error vs FP64:** RL-Kernel 0.45 % / 0.68 % (layers 0 / 1), HF 0.48 % / 0.77 % (B200: RL-Kernel
  0.45 % / 0.68 %, HF 0.43 % / 0.70 %).

No `not-green-attempts/`: nothing failed or was rerun.
