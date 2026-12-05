# INK-56 Miles training-side strict binding on H100 (handoff `bc351bbec`), TAG r1

Code identity is in `M0/identity.txt` (image digest `sha256:0a106222...` = expected, Miles `1e1d3fe8...` = expected,
`miles_status []`, `rlk_status []`, `rlk_rl_engine_tree 651bc1ff5...` and `rlk_tests_tree aecc05256...` = expected,
`sglang 99f0be56153d55b79b08301543ab046583890ccc`; `sglang_status` lists the image's own `inkling2.py` change).
`image_digest.txt` is `<WORK>/runs/h0/image_digest.txt`. Weights: miles H1's `Inkling-2-Mini-bf16`, read only.

| Stage | Where / when (CET) | Result |
|---|---|---|
| **M0** | node-b card 1 (`in_step.sh`), 12-05 03:38-03:44 | rc 0, green: identities as above, `gpu NVIDIA H100 sm90 93 GiB`, seam roots from `rl_engine.integrations.orchestrators.miles.titan_models`, `train_env_vars forwards strict env: True`, `pytest` 49 passed, `pytest rc=0` |
| **M1** | node-b card 1, 03:44-03:49 | rc 0, green: tiny and real (v1, v2) `bit_mismatches` 0; real 4,308 tokens each, `max_abs` 0, nonfinite 0; tiny gradients finite |
| **M2** | both nodes (EP8 / FSDP2, arithmetic v2 = `strict_env.sh` default), 04:38-05:22 | **not green**, not a timeout: every arm ran (native, pass, native16, bound16, bound_real, parity; all rc 0), `stage rc=0`, `pipe rc=0`; `m2_gates.py`: `pass_bitwise_equal_native True`, `bound16_ok True`, `bound_real_ok True`, `bound16_finite True`, **`parity_bitwise False`**, `all_gates False`. Parity (`parity_bound16.json`, 16 samples, pack 1): 31,133 of 46,592 tokens bit-mismatched, `max_abs` 1.61, no nonfinite; it records `attention_backend reference`, `moe_backend reference`, `strict_evidence fallback_free False`. Whole run directory in `../../not-green-attempts/m2_ep8-r1/` (`job.out` = the job's output) |

Binary files (`*.pt`) copied byte for byte: sha256 equal to the originals, each loads with `torch.load`.
M2 was run from a login shell with the allocation's variables (`SLURM_JOB_ID`, `SLURM_JOB_NODELIST`, `SLURM_NNODES=2`,
`SLURM_JOB_NUM_NODES=2`), the head IP resolved there checked equal to the head node's own, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`;
before it the leftover check found our own `/dev/shm` files of ended steps, removed with the user's OK.
