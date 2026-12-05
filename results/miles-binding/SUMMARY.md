# INK-56 Miles training-side strict binding on H100 (handoff `bc351bbec`), TAG r1

Code identity is in `M0/identity.txt` (image digest `sha256:0a106222...` = expected, Miles `1e1d3fe8...` = expected,
`miles_status []`, `rlk_status []`, `rlk_rl_engine_tree 651bc1ff5...` and `rlk_tests_tree aecc05256...` = expected,
`sglang 99f0be56153d55b79b08301543ab046583890ccc`; `sglang_status` lists the image's own `inkling2.py` change).
`image_digest.txt` is `<WORK>/runs/h0/image_digest.txt`. Weights: miles H1's `Inkling-2-Mini-bf16`, read only.

| Stage | Where / when (CET) | Result |
|---|---|---|
| **M0** | node-b card 1 (`in_step.sh`), 12-05 03:38-03:44 | rc 0, green: identities as above, `gpu NVIDIA H100 sm90 93 GiB`, seam roots from `rl_engine.integrations.orchestrators.miles.titan_models`, `train_env_vars forwards strict env: True`, `pytest` 49 passed, `pytest rc=0` |
| **M1** | node-b card 1, 03:44-03:49 | rc 0, green: tiny and real (v1, v2) `bit_mismatches` 0; real 4,308 tokens each, `max_abs` 0, nonfinite 0; tiny gradients finite |
| **M2** | both nodes (EP8 / FSDP2, arithmetic v2 = `strict_env.sh` default), 04:38-05:22 | not green: parity only. The first revision's miles_strict_parity pinned the reference backends; trainer gates all true. Parity-only rerun M2p with the same checkout pending. |

Binary files (`*.pt`) copied byte for byte: sha256 equal to the originals, each loads with `torch.load`.
M2 was run from a login shell with the allocation's variables (`SLURM_JOB_ID`, `SLURM_JOB_NODELIST`, `SLURM_NNODES=2`,
`SLURM_JOB_NUM_NODES=2`), the head IP resolved there checked equal to the head node's own, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`;
before it the leftover check found our own `/dev/shm` files of ended steps, removed with the user's OK.
