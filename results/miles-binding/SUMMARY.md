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

## v3 revision (handoff `dc76a823f`), 2026-12-08

| Stage | Where / when (CET) | Result |
|---|---|---|
| **M2p** (`TAG=v2fix`, RLK = clean `bc351bbec` checkout, SRC = `m2_ep8-r1`) | node-b card 0 (`in_step.sh`), 13:37-13:39 | green: `parity_bitwise True` (0 / 46,592 tokens, max abs 0), `contract_ok True` (backends `triton` / `triton`), `evidence_ok True`, `code_ok True` (tree `651bc1ff5...`, clean), `m2p_ok True` |
| **M0-v3** | node-b card 1, 13:37-13:43 | green: image digest, Miles `1e1d3fe8...`, `miles_status []`, `rlk dc76a823f`, `rlk_status []`, `rlk_rl_engine_tree b4e3e898...` and `rlk_tests_tree 6d48a920...` = expected, `sglang 99f0be56...` with the image's own `inkling2.py` change, `gpu NVIDIA H100 sm90 93 GiB`, `b200-rollout0.pt` sha256 `fcc7356b...`, `ptxas_on_path ... release 13.0`, `ptxas_env []`; seam as expected; `pytest` 65 passed, `pytest rc=0` |
| **M1-v3** | node-b card 1, 13:43-13:50 | green: tiny (v1) 0 / 192 tokens, gradients finite, grad-mode mismatches 0; real v1, v2, v3 each 0 bit mismatches on 2 x 4,308 tokens, max abs 0, nonfinite 0, no `native:` op; v2/v3 ops `inkling2_rowwise_tc_gemm`, `inkling2_attention`, `moe_triton.grouped`; v3 `norm` `inkling_rmsnorm_tree_strict`, `attn_res` `...[rmsnorm fused]`, `message_controller` `blend_cross_pass_message_rmsnorm_strict`. Peaks Miles / strict phase: v1 58.4 / 51.3 GiB, v2 58.4 / 50.5 GiB, v3 49.7 / 49.6 GiB (B200: 58.4/51.3, 58.4/50.5, 49.7/49.5) |

`m2_ep8-r1` stays in `not-green-attempts/` unchanged. M0-v3 / M1-v3 are returned beside the r1 `M0/` / `M1/` (new folder names, r1 kept). Binary files (`M1-v3/real_miles_v{1,2,3}.pt`) copied byte for byte: sha256 equal to the originals, each loads with `torch.load`. The tiny model's weights (`M1-v3/tiny/model-00001-of-00001.safetensors`) are not sent (model weights).
**M2-v3** (`TAG=v3`, `ARITH=v3`, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`, README "Inside an existing exclusive 2 x 4 allocation"; head IP on the login shell = head node's) on node-a + node-b, 2026-12-08 17:18-17:59 CET: **green**, `stage rc=0`, `all_gates True`:
- `pass_bitwise_equal_native True`: native vs pass, 256 / 256 files, 720,971 tokens, 0 bit / 0 value mismatches in `old_log_probs`, `train_log_probs`, `rollout_log_probs`, `advantages`;
- `bound16_ok True` and `bound_real_ok True`: readback 32 forwards on ranks 0-7, `all_48 true`, `fallback_free true`, no fallbacks;
- `bound16_finite True`; every train `rc=0`, 1 trainer step each, finite loss;
- `parity_bitwise True`: 46,592 tokens, 0 bit / 0 value mismatches, 0 nonfinite, max abs 0;
- `contract_ok True`: expected and readback arith `v3`; parity contract `gemm tc`, `attention triton`, `moe triton`, `logprob lm_head_tc`, no overrides;
- native16 vs bound16 (informational, native vs strict arithmetic): `old_log_probs` / `train_log_probs` differ in all 46,592 tokens' bits, mean abs 0.01256, max abs 1.252; `rollout_log_probs` and `advantages` equal.

Files: `M2-v3/` = the whole run directory except `triton/`, `*/out/`, `dump/tokenizer`, `dump/train_data`, `dump/events` (as `m2_ep8-r1`), with `*/dump/policy_loss_debug/`, `*/dump/rollout_data/`, `data*/0.pt`, `ray_logs*/`, `readback/`, and the job's `exp-<id>.out` as `job.out`. Binary files (567 `.pt`, 90 MB) copied byte for byte: sha256 equal to the originals, each loads with `torch.load`.

## v3m revision (handoff `5590b5339`, PR candidate #962 + #1029), 2026-12-09

RLK = a clean checkout of `5590b5339`, `TAG=v3m`; same image and weights as above (`image_digest.txt` unchanged).

| Stage | Where / when (CET) | Result |
|---|---|---|
| **M0-v3m** | node-b card 0 (`in_step.sh`, one 4-GPU step with M1), 04:55-05:01 | green: image digest = expected, Miles `1e1d3fe8...` = expected, `miles_status []`, `rlk 5590b5339`, `rlk_status []`, `rlk_rl_engine_tree 89ee3457...` and `rlk_tests_tree bef248e3...` = expected, `sglang 99f0be56...` with the image's own `inkling2.py` change, `gpu NVIDIA H100 sm90 93 GiB`, `ptxas_on_path ... release 13.0`, `ptxas_env []`, `b200-rollout0.pt` sha256 `fcc7356b...` = expected; seam roots from `rl_engine.integrations.orchestrators.miles.titan_models`, `train_env_vars forwards strict env: True`, `strict package available: True`; `pytest rc=0` (65 passed) |
| **M1-v3m** | node-b card 1, 04:55-05:04 | green: tiny (v1) 0 bit mismatches, every call grad-mode mismatches 0 and gradients finite; real v1, v2, v3 each 0 bit mismatches on 2 x 4,308 tokens, nonfinite 0, no `native:` op; v2/v3 `dense_linear` `inkling2_rowwise_tc_gemm`, `attention` `inkling2_attention[ebbf10913,...]`, `experts` `moe_triton.grouped[...]` ending `+bf16-experts=torch._grouped_mm[cutlass,no-split-k]`; v3 `norm` `inkling_rmsnorm_tree_strict`, `attn_res` `...[rmsnorm fused]`, `message_controller` `blend_cross_pass_message_rmsnorm_strict`. Peak GiB (Miles / strict phase): v1 58.4 / 51.3, v2 58.4 / 50.5, v3 49.7 / 49.6 |

**M2-v3m** (`TAG=v3m`, `ARITH=v3`, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`, README "Inside an existing exclusive 2 x 4 allocation",
from a login shell; head IP on the login shell = head node's) on node-a + node-b of another 2 x 4 allocation,
2026-12-09 05:05-05:50 CET: **green**, `stage rc=0`, `all_gates True`:
- `pass_bitwise_equal_native True`: native vs pass, 256 / 256 files, 720,971 tokens, 0 bit / 0 value mismatches in `old_log_probs`, `train_log_probs`, `rollout_log_probs`, `advantages`;
- `bound16_ok True` and `bound_real_ok True`: readback 32 forwards on ranks 0-7, `all_48 true`, `fallback_free true`, no fallbacks;
- `bound16_finite True`; every train `rc=0`, 1 trainer step each, finite loss;
- `parity_bitwise True`: 46,592 tokens, 0 bit / 0 value mismatches, 0 nonfinite, max abs 0;
- `contract_ok True`: expected and readback arith `v3`; parity contract `gemm tc`, `attention triton`, `moe triton`, `logprob lm_head_tc`, no overrides;
- native16 vs bound16 (informational): `old_log_probs` / `train_log_probs` differ in all 46,592 tokens' bits, mean abs 0.01256, max abs 1.252; `rollout_log_probs` and `advantages` equal;
- peak GPU memory (`gpu_mem_node*.csv`): 89,730 MiB (node-a), 89,662 MiB (node-b).

Files: `M0-v3m/`, `M1-v3m/` = the run directories except `triton/` and `tmp/`, plus the per-card step log as `job.log`;
`M2-v3m/` as `M2-v3` (whole run directory except `triton/`, `*/out/`, `dump/tokenizer`, `dump/train_data`, `dump/events`;
the job's `exp-<id>.out` as `job.out`). Binary files (570 `.pt`: `M1-v3m/real_miles_v{1,2,3}.pt` and 567 in `M2-v3m/`)
copied byte for byte: sha256 equal to the originals, each loads with `torch.load`.

## E3-armb1211: #879 arm B, strict end-to-end, 100 Miles GRPO steps on 2 x 4 H100 (green)

Handoff `df6261186` (README "E. Strict end-to-end: E3"), TAG `armb1211`, fresh clones (`<RLK>` at `df6261186`, trees `rl_engine`
`89ee3457`, `tests` `bef248e3`; native at `f931a2b3e`), `ARITH=v3`, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`, arm A reference
`h6_run100-r0` read only. A full rerun from step 0 (not a resume of `armb1209`), one 2 x 4 H100 job (node-a, node-b),
2026-12-13 01:34-13:09 CET.

- `h6 rc=0`; `all_gates True`:
  - `train_ok True`: `train rc=0`, trainer steps 0-99 all logged, no non-finite step;
  - `env_ok True`: `STRICT=1`, `TRAIN_MODE=strict`, `ARITH=v3` = `arith.txt`, `rlk_status []`, trees as above;
  - `readback_ok True`: 51,200 forwards from ranks 0-7 (6,400 each, 3,200 of them grad forwards), every forward
    `logical_visits` 48, `fallback_free`, no fallbacks;
  - `contract_ok True`: one arith (`v3`) and one backend set (`gemm tc`, `attention triton`, `moe triton`, `logprob lm_head_tc`).
- Informational (`e3_gates.json` `info`): mean step time 402.2 s (steps 1-99), sum 41,058 s; train/rollout log-prob gap
  0.01435 (first 10 steps) / 0.01417 (last 10; rollout is native SGLang, so not 0 by design); peak GPU memory 95,296 MiB
  (node-a), 95,240 MiB (node-b); live checksums 12 of 12 on each node. ETA checks after steps 3 and 20: `eta_step3.txt`,
  `eta_step20.txt`.

Files: the README's E3 list from `$RUN_DIR` (`readback/*.jsonl` gzipped), the job log as `job.out`. Not sent: `run/dump`,
`run/hf`, `run/ckpt`, `run/out`, `ray_logs*/`, `triton/`, `tmp/`.
