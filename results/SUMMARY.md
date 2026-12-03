# H100 results: RFC #420 H3 G6 end to end (handoff `7acc0d858`; code `<RLK>` = `fc1e49437`, verl-omni fork `fe69a89`)

Run 12-03 in the 2 x 4 holder `<JOB_6>` (node-a, node-b), both nodes held by this job only. Detached clean worktrees
(every `status`/`after` line 0). `<E>` = the FA4 grid round's environment (torch 2.14.0+cu130, vLLM 0.33.0, vLLM-Omni
`6039984e`, verl `2b4ed682`, diffusers 0.43.0, transformers 5.19.0, ray 2.60.0); `<OVERLAY>`, `<REWARDS>` and `HF_HOME`
(FA3 kernel cache) of the 2026-11-24 round; `<CKPT>` the H3 checkpoint. No NCCL variable set (`nccl_env_node*.txt`
empty), `ROLLOUT_GPU_MEM` not set. Each 2 x 4 task ran `scripts/g6_2node.sbatch` unchanged in a driver step on node-a
of the holder, with the holder's node list (`outs/g6-JOB_6-p<n>.out`); PB, P6 and P6s ran on node-a with nothing else
on it. Nothing installed except P6s-1 / P6s-2 (Wenbo's exception), no file changed.

| Task | Time (CET) | Result |
|---|---|---|
| **P0** | 18:39-18:43 | **green**: cc `(9, 0)`; `_C` inside `<RLK>`, `verl_omni` inside the fork; `fa4` `flash_attention_4.cute`, `deterministic_backward: True`; `base_gemm` backend `triton`; every import works (rewards too). `nproc` prints 1 (see note) |
| **PB1** | 18:43-19:02 | **green**: `248 passed, 11 skipped` (8-GPU skips), exit 0; `test_real_cumem_pool_memory_comes_back` passes |
| **PB2** | 20:26-20:39 (rerun) | all four rows exit 0; `all_bitwise` **true** for `tp4_s928_lora_fast`, **false** for `tp4_s928_lora_ieee`, `tp4_sp_s928_lora_ieee`, `tp4_sp_s928_lora_fast` (the known one-GPU-reference cause, owner 12-03; reported as is). The first launch had no `MASTER_ADDR`: `not-green-attempts/PB2-launch-without-MASTER_ADDR/` |
| **PB3** | 19:03-19:10 | **not green**: engine stage exit 0 (LoRA sync accepted, tamper control refused, ranks agree, same inputs same outputs, `lora_gemm` `fast`) but `engine.json` `pass` false: **`sleep_pool_bytes_returned` 0 on all 4 ranks** (`engine_parameter_bytes_released` 16,570,990,400 per rank); so the canonical stage refused (`engine.json is not a passing engine run`, exit 1). Workers at 35.50 GiB after model loading (`PB3-engine.log`), `PB3-smi-after.txt`. Captures `calls/*.pt` not sent (`PB/tensors.txt`) |
| **P1** rr-fast, 3 steps | 19:10-19:38 | **green**: `train exit=0`, `ray GPUs=8`, `rr_gate_pass` true on steps 1-3 (every step: `rlk_velocity_mismatch` 0, `rlk_mean_mismatch` 0, `rlk_digests_compared` 192, train velocity/mean mismatch 0), **peak 77,303 MiB** per GPU (< 95,830) |
| **P2** rr-fast, 8 steps | 19:38-20:19 | **green**: as P1 on all 8 steps, **peak 77,455 MiB**; medians steps 2-8: step 191.1 s, gen 49.4, old_log_prob 23.8, update_actor 111.6, update_weights 4.5 |
| **P3** pp-fa3, 8 steps | 20:19-20:26 | **not green**: `train exit=1` before step 1. `_flash_3_varlen_hub` cannot be set up offline: `<E>`'s huggingface_hub refuses the 11-24 round's cached `kernels-community/flash-attn3` snapshot (`IncompleteSnapshotError`, 66 files missing; the cache holds its `build/` only). Run as is in `not-green-attempts/P3-pp-fa3-p3/`; not rerun |
| P4, P5 | | not run (optional) |
| **P6** | 20:39-21:09 (after the PB2 rerun) | see below |
| **P6s** | 21:09-21:12 | **not green**: P6s-1 `P6S_ENV_OK` (SGLang 0.5.21, torch 2.13.0+cu130, `H3 DiT module OK`), P6s-2 `P6S_CACHE_OK`; P6s-3 `sglang 768p exit=1`: the server stops at start with `MiniMax H3 requires ffmpeg and ffprobe ... missing executables: ffmpeg, ffprobe` (`sglang_server.log`). P6s stopped there; SGLang's arguments unchanged |

**P1 / P2 against B200** (one B200 node, `rr-b2fast`): step 101.1 s, gen 27.9, old_log_prob 11.3, update_actor 54.0,
update_weights 7.4, peak 130,761 MiB. On 2 x 4 H100 the step is 191.1 s (P2) and the R/R arm fits at 77.5 GiB per GPU.

**P6** (`runs/p6-gen-p6/summary.txt`; median of 4 timed requests, seconds):

| Arm | `g6` (384 x 256, 121 frames) | `768p` (1344 x 768, 5 s) |
|---|---|---|
| `omni-stock` | exit 0, **2.136** (peak 40,171 MiB) | exit 0, **21.823** (peak 43,327 MiB) |
| `omni-recipe` | exit 1: CUDA out of memory (92.60 GiB in use, peak 66,935 MiB sampled) | exit 1: CUDA out of memory (peak 94,835 MiB) |
| `rlk` | exit 0, **4.336** (peak 41,835 MiB) | exit 1: `input requires 811302912 bytes but max_size_bytes=268435456` (RL-Kernel's deterministic collective) |
| `sglang` | not run (no 3:2 shape) | exit 127: `SGLANG_BIN` empty as instructed (no environment at that point; see P6s) |

**Notes.** `nproc` in `P0.txt` / `node*.txt` prints 1 because `env_common.sh` exports `OMP_NUM_THREADS=1` before
`node_entry.sh` runs `nproc` (GNU `nproc` honors it); the processes' affinity on the nodes is all 88 CPUs of each node.
Not committed: LoRA sync files, `out/` checkpoints, `calls/*.pt`, videos (none were written).
