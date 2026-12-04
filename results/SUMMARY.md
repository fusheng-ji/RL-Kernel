# H100 results: RFC #420 H3 G6 end to end, round 2 (PB2, PB3, P3, P6s again), handoff `cd2c863c2`

Run 2026-12-03/04 in the 2 x 4 holder `<JOB_6>` (node-a, node-b), both nodes held by this job only. Round 1's `<RLK>`
(`fc1e49437`), `<HW>`, verl-omni (`fe69a89`), `<WORK>/site.env` and the P6s environment and cache reused unchanged;
new `<RLK2>` = `c50d06488`, built strict in place on node-a (`R2-PB/build.log`, `_C inside RLK2: yes`), and `<HW2>` =
`cd2c863c2`. Every tree clean before and after. No NCCL variable set, `PYTORCH_CUDA_ALLOC_CONF` unset; nothing
installed except F and S (Wenbo's exception); no file changed.

| Task | Time (CET) | Result |
|---|---|---|
| **F** | 12-03 22:20-22:22 | `FA3_CACHE_OK`: snapshot `7cb368cf…` (v1 unchanged) completed, resolved offline to `build/torch-stable-abi29-cu130-x86_64-linux` (`R2-fa3-cache.log`). The first run was cut off in its offline check by our mistake after its download completed: `not-green-attempts/F-attempt1-interrupted/` |
| **S** | 12-03 22:20-22:22 | `P6S_FFMPEG_OK`: ffmpeg 7.1.1 (conda-forge `gpl_hbbdf940_911`) in the P6s environment's `ffmpeg/`, two links in its `bin/`; H.264 + AAC encode and probe (`R2-ffmpeg.log`) |
| **R2-P3** pp-fa3, 8 steps | 00:15-00:43 | **green**: `train exit=0`, 8 steps, the rollout on `_flash_3_varlen_hub`, no `IncompleteSnapshotError`. Medians steps 2-8: step 72.3 s (gen 27.6, old_log_prob 13.2, update_actor 24.8, update_weights 4.6); peak 66,757 MiB per GPU; `logprob_abs_diff` mean 1.5e-5, max 5.1e-5 |
| **R2-PB2** | 00:46-00:59 | **green**: 4 of 4 rows exit 0; `refiner_sdpa` `"math"`, the row's `lora_gemm`, `all_bitwise` true (`tp4_s928_lora_ieee`, `tp4_sp_s928_lora_ieee`, `tp4_s928_lora_fast`, `tp4_sp_s928_lora_fast`) |
| **R2-PB3** | 00:59-01:06 | **green**: engine exit 0, `pass` true (`request_calls_in_batches` 2, `batched_calls_without_an_alone_twin` 0, `lora.pass` true with the tamper control refused, `ranks_agree` true, `lora_gemm` `fast` in every install record); `sleep_pool_bytes_returned` 0 on all ranks (reported, not gated); workers at 35.50 GiB after model loading. Canonical (first on Hopper): exit 0, `pass` true, both recorded calls bitwise (video and audio). Captures `PB3/calls/*.pt` not sent (`R2-PB/tensors.txt`) |
| **R2-P6s** | 01:06-01:10 | **not green**: `sglang 768p exit=1`. ffmpeg is found now; the server stops while loading the model, `torch.OutOfMemoryError` in SGLang's VAE loader (`vae_loader.py` `_rehome_cast_weights_to_file`): 93.01 GiB in use on GPUs 1-3, 64 MiB more requested; peak 95,255 MiB (`P6sr2/p6-gen-p6sr2/sglang-768p/sglang_server.log`). SGLang's arguments unchanged; not rerun |

P0, PB1, P1, P2 and P6 not rerun (round 1); P6's `rlk` arm at `768p` stays a limit (256 MiB deterministic collective).
P4, P5 not run (optional).
