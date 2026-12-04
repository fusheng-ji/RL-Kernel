# H100 results: RFC #420 H3 G6 round 3, P6's SGLang arm with SGLang's own memory modes, handoff `32c82be5f`

Run 2026-12-04 in the 2 x 4 holder `<JOB_6>`, node-a only, R3-A then R3-F, each its own node step with node-a's 4 GPUs
(never at once; node-b ran another task). Round 2's P6s environment (SGLang 0.5.21, ffmpeg 7.1.1), its Hub cache and
`<WORK>/site.env` unchanged; scripts `<HW3>` = `32c82be5f`; nothing installed or downloaded; SGLang's arguments changed
only through `SGLANG_SERVE_ARGS`. Before R3-A node-a was checked clean; `host-memory-before/` has `free -g` before
each task (before R3-A: total 755, used 38, free 240, buff/cache 476, available 709 GiB).

| Task | `SGLANG_SERVE_ARGS` | Time (CET) | Result |
|---|---|---|---|
| **R3-A** | `--performance-mode auto` | 21:02-21:15 | `sglang 768p exit=0`, 4 timed requests: median 65.099 s (min 64.98, max 65.472), warmup 66.89 s; `peak_MiB` 14,715; `host_used_peak_MiB` 459,873 (whole node) |
| **R3-F** | `--performance-mode speed --use-fsdp-inference true` | 21:15-21:24 | `sglang 768p exit=0`, 4 timed requests: median 17.083 s (min 16.9, max 17.268), warmup 17.677 s; `peak_MiB` 54,859; `host_used_peak_MiB` 61,659 |

Where the weights went (`sglang_server.log`):

- R3-A: `Auto memory policy for MiniMaxH3PipelineConfig: 92.6 GiB of free device memory selects layerwise offload for
  dit, text_encoder, image_encoder, vae`; `Layerwise offload ready for transformer (MiniMaxH3DiTModel) ... layers=52,
  resident=0/52 (forward)`; text encoder `resident=0/77`, video VAE `resident=0/36`; `Layerwise offload summary:
  transformer (vram: 2.09 GB, host pinned: 61.56 GB), text_encoder (vram: 0.45 GB, host pinned: 11.55 GB, host pageable:
  1.45 GB), video_vae (vram: 0.82 GB, host pinned: 4.50 GB)`. The DiT is layerwise offloaded.
- R3-F: `Applied FSDP to 52 submodules in FSDPMiniMaxH3DiTModel using explicit shard conditions`; `Loaded rank-local FSDP
  checkpoint slices: rank=0, tensors=535, bytes=15.43 GiB`; no offload line. FSDP on, no DiT offload.

No video is sent. `.out` files in `outs/`. No `not-green-attempts/`.
