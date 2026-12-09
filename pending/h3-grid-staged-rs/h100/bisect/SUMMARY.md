# H3 staged reduce-scatter: bisect of the H1 mismatch on 1 x 4 H100 (B0-B4)

Handoff `5d99a5b13`; `<RLK7>` = `596951576` (`1196b3409` plus the diagnostic switch `RL_KERNEL_H3_STAGED_RS`), new worktree,
clean before and after every stage (`status-*.txt`). node-a of `<JOB_9>` (one step per B holding its 4 GPUs, exclusive).
Order as the owner asked: B0, then B4 (`on`, the control), then B1 `off`, B2 `sync`, B3 `copy`. H1's commands unchanged, Triton
cache node-local and new per B. Times CET, 2026-12-09.

| Task | Result | Time |
|---|---|---|
| B0 build + env | build exit 0; torch 2.14.0+cu130, vLLM 0.33.0; `_C` inside `<RLK7>`; both `hasattr` True | 16:45-16:49 |
| B4 `on` (control) | engine exit 0, canonical exit 0, `"pass": true`; call0 / call1 `video_bitwise` and `audio_bitwise` true, `max_abs_video` 0.0; `calls/*` sha256 = G1 | 16:49-17:01 |
| B1 `off` | engine exit 0, canonical exit 0, `"pass": true`; both calls bitwise, `max_abs_video` 0.0; `calls/*` sha256 = G1 | 17:01-17:09 |
| B2 `sync` | engine exit 0, canonical exit 0, `"pass": true`; both calls bitwise, `max_abs_video` 0.0; `calls/*` sha256 = G1 | 17:09-17:17 |
| B3 `copy` | engine exit 0, canonical exit 0, `"pass": true`; both calls bitwise, `max_abs_video` 0.0; `calls/*` sha256 = G1 | 17:17-17:25 |

- `video_digest` in every B: call0 `d10a4ce08d71b72b…`, call1 `984749c991ed1d1e…`.
- `calls/*` sha256 (`B<n>/B<n>-calls-sha256.txt`, compared in `B<n>-calls-vs.txt`): call0 `fb32878c2ac26cf3…`, call1
  `5ad6ebcb4701ec98…` in all four B = G1 of the uneven-SP round. H1 (round 1, <CLUSTER> node-a) had call0 `737070357671edd4…`,
  call1 `3e3b047980ecb541…`.
- Peak MiB per GPU (`B<n>-smi.csv`, all four GPUs equal): B4 47,645; B1 48,677; B2 47,645; B3 47,645. `off` is about 1 GiB
  higher, as on B200 (49,348 vs 48,316): the switch takes effect.
- **So the control did not reproduce H1 on this node:** `on` passes like `off`, `sync` and `copy`. A rerun of B4 on <CLUSTER> node-a,
  where H1 failed, follows (B4q, two arms, below).

## B4q: B4 again on <CLUSTER> node-a, where H1 failed (2026-12-09)

`on`, the H1 configuration, on `<JOB_7>` node-a (the node of round 1's H1), same `<RLK6>` build, one step holding the 4 GPUs each.
Two arms: B4q-shared with `TRITON_CACHE_DIR` and `VLLM_CACHE_ROOT` unset, so the shared defaults `~/.triton/cache` and
`~/.cache/vllm` as in H1; then B4q-local with a node-local Triton cache (`B4q-*/B4q-*-cache-env.txt`).

| Arm | Result | Wall time (CET) |
|---|---|---|
| B4q-shared | **pass**: engine exit 0, `engine.json` pass true; canonical exit 0, `pass: true`; call0 / call1 video and audio bitwise (max_abs_video 0.0); `calls/*` sha256 = G1; peak 47,645 MiB on each GPU; no new file in the shared caches during the run (`B4q-shared-cache-new-files.txt` is empty) | 18:16-18:25 |
| B4q-local | **pass**: same as B4q-shared; `calls/*` sha256 = G1; peak 47,645 MiB on each GPU; no new file in the shared caches | 18:25-18:34 |

- `video_digest` in both: call0 `d10a4ce08d71b72b…`, call1 `984749c991ed1d1e…`, as B1-B4.
- **So H1 did not reproduce on its own node either**, with the shared caches as in H1 or a node-local one. Round 2's H1r2 (other
  node, node-local caches) also equals G1. `leftover-<CLUSTER>-node-a.txt` is the check before B4q-shared (our own `/dev/shm` files
  of earlier steps removed); `outs/bisect-B4q-*.out` are the two step outputs.

## Node and cache checks (for H1)

- `node/nodecheck-*.txt` (<CLUSTER> node-a/b, m4 node-a/b): kernel 6.8.0-149-generic, Ubuntu 22.04.5, driver and GSP firmware 580.178.04,
  CUDA 13.0, VBIOS 96.00.D0.00.10, InfoROM ECC 7.16, persistence off, MIG off, application clocks 1980 / 1593 MHz (default):
  identical on all four. `dmesg` and `journalctl -k` are not readable for our user, so Xid messages could not be checked.
- ECC and row remapping: <CLUSTER> node-a all zero (volatile and aggregate), no pending or failed remaps. <CLUSTER> node-b GPU 1 aggregate
  DRAM correctable 382,599 (volatile 0) and 2 correctable row remaps; m4 node-b GPU 3 aggregate SRAM correctable 1; no
  pending or failed remaps anywhere.
- `node/topo-*.txt`: NV6 between every GPU pair on <CLUSTER> node-a and m4 node-a.
- Caches: H1 set neither `TRITON_CACHE_DIR` nor `VLLM_CACHE_ROOT` (the site file with its own cache directory was used from H2
  on), so it used the shared defaults `~/.triton/cache` and `~/.cache/vllm`. `cache/cache-summary.txt`: 7,968 / 603 files,
  newest 12-08 20:32 / 12-08 13:16, none written 03:40-04:05 CET on 12-09 (H1 ran 03:49-03:57), so H1 only read entries
  that were already there. B1-B4 used a node-local Triton cache. `cache/cache-snapshot.txt` is the newest 50 entries and the
  sizes at 17:30 CET; the two directories are kept as they are.

Not included: `calls/` (tensors), the full cache file list. `outs/` holds the seven step outputs.
