# INK-56 WS2 on H100 (handoff `fa310908a`), TAG r1

Run 2026-12-08 inside the 2 x 4 allocation already held (README "Inside an allocation you already hold"), `in_alloc_1node.sh`, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`. W3 then W0 one after the other on node-a (not in parallel); W1 on both nodes. Job log: the in-allocation log (`w<n>-r1.log`) renamed `job.out`.

| Stage | Gate | Result |
|---|---|---|
| W0 (node-a, 13:48-13:52 CET) | identity: `rlk_head fa310908a...`, `rlk_status []`, `miles 1e1d3fe8...`, 4 x `NVIDIA H100, 9.0` | PASS |
| W0 | `pytest cpu rc=0` | PASS (32 passed, 9 skipped) |
| W0 | `pytest test_inkling2_ep_{4,2,1} rc=0` | PASS (4 and 2: 1 passed, 1 skipped; 1: 2 skipped, by design) |
| W0 | `pytest test_inkling2_fsdp_{4,2,1} rc=0` | PASS (5 passed, 1 skipped each) |
| W0 bench (`bench_rs.txt`, reported) | ms NCCL / all_to_all tree | 16 MiB 0.08 / 0.23, 110 MiB 0.33 / 0.44, 512 MiB 1.37 / 1.95, 1850 MiB 4.78 / 9.34 |
| W3 | summary | **W3: H100 TP1 green; TP2/TP4 B200-only (topology)** |
| W3 (node-a, 13:38-13:48 CET) | TP1 readback | 574 of 574 matched, `all_ok` true |
| W3 | `tp2_readback_qualified`, `tp4_readback_qualified` | **NOT GREEN**: the SGLang server for TP2 and for TP4 exits at start-up with `RuntimeError: Inkling2 tensor parallelism requires NVLink multicast` (`tp2.server.log`, `tp4.server.log`); no `tp2.json` / `tp4.json`, `gates {}`. Same limit as the native Miles H100 round 3 (these nodes have no NVSwitch, so no NVLink multicast). The stage exited rc 0 only because the empty gates were not checked, so rc 0 does not mean passed. On B200, TP2 / TP4 match 574/574 on every rank. `gates.py` and the README are unchanged. Returned under `not-green-attempts/ink56-ws2-W3-r1/`. |
| W1 (both nodes, ended 15:41 CET) | stage rc 0; all gates true, incl. `repro_strict_hooks_on`, `hooks_installed` | PASS |
| W2 (both nodes, 16:14-17:16 CET) | `weight_sync_every_update` (`sync`, hooks on, `WEIGHT_SYNC_CHECK=enforce`): rc 0, every `weight-sync-rank*.jsonl` line `ok`, 8 ranks, versions 2 and 3, `matched` 574 per check, `missing_on_engine` empty | PASS (16 of 16 lines ok; 0 engine-only; 422 vision tensors skipped by the text-only engine; one digest per version across ranks) |
| W2 | `hooks_installed` | PASS |
| W2 `sync` (reported) | `hash_seconds_mean` / `readback_seconds_mean` | 0.38 s / 0.20 s per update (B200: 0.21 / 0.15) |
| W2 `sync_s` (strict arm, `record`, informational) | weight sync / timing | 16 of 16 lines ok, `matched` 574, `missing_on_engine` empty; 0.40 s / 0.19 s; `grad_sample_max_abs` 0.0 with 0 nonzero sampled gradient tensors (`sync`: 4.8e-4, 670 tensors); actor time 418 / 417 / 453 s (`sync` 52 / 26 / 22 s); peak 92.3 GiB (`sync` 91.9) |
