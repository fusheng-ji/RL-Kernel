# INK-56 WS2 v2/v3 round on 2 x 4 H100 (2026-12-16): one line per gate

Handoff `handoff/h100-ink56-ws2-v23-20261216`: W0 at `423c92576`, W1 / W2 at `cb5add07e` (same code tree; adds the B200
reference rollout). `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`, `WS2_ARITH` on each command. W3 not rerun (independent of the arithmetic).

| stage | TAG | ARITH | gate | result |
|---|---|---|---|---|
| W0 | r2 | v2 | identity (`rlk_head` 423c92576, `rlk_status []`, 4 x H100 9.0) | True |
| W0 | r2 | v2 | pytest (cpu, ep_1/2/4, fsdp_1/2/4) rc=0 | True (7 of 7; cpu 32 passed, 9 skipped) |
| W1 | v2c | v2 | repro_strict_hooks_on | True |
| W1 | v2c | v2 | hooks_installed | True |
| W1 | v2d | v2 | repro_strict_hooks_on | True |
| W1 | v2d | v2 | hooks_installed | True |
| W1 | v2c / v2d | v2 | cross-run v2c s1a vs v2d s1a / s1b bitwise_equal | True / True |
| W2 | v2 | v2 | weight_sync_every_update | True |
| W2 | v2 | v2 | hooks_installed | True |
| W1 | v3a | v3 | repro_strict_hooks_on | True |
| W1 | v3a | v3 | hooks_installed | True |
| W1 | v3b | v3 | repro_strict_hooks_on | True |
| W1 | v3b | v3 | hooks_installed | True |
| W1 | v3a / v3b | v3 | cross-run v3a s1a vs v3b s1a / s1b bitwise_equal | True / True |
| W2 | v3 | v3 | weight_sync_every_update | True |
| W2 | v3 | v3 | hooks_installed | True |

Measurements (not gated): per arm `actor_train_time`, `peak_mem_gib`, `counters.peak_held_gib` in each `gates.txt`
(strict arms: v2 about 70-85 s per step, peak 85-92.5 GiB; v3 about 13-26 s per step after step 0, peak 79-85 GiB;
held 7.02 GiB on hooks-on arms); W2 `hash_s` 0.35-0.42, `readback_s` 0.19-0.2.

Not green: W1 `v2a` (`not-green-attempts/ink56-ws2-W1-v2a/`): the B200 reference rollout was missing from the handoff
branch at 423c92576 (`cp` failed; 8 arms rc 1, 0 steps). Not a training result; rerun as v2c / v2d on cb5add07e.
