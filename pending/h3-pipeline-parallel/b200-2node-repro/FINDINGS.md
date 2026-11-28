# B200 2 x 4 cross-node repro of the H100 P3 hang (job <JOB>, 008ca510d, provider boundaries)

| Row | Result |
|---|---|
| pp2_tp4_s925 | exit 0, all_bitwise true (cross-node control passes) |
| pp4_tp2_s925 (plain) | not informative: Triton cache race (both nodes compiling into one shared TRITON_CACHE_DIR, missing .ptx/.so) |
| pp4_tp2_s925_nccldebug | **hang reproduced**: 600 s watchdog, PG 4 RECV SeqNum 3 numel 4972800 on stage 3, last started -1 (= H100) |
| pp8_s925 | **hang reproduced**: ranks 5-7 abort after the watchdog (= H100) |

Where (pp4_tp2 debug): rank 2 (stage 1, node a) in `dist.recv` from stage 2 (torch `_warmup_backward_result`, stage.py:1813);
rank 4 (stage 2, node b) inside host-side `dist.send` to rank 2 ("ncclInternalError ... Socket recv failed while polling for opId").
Forward warmup 2 -> 4 completed. So the first reverse-direction cross-node P2P of a pair hangs, as on H100 (NCCL 2.29.7 both).

NCCL log: PP column comm {0,2,4,6}; 2[0] -> 1[2] [send] via NET/IB/11(3) = PXN through comm rank 3 (global 6, stage 3, node b);
1[2] -> 2[0] [send] via NET/IB/4(0) = PXN through comm rank 0 (stage 0). Connection lines are logged on both sides; the transfer never completes.
Hypothesis: PXN relay through a third stage's process + lazy runtime connect, with unbatched P2P on a size-4/8 eager comm.
Not site-specific: reproduces on B200.

Next diagnostics (one variable each): NCCL_PXN_DISABLE=1; NCCL_RUNTIME_CONNECT=0; plain rerun with per-node Triton cache.

## Diagnostic job <JOB> (same nodes type, 008ca510d, per-node Triton cache, one NCCL variable per row)

| Row | Result |
|---|---|
| pp4_tp2_s925 (plain) | **hang** again: watchdog RECV SeqNum 3 numel 4972800 (py-spy refused: no ptrace) |
| pp4_tp2_s925 + NCCL_PXN_DISABLE=1 | exit 0, all_bitwise true (4 min 57 s) |
| pp4_tp2_s925 + NCCL_RUNTIME_CONNECT=0 | exit 0, all_bitwise true (5 min 20 s) |
| pp8_s925 + NCCL_PXN_DISABLE=1 | exit 0, all_bitwise true |

Conclusion: NCCL 2.29.7 lazy (runtime) P2P connection + PXN relay through a third rank of the same communicator deadlocks
the first reverse-direction cross-node send/recv. PP groups of size 2 (pp2_tp4) have no third local rank to relay through and pass;
size 4/8 hang. Either flag removes it; neither changes the bytes (bitwise vs the single-GPU run).
