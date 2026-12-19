# Miles + RL-Kernel strict kernels: two B200 runs (2026-12-19)

`python3 verify.py` recomputes every number below from the files in this folder (standard library only).

## `k31-13l-long-context/`: Kimi-K3.1-Pro, 13 layers, context past 2,048 tokens

Miles loop on 1 x 8 B200, trainer TP8/EP8, rollout TP8, rank-32 LoRA, policy loss, 3 rollouts and 3 optimizer steps. The model is the
release config cut to 13 layers with all 896 experts and **synthetic weights**; no number here describes the released model.
Both arms ran in one job with the same image, data and seed, one run per arm.

| | native | full-strict (arithmetic v4) |
|---|---|---|
| tokens whose FP32 log-prob bits differ, trainer vs rollout | 108,566 / 108,589 | **0 / 109,551** |
| compared tokens past position 2,048 | 17,974 | 17,974 |
| longest context | 2,433 | 2,433 |
| step time, steps 0 / 1 / 2 | 936.0 / 198.7 / 166.4 s | 3,456.7 / 3,431.0 / 3,345.8 s |

`index_topk` is 2,048, so past that position the sparse attention has to drop keys.

- `logp-bits.jsonl.gz`: per sample, the FP32 bit patterns of both log-probs, the loss mask and the prompt length. Token ids are left out.
- `adapter-digests.json`: the adapter digest the trainer streamed and the one every rollout rank installed. They match at every sync.
- `readback-last.json` (strict arm): last readback of every process. All 8 rollout ranks report `complete` and `fallback_free`, with 0
  native calls. **All trainer processes report `complete: false` and `fallback_free: false`, with an empty `fallbacks` list.** The flag is
  false because `dsa_topk` has 0 visits in the trainer ledger: in v4 the selection runs inside the `mla` seam, which the trainer side does
  not count under `dsa_topk`. Entropy is unbound; it is a metric only.
- The strict arm serves without decode CUDA graphs. v4 is a correctness build.
- Code: 017f55e89, one commit after the public branch `k31/row57-run-build` (8d0425203). That commit changes the dispatch ledger. It is not public.

## `inkling2-armc-decode-pair/`: Inkling-2-Mini, strict trainer + strict rollout, old vs new decode code

Real weights, 1 x 8 B200, 10 steps per side, one after the other on the same node, old first, one run per side, arithmetic v3.
Means over steps 1 to 9; tok/s is total tokens over total step time.

| | old decode code | new decode code |
|---|---|---|
| tokens whose FP32 log-prob bits differ | 0 / 7,576,833 | 0 / 7,537,465 |
| step | 292.9 s | 237.2 s |
| rollout / train | 210.6 / 63.1 s | 156.6 / 61.9 s |
| decode step | 42.6 ms | 30.3 ms |
| generated tok/s | 2,602 | 3,193 |
| peak GPU memory | 166.8 GiB | 162.2 GiB |

- Old: 9411cd4cd, on the public branch `handoff/h100-ink56-miles-binding-20261204`.
- New: b22bf5124, the old code merged with RL-Align/RL-Kernel#1275 and RL-Align/RL-Kernel#1277. The merge commit is not public.
- Every step is `fallback_free` on both sides with 48 logical visits.
