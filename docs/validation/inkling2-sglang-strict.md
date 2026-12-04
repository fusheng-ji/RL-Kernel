# Inkling 2 Mini: strict SGLang rollout (CUDA)

RFC #736 row INK-54 (rollout side of the INK-56 strict worker). SGLang serves
Inkling 2 Mini with the shared strict model (`rl_engine.models.inkling2.strict`), so
the selected-token logprob SGLang returns is bitwise the logprob the trainer
recomputes with `forward_full` on the whole sequence. No SGLang or Miles source is
changed; the engine flags Miles passes stay as they are.

## Enable

```bash
export PYTHONPATH=<RL-Kernel checkout>:$PYTHONPATH
export SGLANG_EXTERNAL_MODEL_PACKAGE=rl_engine.integrations.engines.rollout.sglang.inkling2_strict
export RL_KERNEL_INKLING2_STRICT=1   # unset or 0: the package serves the native model
```

The variables are the ones the trainer binding reads (`RL_KERNEL_INKLING2_*`); Miles
copies them into its Ray runtime_env, and SGLang's scheduler processes inherit them.
In a Miles run the trainer binding's bootstrap directory
(`rl_engine/integrations/orchestrators/miles/titan_bootstrap`) is on `PYTHONPATH` too;
its `sitecustomize` sets `SGLANG_EXTERNAL_MODEL_PACKAGE` to this package whenever
`RL_KERNEL_INKLING2_STRICT=1` (an explicit value wins), so the strict arm needs only
`RL_KERNEL_INKLING2_STRICT=1` and the same command line as the native arm.

| Variable | Effect |
| --- | --- |
| `RL_KERNEL_INKLING2_READBACK_DIR=<dir>` | one JSON line per forward in `sglang-gpu<device>-<pid>.jsonl` (`t`, `side`, `logical_visits`, `complete`, `fallback_free`, `fallbacks`), next to the trainer's `trainer-*.jsonl` |
| `RL_KERNEL_INKLING2_ATTENTION_BACKEND`, `RL_KERNEL_INKLING2_MOE_BACKEND` | strict model backends (default `reference`) |
| `RL_KERNEL_INKLING2_SGLANG_MODE=passthrough` | diagnostic: load the package, serve the native model |
| `RL_KERNEL_INKLING2_SGLANG_VERIFY_WEIGHTS=<checkpoint dir>` | after the first load, compare every weight view with the checkpoint bits; refuse to serve on a mismatch |
| `RL_KERNEL_INKLING2_SGLANG_ROUTES_DIR=<dir>` | one file per forward: per request `rid`, positions and the `[rows, 48, 8]` routes (selection order) |

## What the package does

* `model.py`: `Inkling2LoopForConditionalGeneration` subclass (SGLang registers model
  classes by name). SGLang still builds, loads and updates its own parameters, and
  owns scheduling, paging and sampling. In strict mode the forward calls
  `StrictInkling2Model.forward_cached` instead of the native layers, and decode
  and prefill CUDA graphs are switched off (the reference kernels cannot be captured).
* `weights.py`: the strict model reads SGLang's parameters by checkpoint name, as
  views. The six attention projections SGLang packs into `qkvr` are contiguous row
  ranges; AttnRes queries stay raw (SGLang scales a separate copy). Online updates
  (`update_weights_from_tensor`, `flattened_bucket`) write the same storages in place.
* `cache.py`: the strict cache protocol over SGLang's per-visit KV layers (sliding
  window visits in the SWA sub-pool) and per-visit conv-state rows. Every slot the
  forward writes is checked against SGLang's own `req_to_token` slots.
* `logprob.py`: logits for sampling come from the strict head; prefill
  `input_token_logprobs` and the sampled token's `next_token_logprobs` are replaced
  by the strict selected-token logprob (temperature 1; other temperatures are refused).
* `recorder.py`: the 48-visit routes from the strict gate (SGLang's routed-experts
  capturer indexes 24 physical layers) and a per-forward evidence check
  (`logical_visits == 48`, `fallback_free`).

Text only, TP1, no speculative decoding, no mixed prefill/decode chunks.

## Check

`scripts/inkling2_sglang_strict_check.py` runs inside the Miles image on one GPU:

```bash
python scripts/inkling2_sglang_strict_check.py probe --mode strict --model <bf16 dir> \
  --rollout <miles dump>/rollout_data/0.pt --out strict.pt --log server.log \
  --n 16 --max-new-tokens 64 --tput-requests 16 --tput-tokens 64
python scripts/inkling2_sglang_strict_check.py recompute --probe strict.pt \
  --model <bf16 dir> --rollout <miles dump>/rollout_data/0.pt --out recompute.json
```

`probe` scores the dumped sequences (prefill, one request at a time and 16
concurrent), samples continuations (temperature 1, fixed `sampling_seed`, one at a
time and 16 concurrent), measures throughput, applies one Miles-style weight update
(pause, flush, `begin_weight_update`, a `flattened_bucket` update of five tensors
including a packed `qkvr` shard and an AttnRes query, `end_weight_update`, continue)
and repeats. `recompute` runs `forward_full` on every probed sequence (packed several
per call) and counts FP32 bit mismatches against what SGLang returned.

## Results, 1×B200

SGLang `99f0be56` with the Miles partial-load patch (image `radixark/miles:inkling-2-mini`),
torch 2.14.1+cu130, the Miles engine flags.

Results of this revision are pending (the full 16-prompt check and a run with small
prefill chunks are queued). An earlier revision of the binding, on an earlier
revision of the strict model, gave 0 FP32 bit mismatches against `forward_full` on 4
prompts (11,100 prefill and 64 sampled values each for solo, concurrent and
post-update requests), and the passthrough mode matched native SGLang bitwise.
