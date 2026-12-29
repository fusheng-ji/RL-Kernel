# Refit state check

In RL the rollout engine receives new weights every step. An update can report success while the engine
still holds something that belongs to the old weights: a cached prompt feature, a LoRA slot, a parameter
the loader skipped, or one rank that was not updated. The policy ratio does not show it when the trainer
replays from the same state, and a checksum over the parameters sees only the parameters.

This check compares an engine that was **updated** to weights B with an engine that was **started** with
B, bit for bit: the output of a short probe, every tensor both engines hold, and the flags next to them.

## Use

In every engine process, after the probe request, for example from a worker RPC:

```python
from rl_engine.validation.refit_state import snapshot_state

snapshot = snapshot_state(
    {"model": pipeline, "prompt_cache": cache.entries},  # a cache is a root of its own
    source=f"rank{rank}",
    count_uncovered=True,
)
json.dump(snapshot.to_dict(), open(f"updated-rank{rank}.json", "w"))
```

Where the probe's output arrives, record it with
`StateSnapshot("client", outputs={"latent": tensor_record(latent)})`. Then compare:

```python
from rl_engine.validation.refit_state import StateSnapshot, compare_states

report = compare_states(updated, reference, before=before_the_update)
assert report.ok, [f.message for f in report.findings]
```

`updated` and `reference` are lists of snapshots, one per process, matched by `source`. `before` is
optional; with it the report says which tensors kept their old value. `report.to_dict()` is
JSON-compatible.

**Give both engines the same history**: the same settings, seed and number of GPUs, and the same
requests in the same order since the start. LoRA requests and cache clears count. For example, with
compiled blocks vLLM-Omni 0.35 gives other bits after its first LoRA request, although every weight is
equal and the adapter is off; and an engine's own warm-up request leaves an entry in its prompt cache.

First compare two engines that were both started with B. If they differ, the engine is not
reproducible on this setup and the check cannot say anything about updates.

## Findings

| Finding | Meaning | Where to look |
|---|---|---|
| `output_changed` | the probe's output is not bitwise the same | the other findings name the cause |
| `tensor_changed` | a parameter, buffer or cache entry differs | `stale` names that kept the old value: the loader skipped them, or a cache was not cleared |
| `tensor_missing` | the started engine has a tensor that the updated one lacks | the update removed or renamed it |
| `tensor_leftover` | the updated engine has a tensor that the started one lacks | LoRA slots of an adapter that is no longer in use |
| `tensor_without_data` | the tensor is on the meta device in both engines, so nothing was compared | the snapshot was taken before the weights were loaded |
| `flag_changed` | a switch or number next to the tensors differs, for example "this adapter is on" | the message gives both values; state of the last request, or an adapter that was not switched off |
| `source_missing` | one engine has no snapshot from a process | that rank did not answer |

`tensor_leftover`, `tensor_without_data` and `flag_changed` are **notes**, not failures, while every output is equal: an engine
may keep the buffers of an unloaded adapter, or count its requests. With a changed output, or without any
output to compare, they fail and help to find the cause.

## What is recorded

- For a module: parameters, buffers (non-persistent ones too, such as RoPE tables) and tensors in plain
  attributes, also inside lists, tuples and mappings.
- Below the root, names lose what FSDP, DDP, `torch.compile`, activation checkpointing and PEFT add to
  them. Pass `rename` for other wrappers.
- Two tensors are equal when dtype, shape and every byte are (SHA-256).
- Flags: `None`, booleans, numbers, and lists, tuples or mappings of them, in the same places. Text is
  left out because it holds paths that differ between engines. Flags keep their full name.

The check only reads. It needs PyTorch and nothing from the engine.

## Limits

- **It needs a second engine start**, so it is a test to run when an engine, a model or an update path
  changes, not a monitor for every step.
- **Caches must be passed.** Other objects are not opened; a flag that lives in one, such as the active
  adapter of a LoRA manager, can be passed as `{"active": manager.active_id}`. `uncovered_bytes` says how
  much memory of the process the roots left out; look into it when it is not small.
- **Same layout only.** Rank by rank, with the same parallel settings on both sides.
- **State that is neither a tensor nor a flag**, such as a compiled graph or a mode stored as text, shows
  only in the output: the check then fails without naming the cause. Choose a probe that uses the path in
  question.
- A tensor that depends on the last request must come from the same last request on both sides.
