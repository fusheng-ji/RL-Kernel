# Precision parts check

Rotary tables, time embeddings, position ids and some weights need more precision than BF16. Trainers,
loaders and exporters round them anyway: a cast of the whole model takes the buffers along, FSDP2
rounds what each block receives, autocast reaches a matmul inside the rotary module. Nothing fails.
`record_parts` and `compare_parts` show which part arrives with other values than in a reference, and
where first.

## Use

```python
from rl_engine.validation.precision_parts import compare_parts, record_parts

# The model as its authors load it, for example from_pretrained(..., torch_dtype=torch.bfloat16)
with torch.no_grad(), record_parts(official, content=("hidden_states", "encoder_hidden_states")) as ref:
    official(**inputs)

# The same inputs through the model your trainer or engine built, wrapped as it runs
with torch.no_grad(), record_parts(model, like=ref) as run:
    model(**inputs)

print(compare_parts(ref, run).format())
```

```text
4 differences; 87 parts compared, 0 not found
  input blocks.*.rotary_emb[0]: rounded to bfloat16, largest difference 0.00171 in 72% of the elements; float32 in the reference, bfloat16 here (2 places, first blocks.0.rotary_emb[0])
  ...
```

`report.same` is true only if every part of the reference was found and none differs. Differences come in the order of the forward, so start with the first. In this example the rotary module's
own output is not listed: the table is still right there and is rounded on its way into the blocks.

`content` names the arguments that carry the sample. The reference run is traced: whatever depends neither
on them nor on the weights is a *fixed part*. No list of names per model is needed. Weights and buffers are
read inside the forward, after FSDP has cast them.

| Problem | Meaning |
|---|---|
| rounded | the reference's values, rounded to BF16 or FP16. Also found when the dtype says FP32 again |
| the reference has it rounded | this run is more precise than the reference |
| same values, other dtype | arithmetic with this part rounds differently |
| other values | for example positions counted by another rule, or an angle computed in BF16 |

**The rule is "as in the reference", not "always FP32".** Some official models round their tables, and a
model trained that way needs them rounded.

## Two processes, two implementations

- `ref.save(path)` and `PartRecord.load(path)` move a record between a trainer and an engine.
- Same module names, other layout: `ref.adapt(pattern, change)`, for example to keep every second column.
- Other names: record both runs with `content` and use `match_tables(ref, run)`. It looks for the values of
  each fixed part in the reference and ignores where they are.

## Checked on

Small instances of real model classes (CPU) with the fault of a public report put back:

| Report | First difference named |
|---|---|
| [verl-omni#1140](https://github.com/verl-project/verl-omni/pull/1140): Cosmos3, buffers cast with the model | `rotary_emb.inv_freq` |
| [ai-toolkit#1148](https://github.com/ostris/ai-toolkit/pull/1148): Ideogram 4, rotary buffer | `rotary_emb.inv_freq` |
| [diffusers#14935](https://github.com/huggingface/diffusers/issues/14935): Qwen-Image-2.1, timestep frequencies | `time_text_embed.time_proj.freqs` |
| [ColossalAI#6522](https://github.com/hpcaitech/ColossalAI/pull/6522): position ids in BF16 | `position_ids` |
| [VeOmni#1693](https://github.com/ByteDance-Seed/VeOmni/issues/1693): FSDP2 rounds what the blocks receive | `blocks.0.rotary_emb[0]` |
| [vllm-omni#12630](https://github.com/vllm-project/vllm-omni/pull/12630): BAGEL, autocast in the rotary module | `rotary_emb.output[0]` |
| [miles#354](https://github.com/radixark/miles_diffusion/pull/354): Krea-2, norm weights | the norm weights |

A list of parameter and buffer dtypes names the right part in 3 of these 7. Two loads of the same model,
FSDP2 without casts, LoRA, and an official model that rounds its own table give no difference.

On Wan2.1-1.3B with VeRL-Omni's loading code and FSDP1, the check shows that the trainer receives the FP32
rotary table since verl-omni#1140 while vLLM-Omni's class rounds it to BF16.

One check costs one forward with some overhead: 0.94 s instead of 0.68 s for Wan2.1-1.3B at 832x480x81 on one
B200.

## Limits

- Only what crosses a module boundary is seen. A cast inside a block's own function is not.
- It says that a part differs, not how much that matters for the result.
- It compares with the reference you choose. If that is wrong too, there is no difference to report.
- Same inputs on both sides, and the same kind of device: tables computed on a CPU and on a GPU can differ
  in the last bit. Differences of at most 1e-6 of the largest value are not reported.
- Weights that other code reads without calling their module are not recorded.
- Output of a kernel that writes memory through a pointer is never taken for a fixed part.
- Weights are compared on 4096 elements per tensor. Sharded tensors with another shape are reported as
  "other shape" and not compared.
- Quantized weights are not supported. Of a module that runs several times, only the first call is recorded.
