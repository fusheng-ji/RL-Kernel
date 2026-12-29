# Training update check

A rollout and a training step can agree bit for bit, with a policy ratio of exactly 1, while most of
the optimizer's update never reaches the weights. No log-prob comparison shows that. `UpdateCheck`
does: during training it reports, per layer group,

1. **how much of the update the stored weights kept**, and
2. **how many elements Adam's epsilon holds back**.

It says whether updates take effect. It does not predict the reward.

## Use

```python
from rl_engine.validation.training_numerics import UpdateCheck

# after the model is wrapped (FSDP) and the optimizer is built
check = UpdateCheck(model.named_parameters(), optimizer, on_report=lambda r: log(r.metrics()))
```

The training loop does not change. Every 10 optimizer updates there is a new `check.last_report`, the
same on every rank, and alerts are logged as warnings. `report.to_dict()` is JSON-compatible.
`check.reset()` starts again, `check.close()` detaches. The check reads tensors only, so the training
result is bitwise the same with and without it.

| Field (per group) | Meaning |
|---|---|
| `kept_share` | ⟨stored, intended⟩ / ‖intended‖² over the last window. 1: the whole update arrived, 0: none |
| `kept_share_total` | the same since the check was attached |
| `changed_share_total` | elements whose stored value differs from the start; no alert, see below |
| `eps_limited_share` | elements with √v̂ < eps, among those that have had a gradient |
| `gradient_scale` | geometric mean of √v̂, to compare with `eps` |

The remaining fields are described in `schema.py`. A group is a third of a stack of numbered layers,
with LoRA A and B apart: B starts at zero, where BF16 is fine enough for any step, and would hide A.
Pass `group_fn` for other groups. In each group the check follows up to 128 parameters on 524,288
sampled elements together, weighted so that they stand for the whole group. For those it recomputes the
Adam step in FP32 from the optimizer's own moments (*intended*) and compares it with the change of the
weight across `optimizer.step` (*stored*).

## Alerts

| Alert | Condition | Why this threshold | What to do |
|---|---|---|---|
| `update_lost` | `kept_share` < 0.5 | More than half of the update did not arrive. FP32 weights and stochastic rounding keep about all of it. Round-to-nearest BF16 drops every step below half the spacing of the weight, so a step that is too small loses nearly everything: the healthy and the faulty case lie far apart | Keep the optimizer's weights in FP32 and round only the copy the model reads, or write BF16 with stochastic rounding (issue #1110) |
| `eps_limited` | `eps_limited_share` > 0.5 | Below √v̂ = eps, Adam moves an element less than half as far as with eps = 0. Epsilon is meant to guard a division, so the healthy share is near 0 | Lower eps; the alert suggests a hundredth of `gradient_scale` |

- **No alert before 10 updates.** LoRA B starts at zero, so A has no gradient in the first update and
  tiny ones right after.
- **The share of changed weights raises no alert.** It depends on the step size and the run length:
  healthy FP32 training with small steps also leaves most BF16-rounded values where they were.
- **FP32 weights do not rule out `eps_limited`.** With gradients below PyTorch's default eps of 1e-8,
  that alert is right for FP32 too.

Thresholds and sample sizes are fields of `UpdateCheckConfig`.

## Supported

- `torch.optim.Adam` and `AdamW` (default, `foreach`, `fused`, `capturable`), BF16 or FP32 weights.
- Plain modules, DDP, FSDP1 (`use_orig_params` on or off) and FSDP2; full parameters or LoRA.
- Other sharding, such as a tensor-parallel actor: pass each rank's local tensors by name.

Everything else raises when the check is attached: other optimizers and subclasses, `amsgrad`, FP16 or
quantized weights, optimizer tensors that are not in `named_parameters`, and ranks that hold different
parameters (pass `process_group`, for example one pipeline stage).

## Limits

- **Separate FP32 master weights.** The check follows the tensors the optimizer steps. Pass the masters
  with their names; the copy the model reads is not checked.
- **Rounding inside the moments** is not seen: the intended update uses the moments as they are stored.
- **The numbers come from a sample.** Raise `elements_per_group` for more exact ones. Every followed
  parameter adds a few small reads to each update: lower `tensors_per_group` if updates are very short.
- **A group is weighted by update size.** A small tensor that loses everything can hide next to a large
  healthy one. Separate it with `group_fn`.
- **Collective.** With `torch.distributed`, all ranks of `process_group` must step together.
- Replicated tensors count once per replica. The shares are not affected if all tensors of a group have
  the same number of replicas.
