# Diffusion trajectory contract

A multistep diffusion model can drift in many places: another sigma, another noise draw, a lost
solver history, a fallback kernel at one step. The final image does not say where. This contract
records a trajectory step by step, so that two runs can be compared and the first difference named.

## The record

`rlkernel.denoising_trajectory.v1` is one JSON artifact with digests only. Per step it holds the
exact FP32 sigmas, the digest of every random draw and of the solver state, the digest of each named
boundary (for example `velocity`, `latent`) of every stream, and the kernels that really ran. Steps
are hash-chained and the artifact is sealed: an edited, shortened or reordered one is refused.

A digest covers dtype, shape and every byte, so `+0.0` and `-0.0` differ. Tensors stay outside.

## Capture, replay, compare

```python
from rl_engine.validation.trajectory import replay as rp

profile = rp.build_profile("my-model-fp32", dispatch={"attention": "my-kernel"})
reference, tensors = rp.capture(adapter, profile, num_steps=20)
report, candidate, _ = rp.replay(other_adapter, reference, tensors, mode="forced", profile=profile)
print(report["verdict"], report["first_divergence"])
```

The adapter wraps the model (`DenoisingAdapter`). In `forced` mode every step starts from the
reference's state, so an error stays in its step. In `free_running` mode the candidate feeds itself,
so the report shows how far it drifts.

The two runs must have been given the same things: model, solver, sigmas, initial state, draws and,
where recorded, conditions. If not, the report names them and compares nothing. Then every boundary
must be byte-equal, and both sides must have run the kernels they declare.

## Consistency tiers

Not every pair is bitwise. A rollout may claim a weaker tier in its sealed profile, before any replay
exists, and `verify_tier` holds the pair to it:

| Tier | Holds when |
|---|---|
| `bitwise` | every boundary of every step is byte-equal |
| `bounded` | every boundary stays below the bound the claim declares for it |
| `corrected` | the rollout exports the transition mean and the noise std that a correction needs |

A claim names the architecture, precision, batch and parallel layout it covers. A run outside them
is not certified. The report also gives the best tier the pair reaches.

## More checks on the same record

| Page | Question |
|---|---|
| [Condition input check](condition-input-check.md) | did rollout and trainer prepare the same image, text and masks? |
| [Loss input check](loss-input-check.md) | was a loss without log-probs computed from the right sample, noise and weights? |
| [Versioned trajectories](versioned-diffusion-trajectory.md) | is the first importance ratio exactly 1, and can an old sample be recomputed at its own weights? |

```bash
python -m pytest -q tests/contracts/test_trajectory_contract.py tests/contracts/test_trajectory_tiers.py
```
