# [RFC][MAGI-2 Preview][CUDA] WS1/WS2 kernel roadmap, native train/rollout consistency, and integration

| Field | Value |
| --- | --- |
| Status | Draft |
| Initial target | 114B Preview, 540p T2VA, BF16 backbone, one 8×H100 node, `CP8/EP8` |
| Related RFCs | [MiniMax-H3-Image #738](https://github.com/RL-Align/RL-Kernel/issues/738), [Kimi-K3.1-Pro #924](https://github.com/RL-Align/RL-Kernel/issues/924), [Vidu-S3 #1015](https://github.com/RL-Align/RL-Kernel/issues/1015) |

## 1. Motivation and scope

Implement MAGI-2 Preview checkpoint loading, the DiT, the sampler, rollout, and training replay in RL-Kernel. Given the same checkpoint, text conditioning, initial video and audio noise, and CUDA runtime profile, **native rollout and training replay must produce identical predictions, scheduler state, and latents at every step of the released 100-step schedule**. The first release also verifies one LoRA update on the real checkpoint and reloads the updated adapter into rollout.

Run SandAI's official code in a separate reference environment to generate fixtures and comparison results. RL-Kernel loads the official weights directly. FastVideo is excluded from runtime dependencies, model code, checkpoint conversion, and validation.

- **Phase A: initial release.** Use sealed conditioning for 540p text-to-audio-video (T2VA). Close the WS1 operator, WS2 distributed, 100-step trajectory, and single-update training gates.
- **Phase B: media pipeline.** Add native text conditioning, 540p decoding, and image-to-audio-video (I2VA). Qualify the 1080p refiner in isolation before connecting it to the full pipeline.
- **Follow-up work.** ROCm, other rollout frameworks, the 480B flagship, and stochastic RL sampling. Preview's deterministic UniPC trajectory is evaluated through per-step predictions and latents. Transition log-probabilities, importance ratios, and KL require a separately defined stochastic transition law. [Preview model card](https://huggingface.co/sand-ai/MAGI-2-preview) · [480B release](https://sand.ai/blog/magi-2)

## 2. Model fingerprint and architecture

| Component | Released configuration |
| --- | --- |
| Revisions | SandAI code `073c84f2102ec3c9287623113a103c14402770ad`, weights `2dea51b64db47ee5b4402d36fd90829a0c58913b`. Pin configuration, component file hashes, and the reference environment. |
| Preview DiT | Approximately 114B parameters and 6B active per token. A 40-layer single-stream DiT with hidden size 3072 and packed self-attention over audio, video, and text. Layers 2–37 use routed MoE, with zero-based numbering. |
| Block operations | Four mHC streams, modality-specific normalization and projections, attention with sinks and gating, and SwiGLU7. MoE uses 12 heads with 256 experts per head and top-6 selection. |
| Routing | Select experts using sigmoid scores plus the correction bias. Gather the unbiased scores for the selected experts, normalize the weights, and multiply by `4.9`. |
| Preview sampling | 100 Flow UniPC steps, `order=2`, `bh2`, shift `7`. Video and audio have independent scheduler state and default CFG scales of `5.0` and `7.0`, respectively. |
| I2VA conditioning | The image special token uses the text modality and image patches use the video modality. Their conditioning time is `0`. The released configuration retains image conditioning in both CFG branches. |
| Distributed layout | Ulysses CP exchanges tokens and attention heads. EP shards MoE heads. `EP8` pads 12 real heads to 16 slots and discards dummy heads after restoring the original layout. |
| Refiner | The separate 1080p path interpolates and re-noises the Preview video latent, then runs five local-window DiT updates. It carries forward the Preview audio. |

[SandAI implementation and configurations](https://github.com/SandAI-org/MAGI-2-preview) · [Pinned weight snapshot](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b)

### Figure 1. Model data flow and the train/rollout boundary

![MAGI-2 model data flow, video and audio sampling, and train/rollout comparison](../assets/rfc/magi2-preview/architecture.svg)

The official reference supplies sealed inputs and comparison tensors. Native rollout and training replay make independent passes through the same 100-step loop, advancing the video and audio state separately. Injecting a saved step state helps locate the first divergence.

### Figure 2. WS1/WS2 boundaries in one Preview block

![One MAGI-2 Preview block showing mHC, attention sinks, dense and MoE paths, and CP/EP exchanges](../assets/rfc/magi2-preview/block-ws1-ws2.svg)

CP and EP each have a pair of exchanges. The implementation preserves logical token, segment, and global head IDs. Outputs return to their original layout before the next residual or sampler update. The layer index selects the dense or MoE path.

## 3. Reuse audit and numerical contract

| Classification | Scope |
| --- | --- |
| **Reuse and qualify** | RL-Kernel's deterministic BF16 GEMM, RMSNorm, MoE route-plan infrastructure, runtime provenance, and model-chain test harness. Qualify MAGI-2 shapes, casts, reductions, and backward paths. |
| **Extend** | LSE and sink gradients for variable-length attention; modality-specific positions and projections; per-head routing records, SwiGLU7 expert compute, and strict slot accumulation; forward and backward CP/EP mappings. |
| **New** | Official checkpoint loading, four-stream mHC, MAGI-2 packing and unpacking, separate video and audio CFG and UniPC, native rollout and replay, and model-specific conditioning and decoding. |

**Official-reference accuracy and native strict consistency have separate verdicts.** Weight mappings, structural indices, schedules, and directly comparable state must match exactly. Floating-point operator accuracy is checked against an independent FP32 reference fed the same input values, using a comparator profile fixed before sign-off. Native strict comparisons require byte equality within one CUDA profile. Record actual kernels, dtypes, rank order, and fallback state. Strict mode rejects unsupported shapes and topologies. [RL-Kernel WS1 numerical standard](ws1-numerical-precision-standard.md)

`denoise_step` takes the current video and audio latents, positive and negative conditioning, packed metadata, the timestep, and both UniPC histories. It returns predictions for both CFG branches, guided velocities, and the next video and audio states. The rollout and training entry points advance their own state from the same initial input. On a mismatch, replay can inject the saved state for one step to distinguish local arithmetic drift from drift accumulated in earlier steps.

`manifest.json` pins source revisions, weights, adapter version, and runtime. `trajectory.jsonl` records per-step input, prediction, and state hashes. On failure, retain tensors from the first divergent step and report the `layer / operator / modality / global row / head` where applicable.

## 4. Work-item table

P0 items block the initial CUDA release. P1 items are qualified separately. Leave Owner blank until a work item is claimed.

| ID | Work item | Track | Depends on | Deliverable and acceptance | Owner | Status |
| --- | --- | --- | --- | --- | --- | --- |
| **01** | `checkpoint_identity` | Foundation P0 | — | Pin code, config, weight index, and component hashes. Validate layer order, expert shapes, and checkpoint keys. | | Open |
| **02** | `official_reference_fixtures` | Foundation P0 | 01 | Use the official T2VA sample and seed 42. Export text conditioning, initial video/audio noise, real dense and MoE layer tensors, and representative denoising steps. Record repeated runs with the stock and deterministic settings. | | Open |
| **03** | `strict_trace_profile` | Foundation P0 | 01 | Define precision and backend profiles, manifest and trajectory fields, and the comparator. Fail on missing or non-finite results. | | Open |
| **04** | `packed_layout_rope` | WS1 P0 | 02, 03 | Check packing, CFG branches, segment boundaries, padding, modality, and position. Compare in canonical order after moving a sample within the batch. | | Open |
| **05** | `dual_cfg_unipc` | WS1 P0 | 02, 03 | Inject official predictions. Check video and audio CFG, timesteps, history windows, first and last steps, and request reset independently. | | Open |
| **06** | `mhc_dense_modal_ops` | WS1 P0 | 02, 03 | Qualify four-stream mHC, modality norm/projections, and dense SwiGLU7. Check forward and backward against an independent reference, batch invariance, and a real dense layer. | | Open |
| **07** | `sink_attention` | WS1 P0 | 04 | Qualify Q/K preprocessing, variable-length LSE, sinks, gating, and backward. Cover zero-length boundaries and segments of different lengths. | | Open |
| **08** | `mh_moe_router` | WS1 P0 | 02, 03 | Check per-head scoring, biased expert selection, combine weights, top-k IDs, and tie and near-tie behavior. | | Open |
| **09** | `mh_moe_experts_combine` | WS1 P0 | 08 | Freeze routing to isolate expert compute and slot accumulation. Enable dynamic routing for real-layer repeats. Cover empty experts and backward. | | Open |
| **10** | `native_preview_dit` | WS1 gate P0 | 04, 06–09 | Assemble the native DiT and load official safetensors. Pass the reduced-model chain and comparisons for real dense and MoE layers. | | Open |
| **11** | `ulysses_cp` | WS2 P0 | 07, 10 | Verify token/head exchange, variable-length padding, global row restoration, and backward. | | Open |
| **12** | `moe_head_ep` | WS2 P0 | 09, 10 | Verify expert-head weight ownership, dummy heads, inverse exchange, and canonical gather. | | Open |
| **13** | `full_weights_step` | WS2 gate P0 | 10–12 | Compare the reduced model on one device with 2-way and 4-way CP/EP. Pass one real 40-layer step on 8×H100 with `CP8/EP8`. | | Open |
| **14** | `native_rollout_replay_100` | Trajectory gate P0 | 05, 13 | Advance rollout and training replay independently with the same weight version. Use a short schedule for diagnosis, then compare branch predictions, CFG, history, and both latents at each of the 100 released steps. | | Open |
| **15** | `lora_update_weight_sync` | Training gate P0 | 14 | Freeze the base and add LoRA to attention output projections. Check gradients and recomputation, take one optimizer step, reload the adapter into rollout, and repeat forward parity. | | Open |
| **16** | `ablation_and_provenance` | Validation P0 | 03, 14 | Run the ablations below. Preserve passing and failing evidence. Verify first-divergence attribution and actual backend readback. | | Open |
| **17** | `native_conditions_and_decode` | Phase B P1 | 14 | Add native text conditioning, I2VA image conditioning, and 540p decoding. Compare injected and native conditioning. Record video, waveform, and muxing separately. | | Open |
| **18** | `refiner_1080p` | Phase B P1 | 17 | With sealed Preview inputs, qualify interpolation, re-noising, window attention, the five-step trajectory, and Turbo VAE before the `100+5` pipeline run. | | Open |
| **19** | `e2e_profile_and_perf` | Integration P1 | 15, 16 | Compare the official reference and native strict on the same inputs and hardware. Report drift, stage timing, and peak device memory for first and steady-state requests. | | Open |

## 5. Recommended sequence

### Figure 3. Work-item dependencies and acceptance gates

![Dependency roadmap from foundations and WS1 through WS2, trajectory parity, and training acceptance](../assets/rfc/magi2-preview/roadmap.svg)

Figure 3 shows milestone dependencies. The PR table below defines the individual merge prerequisites, including work that can start before its parent milestone closes.

### PR-level delivery plan

The 19 work items remain the milestones shown in Figure 3. The 34 PRs below are the review and merge units. Each PR ships one implementation boundary with its own checks and can land as soon as its listed predecessors merge. A parent item's dependencies still apply to its final sign-off. The finer dependencies below allow a standalone part of that item to start earlier.

**Merge rules.** A synthetic fixture or an isolated reference harness can qualify a primitive before the full runtime exists. Keep it behind an explicit test or validation entry point until its integration PR. Unit tests require no large weights. Checkpoint and H100 evidence belongs in a reproducible manifest and compact report, with large tensors kept outside Git. Operator accuracy uses the declared comparator profile. Byte equality applies to the specified native strict controls. Each PR records its input fixture, invocation, comparison result, and any unqualified paths.

#### First batch: four PRs can open in parallel

These four PRs have no dependencies on each other and need no H100 reservation. Keep their changes in separate checkpoint-metadata, reference-capture, evidence, and sampler modules and test files. All four can merge with CPU checks alone. The real-weight run starts in **02B** after the reference-capture and schema PRs land.

| PR | Standalone change | Acceptance before merge |
| --- | --- | --- |
| **01A** | Pin and validate checkpoint identity. Add the source and weight revision manifest and a metadata-only validator. | A valid local index and config fixture passes without loading tensor data. Wrong revisions, missing shards or weight keys, and incompatible layer/expert metadata are rejected with actionable errors. Record any published component hashes and distinguish them from hashes verified locally. |
| **02A** | Add an opt-in capture harness for an external SandAI checkout. Own capture hooks and raw artifact output; schema conversion belongs to 02B. | A mock Preview runtime emits text, initial noise, one block boundary, and one scheduler step. Capture preserves the original return value and reports a requested-but-missing tap. The harness imports without SandAI installed. |
| **03A** | Add the versioned evidence schema and strict comparison primitives. Use synthetic traces with no model or capture imports. | Round-trip a passing trace. Independent negative fixtures detect a changed tensor hash, wrong model/profile identity, missing or duplicate steps, and non-finite summary values. Report the first mismatching step and tensor key. |
| **05A** | Implement the standalone Flow UniPC state machine for one modality. Keep it independent of the DiT, CFG, and trace schema. | CPU tests from fixed inputs check the released shift and schedule, first-step warm-up, full-history update, terminal update, and reset. Exact conformance for both modalities using captured official predictions belongs to 05B. |

#### Foundation and WS1

| PR | Depends on | Standalone change | Acceptance before merge |
| --- | --- | --- | --- |
| **02B** | 01A, 02A, 03A | Export the official 540p T2VA fixture set from the pinned runtime and convert it into the evidence schema. | Record seed 42, checkpoint and actual runtime identity. Capture text, both noise tensors, packed metadata and positions, one real dense layer, one real MoE layer, and representative step inputs and outputs. Record two runs each for stock and deterministic settings on H100 and report observed drift. |
| **03B** | 01A, 03A | Add the strict backend profile and runtime readback contract with injected test providers. | A registered provider reports requested and actual IDs, dtype, topology, and fallback state. Unknown shapes or topologies and unapproved fallbacks fail before comparison. The CP/EP and full-model PRs supply actual runtime evidence. |
| **04A** | 02B, 03A | Implement the packed-layout contract and inverse mapping. | Exact round-trip for two unequal CFG segments. Moving a sample preserves its canonical output, and inconsistent offsets, tags, or padding are rejected. Match one captured official layout. |
| **04B** | 04A | Build modality position tables and RoPE phase inputs. | Match the captured video, audio, and text coordinates and declared casts. A row permutation follows the position map, and an intentionally wrong coordinate is detected at the RoPE input. |
| **05B** | 05A, 02B, 03A | Bind video/audio CFG and two independent UniPC states to a sampler step. | Feed captured cond/uncond predictions and match the pinned arithmetic for both velocities, histories, and updated latents at start, steady, and terminal steps. Perturb one modality's history and verify that the other update is byte-identical. |
| **06A** | 02B, 03B | Add modality normalization and projections plus the dense SwiGLU7 path. | Compare forward, input gradients, and supported parameter gradients with the FP32 reference. Repeat with an unrelated batch row and qualify the captured real dense layer under the declared profile. |
| **06B** | 02B, 03B | Add four-stream mHC pre/post transforms and the Sinkhorn reduction in isolation. | Check pre, post, and residual tensors against an independent reference, with forward and backward coverage. A recompute and an unrelated packed row preserve the strict result for the original row. |
| **07A** | 04B, 03B | Add attention input and output transforms, including QKV, Q/K norm, RoPE, gating, and projection. | Match the reference at transformed Q/K/V and projection output, with backward checks. Restoring packed rows preserves the canonical result. |
| **07B** | 04A, 03B | Implement varlen attention with LSE and learnable sinks on precomputed Q/K/V. | Compare output, LSE, and Q/K/V/sink gradients with a padded FP32 oracle. Exercise unequal segment lengths, empty segment boundaries, and isolation between segments. |
| **08A** | 02B, 03B | Add the per-head sigmoid router and stable route-plan output. | Verify expert IDs and slot order under the declared tie rule, and verify that changing correction bias can change selection without changing the formula for a selected expert's unbiased weight. Cover non-ties, ties, near-ties, and selected-weight gradients. |
| **09A** | 02B, 03B | Add routed expert GEMM and SwiGLU7 forward/backward for a supplied route plan. | On reduced data, compare expert outputs and supported gradients with an independent FP32 loop. Cover empty experts and a sliced real-weight expert group. Reordering unrelated expert work preserves each expert's result. |
| **09B** | 08A, 09A | Add deterministic slot accumulation and connect the complete routed MoE layer. | Isolate exact slot accumulation with fixed routes, then repeat a real MoE layer with dynamic routing and compare IDs, weights, output, and supported backward. Changing the accumulation order is detectable. |
| **10A** | 01A | Add direct safetensors loading and logical weight mapping. | Load small sharded official-layout fixtures without conversion. Verify canonical tensor hashes and report missing, duplicate, or incompatible weights. Validate the real index without requiring full device residency. |
| **10B** | 04B, 06A, 06B, 07A, 07B, 09B, 10A | Assemble the native Preview DiT and qualify its WS1 execution path. | Pass the reduced mixed dense/MoE chain end to end on one device, including backward. Check at least one captured real dense layer and one captured real MoE layer with intermediate comparisons. |

#### WS2, trajectory, and training

| PR | Depends on | Standalone change | Acceptance before merge |
| --- | --- | --- | --- |
| **11A** | 04A | Define the Ulysses rank, token, head, and padding plan without launching collectives. | An index-only round-trip restores global token/head IDs for ragged examples at CP2, CP4, and CP8. Reject an invalid split or layout before communication. |
| **11B** | 11A, 07B, 10B | Bind Ulysses forward and inverse exchanges to attention. | On small CUDA fixtures at CP2/CP4, restore valid rows in canonical order and compare output and tested gradients byte-for-byte with the one-device strict result. Record actual exchange and rank order. |
| **12A** | 01A | Define the expert-head ownership and dummy-slot plan without launching collectives. | Verify a round-trip for the released 12-head partition at EP2/EP4/EP8, including four dummy slots at EP8. Real heads are assigned exactly once and dummy slots have no checkpoint owner. |
| **12B** | 12A, 09B, 10B | Bind expert-head forward and reverse exchanges to MoE. | On small CUDA fixtures at EP2/EP4, compare effective routed output and tested gradients byte-for-byte with the one-device strict result. Verify that no padded-head or padded-row contributions survive restoration. |
| **13A** | 11B, 12B | Qualify the combined CP/EP path and one real 40-layer denoising step. | Pass reduced-model one-device vs. paired CP2/EP2 and CP4/EP4 comparisons, including tested gradients. On one 8×H100 node with CP8/EP8, the full checkpoint produces both CFG branches with finite outputs, actual strict backend readback, and an official same-input step comparison. |
| **14A** | 05B, 10B | Wire the native `denoise_step` into rollout and gradient-capable replay, each with its own state. | A reduced CUDA fixture advances both paths independently over multiple steps with exact predictions, histories, and latents. A saved-step replay isolates injected drift, and a sequential second request starts with empty history. |
| **14B** | 13A, 14A | Run the released 100-step T2VA gate on the full checkpoint. | From the same sealed inputs, obtain 100 model evaluations and 100 updates per scheduler in each run. Both branch predictions, guided velocities, histories, and both updated latents match byte-for-byte at all 100 steps; persist the full trace. |
| **15A** | 13A, 14A | Add LoRA to attention output projections and qualify real-checkpoint backward and recomputation. | Base weights stay frozen. A fixed supervised step produces finite LoRA gradients with expected nonzero entries. Checkpoint recomputation passes the declared gradient profile and strict forward comparison against the same step without recomputation. |
| **15B** | 14B, 15A | Integrate one optimizer step, versioned adapter export, and rollout reload. | At least one adapter tensor changes. The artifact reloads with the expected version and hash on all owning ranks. A stale version is rejected, and post-update training and rollout match on a fixed real-checkpoint step. |
| **16A** | 03B, 14B, 15B | Close the ablation and provenance matrix, including stale-adapter handling. | Run A01–A07 and retain passing and failing artifacts. Each probe reports the expected first boundary and actual kernels. The invariance control has zero drift and the version-mismatch probe rejects before tensor comparison. |

#### Phase B and final profiling

| PR | Depends on | Standalone change | Acceptance before merge |
| --- | --- | --- | --- |
| **17A** | 02B, 14B | Add native Qwen3.5 text conditioning for positive and negative branches. | Match token IDs, lengths, and presentation exactly on the pinned fixture. Compare both embeddings against the declared profile. Run T2VA with native and injected conditions and report any first divergence. |
| **17B** | 17A, 04B | Add 540p I2VA image conditioning and route it into both CFG branches. | Verify resize/pad, latent and special-token shapes, modality positions, conditioning time, and unchanged reference rows using a real I2VA fixture. Compare injected and native image conditioning separately. |
| **17C** | 02B, 14B | Connect video decode, audio decode, and mux from sealed 540p latents. | Verify decoded frame count and rate, waveform sample count and rate, and A/V duration. Record per-stream comparison and container metadata separately. Does not require 17A or 17B. |
| **18A** | 14B | Implement the refiner input boundary and independent scheduler as a fixture-driven module. | With a sealed Preview video latent and saved refiner noise, verify interpolation, re-noise, window-index construction, and all five scheduler updates with fixed predictions. Verify that Preview audio is preserved. |
| **18B** | 17A, 17B, 17C, 18A | Integrate the native 1080p refiner and Turbo VAE, then connect it to Preview. | Record real-weight refiner parity from sealed inputs before the full T2VA `100+5` run. Verify five refiner updates, latent and decode artifacts, and the unchanged audio handoff. |
| **19A** | 15B, 16A | Publish the Phase A performance and reproducibility report. | Compare official and native runs on matched input, hardware, and topology. Report first-request and steady-state stage timing, peak device memory, backend identities, and paired drift. Keep decode and refiner timings separate if measured. |

**Critical path.** After the first batch, start real fixture capture (02B), the strict backend profile (03B), direct loading (10A), and expert ownership planning (12A) as soon as their own prerequisites land. WS1 closes at 10B. CP and EP then converge at 13A, while 14A can already wire the reduced sampler and replay. The full trajectory closes at 14B, adapter reload at 15B, and Phase A sign-off at 16A. The Phase B fixture branches can start after 14B without waiting for the Phase A update and ablation results.

## 6. Baselines, ablations, and acceptance gates

### Comparison arms

| Arms | Purpose |
| --- | --- |
| **S0: official stock / S1: official deterministic** | Repeat on identical inputs. Measure run-to-run drift for both official configurations before comparing either with the native implementation. |
| **R0: independent operator reference / R1: native strict rollout** | Verify operator definitions, dtypes, layouts, and actual kernels. On the full checkpoint, record the first divergence and its effect on the trajectory. |
| **R1: rollout / R2: training replay** | Recompute dynamic routing, predictions, and sampler updates from the same weight version. Repeat after reloading the updated LoRA adapter. |

### Model-specific ablations

Change one factor per probe. Hold all other inputs and runtime settings fixed.

| ID | Factor | Expected first divergence |
| --- | --- | --- |
| A01 | Repeat a request, move it within the batch, or add an unrelated request | None. This is the strict invariance control. |
| A02 | Change one modality ID, segment boundary, or RoPE position | The first affected packing, projection, or attention input. |
| A03 | Change one sink value or the mHC reduction order | The corresponding layer's attention sink correction or mHC residual. |
| A04 | Compare fixed and dynamic routing, then change slot accumulation order in a separate probe | The router for a route change; expert combine for an accumulation change. |
| A05 | Change one CFG scale or UniPC history entry | The corresponding modality's CFG or scheduler. Verify that the other scheduler's state remains independent. |
| A06 | Change one CP global row mapping or EP head owner | Exchange or restore. Report the rank and global ID. |
| A07 | Run rollout with a stale adapter version | Reject the version mismatch before comparing tensors. Repeat parity after synchronization. |

### Acceptance gates

- **Operators and WS1.** Pass independent references, required backward checks, and batch and packing invariance. Include evidence from the reduced model and real dense and MoE layers.
- **WS2.** On the reduced model, require byte equality for valid outputs and tested gradients across qualified one-device and sharded layouts. Pass the full-checkpoint forward comparison at `CP8/EP8` and confirm that dummy heads and padding rows are discarded. Sign off on the declared single-node layout.
- **Trajectory.** Complete exactly 100 Preview model evaluations and 100 updates per scheduler. Require byte equality at each step for both CFG branches, guided velocities, scheduler history, and updated video and audio latents. Report decoding separately.
- **Training.** Produce finite LoRA gradients with the expected nonzero entries on the full checkpoint. The optimizer writes a reloadable adapter. Both paths load the same updated version and pass forward parity again.
- **Phase A release.** Items 01–16 pass. Reproduce the results in an environment with RL-Kernel's runtime dependencies, the official weights, and the sealed inputs.
