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

<details>
<summary>Mermaid source for Figure 1</summary>

```mermaid
flowchart TB
    OFF["SandAI official reference<br/>Separate environment"] -. Export fixtures .-> FIX["Sealed text conditioning<br/>and initial video and audio noise"]
    PRE["Phase B<br/>Native text and image conditioning"] -.-> FIX
    ROLL["Native rollout"] --> PACK
    TRAIN["Independent training replay"] --> PACK
    FIX --> PACK
    PACK["Native denoise_step<br/>Packed CFG input"] --> DIT["Preview DiT × 40<br/>WS1 operators and WS2 CP/EP"]
    DIT --> VC["Video cond / uncond<br/>CFG 5.0 → Video UniPC"]
    DIT --> AC["Audio cond / uncond<br/>CFG 7.0 → Audio UniPC"]
    VC --> NEXT["Next video and audio latents<br/>and scheduler history"]
    AC --> NEXT
    NEXT -->|Next step| PACK
    NEXT -->|Step 100| LAT["540p latent gate"]
    NEXT -. Per-step predictions, history, latents .-> TRACE["Train/rollout comparison<br/>and first-divergence trace"]
    LAT -. Phase B .-> MEDIA["540p decode / 1080p refiner"]
    classDef reference fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef native fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef evidence fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef later fill:#fef3c7,stroke:#a16207,color:#713f12
    class OFF,FIX reference
    class ROLL,TRAIN,PACK,DIT,VC,AC,NEXT native
    class LAT,TRACE evidence
    class PRE,MEDIA later
```

</details>

### Figure 2. WS1/WS2 boundaries in one Preview block

![One MAGI-2 Preview block showing mHC, attention sinks, dense and MoE paths, and CP/EP exchanges](../assets/rfc/magi2-preview/block-ws1-ws2.svg)

CP and EP each have a pair of exchanges. The implementation preserves logical token, segment, and global head IDs. Outputs return to their original layout before the next residual or sampler update. The layer index selects the dense or MoE path.

<details>
<summary>Mermaid source for Figure 2</summary>

```mermaid
flowchart TB
    X["Packed rows<br/>Modality, position, segment"] --> H1["WS1 06 · mHC pre and modality norm"]
    H1 --> Q["WS1 07 · QKV, Q/K norm, RoPE"]
    Q --> C1["WS2 11 · CP token-to-head exchange"]
    C1 --> S["WS1 07 · Varlen attention, LSE, sinks"]
    S --> C2["WS2 11 · CP head-to-token restore"]
    C2 --> G["WS1 07 · Gating and output projection"]
    G --> H2["WS1 06 · mHC attention residual<br/>and MLP input transform"]
    H2 -->|Layers 0, 1, 38, 39| D["WS1 06 · Dense SwiGLU7"]
    H2 -->|Layers 2–37| E1["WS2 12 · EP expert-head exchange"]
    E1 --> M["WS1 08–09 · Per-head routing,<br/>expert compute, slot accumulation"]
    M --> E2["WS2 12 · EP restore original layout"]
    D --> Y["WS1 06 · mHC post / next layer"]
    E2 --> Y
    classDef ws1 fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef ws2 fill:#f3e8ff,stroke:#7e22ce,color:#581c87
    class H1,Q,S,G,H2,D,M,Y ws1
    class C1,C2,E1,E2 ws2
```

</details>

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

Start with **01–03**. Once the first real step is captured, **05, 06, and 08–09** can run in parallel with the **04→07** attention path. Use the reduced model and individual real-weight layers for WS1 diagnosis. Schedule the real-checkpoint step and full 100-step run after both CP and EP exchanges have passed their own checks.

<details>
<summary>Mermaid source for Figure 3</summary>

```mermaid
flowchart TB
    F["Foundations 01–03<br/>Weights, official fixtures, strict trace"]
    F --> L["04 + 07<br/>Layout and sink attention"]
    F --> M["06 + 08–09<br/>mHC, dense ops, per-head MoE"]
    F --> S["05<br/>Independent video/audio CFG and UniPC"]
    L --> W["10 · WS1 gate<br/>Native DiT and real-weight layers"]
    M --> W
    W --> C["11 · Ulysses CP"]
    W --> E["12 · Expert-head EP"]
    C --> G["13 · WS2 gate<br/>One full-checkpoint step on H100"]
    E --> G
    G --> R["14 · Trajectory gate<br/>100 video and audio steps"]
    S --> R
    R --> T["15 · Training gate<br/>LoRA update and reload"]
    R --> A["16 · Ablations and provenance"]
    T --> P["Phase A release gate"]
    A --> P
    R -. Parallel P1 work .-> B["17 · Native conditioning,<br/>I2VA, and decode"]
    B --> H["18 · 1080p refiner"]
    P --> J["19 · End-to-end and performance report"]
    classDef p0 fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef gate fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef p1 fill:#fef3c7,stroke:#a16207,color:#713f12
    class F,L,M,S,C,E,A p0
    class W,G,R,T,P gate
    class B,H,J p1
```

</details>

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
