# [RFC][MAGI-2 Preview][CUDA] WS1/WS2 kernel roadmap, native train/rollout consistency, and integration

| Field | Value |
| --- | --- |
| Status | Draft |
| Initial target | 114B Preview, 540p T2VA, BF16 backbone, one 8×H100 node, `CP8/EP8`. ROCm follows the same roadmap as a separate P1 track (rows 36–42) |
| Related RFCs | [MiniMax-H3-Image #738](https://github.com/RL-Align/RL-Kernel/issues/738), [Kimi-K3.1-Pro #924](https://github.com/RL-Align/RL-Kernel/issues/924), [Vidu-S3 #1015](https://github.com/RL-Align/RL-Kernel/issues/1015). Template [#415](https://github.com/RL-Align/RL-Kernel/issues/415), ablation taxonomy [#230](https://github.com/RL-Align/RL-Kernel/issues/230), operator groups [#872](https://github.com/RL-Align/RL-Kernel/issues/872) |
| PR base | To be confirmed with maintainers; proposed integration branch `test-magi2` |

## 1. Motivation and scope

Implement MAGI-2 Preview checkpoint loading, the DiT, the sampler, rollout, and training replay in RL-Kernel. Given the same checkpoint, text conditioning, initial video and audio noise, and CUDA runtime profile, **native rollout and training replay must produce identical predictions, scheduler state, and latents at every step of the released 100-step schedule**. The first release also verifies one LoRA update on the real checkpoint and reloads the updated adapter into rollout.

Run SandAI's official code in a separate reference environment to generate fixtures and comparison results. RL-Kernel loads the official weights directly. FastVideo is excluded from runtime dependencies, model code, checkpoint conversion, and validation.

- **Phase A: initial release.** Use sealed conditioning for 540p text-to-audio-video (T2VA). Close the WS1 operator, WS2 distributed, 100-step trajectory, and single-update training gates.
- **Phase B: media pipeline.** Add native text conditioning, 540p decoding, and image-to-audio-video (I2VA). Qualify the 1080p refiner in isolation before connecting it to the full pipeline.
- **ROCm track (P1).** Re-qualify the CUDA contracts on ROCm after the CUDA references exist (rows 36–42). It is a separate platform verdict, not a claim of CUDA/ROCm byte identity.
- **Follow-up work.** Other rollout frameworks, the 480B flagship, and stochastic RL sampling. Preview's deterministic UniPC trajectory is evaluated through per-step predictions and latents. Transition log-probabilities, importance ratios, and KL require a separately defined stochastic transition law. [Preview model card](https://huggingface.co/sand-ai/MAGI-2-preview) · [480B release](https://sand.ai/blog/magi-2)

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

![MAGI-2 model data flow, video and audio sampling, and train/rollout comparison](../assets/rfc/magi2-preview/architecture.svg)

The official reference supplies sealed inputs and comparison tensors. Native rollout and training replay make independent passes through the same 100-step loop, advancing the video and audio state separately. Injecting a saved step state helps locate the first divergence.

![One MAGI-2 Preview block showing mHC, attention sinks, dense and MoE paths, and CP/EP exchanges](../assets/rfc/magi2-preview/block-ws1-ws2.svg)

CP and EP each have a pair of exchanges. The implementation preserves logical token, segment, and global head IDs. Outputs return to their original layout before the next residual or sampler update. The layer index selects the dense or MoE path.

## 3. Reuse audit and numerical contract

| Classification | Scope |
| --- | --- |
| **Reuse and qualify** | RL-Kernel's deterministic BF16 GEMM, RMSNorm, MoE route-plan infrastructure, runtime provenance, and model-chain test harness. Qualify MAGI-2 shapes, casts, reductions, and backward paths. |
| **Extend** | LSE and sink gradients for variable-length attention; modality-specific positions and projections; per-head routing records, SwiGLU7 expert compute, and strict slot accumulation; forward and backward CP/EP mappings. |
| **New** | Official checkpoint loading, four-stream mHC, MAGI-2 packing and unpacking, separate video and audio CFG and UniPC, native rollout and replay, and model-specific conditioning and decoding. |

**Official-reference accuracy and native strict consistency have separate verdicts.** Weight mappings, structural indices, schedules, and directly comparable state must match exactly. Floating-point operator accuracy is checked against an independent FP32 reference fed the same input values, using a comparator profile fixed before sign-off. Native strict comparisons require byte equality within one backend profile (CUDA or ROCm). Cross-vendor byte identity is not claimed; each platform is compared with the same official reference and the same independent FP32 reference. Record actual kernels, dtypes, rank order, and fallback state. Strict mode rejects unsupported shapes and topologies. [RL-Kernel WS1 numerical standard](ws1-numerical-precision-standard.md)

`denoise_step` takes the current video and audio latents, positive and negative conditioning, packed metadata, the timestep, and both UniPC histories. It returns predictions for both CFG branches, guided velocities, and the next video and audio states. The rollout and training entry points advance their own state from the same initial input. On a mismatch, replay can inject the saved state for one step to distinguish local arithmetic drift from drift accumulated in earlier steps.

`manifest.json` pins source revisions, weights, adapter version, and runtime. `trajectory.jsonl` records per-step input, prediction, and state hashes. On failure, retain tensors from the first divergent step and report the `layer / operator / modality / global row / head` where applicable.

## 4. Work-item table

Status: Open · In progress · In review · Merged. **Reuse / qualify** requires MAGI-2-specific gates; **Extend** specializes existing code; **New** adds a missing model or integration path. Leave Owner blank until claimed; claim as `CUDA @handle`. Unit tests need no large weights. Large tensors stay outside Git; evidence goes in a reproducible manifest plus a compact report. Each PR records its input fixture, invocation, comparison result and unqualified paths. Rows 01, 02, 04, and 08 have no prerequisites and can open in parallel (CPU checks only).

| # | Work item | Scope / acceptance and dependencies | Track / platform | Reuse | Owner | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | checkpoint_identity | Pin SandAI code `073c84f…` and weights `2dea51b…`, config, index and component hashes. Metadata-only validator: wrong revisions, missing shards or keys, incompatible layer/expert metadata are rejected with actionable errors. Separate published hashes from locally verified ones; record the license check.<br><sub>Depends on: —</sub> | foundation P0<br><sub>CUDA + ROCm</sub> | New |  | Open |
| 02 | reference_capture_harness | Opt-in capture harness for an external SandAI checkout (hooks and raw artifact output only). A mock runtime emits text, initial noise, one block boundary and one scheduler step; original return values are preserved; a requested-but-missing tap is reported; imports without SandAI installed.<br><sub>Depends on: —</sub> | foundation P0<br><sub>CUDA + ROCm</sub> | New |  | Open |
| 03 | official_fixtures_t2va | Export the official 540p T2VA fixture set (seed 42) from the pinned runtime into the evidence schema: text, both noise tensors, packed metadata and positions, one real dense and one real MoE layer, representative step I/O. Two runs each for stock and deterministic settings on H100, with observed drift.<br><sub>Depends on: 01, 02, 04</sub> | foundation P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 04 | evidence_schema | Versioned evidence schema and strict comparison primitives on synthetic traces (no model or capture imports). Round-trip a passing trace; negative fixtures detect changed tensor hash, wrong model/profile identity, missing or duplicate steps, non-finite summaries; report first mismatching step and tensor key.<br><sub>Depends on: —</sub> | foundation P0<br><sub>CUDA + ROCm</sub> | New |  | Open |
| 05 | strict_backend_profile | Strict backend profile and runtime readback contract with injected test providers: requested vs actual IDs, dtype, topology, fallback state. Unknown shapes/topologies and unapproved fallbacks fail before comparison.<br><sub>Depends on: 01, 04</sub> | foundation P0<br><sub>CUDA + ROCm</sub> | Extend |  | Open |
| 06 | packed_layout | Packed-layout contract and inverse mapping. Exact round-trip for two unequal CFG segments; moving a sample preserves its canonical output; inconsistent offsets, tags or padding rejected; matches one captured official layout.<br><sub>Depends on: 03, 04</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 07 | modality_positions_rope | Modality position tables and RoPE phase inputs match captured video, audio and text coordinates and declared casts. Row permutation follows the position map; a wrong coordinate is detected at the RoPE input.<br><sub>Depends on: 06</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | Extend |  | Open |
| 08 | flow_unipc_state | Standalone Flow UniPC state machine for one modality (`order=2`, `bh2`, shift 7), independent of DiT, CFG and trace schema. CPU tests: schedule, first-step warm-up, full-history update, terminal update, reset.<br><sub>Depends on: —</sub> | WS1 P0<br><sub>CUDA + ROCm</sub> | New |  | Open |
| 09 | dual_cfg_unipc | Bind video/audio CFG (5.0 / 7.0) and two independent UniPC states to a sampler step. With captured cond/uncond predictions, match velocities, histories and updated latents at start, steady and terminal steps. Perturbing one modality's history leaves the other update byte-identical.<br><sub>Depends on: 03, 04, 08</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 10 | modal_dense_swiglu7 | Modality normalization and projections plus dense SwiGLU7. Forward, input and parameter gradients vs FP32 reference; batch invariance with an unrelated row; captured real dense layer under the declared profile (real-weight check needs 17 or the 03 weight slice).<br><sub>Depends on: 03, 05</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | Reuse / qualify |  | Open |
| 11 | mhc_sinkhorn | Four-stream mHC pre/post transforms and Sinkhorn reduction in isolation. Pre, post and residual tensors vs independent reference, forward and backward; recompute and an unrelated packed row preserve the strict result.<br><sub>Depends on: 03, 05</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 12 | attention_io_transforms | QKV, Q/K norm, RoPE, gating and output projection. Match reference at transformed Q/K/V and projection output, with backward; restoring packed rows preserves the canonical result.<br><sub>Depends on: 05, 07</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | Extend |  | Open |
| 13 | varlen_sink_attention | Varlen attention with LSE and learnable sinks on precomputed Q/K/V. Output, LSE and Q/K/V/sink gradients vs padded FP32 oracle; unequal segment lengths, empty segment boundaries, isolation between segments.<br><sub>Depends on: 05, 06</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | Extend |  | Open |
| 14 | mh_moe_router | Per-head sigmoid router with correction bias and stable route plan. Expert IDs and slot order under the declared tie rule; bias changes selection but not the unbiased weight formula; non-ties, ties, near-ties, selected-weight gradients; ×4.9 scaling.<br><sub>Depends on: 03, 05</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | Extend |  | Open |
| 15 | routed_expert_swiglu7 | Routed expert GEMM and SwiGLU7 forward/backward for a supplied route plan. Reduced data vs independent FP32 loop; empty experts; a sliced real-weight expert group (needs 17 or the 03 weight slice); reordering unrelated expert work preserves each result.<br><sub>Depends on: 03, 05</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | Extend |  | Open |
| 16 | slot_accumulation_moe_layer | Deterministic slot accumulation and the complete routed MoE layer. Fixed routes isolate accumulation; a real MoE layer with dynamic routing compares IDs, weights, output and backward; changing accumulation order is detectable.<br><sub>Depends on: 14, 15</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | Extend |  | Open |
| 17 | safetensors_loader | Direct safetensors loading and logical weight mapping, no conversion. Sharded official-layout fixtures; canonical tensor hashes; missing, duplicate or incompatible weights reported; real index validated without full device residency.<br><sub>Depends on: 01</sub> | WS1 P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 18 | native_preview_dit | Assemble the native Preview DiT and qualify the WS1 path. Reduced mixed dense/MoE chain on one device end to end including backward; at least one captured real dense and one real MoE layer with intermediate comparisons.<br><sub>Depends on: 07, 10, 11, 12, 13, 16, 17</sub> | WS1 gate P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 19 | ulysses_plan | Ulysses rank, token, head and padding plan without collectives. Index-only round-trip restores global IDs for ragged examples at CP2/4/8; invalid split or layout rejected before communication.<br><sub>Depends on: 06</sub> | WS2 P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 20 | ulysses_cp_exchange | Forward and inverse exchanges bound to attention. CP2/CP4 CUDA fixtures: valid rows in canonical order; output and tested gradients byte-equal to the one-device strict result; record actual exchange and rank order.<br><sub>Depends on: 13, 18, 19</sub> | WS2 P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 21 | ep_head_plan | Expert-head ownership and dummy-slot plan without collectives. 12-head partition round-trips at EP2/4/8 (four dummy slots at EP8); real heads assigned exactly once; dummy slots have no checkpoint owner.<br><sub>Depends on: 01</sub> | WS2 P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 22 | ep_head_exchange | Forward and reverse expert-head exchanges bound to MoE. EP2/EP4 CUDA fixtures: routed output and tested gradients byte-equal to one-device strict; no padded-head or padded-row contribution survives restoration.<br><sub>Depends on: 16, 18, 21</sub> | WS2 P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 23 | cp_ep_reduced_pairs | Combined CP/EP path on the reduced model: one device vs paired CP2/EP2 and CP4/EP4, including tested gradients, byte-equal for valid outputs.<br><sub>Depends on: 20, 22</sub> | WS2 gate P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 24 | full_weights_step_cp8_ep8 | One real 40-layer denoising step on one 8×H100 node with `CP8/EP8`: both CFG branches finite, actual strict backend readback, official same-input step comparison, dummy heads and padding rows discarded.<br><sub>Depends on: 17, 23</sub> | WS2 gate P0<br><sub>CUDA, 8×H100, then ROCm (36–42)</sub> | New |  | Open |
| 25 | rollout_replay_wiring | Native `denoise_step` wired into rollout and gradient-capable replay, each with its own state. Reduced CUDA fixture advances both over multiple steps with exact predictions, histories and latents; saved-step replay isolates injected drift; a second request starts with empty history.<br><sub>Depends on: 09, 18</sub> | trajectory P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 26 | native_rollout_replay_100 | Released 100-step T2VA gate on the full checkpoint from the same sealed inputs: 100 evaluations and 100 updates per scheduler per run; both branch predictions, guided velocities, histories and both latents byte-equal at all 100 steps; full trace persisted.<br><sub>Depends on: 24, 25</sub> | trajectory gate P0<br><sub>CUDA, 8×H100, then ROCm (36–42)</sub> | New |  | Open |
| 27 | lora_attn_out_backward | LoRA on attention output projections; base frozen; finite LoRA gradients with expected nonzero entries on the real checkpoint; checkpoint recomputation passes the declared gradient profile and strict forward comparison.<br><sub>Depends on: 24, 25</sub> | training P0<br><sub>CUDA, 8×H100, then ROCm (36–42)</sub> | New |  | Open |
| 28 | optimizer_adapter_reload | One optimizer step, versioned adapter export and rollout reload. At least one adapter tensor changes; artifact reloads with expected version and hash on all owning ranks; stale version rejected; post-update training and rollout match on a fixed step.<br><sub>Depends on: 26, 27</sub> | training gate P0<br><sub>CUDA, 8×H100, then ROCm (36–42)</sub> | New |  | Open |
| 29 | ablation_and_provenance | Run A01–A07 (map to the #230 taxonomy where applicable), keep passing and failing artifacts, verify first-divergence attribution and actual kernel readback. Invariance control has zero drift; version-mismatch probe rejects before tensor comparison.<br><sub>Depends on: 05, 26, 28</sub> | validation P0<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 30 | native_text_conditioning | Native Qwen3.5 text conditioning for positive and negative branches. Token IDs, lengths and presentation match exactly; embeddings compared under the declared profile; T2VA with native vs injected conditions reports first divergence.<br><sub>Depends on: 03, 26</sub> | Phase B P1<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 31 | i2va_image_conditioning | 540p I2VA conditioning routed into both CFG branches: resize/pad, latent and special-token shapes, modality positions, conditioning time 0, unchanged reference rows on a real fixture; injected vs native compared separately.<br><sub>Depends on: 07, 30</sub> | Phase B P1<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 32 | decode_and_mux_540p | Video decode, audio decode and mux from sealed 540p latents. Frame count and rate, waveform sample count and rate, A/V duration; per-stream comparison and container metadata recorded separately. Needs neither 30 nor 31.<br><sub>Depends on: 03, 26</sub> | Phase B P1<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 33 | refiner_boundary | Refiner input boundary and independent scheduler as a fixture-driven module: interpolation, re-noise, window-index construction, all five updates with fixed predictions; Preview audio preserved.<br><sub>Depends on: 26</sub> | Phase B P1<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 34 | refiner_1080p_integration | Native 1080p refiner and Turbo VAE connected to Preview. Real-weight refiner parity from sealed inputs before the full `100+5` run; five refiner updates, latent and decode artifacts, unchanged audio handoff.<br><sub>Depends on: 30, 31, 32, 33</sub> | Phase B P1<br><sub>CUDA, then ROCm (36–42)</sub> | New |  | Open |
| 35 | e2e_profile_and_perf | Official reference vs native strict on matched input, hardware and topology: drift, first-request and steady-state stage timing, peak device memory, backend identities. Decode and refiner timings kept separate.<br><sub>Depends on: 28, 29</sub> | integration P1<br><sub>CUDA + ROCm</sub> | New |  | Open |
| 36 | rocm_strict_backend_profile | ROCm provider for the row 05 readback contract: requested vs actual kernel IDs, dtype, topology, fallback state on the pinned ROCm target (MI300X/MI355X, GPU model, ROCm and RCCL versions recorded). Unsupported shapes or topologies fail closed.<br><sub>Depends on: 05</sub> | ROCm P1<br><sub>ROCm</sub> | Extend |  | Open |
| 37 | rocm_gemm_norm_modal_ops | Qualify deterministic BF16 GEMM, RMSNorm, modality projections, dense SwiGLU7 and four-stream mHC on ROCm at the MAGI-2 shapes: forward and backward vs the FP32 reference, batch invariance, one captured real dense layer.<br><sub>Depends on: 10, 11, 36</sub> | ROCm P1<br><sub>ROCm</sub> | Reuse / qualify |  | Open |
| 38 | rocm_sink_attention | Varlen attention with LSE and learnable sinks, forward and backward, on a ROCm attention backend (CK/aiter class). Same cases as row 13: unequal and empty segments, isolation, padded FP32 oracle.<br><sub>Depends on: 13, 36</sub> | ROCm P1<br><sub>ROCm</sub> | Extend |  | Open |
| 39 | rocm_moe_router_experts | Per-head router, routed expert SwiGLU7 and deterministic slot accumulation on ROCm. Route IDs and slot order under the declared tie rule match the CUDA contract; empty experts; backward; accumulation-order change is detectable.<br><sub>Depends on: 16, 36</sub> | ROCm P1<br><sub>ROCm</sub> | Extend |  | Open |
| 40 | rocm_native_dit_gate | Native Preview DiT on ROCm: reduced mixed dense/MoE chain including backward, plus captured real dense and MoE layers, byte-equal between rollout and replay within the ROCm profile; accuracy vs the FP32 reference and the official fixtures.<br><sub>Depends on: 18, 37, 38, 39</sub> | ROCm gate P1<br><sub>ROCm</sub> | New |  | Open |
| 41 | rocm_cp_ep_full_step | Ulysses CP and expert-head EP over RCCL: reduced-model one device vs CP2/EP2 and CP4/EP4 byte-equal on valid rows and tested gradients; then one real 40-layer step at `CP8/EP8` on one 8-GPU ROCm node with dummy heads and padding rows discarded.<br><sub>Depends on: 23, 24, 40</sub> | ROCm gate P1<br><sub>ROCm, 8 GPUs</sub> | New |  | Open |
| 42 | rocm_trajectory_and_training | 100-step T2VA rollout vs replay byte-equal at every step within the ROCm profile; one LoRA update on the real checkpoint with adapter reload and repeated forward parity. Reported as a separate ROCm cell next to the CUDA result.<br><sub>Depends on: 26, 28, 41</sub> | ROCm gate P1<br><sub>ROCm, 8 GPUs</sub> | New |  | Open |

## 5. Recommended sequence

![MAGI-2 Preview 42-row dependency roadmap](../assets/rfc/magi2-preview/roadmap.svg)

**Critical path.** Rows 01, 02, 04 and 08 can open in parallel (CPU checks only). Real fixture capture (03), the strict backend profile (05), direct loading (17) and expert ownership planning (21) follow as soon as their own prerequisites land. WS1 closes at row 18. CP and EP converge at row 23, and the real 40-layer step is row 24; row 25 can already wire the reduced sampler and replay. The full trajectory closes at row 26, adapter reload at row 28, and Phase A sign-off at row 29. Phase B can begin after row 26 without waiting for rows 27–29. Each row still follows its own prerequisites. ROCm rows 36–42 start once the matching CUDA reference rows exist (36 after 05, 37–39 after 10/11/13/16, 40 after 18, 41 after 23–24, 42 after 26 and 28) and need an 8-GPU ROCm node for rows 41–42.

## 6. Baselines, ablations, and acceptance gates

### Comparison arms

| Arms | Purpose |
| --- | --- |
| **S0: official stock / S1: official deterministic** | Repeat on identical inputs. Measure run-to-run drift for both official configurations before comparing either with the native implementation. |
| **R0: independent operator reference / R1: native strict rollout** | Verify operator definitions, dtypes, layouts, and actual kernels. On the full checkpoint, record the first divergence and its effect on the trajectory. |
| **R1: rollout / R2: training replay** | Recompute dynamic routing, predictions, and sampler updates from the same weight version. Repeat after reloading the updated LoRA adapter. |

### Model-specific ablations

Map each probe to the #230 taxonomy where one applies. Change one factor per probe. Hold all other inputs and runtime settings fixed.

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
- **ROCm.** Rows 36–42 pass on a pinned ROCm target with the same gate definitions. Results are reported as a separate cell; CUDA sign-off does not wait for them.
- **Phase A release.** Rows 01–29 pass. Reproduce the results in an environment with RL-Kernel's runtime dependencies, the official weights, and the sealed inputs.

If interested, comment below with the **exact work-item row**, target hardware and proposed PR scope.
