
### edit_two_refs

| Arm | Probe | First drift | First operator | Latent after step 0 | Final latent | Output PSNR dB | Strict guard refusing |
|---|---|---|---|---|---|---|---|
| `A1:bump_target_h` | h coordinate of the first target row + 1 | `packed_layout.position_ids` | `block.0.rope_q` (step 0, rel 1.7e-03) | 1.72e-03 | 1.59e-01 | 26.5 | — |
| `A2:native_qk_norm` | q_norm and k_norm on provider arithmetic | none (bitwise equal) | — | 0 | 0 | ∞ (equal) | — |
| `A6:native_attention` | attention on the provider kernel | `step.0.velocity`, reference row 0 (ref 0) | `block.0.attention` (step 0, rel 8.2e-04) | 1.46e-03 | 1.36e-01 | 27.8 | — |
| `A6:native_ffn_down` | ffn_down on the provider GEMM | `step.0.velocity`, reference row 0 (ref 0) | `block.0.ffn_down` (step 0, rel 2.9e-04) | 1.37e-03 | 8.98e-02 | 30.4 | — |
| `I10:target_geometry` | every reference resized to the target canvas | `media_preprocess` | `proj_in` (step 0) | 1.41e+00 | 7.38e-01 | 13.2 | — |
| `I11:fp32_sample` | posterior sample kept in FP32 | `reference_encode.0` | `proj_in` (step 0, rel 1.2e-04) | 1.40e-03 | 9.29e-02 | 30.5 | — |
| `I12:refs_first` | reference noise drawn before the target noise | `reference_conditioning.target_noise` | `proj_in` (step 0, rel 6.5e-01) | 1.41e+00 | 8.89e-01 | 10.8 | `draw_order` |
| `I13:clean` | references not noised (t = 1) | `reference_conditioning.reference_rows` | `proj_in` (step 0, rel 1.1e-03) | 1.39e-03 | 1.01e-01 | 30.4 | — |
| `I14:all_rows` | the Euler update writes every image row | `step.0.reference_rows`, reference row 0 (ref 0) | none | 0 | 1.82e-01 | 24.4 | `fixed_reference_rows`, `trajectory_recorder` |
| `I15:none` | no latent normalization | `reference_encode.0` | `proj_in` (step 0, rel 8.2e-01) | 1.20e-02 | 3.54e-01 | 17.0 | — |
| `I15:scalar` | one scale for all channels (mean std), no shift | `reference_encode.0` | `proj_in` (step 0, rel 4.2e-01) | 7.68e-03 | 3.29e-01 | 16.7 | — |
| `I16:overlap_half` | tile overlap halved | `reference_encode.1` | `proj_in` (step 0, rel 1.2e-01) | 2.34e-03 | 1.94e-01 | 24.3 | — |
| `I16:untiled` | VAE encode and decode untiled | `reference_encode.0` | `proj_in` (step 0, rel 3.1e-01) | 4.76e-03 | 2.34e-01 | 18.5 | — |
| `I17:minus1_1` | pixels mapped to [-1, 1] at encode, back from [-1, 1] at decode | `reference_encode.0` | `proj_in` (step 0, rel 5.4e-01) | 6.00e-03 | 2.61e-01 | 14.7 | — |
| `I18:resize_float` | resize the FP32 image (bicubic, antialias), then truncate | none (bitwise equal) | — | 0 | 0 | ∞ (equal) | — |
| `I18:round` | round instead of truncate | `decode.canvas_uint8` | — | 0 | 0 | 51.3 | — |
| `I19:no_labels` | edit presentation without the Picture labels | `text.token_ids`, shape [6579] -> [6569] | `context_embedder` (step 0) | 6.78e-03 | 2.94e-01 | 21.3 | — |
| `I19:truncate64` | prompt truncated to 64 tokens | none (bitwise equal) | — | 0 | 0 | ∞ (equal) | — |
| `I1:next` | step i runs head min(i + 1, 5) | `step.0.velocity`, reference row 0 (ref 0) | `pdd_proj_out` (step 0, rel 5.9e-02) | 2.33e-03 | 2.02e-01 | 24.6 | `trajectory_recorder` |
| `I1:previous` | step i runs head max(i - 1, 0) | `step.1.velocity`, reference row 0 (ref 0) | `pdd_proj_out` (step 1, rel 5.6e-02) | 0 | 7.79e-02 | 31.3 | `trajectory_recorder` |
| `I1:shared` | every step runs head 0 | `step.1.velocity`, reference row 0 (ref 0) | `pdd_proj_out` (step 1, rel 5.6e-02) | 0 | 1.30e-01 | 30.3 | `trajectory_recorder` |
| `I20:flip_text_row` | first text row tagged image | `packed_layout.token_tags` | `block.0.norm1` (step 0, rel 8.4e-03) | 4.86e-03 | 2.37e-01 | 23.1 | `token_tags_from_ids` |
| `I20:flip_vision_row` | first vision-block row tagged text | `packed_layout.token_tags` | `block.0.norm1` (step 0, rel 1.2e-02) | 1.74e-03 | 1.49e-01 | 26.7 | `token_tags_from_ids` |
| `I21:next_index` | step i reads the timestep table of step min(i + 1, 5) | `step.0.timestep_table` | `time_proj` (step 0, rel 5.5e-03) | 3.99e-02 | 1.10e+00 | 8.5 | — |
| `I21:shared` | reference rows get the step timestep | `step.0.timestep_table`, shape [17205] -> [17204] | `time_proj` (step 0) | 4.84e-02 | 1.10e+00 | 7.1 | — |
| `I22:gather_before_head` | image rows gathered before norm_out + head | none (bitwise equal) | — | 0 | 0 | ∞ (equal) | — |
| `I23:edit_as_t2i` | edit request run on the T2I branch | `media_preprocess` | `time_proj` (step 0) | 1.41e+00 | 1.11e+00 | 9.7 | `trajectory_inputs` |
| `I24:rewrite` | prompt rewritten before presentation (simulated) | `text.token_ids`, shape [6579] -> [6592] | `context_embedder` (step 0) | 4.79e-03 | 1.92e-01 | 24.3 | — |
| `I2:cast` | each head rounded through BF16 (unsealed bank) | `step.0.velocity`, reference row 0 (ref 0) | `pdd_proj_out` (step 0, rel 1.1e-03) | 4.97e-05 | 1.34e-01 | 27.2 | — |
| `I3:generic` | linspace(1, 0, 7) six-step grid | `schedule.sigmas` | none | 2.13e-01 | 3.49e-01 | 19.7 | `released_schedule` |
| `I3:shifted` | released grid shifted by 3: 3s / (1 + 2s) | `schedule.sigmas` | none | 3.40e-02 | 2.86e-01 | 21.6 | `released_schedule` |
| `I4:sample_dtype` | update in BF16 (the transformer dtype), stored back as FP32 | `step.0.latent`, target row 6528 | none | 2.40e-03 | 8.59e-02 | 30.7 | — |
| `I4:x0_blend` ‡ | x0 = x + s v, noise = x - (1 - s) v, x' = (1 - s') x0 + s' noise | `step.0.latent`, target row 6528 | none | 4.38e-08 | 7.20e-02 | 31.5 | — |
| `I5:round16` | canvas sides rounded to 16 | none (bitwise equal) | — | 0 | 0 | ∞ (equal) | `canvas_contract` |
| `I5:round64` | canvas sides rounded to 64 | none (bitwise equal) | — | 0 | 0 | ∞ (equal) | `canvas_contract` |
| `I6:no_min_area` | generate at the requested size (no minimum-area upscale) | none (bitwise equal) | — | 0 | 0 | ∞ (equal) | `canvas_contract` |
| `I7:channel_last` | rows packed (ph, pw, c) instead of (c, ph, pw), unpacked back | `reference_conditioning.reference_rows` | `proj_in` (step 0, rel 1.2e+00) | 1.40e+00 | 1.34e+00 | 7.3 | — |
| `I8:torch_grid` | spatial axes from torch.linspace (float64) | `packed_layout.position_ids` | none | 0 | 0 | ∞ (equal) | — |
| `I8:unscaled` | spatial coordinates not scaled by 32 | `packed_layout.position_ids` | `block.0.rope_q` (step 0, rel 7.5e-01) | 2.87e-02 | 9.57e-01 | 9.9 | — |
| `I9:swap_vae` | VAE inputs of references 1 and 2 swapped, text unchanged | `media_preprocess` | `proj_in` (step 0, rel 8.8e-01) | 4.74e-03 | 2.13e-01 | 23.6 | — |

Guard arms:

- `I22:local_indices`: refused by `OutputGatherError`: the selection was built for 32 packed rows, the ranks hold a sequence of 64: image indices must be sequence-wide, not local
- `I2:missing`: refused by `HeadArtifactError`: PDD heads: missing ['pdd_proj_out.5.bias', 'pdd_proj_out.5.weight'], unexpected []
- `I2:reordered`: refused by `HeadArtifactError`: head 0 is not released head 0 (it is released head 1)

### t2i_upscaled

| Arm | Probe | First drift | First operator | Latent after step 0 | Final latent | Output PSNR dB | Strict guard refusing |
|---|---|---|---|---|---|---|---|
| `A1:bump_target_h` | h coordinate of the first target row + 1 | `packed_layout.position_ids` | `block.0.rope_q` (step 0, rel 3.3e-03) | 1.07e-03 | 1.40e-01 | 25.4 | — |
| `A2:native_qk_norm` | q_norm and k_norm on provider arithmetic | none (bitwise equal) | — | 0 | 0 | ∞ (equal) | — |
| `A6:native_attention` | attention on the provider kernel | `step.0.velocity`, target row 0 | `block.0.attention` (step 0, rel 1.3e-03) | 6.73e-04 | 1.46e-01 | 24.3 | — |
| `A6:native_ffn_down` | ffn_down on the provider GEMM | `step.0.velocity`, target row 0 | `block.0.ffn_down` (step 0, rel 2.9e-04) | 6.89e-04 | 1.70e-01 | 23.0 | — |
| `I15:none` | no latent normalization | `decode.canvas_uint8` | — | 0 | 0 | 17.3 | — |
| `I15:scalar` | one scale for all channels (mean std), no shift | `decode.canvas_uint8` | — | 0 | 0 | 16.8 | — |
| `I16:overlap_half` | tile overlap halved | `decode.canvas_uint8` | — | 0 | 0 | 36.6 | — |
| `I16:untiled` | VAE encode and decode untiled | `decode.canvas_uint8` | — | 0 | 0 | 18.1 | — |
| `I17:minus1_1` | pixels mapped to [-1, 1] at encode, back from [-1, 1] at decode | `decode.canvas_uint8` | — | 0 | 0 | 16.9 | — |
| `I18:resize_float` | resize the FP32 image (bicubic, antialias), then truncate | `resize.output_uint8` | — | 0 | 0 | 43.2 | — |
| `I18:round` | round instead of truncate | `decode.canvas_uint8` | — | 0 | 0 | 51.1 | — |
| `I19:truncate64` | prompt truncated to 64 tokens | `text.token_ids`, shape [313] -> [64] | `context_embedder` (step 0) | 1.61e-02 | 6.55e-01 | 13.2 | — |
| `I1:next` | step i runs head min(i + 1, 5) | `step.0.velocity`, target row 0 | `pdd_proj_out` (step 0, rel 3.3e-02) | 2.61e-03 | 1.87e-01 | 22.6 | `trajectory_recorder` |
| `I1:previous` | step i runs head max(i - 1, 0) | `step.1.velocity`, target row 0 | `pdd_proj_out` (step 1, rel 2.4e-02) | 0 | 8.83e-02 | 28.5 | `trajectory_recorder` |
| `I1:shared` | every step runs head 0 | `step.1.velocity`, target row 0 | `pdd_proj_out` (step 1, rel 2.4e-02) | 0 | 1.45e-01 | 27.3 | `trajectory_recorder` |
| `I20:flip_text_row` | first text row tagged image | `packed_layout.token_tags` | `block.0.norm1` (step 0, rel 1.5e-02) | 5.54e-03 | 3.01e-01 | 19.1 | `token_tags_from_ids` |
| `I21:next_index` | step i reads the timestep table of step min(i + 1, 5) | `step.0.timestep_table` | `time_proj` (step 0, rel 7.8e-03) | 2.92e-02 | 8.96e-01 | 9.3 | — |
| `I22:gather_before_head` | image rows gathered before norm_out + head | none (bitwise equal) | — | 0 | 0 | ∞ (equal) | — |
| `I24:rewrite` | prompt rewritten before presentation (simulated) | `text.token_ids`, shape [313] -> [326] | `context_embedder` (step 0) | 3.27e-03 | 2.95e-01 | 18.2 | — |
| `I2:cast` | each head rounded through BF16 (unsealed bank) | `step.0.velocity`, target row 0 | `pdd_proj_out` (step 0, rel 1.6e-03) | 4.86e-05 | 1.29e-01 | 26.3 | — |
| `I3:generic` | linspace(1, 0, 7) six-step grid | `schedule.sigmas` | none | 1.93e-01 | 4.68e-01 | 14.6 | `released_schedule` |
| `I3:shifted` | released grid shifted by 3: 3s / (1 + 2s) | `schedule.sigmas` | none | 3.09e-02 | 3.36e-01 | 17.6 | `released_schedule` |
| `I4:sample_dtype` | update in BF16 (the transformer dtype), stored back as FP32 | `step.0.latent`, target row 0 | none | 2.40e-03 | 1.20e-01 | 26.7 | — |
| `I4:x0_blend` ‡ | x0 = x + s v, noise = x - (1 - s) v, x' = (1 - s') x0 + s' noise | `step.0.latent`, target row 0 | none | 4.35e-08 | 9.97e-02 | 27.8 | — |
| `I5:round16` | canvas sides rounded to 16 | refused after `text.prompt_embeds`: ValueError | — | — | — | — | `canvas_contract` |
| `I5:round64` | canvas sides rounded to 64 | `media_preprocess` | `proj_in` (step 0) | — | — | 9.6 | `canvas_contract` |
| `I6:no_min_area` | generate at the requested size (no minimum-area upscale) | `media_preprocess` | `proj_in` (step 0) | — | — | 9.1 | `canvas_contract` |
| `I7:channel_last` | rows packed (ph, pw, c) instead of (c, ph, pw), unpacked back | `reference_conditioning.image_rows`, target row 0 | `proj_in` (step 0, rel 1.4e+00) | 1.40e+00 | 1.34e+00 | 7.2 | — |
| `I8:torch_grid` | spatial axes from torch.linspace (float64) | `packed_layout.position_ids` | none | 0 | 0 | ∞ (equal) | — |
| `I8:unscaled` | spatial coordinates not scaled by 32 | `packed_layout.position_ids` | `block.0.rope_q` (step 0, rel 9.2e-01) | 2.27e-02 | 9.68e-01 | 9.3 | — |

Guard arms:

- `I22:local_indices`: refused by `OutputGatherError`: the selection was built for 32 packed rows, the ranks hold a sequence of 64: image indices must be sequence-wide, not local
- `I23:t2i_as_edit`: refused by `PresentationError`: an edit needs at least one reference image
- `I2:missing`: refused by `HeadArtifactError`: PDD heads: missing ['pdd_proj_out.5.bias', 'pdd_proj_out.5.weight'], unexpected []
- `I2:reordered`: refused by `HeadArtifactError`: head 0 is not released head 0 (it is released head 1)
