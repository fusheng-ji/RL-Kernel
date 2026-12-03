# H100 results: H3 grid "same bytes, less work" (PR A, RFC #420 `cuda_perf_closeout` step 3), handoff `1f9d1eae9`

Run 12-03 in the 2 x 4 holder `<JOB_6>` (node-a, node-b). Trees as in the README: `A` = `d22291c3a` (#889, the FA4 grid
round's build, reused), `B` = `0337f92c3` (PR A), `C` = `04035119a` (S5's fixed tool); `B` and `C` built strict on an H100
node (`env-{A,B,C}.txt`); every `status-*` file empty. `<E>` = the FA4 grid round's environment (torch 2.14.0+cu130,
vLLM 0.33.0). No NCCL variable set (`S2/nccl-env.txt` empty). Nothing installed, no file changed, nothing rerun.

| Step | Allocation (`allocation.txt`) | Result |
|---|---|---|
| S1 tests, tree B | 1 x 4, node-b of `<JOB_6>` | `336 passed, 11 skipped`, exit 0; `test_h3_parallel_same_bytes.py` 72 passed |
| S4 collective timing | 1 x 4, node-b of `<JOB_6>` | exit 0 for A and B; B faster (TP4): FP32 all-reduce 2148x5376 0.554 -> 0.495 ms, FP32 RS+AG 0.494 -> 0.377 ms, BF16 all-gather 537x5376 0.150 -> 0.145 ms (`S4/{A,B}.json`) |
| S5 attention candidates, tree C | 1 x 1, one GPU of node-b | `report.json` with every candidate; see below |
| S2 digests | 2 x 4, node-a + node-b of `<JOB_6>`, 8 ranks (4 per node) | 14 of 14 runs exit 0 (6 rows per tree + 2 controls on B) |
| S3 compare | CPU (login node) | **`VERDICT DIFFERENT`**, `exit=1` |

## S3: **not met** (expected: every row `0 differ`)

| Row | Values (8 ranks) | Differ | First differing keys (rank 0) |
|---|---:|---:|---|
| `g5_nosp_recipe` | 64,896 | 0 | |
| `g5_ulysses_928` | 64,896 | 0 | |
| `g5_ulysses_recipe` | 64,896 | 0 | |
| `tp4_cp2_s925_lora` | 34,000 | **2,142** | `input_grads.encoder_hidden_states`, `snapshots.context_embedder.grad`, `snapshots.refiner.0.grad` |
| `tp4_cp2_s928_lora` | 34,000 | **23,284** | `audio`, `input_grads.audio_hidden_states`, `input_grads.encoder_hidden_states` |
| `tp4_cp2_sp_s928_lora` | 34,000 | **23,281** | `audio`, `input_grads.audio_hidden_states`, `input_grads.encoder_hidden_states` |

The G5 rows are byte-equal between the trees (194,688 values, as on B200). The three model rows are not (102,000
values, 48,707 differ; B200: 136,016 model values, 0 differ). Both trees' dumps are in `S2/{A,B}/<row>/digests-rank*.json`.

## S2 report gates: model rows **not met** (expected `all_bitwise` true)

- **Model rows (grid against one GPU, in the same process):** `all_bitwise` false in A for all three rows and in B for
  `tp4_cp2_s925_lora` and `tp4_cp2_s928_lora`; **true only for B `tp4_cp2_sp_s928_lora`**. The false checks are the
  same in every such row: `audio_velocity_bitwise`, `video_velocity_bitwise`, `block_outputs_bitwise`,
  `block_output_gradients_bitwise`, `lora_gradients_bitwise`, `input_grad.{hidden_states, encoder_hidden_states,
  audio_hidden_states}`.
- **G5 rows:** `pass` true on 8/8 ranks in both trees (blocks, refiner and their repeats bitwise), every canonical
  tensor held.
- **Controls fail as stated:** `B/inject_block` `all_bitwise` false; `B/g5_inject_928` `pass` false (7/8 ranks pass,
  `inject_detected`).
- G5 seconds of the first grid step, rank 0, A -> B: `g5_ulysses_928` 7.35 -> 6.28 s, `g5_ulysses_recipe` 22.18 ->
  8.25 s, `g5_nosp_recipe` 59.57 -> 20.91 s (canonical one-GPU step 17.0-25.5 s in both; `grid_seconds_per_step` in the
  reports).

## S5 (reported, not a gate), 4,296 rows

`sdpa_flash_detalg` repeats bitwise but is not invariant to batch or head shards; `sdpa_efficient_detalg` is bitwise in
all three checks; `sdpa_cudnn_detalg`: `RuntimeError: No available kernel`; `fa4_deterministic`, `flex`, `h3_full_553`
and `h3_flash_576` bitwise in all three; `fa4`, `sdpa_flash` and `sdpa_cudnn` not repeatable. This is what B200 showed.

Not sent: the `export/` tensor directories of the G5 rows (about 19 GB) and the build logs.
