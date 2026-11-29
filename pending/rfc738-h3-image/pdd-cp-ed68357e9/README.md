# RFC #738 `image_transformer_output_gather` + `ws2_image_pdd_cp`, B200

Code: fork `feat/h3-image-output-gather` (`bc115ca8b`) and `feat/h3-image-pdd-cp` (grids at `ed68357e9`; `c4c53fc20` adds only the Diffusers probe tool).

- `grids/<grid>/summary.json`: `tools/validation/models/h3_image_pdd_cp.py` on the released weights and the captured step inputs of `t2i_upscaled` (4,383 rows) and `edit_two_refs` (17,203 rows). Each grid against the one-GPU canonical run `Grid(1, 1)`; `per_rank` holds every rank's flags. `tp2-cp1-ring` also carries `ws1_vs_canonical`, the distance to the #870 single-GPU loop. `<fixture>.records.json`: the six step records.
- `probe/<mode>/summary.json`: `tools/validation/models/h3_image_diffusers_parallel_probe.py` at `c4c53fc20`, Diffusers 875373ac under its own Ulysses / ring / TP plans on 2 and 4 GPUs against itself on one GPU, `_native_cudnn` attention.
- `pdd-cp-loop-seconds.png`: six-step loop time per grid, drawn by `plot_loop.py` from `grids/`.
- `tests.txt`: pytest results of the same jobs.
