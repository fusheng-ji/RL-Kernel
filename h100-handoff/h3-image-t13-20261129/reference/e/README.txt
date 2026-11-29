B200 reference for T13-e (h3_image_ablation_overlay, #887), e6dc54a62, released weights, one job.
  head.txt / tree.txt          full head SHA and HEAD^{tree} the H100 checkout must match
  summary-b200-e6dc54a62.json  merged runner summary (all 77 arms, both fixtures; no paths)
  tables-b200.txt              per-arm table: first drift, first operator, step-0 / final latent rel L2, PSNR, guards
  texts-b200.json              token counts and presentation hashes of the text phase
  peaks-b200.txt               per-call CUDA peaks and nvidia-smi peaks per GPU
  timing-b200.txt              phase, shard, test and strict-run times
  pytest-new-b200.txt          tests/models/minimax_h3_image/test_h3_image_ablation.py, one GPU (72 passed)
  pytest-suite-b200.txt        tests/models/minimax_h3_image, one GPU (650 passed, 25 skipped)
The arm results equal the #887 body's evidence byte for byte (same artifact hash per arm), except I4:x0_blend (the fix).
