# RFC #738 `image_perf_closeout`: B200 evidence

H100 runs of the same branch are under `../h100/` (T15, T17, T17b). Paths in logs read `<WORK>`, `<DS>`, `<HOME>`, `<UV>`, `<TMP>`.

| Folder | Commit | What |
|---|---|---|
| `b200/base-1a593a246/` | `1a593a246` | the closeout base (FA4 in the grid): `profile-{fa4,h3_full}/profile.json`, R/R `consistency.json` per attention, tests |
| `b200/head-95039b3eb/` | `95039b3eb` | the same-bytes grid stack: profiles, `probe-compare.json` (Grid(1,1) digests against the sync-only commit and the base), `rollout-vs-t15.json`, `base-gemm-probe.json` (quack against Triton), R/R `consistency.json` |
| `b200/head-95039b3eb-tests/` | `95039b3eb` | the T15 test files (one GPU) and the new test files (two GPUs) |
| `b200/lora-gemm-memo-38ec53b25/` | `38ec53b25` | `lora_gemm` `ieee` / `fast` with the AdaLN memo: profiles, `probe-compare.json`, `accuracy.json`, R/R `consistency.json` for {h3_full, fa4} x {ieee, fast}. `2f115e84a` is this commit with a corrected test |
| `b200/control-2f115e84a/` | `2f115e84a` | `control.json`: `fast` against `ieee` next to a one-ulp nudge and h3_full against fa4; the memo tests |
| `b200/rollout-cudnn-off-b83bdd64b/` | `b83bdd64b` | two rollouts with the text encoder off cuDNN SDPA: `compare.json` against each other and against the T17b captures of another job; per-rank readback in `rollout.json` |
