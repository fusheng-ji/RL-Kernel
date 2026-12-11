# H100 results: the packaged H3 recipe (#1090, `70fd7c5f0`), handoff `e8efd0a53` (`h100-handoff/h3-recipe-20261211/`)

| Task | Result |
|---|---|
| **R0** setup (`setup.sh env` + `data` on a login node, 2026-12-11) | **ok**: `env` 217 s, ends `h3 env ok` (torch 2.14.0+cu130, vLLM 0.33.0, diffusers 0.43.0, transformers 5.19.0, ray 2.60.0, quack-kernels 0.6.5, flashinfer-python 0.7.2.post1); `data` 18 s, ends `data ok`, ImageBind `OK`. Weights **reused** (links to the G6 rounds' copies at the pinned revisions), not downloaded. FA3 kernel copied from round 2's task F cache (login node has no GPU). `setup.sh system` skipped (no root). Details: `R0/R0-notes.txt`. `setup.sh check` on a GPU node comes with R1. |
| **R1-R3** | not run yet (waiting for a 2 x 4 H100 allocation) |
