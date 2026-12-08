# Where these files come from

One B200 node with 4 GPUs, `t17.sh` at the head in `../tree.txt`, with `W15` and `T15OUT` set.

- The full run (all stages, 44 min) gives `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, the `rr-*` files, the two profiles and the `build`, `rr-*` and `profile-*` lines of `exits.txt`.
- In that run the test stage ran all eleven files on two GPUs and two FA4 block tests failed: with two GPUs visible they need the H3 video block weights, which the image environment does not set. `t17.sh` now runs T15's five files on one GPU, as T15 did, and the other six on two. `tests.summary` and the two `test-*` lines of `exits.txt` are from a rerun of stage `test` with that script.
- The two probe scripts were then reformatted by the lint. The `probe-*` files, `rollout-vs-t15.json`, `base-gemm-probe.json` and their lines of `exits.txt` are from a rerun of stages `probe quack` with the final files, on the full run's rollout captures. Its digests and comparisons are the full run's; only the quack probe's timings differ.
