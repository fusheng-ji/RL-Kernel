# T24 on H100: S1 not green (environment precondition), reported as it is

Handoff `handoff/h100-rfc872-t24-dense32b-20261208` at `740137ad0`, run as in README Step 1 (`t24_run.sh`, unchanged) on
node-a of one 2 x 4 H100 allocation, 12-08 20:36-20:40 CET; bundle of the task 22 A/B (torch 2.10.0+cu129, CUDA 12.9),
`_C` built in the tree (134 s with ninja). Not rerun, nothing changed.

| stage | result | gate |
|---|---|---|
| S0 | OK, tree `740137ad0`, `_C` in tree True | pass |
| S1 | **78 failed** in 10 s (24 `test_canonical_column_fusion.py` + 54 `test_canonical_backward_fusion.py`, 8B and 32B shards alike) | **FAIL** |
| S2 | 72 passed: control (8, 2), (16, 2) and (8, 1), 24 each | pass |
| S3 | 1 passed (80 / 160 MiB) | pass |

**S1 cause.** Every one of the 78 cases fails before any comparison, with the same error from
`rl_engine/backends/cuda/gemm/det_gemm.py:115`:

    RuntimeError: cublaslt_nosplitk requires CUBLAS_WORKSPACE_CONFIG=:16:8 before the process starts

`CUBLAS_WORKSPACE_CONFIG` is set nowhere on the path of this run: not in `t24_run.sh` or `t24_env.sh`, not in the README,
and not in the bundle's `activate.sh` or `cluster_env.sh`; the H100 shell did not export it either. So S1 says nothing
about the bits of the 8B or 32B shapes; it shows that the S1 step needs `CUBLAS_WORKSPACE_CONFIG=:16:8` in its environment
before Python starts. Not set and not rerun here: the fix belongs in the handoff (for example exported by `t24_run.sh`
for S1), and a rerun of S1 alone takes about 1 min on one H100.

**Collect note.** `t24_collect.sh` writes its placeholders (`<WORK>`, `<HOME>`, `<TREE>`) as literal text, which made
`stages/S1-ffn-fusion.xml` invalid XML (the traceback paths sit inside the JUnit `failure` text). In this copy the placeholders
in the three `.xml` files are XML-escaped (`&lt;WORK&gt;` and so on); nothing else differs from the script's output.
