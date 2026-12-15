# H100: RFC #642 GDN #919 round 3: `tests/ops` before and after merging `main` (2026-12-15)

One H100 (node-b, one GPU), python 3.12.15, torch 2.13.0+cu130, Triton 3.7.1 (the environment of round 1); nothing
installed or built (`rl_engine._C` not built, so the tests that need it skip or error, as on B200). Each tree in its own
detached worktree, `git status --porcelain --untracked-files=no` empty before and after for both. Command as given:
`PYTHONPATH=<W> OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TRITON_CACHE_DIR=<node-local, new per tree>
python -m pytest -q -p no:cacheprovider -rfEs tests/ops`. No rerun.

| Tree | Commit | Result |
|---|---|---|
| `<WM>` (merge of `main`) | `715cb65e0853cc480216387828ed22dff94dbf97` | 41 failed, 1440 passed, 1367 skipped, 20 warnings, 1017 errors in 367.05s (0:06:07) |
| `<WB>` (first parent, #919 head before the merge) | `c7094a66187455b1e4bae61d20cdd701f31120d8` | 41 failed, 1208 passed, 1355 skipped, 20 warnings, 1017 errors in 300.79s (0:05:00) |

- **FAILED/ERROR lines:** 1058 on each tree; the two sorted lists are identical, messages included
  (`failed-error-sorted-<sha>.txt`). **New on `<WM>` and not on `<WB>`: 0** (`new-in-WM.txt`); gone on `<WM>`: 0.
- **`tests/ops/linear_attn` and `tests/ops/activation`:** no FAILED or ERROR line under either directory, on either tree.
- The merge adds 232 passed and 12 skipped tests (`main`'s SwiGLU work), with no failure among them.
- Largest groups of errors (the same on both trees): 576 `tests/ops/attention/test_deterministic_attention_cuda.py::test_forward_sweep`,
  and the `tests/ops/logprob/test_deterministic_logp_*` files.

**Verdict: PASS** (no new failure on `<WM>`, and no failure under `tests/ops/linear_attn` on either tree). The rest is reported only.
