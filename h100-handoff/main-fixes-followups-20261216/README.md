# H100 handoff: follow-up commits of the `main` fixes #747, #749 and #751 (2026-12-16)

## Why

The 2026-11-23 H100 round (`handoff/h100-main-fixes-20261123`) measured these PRs at older heads. The follow-up commits made later were run on B200 only, and each PR body says "Not on H100":

| PR | H100-measured | Current head | Not yet on H100 | GPUs |
|---|---|---|---|---|
| #747 | `1f93314b` | `fa3dfafb` | `5d0f99f8` + `5ed83bc8` (CUDA device guard in `csrc/cuda/norm/rmsnorm.cu` and its 2-GPU test), a merge of upstream `main` (`ea0528a8`), and `620b36c2` + `fa3dfafb` (registry test changes) | 2 |
| #749 | `acae3a40` | `f7cd02f4` | `f7cd02f4` (NVRTC candidates for torch's CUDA major come first) | 1 |
| #751 | `501b3545` | `7ae90772` | `95518dbe` + `7ae90772` (rebinding every loaded by-name importer of `apply_top_k_top_p`) | 1 |

#746's follow-up `959e0708` changes a keyword set and a CPU test only, so it is left out. #748 and #750 have no follow-ups.

B200 results for the same commits: `reference/b200/b200-followups-20261123.txt`.

The rules of the earlier rounds apply:
- use one clean, detached worktree per tree, and never edit tracked files;
- check `rl_engine._C.__file__` before every GPU run;
- failures are results, so don't retry until green;
- redact everything before it goes back.

**Resources:** 1 node x 2 H100, about 45 minutes in total. Steps B and C need both GPUs, and the GPUs must be able to reach each other (peer access).

## Code

All four trees are public: three PR heads on the fork, plus two upstream `main` commits used as baselines.

```bash
cd <REPO>
git fetch https://github.com/RL-Align/RL-Kernel.git main                       # provides e9d52e95 and ea0528a8
git fetch https://github.com/fusheng-ji/RL-Kernel.git \
  fix/registry-cuda-rmsnorm-main fix/nvrtc-cuda13-lookup fix/vllm-sort-topk-topp-contract
for t in base:e9d52e95 base747:ea0528a8 pr747:fa3dfafb pr749:f7cd02f4 pr751:7ae90772; do
  git worktree add --detach <WT>/${t%%:*} ${t#*:}
  (cd <WT>/${t%%:*} && git config core.fileMode false && git status --porcelain --untracked-files=no)   # must be empty
done
```

Before starting, re-check the three heads with `gh pr view N --repo RL-Align/RL-Kernel --json headRefOid`. If one has moved, test the SHA the PR shows and say so.

What each baseline is:
- `e9d52e95` is the upstream `main` that #749 and #751 branch from.
- `ea0528a8` is the upstream `main` that #747 merged. It equals `fa3dfafb` in `csrc/` except for `csrc/cuda/norm/rmsnorm.cu`, so its `_C` is "#747 without the device guard".

## Environment

Use the RL-Kernel environment of the previous H100 rounds (torch 2.13.0+cu130, vLLM 0.30.0) unchanged, and install nothing.
- Use `PYTHONNOUSERSITE=1` for every step.
- Record `pip list 2>/dev/null | grep -iE "^(torch|triton|vllm|flashinfer)"` and `nvidia-smi --query-gpu=name,driver_version --format=csv` in `<OUT>/env.txt`.
- Run every step from inside the tree with `PYTHONPATH=<that tree>`. Don't use `python -I`, which ignores `PYTHONPATH`.

## A. Builds (about 15 min, CPU-bound; one visible GPU so that the build targets sm90)

You need three builds. `pr749` and `pr751` share the `e9d52e95` build, because neither changes `csrc/` or `setup.py`.

```bash
for t in pr749 pr751; do git -C <WT>/$t diff --quiet e9d52e95 HEAD -- csrc setup.py || echo "CSRC DIFFERS: $t"; done        # prints nothing
git -C <WT>/pr747 diff --stat ea0528a8 HEAD -- csrc setup.py                                                                  # only csrc/cuda/norm/rmsnorm.cu
for t in base base747 pr747; do
  (cd <WT>/$t && CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=9.0 KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=16 \
     python setup.py build_ext --inplace > <OUT>/A/build-$t.log 2>&1; echo "$t rc=$?" >> <OUT>/A/rc.txt) &
done; wait
for t in pr749 pr751; do cp <WT>/base/rl_engine/_C.cpython-*.so <WT>/$t/rl_engine/; done
for t in base base747 pr747 pr749 pr751; do
  (cd <WT>/$t && PYTHONPATH=$PWD python -c "import rl_engine._C as c; print('$t', c.__file__)"; git status --porcelain --untracked-files=no)
done > <OUT>/A/c-file.txt 2>&1          # every path is under its own tree, and there are no status lines
```

Use the same build flags as the earlier H100 rounds. If you change them, record the change. Builds need `ninja` on `PATH`.

## B. #747 device guard: peer probe (about 3 min, 2 GPUs)

`scripts/peer_probe.py` enables peer access between GPU 0 and GPU 1. It then runs the CUDA RMSNorm forward and backward on tensors that live on `cuda:1`, while the current device is `cuda:0`. The profiler records which device ran each RMSNorm kernel.

The guard-less run is expected to fail, so run each probe in its own process.

```bash
cd <WT>/base747 && CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=$PWD python <THIS_DIR>/scripts/peer_probe.py > <OUT>/B/probe-no-guard.log 2>&1; echo "rc=$?" >> <OUT>/B/probe-no-guard.log
cd <WT>/pr747   && CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=$PWD python <THIS_DIR>/scripts/peer_probe.py > <OUT>/B/probe-guard.log 2>&1;    echo "rc=$?" >> <OUT>/B/probe-guard.log
```

**Expected:**
- `probe-no-guard.log`: `CUDA error: an illegal memory access was encountered`, or `values equal: False`, or kernels recorded on device `[0]`. Any of these shows the bug; write down which one.
- `probe-guard.log`: `can_device_access_peer(0,1): True`, `values equal: True`, and `rmsnorm kernel devices: [1]`.

If `can_device_access_peer(0,1)` is `False`, the pair can't show the bug. Say so in the summary and still run step C.

## C. #747 tests (about 5 min, 2 GPUs)

```bash
cd <WT>/pr747
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=$PWD python -m pytest tests/ops/norm/test_rms_norm.py tests/runtime/test_kernel_registry.py \
  -q -p no:cacheprovider --tb=short -rfs > <OUT>/C/pr747.log 2>&1
# the new 2-GPU test on a plain copy that has the guard-less _C (from ea0528a8)
cp -a <WT>/pr747 <SCRATCH>/pr747-noguard && cp <WT>/base747/rl_engine/_C.cpython-*.so <SCRATCH>/pr747-noguard/rl_engine/
cd <SCRATCH>/pr747-noguard && CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=$PWD python -m pytest tests/ops/norm/test_rms_norm.py \
  -k launches_on_the_input_device -q -p no:cacheprovider --tb=short > <OUT>/C/pr747-noguard.log 2>&1
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=$PWD python -c "import rl_engine._C as c; print(c.__file__)" >> <OUT>/C/pr747-noguard.log
```

**Expected:**
- `pr747.log`: no failures. `test_cuda_rms_norm_launches_on_the_input_device` passes, so it is not skipped. On B200 at `5ed83bc8`, the same two files gave 72 passed and 72 skipped. `fa3dfafb` adds ROCm-priority registry tests, so the count will be higher.
- `pr747-noguard.log`: the device test fails, as on B200 (illegal memory access, or a device or value assertion).

Most of the skips are ROCm/NPU-only cases. Keep the `-rfs` lines so that the skip reasons are visible.

## D. #749 NVRTC order (about 2 min, 1 GPU)

```bash
cd <WT>/pr749
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD python -c "import torch; from rl_engine.ops.norm.reproducible import _nvrtc_candidates, _load_nvrtc; \
print('torch cuda', torch.version.cuda); print([c.rsplit('/', 1)[-1] for c in map(str, _nvrtc_candidates()[:4])]); print('loaded', _load_nvrtc()._name.rsplit('/', 1)[-1])" > <OUT>/D/nvrtc-order.txt 2>&1
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD python -m pytest tests/ops/norm/test_reproducible_norm.py -q -p no:cacheprovider --tb=short -rfs > <OUT>/D/pr749.log 2>&1
```

The first command prints file names only, so no paths leave the node.

**Expected:**
- `torch cuda 13.0`;
- the first candidate and the loaded library are both `libnvrtc.so.13` (the CUDA 13 wheel copy, if the wheel is installed);
- `pr749.log` shows 18 passed and 1 skipped, as on B200.

## E. #751 sort contract (about 10 min, 1 GPU; it can run on GPU 1 while D runs on GPU 0)

```bash
cd <WT>/pr751
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD python -m pytest tests/backends/cuda/test_decode_optimizations.py -k "captured_full_support or sort_contract" \
  tests/integrations/engines/rollout/vllm/test_vllm_sort_top_k_top_p.py -q -p no:cacheprovider --tb=short -rfs > <OUT>/E/pr751-targeted.log 2>&1
for t in base pr751; do
  cd <WT>/$t && CUDA_VISIBLE_DEVICES=1 PYTHONPATH=$PWD python -m pytest tests/backends/cuda/test_decode_optimizations.py \
    tests/integrations/engines/rollout/vllm -q -p no:cacheprovider --tb=no -rf > <OUT>/E/$t-dirs.log 2>&1
  grep '^FAILED' <OUT>/E/$t-dirs.log | sed 's/ - .*//; s/^FAILED //' | sort > <OUT>/E/$t.fails
done
{ echo "== fixed"; comm -23 <OUT>/E/base.fails <OUT>/E/pr751.fails; echo "== new"; comm -13 <OUT>/E/base.fails <OUT>/E/pr751.fails; } > <OUT>/E/diff.txt
```

**Expected:**
- `pr751-targeted.log`: 10 passed, as on B200.
- `diff.txt`:
  - "fixed" lists the 3 `test_captured_full_support_matches_independent_policy[1|4|64]` ids, which are renamed on the branch;
  - "new" is empty.
- On B200, both trees fail the 3 `test_strided_linear_forward_backward_matches_contiguous[*]` cases. Report whether they fail on H100 too.

## Send back

Push to a new fork branch, `handoff/h100-main-fixes-followups-results-20261216`, under `results/<A..E>/`. Use `git add -f` for `*.log`.

Include:
- `env.txt`;
- `A/c-file.txt` and `A/rc.txt` (but not the build logs, unless a build failed);
- every B–E log, `*.fails` file and `diff.txt`;
- a `SUMMARY.md` with one row per step: what was expected, what happened, and passed / failed / skipped counts.

Keep failed attempts under `not-green-attempts/`, unedited.

Before you push, redact host names, user names, absolute paths (tracebacks included), job ids, cluster and environment names, GPU UUIDs, PCI bus ids, and hostname hashes. Do not open a PR, edit a PR description or post comments.
