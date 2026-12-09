# H100 check: #1064's head, quack picked by `auto` on SM90, 1 x 4 H100 (2026-12-09)

## Why

PR #1064 (`f9ff5b920`) adds `(9, 0)` to `base_gemm.AUTO_CAPABILITIES`, so the default `RL_KERNEL_H3_BASE_GEMM=auto`
picks quack on H100. The quack round (`handoff/h100-h3-quack-sm90-results-20261209`) ran `1196b3409` with
`RL_KERNEL_H3_BASE_GEMM=quack` forced. This short round runs the PR's own head with the variable **unset**: the
unmodified base_gemm test (including the changed `test_settings`), the TP4 profile (kernel names prove `auto` chose
quack), and H1 (768p rollout + one-GPU replay; same bytes as G1).

`<RLK7>` = a new checkout of RL-Kernel `f9ff5b920` (this branch's parent). Against `1196b3409` it changes no
`csrc/` or `setup.py` file and, in `rl_engine/`, only `base_gemm.py` and a docstring of `parallel_lora.py`.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **A0** | checkout + strict build of `<RLK7>`; `backend()` with the variable unset | 4 H100 | 15-25 min |
| **A1** | `test_h3_base_gemm.py`, unmodified, no plugin | 1 H100 | 2 min |
| **A2** | TP4 forward profile, variable unset | 4 H100, exclusive | 3 min |
| **A3** | H1 (768p rollout + one-GPU replay), variable unset | 4 H100, exclusive | 10 min |

Order A0 → A3, one node (<CLUSTER> node-a is fine). A mismatch or a crash is a result: keep everything, go on. Rules as the
quack round: clean trees before and after, install nothing, failures in `not-green-attempts/`, push only the
results branch, redaction as before, `git add -f` the logs, `git commit -s`, no AI attribution lines.

**Everywhere in this round `RL_KERNEL_H3_BASE_GEMM` must be unset** (`unset RL_KERNEL_H3_BASE_GEMM` in every
shell; do not source `site-quack.env`). Record `env | grep -c RL_KERNEL_H3_BASE_GEMM` (expected `0`) in
`A0/env.txt`.

## A0: checkout, build, backend

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-quack-auto-20261209
git worktree add <RLK7> FETCH_HEAD~1             # f9ff5b920...
git -C <RLK7> log -1 --format='%H %s' > <OUT>/A0/commit.txt
git -C <RLK7> diff --stat 1196b3409 HEAD -- csrc setup.py > <OUT>/A0/csrc-diff.txt   # expected: empty
cd <RLK7>; unset RL_KERNEL_H3_BASE_GEMM
RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 <E>/bin/python setup.py build_ext --inplace > <OUT>/A0/build.log 2>&1
echo "build exit=$?" >> <OUT>/A0/rc.txt
{ env | grep -c RL_KERNEL_H3_BASE_GEMM; CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<RLK7> <E>/bin/python -c "import torch; from rl_engine.backends.extension import _C; from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg; print(_C.__file__, torch.cuda.get_device_capability(), bg.AUTO_CAPABILITIES, bg.backend())"; } > <OUT>/A0/env.txt 2>&1
```

**Expected:** build exit 0; `env.txt`: `0`, then `_C.__file__` inside `<RLK7>`, `(9, 0)`,
`((9, 0), (10, 0))`, `quack`. If the build fails, reusing `<RLK6>`'s build is **not** allowed: report and stop.

## A1: base_gemm test (1 GPU)

```bash
cd <RLK7>; unset RL_KERNEL_H3_BASE_GEMM
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<RLK7> <E>/bin/python -m pytest -p no:cacheprovider -v -rfEs \
  tests/models/minimax_h3/test_h3_base_gemm.py > <OUT>/A1/pytest.txt 2>&1
echo "pytest exit=$?" >> <OUT>/A1/rc.txt
```

**Expected:** 14 passed, 0 skipped, 0 deselected (the quack round's Q1 had 13 passed with `test_settings`
deselected; on this head `test_settings` runs too). A skip means `auto` did not take SM90: report it.

## A2: TP4 forward profile (4 GPUs)

The quack round's Q2, one arm, the variable unset, from `<RLK7>`:

```bash
cd <RLK7>; unset RL_KERNEL_H3_BASE_GEMM; mkdir -p <OUT>/A2
PYTHONPATH=<RLK7> MASTER_ADDR=127.0.0.1 MASTER_PORT=<free port> srun --ntasks=4 --cpu-bind=none \
  --kill-on-bad-exit=1 <E>/bin/python tools/validation/models/h3_grid_profile.py --checkpoint <H3CKPT> \
  --size recipe --refiner-lora --attention fa4 --cp-mode ulysses --lora-gemm fast --tp 4 --cp 1 \
  --phases forward --out <OUT>/A2 > <OUT>/A2/run.log 2>&1
echo "exit=$?" >> <OUT>/A2/rc.txt
```

**Expected:** exit 0; `report.json` has `quackgemm…GemmDefaultSm90…` kernel names and no `_det_gemm_fp32_kernel`
(as Q2's quack arm); forward wall about 0.26 s (Q2: Triton 0.345 s, quack 0.260 s). Report the wall and the count
of `Sm90` names.

## A3: H1 (4 GPUs, then 1)

H1 of `handoff/h100-h3-staged-rs-20261209`, unchanged except: `cd <RLK7>`, `PYTHONPATH=<RLK7>`,
`unset RL_KERNEL_H3_BASE_GEMM`, output `<OUT>/A3` (logs `A3-engine.log`, `A3-canonical.log`, `A3-rc.txt`,
`A3-smi.csv`). Use a fresh node-local `TRITON_CACHE_DIR` and `VLLM_CACHE_ROOT` for this round.

**Expected (same bytes):** both exits 0, `"pass": true` in `engine.json` and the canonical report, and the engine's
`calls/*` sha256 **equal G1's / H1r2's / Q3's** (call0 `fb32878c2ac26cf3…`, call1 `5ad6ebcb4701ec98…`). Report both
sha256, each call's `video_bitwise` / `audio_bitwise`, the peak MiB per GPU (Q3: 47,645) and the engine's seconds
(Q3 with quack: A alone 21.48, B alone 11.16, A+B 20.77; H1r2 with Triton: 24.77 / 16.83 / 31.28).

## Return

Branch `handoff/h100-h3-quack-auto-results-20261209` on the RL-Kernel fork: `A0/` (`commit.txt`, `csrc-diff.txt`,
`build.log`, `env.txt`, `rc.txt`), `A1/`, `A2/` (`report.json`, `run.log`, `rc.txt`), `A3/` (`engine.json`, the
canonical report, the four logs, the sha256 of `calls/*`; not `calls/`), `not-green-attempts/` if any, and a
`SUMMARY.md` with one line per task. Redacted as before.
