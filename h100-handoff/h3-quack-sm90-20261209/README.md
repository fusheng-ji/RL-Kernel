# H100 check: the H3 grid's base GEMMs on quack, same bytes on Hopper? 1 x 4 H100 (2026-12-09)

## Why

On H100 the 768p rollout request takes 48.9-49.3 s on `1196b3409` (#1060), against 21.9-23.1 s for stock
vLLM-Omni. On B200 the same commit takes 15.0 s (stock 12.1 s). The largest difference between the two: the grid's
base GEMMs (Q/K/V, gate/up, O, down, their LoRA base, the backward `dX` / `dW`) run on quack's CuTe-DSL GEMM on
SM100, 3-3.7x faster than the Triton launches, and on the Triton launches on SM90. quack is used only where it
gives the Triton launches' bytes, and that was checked on SM100 only (`base_gemm.AUTO_CAPABILITIES = ((10, 0),)`).

This round checks it on SM90. quack 0.6.5 has an SM90 GEMM (`gemm_sm90.py`); `RL_KERNEL_H3_BASE_GEMM=quack`
makes the grid use it on any GPU (and refuses to run if quack does not import), so no code change is needed. If
every check is bitwise, a follow-up PR adds SM90 to `AUTO_CAPABILITIES`. If not, the numbers say how much a
byte-changing option would buy.

`<RLK6>` = RL-Kernel `1196b3409`, the build of the staged-RS rounds; reuse it if it is on the node (else build it
as H0 of `handoff/h100-h3-staged-rs-20261209`). This branch adds only this folder: `quack_sm90_plugin.py` (lets the
existing quack test run on SM90) and `quack_sm90_shapes.py` (the 768p shapes). Neither is for a PR.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **Q0** | environment: does quack import, which versions | 1 H100 | 5 min (+10 if Q0b) |
| **Q1** | kernel check: quack against the Triton launches, bitwise (the existing test + the 768p shapes) | 1 H100 | 10-20 min |
| **Q2** | grid profile, rollout forward on TP4: Triton, then quack (wall time, and the kernel names prove quack ran) | 4 H100, exclusive | 15-30 min |
| **Q3** | H1 (768p rollout + one-GPU replay) with quack | 4 H100, exclusive | 15-40 min |
| **Q4** | generation benchmark with quack (`rlk` and `omni-stock`, 768p and g6) | 4 H100, exclusive | 30-60 min |
| **Q5** | the 4-GPU parallel suites with quack (training paths: `dX`, `dW`) | 4 H100 | 30-60 min |

Order Q0 → Q5, one node, the node of H2r2 / B0-B4 if free (Q4's times then compare with H2r2). A mismatch or a
crash is a result, not a reason to stop: keep everything, go on. Only Q0 can stop the round (quack not importable
even after Q0b). Anything over 60 min is a hang: keep its logs, go on.

## Rules

As the staged-RS rounds: clean trees before and after, the node exclusive with 4 idle GPUs for Q2-Q5, failures kept
in `not-green-attempts/`, push only the results branch, redaction as before, `git add -f` the logs, `git commit -s`,
no AI attribution lines. **One exception to "install nothing":** Q0b, only if quack does not import, and only into
a new directory outside `<E>`.

## Checkout and site file

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-quack-sm90-20261209
git show FETCH_HEAD:h100-handoff/h3-quack-sm90-20261209/README.md > <OUT>/README-quack.md      # this file
mkdir -p <WORK>/quack-check
for f in quack_sm90_plugin.py quack_sm90_shapes.py; do
  git show FETCH_HEAD:h100-handoff/h3-quack-sm90-20261209/$f > <WORK>/quack-check/$f
done
git -C <RLK6> log -1 --format='%H %s'                  # 1196b3409...; <RLK6> itself is not changed
cp <WORK>/site-srs.env <WORK>/site-quack.env            # then change only the lines below
```

`site-quack.env` differs from `site-srs.env` in these lines (`RLK_W` stays `<RLK6>`):

```bash
export RL_KERNEL_H3_BASE_GEMM=quack
export VLLM_CACHE_ROOT=<WORK>/cache-quack/vllm
export TRITON_CACHE_DIR=<a node-local directory>/triton-quack
OVERLAY=<WORK>/quack-site                               # only if Q0b ran
```

Q1-Q3 and Q5 run in a shell with:

```bash
cd <RLK6>
export PYTHONPATH=<RLK6>:<PROVIDER>:<WORK>/quack-check   # + :<WORK>/quack-site if Q0b ran
export RL_KERNEL_H3_WEIGHTS=<WEIGHTS> HF_HUB_OFFLINE=1 KERNEL_ALIGN_USE_FAST_MATH=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR=<a short node-local directory> TRITON_CACHE_DIR=<a node-local directory>/triton-quack
```

## Q0: environment (1 GPU)

```bash
CUDA_VISIBLE_DEVICES=0 RL_KERNEL_H3_BASE_GEMM=quack <E>/bin/python - > <OUT>/Q0/env.txt 2>&1 <<'PY'
import importlib.metadata as md, torch
for p in ("torch", "triton", "quack-kernels", "nvidia-cutlass-dsl", "apache-tvm-ffi", "einops"):
    try: print(p, md.version(p))
    except md.PackageNotFoundError: print(p, "MISSING")
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg
print("backend", bg.backend())          # quack, or a RuntimeError if quack does not import
PY
```

**Expected:** `backend quack`. Report every version line.

**Q0b (only if quack is `MISSING` or does not import):** install into a new directory, never into `<E>`, and do
not replace an installed `nvidia-cutlass-dsl` (FA4 uses it):

```bash
<E>/bin/pip install --no-deps --target <WORK>/quack-site quack-kernels==0.6.5 > <OUT>/Q0/install.log 2>&1
# then, only for what Q0 printed as MISSING: apache-tvm-ffi==0.1.11 einops==0.8.2 torch-c-dlpack-ext,
# and nvidia-cutlass-dsl==4.8.0 nvidia-cutlass-dsl-libs-base==4.8.0 nvidia-cutlass-dsl-libs-core==4.8.0
# nvidia-cutlass-dsl-libs-cu13==4.8.0 (B200 runs these versions), same --no-deps --target
```

Then rerun Q0 with `PYTHONPATH=<RLK6>:<WORK>/quack-site` (output `Q0/env-after.txt`). Still no `backend quack`:
stop, report `Q0/`.

## Q1: kernel check (1 GPU)

```bash
CUDA_VISIBLE_DEVICES=0 <E>/bin/python -m pytest -p quack_sm90_plugin -p no:cacheprovider -v -rfEs \
  -k "not test_settings" tests/models/minimax_h3/test_h3_base_gemm.py > <OUT>/Q1/pytest.txt 2>&1
echo "pytest exit=$?" >> <OUT>/Q1/rc.txt
CUDA_VISIBLE_DEVICES=0 RL_KERNEL_H3_BASE_GEMM=quack <E>/bin/python <WORK>/quack-check/quack_sm90_shapes.py \
  > <OUT>/Q1/shapes.jsonl 2> <OUT>/Q1/shapes.err
echo "shapes exit=$?" >> <OUT>/Q1/rc.txt
```

- `pytest.txt`: the test's 8 GPU cases (`test_quack_gives_the_triton_bytes`, 4 layouts x 2 output dtypes, the
  grid's G6 shapes) and the 3 others. Without the plugin they skip on SM90; with it they must **run** (a skip
  here means the plugin did not load: report it).
- `shapes.jsonl`: first line the versions and `"backend": "quack"`; then one line per case (768p rows 9,432 /
  9,431 / 37,727 / 2,358 x the grid's weight shapes x 4 layouts x 2 dtypes x `gemm` / `projection`, plus the
  weight-gradient shapes); last line the summary.

**Expected (same bytes):** pytest all passed; the summary line `"all_bitwise": true` with `mismatched` 0,
`errors` 0, `quack_not_as_expected` 0. **B200 (dry run of these two commands, 2026-12-09):** pytest 13 passed, 1 deselected; shapes 336 cases, 0 mismatched, 0 errors, quack ran in 276 (the other 60 are `a_t` with 9,431, 37,727 or 2,358 rows: no multiple of 8, not a TMA layout, the Triton launch as expected).
Report the summary line, the pytest result line, and the first 5 lines with `"mismatch"` > 0 or `"error"`, if any.

## Q2: grid profile, rollout forward on TP4 (4 GPUs)

The grid's TP4 forward at the recipe size (one rollout DiT call's shape at G6), Triton then quack:

```bash
for be in triton quack; do
  mkdir -p <OUT>/Q2/$be
  RL_KERNEL_H3_BASE_GEMM=$be MASTER_ADDR=127.0.0.1 MASTER_PORT=<free port> srun --ntasks=4 --cpu-bind=none \
    --kill-on-bad-exit=1 <E>/bin/python tools/validation/models/h3_grid_profile.py --checkpoint <H3CKPT> \
    --size recipe --refiner-lora --attention fa4 --cp-mode ulysses --lora-gemm fast --tp 4 --cp 1 \
    --phases forward --out <OUT>/Q2/$be > <OUT>/Q2/$be/run.log 2>&1
  echo "$be exit=$?" >> <OUT>/Q2/rc.txt
done
```

(`h3_grid_profile.py` reads `SLURM_PROCID` / `SLURM_NTASKS`, so it runs under `srun` inside the allocation.
`--checkpoint` is H1's `<H3CKPT>`.)

**Expected:** both exit 0; the last `{` line of each `run.log` has the forward wall (`wall_s_median`). In
`quack/report.json` the GEMM rows' `"kernel"` names contain `quackgemm` and `Sm90`; in `triton/report.json` none
does. Report both walls and, for each arm, the three largest `"kernel"` names under the labels
`column_parallel_lora_linear` and `row_parallel_lora_linear` with their `ms`. **B200 (dry run):** Triton 0.244 s, quack 0.156 s per forward; the quack arm's top kernel under `column_parallel_lora_linear` is `kernel_cutlass_kernel_quackgemm_default_epiGemmDefaultSm100…` (on H100 expect `…Sm90…`), the Triton arm's `_det_gemm_fp32_kernel` and `_projection_kernel`.

## Q3: H1 with quack (4 GPUs, then 1)

H1 of `handoff/h100-h3-staged-rs-20261209` with `RL_KERNEL_H3_BASE_GEMM=quack` exported and `<OUT>/Q3` as the
output (logs `Q3-engine.log`, `Q3-canonical.log`, `Q3-rc.txt`, `Q3-smi.csv`); everything else unchanged.

**Expected (same bytes):** both exits 0; `"pass": true` in `engine.json` and in the canonical report; **and the
engine's `calls/*` sha256 equal G1's / H1r2's** (call0 `fb32878c…`, call1 `5ad6ebcb…`). That last check is the one
that matters: the replay can pass with other bytes if both sides change alike. Report both sha256, the canonical
`pass`, each call's `video_bitwise` / `audio_bitwise` / `max_abs_video`, the peak MiB per GPU (H1r2: 47,645) and
the engine's seconds per request (H1r2: A alone 24.77, B alone 16.83, A+B together 31.28).

## Q4: generation benchmark with quack (4 GPUs)

```bash
S=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
sbatch <partition/account> --nodes=1 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --nodelist=<node-a> --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-quack.env,TAG=q4quack,ARMS=rlk omni-stock,SHAPES=768p g6" \
  $S/gen_bench.sbatch
```

(or from an allocation shell: the same variables exported, then `bash $S/gen_bench.sbatch`). Output
`<WORK>/runs/p6-gen-q4quack/`.

**Expected:** four lines in `summary.txt`, each exit 0 with 4 timed requests. Times are reported, not gated: every
request's seconds (`gen_bench.json`). H2r2 (`1196b3409`, Triton, round 2's node): `rlk` 768p 49.27 s, g6 3.10 s;
`omni-stock` 23.14 s / 2.17 s. If the `rlk` arm fails with a `RuntimeError` naming `RL_KERNEL_H3_BASE_GEMM`, the
site file did not reach the workers (`OVERLAY` / `PYTHONPATH`): report it.

## Q5: the parallel suites with quack (4 GPUs)

```bash
T=tests/models/minimax_h3
RL_KERNEL_H3_BASE_GEMM=quack <E>/bin/python -m pytest -v -p no:cacheprovider -rfEs \
  $T/test_h3_parallel.py $T/test_h3_parallel_lora.py $T/test_h3_parallel_model.py $T/test_h3_parallel_same_bytes.py \
  tests/distributed/collectives/test_transport_deterministic_collective.py > <OUT>/Q5/tests.txt 2>&1
```

**Expected:** as H3 of round 1 (505 passed, 2 skipped with Triton). These compare the TP2 / TP4 grid, forward and
backward, against the single-GPU block bit for bit, so with quack on both sides they check that quack keeps the
grid's layout invariance in training. A failure: keep `tests.txt`, report the failing test names.

## Return

Branch `handoff/h100-h3-quack-sm90-results-20261209` on the RL-Kernel fork: `Q0/` (`env.txt`, `env-after.txt` and
`install.log` if Q0b ran), `Q1/` (`pytest.txt`, `shapes.jsonl`, `shapes.err`, `rc.txt`), `Q2/` (`triton/`,
`quack/`: `report.json`, `run.log`; `rc.txt`), `Q3/` (`engine.json`, the canonical report, the four logs, the
sha256 of `calls/*`; not `calls/`), `Q4/` (`p6-gen-q4quack/` with `summary.txt`, `gpus.txt`, `build_check.log`
and every arm's `gen_bench.json`, `run.log`, `smi.csv`), `Q5/tests.txt`, the `.out` files, `not-green-attempts/`
if any, and a `SUMMARY.md` with one line per task. Redacted as before.
