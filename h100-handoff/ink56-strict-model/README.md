# H100 handoff: INK-56 strict Inkling-2-Mini text model, arithmetic v1, v2 and v3, 1 H100

## Why

RFC #736 INK-56 needs the training-side and rollout-side selected-token logprobs to agree bitwise. The strict model,
`rl_engine.models.inkling2.strict`, is one framework-free forward that both sides call. Every operator gives each
token row a result that depends only on that row (and its own document prefix). It has two entry points:

- `forward_full`: packed training sequences, with autograd;
- `prefill_chunk` / `decode_step` / `forward_cached`: inference, with per-visit paged KV and conv state.

`RL_KERNEL_INKLING2_ARITH` selects the arithmetic contract for the trainer and the engine together:

| | v1 | v2 (default) | v3 |
|---|---|---|---|
| dense GEMM, router, experts | `det`: FP32-FFMA `det_gemm` tile | `tc`: row-independent BF16 tensor-core GEMM, FP32 accumulation | as v2 |
| attention | `reference`: PyTorch, 64-token tiles aligned to document position | `triton`: batch-invariant Triton relative attention (varlen / paged) | as v2 |
| MoE | `reference` + FP32 fold in expert order | `triton` grouped experts + INK-28 FP32 slot-order merge | as v2 |
| short conv, embedding | eager | WS1 packed conv, Triton embedding | as v2 |
| RMSNorm, AttnRes read, message gate | eager | eager norms; multi-query AttnRes read | every RMSNorm a fixed pair tree, fused into the AttnRes read or into the tensor-core message gate |
| LM head + logprob | eager FP32 | `tc` logits + fused softcap logprob | WS1 fused tensor-core LM head, softcap and logprob |

The three give different bits. Each must be batch invariant on its own, and each must stay close to the native
Miles trainer. This round checks all three on Hopper (SM90):

- the Triton kernels compile and run there;
- every bitwise property holds **on the H100 itself**: all bitwise checks compare H100 with H100;
- the logprob stays close to the native Miles trainer (a semantic check).

H100 bits may differ from B200 bits. P3 reports that comparison for information only; it is not a gate.

**Toolchain: the Miles image.** Every stage runs inside the Miles image (`radixark/miles:inkling-2-mini`, the
squashfs from the miles handoff's H0: torch `2.14.1+cu130`, Triton `3.8.0`), because the e2e trainer and
rollout run there. The Triton version changes compiled arithmetic: the same tree gives other bits under Triton
3.7.1, though both pass every gate. So the gates and the B200 references are from the image.

**ptxas: Triton's bundled one.** The ptxas build can change bits too. On B200, CUDA 13.0's `ptxas` contracted
packed `mul.rn.f32x2` + `add.rn.f32x2` pairs into FFMA2 in the v3 message gate (and in three backward kernels),
where Triton's bundled `ptxas-blackwell` does not. SGLang, which imports `flashinfer.triton` and so sets
`TRITON_PTXAS_BLACKWELL_PATH`, diverged from the trainer from the first message-gated visit. The tree includes the
ops-kernels fix (#950 head `acc52e780`): every such product and sum is a scalar inline-PTX `mul.rn` / `add.rn`, which no
ptxas contracts, and the bundled bits did not change. To keep the H100 round on the references' toolchain anyway,
`run_stage.sh` unsets `TRITON_PTXAS_PATH` and `TRITON_PTXAS_BLACKWELL_PATH`, so every stage uses the ptxas bundled
with the image's Triton. The model records the build in every kernel id (`...;triton=3.8.0;ptxas=<build>;...`);
on H100 it is the bundled `ptxas` for SM90.

Tree: the parent of this README's commit, `258306da1`, the head of the strict-model PR branch
`pr/ink56-strict-model`. It is upstream `test-Inkling` `3a3e54d46` with three PR heads merged and the strict
model on top:

- `test-Inkling` `3a3e54d46`: the merged MoE / dense GEMM PR (#962). BF16 expert GEMMs and the dense BF16 forward
  and dX run on `torch._grouped_mm`; the dense BF16 dW and every FP32 output stay on the INK-56 Triton kernels;
- ops kernels PR head `acc52e780` (#950), WS1 kernels PR head `85b69b7be` (#1027), strict attention PR head
  `02609dfe3` (#1028, code = `ebbf10913`);
- the strict model, its MoE kernel id following the MoE arithmetic contract, and the attention kernel id naming
  `ebbf10913`.

**What changed since the 12-05 H100 round** (`3dfba9344`, all stages green): the MoE / dense BF16 GEMMs now take
the `torch._grouped_mm` path of #962 (bit-identical to the Triton kernels on B200, checked below at model level),
and the attention kernel adds an opt-in fused relative projection (unused here) and SM90-only backward launch
configs. On H100, **#1026 (dense BF16 forward/dX back on Triton on SM90) is not in this tree**, so the dense layers
also run `torch._grouped_mm` on SM90. This round checks that every gate still holds on H100, and P3h compares the
forward bits with the 12-05 H100 run.

Pure Triton + PyTorch: **no `setup.py` build**, `rl_engine._C` is not used. The tree also has the graph-capturable
decode (`forward_cached(..., decode=True)`), which P1 tests with a CUDA-graph capture and replay.

Measured on one idle B200 by the dry run through `scripts/in_image.sh` in the Miles image (see the end):

| Stage | What | Hardware | Time (B200) | Time limit to ask |
|---|---|---|---|---|
| **P0** | environment, checkpoint identity, import | 1 H100 | 1 min | 20 min |
| **P1** | small-config tests, bitwise, under v1, v2 and v3; v2/v3 backward determinism (information) | 1 H100 | 10 min | 60 min |
| **P2 v1** | real weights, v1: semantics vs native, 7 bitwise checks, timing, provenance | 1 H100 | 7 min | 60 min |
| **P2 v2** | the same under v2 | 1 H100 | 3 min | 45 min |
| **P2 v3** | the same under v3 | 1 H100 | 3 min | 45 min |
| **P3** | H100 vs B200 bits, per arith (information only) | CPU | 1 min | 5 min |
| **P3h** | this H100 run vs the 12-05 H100 run, per arith (information; expected equal) | CPU | 1 min | 5 min |

Everything fits in one single-GPU slot of about 3 hours, or in separate slots. No 1×4 or 2×4 is needed. The training
binding (Miles FSDP2+EP8) and the rollout binding (SGLang) are other sessions' handoffs.

Memory: the B200 peak is 51.1 GiB allocated under v1, 50.1 GiB under v2 and 49.8 GiB under v3; the weights are
48 GiB of that. One 80
GB H100 holds it, but **nothing else may run on that GPU**. If P2 runs out of memory, that is a result: report it and
do not change any size.

## Rules

- Detached worktree. `git status --porcelain --untracked-files=no` must be empty before and after. Change no file.
- **Install nothing.** Run every stage inside the Miles image with `scripts/in_image.sh` (pyxis), as below. P0
  records the versions; they must be torch `2.14.1+cu130` and Triton `3.8.0`. If they differ, stop and report.
- One process on the GPU at a time. Every stage writes to its own `<WORK>/runs/<stage>[-<arith>]-<TAG>/` and
  refuses to overwrite.
- `run_stage.sh` unsets the per-operator override variables (`RL_KERNEL_INKLING2_GEMM_BACKEND`,
  `..._ATTENTION_BACKEND`, `..._MOE_BACKEND`), `RL_KERNEL_INKLING2_STRICT_DEBUG` and the two Triton ptxas paths, so
  every run uses the contract's backends and the bundled ptxas. Do not set them, and import nothing else (no
  flashinfer, no SGLang) into a stage.
- **Report failures as they are.** Change no script, test, bound or size. Move a failed run's directory unchanged
  to `not-green-attempts/<stage>-<TAG>/` in the results, then rerun only with a new `TAG`.
- Push only the results branch. No PR, no comment.
- Redact everything sent back:
  - cluster, job, node, partition, account, user and environment names;
  - `/home/...` and `/data/...` paths, and `<WORK>`;
  - IPs, PCI ids, GPU UUIDs, UID/GID and email.

  The host becomes `node-a`. `git add -f` the logs, then `git commit -s` with no AI lines.

## Setup

Placeholders:

- `<REPO>`: a clone of the fork;
- `<W>`: the detached worktree;
- `<WORK>`: a directory with `models/Inkling-2-Mini-bf16` and room for outputs (about 2 GB). If `models/...` is a
  symlink out of `<WORK>`, also export `EXTRA_MOUNTS=<target dir>:<target dir>`;
- `<IMAGE>`: the Miles image squashfs (`miles-inkling2-mini.sqsh`, imported by the miles handoff's H0);
- `<THIS_DIR>`: `<W>/h100-handoff/ink56-strict-model`.

The checkpoint is the BF16 conversion of `thinkingmachines/Inkling-2-Mini` from the miles handoff: H1 converts it
to `<WORK>/models/Inkling-2-Mini-bf16` and checks it byte-identical twice. `reference/checkpoint-bf16.sha256` holds
the B200 hashes of all 39 files. They are the same as the miles handoff H1 `bf16_a.sha256`, up to sort order.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-ink56-strict-model-20261208
git worktree add --detach <W> FETCH_HEAD          # the commit with this README; the tested code is its parent
cd <W> && git log -2 --format='%H %s'
export W=<W> WORK=<WORK> THIS=<W>/h100-handoff/ink56-strict-model IMAGE=<IMAGE>
```

Every GPU stage runs on **exactly one pinned, idle GPU**. `run_stage.sh` checks this before P0, P1 and P2 and
exits with **rc 96** if a check fails:
- torch must see exactly one GPU (after `PIN_GPU`, see below);
- that physical GPU, found by its PCI bus id and checked with `nvidia-smi -i`, must hold less than 1 GiB.

rc 96 is not a result: wait for an idle GPU and rerun with a new `TAG`. The check writes `gpu_check.txt`.

### Two ways to run a stage

**A. Inside a Miles-image step that already holds the GPUs** (for example one 1×4 step shared with other
handoffs). Use `scripts/in_step.sh <gpu> <stage>`, with `<gpu>` the GPU's index as `nvidia-smi` numbers it. It
starts no srun: it pins the GPU (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<gpu>`) and runs
`run_stage.sh` with `PY=python3` in the current container. `W`, `WORK`, `THIS` and `TAG` must be set inside the
container, and `<W>` / `<WORK>` must be visible there.

- Different stages may run **in parallel on different GPUs**.
- **Never run two stages on one GPU**: P2 needs about 51 GiB, and the idle check rejects a GPU that is in use.
- Do not use `--overlap`, and do not share the GPUs with other work.

For example, on GPUs 1–3 of a 1×4 step:

```bash
export W=<W> WORK=<WORK> THIS=<W>/h100-handoff/ink56-strict-model TAG=r1
bash $THIS/scripts/in_step.sh 1 P0
bash $THIS/scripts/in_step.sh 1 P1 &
ARITH=v1 bash $THIS/scripts/in_step.sh 2 P2 &
(ARITH=v2 bash $THIS/scripts/in_step.sh 3 P2; ARITH=v3 bash $THIS/scripts/in_step.sh 3 P2) &
wait
for a in v1 v2 v3; do ARITH=$a P2OUT=$WORK/runs/P2-$a-r1 bash $THIS/scripts/in_step.sh 1 P3; done
```

**B. From a batch shell, one srun step per stage.** Use `scripts/in_image.sh <stage>`, as in the stage
sections below. In a one-GPU allocation, run them as written. In a larger allocation, pin with `PIN_GPU=<k>`; do
not set `CUDA_VISIBLE_DEVICES` yourself, because srun resets it for each step. Put a parallel step's resource
share in `SRUN_ARGS` if it needs one. B cannot start inside a step that already holds every GPU: use A there.

Each stage writes its own run directory, so parallel stages do not collide. In A, replace
`bash $THIS/scripts/in_image.sh <STAGE>` in the stage sections with `bash $THIS/scripts/in_step.sh <gpu> <STAGE>`.

`scripts/in_image.sh` runs `srun --container-image=$IMAGE`, mounting `<W>` and `<WORK>` at the same paths, and
calls `scripts/run_stage.sh` with `PY=python3`. `run_stage.sh` sets `PYTHONPATH=$W`, `OMP_NUM_THREADS=1` and
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. It also puts `TRITON_CACHE_DIR` and `TMPDIR` inside the run directory, so every
Triton compile happens fresh on SM90.

## P0: environment and checkpoint

```bash
TAG=r1 bash $THIS/scripts/in_image.sh P0
```

**Expected** (`runs/P0-r1/stage.log`):

- `gpu.txt` shows an H100 with compute capability 9.0;
- `env.txt` gives the versions;
- `CHECKPOINT_IDENTICAL`;
- `config_matches_default True visits 48`.

If the checkpoint differs, **stop and report** `checkpoint.diff`.

## P1: small-config bitwise tests, v1, v2 and v3

```bash
TAG=r1 bash $THIS/scripts/in_image.sh P1
```

The stage runs `tests/models/inkling2/test_strict_model.py` three times, with `RL_KERNEL_INKLING2_ARITH=v1`, `v2`
and `v3`. The config uses random weights, hidden size 256 and the real head geometry: head_dim 128, d_rel 16,
extent 1024. Each run deselects one test. Every assertion compares exact bits:

- `forward_full` vs prefill chunks of 150 / 64 / 7 / 1 and decode;
- one document vs 8 packed in two orders;
- 8-sequence batched decode vs packed full;
- reference-attention chunking;
- a separate page table for local (window) visits;
- the mutation hook (identity) and the GEMM-backend switch;
- under v2 and under v3 (these tests set the arith themselves, so they run in all three passes):
  - modes and packing, with page size 128 (paged kernel) and 16 (gathered chunk path);
  - fused logprob vs the logits path the trainer uses;
  - grouped-expert parity for interleaved and stacked `w13`;
  - a decode step captured once in a CUDA graph and replayed 12 times, equal to eager decode and to `forward_full`;
  - in-place weight updates through `param.data.copy_` take effect;
- the default arith is v2 when the variable is unset;
- the kernel id records the ptxas build (a fake ptxas set through the environment changes it);
- the backward runs with finite gradients.

**Pass:** `pytest ARITH=v1 rc=0`, `pytest ARITH=v2 rc=0` and `pytest ARITH=v3 rc=0`, each with
`19 passed, 2 deselected`.

Then the two deselected tests, `test_arith_v2_backward_is_deterministic[v2]` and `[v3]`, run on their own. Each runs
two backward passes and compares gradient bits for 38 parameters. The stage prints `V2_V3_BACKWARD_DETERMINISTIC`,
or the parameters that differ. This is **information, not a gate**; WS2 deterministic training relies on it. B200:
`V2_V3_BACKWARD_DETERMINISTIC` (`2 passed`).

## P2: real weights, per arith

```bash
ARITH=v1 TAG=r1 bash $THIS/scripts/in_image.sh P2
ARITH=v2 TAG=r1 bash $THIS/scripts/in_image.sh P2
ARITH=v3 TAG=r1 bash $THIS/scripts/in_image.sh P2
```

Each run first loads the checkpoint, about 30 s on B200. It then runs `scripts/inkling2_strict_p1_check.py` through
`scripts/p2_check.py`, which only swaps the sample loader: it reads `reference/b200-native-samples.json`, the 8
shortest step-0 Miles GRPO samples with the native trainer and SGLang logprobs as FP32 bit patterns. Then
`scripts/p2_gate.py <report> <arith>` checks `report.json`.

**Pass** (`gate.txt` ends with `ALL_PASS`). Each arith has the same gates as on B200:

- all 7 `bitwise.*` checks have `bit_mismatches == 0`, computed on the H100 alone:
  - full vs one prefill;
  - 128-token chunks;
  - 37-token chunks with page size 16;
  - prefill + 200 decode steps;
  - one document vs 8 packed;
  - packing order;
  - batch-8 decode vs packed full;
- `evidence.complete`, `evidence.fallback_free`, `logical_visits == 48`; routes `[300, 48, 8]`;
- the kernel id starts with `arith=<ARITH>;`, i.e. the contract's backends ran with no override;
- semantics: 4 samples, strict vs native trainer `mean_abs <= 0.02`.

Report these as information, not gates. The B200 values are in `reference/b200-p2-report-<arith>.json`:

- `max_memory_gib`;
- the other semantic rows;
- `timing`. It is measured once, so it includes first-call Triton compiles for new shapes; treat it as rough.

| B200 dry run | strict vs native trainer mean \|Δ\| | forward 300 tokens | decode | batch-8 decode |
|---|---|---|---|---|
| v1 | 0.0124 | 2.84 s | 0.42 s/step | 0.81 s/step |
| v2 | 0.0127 | 0.58 s | 0.13 s/step | 0.14 s/step |
| v3 | 0.0129 | 0.10 s | 0.11 s/step | 0.12 s/step |

The 12-05 H100 round on `3dfba9344` measured 2.68 / 0.63 / 0.18 s forward and 0.54 / 0.25 / 0.20 s/step decode for
v1 / v2 / v3.

For reference, native trainer vs SGLang prefill on the same tokens is 0.0124.

## P3: H100 vs B200 bits, per arith (information only)

```bash
ARITH=v1 P2OUT=$WORK/runs/P2-v1-r1 TAG=r1 bash $THIS/scripts/in_image.sh P3
ARITH=v2 P2OUT=$WORK/runs/P2-v2-r1 TAG=r1 bash $THIS/scripts/in_image.sh P3
ARITH=v3 P2OUT=$WORK/runs/P2-v3-r1 TAG=r1 bash $THIS/scripts/in_image.sh P3
```

Each writes `h100_vs_b200.json`, comparing the run with `reference/b200-export-<arith>.json`:

- how many of the 300 selected-logprob bit patterns equal B200's;
- which visits' route hashes differ;
- the first visit whose partial-residual hash differs.

Any value is acceptable.

## P3h: this H100 run vs the 12-05 H100 run, per arith (information)

CPU only, any `python3` (the script reads two JSON files). `reference/h100-20261205-export-<arith>.json` are the
P2 exports of the 12-05 H100 round on `3dfba9344` (results branch `handoff/h100-ink56-strict-results-20261205`,
`26bbaf213`), copied with only a final newline added.

```bash
mkdir -p $WORK/runs/P3h-r1
for a in v1 v2 v3; do
  python3 $THIS/scripts/p3_compare_b200.py $THIS/reference/h100-20261205-export-$a.json \
    $WORK/runs/P2-$a-r1/export.json $WORK/runs/P3h-r1/h100_vs_h100_20261205-$a.json
done
```

The script labels the two sides `b200_*` and `h100_*`; here the first is the 12-05 H100 run. Expected: 300/300 for
each arith with no route or visit differing, because the code changes since 12-05 give the same forward bits on
B200 (see the end). The kernel ids differ by design (they now name the reuse path and `ebbf10913`). Any value is
a result, not a failure: report it as it is.

## What to send back

Results branch `handoff/h100-ink56-strict-results-20261208`, directory `results/<stage>/`, redacted. Copy binary
files byte-for-byte and check that they still load.

- `results/P0/`: `stage.log`, `gpu_check.txt`, `gpu.txt`, `env.txt`, `checkpoint.diff` (empty if identical).
- `results/P1/`: `stage.log`, `gpu_check.txt`, `pytest-v1.log`, `pytest-v2.log`, `pytest-v3.log`, `determinism.log`.
- `results/P2-v1/`, `results/P2-v2/` and `results/P2-v3/`: `stage.log`, `gpu_check.txt`, `run.log`, `report.json`, `gate.txt`, `gpu_before.txt`,
  `export.json`, `trace.json`. Do not send `triton-cache/` or `tmp/`.
- `results/P3-v1/`, `results/P3-v2/` and `results/P3-v3/`: `stage.log`, `h100_vs_b200.json`.
- `results/P3h/`: `h100_vs_h100_20261205-v1.json`, `-v2.json`, `-v3.json`.
- `not-green-attempts/<stage>-<TAG>/`: any failed run, unchanged apart from redaction.
- `SUMMARY.md`:
  - versions;
  - pass or fail per stage and gate;
  - the determinism line;
  - P2 timing and memory per arith;
  - P3 and P3h numbers;
  - every deviation from this README.

## What was checked on B200 before handoff

- References. `reference/b200-p2-report-*.json` and `reference/b200-export-*.json` are the B200 outputs of the
  12-04/12-05 rounds (pre-merge strict tree, Miles image, torch `2.14.1+cu130`, Triton `3.8.0`, bundled ptxas
  `cuda_13.3.r13.3/compiler.37862127_0`), unchanged. `reference/h100-20261205-export-*.json` are the 12-05 H100
  exports (P3h).
- Dry run at `258306da1` (2026-12-08). One idle B200 ran `scripts/run_stage.sh` P0, P1, P2 v1 / v2 / v3 and
  P3 v1 / v2 / v3 inside the Miles image, from a frozen copy of `258306da1` plus this directory, with the ptxas
  variables unset:
  - `CHECKPOINT_IDENTICAL`, `config_matches_default True visits 48`;
  - `19 passed, 2 deselected` under v1 (229 s), v2 (102 s) and v3 (94 s), and `V2_V3_BACKWARD_DETERMINISTIC`;
  - `ALL_PASS` for all three arith values; timing and memory as in the P2 table;
  - P3 against the B200 references: 300/300 for each arith, no route or visit differing. So #962's
    `torch._grouped_mm` reuse and #1028's final attention code change no forward bit on B200.
- Gradients, outside the runbook, same image: a small model (3 documents, 1,500 tokens, `logprob.sum().backward()`)
  gives the same sha256 for all 670 weight gradients as the pre-reuse code (Triton MoE and dense GEMMs everywhere)
  under v2 and v3, and is deterministic over two runs.
- Kernel tests on the same tree: `test_strict_moe_kernel_id` 4 passed, `test_moe_triton` 27 passed / 1 skipped,
  `test_dense_linear` 100 passed, `test_strict_linear_epilogue` 1 passed,
  `test_strict_triton_ops` 143 passed, `test_ws1_triton_kernels` 36 passed, `test_strict_attention` 48 passed.
- ptxas: `tests/models/inkling2/test_strict_triton_ptxas.py` (every strict op, forward and gradients, bundled vs CUDA
  ptxas in two fresh processes) passes.
- Triton version. Triton 3.7.1 gives other bits from visit 0 on, though every gate passes there; the references are
  from 3.8.0 only.
- SM90 so far: the 12-05 H100 round on `3dfba9344` passed P0, P1 and P2 for v1, v2 and v3 (results `26bbaf213`).
  Not yet run on SM90: this tree, i.e. `torch._grouped_mm` for the BF16 expert and dense GEMMs and the SM90 attention
  backward launch configs of #1028.
