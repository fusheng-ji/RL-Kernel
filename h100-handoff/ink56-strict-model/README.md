# H100 handoff: INK-56 strict Inkling-2-Mini text model, arithmetic v1 and v2, 1 H100

## Why

RFC #736 INK-56 needs the training-side and rollout-side selected-token logprobs to agree bitwise. The strict model,
`rl_engine.models.inkling2.strict`, is one framework-free forward that both sides call. Every operator gives each
token row a result that depends only on that row (and its own document prefix). It has two entry points:

- `forward_full`: packed training sequences, with autograd;
- `prefill_chunk` / `decode_step` / `forward_cached`: inference, with per-visit paged KV and conv state.

`RL_KERNEL_INKLING2_ARITH` selects the arithmetic contract for the trainer and the engine together:

| | v1 (default) | v2 |
|---|---|---|
| dense GEMM, router, experts, LM head | `det`: FP32-FFMA `det_gemm` tile | `tc`: row-independent BF16 tensor-core GEMM, FP32 accumulation |
| attention | `reference`: PyTorch, 64-token tiles aligned to document position | `triton`: batch-invariant Triton relative attention (varlen / paged) |
| MoE | `reference` + FP32 fold in expert order | `triton` grouped experts + INK-28 FP32 slot-order merge |
| short conv, embedding, logprob | eager | WS1 packed conv, Triton embedding, fused softcap logprob |

v1 and v2 give different bits. Each must be batch invariant on its own, and each must stay close to the native Miles
trainer. This round checks both on Hopper (SM90):

- the Triton kernels compile and run there;
- every bitwise property holds **on the H100 itself**: all bitwise checks compare H100 with H100;
- the logprob stays close to the native Miles trainer (a semantic check).

H100 bits may differ from B200 bits. P3 reports that comparison for information only; it is not a gate.

**Toolchain: the Miles image.** Every stage runs inside the Miles image (`radixark/miles:inkling-2-mini`, the
squashfs from the miles handoff's H0: torch `2.14.1+cu130`, Triton `3.8.0`), because the e2e trainer and
rollout run there. The Triton version changes compiled arithmetic: the same tree gives other bits under Triton
3.7.1, though both pass every gate. So the gates and the B200 references are from the image.

Tree: the parent of this README's commit. It holds the strict model with the arithmetic switch, plus the kernels it
binds, merged or cherry-picked from the owners' commits:

- ops-kernels `3e65c4ccc`, its mypy fix `8810cf213` and the Triton-version-independent hardening `35030657d`;
- WS1 `23d87e89a`;
- attention `466948762`;
- MoE / dense GEMM `fdaac3df7`, with the BF16-epilogue wiring `9d1270ba4`.

Pure Triton + PyTorch: **no `setup.py` build**, `rl_engine._C` is not used. The tree also has the graph-capturable
decode (`forward_cached(..., decode=True)`), which P1 tests with a CUDA-graph capture and replay.

Measured on one idle B200 by the dry run through `scripts/in_image.sh` in the Miles image (see the end):

| Stage | What | Hardware | Time (B200) | Time limit to ask |
|---|---|---|---|---|
| **P0** | environment, checkpoint identity, import | 1 H100 | 1 min | 20 min |
| **P1** | small-config tests, bitwise, under v1 then v2; v2 backward determinism (information) | 1 H100 | 5 min | 45 min |
| **P2 v1** | real weights, v1: semantics vs native, 7 bitwise checks, timing, provenance | 1 H100 | 7 min | 60 min |
| **P2 v2** | the same under v2 | 1 H100 | 3 min | 45 min |
| **P3** | H100 vs B200 bits, per arith (information only) | CPU | 1 min | 5 min |

Everything fits in one single-GPU slot of about 3 hours, or in separate slots. No 1×4 or 2×4 is needed. The training
binding (Miles FSDP2+EP8) and the rollout binding (SGLang) are other sessions' handoffs.

Memory: the B200 peak is 51.1 GiB allocated under v1 and 50.1 GiB under v2; the weights are 48 GiB of that. One 80
GB H100 holds it, but **nothing else may run on that GPU**. If P2 runs out of memory, that is a result: report it and
do not change any size.

## Rules

- Detached worktree. `git status --porcelain --untracked-files=no` must be empty before and after. Change no file.
- **Install nothing.** Run every stage inside the Miles image with `scripts/in_image.sh` (pyxis), as below. P0
  records the versions; they must be torch `2.14.1+cu130` and Triton `3.8.0`. If they differ, stop and report.
- One process on the GPU at a time. Every stage writes to its own `<WORK>/runs/<stage>[-<arith>]-<TAG>/` and
  refuses to overwrite.
- `run_stage.sh` unsets the per-operator override variables (`RL_KERNEL_INKLING2_GEMM_BACKEND`,
  `..._ATTENTION_BACKEND`, `..._MOE_BACKEND`) and `RL_KERNEL_INKLING2_STRICT_DEBUG`, so every run uses the contract's
  backends. Do not set them.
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
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-ink56-strict-model-20261204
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
ARITH=v2 bash $THIS/scripts/in_step.sh 3 P2 &
wait
ARITH=v1 P2OUT=$WORK/runs/P2-v1-r1 bash $THIS/scripts/in_step.sh 1 P3
ARITH=v2 P2OUT=$WORK/runs/P2-v2-r1 bash $THIS/scripts/in_step.sh 1 P3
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

## P1: small-config bitwise tests, v1 and v2

```bash
TAG=r1 bash $THIS/scripts/in_image.sh P1
```

The stage runs `tests/models/inkling2/test_strict_model.py` twice, once with `RL_KERNEL_INKLING2_ARITH=v1` and
once with `v2`. The config uses random weights, hidden size 256 and the real head geometry: head_dim 128, d_rel 16,
extent 1024. Each run deselects one test. Every assertion compares exact bits:

- `forward_full` vs prefill chunks of 150 / 64 / 7 / 1 and decode;
- one document vs 8 packed in two orders;
- 8-sequence batched decode vs packed full;
- reference-attention chunking;
- a separate page table for local (window) visits;
- the mutation hook (identity) and the GEMM-backend switch;
- under v2:
  - modes and packing, with page size 128 (paged kernel) and 16 (gathered chunk path);
  - fused logprob vs the logits path the trainer uses;
  - grouped-expert parity for interleaved and stacked `w13`;
  - a decode step captured once in a CUDA graph and replayed 12 times, equal to eager decode and to `forward_full`;
  - in-place weight updates through `param.data.copy_` take effect;
- the backward runs with finite gradients.

**Pass:** `pytest ARITH=v1 rc=0` and `pytest ARITH=v2 rc=0`, each with `14 passed, 1 deselected`.

Then the deselected test, `test_arith_v2_backward_is_deterministic`, runs on its own. It runs two v2 backward passes
and compares gradient bits for 38 parameters. It prints `V2_BACKWARD_DETERMINISTIC`, or the names of the parameters
that differ. This is **information, not a gate**; WS2 deterministic training relies on it. B200:
`V2_BACKWARD_DETERMINISTIC`.

## P2: real weights, per arith

```bash
ARITH=v1 TAG=r1 bash $THIS/scripts/in_image.sh P2
ARITH=v2 TAG=r1 bash $THIS/scripts/in_image.sh P2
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
| v1 | 0.0124 | 2.75 s | 0.41 s/step | 0.79 s/step |
| v2 | 0.0127 | 0.66 s | 0.15 s/step | 0.16 s/step |

For reference, native trainer vs SGLang prefill on the same tokens is 0.0124.

## P3: H100 vs B200 bits, per arith (information only)

```bash
ARITH=v1 P2OUT=$WORK/runs/P2-v1-r1 TAG=r1 bash $THIS/scripts/in_image.sh P3
ARITH=v2 P2OUT=$WORK/runs/P2-v2-r1 TAG=r1 bash $THIS/scripts/in_image.sh P3
```

Each writes `h100_vs_b200.json`, comparing the run with `reference/b200-export-<arith>.json`:

- how many of the 300 selected-logprob bit patterns equal B200's;
- which visits' route hashes differ;
- the first visit whose partial-residual hash differs.

Any value is acceptable.

## What to send back

Results branch `handoff/h100-ink56-strict-results-20261204`, directory `results/<stage>/`, redacted. Copy binary
files byte-for-byte and check that they still load.

- `results/P0/`: `stage.log`, `gpu_check.txt`, `gpu.txt`, `env.txt`, `checkpoint.diff` (empty if identical).
- `results/P1/`: `stage.log`, `gpu_check.txt`, `pytest-v1.log`, `pytest-v2.log`, `determinism.log`.
- `results/P2-v1/` and `results/P2-v2/`: `stage.log`, `gpu_check.txt`, `run.log`, `report.json`, `gate.txt`, `gpu_before.txt`,
  `export.json`, `trace.json`. Do not send `triton-cache/` or `tmp/`.
- `results/P3-v1/` and `results/P3-v2/`: `stage.log`, `h100_vs_b200.json`.
- `not-green-attempts/<stage>-<TAG>/`: any failed run, unchanged apart from redaction.
- `SUMMARY.md`:
  - versions;
  - pass or fail per stage and gate;
  - the determinism line;
  - P2 timing and memory per arith;
  - P3 numbers;
  - every deviation from this README.

## What was checked on B200 before handoff

- One idle B200 ran P0, P1, P2 v1 and P2 v2 through `scripts/in_image.sh` in the Miles image (torch
  `2.14.1+cu130`, Triton `3.8.0`), from a frozen copy of this tree. `<WORK>` was laid out as above, with
  `EXTRA_MOUNTS` for a symlinked checkpoint. Results:
  - `CHECKPOINT_IDENTICAL`;
  - `14 passed, 1 deselected` under v1 and under v2, and `V2_BACKWARD_DETERMINISTIC`;
  - `ALL_PASS` for both arith values.

  `reference/b200-p2-report-*.json` and `reference/b200-export-*.json` are that run's outputs. P3 against them
  gives 300/300, by construction.
- Triton version. The same tree in the rlkernel environment (torch 2.13 / Triton 3.7.1) also passes every gate,
  with other bits from visit 0 on. Its outputs are not the references.
- Effect of the Triton-version hardening of the fused AttnRes (ops-kernels `35030657d`), both runs in the image:
  - before the hardening, with exactly five AttnRes sources (visits 42–47), the fused kernel differed from the
    eager reference under 3.8.0 only;
  - against the pre-hardening run, only visits 42–47 change; visits 0–41 are bit-identical.
- `p2_check.py` with the shipped JSON reproduces the `report.json` made from the original dumps.
- Not run anywhere yet: any SM90 run of this model in the image.
