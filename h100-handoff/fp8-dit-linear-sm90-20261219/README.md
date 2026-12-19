# H100 handoff: the FP8 DiT linear on SM90, and where layout invariance breaks (2026-12-19)

## Why

RFC #420 (MiniMax-H3), the G7 operator `fp8_dit_linear` and the N3 scale record/replay. Everything in
`docs/operators/fp8-dit-linear.md` was measured on one B200. Three things that page says cannot be checked there:

- **The SM90 path has never run.** It compiles (`nvcc -arch=sm_90` on both `.cu` files), and `resolve_backend` gates it
  on the pinned DSv4 DeepGEMM, but no SM90 GPU has executed it. On SM90 the operator takes a *different* branch of its
  own code: it passes FP32 scales strided and leaves the UE8M0 cast to the kernel (`_pass_fp32_scales`), where SM100
  passes contiguous scales and casts first. The byte-equality tests against the golden are therefore the first real
  test of that branch.
- **The row-subset window is a property of the BLAS and the architecture.** At a realistic layout the thing that breaks
  a bitwise trajectory is not attention and not this operator: it is a BF16 cuBLAS GEMM called with *few rows*. On
  B200, for 5376x14336 under the default BLAS, the first `m` rows of a `2m`-row call differ from an `m`-row call at
  `m` = 60, 120 and 128, and agree at 4, 8, 16, 240 and up. H3's text token refiner runs on the text rows alone, which
  lands in that window, so the default recipe now covers its linears too. **What that window is on H100 is unknown**,
  and it decides whether the same recipe is enough there.
- **Latency, peak memory and the error against FP64 are SM100 numbers.** SM90 has none.

**Relation to the joint handoff.** `handoff/h100-h3-trajectory-joint-20261219` has a stage `fp8` that runs the
fixture-sized arms of an older snapshot of this code (before the layout presets, the refiner coverage, the probes and
the `Layout` fix). This handoff supersedes it for FP8. If both are queued, run this one; if that stage has already run,
its results still stand for the fixture, and the stages to run here are `probe`, `traj` and `bench`.

## Setup

One GPU is enough. The H3 environment of the 2026-12-17 trajectory-contract round is right; nothing is installed into
it, and vLLM-Omni is not needed.

| Variable | What |
|---|---|
| `RLK` | the checkout made below |
| `PY` | Python of the torch 2.13.0+cu130, Triton 3.7.1 environment |
| `CKPT` | the pinned `MiniMax-H3@42ed227` checkpoint (`transformer/`, 14 shards) |
| `WEIGHTS` | the extracted weights directory `RL_KERNEL_H3_WEIGHTS` points at |
| `PROVIDER` | diffusers at `f53d552036a0d1bd5570782a39cd40cfabf112bc`, clean |
| `OVERLAY` | a directory with `accelerate`; an empty one is right if `PY` already has it |
| `CUDA_HOME` | a CUDA 13.0 toolkit (DeepGEMM compiles with its `nvcc`) |
| `DEEPGEMM` | a directory holding the pinned `deep_gemm` 2.6.1+e21c821 of the DSv4 round |
| `OUT` | a new, empty directory on shared storage, about 10 GB free |
| `LOCAL_TMP` | optional: node-local cache root, default `/tmp` |

**DeepGEMM.** Link only the package and its metadata into a fresh directory, as the joint handoff describes:

```bash
mkdir <DEEPGEMM> && ln -s <DSV4_ENV>/lib/python3.*/site-packages/deep_gemm* <DEEPGEMM>/
```

Without it `resolve_backend` raises and the FP8 stages record NOT RUN and stop. Do **not** set
`RL_KERNEL_DEEPGEMM_ALLOW_UNPINNED`: an unpinned build would make every bitwise verdict meaningless.

## Run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-fp8-dit-linear-sm90-20261219
git worktree add --detach <RLK> FETCH_HEAD
git -C <RLK> log -2 --format='%h %s'    # this handoff, then "docs(fp8-dit-linear): the default recipe is bitwise ..."
export RLK=... PY=... CKPT=... WEIGHTS=... PROVIDER=... OVERLAY=... CUDA_HOME=... DEEPGEMM=... OUT=...
H=$RLK/h100-handoff/fp8-dit-linear-sm90-20261219
CUDA_VISIBLE_DEVICES=0 bash $H/run.sh build
```

After `build` the stages are independent and may share a node. Every command is logged to `<OUT>/<stage>/<name>.log`
with its exit code in `<OUT>/rc/<stage>.tsv`; a failed command does not stop the ones after it. A stage runs once: to
repeat it, move its directory away.

| Priority | Stage | What | Needs `CKPT` | B200 time |
|---|---|---|---|---|
| 1 | `ops` | the SM90 backend gate, the operator's CUDA tests, the record/replay tests, the regression set | no | 4 min |
| 2 | `probe` | each operation's batch question and the row-subset sweep: the window on this GPU | no | 2 min |
| 3 | `traj` | the live H3 trajectory: the default recipe at two layouts, the control without the refiner, the first differing module, log-prob and KL | yes | 20 min |
| 4 | `bench` | latency, peak memory and the error against FP64, per shape | no | 3 min |
| — | `check` | reads `<OUT>` and prints the verdict table against the B200 reference | no | seconds |

`traj` holds one BF16 transformer (about 38 GB) plus the FP8 copies of 312 linears; it fits in 80 GB. Do not add
`--fp32-only`: see *Not run* below.

## What each stage must show

| Gate | Pass | If it fails |
|---|---|---|
| `ops/backend` | prints `deepgemm_sm90`, version `2.6.1+e21c821`, an `nvcc` of 13.x, the GPU's SM count | nothing else here is meaningful; report the line and stop |
| `ops/pytest` | the CUDA tests green, in particular the byte-equality of the replay quantizer and of `ordered_gemm_fp32` against the golden — the first exercise of the SM90 scale path | report the failing test with its assertion; a byte-equality failure here is a real SM90 bug in the operator, not a tolerance question |
| `ops/regression` | green but for this repository's known baseline failures | diff against a baseline run before blaming the change |
| `probe/batch` | no operation fails the batch question at 12, 264, 925, 3160 rows (as on B200: attention under every SDPA backend, the four block linears under both BLAS libraries, the norms, SwiGLU, the FP8 linear) | a failure here is new and matters: name the op |
| `probe/rows` | **no expected answer** — record which `m` are not row-subset invariant, per shape and per BLAS | this is the measurement, not a gate |
| `traj/default-*` | at both layouts: `repeat`, batched `forced`, `free_running` and `no_record` bitwise; `altered_scale` fails | if a bitwise arm fails on SM90 where B200 passes, the row-subset window is wider here: compare with `probe/rows` and say which modules would have to be covered |
| `traj/no-refiner-medium` | expected to **fail** (that is the control showing the refiner matters) | if it passes, H100's window excludes 120 rows; say so, it is a finding |
| `traj/first-divergence-*` | the first differing module of the *unquantized* model: B200 gives `proj_out` at 12 rows and `token_refiner.refiner_blocks.0.ff.net.2` at 3160 | a different module is the interesting result; copy the JSON |
| `bench/*` | no gate: numbers | — |

## Not run here, and why

- **The FP32 reference arm** (`--fp32-only`). The FP32 transformer is about 77 GB of weights before activations; an
  80 GB H100 will not hold it. The quality rows against FP32 stay SM100-only.
- **Layouts larger than `medium`** (3160 packed rows). Nothing larger has been run anywhere.
- **ROCm.** Not implemented.
- **`--execution candidate` together with FP8.** That path replays each block from a dict of named weights and never
  calls the swapped modules, so the arm would not be FP8 at all.
- **Backward on the trajectory.** The arms are inference; `backward_dw` is claimed run-to-run identical only.

## Reporting back

```bash
bash $H/run.sh check          # the verdict table, and summary.json
"$PY" $H/collect.py "$OUT" <DEST>
```

`collect.py` copies only what may leave the machine, replaces the paths above by placeholders, and refuses a file that
still holds a private value. Send `<DEST>` (a few MB). What is most wanted, in order: the `ops/backend` line, the
`probe/rows` table, the `traj` verdicts, and the bench numbers.
