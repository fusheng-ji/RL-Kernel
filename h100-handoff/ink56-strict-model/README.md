# H100 handoff: INK-56 strict Inkling-2-Mini text model (P1), 1 H100

## Why

RFC #736 INK-56 needs the training-side and rollout-side selected-token logprobs to agree bitwise. P1 is one
framework-free strict model, `rl_engine.models.inkling2.strict`, that both sides call. Every operator is
row-invariant: fixed-tile FP32 GEMMs, fixed reduction trees, position-aligned attention tiles, and stable routing.
It has two entry points:

- `forward_full`: packed training sequences, with autograd;
- `prefill_chunk` / `decode_step` / `forward_cached`: inference, with per-visit paged KV and conv state.

On one B200 with the real BF16 checkpoint (`reference/b200-p1-report.json`), the results were:

- **bitwise**: 0 bit mismatches in all 7 checks. These are full vs single prefill, 128-token chunks,
  37-token chunks with page size 16, and prefill + 200 decode steps; one document vs 8 packed in two orders;
  and batch-8 decode vs packed full;
- **semantics**: on 4 recorded Miles GRPO samples (2,981 response tokens), strict vs native Miles trainer
  mean |Δlogprob| = 0.0109. For reference, native trainer vs SGLang prefill on the same tokens = 0.0124;
- **provenance**: 48 `VisitEvidence` records, `fallback_free`, `logical_visits=48`, an INK-33 trace and an INK-59
  export with `[N,48,8]` routes.

This round runs the same code on Hopper (SM90). It shows that the Triton kernels compile and run there and that
every bitwise property holds **on the H100 itself**. All bitwise checks compare H100 with H100. H100 bits may
differ from B200 bits; P3 reports that comparison for information, and it is not a gate.

Tree: the parent of this README's commit (`42b804117`, branch `claude/ink56-strict-model-3d813c`). Pure Triton +
PyTorch: **no `setup.py` build**, `rl_engine._C` is not used.

| Stage | What | Hardware | Time (B200) | Time limit to ask |
|---|---|---|---|---|
| **P0** | environment, checkpoint identity, import | 1 H100 | 3 min (hashing 50 GB) | 20 min |
| **P1** | tiny random-weight tests, bitwise (6 tests) | 1 H100 | 8 min | 45 min |
| **P2** | real weights: semantics vs native, 7 bitwise checks, timing, provenance | 1 H100 (80 GB is enough) | 20 min | 2 h |
| **P3** | H100 vs B200 bits (information only) | CPU | 1 min | 5 min |

P0-P3 fit in any free single-GPU slot. No 1×4 or 2×4 allocation is needed. The training binding (Miles
FSDP2+EP8, 2×4) and the rollout binding (SGLang) are other sessions' handoffs.

Memory: B200 peak 51.2 GiB allocated, of which 48 GiB is weights. One 80 GB H100 holds it, but **nothing else
may run on that GPU**. If P2 runs out of memory, that is a result: report it and do not change any size.

## Rules

- Detached worktree. `git status --porcelain --untracked-files=no` must be empty before and after. Change no file.
- **Install nothing.** Use an existing environment with Python 3.12, torch 2.13.x (cu13x), Triton 3.7.x and
  safetensors. The B200 run used torch `2.13.0+cu130`, Triton `3.7.1`, Python 3.12. P0 records what you have.
  If the versions differ, run anyway and say so.
- One process on the GPU at a time. Every stage writes to `<WORK>/runs/<stage>-<TAG>/` and refuses to overwrite.
- **Report failures as they are.** Change no script, test, bound or size. Move a failed run's directory
  unchanged to `not-green-attempts/<stage>-<TAG>/` in the results, then rerun only with a new `TAG`.
- Push only the results branch. No PR, no comment.
- Redact everything sent back. That means cluster, job, node, partition, account, user, environment name,
  `/home/...` and `/data/...` paths, `<WORK>`, IPs, PCI ids, GPU UUIDs, UID/GID and email. The host becomes
  `node-a`. `git add -f` the logs, then `git commit -s` with no AI lines.

## Setup

Placeholders:

- `<REPO>`: a clone of the fork;
- `<W>`: the detached worktree;
- `<WORK>`: a directory with `models/Inkling-2-Mini-bf16` and room for outputs (about 1 GB);
- `<PY>`: the environment's python;
- `<THIS_DIR>`: `<W>/h100-handoff/ink56-strict-model`.

The checkpoint is the BF16 conversion of `thinkingmachines/Inkling-2-Mini` from the miles handoff (H1 converts it
to `<WORK>/models/Inkling-2-Mini-bf16` and checks it byte-identical twice). `reference/checkpoint-bf16.sha256` holds
the B200 hashes of all 39 files. They are the same as the miles handoff H1 `bf16_a.sha256`, up to sort order.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git <handoff branch>
git worktree add --detach <W> FETCH_HEAD          # the commit with this README; the tested code is its parent
cd <W> && git log -2 --format='%H %s'
export W=<W> WORK=<WORK> THIS=<W>/h100-handoff/ink56-strict-model PY=<PY>
export CUDA_VISIBLE_DEVICES=<one idle H100>
```

`scripts/run_stage.sh` sets `PYTHONPATH=$W`, `OMP_NUM_THREADS=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, and a
`TRITON_CACHE_DIR` / `TMPDIR` inside the run directory, so the Triton compile happens fresh on SM90.

## P0: environment and checkpoint

```bash
TAG=r1 bash $THIS/scripts/run_stage.sh P0
```

**Expected** (`runs/P0-r1/stage.log`):

- `gpu.txt` shows an H100 with compute capability 9.0;
- `env.txt` gives the versions;
- `CHECKPOINT_IDENTICAL`;
- `config_matches_default True visits 48`.

If the checkpoint differs, **stop and report** `checkpoint.diff`.

## P1: tiny-config bitwise tests

```bash
TAG=r1 bash $THIS/scripts/run_stage.sh P1
```

**Expected:** `pytest rc=0` and `6 passed`. B200 took 476 s. The six tests compare exact FP32 bits:

- `forward_full` vs prefill chunks of 150 / 64 / 7 / 1 and decode;
- one document vs 8 packed in two orders;
- 8-sequence batched decode vs packed full;
- reference-attention chunking;
- backward runs with finite gradients;
- a separate page table for local (window) visits.

## P2: real weights

```bash
TAG=r1 bash $THIS/scripts/run_stage.sh P2
```

The stage first loads the checkpoint, about 30 s on B200. It then runs `scripts/inkling2_strict_p1_check.py`, the
same script as on B200, through `scripts/p2_check.py`. The wrapper only swaps the sample loader to read
`reference/b200-native-samples.json`: the same 8 shortest step-0 Miles GRPO samples with the native trainer and
SGLang logprobs as FP32 bit patterns. Then `scripts/p2_gate.py` checks `report.json`.

**Pass** (`gate.txt` ends with `ALL_PASS`), the same gates as B200:

- all 7 `bitwise.*` checks have `bit_mismatches == 0`. These are the bitwise gates, computed on the H100 alone;
- `evidence.complete`, `evidence.fallback_free` and `logical_visits == 48`; routes `[300, 48, 8]`;
- semantics: 4 samples, strict vs native trainer `mean_abs <= 0.02` (B200: 0.0109).

Also report the following as information, not gates:

- `timing` (B200: full 300 tokens 2.8 s, decode 0.91 s/step, batch-8 decode 2.1 s/step);
- `max_memory_gib` (B200: 51.2);
- the other semantic rows.

## P3: H100 vs B200 bits (information only)

```bash
P2OUT=$WORK/runs/P2-r1 TAG=r1 bash $THIS/scripts/run_stage.sh P3
```

This writes `h100_vs_b200.json`: how many of the 300 selected-logprob bit patterns equal B200's, which visits'
route hashes differ, and the first visit whose partial-residual hash differs. Any value is acceptable.

## What to send back

Results branch `handoff/h100-ink56-strict-results-<date>`, directory `results/<stage>/`, redacted. Copy binary
files byte-for-byte and check that they still load.

- `results/P0/`: `stage.log`, `gpu.txt`, `env.txt`, `checkpoint.diff` (empty if identical).
- `results/P1/`: `stage.log`, `pytest.log`.
- `results/P2/`: `stage.log`, `run.log`, `report.json`, `gate.txt`, `gpu_before.txt`, `export.json`, `trace.json`.
  Do not send `triton-cache/` or `tmp/`.
- `results/P3/`: `stage.log`, `h100_vs_b200.json`.
- `not-green-attempts/<stage>-<TAG>/`: any failed run, unchanged apart from redaction.
- `SUMMARY.md`:
  - versions;
  - pass or fail per stage and gate;
  - P2 timing and memory;
  - P3 numbers;
  - every deviation from this README.

## What was checked on B200 before handoff

- The whole P0-P3 sequence ran through `run_stage.sh` on one B200, with `<WORK>` laid out as above, and P2
  printed `ALL_PASS`.
- `p2_check.py` with the shipped JSON reproduces the B200 `report.json` that was made from the original dumps:
  identical semantic statistics and bitwise results.
- The dry run's P3 against `reference/b200-export.json` (two separate B200 processes) reports all 300 logprob bit
  patterns equal, no route visit differing and no partial-residual visit differing. The model is reproducible
  run to run on one GPU type.
- What has not run anywhere: any SM90 compile of these Triton kernels (det_gemm FP32 tile, row RMSNorm,
  batch-invariant logprob) inside this model.
