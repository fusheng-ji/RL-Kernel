# H100 handoff: INK-56 batch-invariant Triton kernels for Inkling 2 Mini ops, 1 H100 (2026-12-04)

## Why

RFC #736 INK-56 needs a strict Inkling 2 Mini model whose training and inference forward passes give the
same bits. Seven rows had only a PyTorch reference. They now have Triton forward and deterministic
backward kernels:

- INK-08 Block Attention Residual mix;
- INK-20 rank-64 cross-pass message gate;
- INK-13 per-token attention sink and output gate;
- INK-11 relative-logit projection (default exact mode, plus `exact=False` on tensor cores);
- INK-07 Q / K / rel L2 clip, with the INK-12 full-attention log scaling fused in;
- INK-28 expert-row merge and block-residual update.

The INK-56 performance plan (O3) added on top:

- **multi-query AttnRes**: up to four queries over the same sources in one pass (the three full-layer input
  streams, the four message reads);
- **2048 + 256 lanes** per 2304-wide row instead of 4096;
- **RMSNorm fused** into AttnRes and into the message blend, with a BF16 output. The norm uses the fixed
  pair tree (`inkling_rmsnorm_tree_reference`, the CPU formula of `inkling_rmsnorm`); a standalone
  `inkling_rmsnorm_tree_strict` uses the same contract.

Every result so far comes from B200 (SM100). This round proves the same code on one H100 (SM90):

1. the Triton kernels compile and run on SM90;
2. the forward is **bit-identical to the PyTorch reference** for every op except INK-20 and INK-11
   `exact=False`, which are close to it (as on B200). Each multi-query output is bit-identical to a
   single-query call; each fused norm output is bit-identical to the tree-norm reference of the unfused op;
3. every op is **batch invariant**: a token row's result does not depend on how many rows are in the call;
4. the backward is **deterministic**: no atomics, identical bits run to run and process to process;
5. forward + backward of every op **captures in a CUDA graph** and the replay equals eager bit for bit;
6. how fast the kernels are against the PyTorch reference, and O3 against the kernels before it, on H100.

Every check compares the kernels with the reference **on the same device**. Bits may differ from B200;
that is not a failure (K3 records it for information only).

**Triton version.** Under Triton 3.8.0 (the Miles image) the earlier AttnRes kernel stopped matching the
reference for exactly five sources: the compiler rewrote a scalar-vector-scalar product. Every
bit-critical forward product and fold addition now uses inline PTX `mul.rn.f32` / `add.rn.f32`, which no
compiler pass can re-associate, and the whole suite passes on B200 under both Triton 3.7.1 and 3.8.0.
Report the Triton version from `env.txt` either way.

**ptxas (new in this round).** SGLang imports `flashinfer`, which points Triton at the system CUDA ptxas
(`TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas`, CUDA 13.0), while a trainer process uses
Triton's bundled ptxas. LLVM packs neighbouring FP32 operations into `mul.rn.f32x2` / `add.rn.f32x2`, and
the CUDA 13.0 ptxas (V13.0.88) fuses such a pair into `FFMA2` despite `.rn` and `--fmad=false`; the
bundled ptxas does not. On B200 that changed the bits of the message gate + RMSNorm forward and of several
backward kernels between the two processes. Every product that feeds an addition in the strict kernels now
uses scalar inline PTX, which neither ptxas fuses; under the bundled ptxas the bits are unchanged
(`reference/b200-op-hashes.json` still holds). The new stage **K6** compiles and runs every strict op twice
in fresh processes with empty Triton caches, once with the bundled ptxas and once with
`/usr/local/cuda/bin/ptxas`, and requires identical outputs and gradients. On SM90 Triton uses its bundled
`ptxas` (CUDA 12.9, through `TRITON_PTXAS_PATH`) instead of `ptxas-blackwell` (CUDA 13.3); the test sets both
variables, so on H100 K6 compares CUDA 12.9 with the image's CUDA 13.0.

The previous round of this runbook (code `8b851de73`) reported all six stages PASS on H100. This round
reruns K0 to K5 on the fixed code and adds K6.

Code: commit `b9af22851596e945dd8ffbf6034a14f98d430e34`, tree `5eef3af38da36f1912780c8dec1ca3dd8f670ac7`
(ten signed-off code commits on `cab48e08a`; its `rl_engine/`, `tests/` and `benchmarks/` equal
`f98adf1e8` on `feat/ink56-ops-kernels`; plus earlier versions of this runbook in its history; the
commit carrying this README is its only child, so it is `FETCH_HEAD~1`). K5's "before" side is the kernel
files of `3e65c4ccc82f2412d3964c9f20857eb531d37ddc`, an ancestor; the script reads them from the
worktree's history. The kernels are pure Triton: **no `setup.py` build is needed and `rl_engine._C` is not
used**. This folder only holds the runbook and its scripts; it changes no code.

| Stage | What | Hardware | Time on B200 (image) | Ask |
|---|---|---|---|---|
| **K0** | image versions, SM90 check, pinned GPU, kernels import | 1 H100 | 5 s | 5 min |
| **K1** | 180 tests (143 strict + 37 reference), three times | 1 H100 | 16 to 18 min (first run compiles) | 40 min |
| **K2** | CUDA graph capture of forward + backward, 12 paths | 1 H100 | 25 s | 5 min |
| **K3** | output/gradient sha256 in two processes, reference parity, row invariance | 1 H100 | 1.5 min | 10 min |
| **K4** | timings, reference vs strict, 1 / 64 / 4096 / 16384 tokens | 1 H100 | 30 s | 20 min |
| **K5** | O3 before/after (v1 kernels vs multi-query + fused norm), same token counts | 1 H100 | 40 s | 15 min |
| **K6** | every strict op under the bundled ptxas and the image's CUDA ptxas, bits compared | 1 H100 | 4.5 min (two cold compiles) | 15 min |

All seven stages fit one single-GPU slot of **1.5 h** (about 25 min on an idle B200 in the image). They need nothing from
the 2 x 4 queue. Peak GPU memory is 7.3 GiB (K4, 16384 tokens), so an 80 GB card is enough. Disk: under
1 GB (Triton cache and outputs).

## Rules (as in the earlier rounds)

- Detached worktree at the code commit. `git status --porcelain --untracked-files=no` must be empty before
  and after; `run_ops.sh` checks the commit, the tree and the status and stops (exit 2) otherwise.
  Change no file.
- **Install nothing.** No `pip install`, no `setup.py`. Use an existing environment (below).
- One GPU per run, pinned with `CUDA_VISIBLE_DEVICES=<k>` (nvidia-smi index). `run_ops.sh` checks before
  every stage that GPU `<k>` is idle (under 1 GiB used, no compute process); a busy GPU turns that stage into
  `FAIL gpu-not-idle` (rerun it with a new `TAG` on an idle GPU).
- Report failures as they are. Change no test, bound or script to make a result pass. A failed or partial
  stage is copied unchanged to `not-green-attempts/`; rerun only with a new `TAG` (the script refuses to
  reuse an output folder).
- Push only the results branch. No PR, no comment.
- Redact everything sent back (see "Return"). `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

**Software is the Miles image's, unchanged: torch 2.14.1+cu130, Triton 3.8.0** (the image the end-to-end
runs use: `miles-inkling2-mini.sqsh`, the same file as the miles handoff `handoff/h100-miles-inkling2-20261126`;
reuse the imported file, do not import it again). K0 fails on any other torch or Triton version. Do not
`pip install` anything, inside or outside the image. The code is used through `PYTHONPATH=<W>` only; no
`setup.py` build (`rl_engine._C` is not needed). The container is started with enroot/pyxis
(`srun --container-image`); Triton cache and temp files go to `<WORK>`, so every run compiles the kernels
fresh for SM90. Nothing else is needed: no SGLang/miles runs, no weights, no downloads. (Outside the image
the same code was also validated with torch 2.13.0 + Triton 3.7.1; the bit-identical ops give the same
bits under both Triton versions.)

Placeholders: `<REPO>` a clone of the fork (not a worktree), `<W>` a new detached worktree of that clone,
`<WORK>` a scratch directory that holds `images/miles-inkling2-mini.sqsh` (outputs, Triton cache and temp
files go here too), `<THIS_DIR>` this folder inside a checkout of the handoff branch tip, `<PART>` /
`<ACCOUNT>` your Slurm partition and account (job name stays `exp`), `<TAG>` a fresh name per attempt
(`r1`, `r2`, ...).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-ink56-ops-kernels-20261204
git worktree add --detach <W> FETCH_HEAD~1          # = EXPECTED_HEAD in scripts/run_ops.sh
git -C <W> log -1 --format='%H %s'
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
```

## Run

```bash
mkdir -p <WORK>/jobs
sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/jobs/exp-%j.out \
  --export=ALL,WORK=<WORK>,W=<W>,THIS=<THIS_DIR>,TAG=<TAG> \
  <THIS_DIR>/scripts/run_image_1gpu.sbatch K0 K1 K2 K3 K4 K5 K6
```

`run_image_1gpu.sbatch` asks for `--gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00`; change only
the resource lines if your cluster names GPUs differently, and report it. It mounts `<WORK>`, `<W>`,
`<THIS_DIR>` and the clone's git directory (a worktree's `.git` points there) into the image and runs
`scripts/run_ops.sh` with the image's `python3`. Each stage writes `<WORK>/ink56-ops-<TAG>/<stage>/` and one
line `<stage> PASS|FAIL <seconds>` to `<WORK>/ink56-ops-<TAG>/verdicts.txt`. A FAIL does not stop the
later stages. Stages can also be run one at a time (same command with one stage name, same `TAG` only for
stages not yet run).

**On a shared 1x4 / 2x4 node** (no free single-GPU slot): do not ask for a 1-GPU step with `--overlap`, it
can land on a GPU another step is using. Run the stages on one pinned, idle GPU `<k>` instead; several
runbooks may run in parallel on different `<k>`. In a new allocation:

```bash
sbatch -p <PART> -A <ACCOUNT> --gres=gpu:<n> --output=<WORK>/jobs/exp-%j.out \
  --export=ALL,WORK=<WORK>,W=<W>,THIS=<THIS_DIR>,TAG=<TAG>,PIN=<k> \
  <THIS_DIR>/scripts/run_image_pinned.sbatch K0 K1 K2 K3 K4 K5 K6
```

Inside an image step that already sees the node's GPUs, run the inner command directly:

```bash
CUDA_VISIBLE_DEVICES=<k> W=<W> PY=python3 WORK=<WORK> TAG=<TAG> bash <THIS_DIR>/scripts/run_ops.sh K0 K1 K2 K3 K4 K5 K6
```

`run_ops.sh` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so `<k>` is the same GPU for CUDA and `nvidia-smi -i <k>`.

## Expected and pass gates (same as B200)

- **K0** PASS: `env.txt` shows `capability 9.0`, `visible_gpus 1` (after `CUDA_VISIBLE_DEVICES`),
  `torch 2.14.1+cu130`, `triton 3.8.0`, `kernels_import_ok`, and the code commit and tree above; `gpu.txt` is
  the pinned GPU only. `gpu.txt` has the card name, memory, driver and compute capability only.
- **K1** PASS: all three runs end with `180 passed` (`runs.txt`). The tests include, per op:
  - forward bit-identical to the reference (INK-08, INK-13, INK-11 exact, INK-07/12, INK-28 merge and
    residual); INK-20 within `atol/rtol 2e-2` with mean absolute error < 2e-3; INK-11 `exact=False`
    within `1e-2`;
  - AttnRes with every source count from 1 to 9, and a hard-data test at the real width (odd token count,
    row magnitudes 1e-3 to 1e3, query scaled up to 300x);
  - O3: multi-query outputs equal single-query calls and the reference (1 to 9 sources, 1/3/4 queries,
    with and without addend; rows of one parameter and mixed-dtype queries); fused AttnRes + norm and message gate + norm equal the tree-norm reference
    of the unfused op; hidden sizes 17, 128, 2048, 3072 (power-of-two and tail lanes, an all `-0` row);
  - row invariance: 1, 3, 64, 65 and 333 rows and an interior window equal the full call bit for bit;
  - backward: two runs bit-identical, close to autograd of the reference, per-row gradients batch
    invariant;
  - forward of all ops captured in CUDA graphs, replay equal to eager.
  A failure of any bitwise test on SM90 is a real finding: keep the log, do not rerun it away.
  B200: 180 passed in each of the three runs.
- **K2** PASS: `graph capture fwd+bwd: 12/12 captured and bitwise equal to eager` (`graph.log`, per-op
  rows in `graph.json`). B200: 12/12.
- **K3** PASS: `compare.txt` reads `two_processes_identical True`, `bitwise_expected_rows 36 not_equal []`,
  `row_invariance 11 of 11 []`, `VERDICT PASS`. The line `informational_same_bits_as_b200` counts rows
  whose bits equal B200's (`reference/b200-op-hashes.json`, 42 rows); any value is acceptable, just report
  it. B200: all as above, 42 of 42 against itself across separate processes.
- **K4** PASS = the benchmark finishes (rc 0). No speed gate; report `bench.md` and `peak_allocated_gib`.
  B200 reference (image, idle GPU): `reference/b200-bench.json`. There, every strict forward was faster
  than the PyTorch reference at every size (INK-20 message gate 2.7x at 16384 tokens, the others 5.1x to
  105x); INK-11 exact was 0.648 ms at 16384 tokens against 0.140 ms for Miles' cuBLAS einsum
  (`exact=False`: 0.225 ms).
- **K5** PASS = the before/after benchmark finishes (rc 0). No speed gate; report `o3.json`. B200 reference
  (image, idle GPU): `reference/b200-o3.json`. At 16384 tokens, after/before: one query forward 1.43x
  faster, forward+backward 1.68x; three input queries 1.56x / 1.81x; four message queries 1.89x / 1.59x;
  three queries + RMSNorm forward 2.0x. (The fused-norm forward+backward ratios of 40x to 80x come from
  the "before" side: without `rl_engine._C`, as in the image, `rmsnorm_triton`'s weight gradient falls back
  to a per-row Python loop; they are not a kernel comparison.) Forward+backward at 1 and 64 tokens is host
  bound: compare at 4096 and 16384 tokens.
- **K6** PASS: `pytest.txt` ends with `1 passed` (and `rc=0`). `ptxas.txt` lists the two ptxas builds; they
  must differ (if they are the same build, or `/usr/local/cuda/bin/ptxas` is missing, the test is skipped and
  K6 is FAIL: report `ptxas.txt`). A mismatch lists each differing output or gradient; keep the log.
  B200: 1 passed (bundled `cuda_13.3`, alternative `cuda_13.0`).

If K0 fails because the card is not SM90, stop and report. If any stage hits a Triton compile error on
SM90, keep the whole log (it is the finding) and continue with the other stages.

## Return

Branch `handoff/h100-ink56-strict-results-20261204` on the fork (shared with the other INK-56 parts),
folders:

- `results/ink56-ops-K0/` ... `results/ink56-ops-K6/`: the green stage folders, copied from
  `<WORK>/ink56-ops-<TAG>/<stage>/`, plus `results/ink56-ops-verdicts.txt`;
- `results/ink56-ops-SUMMARY.md`: one line per stage (PASS/FAIL, seconds), the versions from `env.txt`,
  the K3 `informational_same_bits_as_b200` line, the K4 and K5 tables, the K6 `ptxas.txt` lines, and any deviation (environment
  versions, reruns and why);
- `not-green-attempts/ink56-ops-<stage>-<TAG>/`: every failed or partial attempt, unchanged except for
  redaction.

Contents to return per stage (each also has `gpu_idle.txt`): K0 `env.txt`, `gpu.txt`; K1 `runs.txt`, `pytest-{1,2,3}.txt`; K2 `graph.log`,
`graph.json`; K3 `hashes-a.json`, `hashes-b.json`, both `.log`, `compare.txt`; K4 `bench.json`, `bench.md`,
`bench.log`; K5 `o3.json`, `o3.log`; K6 `ptxas.txt`, `pytest.txt`. **Do not return** the Triton cache or the temp folder
(`<WORK>/triton-cache-*`, `<WORK>/tmp-*`).

Redaction before the commit: copy the stage folders into the results checkout, then run the helper on the
copy (never on the originals):

```bash
W=<W> PY=<PY> WORK=<WORK> bash <THIS_DIR>/scripts/redact.sh <results checkout>/results
```

It replaces `<W>`, `<WORK>`, the environment prefix, `$HOME`, the host name (`node-a`) and the user name,
then scans for absolute `/home` `/data` paths, IP addresses, email, GPU UUIDs, PCI bus ids, UID/GID
patterns and scheduler words, and exits 1 with the hits if anything is left; fix those by hand and run it
again until it prints `REDACTION OK`. Also remove cluster, job, partition and account names it cannot know.
All returned files are text (`.txt`, `.log`, `.json`, `.md`); there are no binaries. Check that every
`.json` still loads after redaction:

```bash
for f in $(find <results checkout>/results -name '*.json'); do <PY> -c "import json,sys; json.load(open(sys.argv[1]))" $f || echo BAD $f; done
```

## What was run on B200

- In the Miles image (torch 2.14.1+cu130, Triton 3.8.0), from a clean detached worktree of a clone at the
  code commit, with `EXPECTED_CAP=10.0` (the only change from the commands above):
  - `run_image_1gpu.sbatch K0 K1 K2 K3 K4 K5 K6` in an exclusive 1-GPU job: all seven stages PASS;
  - `run_image_pinned.sbatch` in a 2-GPU allocation with `PIN=1`: all seven stages PASS on GPU 1
    (`cuda_visible_devices 1`, `visible_gpus 1`, the idle check on `nvidia-smi -i 1`).
  K1: 180 passed three times in each. K3: `informational_same_bits_as_b200 fwd 42 grad 42 of 42` against
  the reference taken before the ptxas fix, so the fix left every bundled-ptxas bit unchanged. K6: 1
  passed (bundled `cuda_13.3`, alternative `cuda_13.0`). `reference/b200-op-hashes.json` (unchanged),
  `reference/b200-bench.json` and `reference/b200-o3.json` come from the image.
- Before the fix, the K6 comparison on B200 found 6 of the 42 K3 rows different between the two ptxas
  builds (the message gate + RMSNorm forward at 333 and 4096 tokens, and multi-query AttnRes gradients).
- Outside the image (torch 2.13.0 + Triton 3.7.1, and torch 2.14.0 + Triton 3.8.0): the 180 tests, a
  reproduction of the five-source case and about 630 hard-data fuzz configurations, all bit-identical to the
  references; forward hashes are the same under both Triton versions. Backward bits are fixed for a given
  build (in-row `tl.sum`), not across Triton versions.
- `redact.sh` on a copy of dry-run outputs with planted leaks: it replaced the paths, host and user, and
  flagged an IP, a GPU UUID, a PCI bus id, an email and a `/data` path.

Not run anywhere: SM90. Everything in this folder is new to H100.
