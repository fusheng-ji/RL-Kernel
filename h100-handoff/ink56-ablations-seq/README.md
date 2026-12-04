# H100 handoff: INK-43..53 ablations and INK-23 / INK-34 / INK-71 sequence checks on the strict Inkling 2 Mini model, 1 H100 (2026-12-04)

## Why

RFC #736 lists ablation rows (INK-43..53) and sequence rows (INK-23 recompute, INK-34 chunked prefill /
packing, INK-71 long context) for Inkling 2 Mini. Until now their probes only ran on reference functions and
single operators. This round runs them **on the real model**: the strict Inkling 2 Mini text model
(`rl_engine.models.inkling2.strict`, INK-56) with the released BF16 checkpoint.

- **Ablations.** Every probe of `overlay.PROBES` becomes a *mutation* of the model through its
  diagnostics-only hook. A probe changes one operator at one logical visit of the 48-visit forward. The
  driver records the attention, MoE and partial outputs of every visit and finds the first visit that
  changes (`overlay.compare_boundaries`). It then counts selected-logprob bit mismatches and their size.
- **INK-23.** The fixed recompute schedule (prelude 0-5 once, core 6-17 three times, coda 18-23 once). Every
  visit runs under non-reentrant activation checkpointing. The check: the recompute order is 47 → 0, the
  recomputed outputs equal the forward bit for bit, and the input gradient equals a plain backward bit for
  bit.
- **INK-34.** Chunked prefill (one chunk, 512, 128 and 37 tokens) plus 32 cached decode steps against
  `forward_full`. Also: four packed documents against each one alone, in both orders; unrelated-row
  invariance when one packed document changes; and batch-4 decode against single sequences.
- **INK-71.** One document of 4096 and one of 32768 tokens. Each runs as `forward_full`, then as chunked
  prefill plus decode steps, compared bit for bit, with time and peak memory. At 32768 tokens the INK-49 A1
  probe also drops log scaling on all 8 full-attention visits. This must change nothing below position
  8192 (tau is exactly 1 there) and must change rows from 8192 on.

Every result so far comes from B200 (SM100). This round runs the same code on one H100 (SM90). Every gate
compares the H100 with itself, or checks a property that does not depend on rounding: the status of each
probe, and the first visit a targeted fault changes. **Bits may differ from B200**; stage A7 lists them
for information only.

Code: commit `7e370d7145a0594053131d3a6b4f0f0d9fc94bbd`, tree `4c0f2f3f83a90ddb4e603cd814cbde8e989550f7`
(branch `claude/cool-borg-e0df86`; it sits on the strict-model commits up to `fcc060a9e`, which add the
mutation hook). Pure Triton + PyTorch: **no `setup.py` build is needed and `rl_engine._C` is not used**.
This folder only holds the runbook, its scripts and B200 reference outputs; it changes no code.

The B200 reference values below come from the Miles image (torch 2.14.1 / Triton 3.8.0). The first B200
runs under torch 2.13.0 / Triton 3.7.1 are kept as `reference/b200-*-triton371.json`. Under both toolchains,
every gate passes and every first-drift visit is the same. The mismatch counts and `max_abs` differ
slightly (see "What was run on B200").

| Stage | What | Hardware | Time on B200 (image, idle GPU) | Ask |
|---|---|---|---|---|
| **A0** | environment, toolchain, SM90, checkpoint identity, imports | 1 H100 | 38 s (hashing 50 GB) | 20 min |
| **A1** | tiny random-weight tests: driver (12) and sequence contracts (8) | 1 H100 | 33 s | 20 min |
| **A2** | all 30 ablation probe rows on the real weights | 1 H100 | 3.3 min | 1 h |
| **A3** | INK-23 recompute order and bitwise backward, 320 tokens | 1 H100 | 42 s | 20 min |
| **A4** | INK-34 chunked prefill, decode, packing, unrelated rows | 1 H100 | 4.5 min | 1 h |
| **A5** | INK-71 at 4096 tokens | 1 H100 | 39 s | 20 min |
| **A6** | INK-71 at 32768 tokens + log-scaling probe | 1 H100 | 5.0 min | 1 h |
| **A7** | H100 vs B200 (information only) | CPU | 1 s | 5 min |

All stages fit one single-GPU slot of **3 h**; the B200 image run took 16 min on an idle GPU. They need
nothing from the 2 x 4 queue. Memory on B200: the weights are 48 GiB. The peak was 64.8 GiB in A3 (backward
at 320 tokens), 64.1 GiB in A2 (INK-46 gradients) and 61.9 GiB in A6. One 80 GB H100 holds it, but **nothing
else may run on that GPU**. If a stage runs out of memory, that is a result: report it and do not change any
size.

## Rules (as in the earlier rounds)

- Detached worktree at the code commit. `git status --porcelain --untracked-files=no` must be empty before
  and after; `run_stage.sh` checks the commit, the tree and the status and stops (exit 2) otherwise.
  Change no file.
- **Install nothing.** No `pip install`, no `setup.py`. Use the Miles image as it is (below).
- One GPU visible to torch (or one card pinned with `CUDA_VISIBLE_DEVICES=<k>`), nothing else running on it.
- Report failures as they are. Change no test, bound, size or script to make a result pass. A failed or
  partial stage is copied unchanged to `not-green-attempts/`; rerun only with a new `TAG` (the script
  refuses to reuse an output folder).
- Push only the results branch. No PR, no comment.
- Redact everything sent back (see "Return"). `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

**Software is the Miles image's, unchanged: torch 2.14.1+cu130, Triton 3.8.0, Python 3.12.16.** This is the
image the end-to-end runs use: `miles-inkling2-mini.sqsh`, the same file as the miles handoff
`handoff/h100-miles-inkling2-20261126` and the other INK-56 runbooks. Reuse the imported file; do not import it
again. A0 fails on any other torch or Triton version. Do not `pip install` anything, inside or outside the
image. The code is used through `PYTHONPATH=<W>` only; there is no `setup.py` build. The container is started
with enroot/pyxis (`srun --container-image`). Triton cache and temp files go to `<WORK>`, so every run compiles
the kernels fresh for SM90. Nothing else is needed: no vLLM, SGLang or Miles runs, no downloads.

Weights: the released `Inkling-2-Mini` BF16 checkpoint at `<WORK>/models/Inkling-2-Mini-bf16` (the same copy
the strict-model and Miles rounds use). A0 hashes it against `reference/checkpoint-bf16.sha256`. If
`models/Inkling-2-Mini-bf16` is a symlink out of `<WORK>`, the job also mounts its target.

Placeholders:

- `<REPO>`: a **clone** of the fork, not a worktree. `<W>`'s `.git` points into the clone's git directory,
  and the job mounts that directory.
- `<W>`: a new detached worktree of `<REPO>`.
- `<WORK>`: a scratch directory that holds `images/miles-inkling2-mini.sqsh` and the weights. Outputs, the
  Triton cache and temp files go here too.
- `<THIS_DIR>`: this folder inside the handoff checkout.
- `<PART>` / `<ACCOUNT>`: your Slurm partition and account. The job name stays `exp`.
- `<TAG>`: a fresh name per attempt (`r1`, `r2`, ...).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git <handoff branch>
git worktree add --detach <W> 7e370d7145a0594053131d3a6b4f0f0d9fc94bbd
git -C <W> log -1 --format='%H %s'
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
```

## Run

```bash
mkdir -p <WORK>/jobs
sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/jobs/exp-%j.out \
  --export=ALL,WORK=<WORK>,W=<W>,THIS=<THIS_DIR>,TAG=<TAG> \
  <THIS_DIR>/scripts/run_image_1gpu.sbatch A0 A1 A2 A3 A4 A5 A6 A7
```

`run_image_1gpu.sbatch` asks for `--gres=gpu:1 --cpus-per-task=16 --mem=160G --time=03:00:00`. If your
cluster names GPUs differently, change only the resource lines, and report it. The job mounts `<WORK>`, `<W>`,
`<THIS_DIR>` and the clone's git directory into the image, then runs `scripts/run_stage.sh` with the image's
`python3`. `run_stage.sh` checks the code commit, the tree and the status, and stops (exit 2) if any differs.

**Inside a 1 x 4 or 2 x 4 step (one pinned card).** When single-GPU slots are short, run the stages
inside an image step that already holds 4 GPUs. Pin one card with `CUDA_VISIBLE_DEVICES=<k>`. **Do not use
`--overlap`**: a 1-GPU step taken that way can land on a card someone else is using, and pyxis sets
`NVIDIA_VISIBLE_DEVICES=all` anyway. In the step's shell (Miles image, the same mounts as
`run_image_1gpu.sbatch`):

```bash
unset WANDB_API_KEY HF_TOKEN; export HOME=/root
CUDA_VISIBLE_DEVICES=<k> W=<W> PY=python3 WORK=<WORK> TAG=<TAG> \
  bash <THIS_DIR>/scripts/run_stage.sh A0 A1 A2 A3 A4 A5 A6 A7
```

- Several copies may run in parallel on different cards, each with its own `<k>` and `TAG`. Put only **one
  per card**: the real weights take 52-65 GiB.
- With an sbatch allocation of more than one GPU, `run_image_1gpu.sbatch` does the same when you add
  `GPU=<k>` to `--export`.
- `run_stage.sh` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so CUDA index `<k>` is `nvidia-smi` index `<k>`.
  A0's single-GPU gate counts the GPUs torch sees after `CUDA_VISIBLE_DEVICES` is applied (it must be 1).
  The idle check and the `nvidia-smi` records (`gpu.txt`, every `gpu_before.txt`) look only at card `<k>`
  (`nvidia-smi -i <k>`). If `nvidia-smi` lists a single card, that card is used.

Each stage writes `<WORK>/ink56-abl-<TAG>/<stage>/` and one line `<stage> PASS|FAIL <seconds>` to
`<WORK>/ink56-abl-<TAG>/verdicts.txt`. The gate lines of each stage are in `<stage>/check.txt`. A FAIL does
not stop the later stages. You can also run the stages one at a time: same command with one stage name, and
the same `TAG` only for stages not yet run. A7 reads A2, A5 and A6 of the same `TAG`.

## Expected and pass gates

- **A0** PASS: `env.txt` shows `torch 2.14.1+cu130`, `triton 3.8.0`, `capability 9.0`, `visible_gpus 1`,
  `imports_ok`, `checkpoint_identical True`, `pinned_gpu_idle True` (our card: under 1 GiB used, no compute
  process) and the code commit and tree above.
- **A1** PASS: `20 passed` and no failure (`pytest.txt`). B200: 20 passed.
- **A2** PASS (`check.txt`): the reference forward with the recorder equals the unmutated strict forward
  bit for bit; cached prefill + decode equals `forward_full` (0 mismatches); all 15 `overlay.PROBES` rows are
  covered; the probe set and each probe's status (`measured` or `rejected`) equal B200's; the three
  `rejected` rows (`loop_pass_count`, `shared_weight_owner`, `tp_ep_cp_ownership`) are rejected; and every
  targeted fault whose first drift on B200 is its own target visit drifts first at that visit here too. The
  mismatch counts and magnitudes are **information** (compare with `reference/b200-probes.json` in A7).
  B200 summary (1773 tokens, 2 packed documents, 1771 scored rows):
  - 21 measured rows target one visit; 18 of them first drift at that visit. The other three are the KV
    alias, `no_log_scaling` and `reverse_tie_break` (below). Message-gate `bypass_mlp`, `no_attention_sink`
    and the router rows first drift at `visitNN.moe` of their visit: the recorder's attention boundary is
    the context before the sink / gate, so those faults first show downstream of attention;
  - the LM-head rows (`include_padding`, `omit_softcap`) change no visit, only the logprobs (734 and 1440
    rows, `max_abs` 23.9 and 54.7);
  - `loop_pass_order` (0, 2, 1): visit boundaries 18-41 change, the logprobs do not (0 mismatches). The
    passes share weights and each pass reads only the previous executed pass, so swapping passes 1 and 2
    relabels visits without changing the output. Only a per-visit trace can see it;
  - `no_log_scaling` and `reverse_tie_break`: 0 mismatches. tau is 1 below 8192 tokens (A6 covers it), and
    there are no exact router score ties;
  - window swaps (`local_visit_full_window`, `full_visit_local_window`): only the 1125-token first document
    changes, the only one longer than the 1023-token window (81 and 82 rows, second document 0);
  - `history_crosses_documents`: only the second document changes (452 rows, first document 0);
  - cache faults (INK-47): prefill 0 mismatches. In decode, 23 of 31 steps change for the KV alias and 22
    for the dropped conv-state update. A KV alias of visit 18 onto visit 6 first shows at visit 6 (it
    overwrote visit 6's KV); a dropped conv-state update first shows at visit 19;
  - INK-46 gradient order: per-visit `wq` gradients folded in FP32 differ from (0,1,2) in 20 (0,2,1) and
    25 (2,1,0) of 7,077,888 elements, max 7.5e-9. Autograd's own BF16 accumulation equals the (2,1,0) fold
    (reverse visit order).
- **A3** PASS: forward order equals the schedule, recompute order equals 47 → 0, 48 recomputed visits all
  equal the forward, logprob and input gradient of the checkpointed backward equal a plain backward, and two
  plain backward passes are equal (all under `torch.use_deterministic_algorithms`). B200: all as stated.
- **A4** PASS: every chunk size, packing in both orders and batch decode give 0 mismatches against
  `forward_full`; both unrelated-row invariance checks pass; the changed document does change. B200: all 0,
  1599 rows of the changed document change.
- **A5** PASS: `forward_full` is finite; cached vs full, prefill vs full and decode vs full are all 0
  mismatches. B200: 0 / 0 / 0, `forward_full` 7.8 s, peak 52.0 GiB.
- **A6** PASS: as A5 at 32768 tokens, plus `no_log_scaling_unchanged_below_n_floor` (0 rows below 8192
  change) and `no_log_scaling_changes_from_n_floor` (rows from 8192 change). B200: 0 / 0 / 0; `forward_full` 96.4 s, peak 61.9 GiB;
  prefill in 8 chunks of 4096 plus 4 decode steps 96.2 s (chunk time grows from 6.3 s to 20.3 s with the
  prefix), peak 58.0 GiB. Log-scaling probe: 0 rows below 8192 change, 8,964 of 24,575 rows from 8192 change,
  the first at position 8355, `max_abs` 8.41.
- **A7** information only: per-probe first drift, mismatches and `max_abs` against B200, and the long-context
  mean logprob, time and memory. Any value is acceptable; just report it.

If A0 fails because the card is not SM90, stop and report. If a stage hits a Triton compile error on SM90,
keep the whole log (it is the finding) and continue with the other stages.

## Return

Branch `handoff/h100-ink56-strict-results-20261204` on the fork (shared with the other INK-56 parts),
folders:

- `results/ink56-abl-A0/` ... `results/ink56-abl-A7/`: the green stage folders, copied from
  `<WORK>/ink56-abl-<TAG>/<stage>/`, plus `results/ink56-abl-verdicts.txt`;
- `results/ink56-abl-SUMMARY.md`: one line per stage (PASS/FAIL, seconds), the versions from `env.txt`, the
  A2 table (probe, status, first drift, mismatches, `max_abs`) and the A7 lines, the A5/A6 time and peak
  memory, and any deviation (environment versions, reruns and why);
- `not-green-attempts/ink56-abl-<stage>-<TAG>/`: every failed or partial attempt, unchanged except for
  redaction.

Return everything in the stage folders except `checkpoint-bf16.sha256` (A0 keeps only the diff). **Do not
return** the Triton cache or the temp folder (`<WORK>/triton-cache-*`, `<WORK>/tmp-*`).

Redaction before the commit: copy the stage folders into the results checkout, then run the helper on the
copy (never on the originals):

```bash
W=<W> PY=python3 WORK=<WORK> bash <THIS_DIR>/scripts/redact.sh <results checkout>/results
```

It replaces `<W>`, `<WORK>`, the environment prefix, `$HOME`, the host name (`node-a`) and the user name,
then scans for absolute `/home` `/data` paths, IP addresses, email, GPU UUIDs, PCI bus ids, UID/GID patterns
and scheduler words, and exits 1 with the hits if anything is left; fix those by hand and run it again until
it prints `REDACTION OK`. Also remove cluster, job, partition and account names it cannot know. All returned
files are text (`.txt`, `.log`, `.json`, `.md`). Check that every `.json` still loads after redaction:

```bash
for f in $(find <results checkout>/results -name '*.json'); do python3 -c "import json,sys; json.load(open(sys.argv[1]))" $f || echo BAD $f; done
```

## What was run on B200

- **Miles image (the reference values above).** `run_image_1gpu.sbatch A0 ... A7` exactly as in "Run", on
  an idle B200, from a clean detached worktree at the code commit. The only difference from the H100 command:
  `--export` adds `EXPECTED_CAP=10.0`. A0-A7 PASS; 54 gate lines in A2. The files in `reference/b200-*.json`
  (without `-triton371`) are this run's outputs.
  Two more image runs, each in its own job, gave the same bits as this one (timing and memory aside) for
  every probe row, the INK-46 folds, A3-A6 and the 32K log-scaling probe:
  - A2-A6 again on a 1-GPU allocation;
  - A0-A7 with `GPU=1` in a **2-GPU allocation**. `nvidia-smi` in the container listed both cards; torch saw
    one (`visible_gpus 1`); `gpu.txt`, the idle check and every `gpu_before.txt` used card 1 only. A0-A7 PASS.
- **RL-Kernel environment (torch 2.13.0 / Triton 3.7.1), earlier.** Each script once on an idle B200 from
  clean detached worktrees: probes, A3, A4 and A5 at `03c59cd4f`; A6 at `7e370d714` (the commit that adds
  `--log-scaling-probe`; the probe code is unchanged). These are `reference/b200-*-triton371.json`. Then
  `run_stage.sh A0 ... A7` end to end, before A0 checked the versions: A1-A7 PASS with the same bits as those
  first runs, in a separate process.
- **Between the two toolchains:** every gate passes under both. Every probe status and every first-drift visit
  is the same, and A3-A6 are 0 mismatches under both. The bits differ:
  - 21 of 28 probe rows have slightly different mismatch counts or `max_abs` (for example `bypass_attn` 1368
    vs 1370 rows, `max_abs` 5.30 vs 4.18);
  - the INK-46 FP32 folds differ in 20 / 25 elements instead of 31 / 26;
  - the long-context mean logprob is -0.71497 vs -0.71072 at 4096 tokens and -0.239526 vs -0.239400 at 32768;
  - the 32K log-scaling probe changes 8,964 vs 8,938 rows, the first at the same position (8355).

  The shared `det_gemm` FP32 tile and reductions compile differently under Triton 3.8.0; the ws1-kernels
  runbook shows the same thing. The 32K `forward_full` takes 96 s instead of 111 s.

Not run anywhere: SM90. Everything in this folder is new to H100.
