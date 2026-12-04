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

| Stage | What | Hardware | Time on B200 (idle / shared GPU) | Ask |
|---|---|---|---|---|
| **A0** | environment, SM90, checkpoint identity, imports | 1 H100 | 1-3 min (hashing 50 GB) | 20 min |
| **A1** | tiny random-weight tests: driver (12) and sequence contracts (8) | 1 H100 | 1 min | 20 min |
| **A2** | all 30 ablation probe rows on the real weights | 1 H100 | 7 min / 5 min | 1 h |
| **A3** | INK-23 recompute order and bitwise backward, 320 tokens | 1 H100 | 1 min / 1 min | 20 min |
| **A4** | INK-34 chunked prefill, decode, packing, unrelated rows | 1 H100 | 8 min / 20 min | 1 h |
| **A5** | INK-71 at 4096 tokens | 1 H100 | 1 min / 5 min | 20 min |
| **A6** | INK-71 at 32768 tokens + log-scaling probe | 1 H100 | 6 min / 12 min | 1 h |
| **A7** | H100 vs B200 (information only) | CPU | 1 s | 5 min |

All stages fit one single-GPU slot of **3 h** (the B200 dry run took 44 min on a GPU shared with another job). They need nothing from the 2 x 4 queue. Memory on
B200: weights are 48 GiB. The peak was 64.8 GiB in A2 and A3 (backward at 320 tokens) and 61.9 GiB in
A6. One 80 GB H100 holds it, but **nothing else may run on that GPU**. If a stage runs out of memory, that is
a result: report it and do not change any size.

## Rules (as in the earlier rounds)

- Detached worktree at the code commit. `git status --porcelain --untracked-files=no` must be empty before
  and after; `run_stage.sh` checks the commit, the tree and the status and stops (exit 2) otherwise.
  Change no file.
- **Install nothing.** No `pip install`, no `setup.py`. Use an existing environment (below).
- One GPU visible, nothing else running on it.
- Report failures as they are. Change no test, bound, size or script to make a result pass. A failed or
  partial stage is copied unchanged to `not-green-attempts/`; rerun only with a new `TAG` (the script
  refuses to reuse an output folder).
- Push only the results branch. No PR, no comment.
- Redact everything sent back (see "Return"). `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

`<PY>` = the python of an existing environment. B200 used **torch 2.13.0+cu130, Triton 3.7.1,
Python 3.12.14**. Use the same versions if such an environment exists on the H100 side; otherwise use what
is there and **report the versions as a deviation** in `SUMMARY.md` (A0 records them). Also needed:
`safetensors` (weights). No vLLM, SGLang, Miles or downloads.

Weights: the released `Inkling-2-Mini` BF16 checkpoint at `<WORK>/models/Inkling-2-Mini-bf16` (the same copy
the strict-model and Miles rounds use). A0 hashes it against `reference/checkpoint-bf16.sha256`.

Placeholders: `<REPO>` a clone of the fork, `<W>` a new detached worktree, `<WORK>` a scratch directory
(weights, outputs, Triton cache, temp files), `<THIS_DIR>` this folder inside the handoff checkout, `<TAG>` a
fresh name per attempt (`r1`, `r2`, ...).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git <handoff branch>
git worktree add --detach <W> 7e370d7145a0594053131d3a6b4f0f0d9fc94bbd
git -C <W> log -1 --format='%H %s'
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
```

## Run

```bash
export CUDA_VISIBLE_DEVICES=<one H100>
W=<W> PY=<PY> WORK=<WORK> TAG=<TAG> bash <THIS_DIR>/scripts/run_stage.sh A0 A1 A2 A3 A4 A5 A6 A7
```

Each stage writes `<WORK>/ink56-abl-<TAG>/<stage>/` and one line `<stage> PASS|FAIL <seconds>` to
`<WORK>/ink56-abl-<TAG>/verdicts.txt`. The gate lines of each stage are in `<stage>/check.txt`. A FAIL does
not stop the later stages. Stages can also be run one at a time (same command with one stage name, same
`TAG` only for stages not yet run; A7 reads A2, A5 and A6 of the same `TAG`).

## Expected and pass gates

- **A0** PASS: `env.txt` shows `capability 9.0`, `visible_gpus 1`, `imports_ok`, `checkpoint_identical True`
  and the code commit and tree above.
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
  - the LM-head rows (`include_padding`, `omit_softcap`) change no visit, only the logprobs (731 and 1434
    rows, `max_abs` 23.4 and 55.4);
  - `loop_pass_order` (0, 2, 1): visit boundaries 18-41 change, the logprobs do not (0 mismatches). The
    passes share weights and each pass reads only the previous executed pass, so swapping passes 1 and 2
    relabels visits without changing the output. Only a per-visit trace can see it;
  - `no_log_scaling` and `reverse_tie_break`: 0 mismatches. tau is 1 below 8192 tokens (A6 covers it), and
    there are no exact router score ties;
  - window swaps (`local_visit_full_window`, `full_visit_local_window`): only rows past position 1024 of
    the 1125-token document change (78 and 83 rows);
  - `history_crosses_documents`: only the second document changes (450 rows, first document 0);
  - cache faults (INK-47): prefill 0 mismatches, decode 23 of 31 steps change; a KV alias of visit 18 onto
    visit 6 first shows at visit 6 (it overwrote visit 6's KV), a dropped conv-state update at visit 19;
  - INK-46 gradient order: per-visit `wq` gradients folded in FP32 differ in 31 (0,2,1) and 26 (2,1,0) of
    7,077,888 elements from (0,1,2), max 1.5e-8; autograd's own BF16 accumulation equals the (2,1,0) fold
    (reverse visit order).
- **A3** PASS: forward order equals the schedule, recompute order equals 47 → 0, 48 recomputed visits all
  equal the forward, logprob and input gradient of the checkpointed backward equal a plain backward, and two
  plain backward passes are equal (all under `torch.use_deterministic_algorithms`). B200: all as stated.
- **A4** PASS: every chunk size, packing in both orders and batch decode give 0 mismatches against
  `forward_full`; both unrelated-row invariance checks pass; the changed document does change. B200: all 0,
  1599 rows of the changed document change.
- **A5** PASS: `forward_full` is finite; cached vs full, prefill vs full and decode vs full are all 0
  mismatches. B200: 0 / 0 / 0, `forward_full` 7.9 s, peak 52.0 GiB.
- **A6** PASS: as A5 at 32768 tokens, plus `no_log_scaling_unchanged_below_n_floor` (0 rows below 8192
  change) and `no_log_scaling_changes_from_n_floor` (rows from 8192 change). B200: 0 / 0 / 0; `forward_full` 111 s, peak 61.9 GiB;
  prefill in 8 chunks of 4096 plus 4 decode steps 92.7 s (chunk time grows from 4.9 s to 21.6 s with the
  prefix), peak 58.0 GiB. Log-scaling probe: 0 rows below 8192 change, 8,938 of 24,575 rows from 8192 change,
  the first at position 8355, `max_abs` 5.13.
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
W=<W> PY=<PY> WORK=<WORK> bash <THIS_DIR>/scripts/redact.sh <results checkout>/results
```

It replaces `<W>`, `<WORK>`, the environment prefix, `$HOME`, the host name (`node-a`) and the user name,
then scans for absolute `/home` `/data` paths, IP addresses, email, GPU UUIDs, PCI bus ids, UID/GID patterns
and scheduler words, and exits 1 with the hits if anything is left; fix those by hand and run it again until
it prints `REDACTION OK`. Also remove cluster, job, partition and account names it cannot know. All returned
files are text (`.txt`, `.log`, `.json`, `.md`). Check that every `.json` still loads after redaction:

```bash
for f in $(find <results checkout>/results -name '*.json'); do <PY> -c "import json,sys; json.load(open(sys.argv[1]))" $f || echo BAD $f; done
```

## What was run on B200

- Each script once on an idle B200 from clean detached worktrees: probes, A3, A4 and A5 at `03c59cd4f`;
  A6 at `7e370d714` (the commit that adds `--log-scaling-probe`; the probe code is unchanged). These are
  the files in `reference/`.
- `run_stage.sh A0 ... A7` end to end from a clean detached worktree at the code commit, on a B200 that
  another job was also using (hence the longer times). A1-A7 PASS; A0 FAIL as designed (B200 is capability
  10.0, the gate asks for 9.0). Every probe row, the A3-A6 results, the INK-46 gradient folds and the 32K
  log-scaling probe had **the same bits as the first B200 runs**, in a separate process.
- `check.py` on the dry-run folders: the gates above, 54 gate lines in A2.

Not run anywhere: SM90. Everything in this folder is new to H100.
