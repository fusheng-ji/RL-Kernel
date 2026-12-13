# H100 handoff T25: H3-Image R/R arm with row batching, 100 steps on 1 x 4 H100 (2026-12-13)

## Why

RFC #738 (MiniMax-H3-Image). T23 measured the R/R arm on H100: every gate passed, but the step was 91.5 s against
the stock arm's 75.5 s (T22), and `update_actor` was 52.1 s against 23.5 s. T24 showed the base-GEMM backend is not
the cause (quack only 3.5 % faster than Triton). A B200 profile found the R/R actor launch-bound: on the TP4 grid
each pass carries one 512 x 512 sample, about 15.5k kernel launches and TP collectives per pass, and the ranks spend
much of the pass waiting for each other.

T25 is T23 with one change: the actor runs **the 4 samples of a prompt through its grid in one pass** (they share
one packed layout). On B200 this halves the step (52.3 to 27.1 s) and keeps every R/R gate. T25 measures it on H100.

What changes from T23 (everything else is the same: recipe, settings, prompts, reward shim, step count, summary):

- **verl-omni `eb0a0da`** (fork branch `rl-kernel/h3-image-rr`, one commit on T23's `1a22fec`): the engine option
  `row_batch` groups the micro-batches of a mini-batch by prompt layout and runs each SDE step of a group in one grid
  pass, up to `row_batch` requests; the R/R launcher sets it to 4. The engine's default stays 1.
- **RL-Kernel `b45cfe0b2`**: T23's pin with one more commit, `9c7323636` (fork branch `feat/h3-image-grid-batch`, on
  #1030's head `251c3f79c`): `ParallelImageTransformer.forward_batch`, `run_tp_block_rows(batch=...)` and their tests.
  Every block op but attention works per row; attention runs on (batch, rows, heads, dim), so the samples do not
  attend to each other.

What it does to bytes:

- **Forward:** each sample's velocity has the bytes of its own pass. The R/R gate is unchanged: the actor's replay
  must match the rollout's digests at every SDE step.
- **Training gradients:** a LoRA gradient now sums the group's rows in one reduction. It is deterministic, but its
  bytes differ from T23's (which summed per-sample gradients). The reward curve is reported, as before.

## Code

Three clean checkouts, outside any RL-Kernel tree, on a file system the node sees. Change no tracked file in any of
them. The RL-Kernel build adds untracked files only.

```bash
# verl: as T22 and T23
git init -q <VERL> && git -C <VERL> fetch --depth 1 https://github.com/verl-project/verl.git 2b4ed6826a39205838d0ca004bdd942334dbe4b6 && git -C <VERL> checkout -q FETCH_HEAD
# verl-omni: the R/R branch rl-kernel/h3-image-rr (fork) at eb0a0da
git init -q <VOMNI> && git -C <VOMNI> fetch --depth 1 https://github.com/fusheng-ji/verl-omni.git eb0a0da4766e5f6f8e17dc68cb5844e774a67776 && git -C <VOMNI> checkout -q FETCH_HEAD
# RL-Kernel: the merge of 9c7323636 (feat/h3-image-grid-batch) and #886's head e03148e13, both public. This recreates
# commit b45cfe0b2 exactly (same tree, parents, author, date and message), so nothing has to be pushed for it.
git init -q <RLK> && cd <RLK>
git fetch -q https://github.com/fusheng-ji/RL-Kernel.git 9c73236362b2e0ef9ba1689d0e08ef82b00e5f12
git fetch -q https://github.com/RL-Align/RL-Kernel.git e03148e13039d52b6ea16ab9a4c92f4e7a20ef50
git checkout -q 9c73236362b2e0ef9ba1689d0e08ef82b00e5f12
GIT_AUTHOR_NAME="Wenbo Ji" GIT_AUTHOR_EMAIL="36562829+fusheng-ji@users.noreply.github.com" GIT_AUTHOR_DATE="1797200000 +0000" \
GIT_COMMITTER_NAME="Wenbo Ji" GIT_COMMITTER_EMAIL="36562829+fusheng-ji@users.noreply.github.com" GIT_COMMITTER_DATE="1797200000 +0000" \
git merge -q --no-ff -m "Merge #886 head e03148e13 (training test fix) into the H3-Image R/R tree (on feat/h3-image-grid-batch 9c7323636)" \
  -m "Signed-off-by: Wenbo Ji <36562829+fusheng-ji@users.noreply.github.com>" e03148e13039d52b6ea16ab9a4c92f4e7a20ef50
cd -
git -C <VERL> rev-parse HEAD     # must be 2b4ed6826a39205838d0ca004bdd942334dbe4b6
git -C <VOMNI> rev-parse HEAD    # must be eb0a0da4766e5f6f8e17dc68cb5844e774a67776
git -C <RLK> rev-parse HEAD      # must be b45cfe0b265bd18b4d64cf8705e9e55ae0889563
```

T23's RL-Kernel checkout can be reused for the history: fetch `9c7323636` into it and run the merge in a new folder.
A T23 build cannot be reused: build again at this commit (`t25.sh` does it).

## Environment, inputs and allocation

As T23. Nothing new is installed: T13-b's venv and serving view, plus the CUDA 13.0 toolkit.

| `t25.sh` variable | What | From |
|---|---|---|
| `VO`, `IMGV`, `CUDA13` | as T23 | T13-b, T21 |
| `VERL`, `VOMNI`, `RLK` | the checkouts above | this task |
| `OUT` | `<OUT>/T25`, empty | this task |
| `THIS_DIR` | this folder; T22's folder `h3-image-t22-20261210/` (prompts, reward shim) and T23's folder `h3-image-t23-20261212/` (`summary.py`) must sit next to it | this task |

- **Node:** one node, 4 H100, **exclusive**; at least 500 GiB host memory available (check `free -g`, report it in
  `launch.txt`).
- **Memory:** on B200 under the H100 limits the run peaked at about 78,612 MiB per GPU (T23: 78,372) and used about
  363 GiB of host memory (as T23).
- **Time:** on B200 the 100 steps took 57 min of train-command wall time (T23: 1 h 40 min); the build and the
  batch tests add a few minutes. Ask for **6 h**, as T23: `TRAIN_TIMEOUT` stops the train command at 5 h.
- `T25_TMP` (default `/tmp`): the node-local temp folder; keep its path short. **Never set `PYTORCH_CUDA_ALLOC_CONF`.**

## Run

```bash
export VO=<VO> IMGV=<IMGV> CUDA13=<CUDA13> VERL=<VERL> VOMNI=<VOMNI> RLK=<RLK> OUT=<OUT>/T25 THIS_DIR=<this folder>
bash $THIS_DIR/t25.sh
```

`t25.sh` is `t23.sh` with the new commit pins and one added stage. Before training it runs RL-Kernel's batch tests
on the node (`tests/models/minimax_h3_image/test_h3_image_parallel_batch.py`, 24 tests, about 2 min on B200) and
records them in `batch-tests.txt` and `batch-tests.log`. The run goes on either way; if the venv has no pytest the
stage is skipped and `batch-tests.txt` says so. Everything else (checks, build, records, summary) is as T23.

**Stop rules, as T23:** if the run fails, stop; do not change any setting and do not retry. Report how far it got.

## What is a pass

As T23: `summary.json` `ok: true`, i.e. T22's four completion gates plus `rr_gate_pass_every_step` and
`rr_no_mismatch`. Additionally reported: `batch-tests.txt` (expected `24 passed`).

## What to commit

Under `results/T25/` on `handoff/h100-h3-image-results-20261123`, everything in `<OUT>/T25` (as T23, plus
`batch-tests.txt` and `batch-tests.log`), a `launch.txt` and a `SUMMARY.md` line. Redact as usual (paths, node names,
job ids, IPs including the ANSI and URL-encoded forms); keep every JSON parseable.

## Reference (B200)

`reference/b200/` holds two runs, both under the H100 memory limits of T23's references (93 GiB free per GPU, the
rollout's share scaled to the recipe's 0.5 of an H100 card), at the three pinned commits:

- **`steps4/`:** the B200 dry run of this `t25.sh` with `STEPS=4`: `batch-tests.txt` 24 passed; `ok: true`, all six
  gates; `rr_gate_pass` on 4 of 4 steps (256 rollout and 128 training-pass replays, 0 mismatches); log-prob gap 0;
  steps 2-4 median 28.4 s (`update_actor` 8.3 s), step 1 142 s; the build was skipped (already built for B200).
- **`steps100/`:** the B200 100-step run (T23's script with the two new pins; `t25.sh` adds only the batch-test
  stage, which passed 24 of 24 before it on the same node). `ok: true`, all six gates; `rr_gate_pass` on 100 of 100
  steps, 6,400 rollout replays and 3,200 training-pass replays compared, 0 mismatches; log-prob gap 0 at every step.

R/R before (T23's `reference/b200/steps100/`) and with row batching (`reference/b200/steps100/`), 100 steps each on
1 x 4 B200:

| metric | R/R (T23) | R/R, row_batch 4 (T25) |
|---|---|---|
| median step s (steps 2-100) | 52.3 | 27.1 |
| median `gen` s | 10.6 | 10.1 |
| median `old_log_prob` s | 5.7 | 2.1 |
| median `update_actor` s | 29.1 | 8.3 |
| median `update_weights` (LoRA sync) s | 6.4 | 6.2 |
| step 1 s | 176.3 | 146.0 |
| total step time s | 5,345 | 2,828 |
| log-prob gap per step | 0 at every step | 0 at every step |
| reward mean, 20-step blocks | -0.210, -0.133, -0.056, -0.025, -0.022 | -0.214, -0.135, -0.054, -0.023, -0.022 |
| reward mean, step 1 | -0.2113 | -0.2113 |
| peak GPU of the run (per GPU, without the ballast) | 78,372 MiB | 78,612 MiB |

For H100, T22 (stock) and T23 (R/R) measured: step 75.5 and 91.5 s, `update_actor` 23.5 and 52.1 s.
