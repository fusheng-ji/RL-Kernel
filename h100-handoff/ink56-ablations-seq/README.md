# H100 handoff: INK-43..53 ablations and INK-23 / INK-34 / INK-71 sequence checks at the PR head, ARITH v1 / v2 / v3, 1 H100 per arm (2026-12-10)

## Why

The first H100 round of this runbook (results `a88beca67`, all green) ran the probes on the strict model of
`fcc060a9e`. That model had one arithmetic: the reference kernels (FP32 `det_gemm`). The draft PR now sits
on the strict-model PR, which adds a switch `RL_KERNEL_INKLING2_ARITH`:

- `v1`: the reference arithmetic of the first round;
- `v2` (default): WS1 Triton kernels (row-wise tensor-core GEMM, fused sink/gate attention, packed short
  conv, multi-query AttnRes);
- `v3`: v2 plus fused tree RMSNorm and the fused tensor-core LM head.

v2 and v3 fuse several v1 call sites. So the probe driver now picks, for each arm, the site that arm
executes, with the same fault (commit below). This round reruns every stage **once per arm** at that commit.

- **Ablations.** Every probe of `overlay.PROBES` becomes a *mutation* of the model through its
  diagnostics-only hook. A probe changes one operator at one logical visit of the 48-visit forward. The
  driver records the attention, MoE and partial outputs of every visit and finds the first visit that
  changes. It then counts selected-logprob bit mismatches and their size.
- **INK-23.** The fixed recompute schedule under non-reentrant activation checkpointing per visit. The
  recompute order must be 47 → 0, recomputed outputs must equal the forward bit for bit, and the input
  gradient must equal a plain backward bit for bit.
- **INK-34.** Chunked prefill (one chunk, 512, 128, 37 tokens) plus 32 decode steps against `forward_full`;
  four packed documents against each one alone, in both orders; unrelated-row invariance; batch-4 decode.
- **INK-71.** 4096 and 32768 tokens as `forward_full`, then as chunked prefill plus decode, bit for bit, with
  time and peak memory. At 32768 tokens the log-scaling probe drops tau on all 8 full-attention visits. It
  must change nothing below position 8192 and must change rows from 8192 on.

Every gate compares the H100 with itself, or checks a property that does not depend on rounding: each
probe's status and the first visit a targeted fault changes, against the B200 run of **the same arm**.
**Bits may differ from B200**; stage A7 lists them for information only.

Code: commit `38edd6b05be5fdf350371cb4fd2f78dc0cb7bfc1`, tree `b4a5dc5fbb44bae55d5b5ecd9115f8ab08a65ae3`
(fork branch `pr/ink56-ablations-seq`). Pure Triton + PyTorch: **no `setup.py` build is needed and
`rl_engine._C` is not used**. This folder only holds the runbook, its scripts and the B200 reference outputs
per arm (`reference/v1`, `reference/v2`, `reference/v3`); it changes no code.

| Stage | What | Time on B200, v1 / v2 / v3 (image, idle GPU) | Ask per arm |
|---|---|---|---|
| **A0** | environment, toolchain, SM90, arm, checkpoint identity, imports | 42 / 42 / 42 s (hashing 50 GB) | 20 min |
| **A1** | tiny random-weight tests: driver (18) and sequence contracts (8) | 103 / 161 / 220 s | 20 min |
| **A2** | all 28 ablation probe rows on the real weights | 221 / 193 / 281 s | 1 h |
| **A3** | INK-23 recompute order and bitwise backward, 320 tokens | 41 / 28 / 31 s | 20 min |
| **A4** | INK-34 chunked prefill, decode, packing, unrelated rows | 236 / 53 / 39 s | 1 h |
| **A5** | INK-71 at 4096 tokens | 38 / 19 / 17 s | 20 min |
| **A6** | INK-71 at 32768 tokens + log-scaling probe | 297 / 20 / 19 s | 1 h |
| **A7** | H100 vs B200 of the same arm (information only) | 0 s | 5 min |

One arm fits one single-GPU slot of **3 h** (on B200: 16 min for v1, 9-11 min for v2 / v3). The three arms
are independent: run them **in parallel on three cards**, or one after another on one card. They need
nothing from the 2 x 4 queue. Memory on B200: the weights are 48 GiB; the largest peak is 62.1 GiB (v1, A6).
One 80 GB H100 holds one arm, but **nothing else may run on that GPU**. If a stage runs out of memory, that
is a result: report it and do not change any size.

## Rules (as in the earlier rounds)

- Detached worktree at the code commit. `git status --porcelain --untracked-files=no` must be empty before
  and after; `run_stage.sh` checks the commit, the tree and the status and stops (exit 2) otherwise.
  Change no file.
- **Install nothing.** No `pip install`, no `setup.py`. Use the Miles image as it is (below).
- One GPU per arm visible to torch (or one card pinned with `CUDA_VISIBLE_DEVICES=<k>`), nothing else running
  on it.
- Report failures as they are. Change no test, bound, size or script to make a result pass. A failed or
  partial stage is copied unchanged to `not-green-attempts/`; rerun only with a new `TAG` (the script
  refuses to reuse an output folder).
- Push only the results branch. No PR, no comment.
- Redact everything sent back (see "Return"). `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

**Software is the Miles image's, unchanged: torch 2.14.1+cu130, Triton 3.8.0, Python 3.12.16**
(`miles-inkling2-mini.sqsh`, the same file as the first round and the other INK-56 runbooks; reuse the
imported file). A0 fails on any other torch or Triton version. The code is used through `PYTHONPATH=<W>`
only. The container is started with enroot/pyxis (`srun --container-image`). Triton cache and temp files go
to `<WORK>`, keyed by `TAG` and arm, so every run compiles the kernels fresh for SM90. No vLLM, SGLang or
Miles runs, no downloads.

Weights: the released `Inkling-2-Mini` BF16 checkpoint at `<WORK>/models/Inkling-2-Mini-bf16`. A0 hashes it
against `reference/checkpoint-bf16.sha256`. If it is a symlink out of `<WORK>`, the job also mounts its
target.

Placeholders:

- `<REPO>`: a **clone** of the fork, not a worktree (the job mounts the clone's git directory).
- `<W>`: a new detached worktree of `<REPO>` at the code commit. All three arms use the same `<W>`.
- `<WORK>`: a scratch directory with `images/miles-inkling2-mini.sqsh` and the weights; outputs go here too.
- `<THIS_DIR>`: this folder inside the handoff checkout.
- `<PART>` / `<ACCOUNT>`: your Slurm partition and account. The job name stays `exp`.
- `<TAG>`: a fresh name per attempt (`r1`, `r2`, ...).
- `<ARITH>`: `v1`, `v2` or `v3`.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git pr/ink56-ablations-seq <handoff branch>
git worktree add --detach <W> 38edd6b05be5fdf350371cb4fd2f78dc0cb7bfc1
git -C <W> log -1 --format='%H %s'
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
```

## Run

One job per arm (three single-GPU jobs; they may run at the same time):

```bash
mkdir -p <WORK>/jobs
for ARITH in v1 v2 v3; do
  sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/jobs/exp-%j.out \
    --export=ALL,WORK=<WORK>,W=<W>,THIS=<THIS_DIR>,TAG=<TAG>,ARITH=$ARITH \
    <THIS_DIR>/scripts/run_image_1gpu.sbatch A0 A1 A2 A3 A4 A5 A6 A7
done
```

`run_image_1gpu.sbatch` asks for `--gres=gpu:1 --cpus-per-task=16 --mem=160G --time=03:00:00`. If your
cluster names GPUs differently, change only the resource lines, and report it. The job mounts `<WORK>`, `<W>`,
`<THIS_DIR>` and the clone's git directory into the image, then runs `scripts/run_stage.sh` with the image's
`python3`. `run_stage.sh` refuses to start without `ARITH`, exports `RL_KERNEL_INKLING2_ARITH=$ARITH`,
checks the code commit, the tree and the status, and stops (exit 2) if any differs.

**Inside a 1 x 4 or 2 x 4 step (one pinned card per arm).** Pin one card per arm with
`CUDA_VISIBLE_DEVICES=<k>`. **Do not use `--overlap`**: a 1-GPU step taken that way can land on a card
someone else is using, and pyxis sets `NVIDIA_VISIBLE_DEVICES=all` anyway. In the step's shell (Miles image,
the same mounts as `run_image_1gpu.sbatch`), for example arms on cards 0, 1, 2:

```bash
unset WANDB_API_KEY HF_TOKEN; export HOME=/root
for i in 0 1 2; do ARITH=v$((i + 1))
  CUDA_VISIBLE_DEVICES=$i W=<W> PY=python3 WORK=<WORK> TAG=<TAG> ARITH=$ARITH \
    bash <THIS_DIR>/scripts/run_stage.sh A0 A1 A2 A3 A4 A5 A6 A7 > <WORK>/jobs/abl-<TAG>-$ARITH.log 2>&1 &
done; wait
```

- Only **one arm per card**: the real weights take 50-62 GiB.
- With an sbatch allocation of more than one GPU, `run_image_1gpu.sbatch` does the same when you add
  `GPU=<k>` to `--export`.
- `run_stage.sh` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so CUDA index `<k>` is `nvidia-smi` index `<k>`. A0's
  single-GPU gate counts the GPUs torch sees (it must be 1). The idle check and the `nvidia-smi` records
  look only at card `<k>`.

Each arm writes `<WORK>/ink56-abl-<TAG>-<ARITH>/<stage>/` and one line `<stage> PASS|FAIL <seconds>` to
`<WORK>/ink56-abl-<TAG>-<ARITH>/verdicts.txt`. The gate lines of each stage are in `<stage>/check.txt`. A
FAIL does not stop the later stages. You can also run the stages one at a time: same command with one stage
name, and the same `TAG` only for stages not yet run. A7 reads A2, A5 and A6 of the same `TAG` and arm.

## Expected and pass gates

Every stage of an arm compares with `reference/<ARITH>/`, the B200 run of that arm at the code commit.

- **A0** PASS: `env.txt` shows `torch 2.14.1+cu130`, `triton 3.8.0`, `capability 9.0`, `visible_gpus 1`,
  `arith <ARITH>`, `imports_ok`, `checkpoint_identical True`, `pinned_gpu_idle True` (under 1 GiB used, no
  compute process) and the code commit and tree above.
- **A1** PASS: `26 passed` and no failure (`pytest.txt`). One of them checks that every probe fault fires
  under the active arm (a fault on a site the arm never calls would be a silent no-op). B200: 26 passed in
  every arm.
- **A2** PASS (`check.txt`): `kernel_id_arith` (the report's kernel id names the arm); the reference forward
  with the recorder equals the unmutated forward bit for bit; cached prefill + decode equals `forward_full`;
  all 15 `overlay.PROBES` rows are covered; the probe set and each probe's status equal B200's; the three
  `rejected` rows are rejected; and every targeted fault whose first drift on B200 is its own target visit
  drifts first at that visit here too. Counts and magnitudes are information (A7). B200 (1773 tokens,
  2 packed documents, 1771 scored rows), the same picture in all three arms:
  - 21 measured rows target one visit; 18 of them first drift at that visit. The other three are the KV
    alias (first shows at visit 6, whose KV it overwrote), `no_log_scaling` and `reverse_tie_break`
    (0 mismatches: tau is 1 below 8192 tokens, and there are no exact router score ties);
  - message-gate rows change 1299-1391 rows (`max_abs` 2.6-6.8); `bypass_mlp` and the router rows first
    drift at `visit19.moe`. `no_attention_sink` first drifts at `visit19.moe` under v1 and at
    `visit19.attention` under v2 / v3: there the sink/gate epilogue runs inside the attention kernel, so it
    is part of the recorded attention boundary;
  - the LM-head rows change no visit, only the logprobs: `include_padding` 734 / 727 / 745 rows,
    `omit_softcap` 1440 / 1437 / 1441 (v1 / v2 / v3);
  - `loop_pass_order` (0, 2, 1): visit boundaries 18-41 change, the logprobs do not;
  - window swaps change only the 1125-token first document (81-84 rows); `history_crosses_documents` only the
    second (448-456 rows);
  - cache faults (INK-47): prefill 0 mismatches; 22-23 of 31 decode steps change;
  - INK-46 gradient order: per-visit `wq` gradients folded in FP32 differ from (0,1,2) in 20-37 of 7,077,888
    elements (v1 33 / 27, v2 22 / 24, v3 37 / 23 for (0,2,1) / (2,1,0)). Autograd's own BF16 accumulation
    equals the (2,1,0) fold in every arm.
- **A3** PASS: forward order equals the schedule, recompute order 47 → 0, 48 recomputed visits equal the
  forward, logprob and input gradient of the checkpointed backward equal a plain backward, two plain backward
  passes are equal (under `torch.use_deterministic_algorithms`). B200: all as stated, every arm.
- **A4** PASS: every chunk size, packing in both orders and batch decode give 0 mismatches against
  `forward_full`; both unrelated-row checks pass; the changed document changes (B200: 1599 rows, every arm).
- **A5** PASS: `forward_full` finite; cached, prefill and decode vs full all 0 mismatches. B200
  `forward_full` 7.6 / 2.5 / 1.9 s, peak 51.3 / 50.5 / 49.5 GiB (v1 / v2 / v3).
- **A6** PASS: as A5 at 32768 tokens, plus `no_log_scaling_unchanged_below_n_floor` (0 rows below 8192) and
  `no_log_scaling_changes_from_n_floor`. B200 `forward_full` 96.1 / 2.9 / 2.7 s, peak 62.1 / 56.2 / 56.1 GiB.
  Log-scaling probe: 0 rows below 8192 change; 8,964 / 8,927 / 8,910 of 24,575 rows from 8192 change, the
  first at position 8355 in every arm.
- **A7** information only: per-probe first drift, mismatches and `max_abs` against B200 of the same arm, and
  the long-context mean logprob, time and memory.

If A0 fails because the card is not SM90, stop and report. If a stage hits a Triton compile error on SM90,
keep the whole log (it is the finding) and continue with the other stages and arms.

## Return

Branch `handoff/h100-ink56-ablations-seq-head-results-20261210` on the fork, folders:

- `results/<ARITH>/ink56-abl-A0/` ... `results/<ARITH>/ink56-abl-A7/`: the green stage folders of each arm,
  copied from `<WORK>/ink56-abl-<TAG>-<ARITH>/<stage>/`, plus `results/<ARITH>/ink56-abl-verdicts.txt`;
- `results/ink56-abl-SUMMARY.md`: per arm, one line per stage (PASS/FAIL, seconds), the versions from
  `env.txt`, the A2 table (probe, status, first drift, mismatches, `max_abs`), the A7 lines, the A5 / A6 time
  and peak memory; and any deviation (environment versions, reruns and why);
- `not-green-attempts/<ARITH>/ink56-abl-<stage>-<TAG>/`: every failed or partial attempt, unchanged except
  for redaction.

Return everything in the stage folders except `checkpoint-bf16.sha256` (A0 keeps only the diff). **Do not
return** the Triton cache or the temp folders (`<WORK>/triton-cache-*`, `<WORK>/tmp-*`).

Redaction before the commit: copy the stage folders into the results checkout, then run the helper on the
copy (never on the originals):

```bash
W=<W> PY=python3 WORK=<WORK> bash <THIS_DIR>/scripts/redact.sh <results checkout>/results
```

It replaces `<W>`, `<WORK>`, the environment prefix, `$HOME`, the host name (`node-a`) and the user name, then
scans for absolute `/home` `/data` paths, IP addresses, email, GPU UUIDs, PCI bus ids, UID/GID patterns and
scheduler words, and exits 1 with the hits if anything is left; fix those by hand and rerun until it prints
`REDACTION OK`. Also remove cluster, job, partition and account names it cannot know. Check that every
`.json` still loads:

```bash
for f in $(find <results checkout>/results -name '*.json'); do python3 -c "import json,sys; json.load(open(sys.argv[1]))" $f || echo BAD $f; done
```

## What was run on B200

- **Reference runs (`reference/<ARITH>/`).** `run_image_1gpu.sbatch A0 ... A7` exactly as in "Run", one
  single-GPU job per arm in parallel, idle B200s, one clean detached worktree at the code commit; `--export`
  adds `EXPECTED_CAP=10.0`. All three arms A0-A7 PASS. The `reference/<ARITH>/b200-*.json` files are these
  runs' outputs.
- **Dry run of this folder.** The same three jobs again with a new `TAG`, gated against those references:
  all three arms A0-A7 PASS, and every probe row, the INK-46 folds, A3-A6 and the 32K log-scaling probe have
  the same bits as the reference runs (timing and memory aside).
- **v1 against the first round.** v1 at the code commit gives the same bits as the image run of the first
  round (strict `fcc060a9e`, which the first H100 round reproduced in status and first drift) in every probe
  row, A3-A6 and the 32K probe: the forward is unchanged. Only the kernel id string and the INK-46
  per-visit `wq` gradients differ (the linear backward changed), so their FP32 fold counts are 33 / 27
  instead of 20 / 25.

Not run anywhere: SM90 under v2 or v3. Everything in this folder is new to H100.
