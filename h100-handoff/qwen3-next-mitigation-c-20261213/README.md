# H100 handoff: Qwen3-Next mitigation comparison, forward-only (RFC #428 baseline C, 2026-12-14)

## Why

Baseline C compares the strict path with the stock stack's mitigations of the train-rollout logprob gap (TIS, IcePop, R3, FP16) in a multi-step GRPO run on B200 (PR #1059). A stock trainer GPU holds 118-130 GiB there, so that run cannot happen on an 80 GB H100. This round runs what fits: the **forward-only** half.

For each arm the engine samples 8 steps of 32 responses (8 questions x 4 samples) from the base checkpoint, and the trainer scores the same tokens (old logprob). The weights never change, so there is no optimizer, backward or weight sync. For each arm this gives the train-rollout gap on Hopper:
- **s0:** stock vLLM BF16 against stock VIME BF16.
- **s3_r3:** the same with routing replay, plus the no-replay pass on every step: the share of tokens whose top-10 expert set is identical, and the gap without replay.
- **s4_fp16:** FP16 engine and FP16 trainer.
- **strict:** the certified strict path. Its gap must be exactly zero (the run stops at the first step that is not).

TIS and IcePop only change the loss, so s1 and s2 would be s0 here; they are not run.

The stock providers pick different kernels on Hopper, so the B200 numbers may not hold. **Report the H100 numbers either way.**

**Not in this round:** training (the loop, the loss scale, gradient norms), reward curves, step time of the update, weight sync. They need the B200 run.

Rules 1-7 of `h100-handoff/flink-round-20261116/README.md` still apply:
- clean detached tree;
- `rl_engine._C.__file__` checked before every GPU run;
- an **exclusive** node;
- everything redacted before it goes back.

## Shape

**One node, 4 x H100, exclusive.** An H100 node has four GPUs, so the run does not put the engine and the trainer side by side. Each arm runs in two phases on the same GPUs 0-3:
1. **Record:** the engine alone (vLLM TP4; the strict engine for strict) generates the 8 steps and a CPU process stores every reply under `C/fo-<arm>/replays/`.
2. **Score:** the engine has exited; the trainer (4 ranks, GPUs 0-3, weights only) reads the replies back and computes the logprobs.

A trainer GPU peaks at about 43 GiB reserved (39.5 GiB for strict) on B200. A 2 x 4 pair is not needed; if you have one, run the arms of this script on one node and nothing else.

**Cap:** 10 h in total. `run.sh` starts no step that would end past `CAP_HOURS=9.5` (default).

**B200 durations** (this is one node's whole run; H100 is expected to be slower):

| Step | B200 duration |
|---|---|
| build | 1.5 min |
| chain to `l2` | 72 min |
| `fo-s0` | 14 min |
| `fo-s3_r3` | 13 min |
| `fo-s4_fp16` | 14 min |
| `fo-strict` | 50 min |
| total | about 2.7 h |

Rows that do not fit the cap are recorded as `SKIP … (cap)`. The arm order is `s0 s3_r3 s4_fp16 strict`.

## Code

The bundle `qwen3-next-mitigation-c-20261213.bundle` (SHA-256 below) holds one ref, `local/qwen3-next-mitigation` at `0ab0221992e18d09b15e8cf65637e4ef43cbd16d`. Its prerequisite is `08679a9f`, the head of PR #1059 on the fork (`feat/qwen3-next-mitigation`).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/qwen3-next-mitigation     # provides 08679a9f
git bundle verify <THIS_DIR>/qwen3-next-mitigation-c-20261213.bundle
git fetch <THIS_DIR>/qwen3-next-mitigation-c-20261213.bundle \
  'refs/heads/local/qwen3-next-mitigation:refs/heads/local/qwen3-next-mitigation'
git worktree add --detach <SRC> local/qwen3-next-mitigation                          # 0ab022199
cd <SRC> && git config core.fileMode false && git status --porcelain --untracked-files=no   # must be empty
```

The other files in this directory:

| File | SHA-256 | What it holds |
|---|---|---|
| `gsm8k-test-qa.jsonl` | `295893e42eca180d68a29cdfc296c435bb7d069ec3ce5d188f90298dc885da47` | the GSM8K test questions and answers (public) |
| `pool.json` | `cf4db279811a1ceaad97961f0cb6de1b7d1252f9d1083bdae4b10d508c173d24` | the 114 questions the base model solves sometimes but not always |
| `run.sh` | | the runner |

Pass the files as they are: the schedule, the seeds and the questions are the B200 ones, so the numbers compare directly.

## Environment

Use baseline A's environment unchanged:
- the training environment, with `flash-linear-attention==0.4.2` and `fla-core==0.4.2`;
- `CUDNN_HOME` and `LD_LIBRARY_PATH` at the base environment's nvidia directories;
- `ninja` on `PATH` (FlashInfer compiles its kernels at first use);
- a **short** `TMPDIR` (vLLM's IPC socket paths fail when it is long; the rollout socket lives there).

`run.sh` also sets `unset CUDA_DEVICE_MAX_CONNECTIONS PYTHONPATH MITIGATION_MEMORY_CAP_GIB` and `PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRITON_F32_DEFAULT=ieee`, and gives every step an empty vLLM compile cache of its own (`VLLM_CACHE_ROOT=<OUT>/vllm-cache/<step>`). The harness itself turns off vLLM's AOT compile and Inductor's static CUDA launcher for the stock engine and the trainers.

**Put `<OUT>` on node-local disk, with about 100 GB free.** Each chain run keeps its Triton caches under its run directory; shared-filesystem caches lost compiled kernels mid-run on B200.

Install nothing new.

## A-C. One command

```bash
cd <THIS_DIR>
SRC=<SRC> OUT=<OUT> CKPT=<CKPT> CUDA13=<CUDA13> PY=<PY> CAP_HOURS=9.5 bash run.sh > <OUT>/run.log 2>&1
```

`<CKPT>` is `Qwen/Qwen3-Next-80B-A3B-Instruct` at revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`, as in earlier rounds.

`run.sh` logs every step to `<OUT>/steps.txt` as `START`, `END <step> rc=<n>` or `SKIP`. Rerunning it resumes and skips finished steps, but the cap counts again from the rerun. A failed arm is moved aside as `C/fo-<arm>.attempt-<time>` when it is run again.

### A. Build

```bash
python setup.py build_ext --inplace                                       # <OUT>/A/build.log
python -c "import rl_engine._C as c; print(c.__file__)"                   # <OUT>/A/c-file.txt
```

**Gate:** `END build rc=0`:
- `c-file.txt` is under `<SRC>`;
- the tree is still clean.

`run.sh` stops if not.

### B. TP4 chain to `l2`

```bash
python tools/validation/models/qwen3_next/qwen3_next_run.py --stage all --until l2 --runs-root <OUT>/B/runs \
  --checkpoint <CKPT> --cuda-home <CUDA13> --python <PY>                  # <OUT>/B/chain.log
```

**Gate:** `END chain rc=0`:
- `preflight`, `layers` and `l2` pass;
- each run records `source_commit` `0ab02219…`.

`run.sh` stops if not. The harness runs from this `l2` run's own source copy.

### C. The arms

```bash
python <l2 run>/source/benchmarks/models/qwen3_next/qwen3_next_mitigation.py run --run <l2 run> \
  --out <OUT>/C/fo-<arm> --qa gsm8k-test-qa.jsonl --pool pool.json --arm <arm> --steps 8 --seed 0 \
  --forward-only [--require-zero-gap]                                     # <OUT>/C/fo-<arm>.log; --require-zero-gap for strict
```

`run.sh` runs it for `s0 s3_r3 s4_fp16 strict` and checks that the arm wrote 8 step files. If a step hangs, record which phase and rank, keep its log, and kill only that step's processes.

**Gates:**
- **Every arm:** `rc=0`; `C/fo-<arm>/report.json` has `trainer_exit` 0 and `steps_completed` 8; `C/fo-<arm>/replays/` holds 8 files; no out-of-memory error in `C/fo-<arm>/logs/`; no "CUDA driver error: file not found" in any log.
- **Memory:** in `report.json`, `steps[*].memory_gib` peaks (`peak_reserved`) stay under 80 GiB. Report the largest per arm.
- **strict:** `bitwise_equal_fraction` is 1.0 in every step (the run stops otherwise). Anything else is a finding: report it first, with its first differing step.
- **s3_r3:** every step has `r3_routing_agreement` and `r3_no_replay_gap`.

**What this round measures:** the H100 numbers themselves. B200 reference, same code and schedule (8 steps, about 143k tokens per stock arm; s0, s4_fp16 and strict at `4babb5c1`, s3_r3 at `0ab02219` — the later commit only fixes a cleanup in the R3 branch):

| Arm | B200 mean \|Δ logprob\| | B200 p99 \|Δ\| (median over steps) | B200 tokens bitwise equal |
|---|---:|---:|---:|
| s0 | 0.0184 | 0.246 | 34.5% |
| s3_r3 | 0.0092 | 0.134 | 38.3% |
| s4_fp16 | 0.0086 | 0.126 | 34.9% |
| strict | 0 | 0 | 100% |

B200 R3 routing (step-averaged): 74.7% of tokens have an identical top-10 expert set, 97.2% of shared experts agree; without replay the gap is 0.0177 (0.0092 with replay).

## Send back

Push to a new fork branch `handoff/h100-qwen3-next-mitigation-c-results-20261213`, under `results/<A..C>/`. Use `git add -f` for `*.log`.

Include:
- `steps.txt`, `run.log`, `A/c-file.txt`, `A/build.log`, `A/gpus.txt`, `A/pip.txt`, `B/chain.log`;
- the `B/runs/*` directories' `run.json` and `result.json`;
- per arm `C/fo-<arm>`:
  - `../fo-<arm>.log`, `report.json`, `steps/` and `tokens/`;
  - `logs/` (`rollout.log`, `record.log`, `trainer.log`);
- a `SUMMARY.md` with one row per step (rc, duration), the table above with an H100 column for each B200 column, the largest `peak_reserved` per arm, and the R3 routing numbers.

No `replays/` (pickles), no `trainer-ranks/`, no `*.pt`, `*.so`, no `rendezvous` files: they hold host names.

Keep failed attempts under `not-green-attempts/`, unedited. Redact host names, user names, paths, IPs, job ids and environment names before pushing. Do not open a PR or post comments.
