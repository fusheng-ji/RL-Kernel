# H100 handoff: PR #548 step 6 in report-only mode (2026-12-15)

PR #548 (issue #44), review item 4: the Qwen3-8B fixed-rollout qualification. Rounds 1 and 2
(2026-11-19 to 11-22, results branch `handoff/h100-pr548-item4-results-20261119`) froze the
reference, passed the memory probe, and ran step 6 (candidate) until its first failure: the
Megatron FP32 actor passed at TP2 and failed one tensor of 1604 at TP4. **This round runs all of
step 6 at the PR head `c54fe2fb`**, on the same frozen reference.

**Shape: 1 node x 4 H100 (SM90), about 15 h expected, 24 h hard cap for the whole task.**

## Read first: what report-only changes

The PR body says the candidate stage reruns on H100 only after the reviewer accepts the
explained-update rule (`40221464`, proposed on 2026-11-22). The reviewer has not answered.
On 2026-12-15 the PR author decided to run step 6 now in **report-only mode** instead of
waiting. This departs from what the PR body promised the reviewer, and the results must say
so at the top of their `SUMMARY.md`:

- **Every pass/fail is decided by the frozen bounds alone** (`max_abs` of each tensor against
  its bound in the frozen `*-bounds.json`). Nothing frozen is changed: not `acceptance.json`,
  not a bounds file, not the reference.
- **The explained-update rule is only an extra column.** `compare_fixed` at `c54fe2fb` applies
  the rule to its own exit code and `status`; `summarize_report_only.py` ignores both for the
  verdict and lists, per tensor over its bound, whether the rule explains it.
- **No stop at the first failure.** Every run and comparison of the matrix runs; each records
  its exit code. `qualify_candidate.sbatch` would stop at the first failing comparison.
- The commands are otherwise those of `tools/validation/models/qwen3_ppo/qualify_candidate.sbatch`
  at `c54fe2fb`, in the same order and with the same arguments, with one exception: the
  tiny-GPT regression runs without `--actor-tp 2`. `check_tp_ppo_rollout` at `c54fe2fb` has no
  such flag (actor TP is fixed at 2, critic TP comes from `--critic-tp`), so the sbatch line
  exits 2 with "unrecognized arguments" before any GPU work. This is a bug in the PR's sbatch,
  to be fixed in the PR separately; the first H100 step-3 run hit it. Its first command,
  `verify_reference` over every reference file, is step 1 here, so that a missing or changed
  reference stops the task before any GPU work.
- The PR body is not changed by this round; that is a separate step for the PR author.

## What to check out

- Fork `https://github.com/fusheng-ji/RL-Kernel`, branch
  `handoff/h100-pr548-step6-report-only-20261215`. It is the PR head **`c54fe2fb`** plus one
  commit that adds only this directory.
- Run code: a detached worktree at `c54fe2fb`, never edited:
  `git worktree add --detach <src> c54fe2fb`. (`<src>` may be a new worktree next to the
  round-2 one; the round-2 worktree at `19b62661` stays as it is.)
- Handoff scripts: from a checkout of this branch (`<handoff>` below is this directory in it).

`c54fe2fb` = round-2 code `19b62661` + the review-line fixes and the merge of `main`
(2026-12-10). It changes `csrc`, so `_C` must be built again (step 2). Run config and optimizer
settings are identical to the frozen reference's reports (checked, see below), and the
tensor inventory code is unchanged.

## What was checked before (B200, not evidence)

- `c54fe2fb` on 4 x B200 (2026-12-10): NCCL bitwise 3 passed, TP scalar 8 passed, CUDA suite
  208 passed / 1 skipped, CPU suite 200 passed / 9 skipped, identical to the previous PR head;
  the Qwen3-8B probe (Megatron FP32 actor TP2) completed with 66.06 GiB per rank (H100 round 2:
  66.1 GiB).
- The `config` and `optimizer` that `check_qwen3_fixed` writes at `c54fe2fb` equal those in the
  frozen reference's `actor-fp32-0` and `critic-fp32-0` reports, so `compare_fixed`'s
  same-input check will accept the candidates.
- `summarize_report_only.py` on the round-2 H100 comparisons (from the results branch):
  Megatron FP32 actor TP2 PASS (worst 0.82 of its bound), TP4 FAIL (1 tensor, 2.29), the same
  numbers as round 2.
- `selftest/selftest.sh` (fake trainer, no GPU, about a minute): 18 checks of the runner and
  the summary: no stop after a failed run or comparison, failing rows keep their tensors,
  resume reruns only removed steps, an explained update still fails, per-step cap, total cap,
  disk guard. Restoring stop-at-first-failure makes 9 of them fail.
- Host memory of every candidate run shape (13 runs, `--probe`) on B200: all 13 within the cap.
  Peak summed resident memory of the user's processes, sampled every 2 s: 126 GiB (DeepSpeed
  FP32 critic TP4), 74-104 GiB for the other 10 sampled shapes; the scheduler's per-job maximum, which
  also covers the 2 Megatron FP32 actor shapes the sampler missed, was 103 GiB. Summed RSS
  counts shared pages more than once, so it overstates use.

## Hardware, environment, limits

- 4 x H100 on one node, nothing else on it. Same three environments as rounds 1-2 (trainer,
  framework overlay, vLLM), the same `libcudart.so.12` directory on `LD_LIBRARY_PATH` for vLLM,
  the same Qwen3-8B checkpoint directory. No new packages are needed for `c54fe2fb`.
- For every step: `export PYTHONNOUSERSITE=1`, a short `TMPDIR` (`export TMPDIR=/tmp/q548-$$;
  mkdir -p $TMPDIR`), `ninja` on `PATH`.
- Host memory per step: at most 256 GB. The B200 probes above peaked at 126 GiB (about half the
  cap). Probes run the same training but write no tensors; a candidate run also saves its
  evidence tensors one at a time from rank 0 (each a few GB at most), so expect a few GB more.
  If a step is killed for host memory, that is an infrastructure failure: rerun it once as
  described below, with nothing else on the node.
- Disk: the result directory on the same scratch as the reference, **at least 400 GB free,
  1 TB recommended**. Each candidate run writes 121-131 GB of tensors. With the default
  `PRUNE_PASSING=1` the runner deletes a row's tensors (`*.pt` only) once every comparison of
  that row is within its frozen bounds; rows with any tensor over its bound keep theirs for a
  later diagnosis. Before each training run it checks for 150 GB free and otherwise stops
  (`STOPPED` = `disk`).
- Do not delete or move anything in the reference directory or in the round-2 directories.

## Time

| Step | Expected | Cap |
|---|---:|---:|
| 1 reference check (sha256 of about 1.4 TB) | 55 min (round 2: 52 min) | 2 h |
| 2 build + smoke + self-test | 15 min | 50 min |
| 3 step 6, report-only (13 runs, 13 comparisons, 5 TP comparisons, 2 tiny-GPT) | 13-14 h | 20 h (`CAP_TOTAL`) |
| - one training run | 9-22 min (round 2: 1209-1322 s) | 60 min (`CAP_RUN`) |
| - one comparison | about 30 min (round 2) | 2 h (`CAP_COMPARE`) |
| - one tiny-GPT regression | under 15 min | 45 min (`CAP_TINY`) |
| 4 summary, redaction, commit | 30 min | 1 h |
| **Total** | **about 15 h** | **24 h** |

**Start no later than 24 h before the allocation ends.** A step that reaches its cap is
recorded with rc 124 and counts as a result (`RUN_CAPPED`), not as an infrastructure failure.
When the 20 h cap of step 3 is reached the runner stops before the next step
(`STOPPED` = `total-cap`); hand back what exists.

## Steps (stop rules in bold)

1. **Reference present and unchanged (CPU).** `<ref>` is the round-1 reference run directory
   (the one round 2 used as `<reference run dir>`).
   - `sha256sum <ref>/acceptance.json` must print
     `6b4d4fd9ae87d81f4546960d8036f031fae41db5139c4b663814fd720f0d4717` (the value every
     round-2 candidate report recorded).
   - Then, from `<src>` with `PYTHONPATH=<src>`, with a 2 h cap:
     `timeout 7200 <trainer-python> -c 'from pathlib import Path; import sys; from tools.validation.models.qwen3_ppo.fixed_contract import verify_reference; verify_reference(Path(sys.argv[1]), Path(sys.argv[2])); print("reference ok")' <ref> <ref>/acceptance.json`
     It hashes every file `acceptance.json` lists, tensors included, and must print
     `reference ok`.
   - **If the directory is missing, the sha256 differs, or `verify_reference` raises or hits
     the cap: stop the whole task and hand back** with the output, `ls -la <ref>` and
     `df -h <ref>`. Never re-freeze, regenerate or copy in a reference.
   - Commit the step-1 output to the results branch and push it before step 3.

2. **Build and smoke at `c54fe2fb` (50 min cap in total).** In `<src>`:
   - `TORCH_CUDA_ARCH_LIST=9.0 <trainer-python> setup.py build_ext --inplace`, then
     `<trainer-python> -c "import rl_engine._C as c; print(c.__file__)"` must print a path
     inside `<src>` (save as `c-file.txt`). `git status --porcelain` must be empty.
   - With `PYTHONPATH=<src>:<overlay>`:
     `RUN_TP_CUDA=1 <trainer-python> -m pytest -rs -p no:cacheprovider tests/integrations/common/test_tp_bitwise.py -k nccl`
     (3 passed on B200) and
     `<trainer-python> -m pytest -rs -p no:cacheprovider tests/validation/models/ tests/integrations/engines/train/test_qwen3_ppo_checkpoint.py`.
   - `bash <handoff>/selftest/selftest.sh` must end with `PASS`.
     It works in a temp directory and sets `MIN_FREE_GB=1` for its own runs, so a small
     `/tmp` is fine. Do not export `MIN_FREE_GB` for step 3: the real run keeps 150.
   - **Any failure: stop and hand back.**

3. **Step 6, report-only (one call, 20 h cap inside).**
   `bash <handoff>/run_step6_report_only.sh <src> <trainer-python> <vllm-python> <overlay> <checkpoint> <ref> <results>/candidate-report-only`
   - It records the commit, `nvidia-smi -q`, the dependencies and the sha256 of
     `acceptance.json`, then runs the matrix of `fixed_matrix.sh`: Megatron, then DeepSpeed;
     FP32 then BF16; actor then critic; each at its TP sizes (five rows at TP2 and TP4, three
     at TP4 only), each run compared against the frozen bounds, each two-size row compared
     TP2 vs TP4, then the tiny-GPT regression per engine.
   - Per step it writes `<name>.log`, `<name>.rc`, `<name>.seconds` and `steps.txt`; at the end
     `summary.md`, `summary.tsv`, `summary.json` and `DONE`.
   - **A failed run, a comparison over a bound or a capped step is a result: do not rerun it.**
     The runner continues by itself.
   - Watch it from another shell: `tail -f <results>/candidate-report-only/steps.txt`.

4. **Hand back.** See "Returning results".

## Tiny-GPT rerun after the 2026-12-16 step-3 run (handoff bug, not a result)

The first step-3 run used the runner of `b912aab8` or `92a8e681` (the same file). It passed
`--actor-tp 2` to `check_tp_ppo_rollout`, which `c54fe2fb` does not define. Both tiny-GPT steps
exited 2 in about 12 s, before any GPU work, so they are not results. This handoff commit drops
that flag. The 13 runs, 13 comparisons and 5 TP comparisons of that run stand as they are and
are not rerun.

To rerun only the two tiny-GPT steps:

1. Check out this handoff commit. Keep `<src>` at `c54fe2fb` and clean; `_C` needs no rebuild.
2. In `<results>/candidate-report-only/`, move these into `not-green/` (create it if needed):
   - for each of `megatron-tiny` and `deepspeed-tiny`: `<name>`, `<name>.log`, `<name>.rc` and
     `<name>.seconds`, into `not-green/<name>-attempt1/`;
   - `summary.md`, `summary.tsv`, `summary.json`, `summarize.log`, `status-after.txt` and
     `DONE`, into `not-green/summary-attempt1/`.
3. Run `bash <handoff>/selftest/selftest.sh` (must print `PASS`). Then run the same step-3
   command with the same `<results>/candidate-report-only`. It logs `skip` for every finished
   step, runs the two tiny-GPT steps (under 15 min each, 45 min cap), and writes a new
   summary and `DONE`.
4. In `SUMMARY.md`, say that the first tiny-GPT attempts failed on the handoff's argument bug
   (quote the `unrecognized arguments: --actor-tp 2` line from `not-green/`). Name the
   handoff commit that ran the rerun. Then hand back as in "Returning results".

## Bounded rerun (infrastructure failures only)

- An **infrastructure failure** is one outside the code under test, shown by the log or the
  system: a GPU or node fault (Xid, ECC, a GPU gone from `nvidia-smi`), a rendezvous or NCCL
  initialization failure before the first training step (port in use, store timeout), a file
  system I/O error, or the process killed from outside (preemption, the site's host-memory
  limit, the allocation ending).
- **Not infrastructure** (never rerun): CUDA out of memory, a Python exception in the code
  under test, a comparison over a bound, a `ValueError` from `compare_fixed` or
  `check_qwen3_fixed` (contract checks), a step that reached its cap.
- **At most one rerun of each affected step, and the runner is restarted at most once:**
  1. stop the runner if it is still running;
  2. move the step's outputs into `<results>/candidate-report-only/not-green/<name>-attempt1/`:
     `<name>`, `<name>.log`, `<name>.rc`, `<name>.seconds` (for a comparison:
     `<run>/comparison.json`, `<name>.compare.log`, `.compare.rc`, `.compare.seconds`);
  3. start the same `run_step6_report_only.sh` command again: it skips every step that has a
     `.rc` file and runs the rest (the 20 h cap counts from the restart, so check the time
     left in the allocation first).
- Note each rerun in `SUMMARY.md` with the evidence that it was infrastructure. If the same
  step fails again, keep it as a result.

## Returning results

- A new branch `handoff/h100-pr548-step6-report-only-results-20261215`, created from this
  branch's tip, directory `results/`. Push only that branch: not the PR branch, not
  `pr_assets`, no PR, no comment.
- Commit 1 (after step 1): `results/step1/` with the sha256 line and the `verify_reference`
  output.
- Commit 2 (at the end): `results/step2/` (build log, `c-file.txt`, pytest and self-test
  output) and `results/candidate-report-only/` with every `.json` (`report.json`,
  `rank*.json`, `comparison.json`, `*-tp-comparison.json`, `summary.json`), `summary.md`,
  `summary.tsv`, `steps.txt`, every `*.log` (`git add -f`), `*.rc`, `*.seconds`,
  `commit.txt`, `acceptance-sha256.txt`, `device.txt`, `dependencies.txt`,
  `framework-dependencies.json`, `status-after.txt` and `not-green/` if any. **No `*.pt`.**
- `results/SUMMARY.md` starts with the report-only statement: "Report-only run (PR author's
  decision, 2026-12-15): verdicts on the frozen bounds only; the explained-update rule
  (40221464), not accepted by the reviewer, is reported as an extra column; no stop at the
  first failure." Then: GPU model and memory, driver, CUDA, versions, the commit check
  (`c54fe2fb`), the command and wall time of each step, the table from `summary.md`, the
  frozen-bound verdict, and every rerun or deviation.
- Leave every tensor on disk that the runner kept (rows with a tensor over its bound) until
  the PR author confirms.
- Redact before committing: site, cluster, partition, job and node names, hostnames, absolute
  paths, usernames, emails, IPs, GPU UUIDs and PCI bus ids, including inside JSON fields
  (`job_id`, `command`), `device.txt` (`nvidia-smi -q`), `dependencies.txt` and the logs.
- Commits: `git commit -s`, no AI attribution lines.
