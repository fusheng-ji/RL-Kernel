# H100 handoff: Hy4.1-flash native vLLM rollout with LoRA, 4 H100 (2026-12-26)

RFC RL-Align/RL-Kernel#1408, row 25, native part. PR RL-Align/RL-Kernel#1470. H100 has not run any of this code.

Code: `33f6e55afaa88df7c7e16b2e95a7112c9c5af54d`. This branch adds only this folder on top of it.

## The question for H100

Does unmerged LoRA reach every target of Hy4.1-flash in vLLM on H100, on one GPU and under tensor and expert
parallelism? The package has no kernel of its own. vLLM picks its kernels by GPU type, and for the experts it picks other
ones on H100 than on B200, so the B200 result does not carry over.

The model is a shrunk one with random weights that the tests write themselves. Nothing is downloaded for it.

**Not part of this run: the released weights.** They need 440 GB in vLLM and 880 GB for the FP32 reference; one node
with 4 H100 has 320 GB. Those checks passed on 8 B200.

## Step 1: environment (login node, no GPU, about 9 GB)

It needs `uv`, internet and an x86_64 machine. It creates one new directory and changes no other environment.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-hy41-25-20261226
git worktree add --detach <WT> FETCH_HEAD
cd <WT>
bash h100-handoff/hy41-25-20261226/setup_env.sh <ENV>
```

The last line must be `environment ready`. The versions are those of the B200 runs: vLLM's wheel of commit `0b62ea77d`,
torch 2.14.0 (CUDA 13.0), Triton 3.8.0, and Transformers PR 50903 as the reference. Do not replace any of them: this
vLLM commit is pinned by the PR. The driver must support CUDA 13 (580 or newer).

## Step 2: run (one node, 4 H100, exclusive)

**No other job of the same user may run on this node.** When one ends, a cluster can delete that user's files in
`/dev/shm`, and a running vLLM then stops with `FileNotFoundError: '/psm_...'`. That happened once on B200.

16 or more CPU cores and 200 GB of memory. Estimated 20 to 30 minutes (17 on B200). **Time cap: 1 hour.** Stop at the cap and return
what exists.

```bash
cd <WT>
CUDA_HOME=<CUDA 13 toolkit with nvcc> CUDA_VISIBLE_DEVICES=0,1,2,3 \
  bash h100-handoff/hy41-25-20261226/run.sh <OUT> <ENV>
```

`<OUT>` must be empty and outside the checkout. The script builds and installs nothing. It uses GPUs 0 to 3 by number, so
the four visible GPUs must be exactly these.

| Stage | GPUs | Tests |
|---|---|---|
| `checks`, `vllm_lora` | none | 55 and 57 passed |
| `vl`, `text` | 1 each, at the same time | 30 passed, 1 skipped each |
| `tp2` (tensor parallel) | 2, at the same time | 30 passed, 1 skipped |
| `ep2` (expert parallel) | 2 | 30 passed, 1 skipped |
| `tp4`, `ep4` | 4, one after the other | 30 passed, 1 skipped each |

The one skip is `test_release_is_coherent`, which needs the released weights.

## Pass / fail

`<OUT>/return/summary.txt` ends with `RESULT PASS` or `RESULT FAIL`. PASS needs exactly the counts above.
`numbers.txt` and `kernels.txt` are reported, not gated.

A failing target is a useful result, not a broken run. Change nothing and return the logs.

## B200 reference

Mean absolute log-prob difference per token, vLLM against the FP32 PyTorch reference:

| Layout | Without LoRA | With the same LoRA, 23 targets and all together | Effect of the LoRA | Zero-B: changed log-probs | Stale / reset cache pages |
|---|---|---|---|---|---|
| `vl` | 0.078 | 0.063-0.089 | 0.25-1.83 | 0 | 4.68 / 0.00 |
| `text` | 0.078 | 0.063-0.089 | 0.25-1.84 | 0 | 4.68 / 0.00 |
| `tp2` | 0.078 | 0.066-0.093 | 0.25-1.84 | 0 | 4.70 / 0.00 |
| `ep2` | 0.078 | 0.066-0.090 | 0.25-1.84 | 0 | 4.91 / 0.00 |
| `tp4` | 0.084 | 0.069-0.092 | 0.25-1.83 | 0 | 4.77 / 0.08 |
| `ep4` | 0.083 | 0.068-0.092 | 0.25-1.83 | 0 | 4.79 / 0.08 |

- H100 should land in the same ranges, not on the same bits. Bytes are not compared between B200 and H100.
- **Please name any zero-B count above 0** in the report, also if the run passes. The tests allow a small change where
  vLLM has two expert kernels, which is known only for B200.

- `kernels.txt`: on B200 every layout except `tp4` used `TrtLlmBf16LoRAExperts`. vLLM offers it only for Blackwell, so it
  should not appear on H100. Report it if it does.

These numbers are from this package on 4 B200, with the same code: `run.sh` ended with `RESULT PASS` after 17 minutes.

## Rules

- Use a detached worktree. Change no file, test or bound.
- **One bounded rerun:** if the run dies before its first GPU test (import error, CUDA init, lost node), or a stage
  stops with the `/psm_...` error above, it may be rerun once, into a new `<OUT>`. Keep the first attempt in
  `not-green-attempts/`. A failure inside a test is a result, not a reason to rerun.
- Push only the results branch. No PR, no comment.
- `run.sh` replaces paths, the user and host names, IPs, PCI ids and GPU ids in `<OUT>/return`. Check again before
  pushing: cluster, job, node, user, environment name, paths, IPs, PCI ids, GPU UUIDs, UID/GID and email.
- `<OUT>/raw` has the full, unredacted logs and the per-token numbers. Keep it on the machine until the owner confirms, and do not push it.
- `git commit -s`, no AI lines.

## Return

Branch `handoff/h100-hy41-25-results-20261226` on the fork, from this branch, with the whole `<OUT>/return` folder as
`h100-handoff/hy41-25-20261226/results/`.
