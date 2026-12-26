# H100 handoff: Hy4.1-flash expert parallelism, 512 experts, EP2 to EP8 (2026-12-26)

RFC RL-Align/RL-Kernel#1408, row 30a. PR RL-Align/RL-Kernel#1474. H100 has not run any of this code.

Code: `59543d74a5e34371ca2fcbd4ac83dba76911c301`. This branch adds only this folder on top of it.

## The question for H100

Does a Hy4.1-flash MoE layer give the same bytes on 2, 4 and 8 H100 as on one? The output and both gradients are compared
in FP32 with EP1 on the same GPU type. On B200 they are equal from EP2 to EP32.

The experts are slow **reference** experts in PyTorch, and the inputs are synthetic. So this checks routing, transport
and summation, not speed and not a real expert kernel. No checkpoint is needed.

| EP | Nodes with 4 H100 | In this run |
|---|---|---|
| 2, 4 | 1 | yes, the minimum for a PASS |
| 8 | 2 | yes, with `NODES=2` |
| 16, 32 | 4, 8 | reported as NOT RUN |

## Run

**Two nodes with 4 H100 each, exclusive.** Each node: 16 or more CPU cores, 64 GB of memory. Estimated 15 to 30 minutes, most of
it the build. **Time cap: 1 hour.** Stop at the cap and return what exists.

If only one node is free, leave out `NODES=2`. EP8 is then NOT RUN, and the result still counts for EP2 and EP4.

**No other job of the same user may run on these nodes.** When one ends, a cluster can delete that user's files in
`/tmp` and `/dev/shm`. NCCL keeps its shared memory in `/dev/shm`.

Environment: torch 2.13 with CUDA 13, a CUDA toolkit with `nvcc`, `ninja` on `PATH`, and pytest. Use the same existing
environment as for the row 17 handoff and install nothing. Another torch version is acceptable; `env.txt` records it.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-hy41-30a-20261226
git worktree add --detach <WT> FETCH_HEAD
```

Then, inside the Slurm allocation, on its **first** node:

```bash
cd <WT>
CUDA_HOME=<CUDA toolkit> MAX_JOBS=<cores> NCCL_SOCKET_IFNAME=<interface between the nodes> NODES=2 \
  bash h100-handoff/hy41-30a-20261226/run.sh <OUT> <python>
```

- `<WT>`, `<OUT>` and the environment must be on a file system that both nodes share. `<OUT>` must be empty and outside
  the checkout.
- `run.sh` builds the extension inside `<WT>`. Build on the GPU node: `setup.py` targets the GPU it can see.
- For EP8 it calls `srun` with one task per node. If that needs more options on your cluster, for example for the GPUs, give them in
  `SRUN_ARGS`. Before the build, `run.sh` checks that `srun` sees the same number of GPUs as the shell on every node, and
  the shared folders. If not, it stops with a FAIL that says so.
- It uses port 29508 on the first node. `PORT_BASE` moves it.

## Pass / fail

The last line of `<OUT>/return/summary.txt` is `RESULT PASS for EP2 EP4 EP8` (or only `EP2 EP4` on one node), or `RESULT FAIL`.
The line before it names the EP sizes that did not run. Never report those as passed. PASS needs all of these:

- Every test passes and none is skipped:

  | Test file | Passed |
  |---|---|
  | `tests/distributed/ep/test_hy41_moe_ep.py` (row 30a) | 29 |
  | `tests/models/hy41_flash/test_reference_experts.py` (row 30a) | 5 |
  | `tests/distributed/ep/test_ep_exchange.py` | 27 |
  | `tests/distributed/ep/test_ep_expert.py` | 12 |
  | `tests/distributed/ep/test_ep_plan.py` | 48 |
  | `tests/ops/moe/test_hy41_route_plan.py` (Top-16 plan and sum) | 138 |
  | `tests/ops/moe/test_route_plan.py` (DeepSeek Top-6 regression) | 133 |

- EP2 and EP4 run, and every EP size that runs passes: 5 cases with 0 differing FP32 values against EP1, and 3 wrong
  ownership maps that every rank refuses.
- The prefill sha256 of the output, `dx` and `dweights` is the same at every EP size that ran.

**Not gated:** whether those sha256 values also equal the ones from B200. `numbers.txt` says so for each. Please name the
answer in the report; either one is fine. Times are not gated.

A difference is a useful result, not a broken run. Change nothing and return the logs.

## B200 reference

The same code and check script, torch 2.13.0+cu130, 2,048 prefill tokens. Time is the median of 5, in ms.

| EP | FP32 values that differ from EP1 | Layer | Of it, reference experts |
|---|---|---|---|
| 2 | 0 of 6,432,304 | 633.5 | 628.5 |
| 4 | 0 of 6,497,152 | 322.4 | 317.8 |
| 8 | 0 of 6,580,528 | 163.9 | 159.2 |

The number of compared values must be the same on H100.

## Rules

- Use a detached worktree. Change no file, test or bound.
- **One bounded rerun:** if the run dies before its first test (import error, CUDA init, lost node), or EP8 cannot start
  because of `srun` options or the network interface, it may be rerun once, into a new `<OUT>`. Keep the first attempt in
  `not-green-attempts/`. A failure inside a test or a comparison is a result, not a reason to rerun.
- Push only the results branch. No PR, no comment.
- `run.sh` replaces paths, the user and host names, IPs, PCI ids and GPU ids in `<OUT>/return`. Check again before
  pushing: cluster, job, node, user, environment name, paths, IPs, PCI ids, GPU UUIDs, UID/GID and email.
- `<OUT>/raw` has the full, unredacted logs. Keep it on the machine until the owner confirms, and do not push it.
- `git commit -s`, no AI lines.

## Return

Branch `handoff/h100-hy41-30a-results-20261226` on the fork, from this branch, with the whole `<OUT>/return` folder (about
100 KB) as `h100-handoff/hy41-30a-20261226/results/`.
