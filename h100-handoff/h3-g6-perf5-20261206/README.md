# H100 handoff: H3 G6 after perf round 5 (actor TP4 x DP2), 2 x 4 H100 (2026-12-06)

## Why

RFC #420 `cuda_perf_closeout`: twelve commits on top of RL-Align/RL-Kernel#942 that keep every byte and take time
out of the grid. Each rank keeps its rows between the 50 blocks (one gather at the end instead of one per block),
the frozen norm weights and AdaLN tables get no gradient, the FP32 unit sum and the LoRA epilogue are one kernel
each, the DP gradient exchange moves one gradient per rank, the LoRA digests hash on threads, and a tensor above
the collective's 256 MiB capacity crosses it in column slices (the cause of the 768p failure of round 1's P6).

On 8 x B200 (one node) G6 R/R with the actor as TP4 x DP2 went from 70.8 to 49.3 s per step (`gen` 27.4 -> 20.6,
`old_log_prob` 7.4 -> 4.8, `update_actor` 28.1 -> 17.2), the gate 0 on every step, and every digest row equals the
#942 head's. On 2 x 4 H100 the #942 head ran this layout in 123.22 s per step (`update_actor` 52.45 s; the DP2
round's D2). This round measures what the new head gives on H100 and checks the bytes there.

The new head also runs the actor as TP2 x DP4 and TP1 x DP8; neither fits a 94 GB card (116 GB and 149 GB per GPU
on B200), so H100 stays on TP4 x DP2.

**Code:** `<RLK3>` = RL-Kernel `f073b239c` (the parent of this README's commit). `<VO3>` = verl-omni fork
`handoff/h100-h3-g6-perf5-20261206` @ `d87ba13` (the engine's layouts and phase times, `9ff92fa`, plus round 1's
multi-node launcher commit). **Scripts:** round 1's folder exactly as on the 100-step branch
(`<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts`, unchanged). No new script.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **E0** | build `<RLK3>`; the eight test files this round changed | 4 H100, node-a | 45 min |
| **E1** | G5 with `--dp 2`, five rows (replica 0 on node-a, replica 1 on node-b) | 2 x 4 H100 | 35 min |
| **E2** | G6 R/R `rr-fast`, actor TP4 x DP2, 8 steps, the new head | 2 x 4 H100, exclusive | 25-30 min |
| **E3** | G6 R/R `rr-fast`, actor TP4 x DP2, 8 steps, the #942 head (the DP2 round's checkouts): the same-day pair for E2 | 2 x 4 H100, exclusive | 30-35 min |
| **E4** (optional) | E2 with the rollout servers kept awake (`rollout.free_cache_engine=False`), 8 steps | 2 x 4 H100, exclusive | 25-30 min |

Order: E0 → E1 → E2 → E3 → E4, one at a time. If an allocation has room for only one 2 x 4 task, E2;
E4 only after E2 and E3.

## Rules

Round 1's Rules apply unchanged (`handoff/h100-h3-g6-e2e-20261202`): clean trees before and after, both nodes
exclusive with 4 idle GPUs each (rc 96 otherwise), no NCCL variables (with round 1's two exceptions), failures
reported as they are in `not-green-attempts/`, rerun only with a new `TAG`, install nothing, push only the results
branch, redaction as round 1, `git add -f` the logs, `git commit -s`, no AI attribution lines.

This round's checkouts are **new**: `<RLK3>` and `<VO3>` below, with their own site file. Nothing of `<RLK>`,
`<HW100>`, `<RLK2>`, `<VO2>` or the L1-L2 checkouts changes; E3 runs on `<RLK2>` / `<VO2>` with `site-dp2.env`
exactly as the DP2 round left them.

## Checkout and site file

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-perf5-20261206
git worktree add --detach <RLK3> FETCH_HEAD~1          # = f073b239c, built in place by E0 and the G6 jobs
git -C <RLK3> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-g6-perf5-20261206/README.md > <OUT>/README-perf5.md   # this file
cd <VERL_OMNI_REPO>
git fetch https://github.com/fusheng-ji/verl-omni.git handoff/h100-h3-g6-perf5-20261206
git worktree add --detach <VO3> FETCH_HEAD             # = d87ba13
cp <WORK>/site.env <WORK>/site-perf5.env               # then change only the lines below
```

`site-perf5.env` differs from `site.env` in these four lines:

```bash
RLK_W=<RLK3>
FORK_W=<VO3>
export VLLM_CACHE_ROOT=<WORK>/cache-perf5/vllm
export TRITON_CACHE_DIR=<WORK>/cache-perf5/triton
```

## E0: build and tests (4 GPUs of node-a)

`<E>`, `<CKPT>`, `<PROVIDER>`, `<WEIGHTS>` and `PYTHONPATH` exactly as in the grid rounds
(`handoff/h100-h3-grid-same-bytes-r2-20261203`).

```bash
cd <RLK3>
RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/E0/build.log 2>&1
python -c "import torch, vllm; from rl_engine.backends.extension import _C; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(), _C.__file__)" > <OUT>/E0/env.txt
T=tests/models/minimax_h3
RL_KERNEL_H3_WEIGHTS=<WEIGHTS> python -m pytest -v -p no:cacheprovider -rfEs \
  $T/test_h3_grid_actor.py $T/test_h3_omni_model.py $T/test_h3_parallel.py $T/test_h3_parallel_lora.py \
  $T/test_h3_parallel_model.py $T/test_h3_adaln_gate_residual.py $T/test_h3_rmsnorm.py $T/test_h3_qk_rmsnorm.py \
  > <OUT>/E0/tests.txt 2>&1
```

**Expected:** `_C.__file__` inside `<RLK3>`; every test passes or skips (8-GPU tests skip on 4 GPUs). The build
compiles one new source, `csrc/cuda/h3/fp32_fused.cu`. **B200 (2026-12-06, one 8 x B200 node, this commit):** these
eight files are part of two suite parts there, 425 and 313 passed, none failed or skipped. A failure: keep
`tests.txt`, change nothing, go on with E1 and E2 (they do not depend on the test files).

## E1: G5 with `--dp 2` (8 ranks, 4 per node, contiguous: ranks 0-3 = replica 0 on node-a, 4-7 = replica 1 on node-b)

The DP2 round's D1 on the new head, plus one row with a small collective capacity.

```bash
cd <RLK3>
g5="srun --ntasks=8 --ntasks-per-node=4 python tools/validation/models/h3_grid_train_step.py --checkpoint <CKPT> --tp 4 --cp 1 --dp 2 --sp --provider-boundaries --refiner-lora --repeat --passes 3 --optimizer-steps 2 --attention fa4 --cp-mode ulysses"
$g5 --size 928 --out <OUT>/E1/dp2_928 < /dev/null
$g5 --size 928 --lora-gemm fast --out <OUT>/E1/dp2_928_fast < /dev/null
$g5 --size 928 --max-norm 1e9 --inject 17.attn.to_v.A:5 --out <OUT>/E1/inject_dp2_928 < /dev/null   # control
$g5 --size recipe --lora-gemm fast --out <OUT>/E1/dp2_recipe_fast < /dev/null
$g5 --size 928 --lora-gemm fast --collective-mib 8 --out <OUT>/E1/dp2_928_fast_cap8 < /dev/null     # column slices
```

`--collective-mib 8` gives the grid's collectives 8 MiB instead of 256, so the larger tensors of the 928 input
cross in column slices: the path a 768p request takes at the real capacity.

**Expected:** `pass` and `every_canonical_tensor_is_held` true on 8 of 8 ranks for `dp2_928`, `dp2_928_fast`,
`dp2_recipe_fast` and `dp2_928_fast_cap8` (with the repeat), `dp` 2 and `dp_rank` 0 on ranks 0-3, 1 on ranks 4-7;
the control fails on rank 5 only (`block_grads_mismatched` `["17.attn.to_v.A"]` at step 0), ranks 0-4, 6, 7 pass.
**B200 (2026-12-06, one 8 x B200 node, this commit):** exactly that for the four D1 rows, and the capacity row
passes on 8 of 8 ranks there with `--passes 11`. Anything not bitwise: keep the report, change nothing, note the
first mismatch.

## E2 and E3: G6 R/R

Round 1's `run`. On the new head the launcher takes the layout from `ACTOR_DP` (it sets `cp` to 1 itself), so E2
needs no `G6_EXTRA`. E3 is the DP2 round's D2 command on its own checkouts and site file, with a new `TAG`.

```bash
S=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
X=actor_rollout_ref.actor.rl_kernel_h3
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-perf5.env,ARM=rr-fast,TAG=e2,ACTOR_DP=2" $S/g6_2node.sbatch
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-dp2.env,ARM=rr-fast,TAG=e3,G6_EXTRA=$X.cp=1 $X.dp=2" $S/g6_2node.sbatch
```

From an allocation shell (as L1-P5 and D2 ran): the same variables exported (`THIS_DIR`, `SITE`, `ARM`, `TAG`, and
`ACTOR_DP=2` for E2 or `G6_EXTRA="$X.cp=1 $X.dp=2"` for E3; unset the other task's variable in between), then
`g6_2node.sbatch` as before, with the clean-up between tasks of that round.

**Expected:**
- **E2:** `train_rc.txt` exit 0, steps 1-8, `rr_gate_pass` true on every step (0 velocity / mean mismatch, 192
  rollout and 96 training digests compared, `logprob_abs_diff_max` 0). The launcher's command line in `train.log`
  (it runs with `set -x`) has `rl_kernel_h3.tp=4`, `rl_kernel_h3.cp=1`, `rl_kernel_h3.dp=2` and
  `rl_kernel_h3.rollout_tp=0`; the config printed there has `'dp': 2`. Report the medians over steps 2-8 (step,
  `gen`, `old_log_prob`, `update_actor`, `update_weights`) and peak MiB per GPU. B200 peak on this head: 81,807 MiB
  on the fullest GPU (the #942 head: 81,335); D2's peak here was 78,897 of 95,830.
- **E3:** as D2 (123.22 s per step, `update_actor` 52.45 s), gate 0 on every step.
- A non-zero mismatch on any step is the result to report first: the step, the metric, and the lines of `train.log`
  around it; let the run finish. An out-of-memory: report it with its logs, run the next task anyway.

## E4 (optional): E2 with the rollout servers kept awake

A verl-omni config switch, no code: the vLLM-Omni servers do not sleep after generation, which saves the sleep and
the wake before the weight sync. Same command as E2 with a new `TAG` and one override:

```bash
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-perf5.env,ARM=rr-fast,TAG=e4,ACTOR_DP=2,G6_EXTRA=actor_rollout_ref.rollout.free_cache_engine=False" $S/g6_2node.sbatch
```

**Expected:** as E2 (exit 0, steps 1-8, the gate 0 on every step), `free_cache_engine=False` in the launcher's
command line, a shorter step than E2 (`gen` and `update_weights`). Report the same medians and the peak MiB per
GPU. **B200 (2026-12-06, one 8 x B200 node, this commit):** 43.4 s per step against 49.3 s asleep (`gen` 18.2
against 20.6, `update_weights` 3.0 against 5.6; 7 steps logged, the job's time limit ended it before step 8), the
gate 0 on all 7, peak 81,841 MiB on the fullest GPU against 81,807 asleep. If memory runs out here, report it with
its logs; E2 and E3 stand on their own.

**B200 check of this folder (2026-12-06, 2 x 4 B200, these checkouts `f073b239c` / `d87ba13`, the 100-step
branch's scripts, the E2 command with `STEPS=2`):** exit 0, steps 1-2, `rr_gate_pass` true (0 velocity / mean mismatch, 192 rollout digests, 0 training mismatch and
`logprob_abs_diff_max` 0 on both steps), the launcher's command line with `rl_kernel_h3.tp=4`, `rl_kernel_h3.cp=1`,
`rl_kernel_h3.dp=2` and `rl_kernel_h3.rollout_tp=0`, step 2 in 49.97 s (`gen` 19.97, `old_log_prob` 4.70,
`update_actor` 20.02, `update_weights` 4.67), peak 80,656 MiB on the fullest GPU, both trees clean afterwards, the
whole job 18 min.

## Return

Branch `handoff/h100-h3-g6-perf5-results-20261206` on the RL-Kernel fork: `E0/` (`build.log`, `env.txt`,
`tests.txt`), `E1/<row>/` (`report.json` of every rank, the run log; not `export/`), `E2/`, `E4/` and `E3/` as
round 1's `P<n>/` (`train.log`, `summary.json`, `gate-lines.txt`, `smi_node{0,1}.csv`, `gpus_node*.txt`,
`node*.txt`, `commits.txt`, `env.txt`, `build.log`, `argv.txt`, `train_rc.txt`, `ray_*.log`, `ray_logs_node*/`; not
`out/` or `lora-sync/`), the `.out` files, `not-green-attempts/` if any, and a `SUMMARY.md` with one line per task.
Redacted as round 1.
