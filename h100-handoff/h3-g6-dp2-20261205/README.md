# H100 handoff: H3 G6 with the actor as TP4 x DP2, 2 x 4 H100 (2026-12-05)

## Why

RFC #420 `cuda_perf_closeout`, RL-Align/RL-Kernel#942: the grid gets **data-parallel replicas that keep the
single-GPU gradient bytes**. Replica `r` runs passes `r, r + 2, ...` of an optimizer step; after each round
`H3GridActor.exchange()` gathers both replicas' LoRA gradient contributions and adds them in pass order, so every
rank's `.grad` holds the bytes of one GPU running every pass. The verl-omni engine runs it with
`rl_kernel_h3.cp=1 rl_kernel_h3.dp=2` (verl still sees DP 1).

On 8 x B200 (one node) G6 R/R went from 98.3 to 70.3 s per step with it (actor TP4 x CP2 against TP4 x DP2, same
node, same day; `update_actor` 52.7 -> 28.9 s, `old_log_prob` 11.2 -> 7.1 s), the gate 0 on every step. On 2 x 4
H100 the G6 actor is TP4 per node with **CP across the two nodes** (round 1 P2: 191.1 s per step, `update_actor`
111.6 s; L1: 195.87 s). With DP2 each TP4 replica stays inside its node; only the gradient exchange (once per round
of two passes) crosses. This round measures what that gives on H100, and checks the bytes there.

**Code:** `<RLK2>` = RL-Kernel `1d27ead82` (#942's head; the parent of this README's commit). `<VO2>` = verl-omni
fork `handoff/h100-h3-g6-dp2-20261205` @ `912cd20` (the engine's `dp` option `9fd2b47`, fusheng-ji/verl-omni#1,
plus round 1's multi-node launcher commit). **Scripts:** round 1's folder exactly as on the 100-step branch
(`<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts`, unchanged; `run_arm.sh` passes `G6_EXTRA`). No new script.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **D0** | build `<RLK2>`; `test_h3_grid_actor.py` (incl. the DP tests) | 4 H100, node-a | 15 min |
| **D1** | G5 with `--dp 2`, four rows (replica 0 on node-a, replica 1 on node-b) | 2 x 4 H100 | 30 min |
| **D2** | G6 R/R `rr-fast`, actor TP4 x DP2, 8 steps | 2 x 4 H100, exclusive | 30-35 min |
| **D3** | G6 R/R `rr-fast`, actor TP4 x CP2 (`dp=1`) on the same checkouts, 8 steps: the same-day pair for D2 | 2 x 4 H100, exclusive | 35-40 min |

Order: D0 → D1 → D2 → D3, one at a time. If an allocation has room for only one 2 x 4 task, D2.

## Rules

Round 1's Rules apply unchanged (`handoff/h100-h3-g6-e2e-20261202`): clean trees before and after, both nodes
exclusive with 4 idle GPUs each (rc 96 otherwise), no NCCL variables (with round 1's two exceptions), failures
reported as they are in `not-green-attempts/`, rerun only with a new `TAG`, install nothing, push only the results
branch, redaction as round 1, `git add -f` the logs, `git commit -s`, no AI attribution lines.

This round's checkouts are **new**: `<RLK2>` and `<VO2>` below, with their own site file. The launcher wrapper that
accepts only `fc1e49437` (L1 / L2 / P4 / P5) does not apply; nothing of `<RLK>`, `<HW100>` or the L1-L2 checkouts
changes.

## Checkout and site file

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-g6-dp2-20261205
git worktree add --detach <RLK2> FETCH_HEAD~1          # = 1d27ead82, built in place by D0 and the G6 jobs
git -C <RLK2> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-g6-dp2-20261205/README.md > <OUT>/README-dp2.md   # this file
cd <VERL_OMNI_REPO>
git fetch https://github.com/fusheng-ji/verl-omni.git handoff/h100-h3-g6-dp2-20261205
git worktree add --detach <VO2> FETCH_HEAD             # = 912cd20
cp <WORK>/site.env <WORK>/site-dp2.env                 # then change only the lines below
```

`site-dp2.env` differs from `site.env` in these four lines (the L1-L2 site files changed the same ones but
`FORK_W`):

```bash
RLK_W=<RLK2>
FORK_W=<VO2>
export VLLM_CACHE_ROOT=<WORK>/cache-dp2/vllm
export TRITON_CACHE_DIR=<WORK>/cache-dp2/triton
```

## D0: build and tests (4 GPUs of node-a)

`<E>`, `<CKPT>`, `<PROVIDER>`, `<WEIGHTS>` and `PYTHONPATH` exactly as in the grid rounds
(`handoff/h100-h3-grid-same-bytes-r2-20261203`).

```bash
cd <RLK2>
RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/D0/build.log 2>&1
python -c "import torch, vllm; from rl_engine.backends.extension import _C; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(), _C.__file__)" > <OUT>/D0/env.txt
RL_KERNEL_H3_WEIGHTS=<WEIGHTS> python -m pytest -v -p no:cacheprovider -rfs tests/models/minimax_h3/test_h3_grid_actor.py > <OUT>/D0/tests.txt 2>&1
```

**Expected:** `_C.__file__` inside `<RLK2>`; every test passes or skips (8-GPU tests skip on 4 GPUs), including the
7 of `TestDataParallel` and the 4 of `TestG5InjectTarget`.

## D1: G5 with `--dp 2` (8 ranks, 4 per node, contiguous: ranks 0-3 = replica 0 on node-a, 4-7 = replica 1 on node-b)

```bash
cd <RLK2>
g5="srun --ntasks=8 --ntasks-per-node=4 python tools/validation/models/h3_grid_train_step.py --checkpoint <CKPT> --tp 4 --cp 1 --dp 2 --sp --provider-boundaries --refiner-lora --repeat --passes 3 --optimizer-steps 2 --attention fa4 --cp-mode ulysses"
$g5 --size 928 --out <OUT>/D1/dp2_928 < /dev/null
$g5 --size 928 --lora-gemm fast --out <OUT>/D1/dp2_928_fast < /dev/null
$g5 --size 928 --max-norm 1e9 --inject 17.attn.to_v.A:5 --out <OUT>/D1/inject_dp2_928 < /dev/null   # control
$g5 --size recipe --lora-gemm fast --out <OUT>/D1/dp2_recipe_fast < /dev/null
```

Each rank runs its one-GPU (canonical) step first, then the grid, and compares every LoRA tensor, gradient, loss
and norm of both optimizer steps (674 tensors), then the repeat, then the export (`cp<replica>/rank<t>.pt`).

**Expected:** `pass` and `every_canonical_tensor_is_held` true on 8 of 8 ranks for `dp2_928`, `dp2_928_fast`,
`dp2_recipe_fast` (with the repeat), `dp` 2 and `dp_rank` 0 on ranks 0-3, 1 on ranks 4-7; the control fails on
rank 5 only (`block_grads_mismatched` `["17.attn.to_v.A"]` at step 0, `inject.reported_here` true), ranks 0-4, 6, 7
pass. **B200 (2026-12-05, one 8 x B200 node, `ce220c9e7` = this code without the test fix and docs):** exactly that;
grid seconds at step 2: 3.29 / 3.04 / 3.40 s (928 / 928 fast / recipe fast), peak 21.4 / 21.4 / 21.7 GiB per rank.
Anything not bitwise: keep the report, change nothing, note the first mismatch.

## D2 and D3: G6 R/R

Round 1's `run`, but with the DP2 site file and the override in one quoted `--export` (the value has a space):

```bash
S=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
X=actor_rollout_ref.actor.rl_kernel_h3
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-dp2.env,ARM=rr-fast,TAG=d2,G6_EXTRA=$X.cp=1 $X.dp=2" $S/g6_2node.sbatch
sbatch <partition/account> --nodes=2 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-dp2.env,ARM=rr-fast,TAG=d3" $S/g6_2node.sbatch
```

From an allocation shell (as L1-P5 ran): the same variables exported (`THIS_DIR`, `SITE`, `ARM`, `TAG`, and for D2
`G6_EXTRA="$X.cp=1 $X.dp=2"`), then `g6_2node.sbatch` as before, with the clean-up between tasks of that round.

**Expected:**
- **D2:** `train_rc.txt` exit 0, steps 1-8, `rr_gate_pass` true on every step (0 velocity / mean mismatch, 192
  rollout and 96 training digests compared, `logprob_abs_diff_max` 0). `argv.txt` contains
  `actor_rollout_ref.actor.rl_kernel_h3.cp=1 actor_rollout_ref.actor.rl_kernel_h3.dp=2`; the config printed in
  `train.log` has `'dp': 2`. Report the medians over steps 2-8 (step, `gen`, `old_log_prob`, `update_actor`,
  `update_weights`) and peak MiB per GPU; on B200 DP2 needed 492 MiB more per GPU than CP2 (81,335 against 80,843),
  round 1's CP2 peak here was 77,455 of 95,830.
- **D3:** as round 1 P2 (191.1 s per step; L1 195.87 s), now on `<RLK2>` / `<VO2>` with `dp=1`: gate 0 on every step.
- A non-zero mismatch on any step is the result to report first: the step, the metric, and the lines of `train.log`
  around it; let the run finish. An out-of-memory: report it with its logs, run D3 anyway.

**B200 check of this folder (2026-12-05, 2 x 4 B200, these checkouts `1d27ead82` / `912cd20`, the 100-step
branch's scripts, the D2 command with `STEPS=2`):** exit 0, steps 1-2, `rr_gate_pass` true (0 mismatch, 192 rollout
digests per step, `logprob_abs_diff_max` 0); `argv.txt` has `...rl_kernel_h3.cp=1 ...rl_kernel_h3.dp=2` (the quoted
`--export` kept the space), the config has `'dp': 2`; step 2 70.6 s (`gen` 27.9, `old_log_prob` 7.1, `update_actor`
29.5, `update_weights` 5.3; one-node 8 x B200 DP2: 70.3 s median), peak 80,634 MiB on the fullest GPU (B200, no
H100-sized limit); both trees clean after. The bring-up needed this cluster's `NCCL_EXTRA` interface pin (round 1's
exception), as every earlier B200 dry run did. D3 (`dp=1`) was not dry-run; it is round 1's P2 command on new
checkouts.

## Return

Branch `handoff/h100-h3-g6-dp2-results-20261205` on the RL-Kernel fork: `D0/` (`build.log`, `env.txt`, `tests.txt`),
`D1/<row>/` (`report.json` of every rank, the run log; not `export/`), `D2/` and `D3/` as round 1's `P<n>/`
(`train.log`, `summary.json`, `gate-lines.txt`, `smi_node{0,1}.csv`, `gpus_node*.txt`, `node*.txt`, `commits.txt`,
`env.txt`, `build.log`, `argv.txt`, `train_rc.txt`, `ray_*.log`, `ray_logs_node*/`; not `out/` or `lora-sync/`), the
`.out` files, `not-green-attempts/` if any, and a `SUMMARY.md` with one line per task. Redacted as round 1.
