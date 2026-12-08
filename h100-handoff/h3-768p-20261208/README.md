# H100 handoff: H3 at 768p (the 1344 x 768 request), 1 x 4 H100 (2026-12-08)

## Why

RFC #420 `cuda_perf_closeout`. Round 1's P6 (`handoff/h100-h3-g6-e2e-20261202`) ran the generation benchmark at
768p on H100: `omni-stock` took 21.82 s per request, and the `rlk` arm failed with
`input requires 811302912 bytes but max_size_bytes=268435456` (a 768p request has 37,728 packed rows; the FP32
reduction of one block output is 811 MB, above the collective's 256 MiB capacity). Perf round 5
(RL-Align/RL-Kernel#982, H100 verified on 2026-12-08) sends a tensor above the capacity through the collective
in column slices, so the request now runs. This round checks it on Hopper:

- the 768p rollout (vLLM-Omni TP4 with RL-Kernel's DiT bound) gives the same bytes as its one-GPU replay;
- the generation benchmark of round 1's P6 for `rlk` and `omni-stock`, at 768p and at the G6 shape, on the same day.

G5 at 768p is not part of this round: it needs 117 GB per GPU on B200 (TP4 x DP2).

**Code:** `<RLK4>` = RL-Kernel `895a8ed24` (the parent of this README's commit): the #982 head `f073b239c`, a 768p
size for the grid tools (`8c4b7c4a8`) and a cleanup that keeps every byte (`895a8ed24`: one LoRA rollback helper,
the rollout's `CandidateOps` resolved once per binding, a public device check in `all_reduce`; on B200 every digest
row and the rollout's call dumps equal the #982 head's). `<VO3>` = the verl-omni checkout of the perf5 round
(`d87ba13`), unchanged: no verl-omni code is new here. **Scripts:** round 1's folder exactly as on the 100-step
branch (`<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts`, unchanged). No new script.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **F0** | build `<RLK4>`, environment check | 4 H100, node-a | 10 min |
| **F1** | 768p rollout: the TP4 engine runs the request (2 forwards, LoRA rank 64), then one GPU replays the saved calls | 4 H100, node-a, exclusive | 20-40 min |
| **F2** | round 1's P6 with `ARMS="rlk omni-stock"`, `SHAPES="768p g6"` | 4 H100, node-a, exclusive | 40-60 min |
| **F3** (optional) | the four test files the cleanup touched | 4 H100, node-a | 30-45 min |

Order: F0 → F1 → F2 → F3, one at a time, on one node. F2 does not depend on F1's result.

## Rules

Round 1's Rules apply unchanged: clean trees before and after, the node exclusive with 4 idle GPUs (rc 96
otherwise), failures reported as they are in `not-green-attempts/`, rerun only with a new `TAG`, install nothing,
push only the results branch, redaction as round 1, `git add -f` the logs, `git commit -s`, no AI attribution
lines.

`<RLK4>` is a **new** checkout with its own site file. Nothing of `<RLK>`, `<HW100>`, `<RLK2>`, `<RLK3>`, `<VO2>`
or `<VO3>` changes.

## Checkout and site file

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-768p-20261208
git worktree add --detach <RLK4> FETCH_HEAD~1          # = 895a8ed24, built in place by F0
git -C <RLK4> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-768p-20261208/README.md > <OUT>/README-768p.md   # this file
cp <WORK>/site-perf5.env <WORK>/site-768p.env          # then change only the lines below
```

`site-768p.env` differs from `site-perf5.env` in these three lines (`FORK_W` stays `<VO3>`):

```bash
RLK_W=<RLK4>
export VLLM_CACHE_ROOT=<WORK>/cache-768p/vllm
export TRITON_CACHE_DIR=<WORK>/cache-768p/triton
```

## F0: build and environment (4 GPUs of node-a)

`<E>`, `<H3CKPT>`, `<CKPT>`, `<PROVIDER>` and `<WEIGHTS>` exactly as in the grid rounds
(`handoff/h100-h3-grid-same-bytes-r2-20261203`).

```bash
cd <RLK4>
RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 <E>/bin/python setup.py build_ext --inplace > <OUT>/F0/build.log 2>&1
PYTHONPATH=<RLK4> <E>/bin/python -c "import torch, vllm, vllm_omni; from rl_engine.backends.extension import _C; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(), _C.__file__)" > <OUT>/F0/env.txt 2>&1
```

**Expected:** exit 0, `_C.__file__` inside `<RLK4>`.

## F1: the 768p rollout and its one-GPU replay (node-a)

Round 1's PB3 at the 768p shape. `--max-num-seqs 2`: the engine report passes only when it has seen a batched
call, and the replay refuses an engine run that did not pass.

```bash
cd <RLK4>
export PYTHONPATH=<RLK4> HF_HUB_OFFLINE=1 KERNEL_ALIGN_USE_FAST_MATH=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR=<a short node-local directory>        # vLLM's IPC paths (as round 1)
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > <OUT>/F1-smi.csv & smi=$!
CUDA_VISIBLE_DEVICES=0,1,2,3 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py engine \
  --checkpoint <H3CKPT> --engine-model <CKPT>/FL2VA --out <OUT>/F1 --tp 4 --height 768 --width 1344 \
  --duration 5.0 --steps 2 --max-num-seqs 2 --lora-rank 64 --release-weights --attention fa4 --lora-gemm fast \
  > <OUT>/F1-engine.log 2>&1
echo "engine exit=$?" >> <OUT>/F1-rc.txt
kill $smi
CUDA_VISIBLE_DEVICES=0 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py canonical \
  --checkpoint <H3CKPT> --out <OUT>/F1 --lora-rank 64 > <OUT>/F1-canonical.log 2>&1
echo "canonical exit=$?" >> <OUT>/F1-rc.txt
```

**Expected:** both exit 0; the last line of `F1-canonical.log` has `"stage": "canonical"` and `"pass": true`;
`<OUT>/F1/engine.json` has `pass` true (the ranks agree, the same inputs give the same outputs, the LoRA sync
passes). Report the peak MiB per GPU from `F1-smi.csv`. **B200 (2026-12-08, one 8 x B200 node, `8c4b7c4a8`, the
same commands):** both pass, peak 51,928 MiB per GPU. Not bitwise: keep everything, change nothing, report the
first mismatch from `engine.json` / the canonical log, go on with F2. Out of memory: report it with its logs, go on
with F2.

## F2: generation benchmark (round 1's P6, two arms, node-a)

```bash
S=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
sbatch <partition/account> --nodes=1 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --nodelist=<node-a> --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-768p.env,TAG=f2,ARMS=rlk omni-stock,SHAPES=768p g6" \
  $S/gen_bench.sbatch
```

From an allocation shell: the same variables exported, then `bash $S/gen_bench.sbatch`.

Output `<WORK>/runs/p6-gen-f2/` as round 1's P6 (`summary.txt`, and per arm and shape `gen_bench.json`, `run.log`,
`smi.csv`).

**Expected:** four lines in `summary.txt`, each exit 0 with 4 timed requests. Times are reported, not gated.
Round 1 on H100 (`fc1e49437`): `omni-stock` 21.82 s at 768p and 2.14 s at g6; `rlk` 4.34 s at g6 and the capacity
error at 768p. **B200 (2026-12-08, `8c4b7c4a8`, one 8 x B200 node, 4 GPUs):** 768p `rlk` 18.52 s, `omni-stock`
12.13 s, peak 50,636 / 44,622 MiB per GPU. An arm that fails or runs out of memory is a result: report it with
its log (the script goes on to the next).

## F3 (optional): tests of the cleanup (4 GPUs of node-a)

```bash
cd <RLK4>
T=tests/models/minimax_h3
PYTHONPATH=<RLK4>:<PROVIDER> RL_KERNEL_H3_WEIGHTS=<WEIGHTS> HF_HUB_OFFLINE=1 <E>/bin/python -m pytest -v -p no:cacheprovider -rfEs \
  $T/test_h3_grid_actor.py $T/test_h3_omni_model.py $T/test_h3_parallel.py $T/test_h3_parallel_lora.py \
  > <OUT>/F3/tests.txt 2>&1
```

**Expected:** every test passes or skips (8-GPU tests skip on 4 GPUs). **B200 (2026-12-08, this commit, 8 GPUs):**
these four files and two more, 531 passed. A failure: keep `tests.txt`, change nothing.

## Return

Branch `handoff/h100-h3-768p-results-20261208` on the RL-Kernel fork: `F0/` (`build.log`, `env.txt`), `F1/`
(`engine.json`, the canonical report, `F1-engine.log`, `F1-canonical.log`, `F1-rc.txt`, `F1-smi.csv`; not the
saved calls `calls/`), `F2/` (`p6-gen-f2/` with `summary.txt`, `gpus.txt`, `build_check.log` and every arm's
`gen_bench.json`, `run.log`, `smi.csv`), `F3/tests.txt` if run, the `.out` files, `not-green-attempts/` if any,
and a `SUMMARY.md` with one line per task. Redacted as round 1.
