# H100 handoff: H3 rollout with uneven sequence parallelism, 1 x 4 H100 (2026-12-09)

## Why

RFC #420 `cuda_perf_closeout`. The 768p round (`handoff/h100-h3-768p-results-20261208`) passed every gate, and its
generation benchmark showed the `rlk` arm's first timed request faster than the next three (768p: 50.0 s, then
57.2-58.3 s; G6 shape: 3.09 s, then 3.64-3.69 s), while `omni-stock` stayed flat. Cause: vLLM-Omni packs
`text_len + 2 * audio_t + latent rows`, with `text_len` the prompt's token count, so for most prompts the rows do
not split over the 4 TP ranks, and the rollout's `sp="auto"` then ran without sequence parallelism (the FP32
all-reduce instead of the reduce-scatter). The 768p request of F1 had 37,727 rows.

`<RLK5>` = RL-Kernel `7f2969e80` runs sequence parallelism over rows that do not split evenly, in passes without
gradients (rollout calls, forward-only passes): each rank takes `ceil(rows / 4)` rows, the last fewer; the
collectives pad with zero rows and drop them. Every row's operations are its own, so the bytes are those of the
canonical run; an even split calls the collectives exactly as before, and passes with gradients are unchanged.

**B200 (2026-12-09, one 8 x B200 node, this commit):** the F1 command (37,727 rows, the uneven split) engine and
one-GPU replay pass (peak 49,348 MiB per GPU, was 51,928); every digest row of the byte gate and the rollout call
dumps equal the previous head's (`895a8ed24`); the touched suites 630 passed. Generation (4 GPUs, 10 steps,
medians of 4): `rlk` 768p 15.94 s (was 18.52; requests 15.64 / 15.80 / 16.12 / 16.07) against `omni-stock` 12.22
s; G6 shape 1.56 s against 1.36 s.

**Code:** `<RLK5>` = RL-Kernel `7f2969e80` (the parent of this README's commit): the 768p round's `895a8ed24` plus
this one commit. `<VO3>` = the verl-omni checkout of the perf5 round (`d87ba13`), unchanged. **Scripts:** round 1's
folder exactly as on the 100-step branch (`<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts`, unchanged).
**Environment:** `<E>` as in the 768p round (torch 2.14.0+cu130, vLLM 0.33.0, vLLM-Omni `6039984e`, the FA4
package, diffusers 0.43.0); stop if G0's import line differs.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **G0** | build `<RLK5>`, environment check | 4 H100, node-a | 10 min |
| **G1** | the 768p round's F1 on `<RLK5>`: the TP4 rollout (now uneven SP) and its one-GPU replay | 4 H100, node-a, exclusive | 15-40 min |
| **G2** | round 1's P6 with `ARMS="rlk omni-stock"`, `SHAPES="768p g6"` | 4 H100, node-a, exclusive | 30-60 min |
| **G3** | the uneven-SP tests (4 GPUs) | 4 H100, node-a | 10-20 min |

Order: G0 → G1 → G2 → G3, one at a time, on one node. G2 does not depend on G1's result. G1 runs in an
allocation with at least 1 h left; anything over 60 min is a hang (report it with its logs, go on with G2).

## Rules

Round 1's Rules apply unchanged: clean trees before and after, the node exclusive with 4 idle GPUs (rc 96
otherwise), failures reported as they are in `not-green-attempts/`, rerun only with a new `TAG`, install nothing,
push only the results branch, redaction as round 1, `git add -f` the logs, `git commit -s`, no AI attribution
lines. `<RLK5>` is a **new** checkout with its own site file; nothing of the earlier checkouts changes.

## Checkout and site file

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-uneven-sp-20261209
git worktree add --detach <RLK5> FETCH_HEAD~1          # = 7f2969e80, built in place by G0
git -C <RLK5> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-uneven-sp-20261209/README.md > <OUT>/README-uneven-sp.md   # this file
cp <WORK>/site-768p.env <WORK>/site-usp.env            # then change only the lines below
```

`site-usp.env` differs from `site-768p.env` in these three lines (`FORK_W` stays `<VO3>`):

```bash
RLK_W=<RLK5>
export VLLM_CACHE_ROOT=<WORK>/cache-usp/vllm
export TRITON_CACHE_DIR=<WORK>/cache-usp/triton
```

## G0: build and environment (4 GPUs of node-a)

```bash
cd <RLK5>
RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 <E>/bin/python setup.py build_ext --inplace > <OUT>/G0/build.log 2>&1
PYTHONPATH=<RLK5> <E>/bin/python -c "import torch, vllm, vllm_omni; from rl_engine.backends.extension import _C; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(), _C.__file__)" > <OUT>/G0/env.txt 2>&1
```

**Expected:** exit 0, `_C.__file__` inside `<RLK5>`. No C++ source changed since `895a8ed24`.

## G1: the 768p rollout and its one-GPU replay (node-a)

The 768p round's F1, unchanged except the checkout and the output directory:

```bash
cd <RLK5>
export PYTHONPATH=<RLK5> HF_HUB_OFFLINE=1 KERNEL_ALIGN_USE_FAST_MATH=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR=<a short node-local directory>        # vLLM's IPC paths (as round 1)
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > <OUT>/G1-smi.csv & smi=$!
CUDA_VISIBLE_DEVICES=0,1,2,3 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py engine \
  --checkpoint <H3CKPT> --engine-model <CKPT>/FL2VA --out <OUT>/G1 --tp 4 --height 768 --width 1344 \
  --duration 5.0 --steps 2 --max-num-seqs 2 --lora-rank 64 --release-weights --attention fa4 --lora-gemm fast \
  > <OUT>/G1-engine.log 2>&1
echo "engine exit=$?" >> <OUT>/G1-rc.txt
kill $smi
CUDA_VISIBLE_DEVICES=0 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py canonical \
  --checkpoint <H3CKPT> --out <OUT>/G1 --lora-rank 64 > <OUT>/G1-canonical.log 2>&1
echo "canonical exit=$?" >> <OUT>/G1-rc.txt
```

**Expected:** both exit 0; `"pass": true` in the last line of `G1-canonical.log` and in `<OUT>/G1/engine.json`.
Report the peak MiB per GPU (768p round on H100: 51,257; B200 on this commit: 49,348). Not bitwise: keep
everything, change nothing, report the first mismatch, go on with G2. This is the gate of the change: the request
has 37,727 rows, so the rollout runs the uneven split and the replay runs on one GPU.

## G2: generation benchmark (round 1's P6, two arms, node-a)

```bash
S=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
sbatch <partition/account> --nodes=1 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --nodelist=<node-a> --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-usp.env,TAG=g2usp,ARMS=rlk omni-stock,SHAPES=768p g6" \
  $S/gen_bench.sbatch
```

From an allocation shell: the same variables exported, then `bash $S/gen_bench.sbatch`. Output
`<WORK>/runs/p6-gen-g2usp/` as the 768p round's F2.

**Expected:** four lines in `summary.txt`, each exit 0 with 4 timed requests. Times are reported, not gated; report
every request's seconds (`gen_bench.json`), not only the median. The 768p round on H100 (`895a8ed24`): `rlk` 768p
57.38 s (requests 50.04 / 58.29 / 57.22 / 57.55), `omni-stock` 21.81 s; `rlk` g6 3.64 s (3.09 / 3.69 / 3.64 /
3.65), `omni-stock` 2.08 s. With this commit the `rlk` requests should be about as fast as their first.

## G3: the uneven-SP tests (4 GPUs of node-a)

```bash
cd <RLK5>
T=tests/models/minimax_h3
PYTHONPATH=<RLK5>:<PROVIDER> RL_KERNEL_H3_WEIGHTS=<WEIGHTS> HF_HUB_OFFLINE=1 <E>/bin/python -m pytest -v -p no:cacheprovider -rfEs \
  $T/test_h3_parallel_lora.py -k "uneven" $T/test_h3_parallel.py $T/test_h3_parallel_model.py \
  > <OUT>/G3/tests.txt 2>&1
```

`-k "uneven"` applies to all three files: the uneven-SP tests of each. **Expected:** every selected test passes
(TP2, TP4 and TP2 x CP2 block forwards with and without LoRA against the canonical run, the padded gather /
scatter, the spans). **B200 (2026-12-09, this commit, 8 GPUs):** all of them passed, in suites of 630 passed. A
failure: keep `tests.txt`, change nothing.

## Return

Branch `handoff/h100-h3-uneven-sp-results-20261209` on the RL-Kernel fork: `G0/` (`build.log`, `env.txt`), `G1/`
(`engine.json`, the canonical report, `G1-engine.log`, `G1-canonical.log`, `G1-rc.txt`, `G1-smi.csv`; not
`calls/`), `G2/` (`p6-gen-g2usp/` with `summary.txt`, `gpus.txt`, `build_check.log` and every arm's
`gen_bench.json`, `run.log`, `smi.csv`), `G3/tests.txt`, the `.out` files, `not-green-attempts/` if any, and a
`SUMMARY.md` with one line per task. Redacted as round 1.
