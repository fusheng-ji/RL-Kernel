# H100 handoff: H3 rollout with the staged reduce-scatter, 1 x 4 H100 (2026-12-09)

## Why

RFC #420 `cuda_perf_closeout`, the 768p speed gap to stock vLLM-Omni. This round follows the uneven-SP round
(`handoff/h100-h3-uneven-sp-20261209`, `7f2969e80`) and runs on top of it; it does not need that round's results.

`<RLK6>` = RL-Kernel `1196b3409` = `7f2969e80` plus one commit, which changes no byte: the row-parallel forwards
(O, FFN down, their LoRA base) and the column-parallel `dX` no longer build the FP32 unit sum, cut it into column
slices within the collective's capacity, copy it into the staging buffer and join the slices. A new kernel
(`h3_fp32_unit_sum_blocks`) writes the sum of the next rows of every rank's share straight into the collective's
IPC staging payload (`DeterministicCollective.reserve_staging`), in rank order with zero pad rows, and
`reduce_scatter_reserved` reduces it into this rank's rows. Every element is the same unit sum reduced by the same
fixed tree over the ranks; only its place in the payload differs. New C++
(`csrc/cuda/collectives/deterministic_collective.cu`, `csrc/cuda/h3/fp32_fused.cu`): a full rebuild.

**B200 (2026-12-09, one 8 x B200 node per job, this commit against `7f2969e80`):**

| | `7f2969e80` | `1196b3409` | `omni-stock` |
|---|---:|---:|---:|
| 768p request (s, median of 4) | 15.94 | 14.97 | 12.11 |
| G6-shape request (s) | 1.561 | 1.483 | 1.36 |
| actor train pass, TP4 x CP2 recipe, SP / no SP (s) | 0.792 / 0.692 | 0.703 / 0.687 | |
| 768p engine peak (MiB per GPU) | 49,348 | 48,316 | |

The 768p rollout and its one-GPU replay pass; every row of the digest gate (model rows TP4 x CP2 with and without
SP, TP8, PP2 x TP4, the G5 train steps, the rollout call dumps) equals `7f2969e80`'s and the two negative controls
fail as designed; the touched suites 696 passed.

**Code:** `<RLK6>` = RL-Kernel `1196b3409` (the parent of this README's commit). `<VO3>` = the verl-omni checkout of
the perf5 round (`d87ba13`), unchanged. **Scripts:** round 1's folder exactly as on the 100-step branch
(`<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts`, unchanged). **Environment:** `<E>` as in the 768p round
(torch 2.14.0+cu130, vLLM 0.33.0, vLLM-Omni `6039984e`, the FA4 package, diffusers 0.43.0); stop if H0's import
line differs.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **H0** | build `<RLK6>` (full rebuild: new C++), environment check | 4 H100, node-a | 10-15 min |
| **H1** | the 768p round's F1 on `<RLK6>`: the TP4 rollout and its one-GPU replay | 4 H100, node-a, exclusive | 15-40 min |
| **H2** | round 1's P6 with `ARMS="rlk omni-stock"`, `SHAPES="768p g6"` | 4 H100, node-a, exclusive | 30-60 min |
| **H3** | the parallel suites the commits touch (4 GPUs) | 4 H100, node-a | 30-60 min |

Order: H0 → H1 → H2 → H3, one at a time, on one node. H2 does not depend on H1's result. H1 runs in an
allocation with at least 1 h left; anything over 60 min is a hang (report it with its logs, go on with H2).

## Rules

Round 1's Rules apply unchanged: clean trees before and after, the node exclusive with 4 idle GPUs (rc 96
otherwise), failures reported as they are in `not-green-attempts/`, rerun only with a new `TAG`, install nothing,
push only the results branch, redaction as round 1, `git add -f` the logs, `git commit -s`, no AI attribution
lines. `<RLK6>` is a **new** checkout with its own site file; nothing of the earlier checkouts changes.

## Checkout and site file

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-staged-rs-20261209
git worktree add --detach <RLK6> FETCH_HEAD~1          # = 1196b3409, built in place by H0
git -C <RLK6> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/h3-staged-rs-20261209/README.md > <OUT>/README-staged-rs.md   # this file
cp <WORK>/site-768p.env <WORK>/site-srs.env            # then change only the lines below
```

`site-srs.env` differs from `site-768p.env` in these three lines (`FORK_W` stays `<VO3>`):

```bash
RLK_W=<RLK6>
export VLLM_CACHE_ROOT=<WORK>/cache-srs/vllm
export TRITON_CACHE_DIR=<WORK>/cache-srs/triton
```

## H0: build and environment (4 GPUs of node-a)

```bash
cd <RLK6>
RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 <E>/bin/python setup.py build_ext --inplace > <OUT>/H0/build.log 2>&1
PYTHONPATH=<RLK6> <E>/bin/python -c "import torch, vllm, vllm_omni; from rl_engine.backends.extension import _C; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(), _C.__file__, hasattr(_C, 'h3_fp32_unit_sum_blocks'), hasattr(_C, 'deterministic_collective_reduce_scatter_reserved'))" > <OUT>/H0/env.txt 2>&1
```

**Expected:** exit 0, `_C.__file__` inside `<RLK6>`, and both `hasattr` values `True` (without them the new path
falls back to the old one and the round measures nothing new: stop and report).

## H1: the 768p rollout and its one-GPU replay (node-a)

The 768p round's F1, unchanged except the checkout and the output directory:

```bash
cd <RLK6>
export PYTHONPATH=<RLK6> HF_HUB_OFFLINE=1 KERNEL_ALIGN_USE_FAST_MATH=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR=<a short node-local directory>        # vLLM's IPC paths (as round 1)
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > <OUT>/H1-smi.csv & smi=$!
CUDA_VISIBLE_DEVICES=0,1,2,3 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py engine \
  --checkpoint <H3CKPT> --engine-model <CKPT>/FL2VA --out <OUT>/H1 --tp 4 --height 768 --width 1344 \
  --duration 5.0 --steps 2 --max-num-seqs 2 --lora-rank 64 --release-weights --attention fa4 --lora-gemm fast \
  > <OUT>/H1-engine.log 2>&1
echo "engine exit=$?" >> <OUT>/H1-rc.txt
kill $smi
CUDA_VISIBLE_DEVICES=0 <E>/bin/python tools/validation/models/h3_omni_rollout_report.py canonical \
  --checkpoint <H3CKPT> --out <OUT>/H1 --lora-rank 64 > <OUT>/H1-canonical.log 2>&1
echo "canonical exit=$?" >> <OUT>/H1-rc.txt
```

**Expected:** both exit 0; `"pass": true` in the last line of `H1-canonical.log` and in `<OUT>/H1/engine.json`.
This is the gate of the change on H100: the rollout's O / down reductions now run through the staged payload, and
the replay runs on one GPU without it. Report the peak MiB per GPU (768p round on
H100: 51,257; B200 on this commit: 48,316, about 1 GiB below `7f2969e80`). Not bitwise: keep everything, change
nothing, report the first mismatch, go on with H2.

## H2: generation benchmark (round 1's P6, two arms, node-a)

```bash
S=<HW100>/h100-handoff/h3-g6-e2e-20261202/scripts
sbatch <partition/account> --nodes=1 --gres=gpu:4 --exclusive --mem=0 --time=03:00:00 --output=<WORK>/%j.out \
  --nodelist=<node-a> --export="ALL,THIS_DIR=$S,SITE=<WORK>/site-srs.env,TAG=h2srs,ARMS=rlk omni-stock,SHAPES=768p g6" \
  $S/gen_bench.sbatch
```

From an allocation shell: the same variables exported, then `bash $S/gen_bench.sbatch`. Output
`<WORK>/runs/p6-gen-h2srs/` as the 768p round's F2.

**Expected:** four lines in `summary.txt`, each exit 0 with 4 timed requests. Times are reported, not gated; report
every request's seconds (`gen_bench.json`), not only the median. The 768p round on H100 (`895a8ed24`): `rlk` 768p
57.38 s (requests 50.04 / 58.29 / 57.22 / 57.55), `omni-stock` 21.81 s; `rlk` g6 3.64 s (3.09 / 3.69 / 3.64 /
3.65), `omni-stock` 2.08 s. If the uneven-SP round has reported by then, put its G2 numbers next to these.

## H3: the parallel suites (4 GPUs of node-a)

```bash
cd <RLK6>
T=tests/models/minimax_h3
PYTHONPATH=<RLK6>:<PROVIDER> RL_KERNEL_H3_WEIGHTS=<WEIGHTS> HF_HUB_OFFLINE=1 <E>/bin/python -m pytest -v -p no:cacheprovider -rfEs \
  $T/test_h3_parallel.py $T/test_h3_parallel_lora.py $T/test_h3_parallel_model.py $T/test_h3_parallel_same_bytes.py \
  tests/distributed/collectives/test_transport_deterministic_collective.py \
  > <OUT>/H3/tests.txt 2>&1
```

**Expected:** every test passes or skips (8-GPU tests skip on 4 GPUs). The new ones, both in `test_h3_parallel.py`:
`test_unit_sum_blocks_are_the_rows_of_the_sum` (25 cases, one GPU: the kernel against the eager sum, bitwise) and
`test_unit_sums_reduced_through_the_staging_payload_are_the_plain_ones_bitwise[2|4]` (2 and 4 ranks: the staged
reduce-scatter and all-reduce against the materialized sum's, one chunk and many, bitwise). The TP2 / TP4 block tests now run the staged path forward and backward against the
single-GPU block. **B200 (2026-12-09, this commit, 8 GPUs):** 696 passed, none skipped. A failure: keep
`tests.txt`, change nothing.

## Return

Branch `handoff/h100-h3-staged-rs-results-20261209` on the RL-Kernel fork: `H0/` (`build.log`, `env.txt`), `H1/`
(`engine.json`, the canonical report, `H1-engine.log`, `H1-canonical.log`, `H1-rc.txt`, `H1-smi.csv`; not
`calls/`), `H2/` (`p6-gen-h2srs/` with `summary.txt`, `gpus.txt`, `build_check.log` and every arm's
`gen_bench.json`, `run.log`, `smi.csv`), `H3/tests.txt`, the `.out` files, `not-green-attempts/` if any, and a
`SUMMARY.md` with one line per task. Redacted as round 1.
