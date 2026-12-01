# H100 handoff: H3 grid "same bytes, less work" (PR A of `cuda_perf_closeout` step 3), 2 x 4 H100 (2026-12-01)

## Why

RFC #420 `cuda_perf_closeout`, step 3, PR A: five commits that remove or shrink GEMM / collective work in the H3 grid
without changing an output (frozen weights get no `dW`; one LoRA `z` GEMM for Q, K, V; BF16 operands widened in
registers instead of FP32 copies; a vectorised deterministic all-reduce / reduce-scatter / all-gather with the same
per-element tree; sequence parallelism for the rollout where rows split, and `sp="auto"` for the training actor). The gate is stronger than grid-vs-canonical:
the **absolute digests** of what the tools compute must be **byte-equal between #889's head and #889 + PR A**, for
the same inputs. On B200 that holds (136,016 model values, 194,688 G5 values, 0 differ). This round checks it on
Hopper, across two nodes.

Two trees, both from this branch's history:

- `A` = #889's head, `d22291c3a` (the FA4 grid; already measured on H100 in `handoff/h100-h3-grid-fa4-results-20261129`).
- `B` = the parent of this README's commit, `0337f92c3` (= `d22291c3a` merged with PR A's five commits
  `0958cf233 c5947d13c a743fd301 e60cf0a99 bf47b27d1`).
- `C` = #889's current head, `04035119a` (fork branch `feat/h3-grid-fa4`), for S5 only: it carries the fixed
  attention-candidate tool (`5b8263420`).

The two helpers next to this README (`digest_wrap.py`, `compare_digests.py`) are the ones the B200 gate used; run them
from tree `A` and tree `B` unchanged.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **S1** | PR A's GPU tests on tree `B` | 4 H100, node-a | 25 min |
| **S2** | model rows and G5 with digests, on tree `A` then tree `B` | 2 x 4 H100 | 2 x 50 min |
| **S3** | compare S2's digests (CPU) | any | 1 min |
| **S4** | collective timing, TP4, both trees | 4 H100, node-a | 5 min |
| **S5** | attention candidates with the fixed tool (tree `C`), for #889's deterministic-algorithms rows | 1 H100 | 10 min |

## Rules (unchanged)

- Detached worktrees; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- `rl_engine._C.__file__` must be inside the tree being run (PR A changes `deterministic_collective.cu`: build each
  tree in place, on an H100 node).
- Export no NCCL variable.
- Report failures as they are, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing.
- Push only the results branch. No PR, no comment. Redact cluster, job, node, user, environment name, paths, IPs, PCI
  ids, GPU UUIDs, UID/GID and email (hosts become `node-a` / `node-b`). `git add -f` the logs. `git commit -s`, no AI
  lines.

## Environment

`<E>` = the environment of the FA4 grid round (torch 2.14.0+cu130, vLLM 0.33.0). `<CKPT>`, `<WEIGHTS>`,
`<PROVIDER>` as in that round (H3 checkpoint, pinned block-0 tensors, Diffusers `f53d552036a0d1bd5570782a39cd40cfabf112bc`
on `PYTHONPATH`).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-grid-same-bytes-20261201
git worktree add --detach <WA> d22291c3a       # tree A
git worktree add --detach <WB> FETCH_HEAD~1    # tree B = 0337f92c3
git fetch https://github.com/fusheng-ji/RL-Kernel.git feat/h3-grid-fa4
git worktree add --detach <WC> 04035119a       # tree C (S5)
git show FETCH_HEAD:h100-handoff/h3-grid-same-bytes-20261201/digest_wrap.py > <H>/digest_wrap.py
git show FETCH_HEAD:h100-handoff/h3-grid-same-bytes-20261201/compare_digests.py > <H>/compare_digests.py
git show FETCH_HEAD:h100-handoff/h3-grid-same-bytes-20261201/coll_bench.py > <H>/coll_bench.py
for W in <WA> <WB> <WC>; do (cd $W && git log -1 --format='%H %s' && \
  RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace); done
```

`<H>` is a directory outside both trees (the helpers must not make a tree dirty). Record `env.txt` per tree as in the
FA4 round (`torch`, `vllm`, device name, `_C.__file__`).

## S1: tests (tree `B`, 4 GPUs of one node, `RL_KERNEL_H3_WEIGHTS=<WEIGHTS>`)

```bash
cd <WB> && python -m pytest -v -p no:cacheprovider -rfs tests/models/minimax_h3/test_h3_parallel_same_bytes.py \
  tests/models/minimax_h3/test_h3_parallel.py tests/models/minimax_h3/test_h3_parallel_model.py \
  tests/models/minimax_h3/test_h3_grid_actor.py tests/models/minimax_h3/test_h3_fa4_attention.py \
  tests/distributed/collectives > <OUT>/S1/tests.txt 2>&1
```

`test_deterministic_collective_large.py` needs 8 GPUs on one node and skips here (it passed on 8 x B200).

## S2: digests (8 ranks, 4 per node, ranks contiguous per node; once with `W=<WA>`, once with `W=<WB>`)

Each row writes `<OUT>/S2/<tree>/<row>/` (`--out`, `run.log`, and the `digests*` dumps). Run each row in its own
`srun` with `< /dev/null`.

```bash
cd $W
model="srun --ntasks=8 python <H>/digest_wrap.py h3_parallel_full_model <OUT>/S2/<tree>/<row>/digests --checkpoint <CKPT> --provider-boundaries --sharded --attention fa4 --cp-mode ulysses --lora-rank 64 --out <OUT>/S2/<tree>/<row>"
g5="srun --ntasks=8 python <H>/digest_wrap.py h3_grid_train_step <OUT>/S2/<tree>/<row>/digests --checkpoint <CKPT> --tp 4 --cp 2 --provider-boundaries --refiner-lora --repeat --passes 3 --optimizer-steps 2 --attention fa4 --cp-mode ulysses --out <OUT>/S2/<tree>/<row>"
$model --tp 4 --cp 2 --size 925            # row tp4_cp2_s925_lora
$model --tp 4 --cp 2 --sp --size 928       # row tp4_cp2_sp_s928_lora
$model --tp 4 --cp 2 --size 928            # row tp4_cp2_s928_lora (reduce-scatter + all-gather path)
$g5 --sp --size 928                        # row g5_ulysses_928
$g5 --sp --size recipe                     # row g5_ulysses_recipe
$g5 --size recipe                          # row g5_nosp_recipe
```

Tree `B` only, controls (must fail as stated):

```bash
$g5 --sp --size 928 --max-norm 1e9 --inject 17.attn.to_v.A:2      # row g5_inject_928: fails on rank 2 only
$model --tp 4 --cp 2 --size 40 --inject 20:5:3                     # row inject_block: all_bitwise false
```

## S3: compare

```bash
python <H>/compare_digests.py <OUT>/S2/A <OUT>/S2/B > <OUT>/S3/compare.txt
```

## S4: collective timing (one node, 4 GPUs, each tree)

```bash
cd $W && torchrun --nproc-per-node 4 <H>/coll_bench.py > <OUT>/S4/<tree>.json
```

## S5: attention candidates, fixed tool (tree `C`, one GPU)

The B200 rerun after `5b8263420` (deterministic algorithms now held through the backward and its timing, #553 measured
first) changed two rows of #889's Prior-art table; their H100 cells are "-" until this run.

```bash
cd <WC> && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WC> python tools/validation/models/h3_attention_candidates.py --seq 4296 \
  --out <OUT>/S5/s4296 > <OUT>/S5/s4296.log 2>&1
```

## Expected

- **S1:** no failure that the FA4 grid round's R1 / F1 did not show; `test_h3_parallel_same_bytes.py` passes.
- **S2:** every row exits 0 on both trees; each report's own gates pass as in the FA4 round (G5: `pass` on 8/8 ranks
  with the repeat; model rows: `all_bitwise` true). Controls fail as stated.
- **S3:** every row present in both trees: `0 differ` (the B200 run: 136,016 model and 194,688 G5 values, 0 differ).
- **S4:** tree `B` faster for the FP32 all-reduce and the BF16 all-gather at the same sizes (B200 TP4: 0.394 -> 0.290
  ms and 0.212 -> 0.075 ms). Record the G5 step seconds per tree too (from the G5 reports).
- **S5:** `report.json` with every candidate. B200 (same tool): `sdpa_flash_detalg` repeats bitwise but is not
  invariant to head shards or batch; `sdpa_efficient_detalg` is bitwise in all three checks (fwd+bwd 7 heads 22.5 ms);
  `sdpa_cudnn_detalg` has no kernel; the other rows as in the FA4 round. Report what H100 shows, whatever it is.
- Anything not byte-equal: keep both dumps, change no code, note the first differing key.

## B200 reference (2026-11-30, 8 x B200)

Digest gate on the rows above (+ TP8 at 925, PP2 x TP4 at 925 and a vLLM-Omni TP4 rollout): 0 differ. G6 R/R 8 steps
bitwise, 147.1 -> 125.6 s per step.

## Return

Branch `handoff/h100-h3-grid-same-bytes-results-20261201` on the fork: `S1/`, `S2/{A,B}/<row>/` (logs, every
`report.json`, the `digests*` dumps), `S3/compare.txt`, `S4/{A,B}.json`, `S5/` (log + `s4296/report.json`), `env-{A,B,C}.txt`, `nvidia-smi` at the start
of each task, and `not-green-attempts/` if any, redacted as above. Export tensor directories need not be committed.
