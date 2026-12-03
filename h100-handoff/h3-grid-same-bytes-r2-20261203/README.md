# H100 handoff: H3 grid same bytes, round 2: the model rows with the refiner pinned, 2 x 4 H100 (2026-12-03)

## Why

Round 1 (`handoff/h100-h3-grid-same-bytes-results-20261201`) passed S1, S4, S5 and every G5 row, but the three model
rows (`h3_parallel_full_model`) were not grid == one GPU, in tree `A` (#889's head) as well as tree `B` (+ PR A). Its
digest dumps show why:

- the grid's outputs were identical on all 8 ranks in every row;
- each rank's one-GPU run (computed first, from the same inputs, in its own process) was not: 2 to 4 different
  results per row across the 8 ranks, and every difference starts in the token refiner (`refiner.0` forward, or
  `refiner.0.grad` and what lies upstream of it: `context_embedder.grad`, the encoder input gradient);
- in this tool the refiner holds no LoRA, so it ran PyTorch's default SDPA backends, whose forward and backward did
  not repeat on H100 (they did on B200). G5 and G6 were not affected: their refiner holds the recipe's LoRA, which
  already runs it on PyTorch's math SDPA backend.

The fix (one commit) pins the refiner's attention to math SDPA in both of the tool's runs with
`--provider-boundaries` (`h3_lora.pin_refiner_math_sdpa`), and the report says `refiner_sdpa: "math"`. This round
reruns round 1's model rows with it, on both trees.

Two trees, each = the round-1 tree + that commit (nothing else):

- `A2` = `a35427b76` = `d22291c3a` (#889's FA4 grid) + the fix; branch `handoff/h100-h3-grid-same-bytes-r2-tree-a-20261203`.
- `B2` = `b96b7a106` = `0337f92c3` (#889 + PR A) + the fix; the parent of this README's commit.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **R1** | the three model rows with digests, on `A2` then `B2` (+ the block-inject control on `B2`) | 2 x 4 H100 | 2 x 25 min |
| **R2** | compare (CPU): does the one-GPU run repeat across ranks; `A2` vs `B2` byte equality | any | 1 min |

## Rules (as in round 1)

- Detached worktrees; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- `rl_engine._C.__file__` must be inside the tree being run: build each tree in place on an H100 node (the fix is
  Python only, so the build is the round-1 build of the same `.cu` files).
- Export no NCCL variable.
- Report failures as they are, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing.
- Push only the results branch. No PR, no comment. Redact cluster, job, node, user, environment name, paths, IPs, PCI
  ids, GPU UUIDs, UID/GID and email (hosts become `node-a` / `node-b`). `git add -f` the logs. `git commit -s`, no AI
  lines.

## Environment and checkouts

`<E>`, `<CKPT>`, `<PROVIDER>` exactly as in round 1.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-grid-same-bytes-r2-tree-a-20261203
git worktree add --detach <WA2> a35427b76
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-grid-same-bytes-r2-20261203
git worktree add --detach <WB2> b96b7a106
for f in digest_wrap.py compare_digests.py check_canonical.py; do
  git show FETCH_HEAD:h100-handoff/h3-grid-same-bytes-r2-20261203/$f > <H2>/$f
done
for W in <WA2> <WB2>; do (cd $W && git log -1 --format='%H %s' && \
  RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace); done
```

`<H2>` is a directory outside both trees. Record `env.txt` per tree as in round 1.

## R1: model rows with digests (8 ranks, 4 per node, ranks contiguous per node; once with `W=<WA2>` as tree `A2`, once with `W=<WB2>` as tree `B2`)

As round 1's S2, model rows only. Each row in its own `srun` with `< /dev/null`; each writes `<OUT>/R1/<tree>/<row>/`.

```bash
cd $W
model="srun --ntasks=8 python <H2>/digest_wrap.py h3_parallel_full_model <OUT>/R1/<tree>/<row>/digests --checkpoint <CKPT> --provider-boundaries --sharded --attention fa4 --cp-mode ulysses --lora-rank 64 --out <OUT>/R1/<tree>/<row>"
$model --tp 4 --cp 2 --size 925            # row tp4_cp2_s925_lora
$model --tp 4 --cp 2 --sp --size 928       # row tp4_cp2_sp_s928_lora
$model --tp 4 --cp 2 --size 928            # row tp4_cp2_s928_lora
```

Tree `B2` only, the control (must fail as stated):

```bash
$model --tp 4 --cp 2 --size 40 --inject 20:5:3                     # row inject_block: all_bitwise false
```

## R2: compare

```bash
python <H2>/check_canonical.py <OUT>/R1/A2 > <OUT>/R2/canonical-A2.txt
python <H2>/check_canonical.py <OUT>/R1/B2 > <OUT>/R2/canonical-B2.txt
python <H2>/compare_digests.py <OUT>/R1/A2 <OUT>/R1/B2 > <OUT>/R2/compare.txt
```

(`compare_digests.py` walks the rows of `A2`, so `inject_block`, which only `B2` runs, is not compared.)

## Expected

- **R1:** every row exits 0; every `report.json` has `refiner_sdpa` `"math"` and `all_bitwise` true, on all 8
  ranks, on both trees. The control: `all_bitwise` false.
- **R2:** `check_canonical.py` prints `one-GPU results 1, grid results 1` for every row and `VERDICT repeat`, on both
  trees (round 1, the same check on its dumps: 2 to 4 one-GPU results per row, `VERDICT DIFFERENT`).
  `compare_digests.py`: every model row present in both trees, `0 differ`.
- Anything else: keep the dumps, change no code, report the first differing key (`check_canonical.py` prints it).

## Not run elsewhere

The fix has CPU tests (`tests/models/minimax_h3/test_h3_grid_actor.py`, refiner tests: 21 passed on each tree). It has
not run on B200 (its queue): round 1's B200 model rows were already grid == one GPU without it, and the math backend
does not depend on the GPU.

## Return

Branch `handoff/h100-h3-grid-same-bytes-r2-results-20261203` on the fork: `R1/{A2,B2}/<row>/` (logs, every
`report.json`, the `digests*` dumps), `R2/` (the three text files), `env-{A2,B2}.txt`, `nvidia-smi` at the start, and
`not-green-attempts/` if any, redacted as above.
