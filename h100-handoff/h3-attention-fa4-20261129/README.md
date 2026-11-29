# H100 handoff: attention candidates for the H3 grid, FA4 deterministic on Hopper (2026-11-29)

## Why

RFC #420 `cuda_perf_closeout`: the H3 grid's attention (#553, `h3_full`) is 47-73 % of the G6 step's GPU time on
B200. The replacement chosen is FlashAttention 4 (CuTe DSL, as bundled by vLLM) with `deterministic=True`. On B200 it
passes every check the grid needs (bitwise repeat, batch invariance, head-shard invariance 56 -> 14 / 7, forward and
all input gradients). G5 also runs on H100, and FA4 has a separate SM90 backward, so this round checks the same on
Hopper before the grid binds it. One GPU, about 10 minutes.

The code under test is the parent of this branch's README commit (`9ca0c9622`): #881's head plus two tools
(`tools/validation/models/h3_grid_profile.py`, `tools/validation/models/h3_attention_candidates.py`).

## Rules (unchanged)

- Detached worktree; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- `rl_engine._C.__file__` must be inside `<W>` (build on an H100 node; #553 needs it).
- Report failures as they are, with logs. Install nothing into a shared environment.
- Push only the results branch. No PR, no comment. Redact cluster, job, node, user, environment name, paths, IPs, PCI
  ids, GPU UUIDs and email. `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

`<E>` must have **vLLM 0.33.0** (its `vllm.vllm_flash_attn.cute` package is the FA4 under test) and a torch that
vLLM build accepts: the environment of the H100 verl-omni / FA3 rounds (2026-11-27) if it has them, otherwise say
what is available and stop. Record:

```bash
python -c "import torch, vllm, importlib; import vllm.vllm_flash_attn.cute.interface as fa4; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name()); print(fa4.__file__)" > <OUT>/env.txt
```

## Code and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-attention-fa4-20261129
git worktree add --detach <W> FETCH_HEAD~1     # = 9ca0c9622
cd <W> && git log -1 --format='%H %s'
RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<W> python tools/validation/models/h3_attention_candidates.py --seq 4296 \
  --candidates h3_full_553,h3_flash_576,fa4_deterministic,fa4,flex,sdpa_flash,sdpa_cudnn \
  --out <OUT>/A1 > <OUT>/A1.log 2>&1
```

## Expected

- `fa4_deterministic`: `repeat_bitwise`, `head_shard_bitwise` (14 and 7) and `batch_bitwise` all true;
  `rel_l2_vs_fp64` about 2.3e-3 to 2.4e-3. This is the gate. If any of them is false, report it; nothing else changes.
- `h3_full_553`, `h3_flash_576`: all true, about 1.66e-3 (as on B200 and in #576's H100 evidence).
- `fa4` (default backward), `sdpa_flash`, `sdpa_cudnn`: expected not all true (as on B200); recorded for the table.
- A candidate that does not run (e.g. Flex without a working compiler) is reported with its error; not a failure of
  the round.

## B200 reference (job of 2026-11-29, torch 2.14.0+cu130, vLLM 0.33.0)

| Candidate | repeat / 56->14 / 56->7 / batch | rel. L2 out | fwd 14 h | fwd+bwd 7 h |
|---|---|---|---:|---:|
| #553 | all true | 1.66e-3 | 25.97 ms | 44.45 ms |
| #576 | all true | 1.66e-3 | 0.62 ms | 1.86 ms |
| FA4 deterministic | all true | 2.34e-3 | 0.18 ms | 0.72 ms |
| FlexAttention | all true | 2.28e-3 | 0.38 ms | 1.17 ms |
| FA4 default, SDPA flash, SDPA cuDNN | all false | 2.3e-3 | 0.14-0.46 ms | 0.62-0.99 ms |

## Return

Branch `handoff/h100-h3-attention-fa4-results-20261129` on the fork: `env.txt`, `A1.log`, `A1/report.json`,
`nvidia-smi` at the start, redacted as above.
