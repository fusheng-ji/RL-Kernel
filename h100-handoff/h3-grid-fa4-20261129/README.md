# H100 handoff: the H3 grid on FA4 deterministic attention, G5 on 2 x 4 H100 (2026-11-29)

## Why

RFC #420 `cuda_perf_closeout`, step 2: the grid gets `attention="fa4"` (FlashAttention 4 with its deterministic
backward, through the repo's strict FA4 core; Ulysses CP only). The attention alone passed every check on H100 in the
previous round (`handoff/h100-h3-attention-fa4-results-20261129`). This round runs the **training step** (G5) on the
grid with it, across two H100 nodes, plus the new tests. The code under test is the parent of this branch's README
commit (`d22291c3a`).

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **F1** | GPU tests of the grid and the FA4 option | 4 H100, node-a | 25 min |
| **F2** | G5 with `--attention fa4 --cp-mode ulysses`, five rows | 2 x 4 H100 | 45 min |

## Rules (unchanged)

- Detached worktree; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- `rl_engine._C.__file__` must be inside `<W>` (build in the environment below, on an H100 node).
- Export no NCCL variable.
- Report failures as they are, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing.
- Push only the results branch. No PR, no comment. Redact cluster, job, node, user, environment name, paths, IPs, PCI
  ids, GPU UUIDs, UID/GID and email (hosts become `node-a` / `node-b`). `git add -f` the logs. `git commit -s`, no AI
  lines.

## Environment

`<E>` = the environment of the FA4 attention round (torch 2.14.0+cu130, vLLM 0.33.0; FA4 is
`vllm.vllm_flash_attn.cute.interface`). `<CKPT>` = the H3 checkpoint of the earlier G5 rounds; `<WEIGHTS>` = the pinned
block-0 tensors; `<PROVIDER>` = Diffusers `f53d552036a0d1bd5570782a39cd40cfabf112bc` on `PYTHONPATH`.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-grid-fa4-20261129
git worktree add --detach <W> FETCH_HEAD~1     # = d22291c3a
cd <W> && git log -1 --format='%H %s'
RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace
python -c "import torch, vllm; from rl_engine.backends.extension import _C; from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention as f; print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(), _C.__file__); print(f.readback())" > <OUT>/env.txt
```

## F1: tests (4 GPUs of one node, `RL_KERNEL_H3_WEIGHTS=<WEIGHTS>`)

```bash
cd <W> && python -m pytest -v -p no:cacheprovider -rfs tests/models/minimax_h3/test_h3_fa4_attention.py \
  tests/models/minimax_h3/test_h3_parallel.py tests/models/minimax_h3/test_h3_parallel_model.py \
  tests/models/minimax_h3/test_h3_omni_model.py tests/models/minimax_h3/test_h3_grid_actor.py \
  tests/models/minimax_h3/test_h3_ring_attention.py > <OUT>/F1/tests.txt 2>&1
```

## F2: G5 (8 ranks, 4 per node, ranks contiguous per node; one `--out` each)

```bash
g5="srun --ntasks=8 python tools/validation/models/h3_grid_train_step.py --checkpoint <CKPT> --tp 4 --cp 2 --sp --provider-boundaries --refiner-lora --repeat --passes 3 --optimizer-steps 2 --attention fa4 --cp-mode ulysses"
$g5 --size 928
$g5 --size 928 --lora-b-zero
$g5 --size 928 --max-norm 1e-3
$g5 --size 928 --max-norm 1e9 --inject 17.attn.to_v.A:2    # control: fails on rank 2 only
$g5 --size recipe
```

Run each row in its own `srun` with `< /dev/null` (srun read a loop's stdin in the previous round).

## Expected

- **F1:** `test_h3_fa4_attention.py` passes everything a 4-GPU node can run (the 8-GPU block grids skip); the other
  files fail nothing that passed in the grid-RoPE round (`handoff/h100-h3-grid-rope-results-20261129`, R1).
- **F2:** `pass` and `every_canonical_tensor_is_held` true on 8 ranks for four rows (with the repeat); the control
  fails on rank 2 only. In every report `attention` is `fa4` and `readback.grid.attention_readback.backend` is
  `flash_attention_4.cute` with `deterministic_backward` true. Record the grid and canonical step seconds (on #553 the
  previous round's Ulysses 928 row took 6.55 s grid / 10.89 s canonical at step 2; recipe ring 26.7 / 88.3 s).
- Anything not bitwise: keep the report, change no code, note the first drift.

## B200 reference (2026-11-29, `d22291c3a`, 8 x B200)

G5 with `--attention fa4 --cp-mode ulysses`: the 928 rows (random, zero LoRA-B, clipped) pass on 8/8 ranks; the
remaining rows were still running when this was written.

## Return

Branch `handoff/h100-h3-grid-fa4-results-20261129` on the fork: `F1/`, `F2/<row>/` (logs, every `report.json`),
`env.txt`, `nvidia-smi` at the start of each task, and `not-green-attempts/` if any, redacted as above. The export
tensor directories need not be committed.
