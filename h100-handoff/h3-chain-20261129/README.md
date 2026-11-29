# H100 handoff: the H3 merge chain on Hopper (2026-11-29)

## Why

Six H3 PRs on `test-h3` now form one stack that the maintainers can merge in one pass:
#656 → #663 → #876 → #871 → #874 → #875. Each of them has been run on H100 at its own head. This round runs their
**merged result** on H100. The code under test is the chain tip `5986ccc7` (= #875's head), the parent of this branch's
README commit. Merging the six PRs onto `test-h3` `60c6aaf9` in that order gives exactly its tree.

What is new compared with the per-PR H100 rounds:

- #871 now also contains #656 (both rows in the registry and the one-block binding table: `q_norm` / `k_norm` and
  `rope_q` / `rope_k` are `row`) and #876.
- #874 resolves one code conflict with #663: `packed_parts` takes #663's `select` operator (and the provider's scatter
  when no pack op is bound), `bind` records both ops on the model, and `stage_parts` hands them to the pipeline stages.
  A stage now selects its outputs with the bound `NativeIndexSelectOp`, as the unsplit forward does.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **C1** | chain tip: the GPU tests of all six PRs, block-0 weights | 4 H100, node-a | 50 min |
| **C2** | base `60c6aaf9`: the same test set without the files the chain adds | the same 4 H100 | 45 min |
| **C3** | chain tip: 50-block model, **strict boundaries**, pipeline stages across two nodes | 2 × 4 H100 | 1 h |
| **C4** | chain tip: G5 training step under PP across two nodes | 2 × 4 H100 | 1 h |

Run C1/C2 on one node of the 2 × 4 allocation (the other node may run nothing else of ours meanwhile, or wait), then C3
and C4 on both nodes.

Paths are placeholders, as in the earlier H3 rounds:
- `<REPO>`: a clone of the fork; `<WC>` / `<WB>`: the chain and base worktrees below; `<OUT>`: where results are written;
- `<E>`: the environment of the earlier H3 pipeline rounds (torch 2.13.0+cu130; say which);
- `<WEIGHTS>`: the directory with the pinned block-0 tensors (`RL_KERNEL_H3_WEIGHTS`);
- `<CKPT>`: the H3 checkpoint of the earlier pipeline rounds (P2-P4);
- `<PROVIDER>`: the Diffusers checkout at `f53d552036a0d1bd5570782a39cd40cfabf112bc`, clean, on `PYTHONPATH` as before.

## Rules (unchanged)

- **Clean trees.** Detached worktrees; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- **Check `_C`.** In each run `rl_engine._C.__file__` must be inside that run's worktree (build each worktree separately,
  on an H100 node).
- **NCCL.** Export no NCCL variable. For `--pp > 1` both tools set `NCCL_RUNTIME_CONNECT=0` themselves and write it
  to the report (`nccl_env`); check that it is there.
- **Report failures as they are**, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing into a
  shared environment.
- **Push only the results branch.** No PR, no comment. Redact cluster, job, node, user, environment name, paths, IPs,
  PCI ids, GPU UUIDs and email (hosts become `node-a` / `node-b`). `git add -f` the logs. Commit with `git commit -s`,
  no AI attribution lines.

## Code

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-chain-20261129
git worktree add --detach <WC> FETCH_HEAD~1     # = 5986ccc7, the chain tip (#875's head)
git fetch https://github.com/RL-Align/RL-Kernel.git test-h3
git worktree add --detach <WB> 60c6aaf94b95976ad45ca9b30da8d0544d72d442
mkdir -p <OUT>/C1 <OUT>/C2 <OUT>/C3 <OUT>/C4
for w in <WC> <WB>; do
  (cd $w && git log -1 --format='%H %s' && RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 MAX_JOBS=32 python setup.py build_ext --inplace)
done
```

The heads must print `5986ccc7c8aebe34fb368d696ae13678c5b2304d` and `60c6aaf9...`. In each worktree record the environment:

```bash
python -c "import torch, triton; from rl_engine.backends.extension import _C; from rl_engine.backends.cuda.attention import h3_full_attention as fa; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), torch.cuda.device_count(), _C.__file__); print(fa._extension().h3_attention_build_info())"
```

Save it as `<OUT>/C1/env.txt` (chain) and `<OUT>/C2/env.txt` (base). The build info must say `profile: h3-cuda-strict-v1`.

## C1 / C2: tests (4 GPUs of one node, `RL_KERNEL_H3_WEIGHTS=<WEIGHTS>`)

```bash
SHARED="tests/models/minimax_h3 tests/runtime/test_dispatch.py tests/runtime/test_kernel_registry.py tests/validation/operators tests/ops/rope/test_rope.py"
cd <WC> && python -m pytest -v -p no:cacheprovider -rfs $SHARED tests/ops/rope/test_h3_mm_rope.py tests/ops/embedding/test_index_select.py \
  tests/benchmarks/test_index_select_benchmark.py tests/benchmarks/test_h3_mm_rope_benchmark.py > <OUT>/C1/tests.txt 2>&1
cd <WB> && python -m pytest -v -p no:cacheprovider -rfs $SHARED > <OUT>/C2/tests.txt 2>&1
```

## C3: model, strict boundaries, two nodes (8 ranks, 4 per node, ranks contiguous per node; one `--out` each)

```bash
run="srun --ntasks=8 python tools/validation/models/h3_parallel_full_model.py --checkpoint <CKPT> --sharded --local-size 4"
$run --pp 2 --tp 4 --size 925 --lora-rank 64 --train-time-embedder    # one stage per node
$run --pp 4 --tp 2 --size 925 --lora-rank 64 --train-time-embedder
$run --pp 8 --tp 1 --size 925
$run --pp 4 --tp 2 --size 40 --inject-handoff 26:5                    # control: reported at handoff.26 row 5
$run --pp 4 --tp 2 --size 40 --inject-handoff 26:5:wire               # control: refused on all 8 ranks
```

No `--provider-boundaries`, so the boundary rows are strict.

## C4: G5 under PP, two nodes (8 ranks)

```bash
g5="srun --ntasks=8 python tools/validation/models/h3_grid_train_step.py --checkpoint <CKPT> --provider-boundaries --refiner-lora --size 928"
$g5 --pp 4 --tp 2 --repeat --passes 5
$g5 --pp 2 --tp 4 --repeat
$g5 --pp 2 --tp 4 --max-norm 1e9 --inject 30.attn.to_v.A:5   # control: inject_detected true, pass false
```

## Expected

- **C1 vs C2:** the chain fails no test that passes on the base. The per-PR H100 rounds failed the same 2 tests on head
  and base (`test_h3_qwen3vl_layer50.py`: `Qwen3VLVisionConfig.rope_parameters` missing in that transformers; the SM90
  det-GEMM provenance test in `test_ws1_candidate_evidence.py`: a build flag) plus 1 error in the same file; report
  every failure, error and skip. On H100 the SM90 GEMM rows run, so `test_h3_one_block.py` has no skip.
  These must pass on the chain: `test_h3_mm_rope.py`, `test_h3_qk_rmsnorm.py`, `test_h3_one_block.py`,
  `test_h3_operator_trace.py`, `test_h3_packed_forward.py` (including the new
  `test_stage_parts_run_the_ops_bind_installed`), `test_h3_pipeline.py`, `test_h3_grid_actor.py`,
  `test_index_select.py`.
- **C3:** `all_bitwise` true, `pipeline_first_drift_forward` / `_backward` null and `handoffs_verified` true for the
  three rows; `nccl_env` = `{"NCCL_RUNTIME_CONNECT": "0"}`; `pp_sizes` one entry per stage. The two controls are
  reported as noted. Record `seconds`, `sharded.parallel_peak_bytes`, `resident_param_bytes`.
- **C4:** `pass`, `every_canonical_tensor_is_held` and `export_is_canonical` true (the control: only rank 5 fails).
- Anything not bitwise: keep the report, change no code, note the first drift node.

## B200 reference (2026-11-29, chain tip `5986ccc7`, 8 × B200, provider boundaries)

- Tests (the C1 set plus `tests/ops/rope`): 2966 passed, 3 failed, 82 skipped. The 3 also fail on `test-h3` on B200:
  `test_h3_token_refiner.py::test_nodes_accuracy_repeat_batch_and_isolated[1-257]`,
  `test_h3_projection_runner.py::test_cpu_refusal_preserves_provenance`,
  `test_ws1_candidate_evidence.py::test_ws1_cuda_and_triton_candidate_runtime_provenance`.
- Model, one node: TP2 × PP4 and TP4 × PP2 at 925 with LoRA and a trainable time embedder bitwise; the handoff control
  reported at `handoff.26` row 5.
- G5, one node: TP2 × PP4 at 928 with 5 passes and the repeat passes on all 8 ranks; the control fails on rank 5 only.
- CPU suite (GPUs hidden): 2167 passed, 4 failed; `test-h3`: 1929 passed, the same 4 failed.

H100 references from the per-PR rounds: the pipeline P3-flag (PP8 at 925 across 2 × 4 with
`NCCL_RUNTIME_CONNECT=0`, strict boundaries) and P4 (G5, 2 × 4) passed at `008ca510`; #656's head on H100: 2 failed,
2571 passed, 146 skipped, 1 error, the same as its base.

## Return

Branch `handoff/h100-h3-chain-results-20261129` on the fork: `C1/` … `C4/` (logs, every `report.json`, `env.txt`,
`nvidia-smi` at the start of each task) and `not-green-attempts/` if any, redacted as above.
