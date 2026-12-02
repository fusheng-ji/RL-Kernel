# H100 handoff: RFC #642 GDN operators (Tasks 21-23), 1 H100 (2026-12-02)

## Why

RFC #642 Tasks 21-23 add CUDA/Triton Gated DeltaNet operators for Qwen3.6-35B-A3B
(`rl_engine.ops.linear_attn`):

- projection channel layouts (flat q|k|v vs miles' group-major);
- a packed causal conv with boundary state, forward and backward;
- the decay/beta gates and Q/K L2 norm;
- the canonical fixed-order recurrence.

The RFC names Hopper as the first implementation baseline. Every result so far
comes from B200. This round qualifies the same code on one H100. All the checks
compare the kernels with themselves, an FP64 oracle, the CPU reference or other
kernels **on the same device**. Bits may differ from B200, and that is not a
failure.

Tree: the parent of this README's commit, `1a48beb2d`. It is the GDN operators
(`c7094a661`, base `main`) merged with the Qwen3.6 manifest and layer check
(`6b10b90bd`, base `test-qwen36-miles`). The operators are pure Triton:
**no `setup.py` build is needed**, and `rl_engine._C` is not used.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **G1** | operator and reference tests | 1 H100 | 5 min |
| **G2** | prior-art survey (JSON + two charts) | 1 H100 | 10 min |
| **G3** | Qwen3.6 GDN layers 0 and 1 on real weights, plus the test that wraps it | 1 H100 | 5 min |

The three tasks fit in any free single-GPU slot. They need nothing from the 2 x 4 queue.

## Rules (unchanged)

- Detached worktree. `git status --porcelain --untracked-files=no` must be empty before and after. Change no file.
- Report failures as they are, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing.
- Push only the results branch. No PR, no comment.
- Redact cluster, job, node, user, environment name, paths, IPs, PCI ids, GPU UUIDs, UID/GID and email.
  `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

`<E>` = any existing environment with torch >= 2.13 and Triton >= 3.5 (for example the one from the
previous rounds). Record what it has.

- vLLM, SGLang and fla are optional. They only feed G2's comparison rows; a missing package becomes an
  `error` row in the JSON.
- The vLLM agreement test in G1 runs only with vLLM 0.30.0 and skips otherwise.

Weights for G3: `Qwen/Qwen3.6-35B-A3B` at revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`.

- Only `config.json`, `model.safetensors.index.json` and shards `00001` and `00002` (5.3 GB) are needed.
- They hold the GDN tensors of layers 0 and 1.
- Their sha256 values are in `configs/models/qwen3_6_35b_a3b.json` (index `41b93561…`, shard 1
  `adee7bcb…`, shard 2 `88f2dfd2…`).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc642-gdn-20261202
git worktree add --detach <W> FETCH_HEAD~1          # = 1a48beb2d
cd <W> && git log -1 --format='%H %s'
REV=345d467b117d1fd5eda9b879a5988de9ae5f47a7
for f in config.json model.safetensors.index.json model-00001-of-00026.safetensors model-00002-of-00026.safetensors; do
  curl -sSfL -o <WEIGHTS>/$f https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/$REV/$f; done
sha256sum <WEIGHTS>/model*.safetensors* > <OUT>/weights.sha256     # compare with the manifest
python -c "import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name())" > <OUT>/env.txt
pip list 2>/dev/null | grep -iE '^(torch|triton|vllm|sglang|flash-linear-attention|transformers|safetensors) ' >> <OUT>/env.txt
```

The optional miles cross-check in G3 needs the pinned miles layout file. It is a single file,
imported with a stub, so no miles install is required:

```bash
git clone https://github.com/radixark/miles.git <MILES> && git -C <MILES> checkout 65feb4a616bd935890cdac6ca06b1dca5cee28dd
```

Run everything with `CUDA_VISIBLE_DEVICES=<one H100>`, `PYTHONPATH=<W>`, `OMP_NUM_THREADS=1` and
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, from `<W>`.

## G1: tests

```bash
python -m pytest -v -p no:cacheprovider -rfs tests/ops/linear_attn tests/reference/linear_attn > <OUT>/G1/tests.txt 2>&1
```

## G2: prior-art survey

```bash
python benchmarks/operators/linear_attn/gdn_prior_art.py --out <OUT>/G2/gdn_prior_art.json > <OUT>/G2/run.log 2>&1
python benchmarks/operators/linear_attn/gdn_prior_art.py --plot <OUT>/G2/gdn_prior_art.json --figdir <OUT>/G2/figs
```

## G3: Qwen3.6 layers on real weights

```bash
for L in 0 1; do
  MILES_SRC=<MILES> python tools/validation/models/qwen3_6/qwen3_6_gdn_layer_check.py --weights <WEIGHTS> \
    --layer $L --out <OUT>/G3/layer$L.json > <OUT>/G3/layer$L.log 2>&1
done
RLK_QWEN3_6_WEIGHTS=<WEIGHTS> python -m pytest -v -p no:cacheprovider -rfs tests/models/qwen3_5_moe > <OUT>/G3/tests.txt 2>&1
```

## Expected

- **G1:** 0 failed.
  - On B200 (vLLM 0.30.0 present) every test passed: 241 including the reference tests.
  - Without vLLM 0.30.0 exactly one test skips (`test_vllm_packed_decode_kernel_agrees_bitwise`).
  - Every bitwise test (chunk splits, one-token decode, batch, slot, BF16 state, conv prefill vs decode) must
    pass on Hopper too. A failure there is a real finding; keep the log.
- **G2:** `rlk_canonical` and `rlk` are `true` in all four bitwise columns. Report the other rows as they come.
  B200 reference (torch 2.13, Triton 3.7.1, vLLM 0.30.0, SGLang 0.5.21, fla 0.5.2):
  - recurrence, `rlk_canonical`:
    - equal to vLLM packed decode and to vLLM fused_recurrent + gates;
    - SGLang packed decode differs in 30% of outputs (BF16-rounded beta); `rlk_kernel_beta_rounded_survey`
      equals SGLang decode;
    - fla chunk is not chunk- or phase-invariant;
    - max error vs FP64: output 2.2e-4, state 9.6e-8;
    - 8.9 ms for 1x4096 tokens, 2.7 ms for 16x512, 0.36 ms for 128x1 decode.
  - conv, `rlk`:
    - SGLang `causal_conv1d_fn` + update and the fused projection/conv decode give the same bits;
    - fla and vLLM differ;
    - 0.55 ms for a 4096-token prefill, 0.75 ms for a 128x1 decode.
- **G3:** both layers have `index_sha256_matches_manifest`, `layout_ok`, every `group_major_bitwise` and
  `prefill_then_decode_bitwise` entry `true`, and `miles_group_major_matches.qkv_rows_bitwise` `true`.
  - B200 relative error vs FP64: RL-Kernel 0.45% / 0.68% (layers 0 / 1), HF 0.43% / 0.70%. H100 should be
    of the same size.
  - `tests/models/qwen3_5_moe`: 3 passed.

## Return

Branch `handoff/h100-rfc642-gdn-results-20261202` on the fork, redacted as above:

- `env.txt`, `weights.sha256`, and `nvidia-smi` at the start;
- `G1/tests.txt`;
- `G2/` (log, JSON, `figs/*.png`);
- `G3/` (both JSON reports with their tensor sha256 values, logs, `tests.txt`);
- `not-green-attempts/` if any.
