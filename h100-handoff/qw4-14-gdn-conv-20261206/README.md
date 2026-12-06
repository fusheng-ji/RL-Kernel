# H100 handoff: Qwen4-35B-A3B GDN projection layout + causal conv (RFC #923 QW4-14), 1 H100 (2026-12-06)

## Why

RFC #923 row QW4-14 (`qwen4_gdn_projection_conv`, CUDA). The commits under this README's commit add the
per-rank fused `in_proj_qkvz` / `in_proj_ba` rows, the Qwen4 checkpoint manifest, a real-weight check tool and a
forward conv tiling change (bits unchanged). On B200
every gate is green (see "B200 reference"). This round runs the same tests and tool on Hopper.

Tree `T` = the parent of this README's commit (`a0bd5c0c3`), stacked on RL-Kernel#919 (`c7094a661`).

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **Q1** | `tests/ops/linear_attn` | 1 H100 | 5 min |
| **Q2** | real-weight check, GDN layers 0 1 2 4 5 6 8 9 10 | 1 H100 | 20 min |

## Rules (unchanged)

- Detached worktree; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- No `_C` build is needed (the GDN operators are Triton). Record `torch`, `triton`, `vllm` versions and the device name.
- Report failures as they are, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing.
- Push only the results branch. No PR, no comment. Redact cluster, job, node, user, environment name, paths, IPs, PCI
  ids, GPU UUIDs, UID/GID and email. `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

`<E>` = the environment of the FA4 grid round (torch 2.14.0+cu130, Triton 3.8, vLLM 0.33.0). `<WEIGHTS>` = a directory
with `config.json`, `model.safetensors.index.json` and shards `model-00031..33-of-00033.safetensors` of
`Qwen/Qwen4-35B-A3B` at revision `849378c8db0d4537b7c6731738147378729d8920` (about 9.8 GB; the tool checks their SHA-256
against `configs/models/qwen4_35b_a3b.json`). Download only those five files, for example:

```bash
huggingface-cli download Qwen/Qwen4-35B-A3B --revision 849378c8db0d4537b7c6731738147378729d8920 \
  --local-dir <WEIGHTS> config.json model.safetensors.index.json \
  model-00031-of-00033.safetensors model-00032-of-00033.safetensors model-00033-of-00033.safetensors
```

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-qw4-14-gdn-conv-20261206
git worktree add --detach <WT> FETCH_HEAD~1      # tree T
cd <WT> && git log -1 --format='%H %s'
python -c "import torch, triton, vllm; print(torch.__version__, triton.__version__, vllm.__version__, torch.cuda.get_device_name())" > <OUT>/env.txt
```

## Q1: tests (one GPU)

```bash
cd <WT> && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT> python -m pytest -v -p no:cacheprovider -rfs tests/ops/linear_attn \
  > <OUT>/Q1/tests.txt 2>&1
```

## Q2: real-weight check (one GPU)

```bash
cd <WT>
for L in 0 1 2 4 5 6 8 9 10; do
  extra=""; [ $L = 0 ] || extra="--skip-shard-hash --repeats 20"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT> python tools/validation/models/qwen4/qwen4_gdn_projection_conv_check.py \
    --weights <WEIGHTS> --layer $L $extra --out <OUT>/Q2/layer$L.json > <OUT>/Q2/layer$L.log 2>&1
  echo "layer $L exit=$?" >> <OUT>/Q2/summary.txt
done
```

The tool exits 1 if any gate fails; keep going and report it.

## Expected

- **Q1:** no failure; the vLLM 0.30.0 agreement test skips (vLLM 0.33 here), as on B200.
- **Q2:** every layer exits 0 with `gates.all` true: checkpoint hashes, tensor layout, `vllm_tp_bytes` (15 ranks over
  TP 1/2/4/8, all byte-equal), golden pre-activation and state bitwise, state carry, packing, TP channel shards (forward
  and backward), backward run to run, forward/backward error within 4x the BF16 rounding of FP64.
- `vllm_conv` and `timing` are reported, not gated: report what H100 shows.

## B200 reference

8 x B200 node, one GPU, torch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0, tree `a0bd5c0c3`:

- Q1: 110 passed, 1 skipped (the vLLM 0.30.0 decode agreement test).
- Q2: all 9 layers `gates.all` true. `vllm_tp_bytes` 15/15 ranks byte-equal (`Qwen4ExpModel` mapper). Forward
  rel. error vs FP64 2.35-2.37e-3 (BF16 rounding of FP64: 1.65e-3); backward `x` / `weight` within 0.3 % of their
  BF16 rounding error; TP 2/4/8 channel shards bitwise forward and backward.
- `vllm_conv`: vLLM 0.33 `causal_conv1d_fn` prefill, `causal_conv1d_update` decode and final state bitwise equal to
  RL-Kernel on every layer.
- `timing` (layer 0, 4096 tokens): RL-Kernel op 0.34 ms (8192 ch) / 0.23 ms (2048 ch), vLLM 0.18 / 0.18 ms; the
  forward kernel alone is 0.149 / 0.036 ms, the rest is the op's device-side `indices` validation.

## Return

Branch `handoff/h100-qw4-14-gdn-conv-results-20261206` on the fork: `Q1/tests.txt`, `Q2/` (every `layer*.json` and `.log`, `summary.txt`),
`env.txt`, `nvidia-smi` at the start, and `not-green-attempts/` if any, redacted as above.
