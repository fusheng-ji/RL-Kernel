# H100 handoff: Qwen4-35B-A3B GDN in-place recurrent decode (RFC #923 QW4-17), 1 H100 (2026-12-06)

## Why

RFC #923 row QW4-17 (`qwen4_gdn_recurrent_decode`, CUDA). The two commits under this README's commit add
`gated_delta_rule_decode_`: one token per sequence, state bank updated in place, launched on the canonical
recurrence kernel so prefill and decode run one binary. It adds tests and a real-weight check tool. On B200 every
gate is green (see "B200 reference"). This round runs the same tests and tool on Hopper, where vLLM 0.33's packed
decode keeps the 32-wide V tile (its Blackwell branch narrows it), so the vLLM rows may differ from B200.

Tree `T` = the parent of this README's commit (`4e7d9edd7`), stacked on the QW4-14 commits (`a0bd5c0c3`) and
RL-Kernel#919 (`c7094a661`).

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **D1** | `tests/ops/linear_attn` | 1 H100 | 5 min |
| **D2** | real-weight decode check, GDN layers 0 1 2 4 5 6 8 9 10 | 1 H100 | 25 min |

## Rules (unchanged)

- Detached worktree; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- No `_C` build is needed (the GDN operators are Triton). Record `torch`, `triton`, `vllm` versions and the device name.
- Report failures as they are, with logs, in `not-green-attempts/`. Change no test or bound. Install nothing.
- Push only the results branch. No PR, no comment. Redact cluster, job, node, user, environment name, paths, IPs, PCI
  ids, GPU UUIDs, UID/GID and email. `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

`<E>` = the environment of the FA4 grid round (torch 2.14.0+cu130, Triton 3.8, vLLM 0.33.0). `<WEIGHTS>` = the same
five files of `Qwen/Qwen4-35B-A3B` at revision `849378c8db0d4537b7c6731738147378729d8920` as the QW4-14 round
(`config.json`, `model.safetensors.index.json`, shards `model-00031..33-of-00033.safetensors`; reuse that download).

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-qw4-17-gdn-decode-20261206
git worktree add --detach <WT> FETCH_HEAD~1      # tree T
cd <WT> && git log -1 --format='%H %s'
python -c "import torch, triton, vllm; print(torch.__version__, triton.__version__, vllm.__version__, torch.cuda.get_device_name())" > <OUT>/env.txt
nvidia-smi --query-gpu=name,driver_version --format=csv > <OUT>/nvidia-smi.txt
```

## D1: tests (one GPU)

```bash
cd <WT> && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT> python -m pytest -v -p no:cacheprovider -rfs tests/ops/linear_attn \
  > <OUT>/D1/tests.txt 2>&1
```

## D2: real-weight decode check (one GPU)

```bash
cd <WT>
for L in 0 1 2 4 5 6 8 9 10; do
  extra=""; [ $L = 0 ] || extra="--skip-shard-hash --skip-timing"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT> python tools/validation/models/qwen4/qwen4_gdn_recurrent_decode_check.py \
    --weights <WEIGHTS> --layer $L $extra --out <OUT>/D2/layer$L.json > <OUT>/D2/layer$L.log 2>&1
  echo "layer $L exit=$?" >> <OUT>/D2/summary.txt
done
```

The tool exits 1 if any gate fails; keep going and report it.

## Expected

- **D1:** no failure; the vLLM 0.30.0 agreement test skips (vLLM 0.33 here), as on B200.
- **D2:** every layer exits 0 with `gates.all` true: checkpoint hashes, tensors, `chain` (prefill + 64 in-place decode
  steps bitwise equal to one recurrent call, FP32 and BF16 state), `batch_invariance`, `tp_head_shards` (TP 2/4/8),
  `cuda_graph`, and FP32-state decode error within 4x the BF16 rounding of FP64.
- `vs_fp64` for BF16 state, `vllm_decode` and `timing` are reported, not gated: report what H100 shows. On H100
  vLLM's packed decode uses the same 32-wide V tile as RL-Kernel; whether its state is then bitwise is the open
  question this round answers.

## B200 reference

8 x B200 node, one GPU, torch 2.14.0+cu130, Triton 3.8.0, vLLM 0.33.0, code commit `626522112` (tree `T` adds docs
only):

- D1: 130 passed, 1 skipped (the vLLM 0.30.0 decode agreement test).
- D2: all 9 layers `gates.all` true. FP32-state decode error vs FP64 1.63-1.66e-3, equal to the BF16 rounding of the
  FP64 output; final state 1.1-1.9e-6. BF16 state: output 1.4-2.0e-2, state 1.5-1.9e-2; 29-53 % of its outputs
  bit-equal to the FP32-state outputs.
- `vllm_decode` (64 steps from the same prefill state): state bitwise on 0 steps for FP32 and BF16 state (relative
  difference ~1e-7 FP32, ~1e-4 BF16); outputs bitwise on 13-30 / 5-15 of 64 steps, first mismatch at step 2-8. On
  Blackwell vLLM 0.33 narrows the V tile to 4/8 for K = V = 128.
- `timing` (layer 0, 513-slot bank, ms): FP32 state B=1 / 32 / 256: in-place 0.042 / 0.057 / 0.243, functional
  0.472 / 0.502 / 0.688, vLLM 0.032 / 0.044 / 0.207. BF16 state: 0.042 / 0.053 / 0.151, 0.303 / 0.316 / 0.431,
  0.033 / 0.042 / 0.169.

## Return

Branch `handoff/h100-qw4-17-gdn-decode-results-20261206` on the fork: `D1/tests.txt`, `D2/` (every `layer*.json` and
`.log`, `summary.txt`), `env.txt`, `nvidia-smi.txt`, and `not-green-attempts/` if any, redacted as above.
