# H100 handoff: Qwen4 GDN prior art on Hopper (RFC #923 QW4-17 FlashInfer decode, QW4-14 conv tiles), 1 H100 (2026-12-08)

## Why

RL-Kernel#1023 (QW4-17) lists FlashInfer 0.7.2's SM90-only `gated_delta_rule_decode` as "not run", and its
`gated_delta_rule_decode_pretranspose` was measured on B200 only. RL-Kernel#1022 (QW4-14) chose the forward conv tile
on B200 and says it was not re-swept on H100. This round measures both on one H100. Nothing here is a merge gate
except P2's bitwise column.

Tree `T` = the parent of this README's commit (`190fbb99c`, the head of #1023; it contains #1022's code). The two
scripts are in this README's folder and are run from `T` with `T` on `PYTHONPATH`.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **P1** | FlashInfer GDN decode vs `gated_delta_rule_decode_` (`flashinfer_decode_probe.py`) | 1 H100 | 5 min |
| **P2** | forward conv tile sweep (`conv_fwd_tile_sweep.py`) | 1 H100 | 5 min |

## Rules (unchanged)

- Detached worktree; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- No `_C` build, no weights (both scripts use seeded random inputs). Record `torch`, `triton`, `vllm`, `flashinfer`
  versions and the device name.
- Report failures as they are, with logs, in `not-green-attempts/`. Change no script. Install nothing.
- Push only the results branch. No PR, no comment. Redact cluster, job, node, user, environment name, paths, IPs, PCI
  ids, GPU UUIDs, UID/GID and email. `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

`<E>` = the environment of the QW4-14 / QW4-17 rounds (torch 2.14.0+cu130, Triton 3.8, vLLM 0.33.0). P1 uses
whatever FlashInfer that environment has (B200 had 0.7.2.post1) and prints `flashinfer <version>` first. If the
import fails, P1 prints `skipped: <reason>`, writes it to its JSON and exits 0; if one of the two decode APIs is
missing, it prints `skipped: ...` for that API and measures the other. Install nothing; P2 runs either way. FlashInfer may JIT-compile CuTe-DSL kernels on first use (about 1 min); its cache path appears in
the log, redact it.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-qw4-priorart-20261208
git worktree add --detach <WT> FETCH_HEAD~1      # tree T
git -C <WT> show FETCH_HEAD:h100-handoff/qw4-priorart-20261208/flashinfer_decode_probe.py > <OUT>/flashinfer_decode_probe.py
git -C <WT> show FETCH_HEAD:h100-handoff/qw4-priorart-20261208/conv_fwd_tile_sweep.py > <OUT>/conv_fwd_tile_sweep.py
cd <WT> && git log -1 --format='%H %s' > <OUT>/head.txt
python -c "import torch, triton, vllm; print(torch.__version__, triton.__version__, vllm.__version__, torch.cuda.get_device_name())" > <OUT>/env.txt
python -c "import flashinfer; print(flashinfer.__version__)" >> <OUT>/env.txt 2>&1
```

## P1: FlashInfer decode (one GPU, cap 20 min)

```bash
cd <WT> && mkdir -p <OUT>/P1 && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT> python <OUT>/flashinfer_decode_probe.py \
  <OUT>/P1/flashinfer_decode.json > <OUT>/P1/flashinfer_decode.log 2>&1; echo "P1 exit=$?" >> <OUT>/summary.txt
```

## P2: conv tile sweep (one GPU, cap 15 min)

```bash
cd <WT> && mkdir -p <OUT>/P2 && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<WT> python <OUT>/conv_fwd_tile_sweep.py \
  <OUT>/P2/sweep.json > <OUT>/P2/sweep.log 2>&1; echo "P2 exit=$?" >> <OUT>/summary.txt
```

## Expected

- **P1:** exit 0. Rows for three cases (`pretranspose` FP32 and BF16 state, `kmajor` FP32 state) x backends `auto`
  and `flashinfer` x B = 1 / 8 / 64, then timing at B = 1 / 32 / 256. All values are reported, not gated: whatever
  bits, batch invariance and times H100 shows is the result. A row with an `error` field (an API refusing a shape) is
  a result too, not a failure.
- **P2:** exit 0; in `sweep.json` every `BC*_w*` entry's second value is `true` (all 16 tile configurations give the
  same output bits) at all four shapes. Times are reported.

## B200 reference

One B200, same environment, tree `190fbb99c`:

- P1 (`pretranspose`): output bits equal only at B = 1; state never bitwise (FP32 about 1e-7 relative, BF16 about
  1e-5); run to run bitwise; batch invariant except BF16 state at B = 64. `kmajor` (documented as SM90-only): backend
  `flashinfer` runs on B200 too, outputs not bitwise (99.98-99.99% of bits equal), state about 1e-7 relative;
  backend `auto` fails with `FileNotFoundError` from a subprocess. Timing falls back to backend `flashinfer` when
  `auto` fails and records which backend it used.
- P2: every configuration bitwise; 32 channels x 8 warps fastest at all four shapes (4096 x 8192: 0.149 ms).

## Return

Branch `handoff/h100-qw4-priorart-results-20261208` on the fork (from this handoff's head): `results/` with
`env.txt`, `head.txt`, `summary.txt`, `nvidia-smi.txt` at the start, `status-before.txt` / `status-after.txt`, `P1/`
and `P2/` (json and log), and `not-green-attempts/` if any, redacted as above.
