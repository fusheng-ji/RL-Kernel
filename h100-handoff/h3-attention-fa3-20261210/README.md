# H100 handoff: the recipe's FlashAttention 3 through the H3 grid's attention checks (2026-12-10)

## Why

RFC #420 `cuda_perf_closeout`: the H3 grid chose deterministic FlashAttention 4 after measuring every attention
with a backward at the H3 shape (#889, `tools/validation/models/h3_attention_candidates.py`). verl-omni's H3
recipe runs **FlashAttention 3** in the actor, and that FA3 was never in the table: the tool only noted that
vLLM's own FA2 / FA3 builds have no backward. The recipe's FA3 is diffusers' `_flash_3_varlen_hub` backend,
i.e. `kernels-community/flash-attn3` (version 1) from the Hugging Face kernel hub, `flash_attn_varlen_func` on
the batch packed into one varlen sequence list. This round runs the same checks on it. One H100, a few minutes.

The code under test is the parent of this README commit (`0e7632716`): test-h3 at `f0aa62d5e` (#1058) plus one
commit adding two candidates:

- `fa3`: the recipe's call (`deterministic` left at the kernel's default, off);
- `fa3_deterministic`: the same kernel with `deterministic=True`.

Off SM90 both refuse before loading the kernel.

## Rules (unchanged)

- Detached worktree; `git status --porcelain --untracked-files=no` empty before and after. Change no file.
- No build is needed (`h3_full_553` is not run, so `rl_engine._C` is not used).
- Report failures as they are, with logs. Install nothing into a shared environment. Do not download a kernel:
  use the hub cache the 2026-11-27 FA3 round used (`HF_HUB_OFFLINE=1`). If it is not cached, stop and report.
- Push only the results branch. No PR, no comment. Redact cluster, job, node, user, environment name, paths
  (the hub cache path in `env.txt` and in `kernel_source` becomes `<HF_CACHE>/...`, keeping the snapshot hash),
  IPs, PCI ids, GPU UUIDs and email. `git add -f` the logs. `git commit -s`, no AI lines.

## Environment

`<E>` = the environment of the H100 verl-omni FA3 round (2026-11-27: torch 2.14.0+cu130, vLLM-Omni
0.33.0rc2, `kernels` with `kernels-community/flash-attn3` v1 snapshot `7cb368cf`, build
`torch-stable-abi29-cu130`). If it lacks `kernels` or the cached snapshot, say what is available and stop.
Record:

```bash
export HF_HUB_OFFLINE=1
python -c "import torch, kernels; from kernels import get_kernel; m = get_kernel('kernels-community/flash-attn3', version=1); print(torch.__version__, kernels.__version__, torch.cuda.get_device_name()); print(m.__file__)" > <OUT>/env.txt 2>&1
python -c "import vllm, importlib; import vllm.vllm_flash_attn.cute.interface as fa4; print(vllm.__version__, fa4.__file__)" >> <OUT>/env.txt 2>&1
```

(The second line only tells whether the FA4 control can run; if it fails, FA4 is reported as not run.)

## Code and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-attention-fa3-20261210
git worktree add --detach <W> FETCH_HEAD~1     # = 0e7632716
cd <W> && git log -1 --format='%H %s'
nvidia-smi > <OUT>/nvidia-smi.txt
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<W> python tools/validation/models/h3_attention_candidates.py \
  --seq 4296 --candidates fa3,fa3_deterministic,fa4_deterministic,sdpa_flash \
  --out <OUT>/A1 > <OUT>/A1.log 2>&1
```

## Expected

- `fa3`, `fa3_deterministic`: **unknown; record** `repeat_bitwise`, `head_shard_bitwise` (14 and 7),
  `batch_bitwise`, `rel_l2_vs_fp64`, `ms`, and `kernel_source`. Either outcome is a result; nothing is gated on it.
- `fa4_deterministic` (control, as in the 2026-11-29 H100 round): all true, `rel_l2_vs_fp64.out` about 2.34e-3,
  about 0.28 ms forward at 14 heads and 0.73 ms forward+backward at 7 heads. If the control is not all true,
  report it first: the round then says nothing about FA3.
- `sdpa_flash` (as on 2026-11-29): not repeatable; recorded for the table.
- A candidate that does not run is reported with its error (`ok: false`); not a failure of the round.

## Return

Branch `handoff/h100-h3-attention-fa3-results-20261210` on the fork: `env.txt`, `nvidia-smi.txt`, `A1.log`,
`A1/report.json`, redacted as above.
