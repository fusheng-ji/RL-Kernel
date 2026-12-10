# #872 task 25: strict MoE layer cost on H100 (one GPU, ~10 min)

What it measures: the cost of one strict MoE layer (RL-Align/RL-Kernel#1079) against the native paths, at the
Qwen3-30B-A3B layer shape (H 2048, F 768, E 128, top-8), BF16, at 1 / 64 / 1K / 8K / 32K tokens.

- `strict`: `strict_moe_forward` (fixed-chunk FP32 router, reference route, grouped experts, reference combine).
- `vllm`: vLLM's Triton `fused_topk` + `fused_experts`, the rollout's native path (forward only).
- `torch`: a plain reference (BF16 router, `torch.topk`, per-expert loop).

Each JSON row has forward ms per arm, forward+backward ms for `strict` and `torch`, the forward split of the strict
layer (router / route / experts / combine), and a digest per arm (recorded only; the arms are not expected to agree
bitwise). Nothing here is a pass/fail gate on speed.

## Run

One stage, in the P4 vLLM env (the one `handoff/h100-rfc872-t25-p4-20261209` and the router-fix H1 ran in: torch
2.10+cu129, vLLM 0.19.1). One idle H100, a fresh checkout of this branch, nothing installed.

```bash
git clone -b handoff/h100-rfc872-t25-layer-cost-20261210 <fork> <RLK>
env PATH=<PY_BIN_DIR>:$PATH bash <RLK>/h100-handoff/rfc872-t25-layer-cost-20261210/stage.sh <RLK> <OUT> H1
```

`stage.sh` runs:
- L1, contract env (`CUBLAS_WORKSPACE_CONFIG=:16:8`, `CUBLASLT_WORKSPACE_SIZE=1`): all three arms →
  `l1-contract.{json,log}`;
- L2, default env: `vllm` and `torch` only (`--skip-strict`) → `l2-default.{json,log}`.

## Expected

- `exits.txt`: `L1 exit=0`, `L2 exit=0`.
- `l1-contract.json`: `arms.strict`, `arms.vllm`, `arms.torch` all `"ok"`; no `strict_error`; `provenance.router_contract`
  is `sm90_cublaslt_fixed_chunk`; five rows, each with `strict_fwd_ms`, `strict_fwd_bwd_ms`, `strict_split_ms`,
  `vllm_fwd_ms`, `torch_fwd_ms`, `torch_fwd_bwd_ms`.
- `l2-default.json`: `vllm_fwd_ms` and `torch_fwd_ms` in every row.
- `env.txt`: `status []` before and after.

If `arms.vllm` is not `"ok"` or a row has `vllm_error`, report it as is: the vLLM API differs, and the other arms
still count. If L1 hits OOM at 32K, rerun L1 once with `--tokens 1,64,1024,8192` added to the command in
`stage.sh` and say so.

## Return

Push only `handoff/h100-rfc872-t25-layer-cost-results-20261210` with `results/H1/` (everything `stage.sh` wrote) and
a short `results/RESULTS.md` (node label, times, exits, the five rows of L1 and L2 as a table).

## Rules

- Fresh checkout, idle GPU, clean tree after.
- Install nothing; set no other variables.
- Report failures as they are; keep the logs.
- Redact: no host names, node numbers, job ids, user names, absolute paths, virtual-env directory names, PCI ids,
  GPU UUIDs or private IPs in anything pushed.
- `git commit -s`, no AI attribution lines.
