# H100 results: PR #548 step 6, report-only (handoff `5685a998b` / `b912aab86`; tiny-GPT rerun `9e924db0f`)

Report-only run (PR author's decision, 2026-12-15): verdicts on the frozen bounds only; the explained-update rule
(40221464), not accepted by the reviewer, is reported as an extra column; no stop at the first failure.

- GPUs: 4 x NVIDIA H100, 95,830 MiB each (one node, node-a). Driver 580.178.04, CUDA 13.0 (driver).
- Trainer environment: Python 3.11, torch 2.9.1+cu130, megatron-core 0.15.3, deepspeed 0.19.7, transformers 5.13.1
  (`candidate-report-only/dependencies.txt`, `framework-dependencies.json`).
- Commit check: `commit.txt` = `c54fe2fbce4755918ee69c1df746a09ca2d181ef`; `acceptance.json` sha256
  `6b4d4fd9ae87d81f4546960d8036f031fae41db5139c4b663814fd720f0d4717` (step 1: `reference ok`, previous commit).

## Steps (times UTC)

| Step | Command | Start | Wall | Result |
|---|---|---|---|---|
| 1 | sha256 + `verify_reference` (CPU) | 2026-12-15 | - | `reference ok` (commit `ff18e515d`) |
| 2 build | `TORCH_CUDA_ARCH_LIST=9.0 setup.py build_ext --inplace` | 12-15 16:51 | 217 s | rc 0; `c-file.txt` inside `<src>`; status empty |
| 2 pytest nccl | `RUN_TP_CUDA=1 pytest ... test_tp_bitwise.py -k nccl` | 12-15 16:54 | 46 s | 3 passed, 9 deselected |
| 2 pytest validation | `pytest tests/validation/models/ ...test_qwen3_ppo_checkpoint.py` | 12-15 16:55 | 21 s | 86 passed |
| 2 self-test | `bash selftest/selftest.sh` at `5685a998b` | 12-15 16:55 | 8 s | FAIL (`fake_python.py` mode 100644) |
| 2 self-test rerun | same at `b912aab86`, defaults | 12-15 | - | FAIL (disk check: node-local temp dir below `MIN_FREE_GB` 150) |
| 2 self-test rerun | `MIN_FREE_GB=1 bash selftest/selftest.sh` at `b912aab86` | 12-15 22:53 | 29 s | PASS, 18 of 18 (coordinator approved, `REASON.txt`) |
| 3 | `bash run_step6_report_only.sh <src> <trainer-python> <vllm-python> <overlay> <checkpoint> <ref> <results>/candidate-report-only` at `b912aab86` | 12-15 22:54 | 15 h 42 min | `summary rc=0`, `DONE`; every training run rc 0 |
| 4 self-test | `bash selftest/selftest.sh` at `9e924db0f` | 12-16 16:39 | - | PASS (`step4/selftest.txt`) |
| 4 tiny-GPT rerun | the same step-3 command at `9e924db0f`, same `candidate-report-only` | 12-16 16:40 | 3 min 40 s | 31 steps `skip`; `megatron-tiny` rc 0 (139 s), `deepspeed-tiny` rc 0 (78 s); new summary and `DONE` |

Per-run train and compare seconds are in the table below and in `candidate-report-only/steps.txt`.

## Frozen-bound verdict: **FAIL** (complete: True), FAIL 15, PASS 5

After the tiny-GPT rerun (step 4): the 13 runs, 13 comparisons and 5 TP comparisons are those of step 3, unchanged;
the two tiny-GPT rows are the rerun's. The first summary (FAIL 17, PASS 3) is in `candidate-report-only/not-green/summary-attempt1/`.

| Run | Frozen-bound verdict | Train s | Peak GiB/rank | Compare s | Tensors over bound | Worst tensor (error / bound) | PR-head compare status | Explained-update rule (extra column) |
|---|---|---:|---:|---:|---:|---|---|---|
| megatron-fp32-actor-tp2 | PASS | 1230 | 66.1 | 2447 | 0 | `0/update/model.layers.8.input_layernorm.weight` (0.82) | passed | no tensor over its bound |
| megatron-fp32-actor-tp4 | FAIL | 1275 | 35.6 | 2483 | 1 | `0/update/model.layers.17.post_attention_layernorm.weight` (2.29) | passed | 1 explained, 0 not explained, 0 rule n/a |
| megatron-fp32-critic-tp2 | FAIL | 1081 | 61.3 | 2297 | 5 | `0/update/model.layers.29.input_layernorm.weight` (2.38) | failed | 3 explained, 0 not explained, 2 rule n/a |
| megatron-fp32-critic-tp4 | FAIL | 1087 | 33.1 | 2317 | 4 | `0/update/model.layers.29.input_layernorm.weight` (2.38) | failed | 2 explained, 1 not explained, 1 rule n/a |
| megatron-bf16-actor-tp4 | FAIL | 1043 | 46.6 | 2475 | 1 | `0/loss` (1.36) | failed | 0 explained, 0 not explained, 1 rule n/a |
| megatron-bf16-critic-tp2 | PASS | 959 | 86.0 | 2249 | 0 | `0/gradient/model.layers.26.input_layernorm.weight` (0.59) | passed | no tensor over its bound |
| megatron-bf16-critic-tp4 | FAIL | 890 | 43.1 | 2281 | 2 | `0/gradient/model.layers.12.self_attn.k_norm.weight` (1.36) | failed | 0 explained, 0 not explained, 2 rule n/a |
| deepspeed-fp32-actor-tp2 | PASS | 1169 | 66.1 | 2492 | 0 | `0/update/model.layers.8.input_layernorm.weight` (0.82) | passed | no tensor over its bound |
| deepspeed-fp32-actor-tp4 | FAIL | 1148 | 35.6 | 2439 | 1 | `0/update/model.layers.17.post_attention_layernorm.weight` (2.29) | passed | 1 explained, 0 not explained, 0 rule n/a |
| deepspeed-fp32-critic-tp2 | FAIL | 1085 | 61.3 | 2255 | 5 | `0/update/model.layers.29.input_layernorm.weight` (2.38) | failed | 3 explained, 0 not explained, 2 rule n/a |
| deepspeed-fp32-critic-tp4 | FAIL | 1075 | 33.1 | 2292 | 4 | `0/update/model.layers.29.input_layernorm.weight` (2.38) | failed | 2 explained, 1 not explained, 1 rule n/a |
| deepspeed-bf16-actor-tp4 | FAIL | 1001 | 53.7 | 2450 | 1 | `0/loss` (1.36) | failed | 0 explained, 0 not explained, 1 rule n/a |
| deepspeed-bf16-critic-tp4 | FAIL | 1016 | 49.6 | 2250 | 2 | `0/gradient/model.layers.12.self_attn.k_norm.weight` (1.36) | failed | 0 explained, 0 not explained, 2 rule n/a |
| megatron-fp32-actor-tp-comparison | FAIL | 2469 | - | 2469 | 1 | `0/update/model.layers.17.post_attention_layernorm.weight` (1.59) | failed | 0 explained, 0 not explained, 1 rule n/a |
| megatron-fp32-critic-tp-comparison | FAIL | 2298 | - | 2298 | 6 | `0/update/model.layers.6.mlp.gate_proj.weight` (1.33) | failed | 0 explained, 0 not explained, 6 rule n/a |
| megatron-bf16-critic-tp-comparison | FAIL | 2234 | - | 2234 | 10 | `1/update/model.layers.0.input_layernorm.weight` (610.35) | failed | 0 explained, 0 not explained, 10 rule n/a |
| deepspeed-fp32-actor-tp-comparison | FAIL | 2482 | - | 2482 | 1 | `0/update/model.layers.17.post_attention_layernorm.weight` (1.59) | failed | 0 explained, 0 not explained, 1 rule n/a |
| deepspeed-fp32-critic-tp-comparison | FAIL | 2242 | - | 2242 | 6 | `0/update/model.layers.6.mlp.gate_proj.weight` (1.33) | failed | 0 explained, 0 not explained, 6 rule n/a |
| megatron-tiny | PASS (rc 0) | 139 | - | - | - | - | - | - |
| deepspeed-tiny | PASS (rc 0) | 78 | - | - | - | - | - | - |

## Deviations and notes

- Step 3 used handoff `b912aab86` (the self-test's file modes only; runner, summary script and README unchanged), default
  `MIN_FREE_GB` and caps (CAP_TOTAL 20 h), one step on node-a with 4 H100 and 256 GB host memory (`launch.txt`).
- Self-test: see the step-2 rows; `MIN_FREE_GB=1` only for the self-test, approved by the coordinator.
- **tiny-GPT, first attempt (step 3): failed on the handoff's argument bug, not a GPU result.** Both steps exited rc 1
  after 13 s / 12 s, before any GPU work, with (`not-green/megatron-tiny-attempt1/megatron-tiny.log`, line 11):
  `check_tp_ppo_rollout.py: error: unrecognized arguments: --actor-tp 2`. The runner of `b912aab86` passed `--actor-tp 2`,
  which `check_tp_ppo_rollout` at `c54fe2fb` does not define. The handoff fix `9e924db0f` drops the flag.
- **tiny-GPT rerun (step 4), handoff `9e924db0f`** (README "Tiny-GPT rerun after the 2026-12-16 step-3 run"): the first
  attempts' `<name>.log/.rc/.seconds` moved to `not-green/<name>-attempt1/`, the first summary files and `DONE` to
  `not-green/summary-attempt1/` (moved, not deleted); self-test PASS; then the same step-3 command on the same result
  directory, node-a, 4 H100 (all idle before, `step4/gpus-before.txt`). Every finished step logged `skip` (31); only the two
  tiny-GPT steps ran: `PASS megatron: Actor TP=2, Critic TP=1, two complete PPO rounds` (rc 0, 139 s) and
  `PASS deepspeed: Actor TP=2, Critic TP=1, two complete PPO rounds` (rc 0, 78 s). `<src>` stayed at `c54fe2fb`, clean, `_C`
  not rebuilt.
- No other rerun; no infrastructure failure. No `*.pt` committed; every tensor the runner kept stays on disk until
  the PR author confirms.
- Redacted: hostnames (node-a), paths (`<PATH>`), job ids (`<JOB>`), GPU UUIDs, PCI bus ids and serial numbers.
