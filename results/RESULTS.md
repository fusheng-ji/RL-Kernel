# H100 results: RFC #954 rows 07 + 04, Qwen3.8-27B fixtures and operator trace (handoff `02c6f31e8`, code `acb8fe788`), 2026-12-17

One NVIDIA H100 (capability (9, 0)) on node-a, 16 cores, step memory 96 GB; README `run.sh` unchanged, about 4 min. Environment
the H100 RL-Kernel environment (torch 2.13.0+cu130), transformers 5.17.0 (has `qwen3_5`), safetensors 0.8.0; nothing installed, nothing compiled.
No rerun. Local commit only (the coordinator said not to push from here).

**Checkpoint.** `Qwen/Qwen3.8-27B` at `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, no local copy, so downloaded on the login node
into a new directory, without a token. Deviation: with `hf` 1.33 (huggingface_hub 1.33.0) the README command treats the shard
patterns as file names and ignores `--include` (`download.log`), so it fetched the 5 shards but not `model.safetensors.index.json`;
that one file was fetched separately at the same revision (`download-index.log`). Every slice tensor is hashed against the
committed record (S1, S2), so a wrong copy would fail.

| Step | Result |
|---|---|
| S0 | `env rc=0`; capability (9, 0); `tree-before.txt` and `tree-after.txt` empty |
| S1 | **54 passed, 0 skipped, 0 failed**, 0 errors (60.4 s; 2 warnings) |
| S2 materialize | `materialize_l4 rc=0` (56 tensors verified), `materialize_l8 rc=0` (109 tensors verified) |
| S2 trace | `trace_l4 rc=0`: records=290, families=13, `absent_sites=0 unexpected=0`; `trace_l8 rc=0`: records=565, families=13, `absent_sites=0 unexpected=0` |
| S2 strict | `strict_l4 rc=1`, `strict_l8 rc=1`, both `OperatorTraceError` (expected): 290 / 565 problems, each "missing accumulator, split_policy" |

transformers prints that `causal_conv1d` and `flash-linear-attention` are not installed and uses its reference PyTorch paths
(`S2/trace_*.txt`); not installed, as the README says.
