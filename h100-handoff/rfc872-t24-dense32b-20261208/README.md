# RFC #872 task 24 on H100: strict kernels at Qwen3-32B shapes (SM90 unit checks)

Task 24 asks whether the strict path carries over to a ~30B Dense model. Qwen3-32B has the 8B's operators with larger shapes: hidden 5,120, an intermediate shard of 6,400 per rank at TP4, and 16 Q / 2 KV heads per rank at TP4 (GQA ratio 8; the 8B has ratio 4). This package runs the SM90-only checks that B200 cannot run. All of them are unit tests on one node; there is no model, no AReaL and no checkpoint.

## Branches

| branch | base | content |
|---|---|---|
| `handoff/h100-rfc872-t24-dense32b-20261208` (this one) | `799e2b9c7` = RL-Align/RL-Kernel#985 head | this directory + one new test file, `tests/backends/cuda/test_strict_decode_matches_training_gqa.py` |
| `handoff/h100-rfc872-t24-dense32b-results-20261208` | the tip of this branch | expected back: `h100-handoff/rfc872-t24-dense32b-20261208/results/`, fast-forward only |

## Stages

One H100 node (4 GPUs) of the 2 × 4 allocation; the other node is not used. `t24_run.sh` runs all stages in one `srun` step on the job's first node. Each stage has its own cap; a failed stage does not stop the next.

| stage | what | GPUs | cap | gate |
|---|---|---:|---:|---|
| S0 | tree check (contains `799e2b9c7`, clean), SM90 check, `rl_engine._C` built in this tree for sm90, `_C` loaded from this tree | 1 | 30 min | `S0 OK` in `status.txt` |
| S1 | #985's strict FFN canonical-fusion tests, run with `CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1` (the cuBLASLt no-split-K startup contract; `t24_run.sh` sets both for S1 only): `test_canonical_column_fusion.py` (24 cases) and `test_canonical_backward_fusion.py` (54 cases), the Qwen3-8B and Qwen3-32B TP4 shards side by side | 1 | 30 min | all 78 pass (bitwise). An 8B pass with a 32B fail points at the shape, not the environment |
| S2 | strict paged decode row vs training forward row (`test_strict_decode_matches_training_gqa.py`, 72 cases): heads (8, 2) = 8B TP4 control, (16, 2) = 32B TP4, (8, 1) = 32B TP8; KV lengths 513 / 2,049 / 4,097; batch 1 / 4; small query tile on / off; training row from the bshd launch and from the packed varlen launch of the round-1 trainer | 1 | 30 min | control (8, 2) all pass; then ratio 8 all pass = PASS, any ratio-8 fail = gap confirmed. Control fail = INCONCLUSIVE (setup does not model the contract) |
| S3 | #985's arena capacity test at 32B message sizes (80 / 160 MiB) | 4 | 15 min | pass |

Expected time: build 1–2 min with `ninja` on PATH (15 min without), S1 < 5 min, S2 5–10 min (FA4 CuTe JIT compiles once per shape), S3 < 2 min. **Total about 20 min with ninja, 35 min without. Ask for a 1 h slot; cap 1.5 h.** If time is short, S1 alone answers #985's open row.

**S1-only rerun** (round 1 ran S1 without the cuBLASLt variables: 78 failed before any comparison; S0, S2, S3 passed): `T24_STAGES=S1 bash t24_run.sh <JOB>` into a new `T24_OUT`. It rebuilds `_C` (S0, ~2 min with ninja), then runs S1 (~1 min). `SUMMARY.txt` then gates S1 only and says `(selected: S1)`. Results go back on `handoff/h100-rfc872-t24-dense32b-results-r2-20261208`, from the tip of this branch.

## Step 0: prepare (login node, no GPU)

1. Check out this branch on the shared filesystem (a fresh clone or worktree, never a tree installed with `pip install -e`):
   ```bash
   git clone -b handoff/h100-rfc872-t24-dense32b-20261208 https://github.com/fusheng-ji/RL-Kernel.git "$T24_OUT/tree"
   ```
2. Set, and keep for the whole run: `AREAL_BUNDLE` and `T24_BUNDLE_SCRIPTS` (the bundle of the task 22 A/B; `T24_BUNDLE_SCRIPTS` is the directory holding its `cluster_env.sh`), and `T24_OUT`, a new output root on the shared filesystem (not under the home quota).
3. The bundle must provide `flash_attn.cute.interface` (FA4 CuTe) and `pytest`; the task 22 A/B ran both from it. Put `ninja` on PATH if the bundle has none.

## Step 1: run (in the allocation)

```bash
cd "$T24_OUT/tree/h100-handoff/rfc872-t24-dense32b-20261208"
bash t24_run.sh <JOB>              # all stages; T24_STAGES=S1 for S1 only
cat "$T24_OUT/status.txt" "$T24_OUT/SUMMARY.txt"
```

The build runs on the H100 node: `setup.py` compiles only for the visible GPU architecture.

## Step 2: results (expected back)

```bash
bash t24_collect.sh            # copies into ./results/, redacts, prints REDACTION OK
git switch -c handoff/h100-rfc872-t24-dense32b-results-20261208
git add results && git commit -s -m "results: RFC #872 task 24 SM90 checks at Qwen3-32B shapes"
```

`results/` holds: `status.txt`, `SUMMARY.txt` (per stage and per shape group, gates), `build/build-check.txt` (tree, GPU, torch/CUDA, FA4 location, `_C` sha256), `build/build-tail.log`, and `stages/<stage>.{log,xml,env}` (pytest output, JUnit, and the variables the stage added). `t24_collect.sh` replaces user, group, host, home, tree, bundle and output paths, IPs and GPU UUIDs with placeholders (`<USER>`, `<GROUP>`, `node-a`, `<HOME>`, `<WORK>`, `<TREE>`, `<BUNDLE>`, `<T24_OUT>`, `<IP>`, `<GPU-UUID>`; written `&lt;…&gt;` in the `.xml` files so they stay valid XML), checks that each `.xml` parses, and stops if any path remains. Check once more by eye before pushing; no job ids, no node names. Commit with `git commit -s`, without AI attribution. Push fast-forward only, never force.

## Pitfalls

- S1 fails closed with `cublaslt_nosplitk requires CUBLAS_WORKSPACE_CONFIG=:16:8` (or `CUBLASLT_WORKSPACE_SIZE=1`) if a stage starts without them; `stages/S1-ffn-fusion.env` shows what the stage set.
- If S0 reports `_C not loaded from this tree`, an editable install shadows this tree: unset `PYTHONPATH` additions from the bundle, or run from a fresh shell.
- `CUDA_HOME` exported by the shell can pick the wrong toolkit for the build; `t24_run.sh` unsets it before sourcing the bundle.
- If S3 hangs (it spawns 4 processes), cancel only the `t24_run` step, keep `stages/S3-capacity.log`, report.
- S2 is new here. If it errors (not fails) on an API detail, report the log; S1 and S3 are independent of it.
