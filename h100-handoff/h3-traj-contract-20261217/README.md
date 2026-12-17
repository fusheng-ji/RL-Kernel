# H100 handoff: shared trajectory contract on the full MiniMax-H3, strict arm (2026-12-17)

## Why

RFC #420 (MiniMax-H3). A shared denoising-trajectory contract (`rl_engine/contracts/trajectory/`) replaces the per-model
recorders. The new tool `tools/validation/models/h3_trajectory_contract.py` runs the full 33B H3 transformer as a
30-step Euler ODE sampler over the H3 reference sigma grids. The grids are video shift 12 and audio shift 3, with
per-modality timesteps `t = 1 - sigma`. The tool checks the run with the shared contract:

- **repeat**: a same-process repeat, which must be bitwise equal.
- **layout replay**: the request is replayed alone and as row 1 of a batch of two, in both modes:
  - **forced**: every step gets the reference state;
  - **free-running**: errors propagate from step to step.
- **two negative controls**, which must be caught:
  - a one-ulp velocity change at step 10;
  - a wrong audio sigma grid.
- **digest identity** with the H3 trajectory recorder.
- **fresh-process re-capture** of each reference.

The `candidate_strict` arm (RL-Kernel candidate ops plus the strict boundary rows) cannot run on B200: the video
projection rows bound by `strict_boundaries` accept only cc == (9, 0). B200 ran the `provider` and `candidate` arms.
This run gives the strict arm on H100, and the other two arms on H100 for cross-hardware comparison.

**Code.** `<RLK>` is RL-Kernel at the parent of this handoff's commit, `e22b71859`. That is `test-h3` `29d453c0b` plus
two commits: the shared contract, and the live H3 adapter with the tool.

**Environment.** Use the H3 environment of the earlier H3 full-model rounds (review-followup 2026-11-05). Nothing is
installed.

| Placeholder | What |
|---|---|
| `<PY>` | Python of the torch 2.13.0+cu130 environment |
| `<CKPT>` | the pinned `MiniMax-H3@42ed227` checkpoint (`<CKPT>/transformer`, 14 shards) |
| `<WEIGHTS>` | the extracted weights directory `RL_KERNEL_H3_WEIGHTS` points at |
| `<PROVIDER>` | diffusers at `f53d552036a0d1bd5570782a39cd40cfabf112bc`, clean |
| `<OVERLAY>`, `<VLLM_OMNI>` | as before (vLLM-Omni `12e92800`) |

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **build** | `setup.py build_ext --inplace` with `RL_KERNEL_H3_STRICT=1`, environment record | 1 H100 | 30 min |
| **contract** | three arms, 30 steps each | 1 idle H100 80 GB | 90 min |
| **fresh** | new process: re-capture the three references and compare with the saved ones | same GPU | 45 min |

## Run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-traj-contract-20261217
git worktree add --detach <RLK> FETCH_HEAD~1
git -C <RLK> log -1 --format='%H %s'      # expect e22b71859…, "feat(h3): live H3 adapter for the shared trajectory contract"
mkdir -p <OUT>
git show FETCH_HEAD:h100-handoff/h3-traj-contract-20261217/run.sh > <OUT>/run.sh
A="<RLK> <CKPT> <WEIGHTS> <PROVIDER> <OVERLAY> <VLLM_OMNI> <PY> <OUT>"
CUDA_VISIBLE_DEVICES=0 bash <OUT>/run.sh $A build
CUDA_VISIBLE_DEVICES=0 bash <OUT>/run.sh $A contract
CUDA_VISIBLE_DEVICES=0 bash <OUT>/run.sh $A fresh
```

## Expected results

From `<OUT>/contract/report.json` and `<OUT>/contract/fresh-process.json`.

**Every arm:**
- `repeat.verdict == "pass"`.
- `neg_perturb.verdict == "fail"` with `first_divergence.step == 10`, `boundary == "velocity"`.
- `neg_grid.verdict == "fail"` with reason `input mismatch: sigma grids differ`.
- All three `legacy_digests` flags are `true`.
- `fresh_process.artifact_sha256_equal == true` and `fresh_process.verdict == "pass"`.

**`candidate_strict`:**
- `batched_forced.verdict == "pass"` and `batched_free_running.verdict == "pass"`, so the layouts are bitwise equal at
  every step.
- No `dispatch ... differs from declared` reason.

**`provider` and `candidate`:** report the batched verdicts as they come. The candidate arm uses the provider's
boundary rows here, so its layouts are not expected to be bitwise equal.

B200 reference (job of 2026-12-17, torch 2.13.0+cu130, 19.6 min including the build):

| Arm | repeat | batched forced | batched free-running | neg_perturb | neg_grid | fresh process | 30-step capture |
|---|---|---|---|---|---|---|---|
| provider | pass, 0/120 differ | fail at step 0 velocity.video, 120/120 differ, max state rel-L2 1.3e-7 | fail at step 0, max state rel-L2 1.6e-7 | fail at step 10 velocity.video | input mismatch | sha equal, pass | 2.0 s |
| candidate | pass, 0/120 differ | fail at step 0 velocity.video, 120/120 differ, max state rel-L2 1.4e-7 | fail at step 0, max state rel-L2 1.6e-7 | fail at step 10 velocity.video | input mismatch | sha equal, pass | 10.0 s |
| candidate_strict | NOT RUN (SM90-only rows) | | | | | | |

`legacy_digests` was all `true` on both arms. `candidate_vs_provider`, the reference against the reference, first
differs at step 0 velocity.video with `max_abs` 0.68 and rel-L2 0.12. The final state rel-L2 maximum is 0.09 for video
and 0.06 for audio. Report the H100 value of the same field; it is not a pass/fail item.

Record from the logs:
- the backends that the `candidate_strict` dispatch witness names (`report.json`, the arm's `reference` profile);
- the capture seconds per arm.

## Rules

- The tree must be clean before and after. `run.sh` checks it.
- The GPU must be idle at the start.
- Report failures as they are: keep the logs, change nothing, do not loosen a check. A failed verdict is a result.
- One rerun at most, and only for a start-up failure outside the checks (out of memory at load, a node fault).
- Push only the results branch `handoff/h100-h3-traj-contract-results-20261217`. It holds:
  - `<OUT>/*.txt` and `<OUT>/*.log`;
  - `<OUT>/contract/*.json` and `<OUT>/contract/*.safetensors`, which are sampler states and velocities of the
    tiny packed fixture (about 2 MB in all, no weights).
- Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<CKPT>`, `<OUT>` or `<HOME>`. `pip-freeze.txt` may name
  local paths: mask them.
- Commit with `git commit -s`. No AI attribution lines.
