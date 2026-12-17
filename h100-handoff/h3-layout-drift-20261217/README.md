# H100 handoff: where the H3 layout drift starts (2026-12-17)

## Why

RFC #420 (MiniMax-H3). The shared trajectory contract on H100 (results `5149ce8b2`) found:
- `candidate_strict`: the request alone and the request as row 1 of a batch of two are bitwise equal at all 30 steps.
- `provider` and `candidate`: the two layouts differ from step 0, with step-0 velocity rel-L2 0.17-0.20.

On B200 the same comparison gives about 4e-7. This probe finds where the H100 difference starts.

`probe_layout.py` runs the contract tool's step-0 forward (same seed, sigma grids and inputs; it checks this against the
adapter itself). It compares three layouts:
- `single`: the request alone;
- `batched`: an unrelated request in row 0, as in the contract;
- `batched_dup`: the request itself in row 0. This separates batch size from row content.

Per configuration it reports:
- whether the velocities are bitwise equal, and their rel-L2;
- every captured module in forward order (boundary rows, 2 refiner blocks, 50 transformer blocks) with equal / rel-L2 /
  max-abs, and the first module that differs;
- the CUDA kernel names of the single and the batched forward, and the names found in only one of them.

Configurations:
- `provider`, `candidate`, `candidate_strict`;
- on SM90, for each of the 8 strict boundary rows:
  - `leave_one_native:<row>`: strict with that row left native;
  - `only_one_strict:<row>`: only that row strict.

These show which boundary row breaks layout invariance.

**Code.** `<RLK>` is RL-Kernel at this handoff's own commit. Its parent `198766dcb` is the trajectory-contract code
(`e22b71859` plus the FP32-reference stage). The probe is in the commit, so check out the commit itself.

**Environment.** As in the trajectory-contract handoff: the H3 environment of the earlier H3 full-model rounds. Nothing
is installed. vLLM-Omni is not needed; the overlay only supplies `accelerate`.

| Placeholder | What |
|---|---|
| `<PY>` | Python of the torch 2.13.0+cu130 environment |
| `<CKPT>` | the pinned `MiniMax-H3@42ed227` checkpoint (`<CKPT>/transformer`, 14 shards) |
| `<WEIGHTS>` | the extracted weights directory `RL_KERNEL_H3_WEIGHTS` points at |
| `<PROVIDER>` | diffusers at `f53d552036a0d1bd5570782a39cd40cfabf112bc`, clean |
| `<OVERLAY>` | the overlay directory with `accelerate` (empty is fine if `accelerate` is in `<PY>`) |

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **build** | `setup.py build_ext --inplace` with `RL_KERNEL_H3_STRICT=1`, environment record | 1 H100 | 30 min |
| **probe** | 19 configurations × 3 layouts, one step-0 forward each, plus 6 profiled forwards | 1 idle H100 80 GB | 30 min |

On B200 the probe took 55 s after a load of a few minutes.

## Run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-layout-drift-20261217
git worktree add --detach <RLK> FETCH_HEAD
git -C <RLK> log -2 --format='%h %s'      # expect this handoff, then 198766dcb "fix(h3): free the bf16 model ..."
mkdir -p <OUT>
cp <RLK>/h100-handoff/h3-layout-drift-20261217/run.sh <OUT>/run.sh
A="<RLK> <CKPT> <WEIGHTS> <PROVIDER> <OVERLAY> <PY> <OUT>"
CUDA_VISIBLE_DEVICES=0 bash <OUT>/run.sh $A build
CUDA_VISIBLE_DEVICES=0 bash <OUT>/run.sh $A probe
```

If the trajectory-contract worktree is still built, a new build is still needed: this is a new worktree.

## Pass criteria

This is a diagnostic. The run passes if:
- `probe-layout.json` exists and `not_run` is empty (it is SM90);
- `adapter_equivalence` is `true` for all four entries;
- every configuration has `repeat_equal == true` and no `error`.

These are the results; report them as they come:
- **`provider`, `candidate`:** `batched.first_differing_module` and the modules after it (rel-L2), `batched_dup` the same,
  and `kernels.only_single` / `kernels.only_batched`.
- **`candidate_strict`:** `batched.velocity_equal` must be `true` for both streams, as in the contract run. If not,
  report it.
- **`leave_one_native:*` and `only_one_strict:*`:** for each, `batched.velocity_equal` and `first_differing_module`.

B200 reference (2026-12-17, torch 2.13.0+cu130; the strict configurations are SM90-only and NOT RUN there):

| Configuration | batched velocity rel-L2 (video / audio) | Modules that differ | batched_dup |
|---|---|---|---|
| provider | 3.5e-7 / 4.7e-7 | only `proj_out` (4.3e-7), `audio_proj_out` (5.9e-7) | same modules |
| candidate | 3.6e-7 / 4.4e-7 | only `proj_out` (4.1e-7), `audio_proj_out` (6.0e-7) | same modules |

On B200 every block and refiner output is bitwise equal across layouts. Only the FP32 output projections differ: the
batched forward picks a different GEMM kernel (`cutlass_80_simt_sgemm_*` tile, cuBLASLt split-K). The H100 drift is
about 5 orders of magnitude larger, so it should start earlier.

## Rules

- The tree must be clean before and after. `run.sh` checks it.
- The GPU must be idle at the start.
- Report failures as they are: keep the logs, change nothing. A failed check is a result.
- One rerun at most, and only for a start-up failure outside the checks (out of memory at load, a node fault).
- Push only the results branch `handoff/h100-h3-layout-drift-results-20261217`. It holds `<OUT>/*.txt`, `<OUT>/*.log`
  and `<OUT>/probe-layout.json` (about 150 KB, no tensors, no weights).
- Redaction: nothing pushed may contain host names, node numbers, job ids, user names, absolute paths, IP addresses,
  PCI ids or GPU UUIDs. Replace absolute paths with `<RLK>`, `<CKPT>`, `<OUT>` or `<HOME>`.
- Commit with `git commit -s`. No AI attribution lines.
