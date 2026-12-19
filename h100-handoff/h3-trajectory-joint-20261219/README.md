# H100 handoff: H3 trajectory tools, strict arms and the corrected step direction (2026-12-19)

## Why

RFC #420 (MiniMax-H3). The parent commit adds four pieces on top of the live H3 trajectory contract: consistency tiers,
the step-0 ratio gate with versioned recompute, FP8 block linears, and a trajectory-gated kernel evaluator. All of it
ran on one B200. This run is for what B200 cannot show:

- **The strict arms.** The strict boundary rows accept only SM90, so `candidate_strict` and `rlkernel_strict` are
  NOT RUN on B200.
- **The corrected H3 path.** H3's velocity points to the data (`x0 = x + sigma v`), so an Euler step adds
  `(sigma - sigma') v`. The earlier H100 rounds of the trajectory contract (`5149ce8b2`) and of the dual-trajectory tool
  stepped the other way, and the dual tool also passed a wrong timestep. Their step-0 numbers stand. The
  later steps were off the H3 path and are measured again here.
- **FP8 on SM90.** That path compiles but has never run.

## Setup

`<RLK>` is this handoff's own commit. Use the H3 environment of the 2026-12-17 trajectory-contract round. Nothing is
installed into it, and vLLM-Omni is not needed.

| Variable | What |
|---|---|
| `RLK` | the checkout made below |
| `PY` | Python of the torch 2.13.0+cu130, Triton 3.7.1 environment |
| `CKPT` | the pinned `MiniMax-H3@42ed227` checkpoint (`transformer/`, 14 shards) |
| `WEIGHTS` | the extracted weights directory `RL_KERNEL_H3_WEIGHTS` points at |
| `PROVIDER` | diffusers at `f53d552036a0d1bd5570782a39cd40cfabf112bc`, clean |
| `OVERLAY` | a directory with `accelerate`; an empty one is right if `PY` already has it |
| `CUDA_HOME` | a CUDA 13.0 toolkit (DeepGEMM compiles with its `nvcc`) |
| `DEEPGEMM` | only for `fp8`: a directory that holds `deep_gemm` 2.6.1+e21c821, see below |
| `OUT` | a new, empty directory on shared storage, about 30 GB free |
| `LOCAL_TMP` | optional: node-local cache root, default `/tmp` |

**DeepGEMM.** The environment of the DSv4 round (PR #635) has the pinned build for the same torch. Do not add that whole
environment to the path. Make a new directory and link only the package and its metadata into it:

```bash
mkdir <DEEPGEMM> && ln -s <DSV4_ENV>/lib/python3.*/site-packages/deep_gemm* <DEEPGEMM>/
```

If that environment is gone or its Python version differs, leave `DEEPGEMM` unset and run `fp8` anyway. It then records
NOT RUN and stops. Do not set `RL_KERNEL_DEEPGEMM_ALLOW_UNPINNED`.

## Run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-h3-trajectory-joint-20261219
git worktree add --detach <RLK> FETCH_HEAD
git -C <RLK> log -2 --format='%h %s'      # this handoff, then f21362f5b "feat(h3): consistency tiers, ..."
export RLK=... PY=... CKPT=... WEIGHTS=... PROVIDER=... OVERLAY=... CUDA_HOME=... DEEPGEMM=... OUT=...
H=$RLK/h100-handoff/h3-trajectory-joint-20261219
CUDA_VISIBLE_DEVICES=0 bash $H/run.sh build
```

After `build`, the stages are independent. On a 4-GPU node run the four lanes at the same time. On fewer GPUs keep the
priority order.

| Priority | Stage | What | Lane | B200 time |
|---|---|---|---|---|
| | `build` | extension build, environment record, CPU tests | any GPU, first | 3 min |
| 1 | `strict` | 30-step contract on three arms: repeat, batched replay, negative controls, fresh process | GPU 0 | 4 min (2 arms) |
| 2 | `dual` | dual-trajectory tool, seeds 420539, 11, 22, 33, both arms | GPU 0, after `strict` | 7 min (1 arm) |
| 3 | `policy` | step-0 ratio gate, versioned recompute, fresh-process recompute | GPU 1 | 16 min |
| 4 | `tiers` | calibrate this GPU's bounds, seal rollouts, verify all claims | GPU 2 | 13 min |
| 5 | `fp8` | SM90 FP8 tests, 4-step trajectory, log-prob and KL against BF16 | GPU 3 | 5 min |
| 6 | `gate` | the evaluator accepts the hand-written kernel and stops nine bad ones at the declared stage; on H3 it also rejects a one-bit defect | GPU 3, after `fp8` | about 23 min |

Allow twice the B200 time, plus the cold checkpoint load. Peak GPU memory on B200 is 73.5 GiB, in `policy`.

`run.sh` logs every command to `<OUT>/<stage>/` and its exit code and seconds to `<OUT>/rc/<stage>.tsv`. A failed command
does not stop the later ones.

Then, in the same allocation:

```bash
bash $H/run.sh check                       # writes <OUT>/summary.json, prints every gate that does not hold
$PY $H/collect.py $OUT <RESULTS>/results   # redacted copy
```

## What to expect

`check` holds the required gates. The ones that matter most:

- **strict:** `candidate_strict` is bitwise equal for repeat, batched forced, batched free-running and a fresh process,
  over 30 steps. The old direction passed this on 2026-12-17, and the corrected one has not been tried.
- **dual:** `rlkernel_strict` has batched equal to single on all four seeds.
- **policy:** `per_sample_blocks` gives ratio 1 in every batch, the provider's versioned recompute is exact, and every
  negative control is caught.
- **fp8:** repeat, batched replay and replay without the record are bitwise equal, and the altered scale is caught.

Results without an expectation, in `summary.json` under `notes`:

- **The native arms in batches.** On H100 the `provider` and `candidate` layouts already differed by 0.17-0.20 at step 0.
  On B200 it was about 4e-7.
- **g1 `candidate/heads+text`.** On B200 fixing these two rows is enough for ratio 1. On SM90 other rows may
  still depend on the batch. If this row fails, the candidate arm of `n1` fails for the same reason.
- **tiers.** The bounds in the repository hold for SM100 only, so this run calibrates its own. With the H100 drift above, the
  `bounded` claim will be much wider. `over_bounded` may then pass, and `verify` exits 1. That is a result, not a fault.
- **dual, `provider`.** On B200 all 16 tensors differ on every seed, and two seeds jump to about 1 in the last steps.
- **fp8 against BF16.** The fixture has 12 rows and is no quality benchmark.
- **gate.** `isolation` says whether the node allows read-only mounts. The verdicts count either way. Record which it was.

`reference/b200-summary.json` is the same `summary.json` from one B200 with these scripts. Its unmet gates are the
strict ones and `SM90 GPU`. Artifact SHA-256 values are not expected to match across the two GPUs.

NOT in this run: FP32 references (about 135 GB on one GPU), reward, loss and convergence, ROCm.

## Rules

- The tree must be clean before and after, and each GPU idle at the start.
- Report failures as they are. Keep the logs, change nothing, and do not loosen a check.
- One rerun at most, and only for a start-up failure outside the checks (out of memory at load, a node fault). Move the
  stage directory and its `rc` file away first, and say so in the results.
- Push only the results branch `handoff/h100-h3-trajectory-joint-results-20261219`, with the output of `collect.py` and a
  short `RESULTS.md`. If `collect.py` refuses a file, leave that file out and name it. Do not edit the script.
- Nothing pushed may contain host names, node numbers, job ids, user names, user or group ids, absolute paths, IP
  addresses, PCI ids or GPU UUIDs. Name nodes `node-a`, `node-b`.
- Commit with `git commit -s`. No AI attribution lines.
