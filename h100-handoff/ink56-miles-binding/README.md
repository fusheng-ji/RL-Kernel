# H100 handoff: INK-56 Miles training-side strict binding (Inkling-2-Mini)

## Why

RFC #736 INK-56: Miles' TorchTitan trainer (FSDP2 + EP8) runs the RL-Kernel strict operators **without any change
to Miles or TorchTitan files**, and the trainer's selected-token logprobs equal the shared strict model's
`forward_full` bit for bit. That is the training half of the train/rollout bitwise gate. This handoff repeats on
H100 what was run on B200, as supplementary proof that the implementation is not tied to one GPU or one node:

| Stage | Proves | B200 |
|---|---|---|
| **M0** preflight | image, Miles revision, RL-Kernel checkout; the bootstrap seam and the strict package import on SM90; unit tests | n/a (identities recorded in the B200 jobs) |
| **M1** binding check (1 GPU) | Miles model built through the RL-Kernel package in strict mode == `forward_full`, bit for bit (tiny model with backward under v1; real checkpoint under v1 and v2) | code of this branch: 0 bit mismatches on tiny (192 tokens, v1) and on real (8,616 tokens, 2 packed samples, with backward) for v1 (116 s) and v2 (85 s); 670 finite gradients each |
| **M2** EP8 / FSDP2 (2 x 4) | the passthrough package is inert (bitwise equal to native); the strict arm trains under EP8/FSDP2 across two nodes with 48 visits and no fallback per forward; its trainer `old_log_probs` == `forward_full` | one node x 8 B200, `ARITH=v1`, all gates true: passthrough = native on 720,971 selected tokens; strict replay and one real step: 32 forwards on ranks 0-7, 48 visits, no fallback; trainer `old_log_probs` = `forward_full` on all 16 samples (46,592 tokens); `v2` pending |

How strict is turned on (`rl_engine/integrations/common/inkling2_strict_env.py`): both arms run the unchanged
Miles `scripts/run_inkling2_mini.py` with the same arguments; only the environment differs:
`RL_KERNEL_INKLING2_STRICT=1`, `PYTHONPATH` = `<RLK>` and `<RLK>/rl_engine/integrations/orchestrators/miles/titan_bootstrap`
(`scripts/strict_env.sh`). The bootstrap `sitecustomize` makes Miles' `--titan-model-name inkling2` load the
RL-Kernel package and copies the `RL_KERNEL_INKLING2_*` variables into the Ray job's runtime_env. When `<RLK>`
also holds the strict SGLang package, it sets SGLang's `SGLANG_EXTERNAL_MODEL_PACKAGE` to it; without it the rollout
stays native SGLang (M2 checks the trainer only).

**What is not proven here**: the rollout side (SGLang strict binding is a separate handoff), the end-to-end
`validate_pair` gate (that is defined on 8 x B200 only), and speed (the strict attention is the PyTorch
reference, so no timing is a performance result).

## Placeholders and prerequisites

- `<WORK>`: the work directory of the native Miles H100 handoff (`handoff/h100-miles-inkling2-20261126`), shared by
  both nodes. Its H0 and H1 must have passed: `<WORK>/images/miles-inkling2-mini.sqsh`,
  `<WORK>/runs/h0/image_digest.txt`, `<WORK>/models/Inkling-2-Mini-bf16` (BF16 conversion, `bf16 tensors: 1116`),
  `<WORK>/datasets/dapo-math-17k`. Nothing is downloaded or installed by this handoff. Outputs go to `<WORK>/ink56/runs/`.
- `<RLK>`: a clean checkout of `handoff/h100-ink56-miles-binding-20261204` (this branch). It holds this folder, the
  Miles binding (up to `346f5bdab`) and the strict model package `rl_engine/models/inkling2/strict` (merged from the
  strict-model branch at `22e79b61e`, which pins the rounding of its bit-identical Triton ops so they no longer depend
  on the Triton version). M0 checks that the code is exactly what the B200 dry run below ran:
  `git rev-parse HEAD:rl_engine` = `651bc1ff5e0ad2411e1aa7b96f451df24a807311` and `git rev-parse HEAD:tests` =
  `aecc05256e5db0190482ff723fc5fa6acc22d448` (later commits touch only this folder). Do not edit
  `<RLK>` while a stage runs.
- `<THIS_DIR>`: `<RLK>/h100-handoff/ink56-miles-binding`.
- `<PART>`, `<ACCOUNT>`: your Slurm partition and account. Job names stay `exp`.

```bash
SB="sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/ink56/jobs/exp-%j.out"
mkdir -p <WORK>/ink56/jobs
```

Arithmetic contract: `RL_KERNEL_INKLING2_ARITH=v2` by default (`scripts/strict_env.sh`): row-independent BF16
tensor-core GEMM, Triton relative attention, Triton MoE with the INK-28 FP32 slot-order merge, WS1 packed
convolution and fused softcap logprob. M1 also checks `v1` (FP32-FFMA det GEMM tile, PyTorch reference attention and
MoE). v1 and v2 give different bits; each must match `forward_full` of the same version bit for bit. The v2 kernels
need the released geometry (head_dim 128, d_rel 16), so the tiny random model runs under v1 only.

No `pip install` anywhere: everything runs in the Miles image with `<RLK>` on `PYTHONPATH`. `rl_engine._C` is not
needed (all strict operators are Triton or PyTorch); the log line `Core binary extension (_C) unavailable` is
expected. Triton compiles for SM90 on first use into each run's `triton/` cache.

## Rules

- **Unmodified software.** Change no file in the image, in `<RLK>` or in this folder. Pass only the arguments written here.
- **Idle, exclusive hardware** for M2 (`--exclusive`, both nodes; the Miles launcher kills SGLang / Ray / redis).
- **Failures are results.** Never change a script, a bound or a config to make a stage pass. Move a failed run
  unchanged to `not-green-attempts/<stage>-<TAG>/` and rerun only with a new `TAG`. An out-of-memory error is a
  result: report it.
- **Never relax a security setting.** Stop and report instead.
- Push only the results branch (below). No PR, no comment.

## Running M0 / M1 inside a multi-GPU step (preferred when single-GPU slots are scarce)

M0 and M1 need one GPU each. Instead of `run_1gpu.sbatch`, they can run inside a 1 x 4 (or 2 x 4) step that already
runs the Miles image (pyxis then exposes all of the step's GPUs), each pinned to one GPU with `scripts/in_step.sh`.
No `--overlap` step is needed, and several stages may run in parallel, one per GPU (M1 peaks at about 58 GiB: never
two stages on one GPU). Inside the container, with `<WORK>`, `<THIS_DIR>` and `<RLK>` mounted:

```bash
WORK=<WORK> THIS=<THIS_DIR> RLK=<RLK> TAG=r1 bash <THIS_DIR>/scripts/in_step.sh 1 <THIS_DIR>/scripts/m0_preflight.sh
WORK=<WORK> THIS=<THIS_DIR> RLK=<RLK> TAG=r1 bash <THIS_DIR>/scripts/in_step.sh 2 <THIS_DIR>/scripts/m1_binding.sh
```

The first argument is the physical GPU index as `nvidia-smi` numbers it. `in_step.sh` sets
`CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<gpu>` (so CUDA's device 0 is the card `nvidia-smi -i <gpu>`
shows) and starts the stage only if torch then sees exactly one GPU and that pinned GPU, and only that one, holds
no compute process and less than 1 GiB (`pinned_gpu.txt`). Otherwise it exits 96 without running anything: wait
and rerun with a new `TAG`. The other GPUs of the step may be busy. Outputs, gates and everything else are the same
as with `run_1gpu.sbatch`. M2 still needs its own exclusive 2 x 4 allocation (`run_stage.sbatch`).

B200 dry run of this path (2026-12-04, Miles image, fresh clone of this branch at `d588d12ee`): one 2-GPU step, M0
then M1 pinned to GPU 1 with `in_step.sh`. torch saw one device, the same card as `nvidia-smi -i 1` (PCI bus
`D1:00.0`), idle before each stage; M0 all lines as expected, `pytest rc=0`; M1 tiny 0 / 192 tokens, real 0 / 8,616
tokens under v1 and v2, peaks 58.4 GiB (Miles phase) and 51.3 / 50.5 GiB (strict phase, v1 / v2).

## M0. Preflight (1 GPU, ~10 min, ask 30 min)

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=r1 --time=00:30:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/m0_preflight.sh
```

Pass (`<WORK>/ink56/runs/m0_preflight-<TAG>/`):
- `identity.txt`: `image_digest` equals `image_digest_expected`; `miles` equals `miles_expected`
  (`1e1d3fe833fcd79c072c35149a56937536492559`); `miles_status []` and `rlk_status []`; `gpu NVIDIA H100 ... sm90`;
  `b200-rollout0.pt` sha256 `fcc7356b809b16261c58fcaaf16855549f8611f7bef821ed07a6984787415eff`;
  `rlk_rl_engine_tree` and `rlk_tests_tree` equal their `_expected` lines. Report the SGLang status line as it is.
  (The git calls on `<RLK>` pass `-c safe.directory=<RLK>` for that command only: the container's remapped root
  does not own the mounted checkout. No global or node setting changes.)
- `seam.txt`: roots start with `rl_engine.integrations.orchestrators.miles.titan_models`; package
  `rl_engine.integrations.orchestrators.miles.titan_models.inkling2`; `train_env_vars forwards strict env: True`;
  `strict package available: True`.
- `pytest.log`: `pytest rc=0`.

Stop and report if any line differs.

## M1. Binding check (1 GPU, ~45 min, ask 1 h 30 min)

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=r1 --time=01:30:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/m1_binding.sh
```

Pass (`<WORK>/ink56/runs/m1_binding-<TAG>/`), same gates as B200:
- `tiny.json` (v1): `bit_mismatches` 0; every call `grad_mode_bit_mismatches` 0 and `grad_nonfinite` 0.
- `real_v1.json` and `real_v2.json`: `bit_mismatches` 0 over the 2 calls (2 x 4,308 scored tokens); `nonfinite` 0;
  `ops` has no value starting with `native:`; in `real_v2.json` the `dense_linear`, `attention` and `experts` ops
  are the Triton tensor-core kernels (`inkling2_rowwise_tc_gemm`, `inkling2_attention`, `moe_triton.grouped`).

H100 difference: B200 ran the real check in one process, with backward. Both 50 GB models plus gradients do not
fit 80 GB, so M1 runs the Miles model and the strict model in two processes (`m1_two_phase.py`), one sample per
call, without autograd; the gradient path is checked on the tiny model and under training in M2.

B200 dry run of exactly these scripts, from a fresh clone of this branch at `68cd65419` (2026-12-04, one B200,
stand-in `<WORK>`, inside the Miles image: torch 2.14.1+cu130, Triton 3.8.0): M0 all lines as expected, including
both tree pins, `pytest rc=0` (49 passed); M1 tiny 0 / 192 tokens (v1); real 0 / 8,616 tokens under v1 and under v2,
no `native:` group; peak GPU memory 58.4 GiB (Miles phase) and 51.3 / 50.5 GiB (strict phase, v1 / v2). On H100
report both peaks of each real check (`real_v1.json`, `real_v2.json`: `miles_peak_gib`, `strict_peak_gib`).

## M2. EP8 / FSDP2 on two nodes (2 x 4 H100, ~2 h, ask 5 h)

Runs under `ARITH=v2`. The B200 single-node version of these stages passed under v1 (all gates; table above; code
of the first revision of this branch, with the corrected `miles_strict_parity` for the parity row); under v2 it had
not finished when this revision was written. Report M2 as it comes out.

**Not run anywhere in this two-node form.** The launch layer is the native Miles H100 one (which ran H2 to H5 on
these nodes); the stage logic is the one of the B200 single-node EP8 run.

Same NCCL setting as the native Miles H100 runs (`NCCL_P2P_PXN_LEVEL=0`, found in that handoff's round 4):

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=r1,NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0 --time=05:00:00 <THIS_DIR>/scripts/run_stage.sbatch <THIS_DIR>/scripts/m2_ep8.sh
```

Six runs in one allocation (`m2_ep8.sh` header); all trainer-only replays use the B200 rollout
`reference/b200-rollout0.pt` (256 samples) or its first 16 samples. The script ends with `m2_gates.py`, which writes
`gates.json` and prints:

| gate | pass when |
|---|---|
| `pass_bitwise_equal_native` | `old_log_probs` and `train_log_probs` of `pass` and `native`: 0 bit mismatches |
| `bound16_ok` | strict replay: train rc 0, a trainer ` - step 0: {` line, finite loss; readback from ranks 0-7, every forward `logical_visits` 48, complete, `fallback_free` |
| `bound_real_ok` | the same for one real GRPO step (rollout by native SGLang) |
| `bound16_finite` | no NaN in the strict arm's dumped logprobs |
| `parity_bitwise` | `parity_bound16.json`: trainer `old_log_probs` vs `forward_full`, 0 bit mismatches (16 samples) |

`all_gates True` is green. `native16_vs_bound16` (native vs strict logprob gap) is informational, as on B200.

H100 differences, and why the comparison is still valid:
- **Two nodes, external Ray.** `node_entry.sh` starts Ray on both nodes *without* the strict variables (it records
  and unsets them, `strict_env_at_ray_start_node*.txt`); each strict run sets them for its own job, and the
  bootstrap carries them into the job's runtime_env. If a strict run's readback is empty, the switch did not reach
  the trainer actors: that is a red result (the gate catches it), not a reason to start Ray with the variables.
- **Recipe arguments.** `scripts/run_inkling2_mini.py` is not changed, so `recipe_sha256` (the hash of that file) is
  the B200 one. The launch passes what the native Miles H100 runs needed: `ScriptArgs(num_nodes=2,
  num_gpus_per_node=4)`, then `--expert-model-parallel-size 8 --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static 0.80` through `extra_args` (last flag wins). Every arm of M2 gets the same
  deviations (`launch_env.txt` in each run), so each comparison is within one configuration. These are deviations
  from the recipe; the formal INK-66 gate stays 8 x B200.
- **The 16-sample slice** (`--rollout-batch-size 2 --global-batch-size 16`) is the same as on B200: the reference
  strict attention is slow, so the strict arms use 16 samples.
- **Memory.** The strict reference attention needs more activation memory than flex attention. An OOM in `bound16`
  or `bound_real` on 80 GB is a result; report it with `gpu_mem_node*.csv`.

## E. Strict end-to-end (reserved: enable only after the 8 x B200 end-to-end pair passes)

**Do not run yet.** The owner session enables this section once the B200 strict arm passes `validate_pair`.

The H100 native arm of the paired run is the native Miles handoff itself (`handoff/h100-miles-inkling2-20261126`):
H3 (3-step smoke with dumps), H5a/H5b (10 steps twice) and H6 (100 steps with dumps). The strict arm runs **the
same native scripts with the same launch layer** (native `run_stage.sbatch`, `node_entry.sh`, `lib_train.sh`,
`<WORK>/h100.env` with `SG_TP=1 SG_MEM=0.80`, the same `NCCL_EXTRA`) and adds only the `RL_KERNEL_INKLING2_*`
environment. The wrappers in `scripts/e2e/` set that environment (plus a `readback/` directory per run) and then
`exec` the native stage script; they keep the native `h3_` / `h5_` / `h6_` name prefixes so the native
`node_entry.sh` starts the same per-stage helpers (hang stacks for H3, the live-engine checksum sidecar for H6).

Extra prerequisite: `<RLK>` must be inside `<WORK>` (for example `<WORK>/rlk-ink56`), because the native sbatch mounts
only `<WORK>` and its own folder. `<NATIVE_DIR>` is the native handoff folder
(`h100-handoff/miles-inkling2-20261126` of a checkout of `handoff/h100-miles-inkling2-20261126`); `NCCL_EXTRA` as in
`h100.env`.

| Stage | Native arm | Strict command (one at a time, idle exclusive nodes) | Ask |
|---|---|---|---|
| E1 | H3 | `$SB --export=ALL,WORK=<WORK>,THIS=<NATIVE_DIR>,TAG=s1,NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0 --time=04:00:00 <NATIVE_DIR>/scripts/run_stage.sbatch <THIS_DIR>/scripts/e2e/h3_strict.sh` | 4 h |
| E2 | H5a, H5b | same with `TAG=sa` then `TAG=sb`, stage `<THIS_DIR>/scripts/e2e/h5_strict.sh 10`, `--time` from E1 (10 x its step time + 1 h) | |
| E3 | H6 | `TAG=s0`, stage `<THIS_DIR>/scripts/e2e/h6_strict.sh`; estimate 100 x the E2 mean step time first and report it before starting if above 24 h | |

Outputs land in `<WORK>/runs/h3_strict-<TAG>/`, `h5_strict-<TAG>/`, `h6_strict-<TAG>/` in the native layout
(`train.log`, `gpu_mem_node*.csv`, `sglang_metrics_node*.jsonl`, `dump/` or `run/dump/`), so
`rl_engine/validation/models/inkling2/miles_run_report.py --mode strict --readback <run>/readback` collects them the
same way as the native runs, and adds per step `fallback_free` and `logical_visits`.

Gates per stage: as for the native stage (train rc 0, all trainer ` - step N: {` lines, no NaN; H3's weight-update
check passes), plus `strict_launch_env.txt` shows `RL_KERNEL_INKLING2_STRICT=1` and every readback line has 48 visits
and `fallback_free`. The bitwise train/rollout result needs the strict SGLang binding too (separate handoff); with the
native SGLang rollout the mismatch counts are informational. Whether the paired gate code accepts H100 is not
decided: `e2e_acceptance.validate_pair` still requires 8 x B200, and this handoff does not change it.

## Return

Branch `handoff/h100-ink56-strict-results-20261204` (shared by the INK-56 handoffs), folder
`results/miles-binding/<stage>/` (`M0/`, `M1/`, `M2/`, later
`E1/`, `E2/`, `E3/` with the same files as the native H3/H5/H6 returns plus `readback/` and
`strict_launch_env.txt`), plus
`not-green-attempts/` if any. Per stage, the whole run directory except `triton/`, `tmp/`, `*/out/` and model
weights; for M2 keep `*/dump/policy_loss_debug/` and `*/dump/rollout_data/` (about 25 MB per run), `ray_logs*/`,
`fr/`, `gpu_check_node*.txt`, `gpu_mem_node*.csv`, `nccl_env_node*.txt`, `strict_env_at_ray_start_node*.txt`, and the
job's `exp-<id>.out` renamed `job.out`. Also `<WORK>/runs/h0/image_digest.txt`.

Before pushing:
- **Redact** cluster, partition, account, job ids, node names, user names, `/home/...`, `/data/...` and `<WORK>`
  itself, IP addresses, email, UID/GID and PCI bus ids, in text files. Hosts become `node-a` / `node-b`.
- **Binary files** (`*.pt`) are copied byte for byte, never edited: record `sha256sum` before and after the copy and
  check each loads (`python3 -c "import torch,sys; torch.load(sys.argv[1], weights_only=False)" <file>`).
- `git add -f` the `*.log` files; commit with `git commit -s`, no AI attribution lines.

## Code in this branch and its dependencies

- Miles binding (this session): `rl_engine/integrations/orchestrators/miles/` (`titan_bootstrap/`, `titan_models/`,
  `inkling2_recipe.py`), `rl_engine/integrations/common/inkling2_strict_env.py`,
  `rl_engine/validation/models/inkling2/{miles_binding_check,miles_strict_parity,miles_run_report}.py`, on top of
  `test/inkling2-miles-native-strict` (`cab48e08a`).
- Strict model (ink56-strict-model session), merged at `22e79b61e`: `rl_engine/models/inkling2/strict/` and what
  it merges itself: the ops-kernels Triton ops (`3e65c4ccc`), WS1 kernels (`23d87e89a`), the moe-kernels MoE and
  dense GEMM (`fdaac3df7`, used by v2 as `moe_triton` and the `tc` GEMM) and the attention kernel (`466948762`).
- Not needed for M0-M2: the SGLang strict package and WS2 (the bootstrap leaves SGLang native and does not touch the
  actor when they are absent).

## Files

- `scripts/run_1gpu.sbatch`, `run_stage.sbatch`, `node_entry.sh`, `gpu_idle_check.sh`, `lib_train.sh`: launch layer
  (two-node layout as in the native Miles H100 handoff).
- `scripts/strict_env.sh`: the strict switch for one launch.
- `scripts/in_step.sh`: runs M0 / M1 pinned to one GPU of an already running multi-GPU step.
- `scripts/m0_preflight.sh`, `m1_binding.sh`, `m1_two_phase.py`, `m2_ep8.sh`, `m2_gates.py`, `cmp_dumps.py`,
  `slice_rollout.py`: stages and checks.
- `scripts/e2e/h3_strict.sh`, `h5_strict.sh`, `h6_strict.sh`: reserved strict end-to-end wrappers around the native stages.
- `reference/b200-rollout0.pt`: rollout 0 of a B200 native Miles run (256 samples; prompts, responses, tokens,
  rollout logprobs). The same file drives the B200 runs.
