# H100 handoff: INK-56 Miles training-side strict binding (Inkling-2-Mini)

## Why

RFC #736 INK-56: Miles' TorchTitan trainer (FSDP2 + EP8) runs the RL-Kernel strict operators **without any change
to Miles or TorchTitan files**, and the trainer's selected-token logprobs equal the shared strict model's
`forward_full` bit for bit. That is the training half of the train/rollout bitwise gate. This handoff repeats on
H100 what was run on B200, as supplementary proof that the implementation is not tied to one GPU or one node:

| Stage | Proves | B200 |
|---|---|---|
| **M0** preflight | image, Miles revision, RL-Kernel checkout; the bootstrap seam and the strict package import on SM90; unit tests | n/a (identities recorded in the B200 jobs) |
| **M1** binding check (1 GPU) | Miles model built through the RL-Kernel package in strict mode == `forward_full`, bit for bit (tiny model with backward under v1; real checkpoint under v1, v2 and v3) | 0 bit mismatches on tiny (192 tokens, v1) and on real (8,616 tokens, 2 packed samples, with backward) for v1, v2 and v3 (v3: 670 finite gradients, ~135 s) |
| **M2** EP8 / FSDP2 (2 x 4) | the passthrough package is inert (bitwise equal to native); the strict arm trains under EP8/FSDP2 across two nodes with 48 visits and no fallback per forward; its trainer `old_log_probs` == `forward_full` | one node x 8 B200, `ARITH=v1`, all gates true: passthrough = native on 720,971 selected tokens; strict replay and one real step: 32 forwards on ranks 0-7, 48 visits, no fallback; trainer `old_log_probs` = `forward_full` on all 16 samples (46,592 tokens). Same gates true under `ARITH=v2` and under `ARITH=v3` (revision `dc76a823f`, before the merge: 32 forwards per strict arm, 48 visits, no fallback; parity 0 / 46,592; 23 min) |

**This revision (2026-12-08, `TAG=v3m`)** reruns M0, M1 and M2 v3 on the code of the binding PR candidate: the
binding merged with `test-Inkling` (#962 merged, `torch._grouped_mm` reuse for the BF16 expert GEMMs and the dense
forward / dX) and with the strict-model PR #1029. There is **no B200 dry run of this revision**: Wenbo decided on
2026-12-08 to cancel the B200 validation and run it on H100 directly (the B200 numbers in the table are from the
previous revision, `dc76a823f`, before the merge). M2p is done (green on H100, 2026-12-08) and is not repeated.

**Revision 2026-12-09 (E3 = #879 arm B).** M0, M1 and M2 `v3m` are done and green on H100 (2026-12-09); do not
rerun them. This revision enables section E for **E3 only**: 100 Miles GRPO steps on 2 x 4 H100 with the strict
trainer (`ARITH=v3`), paired with the native arm A H6 run. Code is unchanged (`rl_engine` / `tests` trees as below,
= binding PR #1048 head `ab5314692`); only files under `scripts/e2e/` and this README changed.

How strict is turned on (`rl_engine/integrations/common/inkling2_strict_env.py`): both arms run the unchanged
Miles `scripts/run_inkling2_mini.py` with the same arguments; only the environment differs:
`RL_KERNEL_INKLING2_STRICT=1`, `PYTHONPATH` = `<RLK>` and `<RLK>/rl_engine/integrations/orchestrators/miles/titan_bootstrap`
(`scripts/strict_env.sh`). The bootstrap `sitecustomize` makes Miles' `--titan-model-name inkling2` load the
RL-Kernel package and copies the `RL_KERNEL_INKLING2_*` variables into the Ray job's runtime_env. When `<RLK>`
also holds the strict SGLang package, it sets SGLang's `SGLANG_EXTERNAL_MODEL_PACKAGE` to it; without it the rollout
stays native SGLang (M2 checks the trainer only).

**What is not proven here**: the rollout side (SGLang strict binding is a separate handoff), the end-to-end
`validate_pair` gate (that is defined on 8 x B200 only, with the strict rollout), and speed (timings here are
informational; E3 reports the strict / arm A step-time ratio without a performance gate).

## Placeholders and prerequisites

- `<WORK>`: the work directory of the native Miles H100 handoff (`handoff/h100-miles-inkling2-20261126`), shared by
  both nodes. Its H0 and H1 must have passed: `<WORK>/images/miles-inkling2-mini.sqsh`,
  `<WORK>/runs/h0/image_digest.txt`, `<WORK>/models/Inkling-2-Mini-bf16` (BF16 conversion, `bf16 tensors: 1116`),
  `<WORK>/datasets/dapo-math-17k`. Nothing is downloaded or installed by this handoff. Outputs go to `<WORK>/ink56/runs/`.
- `<RLK>`: a clean checkout of `handoff/h100-ink56-miles-binding-20261204` (this branch). It holds this folder and
  exactly the code of the Miles binding PR candidate (`ad826a6ad`): `test-Inkling` at `3a3e54d46` (with #962), the
  #879 test procedure (`cab48e08a`), the strict-model PR #1029 (`258306da1`, which carries #950 `acc52e780`, #1027
  `85b69b7be` and #1028 `02609dfe3`) and the binding commits up to `c59bbeb09`. M0 checks it:
  `git rev-parse HEAD:rl_engine` = `89ee345747f3aaf2a46bc0babcf8872918f3e5d1` and
  `git rev-parse HEAD:tests` = `bef248e30ec60795c722fa786a2266602598813e` (later commits touch only this folder).
  Do not edit `<RLK>` while a stage runs. Use a fresh checkout, not the one that ran the previous revision; M2p's
  `bc351bbec` checkout is no longer needed.
- `<THIS_DIR>`: `<RLK>/h100-handoff/ink56-miles-binding`.
- `<PART>`, `<ACCOUNT>`: your Slurm partition and account. Job names stay `exp`.

```bash
SB="sbatch -p <PART> -A <ACCOUNT> --output=<WORK>/ink56/jobs/exp-%j.out"
mkdir -p <WORK>/ink56/jobs
```

Arithmetic contract: `RL_KERNEL_INKLING2_ARITH=v2` by default (`scripts/strict_env.sh`): row-independent BF16
tensor-core GEMM, Triton relative attention, Triton MoE with the INK-28 FP32 slot-order merge, WS1 packed
convolution and fused softcap logprob. M1 also checks `v1` (FP32-FFMA det GEMM tile, PyTorch reference attention and
MoE) and `v3` (v2 plus the fused tree-RMSNorm attention residual and message gate, and the fused tensor-core LM head
logprob `lm_head_logprob_tc` over the full stored table: the model returns hidden rows and the head scores the
response rows of each microbatch in one call). v1, v2 and v3 give different bits; each must match `forward_full` of
the same version bit for bit. The v2/v3 kernels need the released geometry (head_dim 128, d_rel 16), so the tiny
random model runs under v1 only.

ptxas: set no `TRITON_PTXAS_*` variable. On Blackwell the binding pins `TRITON_PTXAS_BLACKWELL_PATH` the way SGLang's
flashinfer import does; that variable does not apply to Hopper. M0 records the ptxas on `PATH` and any
`TRITON_PTXAS_*` variable (`ptxas_on_path`, `ptxas_env`, expected `ptxas_env []`); strict readback lines record it too.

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
WORK=<WORK> THIS=<THIS_DIR> RLK=<RLK> TAG=v3m bash <THIS_DIR>/scripts/in_step.sh 1 <THIS_DIR>/scripts/m0_preflight.sh
WORK=<WORK> THIS=<THIS_DIR> RLK=<RLK> TAG=v3m bash <THIS_DIR>/scripts/in_step.sh 2 <THIS_DIR>/scripts/m1_binding.sh
```

The first argument is the physical GPU index as `nvidia-smi` numbers it. `in_step.sh` sets
`CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<gpu>` (so CUDA's device 0 is the card `nvidia-smi -i <gpu>`
shows) and starts the stage only if torch then sees exactly one GPU and that pinned GPU, and only that one, holds
no compute process and less than 1 GiB (`pinned_gpu.txt`). Otherwise it exits 96 without running anything: wait
and rerun with a new `TAG`. The other GPUs of the step may be busy. Outputs, gates and everything else are the same
as with `run_1gpu.sbatch`. M2 still needs its own exclusive 2 x 4 allocation (`run_stage.sbatch`).

B200 dry run of this path (2026-12-04, Miles image, fresh clone of this branch at `d588d12ee`): one 2-GPU step, M0
then M1 pinned to GPU 1 with `in_step.sh`. torch saw one device, the same card as `nvidia-smi -i 1` (same
PCI bus id), idle before each stage; M0 all lines as expected, `pytest rc=0`; M1 tiny 0 / 192 tokens, real 0 / 8,616
tokens under v1 and v2, peaks 58.4 GiB (Miles phase) and 51.3 / 50.5 GiB (strict phase, v1 / v2).

## M0. Preflight (1 GPU, ~6 min, ask 30 min)

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=v3m --time=00:30:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/m0_preflight.sh
```

Pass (`<WORK>/ink56/runs/m0_preflight-<TAG>/`):
- `identity.txt`: `image_digest` equals `image_digest_expected`; `miles` equals `miles_expected`
  (`1e1d3fe833fcd79c072c35149a56937536492559`); `miles_status []` and `rlk_status []`; `gpu NVIDIA H100 ... sm90`;
  `b200-rollout0.pt` sha256 `fcc7356b809b16261c58fcaaf16855549f8611f7bef821ed07a6984787415eff`;
  `rlk_rl_engine_tree` and `rlk_tests_tree` equal their `_expected` lines; `ptxas_env []`. Report the SGLang status
  line as it is (expected: `sglang 99f0be56153d55b79b08301543ab046583890ccc`, `sglang_status [ M
  python/sglang/srt/models/inkling2.py ]`, a change that is part of the image).
  (The git calls on `<RLK>` pass `-c safe.directory=<RLK>` for that command only: the container's remapped root
  does not own the mounted checkout. No global or node setting changes.)
- `seam.txt`: roots start with `rl_engine.integrations.orchestrators.miles.titan_models`; package
  `rl_engine.integrations.orchestrators.miles.titan_models.inkling2`; `train_env_vars forwards strict env: True`;
  `strict package available: True`.
- `pytest.log`: `pytest rc=0` (65 passed; on CPU the same list gives 44 passed, 21 GPU tests skipped).

Stop and report if any line differs.

## M1. Binding check (1 GPU, ~10 min, ask 1 h)

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=v3m --time=01:00:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/m1_binding.sh
```

Pass (`<WORK>/ink56/runs/m1_binding-<TAG>/`), same gates as B200:
- `tiny.json` (v1): `bit_mismatches` 0; every call `grad_mode_bit_mismatches` 0 and `grad_nonfinite` 0.
- `real_v1.json`, `real_v2.json` and `real_v3.json`: `bit_mismatches` 0 over the 2 calls (2 x 4,308 scored tokens);
  `nonfinite` 0; `ops` has no value starting with `native:`; in `real_v2.json` and `real_v3.json` the
  `dense_linear`, `attention` and `experts` ops are the Triton tensor-core kernels (`inkling2_rowwise_tc_gemm`,
  `inkling2_attention`, `moe_triton.grouped`). New in this revision, by design: `attention` names `ebbf10913` (#1028)
  instead of `466948762`, and `experts` ends with `+bf16-experts=torch._grouped_mm[cutlass,no-split-k]` (#962's
  reuse path); in `real_v3.json` `norm` is `inkling_rmsnorm_tree_strict`,
  `attn_res` ends in `[rmsnorm fused]` and `message_controller` is `blend_cross_pass_message_rmsnorm_strict`.

H100 difference: B200 ran the real check in one process, with backward. Both 50 GB models plus gradients do not
fit 80 GB, so M1 runs the Miles model and the strict model in two processes (`m1_two_phase.py`), one sample per
call, without autograd; the gradient path is checked on the tiny model and under training in M2.

Previous revision, B200 dry run (not repeated for this revision, see above), from a fresh clone of this branch at `ca38dd815` (2026-12-05, one B200,
stand-in `<WORK>`, inside the Miles image: torch 2.14.1+cu130, Triton 3.8.0; later commits change only this README
and add `m2p_parity.sh`): M0 all lines as expected, including both tree pins, `ptxas_on_path ... release 13.0` and
`ptxas_env []`, `pytest rc=0` (65 passed), 5 min; M1 tiny 0 / 192 tokens; real 0 / 8,616 tokens under v1, v2 and
v3, no `native:` group, 6 min; peak GPU memory (Miles phase / strict phase) 58.4 / 51.3 GiB (v1), 58.4 / 50.5 GiB
(v2), 49.7 / 49.5 GiB (v3). On H100 report both peaks of each real check (`real_v1.json`, `real_v2.json`,
`real_v3.json`: `miles_peak_gib`, `strict_peak_gib`).

## M2. EP8 / FSDP2 on two nodes (2 x 4 H100, ~45 min, ask 5 h)

This revision runs M2 under `ARITH=v3` (`ARITH` on the sbatch line; without it `m2_ep8.sh` runs v2). The B200
single-node version of these stages, with these scripts' stage logic, passed all gates under v3 on the previous
revision's code (table above, 23 min on 8 x B200), as it did under v1 and v2 with earlier revisions.

**Green in this two-node form on the previous revision:** M2 v3 at `dc76a823f` passed all gates on 2 x 4 H100
(2026-12-08, `results/miles-binding/M2-v3/`, 41 min). This revision changes only the code under it (#962 reuse
path, #1029). On SM90 the BF16 dense forward / dX now runs `torch._grouped_mm` as merged in #962 (#1026, Triton on
SM90, is not in this tree), so the bits differ from the previous H100 run by design; each gate compares within one
code tree. The launch layer is the native Miles H100 one; the first H100 attempt (v2, two revisions ago) stays in
`not-green-attempts/`.

Same NCCL setting as the native Miles H100 runs (`NCCL_P2P_PXN_LEVEL=0`, found in that handoff's round 4):

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK>,TAG=v3m,ARITH=v3,NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0 --time=05:00:00 <THIS_DIR>/scripts/run_stage.sbatch <THIS_DIR>/scripts/m2_ep8.sh
```

Inside an existing exclusive 2 x 4 allocation instead of its own sbatch (allowed once every earlier step of that
allocation has ended; nothing else may run on the two nodes):
- Before starting, on both nodes (one `srun --overlap -N2 --ntasks-per-node=1` step): no GPU compute process, no
  `ray` / `raylet` / `gcs_server` / `sglang` / `redis` process, and no `sglang_loads_*` file in `/dev/shm`. Leftovers
  of earlier steps of the same allocation (for example `sglang_loads_*.shm` of an earlier Miles stage) may be
  removed; anything else: stop and report. `node_entry.sh` itself removes the `sglang_loads_*` files its own run
  creates (`shm_before_node*.txt`, `shm_after_node*.txt`, `shm_removed_node*.txt`).
- From the allocation's batch shell:
  `export WORK=<WORK> RLK=<RLK> THIS=<THIS_DIR> TAG=v3m ARITH=v3 NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`, then
  `bash <THIS_DIR>/scripts/run_stage.sbatch <THIS_DIR>/scripts/m2_ep8.sh 2>&1 | tee <WORK>/ink56/jobs/exp-<alloc>-m2_ep8-v3m.out`
  (the `#SBATCH` lines are ignored; `srun` inherits the two nodes). Record `squeue -s -j <alloc>` first.
- From a login node instead (`srun --jobid` style): additionally
  `export SLURM_JOB_ID=<alloc> SLURM_JOB_NODELIST=<nodes> SLURM_NNODES=2 SLURM_JOB_NUM_NODES=2` and
  `unset SLURM_NTASKS SLURM_NPROCS SLURM_NTASKS_PER_NODE` (`run_stage.sbatch` runs under `set -u` and reads
  `SLURM_JOB_NUM_NODES`). `run_stage.sbatch` resolves `MASTER_ADDR` on the calling host, so first check that
  `getent ahostsv4 <first node>` gives the same first IPv4 on the login host as on that node
  (`srun --jobid=<alloc> --overlap -N1 -n1 -w <first node> getent ahostsv4 <first node>`); if they differ, run from
  the batch shell. Keep the client alive (tmux / screen / `setsid nohup`): the step ends with it. `<WORK>` must
  have the same path on the login host and the nodes.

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
| `contract_ok` | every strict readback line and the parity report carry the run's `ARITH` (`arith.txt`), with no per-op override |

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
- **The 16-sample slice** (`--rollout-batch-size 2 --global-batch-size 16`) is the same as on B200.
- **Memory.** An OOM in `bound16` or `bound_real` on 80 GB is a result; report it with `gpu_mem_node*.csv`.

## M2p. Parity only, on the 12-05 v2 run (done 2026-12-08, green: do not rerun)

The first H100 M2 (`m2_ep8-r1`, v2, previous revision) passed every trainer gate (`pass_bitwise_equal_native`,
`bound16_ok`, `bound_real_ok`, `bound16_finite`) and failed only `parity_bitwise` (31,133 / 46,592 tokens). Its
parity report shows why: `attention_backend: reference`, `moe_backend: reference`. That revision's
`miles_strict_parity` pinned the reference backends by default whatever `ARITH` said, so it compared the v2 trainer
with a different contract and recorded the pins as fallbacks (`fallback_free: False`). M2p reruns only that row on
the run's kept `bound16` dump.

The recompute must use the code that trained: `RLK` for M2p is the **previous revision's checkout** that ran
`m2_ep8-r1` (`bc351bbec`, rl_engine tree `651bc1ff5e0ad2411e1aa7b96f451df24a807311`), not this revision (its v2
arithmetic is newer, so its `forward_full` differs from that trainer by design). M2p names the backends the
contract selects (`triton` for v2), which that parity accepts without an override. `THIS` is this revision's folder.

```bash
$SB --export=ALL,WORK=<WORK>,THIS=<THIS_DIR>,RLK=<RLK of bc351bbec>,TAG=v2fix,SRC=<WORK>/ink56/runs/m2_ep8-r1,EXPECT_RLK_TREE=651bc1ff5e0ad2411e1aa7b96f451df24a807311 --time=00:30:00 <THIS_DIR>/scripts/run_1gpu.sbatch <THIS_DIR>/scripts/m2p_parity.sh
```

(or inside a step: the same variables, then `bash <THIS_DIR>/scripts/in_step.sh <gpu> <THIS_DIR>/scripts/m2p_parity.sh`).
`SRC` must still hold `bound16/dump/rollout_data/` and `bound16/dump/policy_loss_debug/`; `source.txt` records their
sha256 and the checkout. Pass (`<WORK>/ink56/runs/m2p_parity-<TAG>/parity_gate.txt`): `parity_bitwise True`,
`contract_ok True` (backends `triton` / `triton`), `evidence_ok True` (48 visits, `fallback_free`), `code_ok True`
(clean checkout with the expected tree), `m2p_ok True`. Return it as `results/miles-binding/M2p/`; `m2_ep8-r1` stays
in `not-green-attempts/` unchanged.

B200 dry run (2026-12-05, fresh clone of this branch at `5d0275e87` as `THIS`, a clean `bc351bbec` checkout as
`RLK`, one B200): first the 8 x B200 single-node M2 again with exactly `bc351bbec`'s code, to get a dump like
`m2_ep8-r1`. It reproduced the H100 result: every trainer gate true, in-job parity false with the reference
backends (31,245 / 46,592 tokens; H100: 31,133). M2p on that run's `bound16` dump: `parity_bitwise True` (0 / 46,592
tokens, max abs 0), `contract_ok True` (`triton` / `triton`; that revision's report has no `contract`),
`evidence_ok True`, `code_ok True` (tree `651bc1ff5...`, clean), `m2p_ok True`, 1.5 min.

## E. Strict end-to-end: E3 = #879 arm B on 2 x 4 H100 (enabled 2026-12-09)

**E3 only** (E1 / E2 are not part of this round). It is the strict arm B of #879, paired with the native arm A
H100 run H6 `TAG=r0` (`<WORK>/runs/h6_run100-r0`, 2026-12-07/08, 100 steps, 12.5 h of step time, about 12 h 35 min
wall). M0, M1 and M2 `v3m` (2026-12-09) are green on this code, including one real strict GRPO step on 2 x 4 H100
(`bound_real`), so no separate smoke run is made.

**What it is and is not.** The trainer runs the RL-Kernel strict operators (`ARITH=v3`, the v3m contract); the
rollout stays **native SGLang** (no strict SGLang package in `<RLK>`). So the per-step train/rollout bit-mismatch
counts are informational (not 0 by design), and this run is not the `validate_pair` strict gate (which needs the
strict rollout and, as written, 8 x B200). It shows the strict trainer through 100 real GRPO steps on H100: every
forward 48 visits with no fallback, one contract, finite training, and the time and memory against arm A.

**Same launch as arm A.** The strict arm runs arm A's own stage script `h6_run100.sh` (100 steps, `--dump-details`,
checkpoints every 33, HF exports after rollouts 32 / 65 / 98 and the final 99) with arm A's launch layer (native
`run_stage.sbatch`, `node_entry.sh` with the live-engine checksum sidecar, `lib_train.sh`, `<WORK>/h100.env` =
`SG_TP=1 SG_MEM=0.80`, `NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0`). `scripts/e2e/h6_strict.sh` adds only the
`RL_KERNEL_INKLING2_*` environment (`strict_stage.sh`: `STRICT=1`, `TRAIN_MODE=strict`, `ARITH` from the launch line,
`READBACK_DIR=<run>/readback`), records the provenance, and after the run (any exit code) writes the gates
(`e3_gates.py`) and the #1048 collector reports for this run and for arm A's H6 (`e3_collect.sh`).
`strict_stage.sh` refuses to start without `ARITH` (exit 94) or when the TAG's run directory was used before (exit 95).

### Paths (all follow `TAG`)

Set once, in the shell that launches E3; every path below is built from these:

```bash
export TAG=armb1209                       # fresh: must not appear under <WORK>/runs/ or <WORK>/ink56/
export WORK=<WORK> ARITH=v3 NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0
export E3=$WORK/ink56/e3-$TAG             # code for this run only
export RLK=$E3/rlk                        # fresh clone of this branch at the handoff commit
export NATIVE=$E3/native                  # fresh clone of handoff/h100-miles-inkling2-20261126 (f931a2b3e)
export THIS=$NATIVE/h100-handoff/miles-inkling2-20261126
export RUN_DIR=$WORK/runs/h6_strict-$TAG  # written by the native run_stage.sbatch (= basename of the stage - TAG)
```

`<RLK>` must sit inside `<WORK>` (the native sbatch mounts only `<WORK>` and `$THIS`). Do not set any
`RL_KERNEL_INKLING2_*` variable in the launching shell: the Ray daemons must not carry the switch.

### Before starting (about 20 min)

1. `ls -d $E3 $RUN_DIR` must fail for both (otherwise pick a new `TAG`).
2. `git clone <fork> $RLK && git -C $RLK checkout <handoff commit>` (the commit the coordinator sends with this README); `git -C $RLK rev-parse HEAD:rl_engine HEAD:tests`
   = `89ee345747f3aaf2a46bc0babcf8872918f3e5d1`, `bef248e30ec60795c722fa786a2266602598813e`.
   `git clone -b handoff/h100-miles-inkling2-20261126 <fork> $NATIVE`; `git -C $NATIVE rev-parse HEAD` = `f931a2b3e...`.
3. `<WORK>/h100.env` unchanged since arm A (`SG_TP=1 SG_MEM=0.80`); `ls $WORK/runs/h6_run100-r0/run/dump` (arm A's dump,
   for the paired report; if it is gone, E3 still runs and only arm A's report is skipped).
4. Disk: E3 writes what arm A's H6 wrote (dump about 4 GB, 4 HF exports of about 50 GB, checkpoints): check free space
   against `du -sh $WORK/runs/h6_run100-r0/run` first.
5. Both nodes idle and exclusive, as for M2 (no GPU process, no `ray` / `raylet` / `gcs_server` / `sglang` / `redis`
   process, no `sglang_loads_*` in `/dev/shm`; leftovers of earlier steps of the same allocation may be removed).

### Run

Own allocation:

```bash
$SB --export=ALL,WORK=$WORK,THIS=$THIS,TAG=$TAG,ARITH=$ARITH,NCCL_EXTRA=$NCCL_EXTRA --time=<see below> \
    $THIS/scripts/run_stage.sbatch $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/h6_strict.sh
```

Inside an existing exclusive 2 x 4 allocation (as for M2, from its batch shell or with the login-node variables of
section M2): `bash $THIS/scripts/run_stage.sbatch $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/h6_strict.sh 2>&1 | tee $WORK/ink56/jobs/exp-<alloc>-h6_strict-$TAG.out`.

### Time (window ends 2026-12-11 03:00 CET)

| Part | Estimate |
|---|---|
| setup in the job (Ray on both nodes, model load, first-step Triton compile of the strict kernels on all 8 ranks) | 10-15 min |
| 100 steps | arm A 12.5 h x 1.05-1.20 = **13.1-15.0 h** |
| final export, teardown, gates, the two collector reports | 15-25 min |
| **total wall** | **about 14-16 h**; ask `--time=18:00:00` |

Step-time basis: arm A's H6 steps are 36 % trainer time (H5a means: rollout 364.7 s, train 213.2 s of 612.9 s);
the strict trainer cost 1.24 x the native one in M2 `v3m` (`bound_real` 28.5 s vs `native16` 23.0 s train time,
16 samples, warm Triton cache), so 1.05-1.20 x per step, plus a one-time compile of about 2.5 min (M2 `bound16`).
Latest start for `--time=18:00:00` to end inside the window: **2026-12-10 09:00 CET**. Starting later: set `--time`
to the time left until 02:45 CET and say so in the return.

**Progress checks** (on node 0, any shell with `<WORK>` mounted and `squeue` on the path):
`python3 $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/e3_eta.py $RUN_DIR 2026-12-11T02:00:00Z $WORK/runs/h6_run100-r0/run/train.log | tee $RUN_DIR/eta_step<N>.txt`
after trainer step 3 (about 40 min in, `N=3`) and after step 20 (`N=20`). It prints the strict / arm A step-time
ratio and two projected ends ("paired" follows arm A's falling step times; "naive" is conservative), each against the
**earlier** of the window end (the argument, in UTC) and the job's own end: the job's `--time` limit stops the run
whatever the window says. The script finds the job from the `slurm_job_id` line that `strict_stage.sh` writes into
`strict_launch_env.txt` and asks `squeue` for its end; inside an existing allocation that is the allocation's end.
A time cap of your own around the stage (a driver timer, `timeout`) is invisible to `squeue`: pass its end with
`--job-end`.
If it prints `WARNING job end unknown`, rerun it with `--job <job id>` or `--job-end <end in UTC, e.g.
2026-12-10T11:54:00Z>`. If "paired" says `over` at step 20, report it to the owner with the output; do not stop the
run on your own.

### Gates (`e3_gates.py`, printed at the end of the job and kept in `e3_gates.json`)

| gate | pass when |
|---|---|
| `train_ok` | `run/train.log`: `train rc=0`, trainer ` - step N: {` lines for every N in 0-99, no NaN / inf value in any |
| `env_ok` | `strict_launch_env.txt`: `STRICT=1`, `TRAIN_MODE=strict`, `ARITH` = `arith.txt`, a readback directory, `rlk_status []`, `rl_engine` / `tests` trees as above |
| `readback_ok` | readback from ranks 0-7, each with training (grad) forwards; every forward `logical_visits` 48, complete, `fallback_free` |
| `contract_ok` | every readback line carries the run's `ARITH` and one backend set |

`all_gates True` is green. Informational in `e3_gates.json` `info`: mean step time, train/rollout logprob gap of the
first and last 10 steps, peak memory per node, live checksum entries (export 99 has none by design, as in arm A).
The collector reports in `reports/` add per step: selected tokens, bit / value mismatches, `replay_sha256`, and the
step's `fallback_free` / `logical_visits` / contract from the readback (`e3_view.py` first puts the logs' local time
stamps and the epoch time stamps of the scrapes and readback on one clock; `reports/view_*/tz_offset.txt`).

Out of memory, a hang, or any red gate is a result: keep the run directory as it is, return it under
`not-green-attempts/E3-$TAG/`, and do not rerun without a new `TAG` and the owner's word.

## E-ladder. E3 at 1 and 10 steps (#879 arm B ladder, added 2026-12-16)

The same strict arm B as E3, cut to 1 and to 10 GRPO steps, so #879 has strict runs at 1 / 10 / 100 steps (the 100-step
rung is E3 `armb1211`). Same code (`rl_engine` / `tests` trees as in E3, step 2 of "Before starting"), same native
launch layer, `<WORK>/h100.env` and `ARITH=v3`. The only change is the stage: `scripts/e2e/h6_short_strict.sh <N>`
calls the native `lib_train.sh` `run_miles N` with `--dump-details` and no `--save` / `--save-hf` (the native
`h6_run100.sh` fixes 100 steps, saves every 33 and exports 4 times). It keeps the `h6_` prefix, so `node_entry.sh`
starts the same per-stage helpers; the live-checksum sidecar follows HF exports only and records no entry here. After
the run (any exit code) it writes the gates with `E3_STEPS=N` and the strict collector report
`reports/h100_strict_<N>_{perf,e2e}.json` (`scripts/e2e/e3_collect_steps.sh N`; no arm A report: the native H100
short runs have no dump).

**Paths.** As in section E, with one fresh `TAG` per rung (both must not appear under `<WORK>/runs/` or
`<WORK>/ink56/`). One code clone may serve both rungs:

```bash
export WORK=<WORK> ARITH=v3 NCCL_EXTRA=NCCL_P2P_PXN_LEVEL=0
export E3=$WORK/ink56/e3-ladder1216 RLK=$WORK/ink56/e3-ladder1216/rlk NATIVE=$WORK/ink56/e3-ladder1216/native
export THIS=$NATIVE/h100-handoff/miles-inkling2-20261126
```

"Before starting" steps 1-2 and 5 of section E apply (`ls -d $E3` must fail; clone this branch at the handoff commit
the coordinator sends and check the two trees; clone the native handoff at `f931a2b3e`; both nodes idle). Disk is
small: the dump is about 40 MB per step, no checkpoints or exports.

**Run.** N=1 and N=10, each in its own exclusive 2 x 4 allocation (they may run at the same time):

```bash
$SB --export=ALL,WORK=$WORK,THIS=$THIS,TAG=armb1s1216,ARITH=$ARITH,NCCL_EXTRA=$NCCL_EXTRA --time=01:30:00 \
    $THIS/scripts/run_stage.sbatch $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/h6_short_strict.sh 1
$SB --export=ALL,WORK=$WORK,THIS=$THIS,TAG=armb10s1216,ARITH=$ARITH,NCCL_EXTRA=$NCCL_EXTRA --time=03:30:00 \
    $THIS/scripts/run_stage.sbatch $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/h6_short_strict.sh 10
```

The run directories are `$WORK/runs/h6_short_strict-armb1s1216` and `$WORK/runs/h6_short_strict-armb10s1216`
(`RUN_DIR` below). Inside an existing allocation: `bash $THIS/scripts/run_stage.sbatch <stage> <N>` with `TAG` set, as
in section E.

**Time** (from E3 `armb1211`, same code and launch: launch to end of step 0 = 24.5 min, including model load and the
first-step Triton compile; launch to end of step 9 = 1 h 49 min; steps 1-9 = 457-652 s each):

| Rung | Run | Teardown, gates, report | Total wall | `--time` |
|---|---|---|---|---|
| N=1 | about 25 min | 5-10 min | **about 35 min** | `01:30:00` |
| N=10 | about 1 h 50 min | 5-10 min | **about 2 h** | `03:30:00` |

**Gates and report by hand** (on node 0 inside the container, with `WORK` set; the job already runs both, rerun only
if they did not finish):

```bash
E3_STEPS=1  python3 $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/e3_gates.py $WORK/runs/h6_short_strict-armb1s1216
E3_STEPS=10 python3 $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/e3_gates.py $WORK/runs/h6_short_strict-armb10s1216
RUN=$WORK/runs/h6_short_strict-armb1s1216  bash $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/e3_collect_steps.sh 1
RUN=$WORK/runs/h6_short_strict-armb10s1216 bash $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/e3_collect_steps.sh 10
```

**Expected.** `train_ok`, `env_ok`, `readback_ok`, `contract_ok` and `all_gates` True (trainer steps 0..N-1, every
forward 48 visits and fallback-free, one contract). The train/rollout bit mismatches are not 0 (rollout is native
SGLang, so `strict_zero_mismatch` is False for arm B by design). At N=1, `info.step_time_mean_1_on` is `None` (there
is no step after the first) and the perf report has no samples (step 0 is the warm-up): not a failure. At N<=10 the
first-10 and last-10 logprob gaps cover the same steps. `info.live_checksums` has no entry (no export). Any red gate,
out of memory or hang: as in section E, keep the run and return it under `not-green-attempts/E3s-$TAG/`.

**Return.** A local commit on a new results branch `handoff/h100-ink56-strict-results-ladder-20261216` (from the tip of
`handoff/h100-ink56-strict-results-20261204`), folder `results/miles-binding/E3s-$TAG/`, with the files listed for E3
under "Return" (`h6_rc.txt`, `e3_gates.{txt,json}`, `arith.txt`, `strict_launch_env.txt`, `e3_collect.log`,
`reports/*.json`, `reports/view_strict/tz_offset.txt`, `readback/` gzipped, `run/train.log`, `run/h100_config.txt`,
the per-node files, `job.out`; no `e3_eta.py` outputs) and the same exclusions (`run/dump` stays on the cluster).
Redact as listed under "Return", with every path written as `<PATH>` (no `<HOME>`). Do not push: send the branch and
commit to the coordinator.

## E-pair. Native and strict 10 steps in one job on the same nodes (#879, added 2026-12-17)

One job on one 2 x 4 H100 node pair runs native arm A for 10 steps and then strict arm B (strict trainer, native
rollout, `ARITH=v3`) for 10 steps. Purpose: a same-node step-time and throughput comparison (the H100 ratio so far,
E3 `armb1211` vs H6 `r0`, comes from different nodes and dates), plus gates, peak memory and dumps for both sides.
Same code, launch layer, `<WORK>/h100.env`, recipe and pins as E3 and E-ladder; no token or gated download (the
image, weights and dataset are the ones on `<WORK>` since arm A).

`scripts/e2e/h6_pair_strict.sh <N>`: refuses first if `ARITH` is missing (94) or the TAG was used (95); records
arm A's provenance (`native/native_launch_env.txt`: no `RL_KERNEL_INKLING2_*` variable, native and Miles commits);
runs arm A = native `lib_train.sh` `run_miles N` with `--dump-details` into `$RUN/native/run/`; then sources
`strict_stage.sh` (strict environment from here on only) and runs arm B exactly as `h6_short_strict.sh` does (`$RUN/run`,
`$RUN/readback`). Arm A runs first so the strict switch never exists while it runs. Arm B runs even if arm A failed.
Afterwards: `e3_gates.py` with `E3_STEPS=N` on arm B, and `scripts/e2e/e3_collect_pair.sh N` (both collector reports,
the comparison, the mismatch counts).

**Paths.** As in E-ladder (same `E3` / `RLK` / `NATIVE` / `THIS` exports), with `RLK` a fresh clone at the handoff
commit the coordinator sends (`rl_engine` / `tests` trees as in section E), one fresh `TAG`, both nodes idle.
Disk: two 10-step dumps, about 0.5 GB each.

**Run** (own exclusive 2 x 4 allocation):

```bash
$SB --export=ALL,WORK=$WORK,THIS=$THIS,TAG=pair10s1217,ARITH=$ARITH,NCCL_EXTRA=$NCCL_EXTRA --time=05:30:00 \
    $THIS/scripts/run_stage.sbatch $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/h6_pair_strict.sh 10
```

Run directory `$WORK/runs/h6_pair_strict-pair10s1217` (`RUN_DIR` below). Inside an existing allocation:
`bash $THIS/scripts/run_stage.sbatch <stage> 10` with `TAG` set, as in section E.

**Time** (from earlier runs on these nodes; native: H5 run a, launch to end of step 9 = 1 h 50 min, steps 1-9 =
522-676 s; strict: E3 `armb1211`, launch to end of step 9 = 1 h 49 min):

| Part | Estimate |
|---|---|
| Ray on both nodes, GPU check | 2-5 min |
| arm A, 10 native steps incl. model load | about 1 h 50 min |
| teardown between the arms (`kill_engines`) | 1-3 min |
| arm B, 10 strict steps incl. model load and first-step Triton compile | about 1 h 50 min |
| gates, two collector reports, comparison | 5-10 min |
| **total wall** | **about 3 h 50 min to 4 h**; ask `--time=05:30:00` |

**Exit codes** (job log `stage rc=`): 0 both arms ran (`native rc=0` in `native/native_rc.txt`, `h6 rc=0` in
`h6_rc.txt`); otherwise arm A's code if it failed, else arm B's. 2 bad step count, 94 no `ARITH`, 95 TAG used (nothing
ran); 96 a GPU of either node busy, 97 the worker node did not join Ray (from `node_entry.sh`, nothing ran).

**Gates and reports by hand** (on node 0 inside the container, with `WORK` set; the job already runs both):

```bash
E3_STEPS=10 python3 $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/e3_gates.py $WORK/runs/h6_pair_strict-pair10s1217
RUN=$WORK/runs/h6_pair_strict-pair10s1217 bash $RLK/h100-handoff/ink56-miles-binding/scripts/e2e/e3_collect_pair.sh 10
```

Outputs in `$RUN_DIR/reports/`: `h100_native_10_{perf,e2e}.json`, `h100_strict_10_{perf,e2e}.json`,
`compare_10.json` (`performance.compare_performance(native, strict)`: tok/s, step time, prefill, decode and peak
memory over steps 1-9, and `strict_over_native` ratios), `consistency_10.json` (rollout/trainer bit and value
mismatches per arm). `e3_collect.log` ends with `native report rc=0`, `compare rc=0`, `consistency rc=0`.

**Expected.** Arm A: `train rc=0` and trainer step lines 0-9 in `native/run/train.log`, `rl_kernel_env []` in
`native/native_launch_env.txt`. Arm B: `train_ok`, `env_ok`, `readback_ok`, `contract_ok`, `all_gates` True, as in
E-ladder. `strict_zero_mismatch` is False for arm B by design (native rollout). `e3_gates.json` `info.peak_mib` spans
the whole job (both arms); the per-arm peak is in the perf reports and `compare_10.json`. Out of memory, a hang, or
any red gate: keep the run and return it under `not-green-attempts/E3pair-$TAG/`; no rerun without a new TAG and the
owner's word.

**Return.** A local commit on a new results branch `handoff/h100-ink56-strict-results-pair-20261217` (from the tip of
`handoff/h100-ink56-strict-results-20261204`), folder `results/miles-binding/E3pair-$TAG/`: the E-ladder file list
plus `native/native_launch_env.txt`, `native/native_rc.txt`, `native/run/train.log`, `native/run/h100_config.txt`,
`reports/compare_10.json`, `reports/consistency_10.json`, `reports/view_native/tz_offset.txt`. Not sent: `run/dump`,
`native/run/dump` (keep both on the cluster), `ray_logs*/`, `triton/`, `tmp/`. Redact as listed under "Return", every
path as `<PATH>` (no `<HOME>`). Do not push: send the branch and commit to the coordinator.

## Return

Branch `handoff/h100-ink56-strict-results-20261204` (shared by the INK-56 handoffs), folder
`results/miles-binding/<stage>/` (done: `M0-v3m/`, `M1-v3m/`, `M2-v3m/`), plus `not-green-attempts/` if any.

**E3 (this revision):** `results/miles-binding/E3-$TAG/` (red: `not-green-attempts/E3-$TAG/`), from `$RUN_DIR`:
`e3_gates.txt`, `e3_gates.json`, `h6_rc.txt`, `arith.txt`, `strict_launch_env.txt`, `e3_collect.log`,
`reports/*.json` and `reports/view_*/tz_offset.txt` (not the rest of `view_*`: links and shifted copies),
`readback/` (gzip each `*.jsonl`), `run/train.log`, `run/h100_config.txt`, `gpu_mem_node*.csv`,
`sglang_metrics_node*.jsonl`, `live_node*.json`, `sidecar_node*.log`, `gpu_check_node*.txt`, `nccl_env_node*.txt`,
`nvidia-smi-start-node*.txt`, `ray_gpus.txt`, `ray_head.log`, `ray_worker.log`, `kill_engines.log`, `fr/` (if not
empty), the job log renamed `job.out`, and the outputs of the two `e3_eta.py` checks (`eta_step3.txt`,
`eta_step20.txt`). **Not sent:** `run/dump` (keep it on the cluster: about 4 GB, the reports are made from it),
`run/hf`, `run/ckpt`, `run/out`, `ray_logs*/`, `triton/`, `tmp/`.

Other stages: the whole run directory except `triton/`, `tmp/`, `*/out/` and model weights; for M2 keep
`*/dump/policy_loss_debug/` and `*/dump/rollout_data/`, `ray_logs*/`, `fr/`, `gpu_check_node*.txt`,
`gpu_mem_node*.csv`, `nccl_env_node*.txt`, `strict_env_at_ray_start_node*.txt`, and the job's `exp-<id>.out`
renamed `job.out`; never `dump/events/` (it holds the full environment).

Before pushing:
- **Redact** cluster, partition, account, job ids, node names, user names, `/home/...`, `/data/...` and `<WORK>`
  itself, IP addresses, email, UID/GID and PCI bus ids, in text files. Hosts become `node-a` / `node-b`.
  Network interface names become `<IFACE>`: `mlx5_*` and the other NIC names in `gpu_check_node*.txt`, and the
  interface values in `train.log` (the Ray `runtime_env` / NCCL / Gloo `*_IFNAME` and `*_HCA` settings it prints).
- **Binary files** (`*.pt`) are copied byte for byte, never edited: record `sha256sum` before and after the copy and
  check each loads (`python3 -c "import torch,sys; torch.load(sys.argv[1], weights_only=False)" <file>`).
- `git add -f` the `*.log` files; commit with `git commit -s`, no AI attribution lines.

## Code in this branch and its dependencies

- Miles binding (this session): `rl_engine/integrations/orchestrators/miles/` (`titan_bootstrap/`, `titan_models/`,
  `inkling2_recipe.py`), `rl_engine/integrations/common/inkling2_strict_env.py`,
  `rl_engine/validation/models/inkling2/{miles_binding_check,miles_strict_parity,miles_run_report}.py`, on top of
  #879 (`test/inkling2-miles-native-strict`, `cab48e08a`).
- `test-Inkling` at `3a3e54d46`: #962 merged (MoE and dense GEMMs, `torch._grouped_mm` reuse).
- Strict model PR #1029 at `258306da1`: `rl_engine/models/inkling2/strict/`, stacked on #950 (ops kernels,
  `acc52e780`), #1027 (WS1 kernels incl. the fused LM head used by v3, `85b69b7be`) and #1028 (attention kernel,
  `02609dfe3`).
- Not needed for M0-M2 or E3: the SGLang strict package and WS2 (the bootstrap leaves SGLang native and does not touch the
  actor when they are absent).

## Files

- `scripts/run_1gpu.sbatch`, `run_stage.sbatch`, `node_entry.sh`, `gpu_idle_check.sh`, `lib_train.sh`: launch layer
  (two-node layout as in the native Miles H100 handoff).
- `scripts/strict_env.sh`: the strict switch for one launch.
- `scripts/in_step.sh`: runs M0 / M1 pinned to one GPU of an already running multi-GPU step.
- `scripts/m0_preflight.sh`, `m1_binding.sh`, `m1_two_phase.py`, `m2_ep8.sh`, `m2_gates.py`, `cmp_dumps.py`,
  `slice_rollout.py`: stages and checks.
- `scripts/e2e/strict_stage.sh`: strict switch and provenance for one native stage (refuses without `ARITH` or on a used TAG).
- `scripts/e2e/h6_strict.sh`: E3 = native `h6_run100.sh` + strict environment, then the gates and reports.
  `h3_strict.sh`, `h5_strict.sh`: the same for the native H3 / H5 stages (not part of this round).
- `scripts/e2e/h6_short_strict.sh <N>`, `e3_collect_steps.sh <N>`: E-ladder (E3 at N steps, no checkpoints or
  exports) and its strict collector report.
- `scripts/e2e/h6_pair_strict.sh <N>`, `e3_collect_pair.sh <N>`: E-pair (native then strict, N steps each, one job
  on the same nodes), both collector reports and the same-node comparison.
- `scripts/e2e/e3_gates.py`, `e3_eta.py`, `e3_view.py`, `e3_collect.sh`: E3 gates, progress / projected end, one-clock
  view of a stage directory, and the #1048 collector reports for E3 and arm A.
- `reference/b200-rollout0.pt`: rollout 0 of a B200 native Miles run (256 samples; prompts, responses, tokens,
  rollout logprobs). The same file drives the B200 runs.
