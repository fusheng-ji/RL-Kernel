# H100 results: vime DeepSeek V4 (PR #2) on Hopper (handoff vime-dsv4-20261126)

Hardware: 2 nodes × 4 NVIDIA H100 (95830 MiB, sm90), one Slurm allocation held by this account only (no other job on either node). Every task ran as `srun --overlap` steps inside that allocation, not as its own `sbatch`. Handoff checkout at `a517384fe` for V2, V3 and V4 (V0 built from `cd4fda86`, the same build scripts). Times are UTC. **DSA backend: `cudnn` for V3 and V4** (`cudnn_dsa.wrapper` true in V2's preflight, so `DSA_BACKEND=none` was not used).

| Task | Result | Key numbers | Different from the README's expectation |
|---|---|---|---|
| V0 build | **PASS** | no `STEP_FAIL`; capability assert `(9, 0)`; `IMPORTS_OK`, `BUILD_DONE`; `freeze-diff-vs-b200.txt` empty | `build-steps.log` is empty (0 bytes). Built with 1 GPU and 32 CPUs (README: 48). Two earlier attempts failed, see not-green-attempts |
| V1 checkpoint | **PASS** | download: 11/11 `OK` against `reference/ckpt-download.sha256`; slice `v4-4l`: 10/10 `OK` against `reference/ckpt-v4-4l.sha256`; no `*_HASH_MISMATCH` | optional BF16 version not generated (only V4's optional cases need it) |
| V2 smoke | **FAIL** (verdict, exit 1) | `pr-pytest` 96 passed rc=0; `fix-pytest` 93 passed, 3 skipped, rc=0; `smoke--layer-index_2` 546/545, `_3` 540/539 (= B200); **`smoke--num-layers_4` rc=1: loaded 2164, OOM in backward on rank 0** (tried 4.00 GiB with 90.91 GiB in use, 89.40 GiB allocated by PyTorch; 93.09 GiB card); `rollout_smoke`, `runtime_checks` rc=0; `pr-tree-status.txt` empty; `gpu-free.txt` 0.52 GiB used | the only non-zero item is the 4-layer smoke OOM on the 94 GB card. V3 and V4 were run anyway (see Deviations) |
| V2 preflight | recorded | `device.capability` [9, 0]; `deep_gemm` supported true, `e8m0_used` true; `cudnn_dsa.wrapper` true (cuDNN backend 92400); `fp8_grid` 384x640 and 300x520 `bitwise_equal` true; `l2test.log`: mixed bf16-first `nan` for TE and apex, mixed fp32-first 0.1760 for both (`ref` 0.1814; B200 0.1755) | `e8m0_used=true on H100 (README expected false): DeepGEMM uses UE8M0 scales, same rollout quant format as B200; V4 QAT comparison directly comparable to B200` |
| V3 core (`SUITE=core-r2`) | **FAIL** (4 of 8 cases) | T0-50, T1-50, T2-50: rc 0, 50 steps, 0 non-finite grad records; peaks T0 78.08 / 78.08, T1 57.57 / 57.57 / 21.44 / 21.44, T2 42.08 × 4 GiB (= B200); `logprob_diff` 0.089–0.096 at step 49; median step time from step 2: 14.02 / 14.79 / 11.42 s; T1 and T2 ranks on both nodes, NCCL `NET/IB` only, no `NET/Socket`. `skip-T1-2`: rc 0, 2 steps. **det-R0a, det-R0b, det-R1, det-R2: rc 1**, no replay numbers | the four deterministic replays stop before the first train step with `RuntimeError: deterministic mode: cuDNN's deterministic DSA sparse-attention backward needs an SM100 GPU and a query-head count in [16, 32, 64, 96, 128]; got sm90 with 64 heads` (an explicit check in vime). So `replays` in `summary.json` is empty. Not rerun with `DSA_BACKEND=none` (the README switches backends only when T0-50 fails in DSA; T0-50 passed) |
| V4 drift | **FAIL** (OOM, all 4 cases) | fp8-M2-a, qat-M2-a, fp8-M2-b, qat-M2-b: rc 1, 0 steps. Every case: rollout done, gradients of step 0 finite (per-rank finite grad norm 2.06–3.28, no non-finite tensors), then **OOM in the optimizer step of step 0 on ranks 0 and 3** (PP1 × EP4 on node-a): tried 1.51 GiB with 92.2–92.3 GiB in use, 84.46 GiB allocated by PyTorch. Probe peaks before the step: 59.64 / 57.56 / 57.56 / 57.56 GiB | M2 (FP32 main params) does not fit 4 × 94 GB at PP1 × EP4 (B200 smoke peaked at 85.4–87.5 GiB). Reported as is: no offload, no other split, no `--max-tokens-per-gpu` change. No drift numbers, so the fp8 vs QAT comparison could not be made on H100 |

## Round 3 (handoff `1e327ef93`, fix branch `f8220368`): gate, V4 with M2c, V3 det replays, V2 (2026-11-29)

All round 3 outputs are in `round3/`. The round 1 folders `V2/` and `V3/det-*` stay as committed. In the run tree they were moved to `not-green-attempts/vime_V2_round1_smoke/` and `vime_V3_det_round1_cudnn_sm90/` before the reruns.
- **Jobs:** the gate, the first three V4 cases and AReaL ran on `<JOB_1>`. `qat-M2c-b`, V3-det and V2 ran on a second 2 × 4 allocation, `<JOB_3>`, on the same two machines (`node-a` / `node-b`).
- **Exclusivity:** checked before every step (`round3/*/*.exclusive.txt`).

`setup_sources.sh` (`round3/setup_sources.log`, `setup_exit=0`, bundle verified):

```
vime aebf8fea6e2ccaf772f54368ad7356f7e90ad11b diff=e3b0c44298fc1c14
vime-fix-run f8220368eb5ca092a19167782c4af96e772d978f diff=ea9498d46771cd6e  1 file changed, 1 insertion(+), 1 deletion(-)
Megatron-LM ae76c60e6c35d913867d6dd7bad0f30b128b54e7 diff=e3b0c44298fc1c14
Megatron-run ae76c60e6c35d913867d6dd7bad0f30b128b54e7 diff=95f19b25da8b1ff7  1 file changed, 25 insertions(+), 15 deletions(-)
```

| Step | Result | vs README Expected |
|---|---|---|
| gate: `V4_ALLOW_NUMPY2=1 pytest -q tests/test_stateless_adam.py` in `vime-fix-run`, in the container (`round3/gate/`) | **25 passed** in 5.9 s | as expected |
| V4 drift, M2c, PP1 × EP4, 24 steps (`round3/V4/`) | all 4 cases rc 0, 24 steps, 0 non-finite grad records, **no OOM** | as expected |
| V3 det replays, `SUITE=core-r2 ONLY="det-R0a det-R0b det-R1 det-R2"` (`round3/V3det/`) | all 4 rc 0, `dsa_backend=none` | as expected |
| V2 full rerun (`round3/V2/`) | **PASS** | as expected |

**V4** (`round3/V4/V4-summary.json`). `logprob_diff` at steps 0 / 4 / 23, QAT range, entropy at step 23, per-rank training peak, median step time:

| case | step 0 / 4 / 23 | entropy step 23 | peak GiB rank 0–3 | median step s |
|---|---|---|---|---|
| fp8-M2c-a | 0.095 / 0.593 / **1.482** | 1.54 | 57.17 / 51.21 / 50.47 / 57.17 | 11.2 |
| fp8-M2c-b | 0.097 / 0.508 / **2.458** | 1.51 | 57.17 / 51.22 / 50.47 / 57.17 | 11.2 |
| qat-M2c-a | 0.090 / 0.086 / 0.080 (range 0.080–0.100) | 2.51 | 57.17 / 51.22 / 50.47 / 57.17 | 22.5 |
| qat-M2c-b | 0.094 / 0.090 / 0.083 (range 0.081–0.097) | 2.57 | 57.17 / 51.22 / 50.47 / 57.18 | 22.3 |

- fp8 grows from about 0.09 to above 1 at step 23 (B200 with M2: 3.2 and 4.3).
- QAT stays within 0.08–0.10 (B200: 0.079 and 0.083 at step 23), and its entropy does not collapse (B200: 2.57, 2.66).
- The training peak is about 57 GiB (README: about 57 GiB on H100), against round 1's M2 OOM.
- Rollouts are not deterministic, so the curves compare by trend only.
- **`fp8-M2c-b` has no `END` line in `progress.txt`.** The case ran to the end, and its `rc` `0` was written by the handoff's own `node_run.sh` (line 43, `echo ${PIPESTATUS[0]} > $RUN/rc; touch $RUN/DONE`) at 04:57:01Z, 2 ms before `DONE`, not by hand; the head and worker steps `<JOB_1>.441` / `.442` ended `COMPLETED` at 04:57:36Z / 04:57:06Z. What ended early, at 04:51:51Z, was the driver step `<JOB_1>.439`: the `common.sh` loop that writes `START`/`END`, carries `node0.log`/`node1.log` through its `srun` clients and starts the next case. It ran as a background shell of our coordinating session, which lost its connection to its host at that time, so Slurm shows the step as cancelled by our user. It was neither cancelled on purpose nor `<JOB_1>`'s time limit (06:38:40Z); so `qat-M2c-b` did not start on `<JOB_1>` and was run on `<JOB_3>` at 06:55:38Z (`round3/V4/fp8-M2c-b-steps.txt`).

**V3 det replays** (`round3/V3det/V3det-summary.json`, 1024 tokens each):
- `det-R0b_vs_det-R0a`: **bitwise_equal_frac 1.0**.
- `det-R1_vs_det-R0a`: **1.0** (bitwise).
- `det-R2_vs_det-R0a` (EP4 vs EP2): mean_abs **0.00337**, max 0.243, bitwise_equal_frac 0.672. README: at most about 0.004; B200 0.0035, 72 % bitwise.
- train vs rollout: mean_abs 0.0941 for R0a, R0b and R1, and 0.0944 for R2.
- The comparisons use the `none` DSA path (README) and are not directly comparable with B200's cudnn path.
- **Note:** `progress.txt` reads `compute_cap=No devices were found dsa_backend=none`. `core.sbatch` runs `nvidia-smi` in its driver step, which holds no GPU here, so the capability was not read and the auto choice fell to `none`. That is also the README's choice for sm90 (10.x → cudnn, else none). The backend is right; only the recorded capability is missing. No setting was changed.

**V2** (`round3/V2/V2-verdict.txt`, `PASS`):
- `pr-pytest`: rc 0, 96 passed.
- `smoke--layer-index_2`, `_3`: rc 0.
- `smoke--num-layers_4`: `rc=skip_card_too_small`, counted as a pass.
- `rollout_smoke`, `runtime_checks`: rc 0.
- **`smoke-fix--num-layers_4`: rc 0**.
- **`fix-pytest`: 115 passed, 3 skipped** (rc 0).

Per case, the files are as in round 1: `train.log`, `node0.log`, `node1.log`, `probe-rank*.jsonl`, `rc`, `env.txt`, `nccl-NET.txt` (the `NET/` lines of the NCCL logs) and `vllm-patch-node-{a,b}.log`. The `*.pt` replay data are not included.

## Deviations from the README

- **V3 and V4 ran although V2's verdict is FAIL.** The schedule's V2 gate was set by hand to "OK known: num-layers_4 OOM structural (94 GB)" on 2026-11-27 22:39Z, because the only failing V2 item is the 4-layer smoke OOM that the 1-GPU smoke cannot avoid on a 94 GB card. `V2-verdict.txt` itself says `FAIL` and is shipped unchanged.
- **V4 ran before a valid V3.** The first V3 (`SUITE=core`, 2026-11-28 01:50–01:54Z) failed for a scheduling reason (below), and V4 (01:54–02:20Z) followed it in the same chain. V3 was then rerun from scratch as `SUITE=core-r2` (02:21–03:47Z), as the README says for a rerun. V4 used the same `cudnn` DSA backend that V3 then passed with in T0–T2.
- **First V3 attempt used the wrong checkpoint** (`not-green-attempts/vime_V3_core_attempt1_wrong_ckpt/`: `V3.log`, `V3-summary.json`, and per case `train.log`, `node0.log`, `rc`). It was the launcher's fault: the schedule's `common.sh` exported `CKPT` for another task (the H3 weights), and the handoff's `common.sh` keeps an inherited `CKPT`. All four cases (T0-50, T1-50, T2-50, skip-T1-2) exited rc 1 within 40 s at HF config load with `OSError: Repo id must be in the form 'repo_name' or 'namespace/repo_name': '<SCRATCH>/h3ckpt/hf_full'`. This is not a vime result. **The fix was made before the failure was reported:** the schedule's `u_vime.sh` now pins `CKPT=$W/ckpt/v4-4l` for V3 and V4 (no vime file or setting changed), and V3 was rerun as `SUITE=core-r2` without waiting for a reply. V4 was not affected: `drift.sbatch` sets `CKPT` per case, and every checkpoint path in the V4 `node0.log` files is `<WORK>/vime/ckpt/v4-4l` (`--hf-checkpoint` included).
- Resources: tasks ran as overlap steps in one 2-node allocation (not `sbatch --exclusive`); no other job shared the nodes. V0 used 32 CPUs instead of 48.

## Files

```
V0/  build.log (redacted), env-freeze-sm90.txt, base-image-freeze.txt, freeze-diff-vs-b200.txt, build-steps.log
V1/  sha256-check.txt (the two `sha256sum -c` outputs of prep_ckpt.sh)
V2/  every file of runs/smoke/
V3/  summary.json, V3-core-r2.log (launcher log), V3-core-r2-summary.json, progress.txt, pins-*.txt, gpus-*.txt, preflight-snapshot.txt; per case train.log, node*.log, probe-rank*.jsonl, rc, nccl-NET.txt (grep "NET/" of the nccl logs)
V4/  same as V3
not-green-attempts/
  V0_attempt1_unconstrained_pip/, V0_attempt1_gate_missing_outdir.txt   flash_attn.cute / cutlass import error, NGC index unreachable from the node
  V0_attempt2_home_mounted_as_root/                                    host home mounted as /root by --root (fixed with ENROOT_MOUNT_HOME=n)
  V2_attempt1_shared_gpu/                                              V2 on a card another step already held 13.9 GiB of (invalid run)
  vime_V3_core_attempt1_wrong_ckpt/                                    see Deviations
```

`*.pt` are not included. Job ids, node names, IPs, user and paths are redacted (`<JOB_1>`, `JOB_1` in file names, `node-a`/`node-b`, `<IP>`, `<WORK>`).
