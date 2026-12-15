# H3 bypass / clip diagnostic on 2 x 4 H100 (RFC #420)

Handoff `885613043`, `<RLKR>` = `32a6ded5e` (clean before and after), the recipe round's workspace and host venv, verl-omni `d87ba13`. B0 built the av2k prompts (no G6 fallback). One allocation of two exclusive 4 x H100 nodes for B1-B6, back to back. Every arm: `NNODES=2 STEPS=8 TRAIN_PROMPTS=16 ROLLOUT_N=8 MINI_BATCH_PROMPTS=16`, av2k, `TRAIN_TIMEOUT=5400`, lr 1e-4, seed 42, `bypass_mode=True`; each launcher line in `train.log` has `data.train_batch_size=16`, `rollout.n=8`, `ppo_mini_batch_size=16`, `bypass_mode=True` and its clip. **NCCL variables: none set** (as in the recipe round). `CUDA_HOME` = the host's CUDA 13.0 toolkit, as in the recipe round. No out-of-memory: no fallback, nothing in `not-green-attempts/`.

## B0

The four sha256 values match the README (`B0/sha256.txt`); the builder printed `train 2048 test 64`. The CSVs and parquet files are not committed.

## Arms

| Arm | Variant | Clip | Exit | Result | Median step (2-8) | gen | update_actor | update_weights | Peak MiB node-a / node-b |
|---|---|---|---|---|---|---|---|---|---|
| B1 | rr | 1e-4 | exit 0, 8 steps | steps 1-8: ratio_mean 1.0, ppo_kl 0, pg_clipfrac 0, train velocity / mean mismatch 0 (1536 training digests compared per step); **rollout gate not measured** (no rollout digest metrics in bypass mode; `summarize.py --brief` gives no verdict) | 467.57 s | 203.67 | 247.02 | 6.52 | 80,957 / 72,129 |
| B2 | stock | 1e-4 | exit 0, 8 steps | no gate; per-step table below | 423.3 s | 198.94 | 207.23 | 6.21 | 67,447 / 58,625 |
| B3 | rr | 1e-5 | exit 0, 8 steps | steps 1-8: ratio_mean 1.0, ppo_kl 0, pg_clipfrac 0, train velocity / mean mismatch 0 (1536 training digests compared per step); **rollout gate not measured** (no rollout digest metrics in bypass mode; `summarize.py --brief` gives no verdict) | 462.68 s | 202.36 | 244.77 | 6.31 | 80,509 / 72,129 |
| B4 | stock | 1e-5 | exit 0, 8 steps | no gate; per-step table below | 427.33 s | 199.3 | 210.81 | 7.11 | 65,277 / 58,485 |
| B5 | rr | 1e-6 | exit 0, 8 steps | steps 1-8: ratio_mean 1.0, ppo_kl 0, pg_clipfrac 0, train velocity / mean mismatch 0 (1536 training digests compared per step); **rollout gate not measured** (no rollout digest metrics in bypass mode; `summarize.py --brief` gives no verdict) | 465.19 s | 203.99 | 246.13 | 6.84 | 80,515 / 72,131 |
| B6 | stock | 1e-6 | exit 0, 8 steps | no gate; per-step table below | 423.52 s | 197.2 | 210.12 | 6.7 | 58,605 / 61,953 |

node-a is node 0 (Ray head), node-b node 1.

### Rollout gate in bypass mode (R/R arms)

The README's gate has a rollout part: the rollout gate 0, with `summarize.py --brief` saying `R/R gate PASS on every step`. In B1, B3 and B5, `train.log` has no `rollout_corr/rlk_digests_compared`, `rlk_velocity_mismatch` or `rlk_mean_mismatch` on any step (only the training-side `actor/rollout_corr/rlk_train_*` metrics and the log-ppl metrics, which are 0). `summarize.py` therefore sets `rr_gate_pass` to null and `--brief` prints `steps 8: -`. Reported as is, not rerun: the rollout part of the gate is not measured in these runs (not failed).

## Per step

**B1 (rr, clip 1e-4)**

| step | ratio_mean | ratio_std | ppo_kl | pg_clipfrac | clipfrac lower | clipfrac higher | log_ppl_abs_diff | log_ppl_diff_max | train velocity / mean mismatch | reward mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3813 |
| 2 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3494 |
| 3 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3751 |
| 4 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3823 |
| 5 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3818 |
| 6 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.5078 |
| 7 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3924 |
| 8 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.4236 |

**B2 (stock, clip 1e-4)**

| step | ratio_mean | ratio_std | ppo_kl | pg_clipfrac | clipfrac lower | clipfrac higher | log_ppl_abs_diff | log_ppl_diff_max | train velocity / mean mismatch | reward mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.9999983475 | 0 | 1.66e-06 | 0.0000 | 0.0000 | 0.0000 | 6.91e-06 | 1.66e-06 | - | 0.3832 |
| 2 | 0.9999854198 | 0 | 1.46e-05 | 0.0078 | 0.0078 | 0.0000 | 1.84e-05 | 1.46e-05 | - | 0.3460 |
| 3 | 0.9999827663 | 0 | 1.72e-05 | 0.0052 | 0.0052 | 0.0000 | 2.02e-05 | 1.72e-05 | - | 0.3628 |
| 4 | 0.9999769263 | 0 | 2.31e-05 | 0.0104 | 0.0104 | 0.0000 | 2.52e-05 | 2.31e-05 | - | 0.3724 |
| 5 | 0.9999861301 | 0 | 1.39e-05 | 0.0052 | 0.0052 | 0.0000 | 1.86e-05 | 1.39e-05 | - | 0.3600 |
| 6 | 0.9999963835 | 0 | 3.63e-06 | 0.0000 | 0.0000 | 0.0000 | 9.07e-06 | 3.63e-06 | - | 0.4927 |
| 7 | 0.9999934781 | 0 | 6.53e-06 | 0.0000 | 0.0000 | 0.0000 | 1.29e-05 | 6.53e-06 | - | 0.3742 |
| 8 | 0.9999933876 | 0 | 6.62e-06 | 0.0000 | 0.0000 | 0.0000 | 1.33e-05 | 6.62e-06 | - | 0.4100 |

**B3 (rr, clip 1e-5)**

| step | ratio_mean | ratio_std | ppo_kl | pg_clipfrac | clipfrac lower | clipfrac higher | log_ppl_abs_diff | log_ppl_diff_max | train velocity / mean mismatch | reward mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3831 |
| 2 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3486 |
| 3 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3802 |
| 4 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3750 |
| 5 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3606 |
| 6 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.4619 |
| 7 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3756 |
| 8 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.4115 |

**B4 (stock, clip 1e-5)**

| step | ratio_mean | ratio_std | ppo_kl | pg_clipfrac | clipfrac lower | clipfrac higher | log_ppl_abs_diff | log_ppl_diff_max | train velocity / mean mismatch | reward mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.9999989093 | 0 | 1.1e-06 | 0.2083 | 0.1250 | 0.0833 | 7.09e-06 | 1.1e-06 | - | 0.3807 |
| 2 | 0.9999850982 | 0 | 1.49e-05 | 0.6094 | 0.5365 | 0.0729 | 1.85e-05 | 1.49e-05 | - | 0.3437 |
| 3 | 0.9999827671 | 0 | 1.72e-05 | 0.6432 | 0.5990 | 0.0443 | 1.96e-05 | 1.72e-05 | - | 0.3644 |
| 4 | 0.9999790840 | 0 | 2.09e-05 | 0.7214 | 0.6927 | 0.0286 | 2.27e-05 | 2.09e-05 | - | 0.3700 |
| 5 | 0.9999860893 | 0 | 1.39e-05 | 0.6328 | 0.5234 | 0.1094 | 1.95e-05 | 1.39e-05 | - | 0.3527 |
| 6 | 0.9999972677 | 0 | 2.74e-06 | 0.3125 | 0.2214 | 0.0911 | 8.54e-06 | 2.74e-06 | - | 0.4889 |
| 7 | 0.9999926056 | 0 | 7.4e-06 | 0.4948 | 0.3620 | 0.1328 | 1.38e-05 | 7.4e-06 | - | 0.3910 |
| 8 | 0.9999928563 | 0 | 7.16e-06 | 0.4505 | 0.3516 | 0.0990 | 1.31e-05 | 7.16e-06 | - | 0.4030 |

**B5 (rr, clip 1e-6)**

| step | ratio_mean | ratio_std | ppo_kl | pg_clipfrac | clipfrac lower | clipfrac higher | log_ppl_abs_diff | log_ppl_diff_max | train velocity / mean mismatch | reward mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3796 |
| 2 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3480 |
| 3 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3812 |
| 4 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3824 |
| 5 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3928 |
| 6 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.4985 |
| 7 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.3918 |
| 8 | 1.0000000000 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 0 / 0 | 0.4111 |

**B6 (stock, clip 1e-6)**

| step | ratio_mean | ratio_std | ppo_kl | pg_clipfrac | clipfrac lower | clipfrac higher | log_ppl_abs_diff | log_ppl_diff_max | train velocity / mean mismatch | reward mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.9999987981 | 0 | 1.21e-06 | 0.8646 | 0.4870 | 0.3776 | 6.68e-06 | 1.21e-06 | - | 0.3806 |
| 2 | 0.9999859861 | 0 | 1.4e-05 | 0.9635 | 0.7604 | 0.2031 | 1.75e-05 | 1.4e-05 | - | 0.3512 |
| 3 | 0.9999811808 | 0 | 1.88e-05 | 0.9688 | 0.7943 | 0.1745 | 2.19e-05 | 1.88e-05 | - | 0.3632 |
| 4 | 0.9999759044 | 0 | 2.41e-05 | 0.9870 | 0.9089 | 0.0781 | 2.58e-05 | 2.41e-05 | - | 0.3679 |
| 5 | 0.9999869789 | 0 | 1.3e-05 | 0.9505 | 0.7396 | 0.2109 | 1.74e-05 | 1.3e-05 | - | 0.3622 |
| 6 | 0.9999963725 | 0 | 3.64e-06 | 0.8958 | 0.5547 | 0.3411 | 9.12e-06 | 3.64e-06 | - | 0.4783 |
| 7 | 0.9999916777 | 0 | 8.33e-06 | 0.9531 | 0.6641 | 0.2891 | 1.43e-05 | 8.33e-06 | - | 0.3712 |
| 8 | 0.9999921513 | 0 | 7.86e-06 | 0.9401 | 0.6562 | 0.2839 | 1.36e-05 | 7.86e-06 | - | 0.4023 |

B200 reference (README): P/P `pg_clipfrac` 0-0.016 at 1e-4, 0.17-0.76 at 1e-5, 0.87-0.97 at 1e-6; R/R step 268-291 s, P/P 252-269 s; peak R/R 81,340 MiB, P/P 69,350 MiB.
