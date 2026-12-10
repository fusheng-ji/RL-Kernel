# E3 `armb1209`: cancelled attempt (not a result)

**What happened.** The run step was cancelled on 2026-12-10 at 02:33:01 UTC (03:33 CET) by an operator-side
cleanup: a dispatcher test on the operator side cancelled the step. The run itself had not failed. No error,
no out of memory, no hang and no NaN / inf occurred.

**When in the run.**
- Started 2026-12-09 ~17:55 UTC; trainer step 0 logged at 18:20 UTC.
- Trainer step 74 (rollout 74) was logged at 02:32:51 UTC. It was the last complete step: steps 0-74, 75 of 100.
- The cancel came 10 s later, while the weights were being sent to the SGLang engines after step 74, before
  rollout 75 started.

**Not resumed** (owner's decision). A resumed run would be two runs spliced together, which is not E3. The full
rerun is a new attempt with a new `TAG`.

**What this attempt shows.**
- Gates (`e3_gates.txt` / `e3_gates.json`, run on the run directory after the cancel):
  - `train_ok` False: no `train rc` line; trainer steps 75-99 are missing.
  - `env_ok` True, `readback_ok` True, `contract_ok` True.
- Readback: every rank 0-7 has 4800 forwards (2400 with gradients). Every one has 48 logical visits, is complete
  and is `fallback_free`. No forward was left incomplete by the cancel.
- Mean strict step time over steps 0-74: 410.8 s.

**Files.**
- `h6_rc.txt` was written by hand: `h6_strict.sh` never returned, so it wrote none.
- `e3_gates.*` and `e3_collect.log` / `reports/` were made afterwards on the unchanged run directory, with the
  scripts at `8c0cd2b50`:
  - gates on a login node (Python standard library only);
  - collector inside the Miles image on a CPU-only node.
- `job.out` is the stage log. Its last lines `stage rc=0` / `pipe rc=0` are not the run's result: the line
  `CORRECTION ...` appended after them says why.
- ETA checks: `eta_step3.txt` and `eta_step20.txt` as in the runbook. The `eta_step20-*` files are reruns of the
  step-20 check: against the job end, against the window, and with the newer `e3_eta.py` (`df6261186`).

**What is kept.**
- Returned here, as the E3 list of the runbook: gates, `h6_rc.txt`, `arith.txt`, `strict_launch_env.txt`, the
  collector log and reports, `readback/` (gzipped), `run/train.log`, `run/h100_config.txt`, GPU memory and SGLang
  metrics, live checksums, node checks, Ray logs, `job.out` and the ETA files.
- Kept on the cluster, not returned:
  - `run/dump` (steps 0-74);
  - the HF exports after rollouts 32 and 65;
  - `run/ckpt/rollout/{32,65}` (rollout-side state only: `executor/state.pt`, `data_source/state.pt`, debug events).
