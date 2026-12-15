# H100 handoff: #872 task 25, R3 control and seeds for PR #1109 (2026-12-15)

**Two 4-GPU H100 nodes (one pair), one step. Expected about 2 h 45 min; book 6 h 30 min** (12 arms with a 30 min cap
each, plus Ray start-up and the comparison). The seeds can also run one per allocation (`T25_H3R_SEEDS`); one seed is
about 55 min, cap 2 h 10 min.

## Why

PR #1109 (the strict vLLM MoE op feeds vLLM's routed-experts capturer) showed vLLM R3 end to end on 2 x 4 H100, one
seed, R3 on only (results branch `d86415972`). Its scope says what is missing:
- no R3-off control, so no evidence that replaying the rollout's routes lowers the rollout/train mismatch;
- one run per arm.

This handoff runs the same two-node GRPO setup with R3 on and R3 off, for the native and the strict MoE, on three
seeds. The code under test is unchanged; only the handoff scripts gained an R3-off mode.

## What runs

Stage `H3R` of `../rfc872-t25-vllm-r3-20261211/stage.sh`, with that directory's `h3_2x4.yaml`:
- **Layout:** as in the earlier H3X run. Rollout `vllm:d4p1t1` on one node, Megatron actor `megatron:d2p2t1` on the
  other. AReaL Ray scheduler, with a fresh Ray cluster per arm.
- **Run:** AReaL GRPO on GSM8K, Marco-Nano-Instruct, 4 synchronous steps of 8 prompts x 4 samples.
- **Arms:** 12, in this order. For seed 1, then 2, then 3:

| Arm | MoE layer (vLLM and Megatron) | R3 |
|---|---|---|
| `s<seed>/native-on` | native | on: vLLM returns routes, Megatron replays them |
| `s<seed>/native-off` | native | off: `rollout.return_routed_experts=false`, `actor.megatron.enable_router_replay=false` |
| `s<seed>/strict-on` | strict (`RL_KERNEL_{VLLM,MEGATRON}_STRICT_MOE=1`) | on |
| `s<seed>/strict-off` | strict | off |

- **Seed:** `seed=<seed>` sets the data order and vLLM's engine seed. AReaL sends no per-request sampling seed (a
  shared one is refused with 4 samples per prompt), so the on and off runs of a seed see the same prompts and start
  from the same weights. Their samples may still differ.
- **Cap:** each arm runs under `timeout 30m`. After each arm, `stage.sh` stops Ray and this account's AReaL and vLLM
  processes on both nodes, then runs `h3_check.py` on it.
- **Comparison:** after the last arm, `h3_compare.py` writes `compare.json` and `compare.md`.

## Commits

- **RL-Kernel:** this branch. `rl_engine`, `tests` and `scripts` are unchanged from the earlier H3X run and from
  PR #1109's head: trees `79fda6a00e4521c1f17d49dc9c4be1993b0c9f95`, `6c168c25b4c4889a1129d4c9b4da948c5e2e3ff0`,
  `7701d7b07fad9eb7d713a5cd078ff453151f11c0`. Only `h100-handoff/` changed:
  - `h3_check.py` gained `--r3 off`;
  - `t25_r3_backend.py` also records MoE calls without replay;
  - `stage.sh` gained `H3R`, and `h3_arm` takes the R3 mode and AReaL overrides;
  - `h3_compare.py` is new.
- **AReaL:** the same as the H3X run. RL-Align/AReaL `3b833a7` plus
  `../rfc872-t25-vllm-r3-20261211/areal-vllm-r3.patch` gives tree `acafaf590800f52b80de7eae0cf3624b81976c76`. The
  clone from that run can be reused if `git status` is clean and the tree matches.
- **Model and data:** as for the H3X run: Marco-Nano-Instruct revision `4ff10d07e506d5d492a70b1d3be1a4e2ee6a1823`, and
  GSM8K.

## Gates

**Every arm** (`H3R/exits.txt`: `H3-s<seed>/<arm> exit=0` and `check=0`; `<arm>/verdict.json` `"pass": true`):
- `steps`: at least 3 of 4 steps committed.
- `logp_stats`: every step logs `compute_logp/r3/rollout_train_logp_abs_diff`. AReaL logs it with R3 on and off.
- **R3 on**, the same gates as the H3X run:
  - `routes`: `replay_fraction_active` 1, `skip_fraction_active` 0, no invalid samples, on every step;
  - `probe`: all 28 layers replayed, row mismatch 0;
  - strict: Megatron ranks bound their layers and consumed replay entries; every model-building vLLM process bound
    28 layers and wired all 28 to vLLM's router (this shows the wiring; the routes gates show capture ran).
- **R3 off**, proving R3 was off while everything else ran:
  - `routes`: `compute_logp/r3/enabled` is 0 on every step, and no replay is reported;
  - `probe`: all 28 layers ran, and none replayed;
  - strict: Megatron bound its layers and replayed nothing; every model-building vLLM process bound 28 layers.
    Its capture count is recorded, not gated: it counts layers wired to a vLLM router at bind time, and vLLM gives
    every router the hook attribute (empty unless R3 is on), so it reads 28 with R3 on or off.
- **Native arms:** no strict operator anywhere.
- **Environment** (`H3R/env.txt`):
  - the three trees above, and AReaL tree `acafaf59…` on `3b833a7`;
  - every status and status-after line is `[]`;
  - `imports areal_from_clone True rl_engine_from_rlk True`;
  - `model qwen3_moe 1024 28 232 8 384`;
  - `dry_run 0 h3_args []`.
- **Ray** (`H3R/ray.txt`): 2 nodes, 8 GPUs, and each node cpu 32, gpu 4, memory 288 GiB, object store 16 GiB.

**The answer, not a gate** (`H3R/compare.md`). Per seed and MoE layer, it gives the step-1 mean
`rollout_train_logp_abs_diff` with R3 on and off, their ratio, and whether the step-1 rollouts look identical. Step 1
is the paired step: same weights, same prompts. Per MoE layer, over the seeds whose on and off arms both pass:
- **"R3 lowers the step-1 rollout/train mismatch":** lower with R3 on in all 3 seeds.
- **"does not lower":** lower with R3 off in all 3 seeds.
- **"mixed":** anything else.
- **"incomplete":** fewer than 3 valid seeds.

Steps 2 to 4 are recorded, but they are not paired: the weights have moved by then. Agreement is recorded only with
R3 on (it needs replay).

## Placeholders

As in `../rfc872-t25-vllm-r3-20261211/README.md`: `<RLK>` is a clean worktree of this branch; `<AREAL>`, `<OUT>`,
`<MODEL>`, `<GSM8K>`, `<PY>`, `<CLUSTER_ENV>`, `<PART>`, `<ACCOUNT>` as there. Job names stay `exp`.

## Run

Inside a held two-node allocation (two 4-GPU nodes), on the first node:

```bash
env -u CUDA_HOME PATH=$(dirname <PY>):$PATH \
  bash <RLK>/h100-handoff/rfc872-t25-vllm-r3-20261211/stage.sh <RLK> <AREAL> <OUT> <MODEL> <GSM8K> H3R <CLUSTER_ENV>
```

These are the two launch conditions of the green H3X run:
- **`SLURM_JOB_NODELIST` lists both nodes,** spelled as their `hostname -s`. A step started from the login node with
  `-w <first node> -N1` sees only one node: set the variable to the job's two nodes before `stage.sh`, as last time.
- **`CUDA_HOME` is unset** (and no CUDA 13 `bin` on `PATH`), so `<CLUSTER_ENV>` uses its CUDA 12.9 and only
  `libcudart.so.12` is loaded.

To run one seed per allocation, set `T25_H3R_SEEDS` to one seed, e.g. `T25_H3R_SEEDS=2`. Give each seed its own `<OUT>`,
or keep one `<OUT>`: arms of other seeds are not touched, `exits.txt` is appended to (each start writes an
`H3R start seeds [...]` line), and `env.txt` is rewritten by the last start.
`h3_compare.py <OUT>/H3R --seeds 1,2,3` can be rerun at the end, on a login node.

**Reruns (bounded):**
- **Ray start-up failure:** `stage.sh` itself retries Ray once per arm (`ray_retry=1` in `exits.txt`). If that fails
  too, the arm is `exit=ray`.
- **Start-up failure outside the arms:** a lost allocation, a launch error before any arm ran, or `exit=ray` after
  the retry. Rerun the affected seeds once, with `T25_H3R_SEEDS`.
- **Failure inside an arm:** a non-zero exit after AReaL started, a timeout, or a failed check. No rerun. Report it
  as it is.

## Results

Push `<OUT>/H3R`, without `*/fileroot` and `*/name_resolve`, to `handoff/h100-rfc872-t25-r3-control-results-20261215`
(one commit on this branch, files under `results/`). Add `launch.txt`: allocation shape, start and end times, and
every deviation from this README.

**Redaction:** before pushing, remove every site, cluster, host and user name, absolute path, job id and IP address
(check with `(?<![0-9.])10\.`).

Return:
- `H3R/exits.txt`, `env.txt`, `ray.txt`, `compare.md`, `compare.json`;
- per arm: `verdict.json`, `check.log`, `stats.jsonl`, `run.log`, `probe/`, `marks/`.

If `run.log` is larger than 5 MB, keep its first and last 2,000 lines.
