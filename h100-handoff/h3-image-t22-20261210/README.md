# H100 handoff T22: H3-Image stock arm, verl-omni's own recipe, 100 steps on 1 x 4 H100 (2026-12-10)

## Why

RFC #738 (MiniMax-H3-Image). So far no H3-Image run has trained for many steps: the image rows' evidence is the six-step PDD trajectory, single calls and grid checks, and the only multi-step run is verl-omni's H3-Image recipe for 4 steps on B200 (2026-11-30). T22 is the stock arm of a 100-step comparison: verl-omni's own MiniMax-H3-Image FlowGRPO LoRA recipe (upstream verl-omni #912), unmodified and started through its own launcher, for 100 training steps on one node of 4 H100. It gives the native baseline that a later RL-Kernel arm (strict rollout and actor) is compared with: time per step and per phase, the rollout-vs-actor log-prob gap the recipe reports every step, the reward over 100 steps, and peak GPU and host memory.

No RL-Kernel code runs in T22, and nothing is built.

## Code

Two clean checkouts, outside the RL-Kernel tree, on a file system the node sees. Change no file in either.

```bash
git init -q <VERL> && git -C <VERL> fetch --depth 1 https://github.com/verl-project/verl.git 2b4ed6826a39205838d0ca004bdd942334dbe4b6 && git -C <VERL> checkout -q FETCH_HEAD
git init -q <VOMNI> && git -C <VOMNI> fetch --depth 1 https://github.com/verl-project/verl-omni.git 19744413618daff71ff4aaa335949dd53d8c6cf1 && git -C <VOMNI> checkout -q FETCH_HEAD
git -C <VERL> rev-parse HEAD     # must be 2b4ed6826a39205838d0ca004bdd942334dbe4b6
git -C <VOMNI> rev-parse HEAD    # must be 19744413618daff71ff4aaa335949dd53d8c6cf1
```

`verl` `2b4ed6826` is the commit the B200 vLLM-Omni venv has installed; `verl-omni` `197444136` is upstream main as of 2026-11-30, the B200 4-step run's commit. `t22.sh` puts both on `PYTHONPATH` (`<VOMNI>:<VERL>`) and checks in `env.txt` that both are imported from these checkouts. Nothing is installed into `<VO>`: it has every other package verl and verl-omni import (T13-b's frozen list was made from the same B200 venv; only `verl`, `verl-omni` and two packages the recipe does not import, `imagebind` and `pytorchvideo`, are missing from it).

One file in this folder changes what the recipe runs: `verl_jpeg_reward.py`. At `197444136`, the recipe's reward `jpeg_compressibility.compute_score(solution_image, extra_info)` does not accept the `data_source` and `ground_truth` keywords the reward manager passes, so step 1 fails. The shim drops them and returns the same score. The B200 runs use it too. The prompts are `data/train.parquet` (16 prompts) and `data/test.parquet` (4, unused: validation is off); with 8 prompts per step this is 2 steps per epoch, and `t22.sh` sets `trainer.total_epochs` to cover `STEPS`.

## Environment and weights

Nothing new: T13-b's venv and serving view.

| `t22.sh` variable | What | From |
|---|---|---|
| `VO` | vLLM-Omni `6039984e` venv (torch 2.14, vLLM 0.33, Diffusers 0.43, ray 2.60) | T13-b (`<VO>`) |
| `IMGV` | vLLM-Omni serving view of the H3-Image download (with `text_encoder/` from the H3 checkpoint, and `transformer_diffusers/`) | T13-b (`<IMGV>`) |
| `VERL` | the verl checkout above | this task |
| `VOMNI` | the verl-omni checkout above | this task |
| `OUT` | `<OUT>/T22`, empty | this task |
| `THIS_DIR` | this folder | this task |

Optional: `T22_TMP` (default `/tmp`): the node-local folder for the run's temporary files (Ray, vLLM sockets; kept short because vLLM's IPC paths fail when `TMPDIR` is long). The recipe's own output folder (checkpoints, validation) is inside it and is removed at the end; with `save_freq=-1` and validation off nothing is written there that T22 needs.

## Allocation

- One node, 4 H100, **exclusive** (other jobs on the node can remove vLLM-Omni's `/dev/shm` semaphores, as seen on B200 on 2026-12-01). The recipe uses every visible GPU as one of its 4 devices: make exactly 4 visible.
- Host memory: the actor offloads its parameters and optimizer state to host memory. B200 peak: about 460 GiB used by the run (74 GiB before it, 532 GiB peak, `free -m`) on the 4-step dry run. An H100 node with 755 GiB (T19's `host-memory.txt`: 706 GiB available) fits it; a node with less than about 500 GiB available does not, so check `free -g` first and report it in `launch.txt`.
- GPU memory: the recipe gives the rollout engine `gpu_memory_utilization=0.5` of each card. On B200 the dry run held each card to 93 GiB free and scaled that share to the same budget as on an H100 (half of 95,830 MiB): the run itself peaked at about 68,260 MiB (66.7 GiB) per GPU, inside the 93 GiB (`reference/b200/steps4/b200-memory-note.txt`). On H100 nothing is changed: the recipe's 0.5 applies as written.
- Time: on B200 the 4-step check took 1,043 s including start-up (step 1 154 s with about 90 s of warm-up, then about 56 s per step: `gen` 10.5, `old_log_prob` 12.6, `update_actor` 17.0, `update_weights` 15.6). 100 steps on B200 took 1 h 48 min (`reference/b200/steps100/`). On H100 expect it to be slower; ask for 6 h. `TRAIN_TIMEOUT` (default 18,000 s = 5 h) stops the train command; the summary still runs.

## Run

```bash
export VO=<VO> IMGV=<IMGV> VERL=<VERL> VOMNI=<VOMNI> OUT=<OUT>/T22 THIS_DIR=<this folder>
bash $THIS_DIR/t22.sh
```

That is all. `t22.sh` refuses to start if `OUT` is not empty, if a checkout is at another commit or modified, or if verl / verl-omni are not imported from the checkouts. It records the versions (`env.txt`), `nvidia-smi`, GPU memory every 5 s (`smi.csv`) and host memory every 30 s (`host-used-mib.csv`), runs the recipe once with `STEPS=100`, and writes `steps.csv`, `summary.json` and `summary.txt` with `summary.py`.

A short check first is optional: `STEPS=4 OUT=<OUT>/T22-check bash $THIS_DIR/t22.sh` (about 18 min on B200). It does not replace the 100-step run.

Stop rules: if the 100-step run fails (out of memory, a Ray or vLLM error, the timeout), stop, do not change any setting or retry, and report how far it got (`summary.txt` shows the last logged step). Collect everything as below either way.

## What is a pass

`summary.json` `ok: true`, which is completion only:

- `train_exit_0`: the recipe exited 0;
- `steps_1_to_N_logged_once`: steps 1 to 100 each logged once;
- `step_timing_finite`: every step's time is finite;
- `no_nonfinite_grad_step`: the recipe's `train/nonfinite_grad_steps` is 0 on every step.

Reported, not gated: the median step and phase times over steps 2-100 (`gen`, `old_log_prob`, `update_actor`, `update_weights`; step 1 includes about 90 s of warm-up), the per-step rollout-vs-actor log-prob gap (`rollout_corr/logprob_abs_diff_mean` and `_max`; the stock recipe is not bitwise, B200 showed 4e-5 to 1.4e-3), the reward mean in 20-step blocks, and peak GPU and host memory.

## What to commit

Under `results/T22/` on `handoff/h100-h3-image-results-20261123`: everything in `<OUT>/T22` (`argv.txt`, `commits.txt`, `env.txt`, `nvidia-smi.txt`, `smi.csv`, `host-used-mib.csv`, `phases.txt`, `train.log`, `train_rc.txt`, `steps.csv`, `summary.json`, `summary.txt`), plus `launch.txt` with how it was started and any deviation, and a `SUMMARY.md` line. `train.log` carries absolute paths in library warnings and Ray's local addresses: redact as usual (paths, node names, job ids, IPs including the ANSI and URL-encoded forms) and keep every JSON parseable.

## Reference (B200)

`reference/b200/`: `steps4/`, the B200 dry run of `t22.sh` with `STEPS=4` and the H100 memory limits above: `ok: true`, all four gates; steps 2-4 median 55.6 s; rollout-vs-actor log-prob gap per step: mean 3.9e-5 to 1.3e-4, max 2.0e-4 to 1.0e-3; step 1 reward mean -0.2110, the same value as the 4-step run of 2026-11-30 (same seed and prompts). `summary.json`'s `gpu_peak_mib` includes the ballast (87,400 MiB) and the node's idle GPUs 4-7; see `b200-memory-note.txt`.

`steps100/`, the same script and limits with `STEPS=100`: `ok: true`, all four gates; steps 2-100 median 56.0 s (`gen` 11.4, `old_log_prob` 11.8, `update_actor` 17.0, `update_weights` 15.1), step 1 157.5 s; rollout-vs-actor log-prob gap per step: mean 1.5e-5 to 2.9e-4, max 5.1e-5 to 9.8e-3 (median 4.6e-4); reward mean in 20-step blocks -0.221, -0.174, -0.099, -0.032, -0.025 (one seed); the run itself peaked at about 67.1 GiB per GPU and 453 GiB of host memory.
