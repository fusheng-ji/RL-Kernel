# H100 handoff: #872 task 25, vLLM R3 (router replay with vLLM rollout), H1-H3 (2026-12-11)

One 8xH100 node, **3 h allocation** (expected about 2 h; the caps add up to about 2.5 h). One `srun`; `stage.sh`
runs everything and stops each step at its cap.

## Why

RL-Align/RL-Kernel#872 task 25. AReaL's R3 (rollout routes replayed in Megatron training) is SGLang-only. Two changes
make it work with vLLM rollout, with and without RL-Kernel's strict MoE layer:

- **A, RL-Kernel (this branch's code, `7028c28a2` + `a324ba3fa`, on `areal-dev` `592b4445e`):** the strict vLLM MoE op hands its
  route (`topk_ids`) to vLLM's routed-experts capturer, so `--enable-return-routed-experts` returns the routes the
  strict layer used. Capture inside the op also works under `torch.compile` and CUDA graphs.
- **B, AReaL (`areal-vllm-r3.patch` in this directory, on public `RL-Align/AReaL` `3b833a7`, branch
  `rl-kernel-integration`):**
  - vLLM rollout plus `rollout.return_routed_experts` now enables R3 (vLLM flag plus Megatron router replay), where
    it used to refuse;
  - AReaL's vLLM server adds `choices[i].routed_experts` to `/v1/completions` on vLLM 0.19.1, which lacks the
    field (newer vLLM has it, in the same format);
  - the client decodes and checks it, and keeps full-prefix rows over abort and resubmit.

B200 (vLLM 0.30 and 0.19.1, router contract in dry-run mode) passed both pieces. A B200 dry run of this package, in a
vLLM 0.19.1 + Megatron 0.19 venv with this model, passed every H1 and H2 gate (except the SM90 skips).
- **H3 was not dry-run.** That venv has no Transformer Engine, and mbridge builds its layers and maps its weights
  only with it; the bundle has it.
- **Also not covered on B200:** the SM90 router contract and the AReaL bundle environment.

The model is **ATH-MaaS/Marco-Nano-Instruct**:
- `qwen3_moe`, 8.0 B parameters (0.6 B active);
- H1024, 28 layers, 232 experts, top-8, F384, tied embeddings, no shared expert, every layer MoE.

Its router shape (1024x232) and expert GEMM shape are new for the strict layer, so H1 checks them before H3 uses
them.

## What runs

| Stage | GPUs | What | Cap |
|---|---|---|---|
| **H1** | 1 (GPU 0) | TA: RL-Kernel strict MoE tests, plus the Megatron binding tests. TB: AReaL R3 and vLLM tests, with the patch. L: the strict layer's row invariance at the Marco shape (random weights, plus layers 0 and 27). SN/SS: AReaL's vLLM server with routes, native MoE (SN) and strict MoE (SS), S1-S5 | 10 + 10 + 10 + 15 + 15 min |
| **H2** | 1 (GPU 1, alongside H1) | `scripts/check_vllm_strict_moe.py --routed-experts` on the model, in-process vLLM, strict layer: eager (captured routes == strict ids recomputed from each block's input) and compiled (`torch.compile` + CUDA graphs) | 20 + 20 min |
| **H3** | 8 | AReaL GRPO on GSM8K (`examples/r3/gsm8k_rlvr`): vLLM rollout `vllm:d2p1t1`, Megatron actor `megatron:d3p2t1`, R3 on, synchronous, 4 steps of 8 prompts x 4 samples. Native arm, then strict arm | 45 + 45 min |

The two H3 arms run the same config (`h3.yaml`). They differ only in `RL_KERNEL_VLLM_STRICT_MOE` and
`RL_KERNEL_MEGATRON_STRICT_MOE`.
- **Strict rollout** needs TP1 (all experts on one GPU).
- **Strict training** needs TP = EP = 1, so the actor is DP3 x PP2.
- **Aux losses:** both arms train without them (`moe_aux_loss_coeff = 0`), because the strict binding refuses them.

**How RL-Kernel reaches the processes (nothing is installed):**
- `stage.sh` puts the AReaL clone, this checkout, this directory and `plugin/` on `PYTHONPATH`.
- `plugin/` holds a `.dist-info` with one vLLM general plugin, `t25_r3`, selected with `VLLM_PLUGINS=t25_r3`. It
  installs the strict layer when `RL_KERNEL_VLLM_STRICT_MOE=1`.
- In Megatron, `actor.megatron.numerics_backend=t25_r3_backend:make` (AReaL's numerics-backend hook) installs the
  strict binding when `RL_KERNEL_MEGATRON_STRICT_MOE=1`. It also adds a read-only probe on every `MoELayer` (below).
- `stage.sh` sets the router contract env itself (`CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1`).

## Commits

| Piece | Where it comes from | Check in `env.txt` |
|---|---|---|
| RL-Kernel | this branch: `7028c28a2` (A), `a324ba3fa` (the check script reads the model's MoE shape), plus this directory | `rlk HEAD`, `HEAD:rl_engine`, `HEAD:tests`, `HEAD:scripts` (values in Gates) |
| AReaL | `git clone https://github.com/RL-Align/AReaL.git`, `git checkout --detach 3b833a7790dd4d4efcbe105a227b78a156a5d25e`, `git am areal-vllm-r3.patch` | `areal HEAD^{tree} acafaf590800f52b80de7eae0cf3624b81976c76`, `areal HEAD^ 3b833a7790dd4d4efcbe105a227b78a156a5d25e` |

The commit id after `git am` depends on the committer and date. The tree id does not, and it equals the tree of the
B200-tested AReaL commit.

## Environment, model, data

- **Python:** the AReaL bundle venv of the task 22/23 runs (vLLM 0.19.1, torch 2.10, Megatron, mbridge). Only its
  `python` is used. The patched AReaL clone comes first on `PYTHONPATH`, ahead of the bundle's own AReaL. TB shows
  whether the bundle's packages fit AReaL `3b833a7`.
- **Model:** `ATH-MaaS/Marco-Nano-Instruct` at revision `4ff10d07e506d5d492a70b1d3be1a4e2ee6a1823`, about 16 GB:
  ```bash
  huggingface-cli download ATH-MaaS/Marco-Nano-Instruct --revision 4ff10d07e506d5d492a70b1d3be1a4e2ee6a1823 --local-dir <MODEL>
  ```
- **Data:** GSM8K (`openai/gsm8k`, the same copy as the task 22 runs, or `huggingface-cli download openai/gsm8k
  --repo-type dataset --local-dir <GSM8K>`). `stage.sh` runs offline (`HF_HUB_OFFLINE=1`).

## Gates

**Every stage's `env.txt`:**
- `rlk HEAD:rl_engine 79fda6a00e4521c1f17d49dc9c4be1993b0c9f95`, `rlk HEAD:tests 6c168c25b4c4889a1129d4c9b4da948c5e2e3ff0`, `rlk HEAD:scripts 7701d7b07fad9eb7d713a5cd078ff453151f11c0`;
- `areal HEAD^{tree} acafaf590800f52b80de7eae0cf3624b81976c76` and `areal HEAD^ 3b833a7790dd4d4efcbe105a227b78a156a5d25e`;
- every `status` and `status after` line is `[]`;
- `imports areal_from_clone True rl_engine_from_rlk True`;
- the torch line names an H100; `vllm 0.19.1`; a `megatron` line;
- `model qwen3_moe 1024 28 232 8 384`;
- `dry_run 0 h3_args []`.

**H1** (`H1/exits.txt`: `TA`, `TB`, `L`, `SN` and `SS` all `exit=0`):
- **TA:** `104 passed, 1 skipped` if the bundle has no Miles (the skip is the Miles replay test). The B200 dry run had 100 passed and 5 skipped: those 4 strict-layer tests skip off SM90. No test is skipped for "router contract is SM90".
- **TB:** `97 passed` (B200 dry run: 97 passed).
- **L:** `layer-invariance.json` has `"pass": true`, `max_diff_rows` 0 for `random`, `layer0` and `layer27`, and
  `provenance.router_contract` is `sm90_cublaslt_fixed_chunk`.
- **SN:** `server-native/smoke.json` has `"pass": true` and `"strict": false`.
- **SS:** `server-strict/smoke.json` has `"pass": true` and `"strict": true`. Its `marks` shows every model-building
  process with `bound` 28 and `capture` 28.

**H2** (`H2/exits.txt`: `eager` and `compiled` `exit=0`):
- `eager-r3.json`: `"pass": true`, `routed_ok` true, `bound_ok` true, every layer `bitwise: true`.
- `compiled-r3.json`: `"pass": true`, `routed_ok` true.

**H3** (`H3/exits.txt`):
- `H3-native exit=0`, `H3-native check=0`, `H3-strict exit=0`, `H3-strict check=0`.
- `verdict.json` of each arm, `"pass": true`:
  - `steps`: at least 3 of 4 steps committed;
  - `routes`: every step has `r3/replay_fraction_active` 1, `r3/skip_fraction_active` 0 and no invalid samples. Every
    sample carried routes, and every router-stage micro-batch replayed them;
  - `logp_stats`: every step logs `compute_logp/r3/rollout_train_logp_abs_diff`;
  - `probe`: all 28 layers saw `REPLAY_FORWARD`, with target rows equal to the layer's token rows;
  - native only, `native`: no strict operator, and the vLLM plugin loaded with `strict: false`;
  - strict only:
    - `megatron_strict`: every actor rank bound its MoE layers (14 per pipeline stage) and consumed replay entries
      (`replayed_calls.megatron > 0`);
    - `vllm_strict`: every model-building vLLM process bound 28 layers and hands all 28 to the capturer, from this
      checkout's `rl_engine`.

**Recorded, not gated:**
- `agreement`: per layer, the fraction of replayed rows whose top-k id set equals the layer's own route on the
  training inputs. In the strict arm this is the strict router on Megatron's hidden states; in the native arm, FP32
  logits top-k.
  - It is below 1 in both arms. Rollout and training run different attention and norm kernels, so each MoE layer's
    input differs between the two, and with it some routes.
  - This is why R3 is needed. Strict MoE makes the MoE layer itself agree, given the same input.
- The rollout/train logp-diff statistics per step, the rewards, and the seconds per arm.

**What the answers mean:**
- **All gates pass:** vLLM R3 works end to end on H100, with the native MoE and with the strict layer: routes come
  back through AReaL's server on 0.19.1, decode, and replay in Megatron, and strict rollout captures the strict route.
  The AReaL change can then go up for review (where it lands is still open), and A can join the task 25 stack.
- **L fails:** the strict router or grouped GEMM is not row-invariant at 1024x232 / F384 on H100. H3's strict arm
  still shows R3 plumbing, but not strict evidence for this model.
- **TB fails on imports:** the bundle's packages do not fit AReaL `3b833a7`. Report the missing or mismatched
  packages; nothing else from TB counts until that is fixed.
- **SN passes, SS fails:** a problem in the strict capture on vLLM 0.19.1. `marks` and the server log show whether
  the layers were bound.
- **H3 native fails before step 1:** loading Megatron at this shape (mbridge, tied embeddings, 232 experts) or the
  layout. Send `run.log`.

## Placeholders

- `<REPO>`: an RL-Kernel clone.
- `<RLK>`: a clean worktree of this branch.
- `<AREAL>`: the patched AReaL clone (above).
- `<OUT>`: an empty output directory.
- `<MODEL>`, `<GSM8K>`: as above.
- `<PY>`: the bundle venv's `python`.
- `<PART>`, `<ACCOUNT>`: your Slurm partition and account. Job names stay `exp`.

## Rules

These are the same as for the other handoffs:
- Use fresh checkouts and an idle node, and leave the trees clean.
- Install nothing and set no other variables; `stage.sh` sets what it needs.
- Report failures as they are: keep the logs and change nothing.
- Push only the results branch `handoff/h100-rfc872-t25-vllm-r3-results-20261211`. Leave out the model, `H3/*/fileroot`
  and `H3/*/name_resolve`.
- Redact as before: no host names, node numbers, job ids, user names, absolute paths, IP addresses, PCI ids, GPU UUIDs
  or virtual-env directory names in anything pushed. That includes the AReaL and vLLM logs.
- Use `git commit -s` and add no AI attribution lines.

## Checkout (login node)

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc872-t25-vllm-r3-20261211
git worktree add --detach <RLK> FETCH_HEAD
git clone https://github.com/RL-Align/AReaL.git <AREAL>
git -C <AREAL> checkout --detach 3b833a7790dd4d4efcbe105a227b78a156a5d25e
git -C <AREAL> -c user.name=handoff -c user.email=handoff@localhost am <RLK>/h100-handoff/rfc872-t25-vllm-r3-20261211/areal-vllm-r3.patch
git -C <AREAL> rev-parse 'HEAD^{tree}'   # acafaf590800f52b80de7eae0cf3624b81976c76
mkdir -p <OUT>
cp <RLK>/h100-handoff/rfc872-t25-vllm-r3-20261211/README.md <OUT>/README-t25-vllm-r3.md
```

## Run (one node, 8 GPUs)

```bash
srun -p <PART> -A <ACCOUNT> -J exp -N 1 --gres=gpu:8 --exclusive -t 03:00:00 \
  env PATH=$(dirname <PY>):$PATH bash <RLK>/h100-handoff/rfc872-t25-vllm-r3-20261211/stage.sh \
  <RLK> <AREAL> <OUT> <MODEL> <GSM8K> ALL
```

`ALL` runs H1 and H2 side by side (GPUs 0 and 1), then H3 on all 8. If the allocation is lost part way, rerun only
what is missing (`H1`, `H2` or `H3` in place of `ALL`). H3 needs the whole node to itself: at the end of each arm it
kills this account's leftover AReaL and vLLM processes on the node.

## Results

Push `<OUT>` (without the excluded directories) to `handoff/h100-rfc872-t25-vllm-r3-results-20261211`. Add a
`RESULTS.md` that gives:
- the three `env.txt` files and all `exits.txt` lines;
- the test counts and the `-rs` skip lists (TA, TB);
- L: `pass`, `max_diff_rows` per weight set, and `provenance`;
- SN/SS: `pass` and S1-S5, plus `marks` for SS;
- H2: `pass`, `routed_ok`, per-layer `bitwise`, and `bound_ok`/`generated_ok` for both modes;
- H3, per arm: the `check.log` line, the `verdict.json` gates, `agreement`, `seconds` from `exits.txt`, and the reward
  and `rollout_train_logp_abs_diff` per step from `stats.jsonl`.
