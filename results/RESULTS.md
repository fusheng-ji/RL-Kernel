# H100 results: #872 T25 vLLM R3: H12 (handoff `81770b68a`) and H3X (handoff `620f5a906`)

Run as the README's "Run on 4-GPU nodes": `stage.sh <RLK> <AREAL> <OUT> <MODEL> <GSM8K> H12 <CLUSTER_ENV>` in one step on node-a of a
2 x 4 H100 allocation (the whole node, 4 GPUs; H1 on GPU 0, H2 on GPU 1), 2026-12-13 07:56-08:08 CET. Fresh checkouts, clean
before and after (`rlk status after []`, `areal status after []`); nothing installed, no other variables set.

**H3X** was run later, on 2026-12-13, on two 4-GPU nodes, and has its own sections below: two attempts that
were not green because of our launch (an empty host list at 16:28 CET on `81770b68a`; an inherited `CUDA_HOME` that loaded
libcudart 12 and 13 together, on `620f5a906`, 16:38-17:13 CET), and the green run on `620f5a906` with the job's node list
set to both nodes and `CUDA_HOME` unset (17:16-17:41 CET, results commit `d86415972`). The two earlier attempts are not
results of H3X; they are kept in `not-green-attempts/`. The H12 results in this file ran at `81770b68a`; the H3X green run
ran at `620f5a906`.

## env.txt (H1; H2 the same lines, its last line `rlk status after []`)

```
rlk HEAD 81770b68ad610241afb71bd46d53d9de10aa9fc0
rlk HEAD:rl_engine 79fda6a00e4521c1f17d49dc9c4be1993b0c9f95
rlk HEAD:tests 6c168c25b4c4889a1129d4c9b4da948c5e2e3ff0
rlk HEAD:scripts 7701d7b07fad9eb7d713a5cd078ff453151f11c0
rlk HEAD:h100-handoff f28ec54b74e572f5dab430dc70c6d2193a145d56
rlk status []
areal HEAD^{tree} acafaf590800f52b80de7eae0cf3624b81976c76
areal HEAD^ 3b833a7790dd4d4efcbe105a227b78a156a5d25e
areal status []
torch 2.10.0+cu129 12.9 NVIDIA H100 1
vllm 0.19.1
megatron 0.19.0
imports areal_from_clone True rl_engine_from_rlk True
model qwen3_moe 1024 28 232 8 384
dry_run 0 h3_args []
rlk status after []
areal status after []
```

## exits.txt

```
TA exit=0
TB exit=0
L exit=0
SN exit=0
SS exit=0
eager exit=0
compiled exit=0
```

## Tests (H1)

- **TA** (`tests-rlk.txt`): 104 passed, 1 skipped. `-rs`: `SKIPPED [1] tests/integrations/engines/train/megatron/test_megatron_strict_moe.py:428: could not import 'miles.utils.replay_base': No module named 'miles'`.
- **TB** (`tests-areal.txt`): 97 passed, no skips.

## L (`H1/layer-invariance.json`)

`pass` true. `max_diff_rows` 0 for each weight set (`random`, `layer0`, `layer27`); router_logits, topk_ids, gate_weights and hidden
differ in 0 rows at every row count (16, 17, 64, 100, 256, 1000, 1023, 1024, 1025, 2048, 4096, 8192). Provenance: backend `rlkernel.moe_strict.v1`, router_projection `rlkernel.router_projection.cublaslt_fixed_chunk_fp32.v1`, route `contracts.moe_hybrid.reference_route`, expert_gemm `rlkernel.moe_grouped_gemm.torch_grouped_mm.v1`, activation `swiglu.fp32`, combine `contracts.moe_hybrid.reference_combine`, router_contract `sm90_cublaslt_fixed_chunk`.

## SN / SS (`H1/server-native/smoke.json`, `H1/server-strict/smoke.json`)

| | pass | S1 r3 off | S2 routes | S3 repeat | S4 agenerate | S5 pause / resubmit | marks |
|---|---|---|---|---|---|---|---|
| SN (strict false) | true | ok, 8 tokens | ok, 3 requests (27 / 28 / 29 rows x 224) | ok | ok, 29 x 224 | ok, 419 x 224, paused, abort + length, 400 generated | - |
| SS (strict true) | true | ok, 8 tokens | ok, the same | ok | ok, 29 x 224 | ok, the same | ok: 2 servers, bound 28 / capture 28 each |

## H2 (`H2/eager-r3.json`, `H2/compiled-r3.json`)

| mode | pass | routed_ok | per-layer bitwise | bound_ok | generated_ok |
|---|---|---|---|---|---|
| eager | true | true (4 requests, `strict_equal_per_layer` true on all 28 layers of each) | training recompute bitwise on 28 of 28 layers, max_abs 0 (`recompute_ok` true) | true | true |
| compiled | true | true (4 requests, ids and shapes ok) | - (not part of the compiled report) | true | true |

## H3X on 81770b68a: not green, a launch failure (not a Ray placement result)

8m (node-a, node-b), 2026-12-13 16:26-16:29 CET, files in `not-green-attempts/H3X-81770b68a/`. Both arms ended with
`exit=ray` after 47 s: `H3/ray.txt` "ray up: worker step exited (ray-worker.log)", `H3/ray-worker.log`
"srun: error: Hostlist is empty!". Neither vLLM nor training started.

Cause: our launch. `stage.sh` finds the Ray worker node with `other_node()`, from `SLURM_JOB_NODELIST`. We started
`stage.sh` in a step from the login node (`srun --jobid ... -w node-a -N1`), and in such a step `SLURM_JOB_NODELIST`
holds node-a only, so the worker's `srun -w` got an empty host list. Inside the held two-node allocation the README
assumes, it lists both nodes. **This attempt says nothing about Ray's memory detection or placement** (the question of
#872's owner): the worker never started. The pre-check before it (relaxed as asked: >= 16 CPUs and 4 GPUs in a step
on node-b, memory by `free -g`, an unreadable cgroup `memory.max` not a failure) passed: 64 CPUs, 4 GPUs, 705 / 706 GiB
available; `launch.txt` and `precheck-probe.txt` have it. H3X ran again on the fixed handoff `620f5a906` (separate
commit).

## H3X on 620f5a906, first try: not green, a launch-environment failure (not a TE or H3X result)

8m (node-a, node-b), 2026-12-13 16:38-17:13 CET, files in `not-green-attempts/H3X-620f5a906-cudahome/`. Ray came up on
both nodes (`H3/ray.txt`: 2 nodes, 8 GPUs, each cpu 32, gpu 4, memory 288 GiB, object store 16 GiB; head and worker
"Local node IP" differ). vLLM started and the actor model was built with Transformer Engine layers (no `TypeError`,
mbridge `build_model` passed). The native arm then failed in `compute_logp` on actor/0 and actor/1: `RuntimeError:
Multiple libcudart libraries found: libcudart.so.12 and libcudart.so.13` in TE's `fused_attn.py`
(`actor-libcudart-excerpt.txt`; `fileroot` itself is not sent, README). `run.log` had no new line after "Retrying
(attempt 1/3)" at 16:48:37 CET; on the user's word we cancelled the step at 17:13 CET (`stage.out`: srun exit 137);
the strict arm did not start.

Cause: our launch environment. Our scheduler's `common.sh` (shared with the G6 scripts) exports `CUDA_HOME=<a CUDA 13
home>`, and the H3X step inherited it. `<CLUSTER_ENV>` keeps a set `CUDA_HOME` (`${CUDA_HOME:-<its CUDA 12.9>}`) and puts
`$CUDA_HOME/lib` first on `LD_LIBRARY_PATH`, so the CUDA 13 runtime was loaded next to the venv's CUDA 12.9 one (torch
2.10.0+cu129). Transformer Engine is installed (2.11.0, cu12); apex is not (the Megatron "Transformer Engine and Apex
are not installed" warning is about apex). **Not a TE result and not an H3X result**; `h3x-checks.txt` has the checks.
H3X ran again on 620f5a906 with `CUDA_HOME` unset in the step (separate commit). The launch also set
`SLURM_JOB_NODELIST` to the job's two nodes (see the 81770b68a attempt); `launch.txt` has both deviations.

## H3X on 620f5a906, CUDA_HOME unset: green (both arms)

8m (node-a, node-b), 2026-12-13 17:16-17:41 CET, `H3/` (README Results, without `*/fileroot` and `*/name_resolve`) and
`H3-launch/` (this run's `launch.txt`, pre-check probe, libcudart check, stage output).

- `H3/exits.txt`: `H3-native exit=0 seconds=681`, `H3-native check=0`, `H3-strict exit=0 seconds=696`, `H3-strict check=0`.
- `verdict.json` `pass: true` in both arms: `steps` (4 of 4 committed), `routes` (every step `replay_fraction_active` 1,
  `skip_fraction_active` 0, no invalid samples), `logp_stats`, `probe`; native also `native`; strict also
  `megatron_strict` and `vllm_strict`.
- Recorded, not gated: `agreement` 0.726 (native), 0.834 (strict). `rollout_train_logp_abs_diff` avg per step 1-4: native
  0.00868, 0.01041, 0.00664, 0.00641 (max 0.698, 0.858, 0.507, 0.571); strict 0.00728, 0.00886, 0.00691, 0.00633
  (max 0.500, 0.625, 0.462, 0.384). `final_reward/avg` 0 at every step in both arms (as logged).
- Ray: 2 nodes, 8 GPUs; each node cpu 32, gpu 4, memory 288 GiB, object store 16 GiB (`H3/ray.txt`; the fixed resources
  of 620f5a906). Head and worker "Local node IP" differ.
- Launch deviations (`H3-launch/launch.txt`): (1) the step sets `SLURM_JOB_NODELIST` to the job's two nodes (both
  names equal the nodes' short host names); (2) `CUDA_HOME` unset and the CUDA 13 bin removed from `PATH` before the
  srun and in the step, so `cluster_env.sh` uses its own CUDA 12.9: the srun process had no `CUDA_HOME`, and a short step
  before the run (`cluster_env.sh` sourced) found only `libcudart.so.12` on `LD_LIBRARY_PATH`; (3) the relaxed memory
  pre-check (`free -g` available 705 / 706 GiB; Ray worker probe step 64 CPUs, 4 GPUs).
