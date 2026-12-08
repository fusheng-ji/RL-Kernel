# RFC #924 item 39: Miles Megatron Kimi-K3.1 trainer adapter, evidence

1x NVIDIA B200 (SM100, capability 10.0), torch 2.14.1+cu130. The fixture is Miles' Megatron K3.1 decoder at real layer
shapes, with Miles source `e48b55133a` (Miles #4667) on `PYTHONPATH`. `rl_engine._C` is built in the image from the
branch tree, and every `result.json` records which `_C` was loaded. Arms differ only by `RL_KERNEL_KIMI_K31_*`.

| Directory | Image | Contents |
| --- | --- | --- |
| `k31-image-gates/` | Miles Kimi-K3.1 image (`radixark/miles:kimi-k31`) | `scripts/run_kimi_k31_miles_megatron_gates.sh` on the final code tree (that of branch commit `97acc4541`; `11fd29e16` adds one doc paragraph): GPU tests plus 4L/13L arms |
| `ink2-image-s1/` | Miles image with Megatron-core 0.19.0, TE 2.17, fla 0.5.2 (`versions.txt`) | First 4L run: native, passthrough, strict x2 |
| `ink2-image-s2-ablation/` | same as above | Controls and ablations: native x2, Megatron `deterministic_mode` x2, one-group-strict arms, 13L native/strict x2 |

`ink2-image-*` ran on earlier revisions of the same branch, before the commits were squashed. For the same weights, the
selected-logp SHA-256 of every native arm and every strict arm is the same in all three directories and both images
(4L native `a0fee53b…`, 4L strict `9f1a64d2…`, 13L native `1ff992e9…`, 13L strict `c5a6dd10…`).

Layout per directory:

- `arms/<arm>/result.json`:
  - device, torch, the weights / logp / input-grad / per-parameter grad SHA-256,
  - loss, finiteness,
  - the installed hooks,
  - the readback snapshot,
  - the `_C` file that was loaded.
- `arms/<arm>/readback/trainer-r0.json`: the final readback record of the process (schema
  `rlkernel.k31.miles_binding_readback.v1`), when the arm set `RL_KERNEL_KIMI_K31_READBACK_DIR`.
- `compare/*.json`: `python -m rl_engine.validation.kimi_k31.miles_megatron_fixture compare <a> <b>`.
- `pytest.txt`: the output of `test_k31_megatron_strict_ops.py` + `test_k31_megatron_binding.py`.

Paths in these files are redacted to `<out>/…` and `<rl-kernel>/…`.

## Summary (`k31-image-gates/`)

| Pair | logp mismatched / 4096 | logp max abs | input grad bitwise |
| --- | ---: | ---: | --- |
| l4-native vs l4-native-b | 0 | 0 | no (native backward) |
| l4-native vs l4-pass | 0 | 0 | no |
| l4-strict-a vs l4-strict-b | 0 | 0 | no |
| l13-strict-a vs l13-strict-b | 0 | 0 | no |
| l4-native vs l4-strict-a | 4096 | 0.520 | no |
| l13-native vs l13-strict-a | 4096 | 0.690 | no |

Readback visits per group (situ_glu, attn_res, kda, dsa_topk, rmsnorm, logp):

| Arm | Visits | complete | fallback_free |
| --- | --- | --- | --- |
| 4L strict | 7 / 8 / 3 / 1 / 14 / 1 | true | true |
| 13L strict | 25 / 26 / 10 / 3 / 45 / 1 | true | true |
| 4L passthrough | same as 4L strict, all `native` | true | false (by design) |

Pytest: 25 passed.

One-group-strict ablation, 4L vs native (`ink2-image-s2-ablation/compare/cmp-native-a--only-*.json`):

| Strict group | logp mismatched / 4096 | logp max abs |
| --- | ---: | ---: |
| logp | 141 | 1.9e-6 |
| dsa_topk | 3 | 1.2e-2 |
| rmsnorm | 3309 | 0.28 |
| situ_glu | 4094 | 0.37 |
| attn_res | 4094 | 0.53 |
| kda | 4096 | 0.54 |

Megatron `deterministic_mode` control (`cmp-native-det-a--native-det-b.json`): it makes the native forward
non-reproducible, so it is not used in the gates.

## Score-centering fix (`k31-image-gates-fix/`)

Same Miles Kimi-K3.1 image, same fixture shapes, same weights. Code tree: branch commit `bc4badd9b`. Later commits change
only the contract doc, the gate script's summary printout, and add a TP check script.

The K3.1 W4A16 recipes train with `--loss-type score_centering`. Miles' `score_candidates` scores the sampled token plus
the rollout's top-128 candidates through `score_centering.selected_log_probs_and_entropy`. Before this fix that function
was not bound, so the strict arm computed that logprob with Miles' native code.

The fix binds it to the strict WS2 operator. Every other Miles trainer logprob path now raises in strict mode.

**Logprob-path probe.** `logp_paths_probe.json` is run under `STRICT=1` against the Miles source. All 12 listed logprob
functions exist and are hooked, and each of the 7 paths without a strict contract raises:

- true-on-policy (x3);
- fused and fused-LM-head (x2);
- `RowLogProb` (x2).

**Fixture arms.** `--loss score_centering` arms (`sc-*`) run Miles' `score_candidates` and `score_centering_objective`
with the recipe settings: 128 candidates, chunk 512, `--score-centering-is none`. The `--loss policy` arms are rerun next
to them.

| Pair | logp mismatched / 4096 | selected (1 + 128 ids) mismatched / 528,384 |
| --- | ---: | ---: |
| sc-l4-native vs sc-l4-pass | 0 | 0 |
| sc-l4-strict-a vs sc-l4-strict-b | 0 | 0 |
| sc-l13-strict-a vs sc-l13-strict-b | 0 | 0 |
| sc-l4-native vs sc-l4-strict-a | 4096 (max 0.52) | 526,516 |
| sc-l13-native vs sc-l13-strict-a | 4096 (max 0.69) | 526,587 |

**Readback, strict score-centering arms.**

- 4L: visits situ_glu 7 / attn_res 8 / kda 3 / dsa_topk 1 / rmsnorm 14 / logp 1; complete, fallback_free;
  `logp.entries = {"selected_log_probs_and_entropy": {"cuda": 1}}`.
- 13L: visits 25 / 26 / 10 / 3 / 45 / 1; complete, fallback_free; same entry.
- Policy arms: `logp.entries = {"compute_log_probs": {"cuda": 1}}`.

**The two strict loss paths agree bit for bit on the sampled token.** Selected logp SHA-256, same weights:

| Fixture | strict policy | strict score centering | native policy | native score centering |
| --- | --- | --- | --- | --- |
| 4L | `9f1a64d2…` | `9f1a64d2…` | `a0fee53b…` | `b734b7b3…` |
| 13L | `c5a6dd10…` | `c5a6dd10…` | `1ff992e9…` | `a8f4c87f…` |

- Strict: `compute_log_probs` (policy) and `selected_log_probs_and_entropy` (score centering) give the same bits for the
  sampled token.
- Native: Miles' two paths differ from each other.
- The strict policy SHAs are unchanged from `k31-image-gates/`.

GPU tests: 38 passed (adds the score-centering operator test).

**TP logic, CPU (`tp-cpu-reference/`).** `sc_tp_cpu.py` runs the strict score-centering op on gloo with the reference
WS2 backend, at TP 2 / 4 / 8. Setup: true vocab 4059 under a padded 4096, 96 rows x 17 ids with `-1` padding, chunk 40,
entropy on. On every rank:

- strict TP-n vs strict TP-1 is bitwise, for the logp and for the gathered gradient;
- strict vs Miles' own function at TP-n: logp within 1.9e-6, gradient within 3.8e-6;
- padded ids give 0.

**TP, CUDA (`tp-cuda/`).** `rl_engine.validation.kimi_k31.score_centering_tp_check` runs on 2 and 8 B200s in the Miles
Kimi-K3.1 image, on the code tree of branch commit `8cd0b3d32`, with `_C` built from it (`loaded_C.txt`). Setup: vocab
163,840 sharded over TP, 1024 rows x (1 + 128) ids with `-1` padding, chunk 512.

| TP | strict TP-n vs TP-1, logp | strict TP-n vs TP-1, gathered gradient | run-to-run (logp, gradient) | strict vs Miles, logp max abs | strict vs Miles, gradient max abs |
| ---: | --- | --- | --- | ---: | ---: |
| 2 | bitwise (0 mismatched) | bitwise (0 mismatched) | bitwise | 3.8e-6 | 4.9e-4 |
| 4 | bitwise (0 mismatched) | bitwise (0 mismatched) | bitwise | 3.8e-6 | 6.1e-5 |
| 8 | bitwise (0 mismatched) | bitwise (0 mismatched) | bitwise | 3.8e-6 | 6.1e-5 |

On every rank the logp is bitwise (`all_ranks_bitwise_logp`), padded ids give 0, and the readback counts the
`selected_log_probs_and_entropy` entry on `cuda`.

## KDA short conv and gated output norm (`k31-image-gates-kda/`)

Same Miles Kimi-K3.1 image, fixture shapes and seeds. Code tree: branch commit `baa7129cf`. `ARITH=v2` is now the
default: the six earlier groups plus two new ones.

- `kda_conv` binds Miles' `linear_attn.causal_short_conv` to #983's `k31-kda-short-conv-v1` (commit `1447cd073`,
  cherry-picked).
- `kda_norm` binds `linear_attn.rms_norm_gated` to the sigmoid-gated RMSNorm of #468
  (`rmsnorm-gated-sigmoid-cuda-v1`, ported).

`ARITH=v1` keeps both on fla.

The fixture now re-casts Miles' marked parameter dtypes, as Miles' `get_model` does (`enforce_marked_param_dtypes`).
The KDA conv weights, `A_log` and `dt_bias` are FP32 (`forced_param_dtypes` in each `result.json`). The selected logp
of the native arms and of the `ARITH=v1` strict arm is unchanged from the earlier directories (4L native
`a0fee53b…`, 4L v1 strict `9f1a64d2…`).

All 17 arms rc=0. GPU tests: 51 passed. `logp_paths_probe.json` also lists the three KDA functions: all exist and are
hooked.

| Pair | logp mismatched / 4096 | logp max abs | selected mismatched / 528,384 |
| --- | ---: | ---: | ---: |
| l4-native vs l4-pass | 0 | 0 | - |
| l4-native vs l4-native-b | 0 | 0 | - |
| l4-strict-a vs l4-strict-b (v2) | **0** | 0 | - |
| l13-strict-a vs l13-strict-b (v2) | **0** | 0 | - |
| sc-l4-strict-a vs sc-l4-strict-b (v2) | **0** | 0 | **0** |
| sc-l13-strict-a vs sc-l13-strict-b (v2) | **0** | 0 | **0** |
| sc-l4-native vs sc-l4-pass | 0 | 0 | 0 |
| l4-strict-v1 vs l4-strict-a (what v2 changes) | 4094 | 0.366 | - |
| l4-native vs l4-strict-a | 4093 | 0.508 | - |
| l13-native vs l13-strict-a | 4096 | 0.810 | - |
| sc-l4-native vs sc-l4-strict-a | 4093 | 0.508 | 526,496 |
| sc-l13-native vs sc-l13-strict-a | 4096 | 0.810 | 526,558 |

Readback of every v2 strict arm: `complete` and `fallback_free`.

| Fixture | situ_glu | attn_res | kda | dsa_topk | rmsnorm | logp | kda_conv | kda_norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4L | 7 | 8 | 3 | 1 | 14 | 1 | 9 | 3 |
| 13L | 25 | 26 | 10 | 3 | 45 | 1 | 30 | 10 |

- `kda_conv` and `kda_norm`: `actual = ["cuda"]`, so no fla call.
- `ops.kda_conv.entries = {"weight_float32": {"cuda": 9 or 30}}`, so the conv ran on the FP32 weights.
- The passthrough arms reach the same seams with `actual = ["native"]`.
- The `ARITH=v1` arm records `requested = native` for both groups and lists them as unbound.

Selected-logp SHA-256 under v2: 4L `99f7f791…` and 13L `56dc8991…`. The policy and score-centering strict arms are
the same bits on the sampled token, as under v1.

## ARITH v3: KDA gated norm dweight by the tile tree (`k31-image-gates-v3/`)

Code tree of `8a9eb2935` (the next commit only adds the `profile_id` lookup helper), Miles Kimi-K3.1
image, Miles `e48b551`, 1 x B200. Same layout as `k31-image-gates-kda/`, plus:

- `arms/l4-strict-v2/`: a 4-layer strict arm under `ARITH=v2` (left-fold norm dweight), compared with
  the v3 arm in `compare/cmp-l4-strict-v2--l4-strict-a.json` (logp 0/4096: same forward);
- `kda_norm_latency.json`: forward and forward + backward of the gated norm at [49152, 128], strict
  v3, strict v2 and fla, CUDA events, median of 50;
- `kda_norm_profile.txt`: per-kernel CUDA time of v2 and v3.
