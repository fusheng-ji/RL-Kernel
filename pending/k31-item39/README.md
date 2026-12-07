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
