# RFC #642 Task 25 on H100: GDN backward and state gradients (2026-12-13)

Code `bad377ceff8683b3a4d2cde3cd514306d7612072` (handoff `44aee87da`), one H100, torch 2.13.0+cu130, Triton 3.7.1. Launch: `launch.txt`.

| Task | Status | Counts / flag | First error line |
|---|---|---|---|
| T0 | green | pin matches, GPU idle (0 MiB), tree clean before and after | - |
| T1 | green | 273 passed, 0 failed, 0 skipped (vLLM 0.30.0 present, so the vLLM test ran) in 252 s | - |
| T2 | green | `all_must_hold: true` (oracle, determinism, edges, layers 0 and 1 all true), 47 s | - |
| T3 | green | `all_must_hold: true`; `flag_diffs_vs_reference` empty | - |

**Reported, not pass / fail:**

* FP64 oracle, FP32 inputs: max relative error over the 6 gradients 2.7e-07 (B200 2.7e-7); BF16: 2.9e-03 (B200 2.9e-3).
* Real weights, max relative error over 9 gradients: layer 0 1.4e-06, layer 1 1.9e-06 (B200 1.7e-6 / 1.8e-6).
* 5 repeats, checkpoint intervals 1 / 7 / 64 / 4096, packing, split handoff: all bitwise on SM90; split `dA_log` / `ddt_bias` vs one call 7e-08 / 9e-08 relative.
* `tensor_bits_equal_to_reference`: equal to B200 for `da`, `db`, `dA_log`, `ddt_bias`, `dstate`, `out`, `bank`; different for `dmixed_qkv` (across devices they need not be equal).

**H100 timings** (ms; interval 32; peak = max allocated):

| Shape | forward | forward + backward | peak |
|---|---|---|---|
| 1 x 2048 | 5.5 | 28.3 | 0.8 GiB |
| 4 x 512 | 1.6 | 9.7 | 1.1 GiB |
| 1 x 16384 | 42.8 | 223.8 | 5.4 GiB |
| 4 x 4096 | 11.0 | 75.6 | 5.7 GiB |
