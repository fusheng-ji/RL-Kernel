# H3 partial MM-RoPE benchmark

Eager public wrappers; event medians; no torch.compile or CUDA Graphs. Backward reuses a graph; forward+backward creates a fresh graph. Inputs, table generation, compilation and checks are outside timing.

Provider = original model expression/autograd. Native = matched forward with explicit FP32 backward. BF16 provider backward rounds products earlier, so its gradient is not required to be bitwise equal.

Environment: `{'python': '3.12.15', 'torch': '2.13.0+cu130', 'triton': '3.7.1', 'cuda': '13.0', 'hip': None, 'gpu': 'NVIDIA H100', 'compute_capability': (9, 0), 'cpu_threads': 1}`

Complete: True

Acceptance: model coefficient/product storage boundaries, independent FP32 VJP. Unrounded FP32 mathematical error is diagnostic only; its outlier counts below are not waived or interpreted as a pure FP32 accuracy pass.

| Dtype / shape | Mode | Provider us | Native us | Triton us | Provider / Triton | Native / Triton |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| bf16 1x264x14x128 | forward | 138.13 | 254.13 | 93.86 | 1.47x | 2.71x |
| bf16 1x264x14x128 | backward | 324.30 | 452.53 | 241.82 | 1.34x | 1.87x |
| bf16 1x264x14x128 | forward_backward | 606.14 | 854.78 | 431.68 | 1.40x | 1.98x |
| fp32 1x264x14x128 | forward | 108.80 | 154.66 | 89.86 | 1.21x | 1.72x |
| fp32 1x264x14x128 | backward | 326.64 | 348.94 | 243.38 | 1.34x | 1.43x |
| fp32 1x264x14x128 | forward_backward | 564.43 | 620.43 | 416.21 | 1.36x | 1.49x |
| bf16 1x264x56x128 | forward | 134.99 | 253.22 | 94.75 | 1.42x | 2.67x |
| bf16 1x264x56x128 | backward | 329.28 | 452.51 | 247.68 | 1.33x | 1.83x |
| bf16 1x264x56x128 | forward_backward | 608.77 | 847.14 | 422.30 | 1.44x | 2.01x |
| fp32 1x264x56x128 | forward | 111.14 | 157.74 | 89.30 | 1.24x | 1.77x |
| fp32 1x264x56x128 | backward | 322.19 | 347.74 | 241.98 | 1.33x | 1.44x |
| fp32 1x264x56x128 | forward_backward | 559.46 | 618.22 | 416.46 | 1.34x | 1.48x |
| bf16 1x925x14x128 | forward | 136.74 | 255.18 | 91.57 | 1.49x | 2.79x |
| bf16 1x925x14x128 | backward | 321.89 | 458.26 | 247.39 | 1.30x | 1.85x |
| bf16 1x925x14x128 | forward_backward | 611.34 | 854.48 | 436.16 | 1.40x | 1.96x |
| fp32 1x925x14x128 | forward | 110.61 | 156.58 | 88.83 | 1.25x | 1.76x |
| fp32 1x925x14x128 | backward | 324.53 | 356.10 | 239.25 | 1.36x | 1.49x |
| fp32 1x925x14x128 | forward_backward | 566.30 | 622.35 | 419.47 | 1.35x | 1.48x |
| bf16 1x925x56x128 | forward | 175.86 | 311.07 | 103.25 | 1.70x | 3.01x |
| bf16 1x925x56x128 | backward | 334.11 | 472.22 | 244.32 | 1.37x | 1.93x |
| bf16 1x925x56x128 | forward_backward | 632.75 | 862.32 | 431.18 | 1.47x | 2.00x |
| fp32 1x925x56x128 | forward | 195.04 | 217.71 | 102.83 | 1.90x | 2.12x |
| fp32 1x925x56x128 | backward | 322.88 | 349.74 | 241.01 | 1.34x | 1.45x |
| fp32 1x925x56x128 | forward_backward | 573.39 | 626.37 | 415.92 | 1.38x | 1.51x |
| bf16 1x3160x14x128 | forward | 161.98 | 282.67 | 96.06 | 1.69x | 2.94x |
| bf16 1x3160x14x128 | backward | 329.82 | 458.67 | 251.20 | 1.31x | 1.83x |
| bf16 1x3160x14x128 | forward_backward | 629.25 | 862.53 | 424.48 | 1.48x | 2.03x |
| fp32 1x3160x14x128 | forward | 172.94 | 196.24 | 95.52 | 1.81x | 2.05x |
| fp32 1x3160x14x128 | backward | 323.74 | 346.00 | 236.29 | 1.37x | 1.46x |
| fp32 1x3160x14x128 | forward_backward | 567.89 | 626.86 | 415.50 | 1.37x | 1.51x |
| bf16 1x3160x56x128 | forward | 437.02 | 923.87 | 187.57 | 2.33x | 4.93x |
| bf16 1x3160x56x128 | backward | 534.61 | 767.39 | 279.98 | 1.91x | 2.74x |
| bf16 1x3160x56x128 | forward_backward | 909.55 | 1541.68 | 442.61 | 2.05x | 3.48x |
| fp32 1x3160x56x128 | forward | 545.94 | 570.08 | 190.42 | 2.87x | 2.99x |
| fp32 1x3160x56x128 | backward | 792.03 | 612.43 | 282.69 | 2.80x | 2.17x |
| fp32 1x3160x56x128 | forward_backward | 1268.45 | 1058.13 | 423.81 | 2.99x | 2.50x |
| bf16 1x73426x14x128 | forward | 2089.20 | 4746.48 | 853.46 | 2.45x | 5.56x |
| bf16 1x73426x14x128 | backward | 2542.10 | 3514.29 | 1085.28 | 2.34x | 3.24x |
| bf16 1x73426x14x128 | forward_backward | 4449.38 | 8011.17 | 1655.28 | 2.69x | 4.84x |
| fp32 1x73426x14x128 | forward | 2877.76 | 2905.50 | 1097.79 | 2.62x | 2.65x |
| fp32 1x73426x14x128 | backward | 4117.60 | 2917.18 | 1329.34 | 3.10x | 2.19x |
| fp32 1x73426x14x128 | forward_backward | 6801.86 | 5562.50 | 2149.90 | 3.16x | 2.59x |
| bf16 1x73426x56x128 | forward | 8133.92 | 18524.70 | 3203.58 | 2.54x | 5.78x |
| bf16 1x73426x56x128 | backward | 9481.01 | 12928.34 | 3463.22 | 2.74x | 3.73x |
| bf16 1x73426x56x128 | forward_backward | 17392.98 | 31152.10 | 6312.34 | 2.76x | 4.94x |
| fp32 1x73426x56x128 | forward | 11296.53 | 11337.76 | 4211.42 | 2.68x | 2.69x |
| fp32 1x73426x56x128 | backward | 15778.90 | 10781.46 | 4466.90 | 3.53x | 2.41x |
| fp32 1x73426x56x128 | forward_backward | 26845.87 | 21804.30 | 8355.46 | 3.21x | 2.61x |

## Unrounded FP32 mathematical diagnostics (not an acceptance gate)

| Dtype / shape | Direction | Outside tolerance / elements | Max abs error | Max error / limit |
| --- | --- | ---: | ---: | ---: |
| bf16 1x264x14x128 | forward | 0 / 473088 | 0.031326294 | 0.56876 |
| bf16 1x264x14x128 | backward | 0 / 473088 | 0.020381451 | 0.3712 |
| bf16 1x264x14x128 | provider_backward | 0 / 473088 | 0.031664371 | 0.73783 |
| fp32 1x264x14x128 | forward | 0 / 473088 | 0 | 0 |
| fp32 1x264x14x128 | backward | 0 / 473088 | 0 | 0 |
| fp32 1x264x14x128 | provider_backward | 0 / 473088 | 0 | 0 |
| bf16 1x264x56x128 | forward | 0 / 1892352 | 0.026130676 | 0.6186 |
| bf16 1x264x56x128 | backward | 0 / 1892352 | 0.018349648 | 0.4082 |
| bf16 1x264x56x128 | provider_backward | 0 / 1892352 | 0.032645226 | 0.56237 |
| fp32 1x264x56x128 | forward | 0 / 1892352 | 0 | 0 |
| fp32 1x264x56x128 | backward | 0 / 1892352 | 0 | 0 |
| fp32 1x264x56x128 | provider_backward | 0 / 1892352 | 0 | 0 |
| bf16 1x925x14x128 | forward | 0 / 1657600 | 0.031326294 | 0.59677 |
| bf16 1x925x14x128 | backward | 0 / 1657600 | 0.021409512 | 0.39162 |
| bf16 1x925x14x128 | provider_backward | 0 / 1657600 | 0.032793522 | 0.63379 |
| fp32 1x925x14x128 | forward | 0 / 1657600 | 0 | 0 |
| fp32 1x925x14x128 | backward | 0 / 1657600 | 0 | 0 |
| fp32 1x925x14x128 | provider_backward | 0 / 1657600 | 0 | 0 |
| bf16 1x925x56x128 | forward | 0 / 6630400 | 0.032848835 | 0.89688 |
| bf16 1x925x56x128 | backward | 0 / 6630400 | 0.021456718 | 0.42268 |
| bf16 1x925x56x128 | provider_backward | 0 / 6630400 | 0.035690784 | 0.7874 |
| fp32 1x925x56x128 | forward | 0 / 6630400 | 0 | 0 |
| fp32 1x925x56x128 | backward | 0 / 6630400 | 0 | 0 |
| fp32 1x925x56x128 | provider_backward | 0 / 6630400 | 0 | 0 |
| bf16 1x3160x14x128 | forward | 0 / 5662720 | 0.034100533 | 0.69594 |
| bf16 1x3160x14x128 | backward | 0 / 5662720 | 0.021859646 | 0.42079 |
| bf16 1x3160x14x128 | provider_backward | 0 / 5662720 | 0.0345788 | 0.65217 |
| fp32 1x3160x14x128 | forward | 0 / 5662720 | 0 | 0 |
| fp32 1x3160x14x128 | backward | 0 / 5662720 | 0 | 0 |
| fp32 1x3160x14x128 | provider_backward | 0 / 5662720 | 0 | 0 |
| bf16 1x3160x56x128 | forward | 0 / 22650880 | 0.035895348 | 0.72694 |
| bf16 1x3160x56x128 | backward | 0 / 22650880 | 0.024102688 | 0.45266 |
| bf16 1x3160x56x128 | provider_backward | 0 / 22650880 | 0.036736488 | 0.69203 |
| fp32 1x3160x56x128 | forward | 0 / 22650880 | 0 | 0 |
| fp32 1x3160x56x128 | backward | 0 / 22650880 | 0 | 0 |
| fp32 1x3160x56x128 | provider_backward | 0 / 22650880 | 0 | 0 |
| bf16 1x73426x14x128 | forward | 0 / 131579392 | 0.036622524 | 0.92949 |
| bf16 1x73426x14x128 | backward | 0 / 131579392 | 0.026785851 | 0.55009 |
| bf16 1x73426x14x128 | provider_backward | 0 / 131579392 | 0.038233757 | 0.8139 |
| fp32 1x73426x14x128 | forward | 0 / 131579392 | 0 | 0 |
| fp32 1x73426x14x128 | backward | 0 / 131579392 | 0 | 0 |
| fp32 1x73426x14x128 | provider_backward | 0 / 131579392 | 0 | 0 |
| bf16 1x73426x56x128 | forward | 0 / 526317568 | 0.041749001 | 0.94348 |
| bf16 1x73426x56x128 | backward | 0 / 526317568 | 0.028440475 | 0.54566 |
| bf16 1x73426x56x128 | provider_backward | 1 / 526317568 | 0.038570404 | 1.0724 |
| fp32 1x73426x56x128 | forward | 0 / 526317568 | 0 | 0 |
| fp32 1x73426x56x128 | backward | 0 / 526317568 | 0 | 0 |
| fp32 1x73426x56x128 | provider_backward | 0 / 526317568 | 0 | 0 |
