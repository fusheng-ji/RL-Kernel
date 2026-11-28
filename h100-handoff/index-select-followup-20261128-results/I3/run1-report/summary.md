# Index selection by tensor layout

C means contiguous. S is a view with storage stride two on its innermost axis. The index vector is contiguous throughout.

Forward varies x. The isolated backward uses a retained graph built with contiguous x and varies grad_y. Combined measurements vary both layouts.

Timing cells give median synchronized wall / device-event time in µs in eager mode. Peak cells give extra allocated MiB for a combined call above the live inputs and graph.

Measured on NVIDIA H100 with PyTorch 2.13.0+cu130 and Triton 3.7.1. 10 warmups and 100 samples per timing.

## NVIDIA H100 · 1 × 129 × 32 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 33.654 / 20.544 | 50.239 / 36.064 | 74.359 / 60.656 |
| Forward | S | — | 40.760 / 26.064 | 53.920 / 38.976 | 80.129 / 66.256 |
| Backward | — | C | 103.734 / 89.776 | 266.340 / 247.904 | 169.273 / 150.752 |
| Backward | — | S | 122.039 / 103.216 | 304.989 / 286.256 | 162.388 / 143.584 |
| Forward + backward | C | C | 169.325 / 154.016 | 393.543 / 371.616 | 383.688 / 359.904 |
| Forward + backward | C | S | 204.459 / 183.936 | 431.087 / 409.440 | 337.169 / 314.048 |
| Forward + backward | S | C | 143.249 / 126.928 | 286.584 / 270.032 | 281.419 / 263.808 |
| Forward + backward | S | S | 141.954 / 125.600 | 278.499 / 261.728 | 278.248 / 260.240 |
| Forward + backward peak | C | C | 0.024 | 0.034 | 0.024 |
| Forward + backward peak | C | S | 0.024 | 0.034 | 0.024 |
| Forward + backward peak | S | C | 0.024 | 0.034 | 0.024 |
| Forward + backward peak | S | S | 0.024 | 0.034 | 0.024 |

![NVIDIA H100 · 1 × 129 × 32 · dim 1 · float32](run1-1x129x32-dim1-float32.png)

## NVIDIA H100 · 1 × 129 × 96 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 33.937 / 20.960 | 45.945 / 32.768 | 86.995 / 71.584 |
| Forward | S | — | 53.216 / 35.152 | 53.579 / 38.704 | 94.890 / 79.408 |
| Backward | — | C | 74.050 / 60.784 | 188.128 / 174.480 | 130.946 / 116.176 |
| Backward | — | S | 75.084 / 61.760 | 190.579 / 176.400 | 162.180 / 142.560 |
| Forward + backward | C | C | 123.000 / 108.640 | 282.840 / 266.112 | 269.638 / 251.040 |
| Forward + backward | C | S | 123.925 / 109.584 | 283.839 / 267.024 | 337.569 / 314.288 |
| Forward + backward | S | C | 172.675 / 152.816 | 285.893 / 268.672 | 339.984 / 316.624 |
| Forward + backward | S | S | 142.179 / 125.712 | 279.069 / 261.392 | 285.503 / 267.648 |
| Forward + backward peak | C | C | 0.071 | 0.097 | 0.071 |
| Forward + backward peak | C | S | 0.071 | 0.097 | 0.071 |
| Forward + backward peak | S | C | 0.071 | 0.097 | 0.071 |
| Forward + backward peak | S | S | 0.071 | 0.097 | 0.071 |

![NVIDIA H100 · 1 × 129 × 96 · dim 1 · float32](run1-1x129x96-dim1-float32.png)

## NVIDIA H100 · 1 × 38734 × 32 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 40.394 / 26.560 | 50.100 / 36.800 | 73.720 / 60.016 |
| Forward | S | — | 41.474 / 26.528 | 45.406 / 32.320 | 78.405 / 64.656 |
| Backward | — | C | 74.589 / 61.232 | 218.309 / 204.880 | 127.128 / 113.504 |
| Backward | — | S | 76.219 / 62.736 | 217.109 / 203.584 | 133.674 / 120.192 |
| Forward + backward | C | C | 123.564 / 109.552 | 292.538 / 277.824 | 236.469 / 221.248 |
| Forward + backward | C | S | 125.299 / 110.832 | 288.584 / 273.904 | 242.365 / 227.088 |
| Forward + backward | S | C | 124.531 / 110.384 | 288.818 / 274.304 | 240.899 / 225.408 |
| Forward + backward | S | S | 125.875 / 111.744 | 289.194 / 274.464 | 252.023 / 236.576 |
| Forward + backward peak | C | C | 7.093 | 10.354 | 7.093 |
| Forward + backward peak | C | S | 7.093 | 10.354 | 7.093 |
| Forward + backward peak | S | C | 7.093 | 10.354 | 7.093 |
| Forward + backward peak | S | S | 7.093 | 10.354 | 7.093 |

![NVIDIA H100 · 1 × 38734 × 32 · dim 1 · float32](run1-1x38734x32-dim1-float32.png)

## NVIDIA H100 · 1 × 38734 × 96 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 38.880 / 25.824 | 50.209 / 36.976 | 75.854 / 61.936 |
| Forward | S | — | 41.544 / 26.688 | 45.739 / 32.672 | 80.430 / 66.576 |
| Backward | — | C | 102.281 / 88.528 | 246.175 / 232.640 | 175.079 / 161.440 |
| Backward | — | S | 106.725 / 92.000 | 279.149 / 264.464 | 195.920 / 179.888 |
| Forward + backward | C | C | 155.860 / 141.120 | 326.458 / 311.536 | 316.018 / 299.952 |
| Forward + backward | C | S | 157.819 / 143.408 | 384.078 / 366.544 | 367.828 / 349.312 |
| Forward + backward | S | C | 155.984 / 141.392 | 357.803 / 342.096 | 368.873 / 349.904 |
| Forward + backward | S | S | 156.014 / 141.440 | 328.058 / 312.528 | 332.633 / 316.208 |
| Forward + backward peak | C | C | 21.278 | 29.268 | 21.278 |
| Forward + backward peak | C | S | 21.278 | 29.268 | 21.278 |
| Forward + backward peak | S | C | 21.278 | 29.268 | 21.278 |
| Forward + backward peak | S | S | 21.278 | 29.268 | 21.278 |

![NVIDIA H100 · 1 × 38734 × 96 · dim 1 · float32](run1-1x38734x96-dim1-float32.png)
