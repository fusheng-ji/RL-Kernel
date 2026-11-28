# Index selection by tensor layout

C means contiguous. S is a view with storage stride two on its innermost axis. The index vector is contiguous throughout.

Forward varies x. The isolated backward uses a retained graph built with contiguous x and varies grad_y. Combined measurements vary both layouts.

Timing cells give median synchronized wall / device-event time in µs in eager mode. Peak cells give extra allocated MiB for a combined call above the live inputs and graph.

Measured on NVIDIA H100 with PyTorch 2.13.0+cu130 and Triton 3.7.1. 10 warmups and 100 samples per timing.

## NVIDIA H100 · 1 × 129 × 32 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 33.055 / 20.000 | 49.224 / 35.072 | 74.919 / 60.992 |
| Forward | S | — | 36.880 / 23.024 | 49.250 / 35.136 | 88.966 / 74.352 |
| Backward | — | C | 103.910 / 89.008 | 270.939 / 249.936 | 215.549 / 196.816 |
| Backward | — | S | 147.584 / 128.384 | 324.204 / 305.104 | 273.818 / 254.224 |
| Forward + backward | C | C | 164.789 / 149.888 | 398.848 / 377.024 | 465.455 / 441.616 |
| Forward + backward | C | S | 233.904 / 212.992 | 462.072 / 440.960 | 484.382 / 459.792 |
| Forward + backward | S | C | 177.334 / 161.728 | 394.639 / 378.688 | 398.033 / 380.848 |
| Forward + backward | S | S | 179.094 / 163.536 | 388.109 / 371.840 | 411.303 / 393.616 |
| Forward + backward peak | C | C | 0.024 | 0.034 | 0.024 |
| Forward + backward peak | C | S | 0.024 | 0.034 | 0.024 |
| Forward + backward peak | S | C | 0.024 | 0.034 | 0.024 |
| Forward + backward peak | S | S | 0.024 | 0.034 | 0.024 |

![NVIDIA H100 · 1 × 129 × 32 · dim 1 · float32](run1-1x129x32-dim1-float32.png)

## NVIDIA H100 · 1 × 129 × 96 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 36.660 / 22.720 | 44.419 / 31.200 | 82.529 / 67.968 |
| Forward | S | — | 36.779 / 22.816 | 44.240 / 31.024 | 88.284 / 73.504 |
| Backward | — | C | 119.929 / 104.544 | 298.364 / 282.784 | 232.488 / 217.632 |
| Backward | — | S | 120.020 / 104.608 | 307.009 / 291.536 | 277.104 / 256.912 |
| Forward + backward | C | C | 168.530 / 153.376 | 407.614 / 391.312 | 388.203 / 371.072 |
| Forward + backward | C | S | 179.174 / 163.296 | 462.348 / 440.272 | 494.602 / 470.864 |
| Forward + backward | S | C | 180.210 / 164.256 | 391.254 / 374.336 | 395.942 / 379.056 |
| Forward + backward | S | S | 166.035 / 151.040 | 389.597 / 373.344 | 410.853 / 393.712 |
| Forward + backward peak | C | C | 0.071 | 0.097 | 0.071 |
| Forward + backward peak | C | S | 0.071 | 0.097 | 0.071 |
| Forward + backward peak | S | C | 0.071 | 0.097 | 0.071 |
| Forward + backward peak | S | S | 0.071 | 0.097 | 0.071 |

![NVIDIA H100 · 1 × 129 × 96 · dim 1 · float32](run1-1x129x96-dim1-float32.png)

## NVIDIA H100 · 1 × 38734 × 32 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 38.960 / 25.776 | 49.070 / 35.776 | 74.205 / 60.544 |
| Forward | S | — | 41.405 / 26.400 | 43.996 / 30.912 | 80.409 / 66.704 |
| Backward | — | C | 75.204 / 61.824 | 215.554 / 202.048 | 127.726 / 114.256 |
| Backward | — | S | 88.681 / 73.456 | 213.235 / 199.328 | 134.880 / 121.440 |
| Forward + backward | C | C | 123.110 / 108.704 | 290.173 / 275.392 | 239.098 / 224.304 |
| Forward + backward | C | S | 124.634 / 110.192 | 286.968 / 272.640 | 246.588 / 231.552 |
| Forward + backward | S | C | 131.425 / 117.504 | 318.119 / 303.376 | 267.318 / 251.696 |
| Forward + backward | S | S | 137.675 / 123.312 | 320.740 / 305.824 | 279.923 / 264.512 |
| Forward + backward peak | C | C | 7.093 | 10.354 | 7.093 |
| Forward + backward peak | C | S | 7.093 | 10.354 | 7.093 |
| Forward + backward peak | S | C | 7.093 | 10.354 | 7.093 |
| Forward + backward peak | S | S | 7.093 | 10.354 | 7.093 |

![NVIDIA H100 · 1 × 38734 × 32 · dim 1 · float32](run1-1x38734x32-dim1-float32.png)

## NVIDIA H100 · 1 × 38734 × 96 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 38.840 / 25.712 | 49.369 / 36.176 | 76.345 / 62.672 |
| Forward | S | — | 35.730 / 21.840 | 45.300 / 31.984 | 80.410 / 66.816 |
| Backward | — | C | 81.814 / 68.224 | 247.714 / 233.888 | 148.009 / 134.368 |
| Backward | — | S | 80.659 / 66.400 | 213.644 / 200.256 | 191.825 / 178.400 |
| Forward + backward | C | C | 132.689 / 118.496 | 324.134 / 308.304 | 278.183 / 261.184 |
| Forward + backward | C | S | 125.363 / 111.296 | 290.183 / 275.488 | 310.623 / 295.152 |
| Forward + backward | S | C | 131.109 / 116.960 | 389.777 / 375.328 | 307.688 / 292.528 |
| Forward + backward | S | S | 188.714 / 172.592 | 388.614 / 371.680 | 344.924 / 326.688 |
| Forward + backward peak | C | C | 21.278 | 29.268 | 21.278 |
| Forward + backward peak | C | S | 21.278 | 29.268 | 21.278 |
| Forward + backward peak | S | C | 21.278 | 29.268 | 21.278 |
| Forward + backward peak | S | S | 21.278 | 29.268 | 21.278 |

![NVIDIA H100 · 1 × 38734 × 96 · dim 1 · float32](run1-1x38734x96-dim1-float32.png)
