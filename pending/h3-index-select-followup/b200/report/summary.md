# Index selection by tensor layout

C means contiguous. S is a view with storage stride two on its innermost axis. The index vector is contiguous throughout.

Forward varies x. The isolated backward uses a retained graph built with contiguous x and varies grad_y. Combined measurements vary both layouts.

Timing cells give median synchronized wall / device-event time in µs in eager mode. Peak cells give extra allocated MiB for a combined call above the live inputs and graph.

Measured on NVIDIA B200 with PyTorch 2.13.0+cu130 and Triton 3.7.1. 10 warmups and 100 samples per timing.

## NVIDIA B200 · 1 × 129 × 32 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 25.248 / 13.072 | 32.189 / 20.128 | 46.689 / 34.032 |
| Forward | S | — | 25.390 / 13.312 | 32.166 / 20.016 | 49.071 / 36.480 |
| Backward | — | C | 484.210 / 463.792 | 611.826 / 590.144 | 607.193 / 585.984 |
| Backward | — | S | 66.136 / 53.760 | 607.416 / 584.512 | 475.342 / 454.144 |
| Forward + backward | C | C | 506.710 / 485.744 | 640.161 / 619.952 | 740.474 / 719.008 |
| Forward + backward | C | S | 522.304 / 502.000 | 679.589 / 658.768 | 707.666 / 687.328 |
| Forward + backward | S | C | 551.338 / 530.960 | 679.562 / 658.688 | 740.957 / 719.872 |
| Forward + backward | S | S | 544.785 / 522.432 | 661.350 / 640.464 | 578.151 / 559.504 |
| Forward + backward peak | C | C | 0.024 | 0.034 | 0.024 |
| Forward + backward peak | C | S | 0.024 | 0.034 | 0.024 |
| Forward + backward peak | S | C | 0.024 | 0.034 | 0.024 |
| Forward + backward peak | S | S | 0.024 | 0.034 | 0.024 |

![NVIDIA B200 · 1 × 129 × 32 · dim 1 · float32](run1-1x129x32-dim1-float32.png)

## NVIDIA B200 · 1 × 129 × 96 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 24.607 / 12.848 | 31.854 / 19.712 | 45.407 / 33.040 |
| Forward | S | — | 25.325 / 13.216 | 32.457 / 20.256 | 49.341 / 36.736 |
| Backward | — | C | 64.672 / 52.160 | 600.198 / 579.120 | 606.810 / 585.808 |
| Backward | — | S | 444.559 / 424.192 | 128.633 / 115.840 | 574.511 / 553.296 |
| Forward + backward | C | C | 77.276 / 64.896 | 655.442 / 636.352 | 730.921 / 710.944 |
| Forward + backward | C | S | 515.839 / 494.192 | 642.713 / 622.000 | 721.750 / 701.712 |
| Forward + backward | S | C | 534.584 / 515.376 | 666.792 / 646.432 | 679.995 / 659.616 |
| Forward + backward | S | S | 501.675 / 480.224 | 680.272 / 660.176 | 712.449 / 694.208 |
| Forward + backward peak | C | C | 0.071 | 0.097 | 0.071 |
| Forward + backward peak | C | S | 0.071 | 0.097 | 0.071 |
| Forward + backward peak | S | C | 0.071 | 0.097 | 0.071 |
| Forward + backward peak | S | S | 0.071 | 0.097 | 0.071 |

![NVIDIA B200 · 1 × 129 × 96 · dim 1 · float32](run1-1x129x96-dim1-float32.png)

## NVIDIA B200 · 1 × 38734 × 32 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 32.283 / 20.512 | 38.925 / 26.944 | 45.843 / 33.616 |
| Forward | S | — | 25.583 / 13.536 | 32.200 / 20.176 | 49.222 / 36.736 |
| Backward | — | C | 408.482 / 387.952 | 591.195 / 568.144 | 615.345 / 592.800 |
| Backward | — | S | 427.515 / 415.728 | 624.144 / 603.776 | 501.371 / 484.816 |
| Forward + backward | C | C | 550.388 / 530.592 | 679.743 / 659.200 | 730.032 / 709.760 |
| Forward + backward | C | S | 547.090 / 526.608 | 697.497 / 677.120 | 700.548 / 680.512 |
| Forward + backward | S | C | 516.169 / 496.592 | 679.696 / 659.296 | 666.618 / 647.552 |
| Forward + backward | S | S | 80.070 / 67.632 | 660.156 / 641.392 | 716.768 / 694.496 |
| Forward + backward peak | C | C | 7.093 | 10.354 | 7.093 |
| Forward + backward peak | C | S | 7.093 | 10.354 | 7.093 |
| Forward + backward peak | S | C | 7.093 | 10.354 | 7.093 |
| Forward + backward peak | S | S | 7.093 | 10.354 | 7.093 |

![NVIDIA B200 · 1 × 38734 × 32 · dim 1 · float32](run1-1x38734x32-dim1-float32.png)

## NVIDIA B200 · 1 × 38734 × 96 · dim 1 · float32

| Phase | x | grad_y | PyTorch | PyTorch deterministic | Triton |
| --- | --- | --- | ---: | ---: | ---: |
| Forward | C | — | 32.678 / 20.640 | 39.294 / 27.376 | 47.065 / 34.368 |
| Forward | S | — | 27.366 / 15.328 | 34.093 / 22.064 | 50.690 / 38.016 |
| Backward | — | C | 64.745 / 52.624 | 612.984 / 592.320 | 608.168 / 586.992 |
| Backward | — | S | 428.841 / 416.352 | 640.144 / 619.872 | 567.763 / 547.408 |
| Forward + backward | C | C | 84.178 / 71.104 | 699.596 / 679.264 | 727.736 / 708.768 |
| Forward + backward | C | S | 566.503 / 545.840 | 710.778 / 687.648 | 740.528 / 719.856 |
| Forward + backward | S | C | 513.743 / 493.376 | 709.753 / 688.752 | 171.893 / 158.848 |
| Forward + backward | S | S | 78.578 / 66.192 | 417.392 / 399.392 | 547.750 / 528.240 |
| Forward + backward peak | C | C | 21.278 | 29.268 | 21.278 |
| Forward + backward peak | C | S | 21.278 | 29.268 | 21.278 |
| Forward + backward peak | S | C | 21.278 | 29.268 | 21.278 |
| Forward + backward peak | S | S | 21.278 | 29.268 | 21.278 |

![NVIDIA B200 · 1 × 38734 × 96 · dim 1 · float32](run1-1x38734x96-dim1-float32.png)
