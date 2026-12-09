# B200 2 x 4 vs 1 x 8, WS2 W1 strict arm, hooks on

Same input files (`input_sha256.txt`), Miles image, strict arithmetic v1, code `feat/ink56-ws2` 5ecb6f1b0 (runbook
279f4b395). 1x8: one 8-GPU node. 2x4: two nodes x 4 GPUs, EP8 across both nodes, in-allocation launch path,
bootstrap interface chosen automatically (`socket_ifname.txt`). `cmp_*.json`: per step and kind (grad / param), the
number of the 670 tensors whose digest differs on any of the 8 ranks (`differing`), and `bitwise_equal`.
`gates.*`: the 2x4 run's own gates.
