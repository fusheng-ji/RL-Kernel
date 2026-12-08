# S2 r1: memory of each card at the out-of-memory (from each rank's `torch.OutOfMemoryError` line in `run.log`)

No `nvidia-smi` sampling ran during S2; these are PyTorch's numbers at the failing allocation, in the cell `strict-grad-vs-autograd`
(reported-only), `vidu_s3_ws2_matrix.py:334` `rel()`, after the line `[   22.7s] moe-grad-tp1-rerun       L1 PASS` (the last PASS line).

| rank | GPU | total capacity (GiB) | in use by this process (GiB) | allocated by PyTorch (GiB) | reserved, unallocated (GiB) | free (GiB) | tried to allocate (GiB) | run.log line |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 93.09 | 88.58 | 71.13 | 15.10 | 4.50 | 15.00 | 98 |
| 1 | 1 | 93.09 | 88.58 | 71.13 | 15.10 | 4.50 | 15.00 | 85 |
| 2 | 2 | 93.09 | 88.58 | 71.13 | 15.10 | 4.50 | 15.00 | 54 |
| 3 | 3 | 93.09 | 88.58 | 71.13 | 15.10 | 4.49 | 15.00 | 68 |

4 of 4 ranks. The peak each card reached is at least its in-use value; the 15.00 GiB request did not fit on any card.
