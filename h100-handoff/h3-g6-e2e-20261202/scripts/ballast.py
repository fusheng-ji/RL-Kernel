"""Hold GPU memory so each visible GPU has exactly FREE_MIB free (an H100-sized card on a B200).

Run in the background before the workload; it prints one line per GPU and sleeps until killed.
Its own CUDA context counts against the card, as the workload's own contexts do on the real
card.
"""

import os
import sys
import time

import torch

free_target = int(os.environ["BALLAST_FREE_MIB"]) << 20
held = []
for d in range(torch.cuda.device_count()):
    torch.cuda.set_device(d)
    torch.cuda.init()
    torch.empty(1, device=d)  # the context first, then measure
    free, total = torch.cuda.mem_get_info(d)
    need = free - free_target
    if need > 0:
        held.append(torch.empty(need, dtype=torch.uint8, device=d))
    free_after, _ = torch.cuda.mem_get_info(d)
    print(
        f"gpu {d}: total {total >> 20} MiB, free {free >> 20} -> {free_after >> 20} MiB", flush=True
    )
sys.stdout.flush()
while True:
    time.sleep(3600)
