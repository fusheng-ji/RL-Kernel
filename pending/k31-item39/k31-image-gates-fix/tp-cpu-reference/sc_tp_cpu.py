# RFC #924 item 39: TP logic of the strict score-centering logp on CPU (gloo, reference WS2 backend).
# torchrun --nproc-per-node <TP> sc_tp_cpu.py   (Miles e48b55133a and RL-Kernel on PYTHONPATH)
# Strict TP-n vs strict TP-1 (full vocab), and strict vs Miles' own function at TP-n; true vocab
# smaller than the padded width, chunk 40, -1 padded ids, entropy on. Each rank prints one JSON line.
import json

import torch
import torch.distributed as dist
from miles.backends.training_utils.loss.hub.score_centering.selected_log_probs import (
    selected_log_probs_and_entropy as miles_selected_logp,
)

from rl_engine.integrations.common import kimi_k31_strict_env as env
from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import strict_ops
from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron.readback import Readback

dist.init_process_group("gloo")
rank, world = dist.get_rank(), dist.get_world_size()
group = dist.new_group(list(range(world)))
PADDED, VOCAB, ROWS, IDS = 4096, 4096 - 37, 96, 17
width = PADDED // world
g = torch.Generator().manual_seed(7)
full = (torch.randn(ROWS, PADDED, generator=g) * 4).bfloat16()
ids = (torch.randint(0, PADDED, (ROWS, 1), generator=g) + torch.arange(IDS) * 131) % PADDED
ids = torch.where(ids >= VOCAB, ids % VOCAB, ids)
ids[:16, IDS - 5 :] = -1
weights = torch.randn(ROWS, IDS, generator=g)
rb = Readback("trainer", mode="strict", backends=env.backend_names({}), out_dir=None)
strict = strict_ops.make_selected_log_probs_and_entropy("reference", rb, num_vocab_tiles=8)


def run(fn, x, tp):
    x = x.clone().requires_grad_()
    kw = dict(vocab_size=VOCAB, chunk_size=40, with_entropy=True)
    if tp:
        kw["group"] = group
    out, ent = fn(x, ids, **kw)
    (out * weights).sum().backward()
    return out.detach(), ent.detach(), x.grad.detach()


s = run(strict, full[:, rank * width : (rank + 1) * width], True)
m = run(miles_selected_logp, full[:, rank * width : (rank + 1) * width], True)
one = run(strict, full, False)
grads = [torch.empty_like(s[2]) for _ in range(world)]
dist.all_gather(grads, s[2].contiguous())
full_grad = torch.cat(grads, -1)
print(json.dumps({
    "rank": rank, "tp": world,
    "strict_vs_miles_logp_max_abs": float((s[0] - m[0]).abs().max()),
    "strict_vs_miles_grad_max_abs": float((s[2].float() - m[2].float()).abs().max()),
    "strict_tp_vs_tp1_logp_bitwise": bool(torch.equal(s[0], one[0])),
    "strict_tp_vs_tp1_grad_bitwise": bool(torch.equal(full_grad, one[2])),
    "padded_ids_zero": bool((s[0][ids < 0] == 0).all()),
    "readback_entry_visits": rb.snapshot()["ops"]["logp"]["entries"],
}, sort_keys=True))
dist.destroy_process_group()
