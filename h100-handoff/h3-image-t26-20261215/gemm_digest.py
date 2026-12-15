# SPDX-License-Identifier: Apache-2.0
"""T26 part A: sha256 of the strict H3 interim GEMM rows (forward, dX, dW) through
h3_block._InterimLinear, for the checkout on PYTHONPATH. Run once at #894's base and once at
its head in the same venv; on sm_90 the two must be equal (the pin applies to sm_100 only).

    python -I gemm_digest.py <out.json>   (with PYTHONPATH=<RL-Kernel checkout>)
"""

import hashlib
import json
import os
import sys

import torch

import rl_engine
from rl_engine.validation.models import h3_block

# (row, M tokens, K in, N out): token refiner (313 rows) and transformer block 0 (4383 rows)
SHAPES = [
    ("refiner_attn_out", 313, 7168, 5376),
    ("refiner_ffn_gate_up", 313, 5376, 28672),
    ("refiner_ffn_down", 313, 14336, 5376),
    ("block0_attn_out", 4383, 7168, 5376),
    ("block0_ffn_gate_up", 4383, 5376, 28672),
    ("block0_ffn_down", 4383, 14336, 5376),
]


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def main() -> None:
    out = sys.argv[1]
    dev = torch.device("cuda")
    import triton

    rec = {
        "checkout": os.path.dirname(os.path.dirname(os.path.realpath(rl_engine.__file__)))
        == os.path.realpath(os.environ["PYTHONPATH"].split(":")[0]),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "rows": {},
    }
    for name, m, k, n in SHAPES:
        g = torch.Generator(device=dev).manual_seed(sum(map(ord, name)))
        x = (
            (torch.randn(m, k, generator=g, device=dev) * 0.5)
            .to(torch.bfloat16)
            .requires_grad_(True)
        )
        w = (
            (torch.randn(n, k, generator=g, device=dev) * k**-0.5)
            .to(torch.bfloat16)
            .requires_grad_(True)
        )
        dy = (torch.randn(m, n, generator=g, device=dev) * 0.1).to(torch.bfloat16)
        y = h3_block._InterimLinear.apply(x, w)
        y.backward(dy)
        rec["rows"][name] = {"forward": sha(y), "dX": sha(x.grad), "dW": sha(w.grad)}
        del x, w, dy, y
        torch.cuda.empty_cache()
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "rows"}))


if __name__ == "__main__":
    main()
