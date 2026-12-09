"""H100 quack check (not for a PR): the H3 grid's base GEMMs at the 768p shapes, quack against the
Triton launches, bit for bit.

``base_gemm.gemm`` / ``base_gemm.projection`` with ``RL_KERNEL_H3_BASE_GEMM=quack`` against
``fixed_fp32_gemm.gemm`` / ``h3_projection.gemm`` (the launches H100 runs today), for the 768p row
counts (a rank's share 9,432 and the last rank's 9,431 of 37,727 rows; the one-GPU replay's 37,727;
one staging chunk 2,358), the grid's weight shapes, every operand layout the grid uses and both
output dtypes, plus the weight-gradient shapes (``K`` = rows). One JSON line per case and a summary
line last. Exit 0 when every case is bitwise equal and quack ran where its layout allows.

    RL_KERNEL_H3_BASE_GEMM=quack PYTHONPATH=<RLK> python quack_sm90_shapes.py
"""

from __future__ import annotations

import json
import os
import sys

import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg
from rl_engine.backends.cuda.model_specific.minimax_h3 import fixed_fp32_gemm as fx
from rl_engine.backends.shared.triton.gemm import h3_projection as g

ROWS = (9432, 9431, 37727, 2358)
WEIGHTS = ((1344, 5376), (3584, 5376), (5376, 1792), (5376, 3584), (192, 5376))  # (N, K)
WGRAD = (
    (5376, 3584, 9432),
    (3584, 5376, 9431),
    (1344, 5376, 37727),
    (5376, 1792, 2358),
)  # (M, N, K)


def bits(t):
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def operands(m, n, k, layout, gen):
    def draw(*shape):
        return torch.randn(*shape, generator=gen, device="cuda").bfloat16()

    if layout == "unit":
        return draw(m, 2 * k)[:, k:], draw(n, 2 * k)[:, k:], dict(b_t=True)
    if layout == "b_t":
        return draw(m, k), draw(n, k), dict(b_t=True)
    if layout == "a_t":
        return draw(k, m), draw(k, n), dict(a_t=True)
    return draw(m, k), draw(k, n), {}


def main() -> int:
    if os.environ.get(bg.ENV) != "quack":
        print(json.dumps({"error": f"set {bg.ENV}=quack"}))
        return 2
    import importlib.metadata as md

    head = {
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "backend": bg.backend(),
        "quack": md.version("quack-kernels"),
        "cutlass_dsl": md.version("nvidia-cutlass-dsl"),
        "torch": torch.__version__,
    }
    print(json.dumps(head), flush=True)
    real = bg._quack_gemm()
    calls = []
    bg._quack_gemm = lambda: (lambda *a, **k: calls.append(1) or real(*a, **k))
    gen = torch.Generator(device="cuda").manual_seed(0)
    cases = [
        (m, n, k, lay) for m in ROWS for n, k in WEIGHTS for lay in ("nn", "b_t", "a_t", "unit")
    ]
    cases += [(m, n, k, "a_t") for m, n, k in WGRAD]
    n_case = n_bad = n_err = n_noquack = 0
    for m, n, k, lay in cases:
        a, b, kw = operands(m, n, k, lay, gen)
        for out_dtype in (torch.float32, torch.bfloat16):
            for name, ours, theirs in (
                ("gemm", bg.gemm, fx.gemm),
                ("projection", bg.projection, g.gemm),
            ):
                n_case += 1
                row = dict(m=m, n=n, k=k, layout=lay, out=str(out_dtype).split(".")[-1], fn=name)
                before = len(calls)
                try:
                    got = ours(a, b, out_dtype=out_dtype, **kw)
                    want = theirs(a, b, out_dtype=out_dtype, **kw)
                    torch.cuda.synchronize()
                except Exception as e:  # a crash is a result here
                    n_err += 1
                    row.update(error=f"{type(e).__name__}: {str(e)[:300]}")
                    print(json.dumps(row), flush=True)
                    continue
                row["quack_ran"] = len(calls) > before
                row["quack_expected"] = lay != "a_t" or m % 8 == 0
                diff = bits(got) != bits(want)
                row["mismatch"] = int(diff.sum())
                if row["mismatch"]:
                    n_bad += 1
                    row["max_abs"] = float((got.float() - want.float()).abs().max())
                if row["quack_ran"] != row["quack_expected"]:
                    n_noquack += 1
                print(json.dumps(row), flush=True)
                del got, want
        del a, b
    ok = n_bad == 0 and n_err == 0 and n_noquack == 0
    summary = dict(
        summary=True,
        cases=n_case,
        mismatched=n_bad,
        errors=n_err,
        quack_not_as_expected=n_noquack,
        quack_calls=len(calls),
        all_bitwise=ok,
    )
    print(json.dumps(summary), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
