"""T17 quack probe: does quack's GEMM give the bytes of the grid's Triton launches on this GPU?

    python base_gemm_probe.py --out <file.json>          (from the T17 tree, PYTHONPATH=<tree>)

Reported, not a gate. ``base_gemm`` runs the grid's base GEMMs on quack only on SM100, where
``tests/models/minimax_h3/test_h3_base_gemm.py`` showed the same bytes; elsewhere ``auto`` keeps the
Triton launch. This probe forces quack on the visible GPU and compares, at that test's shapes and
layouts and two image shapes: bytes, and the median time of each backend. Without quack in the
environment it writes ``{"quack": "absent"}`` and exits 0.
"""

import argparse
import importlib.metadata
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["RL_KERNEL_H3_BASE_GEMM"] = "quack"

import torch  # noqa: E402

SHAPES = [  # (M, N, K)
    (2148, 3584, 5376),
    (4296, 192, 5376),
    (2148, 5376, 1792),
    (333, 64, 1792),
    (65, 896, 896),
    (269, 5376, 5376),
    (4409, 5376, 5376),
]


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def operands(m: int, n: int, k: int, layout: str, gen: torch.Generator):
    def draw(*shape):
        return torch.randn(*shape, generator=gen, device="cuda").bfloat16()

    if layout == "unit":  # a K-unit of a wider activation and weight, as the row-parallel units
        return draw(m, 2 * k)[:, k:], draw(n, 2 * k)[:, k:], dict(b_t=True)
    if layout == "b_t":
        return draw(m, k), draw(n, k), dict(b_t=True)
    if layout == "a_t":
        return draw(k, m), draw(k, n), dict(a_t=True)
    return draw(m, k), draw(k, n), {}


def timed(fn, repeats: int = 5) -> float:
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return round(statistics.median(ts) * 1e3, 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res: dict = {
        "torch": torch.__version__,
        "capability": list(torch.cuda.get_device_capability()),
        "device": torch.cuda.get_device_name(),
    }
    try:
        res["quack"] = importlib.metadata.version("quack-kernels")
        from quack.gemm_interface import gemm as _  # noqa: F401
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        res["quack"] = "absent"
        res["reason"] = f"{type(exc).__name__}: {exc}"
        args.out.write_text(json.dumps(res, indent=1) + "\n")
        print(json.dumps(res))
        return 0
    from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm as bg
    from rl_engine.backends.cuda.model_specific.minimax_h3 import fixed_fp32_gemm as fx
    from rl_engine.backends.shared.triton.gemm import h3_projection as g

    torch.backends.cuda.matmul.allow_tf32 = False
    res["backend_forced"] = bg.backend()
    res["auto_capabilities"] = [list(c) for c in bg.AUTO_CAPABILITIES]
    calls: list[int] = []
    real = bg._quack_gemm()
    bg._quack_gemm = lambda: lambda *a, **k: calls.append(1) or real(*a, **k)
    gen = torch.Generator(device="cuda").manual_seed(0)
    cases = []
    for m, n, k in SHAPES:
        for layout in ("nn", "b_t", "a_t", "unit"):
            for out_dtype in (torch.float32, torch.bfloat16):
                a, b, kw = operands(m, n, k, layout, gen)
                for name, ours, theirs in (
                    ("gemm", bg.gemm, fx.gemm),
                    ("projection", bg.projection, g.gemm),
                ):
                    entry = {
                        "shape": [m, n, k],
                        "layout": layout,
                        "out": str(out_dtype).split(".")[-1],
                        "launch": name,
                    }
                    try:
                        before = len(calls)
                        got = ours(a, b, out_dtype=out_dtype, **kw)
                        entry["ran_quack"] = len(calls) > before
                        want = theirs(a, b, out_dtype=out_dtype, **kw)
                        entry["equal"] = bool(torch.equal(bits(got), bits(want)))
                        if entry["ran_quack"] and layout == "b_t" and out_dtype == torch.float32:
                            call = dict(out_dtype=out_dtype, **kw)
                            entry["quack_ms"] = timed(lambda a=a, b=b: ours(a, b, **call))
                            entry["triton_ms"] = timed(lambda a=a, b=b: theirs(a, b, **call))
                        del got, want
                    except Exception as exc:  # a build without this architecture raises here
                        entry["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                    cases.append(entry)
                del a, b
        torch.cuda.empty_cache()
    res["cases"] = cases
    ran = [c for c in cases if c.get("ran_quack")]
    res["summary"] = {
        "cases": len(cases),
        "errors": sum("error" in c for c in cases),
        "ran_quack": len(ran),
        "ran_quack_equal": sum(bool(c.get("equal")) for c in ran),
        "all_equal": bool(cases) and all(c.get("equal") is True for c in cases),
    }
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
