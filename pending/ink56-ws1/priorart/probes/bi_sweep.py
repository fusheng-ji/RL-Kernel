"""Batch-invariance sweep for the INK-56 WS1 prior-art survey (#420 maintainer rule).

Row-wise ops: a probe row alone must give the same bits as the same row inside batches of
many sizes, at the front, middle and back, for several seeds. Forward outputs and row-local
gradients (gradients of row inputs) are compared bitwise; the worst |diff| and ULP distance
are recorded when they differ. Shared-parameter gradients are checked for run-to-run
determinism (3 repeats at the largest size, bitwise).

Derived from rl-kernel-pr-template/survey/bi_harness.py (same probe idea, extended with
diff magnitudes, multiple seeds and a size list given by the caller).
"""

from __future__ import annotations

import json
import time
import traceback

import torch

SIZES = [1, 2, 3, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025,
         2047, 2048, 3071, 3072, 3073, 4095, 4096]


def ulp_of(b: torch.Tensor) -> torch.Tensor:
    """Spacing of the reference value's format at |b| (bf16: 7, fp16: 10, fp32: 23 mantissa bits)."""
    bits = {torch.bfloat16: 7, torch.float16: 10, torch.float32: 23}.get(b.dtype, 23)
    tiny = torch.finfo(b.dtype).tiny if b.is_floating_point() else 1.0
    _, e = torch.frexp(b.float().abs().clamp_min(tiny))
    return torch.ldexp(torch.ones_like(b, dtype=torch.float32), (e - 1 - bits))


def diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """(max |a - b|, max |a - b| in units of the reference value's ULP)."""
    if a.shape != b.shape:
        return float("inf"), float("inf")
    if not a.is_floating_point():
        return float((a != b).sum()), float((a != b).sum())
    if not a.numel():
        return 0.0, 0.0
    ad = torch.nan_to_num((a.float() - b.float()).abs(), nan=float("inf"))
    return ad.max().item(), (ad / ulp_of(b)).max().item()


class Acc:
    """Worst-case accumulator for one (candidate, quantity)."""

    def __init__(self):
        self.ok, self.n, self.fail, self.abs, self.ulp, self.where = True, 0, 0, 0.0, 0.0, None
        self.tags = []

    def add(self, a, b, where):
        self.n += 1
        if torch.equal(a, b):
            return
        d, u = diff(a, b)
        self.ok = False
        self.fail += 1
        self.tags.append(where)
        if d > self.abs or self.where is None:
            self.abs, self.ulp, self.where = max(d, self.abs), max(u, self.ulp), where
        self.ulp = max(u, self.ulp)

    def dump(self):
        import re

        sizes = sorted({int(m.group(2)) for t in self.tags for m in [re.search(r"(size|T)=(\d+)", t or "")] if m})
        return {"bi": self.ok, "cases": self.n, "failing": self.fail, "max_abs": self.abs,
                "max_ulp_of_ref": round(self.ulp, 2), "worst": self.where, "failing_sizes": sizes,
                "failing_sample": self.tags[:12]}


def _flat(o):
    return list(o) if isinstance(o, (tuple, list)) else [o]


def run_rows(fn, inputs, row_dims, grad_names, out_row_dims, rows, ups):
    """Run fn on a row subset; backward with the matching slice of the fixed upstream grads."""
    inp = {}
    for k, v in inputs.items():
        if rows is not None and k in row_dims:
            v = v.index_select(row_dims[k], rows)
        if k in grad_names:
            v = v.detach().clone().requires_grad_(True)
        inp[k] = v
    outs = _flat(fn(**inp))
    if ups is not None:
        u = ups if rows is None else [x.index_select(d, rows) for x, d in zip(ups, out_row_dims)]
        pairs = [(o, g) for o, g in zip(outs, u) if o.requires_grad]
        if pairs:
            torch.autograd.backward([p[0] for p in pairs], [p[1] for p in pairs])
    grads = {k: (inp[k].grad.detach().clone() if inp[k].grad is not None else None) for k in grad_names}
    return [o.detach().clone() for o in outs], grads


def sweep(fn, make_inputs, row_dims, grad_names, out_row_dims, *, n, seeds=(0, 1, 2),
          probe_rows=None, sizes=SIZES, param_repeat=3, backward=True, log=print):
    """make_inputs(seed) -> dict of full-batch inputs with n rows. Returns a result dict."""
    res = {"fwd": Acc(), "rowgrad": Acc(), "param_repeat": None, "seeds": list(seeds),
           "sizes": [s for s in sizes if s <= n], "positions": "front/middle/back"}
    row_grads = [k for k in grad_names if k in row_dims]
    shared = [k for k in grad_names if k not in row_dims]
    t0 = time.time()
    for seed in seeds:
        inputs = make_inputs(seed)
        dev = next(v for v in inputs.values() if torch.is_tensor(v)).device
        full, _ = run_rows(fn, inputs, row_dims, [], out_row_dims, None, None)
        ups = None
        if backward and grad_names:
            g = torch.Generator(device=dev).manual_seed(1000 + seed)
            ups = [torch.randn(o.shape, device=dev, generator=g).to(o.dtype) if o.is_floating_point() else None
                   for o in full]
            ups = [u for u in ups if u is not None]
        prs = probe_rows or [n // 3, n - 1]
        alone = {r: run_rows(fn, inputs, row_dims, grad_names if backward else [], out_row_dims,
                             torch.tensor([r], device=dev), ups) for r in prs}
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for m in res["sizes"]:
            for r in prs:
                others = torch.randperm(n, generator=gen)
                others = others[others != r][: m - 1]
                for pos in sorted({0, (m - 1) // 2, m - 1}):
                    rows = torch.cat([others[:pos], torch.tensor([r]), others[pos:]]).to(dev)
                    outs, grads = run_rows(fn, inputs, row_dims, grad_names if backward else [],
                                           out_row_dims, rows, ups)
                    a_out, a_grad = alone[r]
                    sel = torch.tensor([pos], device=dev)
                    where = f"seed={seed} size={m} pos={pos} row={r}"
                    for o, ao, d in zip(outs, a_out, out_row_dims):
                        res["fwd"].add(o.index_select(d, sel), ao, where)
                    for k in row_grads:
                        if grads.get(k) is not None:
                            res["rowgrad"].add(grads[k].index_select(row_dims[k], sel), a_grad[k], where)
        if backward and shared and seed == seeds[0]:
            ref = run_rows(fn, inputs, row_dims, grad_names, out_row_dims, None, ups)[1]
            same = 0
            for _ in range(param_repeat):
                again = run_rows(fn, inputs, row_dims, grad_names, out_row_dims, None, ups)[1]
                same += int(all(torch.equal(ref[k], again[k]) for k in shared if ref[k] is not None))
            res["param_repeat"] = f"{same}/{param_repeat} bitwise repeats of {shared} at {n} rows"
        del inputs
        torch.cuda.empty_cache()
    out = {"fwd": res["fwd"].dump(), "seeds": res["seeds"], "sizes": res["sizes"],
           "positions": res["positions"], "seconds": round(time.time() - t0, 1)}
    if backward and row_grads:
        out["rowgrad"] = res["rowgrad"].dump()
        out["rowgrad_names"] = row_grads
    if res["param_repeat"]:
        out["param_repeat"] = res["param_repeat"]
    return out


def record(results, name, thunk, log=print):
    t0 = time.time()
    try:
        results[name] = thunk()
    except Exception as e:  # noqa: BLE001
        results[name] = {"error": f"{type(e).__name__}: {str(e)[:400]}",
                         "trace": traceback.format_exc()[-1500:]}
    results[name]["wall_s"] = round(time.time() - t0, 1)
    log(f"== {name}\n{json.dumps(results[name], indent=1, default=str)}", flush=True)


def env_header():
    import platform
    import importlib.metadata as md
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for p in ("triton", "liger_kernel", "fla-core", "vllm", "sglang", "flashinfer-python",
              "transformer_engine", "cut-cross-entropy"):
        try:
            info[p] = md.version(p)
        except Exception:  # noqa: BLE001
            info[p] = None
    return info


def compare_to(fn, inputs, row_dims, grad_names, out_row_dims, ref, *, rows=None, seed=5):
    """Run fn and a reference callable `ref` (same signature) on the same rows with the same
    upstream gradient; return bitwise / max |diff| per output and per gradient."""
    dev = next(v for v in inputs.values() if torch.is_tensor(v)).device
    rows = rows if rows is not None else torch.arange(next(inputs[k].shape[d] for k, d in row_dims.items()),
                                                       device=dev)
    probe, _ = run_rows(fn, inputs, row_dims, [], out_row_dims, rows, None)
    g = torch.Generator(device=dev).manual_seed(seed)
    ups = [torch.randn(o.shape, device=dev, generator=g).to(o.dtype) for o in probe]
    a_out, a_grad = run_rows(fn, inputs, row_dims, grad_names, out_row_dims, rows, None if not grad_names else ups)
    b_probe, _ = run_rows(ref, inputs, row_dims, [], out_row_dims, rows, None)
    ups_b = [u.to(o.dtype) for u, o in zip(ups, b_probe)]
    b_out, b_grad = run_rows(ref, inputs, row_dims, grad_names, out_row_dims, rows, None if not grad_names else ups_b)
    res = {}
    for i, (a, b) in enumerate(zip(a_out, b_out)):
        res[f"out{i}"] = {"bitwise": bool(torch.equal(a, b.to(a.dtype))), "max_abs": diff(a.float(), b.float())[0]}
    for k in grad_names:
        if a_grad.get(k) is not None and b_grad.get(k) is not None:
            res[f"d{k}"] = {"bitwise": bool(torch.equal(a_grad[k], b_grad[k].to(a_grad[k].dtype))),
                            "max_abs": diff(a_grad[k].float(), b_grad[k].float())[0]}
    return res
