"""Shared batch-invariance probe for the prior-art survey (#420 maintainer rule).

A candidate is fn(**inputs) -> Tensor | tuple[Tensor]. "Rows" are the batch axis:
row args are sliced together along their row dim; everything else is shared.

Checks (all bitwise, matching tolerance_contract.json forward/gradient_invariance):
  fwd_rows      out[row] identical when the row runs alone, inside batches of
                several sizes, and at different offsets
  rowgrad_rows  same for gradients of row args (per-row / token gradients)
  param_repeat  gradients of shared args identical on a repeated full run
  param_c4      shared-arg gradient of a batch == FP32 sum of single-row
                gradients in row order (the contract's singleton aggregate)
"""

from __future__ import annotations

import torch


def _flat(out):
    return list(out) if isinstance(out, (tuple, list)) else [out]


def _take(t, rows, dim):
    return t.index_select(dim, rows)


class Probe:
    def __init__(self, fn, inputs, row_dims, grad_names, out_row_dims, seed=0):
        self.fn = fn
        self.inputs = inputs  # full-batch inputs
        self.row_dims = row_dims  # {name: dim}
        self.grad_names = grad_names
        self.out_row_dims = out_row_dims  # list, one per output
        n = {inputs[k].shape[d] for k, d in row_dims.items()}
        assert len(n) == 1, n
        self.n = n.pop()
        dev = next(iter(inputs.values())).device
        outs = _flat(fn(**inputs))
        g = torch.Generator(device=dev).manual_seed(seed)
        self.ups = [torch.randn(o.shape, device=dev, generator=g).to(o.dtype) for o in outs]

    def run(self, rows=None):
        inp = {}
        for k, v in self.inputs.items():
            if rows is not None and k in self.row_dims:
                v = _take(v, rows, self.row_dims[k])
            if k in self.grad_names:
                v = v.detach().clone().requires_grad_(True)
            inp[k] = v
        outs = _flat(self.fn(**inp))
        ups = self.ups
        if rows is not None:
            ups = [_take(u, rows, d) for u, d in zip(ups, self.out_row_dims)]
        has_grad = [o.requires_grad for o in outs]
        if any(has_grad):
            torch.autograd.backward(
                [o for o, h in zip(outs, has_grad) if h], [u for u, h in zip(ups, has_grad) if h]
            )
        grads = {k: (inp[k].grad.detach() if inp[k].grad is not None else None) for k in self.grad_names}
        return [o.detach() for o in outs], grads

    def check(self, sizes, offsets, single_rows, c4_rows):
        dev = next(iter(self.inputs.values())).device
        full_out, full_grad = self.run()
        res = {"fwd_rows": True, "rowgrad_rows": True, "param_repeat": True, "param_c4": True,
               "has_backward": any(g is not None for g in full_grad.values())}
        detail = []

        def cmp_rows(rows, outs, grads):
            ok_f = all(
                torch.equal(o, _take(fo, rows, d))
                for o, fo, d in zip(outs, full_out, self.out_row_dims)
            )
            ok_g = True
            for k in self.row_dims:
                if k in self.grad_names and grads[k] is not None:
                    ok_g &= torch.equal(grads[k], _take(full_grad[k], rows, self.row_dims[k]))
            return ok_f, ok_g

        cases = [torch.tensor([r], device=dev) for r in single_rows]
        for s in sizes:
            for off in offsets:
                if off + s <= self.n:
                    cases.append(torch.arange(off, off + s, device=dev))
        for rows in cases:
            outs, grads = self.run(rows)
            f, g = cmp_rows(rows, outs, grads)
            res["fwd_rows"] &= f
            res["rowgrad_rows"] &= g
            if not (f and g):
                detail.append(f"rows[{int(rows[0])}:{int(rows[-1]) + 1}] fwd={f} rowgrad={g}")
        # parameter gradients
        shared = [k for k in self.grad_names if k not in self.row_dims]
        _, again = self.run()
        for k in shared:
            if full_grad[k] is not None and not torch.equal(full_grad[k], again[k]):
                res["param_repeat"] = False
                detail.append(f"{k}: repeat differs")
        if shared and res["has_backward"]:
            rows = torch.arange(c4_rows, device=dev)
            _, batch_grad = self.run(rows)
            acc = {k: None for k in shared}
            for r in range(c4_rows):
                _, gr = self.run(torch.tensor([r], device=dev))
                for k in shared:
                    if gr[k] is None:
                        continue
                    acc[k] = gr[k].float().clone() if acc[k] is None else acc[k] + gr[k].float()
            for k in shared:
                if acc[k] is None:
                    continue
                if not torch.equal(batch_grad[k].float(), acc[k]):
                    res["param_c4"] = False
                    diff = (batch_grad[k].float() - acc[k]).abs().max().item()
                    detail.append(f"{k}: C4 max|diff|={diff:.3g}")
        else:
            res["param_c4"] = None
        if not res["has_backward"]:
            res["rowgrad_rows"] = res["param_repeat"] = res["param_c4"] = None
        return res, detail


def fmt(name, res, detail):
    def b(v):
        return "n/a" if v is None else ("yes" if v else "NO")

    line = (f"{name:44s} fwd-rows {b(res['fwd_rows']):3s} | row-grad {b(res['rowgrad_rows']):3s} | "
            f"param repeat {b(res['param_repeat']):3s} | param C4 {b(res['param_c4']):3s}")
    if detail:
        line += "\n" + "\n".join("      " + d for d in detail[:6])
    return line


def sweep_sizes(n):
    """Dense batch sizes: 1..9, then 2^k - 1, 2^k, 2^k + 1 up to n, and n itself.

    Kernel heuristics (split reductions, tile/config choice, cuBLAS algorithms) switch on the
    row count; sparse sizes miss the switch points and give false "batch-invariant" verdicts.
    """
    s = set(range(1, min(n, 9) + 1))
    k = 16
    while k <= n:
        s.update(v for v in (k - 1, k, k + 1) if v <= n)
        k *= 2
    s.add(n)
    return sorted(s)


def sweep(probe, probe_rows, sizes=None, seed=0):
    """Each probe row alone vs embedded at the front, middle and back of batches of every size
    (filler rows drawn from the rest of the batch), plus the whole batch in reverse order.

    Returns (ok_fwd, ok_rowgrad or None, failures) where failures lists (size, position, row).
    """
    p = probe
    dev = next(iter(p.inputs.values())).device
    sizes = sizes or sweep_sizes(p.n)
    g = torch.Generator(device="cpu").manual_seed(seed)
    alone = {r: p.run(torch.tensor([r], device=dev)) for r in probe_rows}
    ok_f, ok_g, fails = True, None, []
    row_grads = [k for k in p.row_dims if k in p.grad_names]

    def compare(rows, pos, r, outs, grads):
        nonlocal ok_f, ok_g
        a_out, a_grad = alone[r]
        f = all(torch.equal(o.index_select(d, torch.tensor([pos], device=dev)), ao)
                for o, ao, d in zip(outs, a_out, p.out_row_dims))
        gg = None
        for k in row_grads:
            if grads[k] is None:
                continue
            same = torch.equal(grads[k].index_select(p.row_dims[k], torch.tensor([pos], device=dev)), a_grad[k])
            gg = same if gg is None else (gg and same)
        ok_f &= f
        if gg is not None:
            ok_g = gg if ok_g is None else (ok_g and gg)
        if not f or gg is False:
            fails.append((len(rows), pos, r, "fwd" if not f else "grad"))

    for m in sizes:
        for r in probe_rows:
            others = torch.randperm(p.n, generator=g)
            others = others[others != r][: m - 1]
            for pos in sorted({0, (m - 1) // 2, m - 1}):
                rows = torch.cat([others[:pos], torch.tensor([r]), others[pos:]]).to(dev)
                outs, grads = p.run(rows)
                compare(rows, pos, r, outs, grads)
    rev = torch.arange(p.n - 1, -1, -1, device=dev)
    outs, grads = p.run(rev)
    for r in probe_rows:
        compare(rev, p.n - 1 - r, r, outs, grads)
    return ok_f, ok_g, fails
