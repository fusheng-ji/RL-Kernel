#!/usr/bin/env python
"""Minimal cross-host snapshot tool for RFC #1103 experiments (local, not part of the repo).

  snapshot.py export --backend {torch_ref,triton} --device {cpu,cuda} --out FILE [--ptxas PATH]
  snapshot.py compare A.json B.json

Each case stores raw-byte SHA-256 of forward output and every gradient, a row-local
invariance probe (row 0 at batch 1 / 7 / full), repeat determinism, and a provenance block.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

BATCH = 64
HIDDEN = 4096
SEED = 1234
DTYPES = ["bfloat16", "float32"]
OPS = ["silu", "swiglu", "rms_norm", "rope"]


def sha(t):
    import torch

    b = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(b).hexdigest()


def make_inputs(op, dtype):
    import torch

    g = torch.Generator().manual_seed(SEED)
    dt = getattr(torch, dtype)

    def r(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32).to(dt)

    if op == "silu":
        return {"x": r(BATCH, HIDDEN)}, r(BATCH, HIDDEN)
    if op == "swiglu":
        return {"gate": r(BATCH, HIDDEN), "up": r(BATCH, HIDDEN)}, r(BATCH, HIDDEN)
    if op == "rms_norm":
        return {"x": r(BATCH, HIDDEN), "weight": r(HIDDEN)}, r(BATCH, HIDDEN)
    if op == "rope":
        S, H, D = 16, 8, 128
        pos = torch.arange(S).unsqueeze(0).repeat(BATCH, 1)
        return {"x": r(BATCH, H, S, D), "positions": pos}, r(BATCH, H, S, D)
    raise ValueError(op)


BATCHED = {"silu": ["x"], "swiglu": ["gate", "up"], "rms_norm": ["x"], "rope": ["x", "positions"]}
GRAD_ARGS = {"silu": ["x"], "swiglu": ["gate", "up"], "rms_norm": ["x", "weight"], "rope": ["x"]}
# gradients that are reductions over the batch (not row-local)
BATCH_REDUCED = {"rms_norm": ["weight"]}


def ref_fn(op):
    import torch

    def silu(x):
        return (x.float() * torch.sigmoid(x.float())).to(x.dtype)

    def swiglu(gate, up):
        return (gate.float() * torch.sigmoid(gate.float()) * up.float()).to(gate.dtype)

    def rms(x, weight, eps=1e-6):
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
        return (y * weight.float()).to(x.dtype)

    def rope(x, positions, theta=1_000_000.0):
        D = x.shape[-1]
        half = D // 2
        inv = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / half))
        f = positions.to(x.device, torch.float32).unsqueeze(1).unsqueeze(-1) * inv  # [B,1,S,half]
        c, s = f.cos(), f.sin()
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1).to(x.dtype)

    return {"silu": silu, "swiglu": swiglu, "rms_norm": rms, "rope": rope}[op]


def triton_fn(op):
    from rl_engine.kernels.ops.triton.activation.swiglu import TritonSiLUOp, TritonSwiGLUOp
    from rl_engine.kernels.ops.triton.rmsnorm_triton import RMSNormTritonOp
    from rl_engine.kernels.ops.triton.rotary_embedding.rope import TritonRoPEOp

    return {
        "silu": TritonSiLUOp(),
        "swiglu": TritonSwiGLUOp(),
        "rms_norm": RMSNormTritonOp(),
        "rope": TritonRoPEOp(),
    }[op]


def run(fn, op, inputs, grad_out, device):
    import torch

    args = {}
    for k, v in inputs.items():
        v = v.to(device)
        if k in GRAD_ARGS[op]:
            v = v.clone().requires_grad_(True)
        args[k] = v
    y = fn(**args) if op != "rope" else fn(args["x"], args["positions"])
    y.backward(grad_out.to(device))
    grads = {k: args[k].grad for k in GRAD_ARGS[op]}
    return y.detach(), grads


def slice_batch(op, inputs, grad_out, n):
    out = {}
    for k, v in inputs.items():
        out[k] = v[:n] if k in BATCHED[op] else v
    return out, grad_out[:n]


def provenance(args):
    import torch

    p = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "backend": args.backend,
        "device": args.device,
        "flashinfer_triton_imported": "flashinfer.triton" in sys.modules,
        "env_TRITON_PTXAS_BLACKWELL_PATH": os.environ.get("TRITON_PTXAS_BLACKWELL_PATH"),
        "env_TRITON_PTXAS_PATH": os.environ.get("TRITON_PTXAS_PATH"),
    }
    try:
        import triton

        p["triton"] = triton.__version__
    except Exception:
        p["triton"] = None
    if args.device == "cuda" and torch.cuda.is_available():
        p["compute_capability"] = "%d.%d" % torch.cuda.get_device_capability()
        p["gpu_name"] = torch.cuda.get_device_name()
    else:
        p["compute_capability"] = None
    ptx = os.environ.get("TRITON_PTXAS_BLACKWELL_PATH") or os.environ.get("TRITON_PTXAS_PATH")
    if not ptx:
        try:
            import triton.backends.nvidia as nv

            cand = os.path.join(os.path.dirname(nv.__file__), "bin", "ptxas-blackwell")
            ptx = cand if os.path.exists(cand) else os.path.join(os.path.dirname(nv.__file__), "bin", "ptxas")
        except Exception:
            ptx = None
    p["ptxas_source"] = "env" if (os.environ.get("TRITON_PTXAS_BLACKWELL_PATH") or os.environ.get("TRITON_PTXAS_PATH")) else "triton_bundled"
    if ptx and os.path.exists(ptx):
        try:
            p["ptxas_version"] = subprocess.run([ptx, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
        except Exception:
            p["ptxas_version"] = None
    try:
        p["repo_head"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return p


def export(args):
    import torch

    if args.ptxas:
        os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = args.ptxas
        os.environ["TRITON_PTXAS_PATH"] = args.ptxas
    torch.use_deterministic_algorithms(False)
    cases = {}
    for op in OPS:
        for dtype in DTYPES:
            inputs, g = make_inputs(op, dtype)
            fn = ref_fn(op) if args.backend == "torch_ref" else triton_fn(op)
            key = f"{op}/{dtype}"
            y, grads = run(fn, op, inputs, g, args.device)
            rec = {"fwd": sha(y), "grads": {k: sha(v) for k, v in grads.items()}}
            y2, grads2 = run(fn, op, inputs, g, args.device)
            rec["repeat_identical"] = sha(y2) == rec["fwd"] and all(sha(grads2[k]) == rec["grads"][k] for k in grads)
            # row-local invariance: row 0 at several batch sizes
            row = {}
            for n in (1, 7, BATCH):
                si, sg = slice_batch(op, inputs, g, n)
                yn, gn = run(fn, op, si, sg, args.device)
                row[str(n)] = {
                    "fwd_row0": sha(yn[:1]),
                    "grads_row0": {k: sha(v[:1]) for k, v in gn.items() if k not in BATCH_REDUCED.get(op, [])},
                }
            rec["row_invariant"] = len({json.dumps(v, sort_keys=True) for v in row.values()}) == 1
            rec["row0"] = row
            cases[key] = rec
    out = {"provenance": provenance(args), "cases": cases}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    bad = [k for k, v in cases.items() if not (v["repeat_identical"] and v["row_invariant"])]
    print(f"wrote {args.out}: {len(cases)} cases; repeat/row-invariance failures: {bad or 'none'}")


FP_KEYS = ["torch", "triton", "cuda", "ptxas_version", "ptxas_source", "compute_capability"]


def compare(args):
    a, b = (json.load(open(p)) for p in (args.a, args.b))
    pa, pb = a["provenance"], b["provenance"]
    diff_tc = [k for k in ("triton", "ptxas_version", "ptxas_source") if pa.get(k) != pb.get(k)]
    diff_arch = pa.get("compute_capability") != pb.get("compute_capability")
    print(f"A: {args.a}  B: {args.b}")
    if pa.get("backend") != pb.get("backend"):
        print(f"REFUSED: different backends ({pa.get('backend')} vs {pb.get('backend')}); compare same-backend snapshots only")
        sys.exit(2)
    print("toolchain differs on:", diff_tc or "nothing", "| arch differs:", diff_arch)
    verdict_prefix = "NOT-COMPARABLE(toolchain) " if diff_tc else ""
    for key in sorted(set(a["cases"]) & set(b["cases"])):
        ca, cb = a["cases"][key], b["cases"][key]
        same_f = ca["fwd"] == cb["fwd"]
        same_g = ca["grads"] == cb["grads"]
        print(f"{key:20s} fwd={'=' if same_f else 'DIFF'} grads={'=' if same_g else 'DIFF'} "
              f"{verdict_prefix if not (same_f and same_g) else ''}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--backend", choices=["torch_ref", "triton"], required=True)
    e.add_argument("--device", choices=["cpu", "cuda"], required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--ptxas")
    e.set_defaults(fn=export)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(fn=compare)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
