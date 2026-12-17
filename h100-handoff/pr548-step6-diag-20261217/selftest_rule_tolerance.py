"""Selftest for diagnose_rule_tolerance.py: no GPU, no reference, about 2 min, 8 GB RAM.

Builds two synthetic FP32 "runs" that start from the real checkpoint weights (L6 MLP gate_proj
and L0 input LayerNorm), take one torch.optim.AdamW(foreach=False, fused=False) FP32 step with
slightly different gradients, and record their evidence in the PR's format (report.json + SHA-256
manifest rows). Nothing differs between the runs except the gradients, so every residual is FP32
arithmetic. Expected: the PR-head rule reports more than 2 ulps on tiny gate_proj weights, the
step-rounding term (K=4) passes everything, and the script reproduces `explained_update`.

Usage: PYTHONPATH=<src> python selftest_rule_tolerance.py <checkpoint>   (prints PASS or FAIL)
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from tools.validation.models.qwen3_ppo.compare_fixed import (
    OPTIMIZER,
    checkpoint_weight,
    explained_update,
    report,
)

NAMES = ("model.layers.6.mlp.gate_proj.weight", "model.layers.0.input_layernorm.weight")


def write(root, rows, key, value):
    path = root / (hashlib.sha256(key.encode()).hexdigest() + ".pt")
    torch.save(value.contiguous(), path)
    rows[key] = dict(
        path=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        shape=list(value.shape),
        dtype=str(value.dtype),
    )


def run(root, status, p0s, grads, norm, loss):
    root.mkdir()
    rows = {}
    write(root, rows, "0/loss", torch.tensor(loss, dtype=torch.float64))
    write(root, rows, "0/grad_norm", torch.tensor(norm, dtype=torch.float64))
    scale = torch.tensor(min(1.0, 1.0 / (norm + 1e-6)), dtype=torch.float32)
    write(root, rows, "0/clipped_norm", torch.tensor(1.0, dtype=torch.float64))
    for name in NAMES:
        g = grads[name]
        write(root, rows, f"0/gradient/{name}", g)
        q = torch.nn.Parameter(p0s[name].clone())
        opt = torch.optim.AdamW([q], **OPTIMIZER, foreach=False, fused=False)
        q.grad = g * scale
        opt.step()
        write(root, rows, f"0/update/{name}", q.detach() - p0s[name])
    (root / "report.json").write_text(
        json.dumps(dict(status=status, role="critic", precision="fp32", artifacts=rows))
    )


def main():
    checkpoint = Path(sys.argv[1])
    here = Path(__file__).resolve().parent
    torch.manual_seed(0)
    p0s = {n: checkpoint_weight(checkpoint, n).float() for n in NAMES}
    g_left = {
        n: (torch.randn_like(p) * 3e-5 * torch.exp(torch.randn_like(p))) for n, p in p0s.items()
    }
    g_right = {
        n: (g.double() * (1 + 2e-6 * torch.randn_like(g, dtype=torch.float64))).float()
        for n, g in g_left.items()
    }
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run(tmp / "left", "fixed_reference_complete", p0s, g_left, 357.0, 2.33)
        run(tmp / "right", "fixed_candidate_complete", p0s, g_right, 357.00016, 2.3300012)
        left, right = report(tmp / "left"), report(tmp / "right")
        keys = [f"0/update/{n}" for n in NAMES]
        explained = {}
        for key in keys:
            p0 = checkpoint_weight(checkpoint, key.split("/update/", 1)[1])
            explained[key] = explained_update(key, p0, tmp / "left", left, tmp / "right", right)
        (tmp / "comparison.json").write_text(
            json.dumps(dict(status="failed", failures=keys, explained_updates=explained))
        )
        out = tmp / "diag.json"
        subprocess.run(
            [
                sys.executable,
                str(here / "diagnose_rule_tolerance.py"),
                "--reference",
                str(tmp / "left"),
                "--other",
                str(tmp / "right"),
                "--comparison",
                str(tmp / "comparison.json"),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(out),
                "--no-verify-checkpoint",
            ],
            check=True,
        )
        d = json.loads(out.read_text())
        gate, norm = (d["updates"][k] for k in keys)

        def check(label, cond):
            nonlocal ok
            print(("ok   " if cond else "FAIL ") + label)
            ok &= bool(cond)

        check(
            "reproduces explained_update (both tensors)",
            gate["reproduces_explained_update"] and norm["reproduces_explained_update"],
        )
        check("matches the comparison record", gate["matches_step6_record"])
        print(
            f"     (gate_proj elements over 2 ulps: |w| <= {gate['over_max_abs_weight']:.2e}, "
            f"|u|/|w| up to {gate['over_max_update_to_weight']:.1f})"
        )
        check(
            "PR-head rule > 2 ulps on tiny gate_proj weights from FP32 arithmetic alone",
            not gate["pr_head_passed"] and gate["over_max_abs_weight"] < 1e-4,
        )
        check("step-rounding term K=4 passes gate_proj", gate["step_term_k4_passed"])
        check("LayerNorm (no tiny weights) passes the PR-head rule", norm["pr_head_passed"])
        check(
            "scalars in FP32 ulps", abs(d["scalars"]["0/grad_norm"]["diff_fp32_ulps"] - 5.24) < 0.1
        )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
