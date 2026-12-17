"""PR #548 step 6, open item B: re-run the explained-update rule on kept tensors with diagnostics.

CPU only. Run from <src> at c54fe2fb (PYTHONPATH=<src>). For one comparison (a candidate against
the HF FP32 reference, or a TP2-vs-TP4 comparison), this:

1. reproduces the PR-head rule (`compare_fixed.explained_update`, 2 FP32 ulps of the weight) on
   every update tensor that the comparison lists as over its bound, and checks the result against
   the comparison's own `explained_updates` entry where there is one;
2. reports where the residual exceeds 2 ulps: how many elements, their |weight| and |update|;
3. applies the same residual to a tolerance with a step-rounding term,
   2 ulps of the weight + K ulps of max(|u_left|, |u_right|), for K = 2, 4 and 8, because the AdamW
   step is itself computed in FP32 and its rounding scales with |u|, not with |w|;
4. prints the scalar tensors (loss, grad_norm, clipped_norm) of both runs and their difference in
   FP32 ulps of the left value.

It reads the evidence tensors through `fixed_contract.read_tensor` (SHA-256 checked) and changes
nothing. Writes one JSON to --output, which must not exist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tools.validation.models.qwen3_ppo.compare_fixed import (
    OPTIMIZER,
    STEP_ROUNDING_ULPS,
    adamw_directions,
    checkpoint_weight,
    explained_update,
    fp32_ulp,
    report,
)
from tools.validation.models.qwen3_ppo.fixed_contract import read_tensor, verify_checkpoint

SCALARS = ("loss", "grad_norm", "clipped_norm")
STEP_KS = (2, 4, 8)


def residual_detail(key, p0, left_root, left, right_root, right):
    """The residual of `explained_update`, elementwise, with the weights and updates around it."""
    t, name = int(key.split("/", 1)[0]), key.split("/update/", 1)[1]
    lr, wd = OPTIMIZER["lr"], OPTIMIZER["weight_decay"]
    d_left = adamw_directions(left_root, left, name, t + 1)[t]
    d_right = adamw_directions(right_root, right, name, t + 1)[t]
    p_left, p_right = p0.clone(), p0.clone()
    for s in range(t):
        p_left += read_tensor(left_root, left["artifacts"][f"{s}/update/{name}"]).double()
        p_right += read_tensor(right_root, right["artifacts"][f"{s}/update/{name}"]).double()
    u_left = read_tensor(left_root, left["artifacts"][key]).double()
    u_right = read_tensor(right_root, right["artifacts"][key]).double()
    predicted = -lr * (d_right - d_left) - lr * wd * (p_right - p_left)
    residual = (u_right - u_left - predicted).abs()
    largest = torch.stack(
        [p_left.abs(), (p_left + u_left).abs(), p_right.abs(), (p_right + u_right).abs()]
    ).amax(0)
    w_ulp = fp32_ulp(largest)
    u_ulp = fp32_ulp(torch.maximum(u_left.abs(), u_right.abs()))
    ulps = residual / w_ulp
    over = ulps > STEP_ROUNDING_ULPS
    out = dict(
        elements=residual.numel(),
        pr_head_max_ulps=float(ulps.max()),
        pr_head_passed=bool(not over.any()),
        elements_over_2_ulps=int(over.sum()),
    )
    if over.any():
        out.update(
            over_max_abs_weight=float(largest[over].max()),
            over_min_abs_update=float(torch.maximum(u_left.abs(), u_right.abs())[over].min()),
            over_max_update_to_weight=float(
                (torch.maximum(u_left.abs(), u_right.abs()) / largest.clamp_min(1e-30))[over].max()
            ),
            over_max_residual=float(residual[over].max()),
        )
    for k in STEP_KS:
        ratio = residual / (STEP_ROUNDING_ULPS * w_ulp + k * u_ulp)
        out[f"step_term_k{k}_max_ratio"] = float(ratio.max())
        out[f"step_term_k{k}_passed"] = bool((ratio <= 1).all())
    worst = int(ulps.flatten().argmax())
    out.update(
        worst_element=worst,
        worst_p0=float(p0.flatten()[worst]),
        worst_u_left=float(u_left.flatten()[worst]),
        worst_u_right=float(u_right.flatten()[worst]),
    )
    return out


def scalar_rows(left_root, left, right_root, right):
    rows = {}
    for key in sorted(left["artifacts"]):
        step, _, name = key.partition("/")
        if name not in SCALARS:
            continue
        a = float(read_tensor(left_root, left["artifacts"][key]))
        b = float(read_tensor(right_root, right["artifacts"][key]))
        ulp = float(fp32_ulp(torch.tensor(a, dtype=torch.float64)))
        rows[key] = dict(left=a, right=b, diff=b - a, diff_fp32_ulps=(b - a) / ulp)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True, help="left run (HF FP32 or TP2 run)")
    p.add_argument("--other", type=Path, required=True, help="right run (candidate or TP4 run)")
    p.add_argument("--comparison", type=Path, required=True, help="its step-6 comparison JSON")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-verify-checkpoint", action="store_true", help="selftest only")
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("output exists")
    if not a.no_verify_checkpoint:
        verify_checkpoint(a.checkpoint)
    left, right = report(a.reference), report(a.other)
    if not left["precision"] == right["precision"] == "fp32":
        raise ValueError("the update rule applies to FP32 runs only")
    comparison = json.loads(a.comparison.read_text())
    keys = sorted(
        k
        for k in set(comparison.get("failures", [])) | set(comparison.get("explained_updates", {}))
        if "/update/" in k
    )
    updates = {}
    for key in keys:
        p0 = checkpoint_weight(a.checkpoint, key.split("/update/", 1)[1])
        if p0 is None:
            updates[key] = dict(rule="n/a (not a checkpoint parameter)")
            continue
        detail = residual_detail(key, p0, a.reference, left, a.other, right)
        head = explained_update(key, p0, a.reference, left, a.other, right)
        detail["reproduces_explained_update"] = bool(
            head["passed"] == detail["pr_head_passed"]
            and abs(head["max_residual_ulps"] - detail["pr_head_max_ulps"]) < 1e-9
        )
        recorded = comparison.get("explained_updates", {}).get(key)
        if recorded is not None:
            detail["matches_step6_record"] = bool(
                recorded["passed"] == head["passed"]
                and abs(recorded["max_residual_ulps"] - head["max_residual_ulps"]) < 1e-9
            )
        updates[key] = detail
    result = dict(
        reference=left.get("framework", "hf") + f"-tp{left.get('tp', 1)}",
        other=right.get("framework", "hf") + f"-tp{right.get('tp', 1)}",
        role=right["role"],
        comparison_status=comparison.get("status"),
        updates=updates,
        scalars=scalar_rows(a.reference, left, a.other, right),
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    for key, d in updates.items():
        if "pr_head_max_ulps" in d:
            print(
                f"{key}: PR-head {d['pr_head_max_ulps']:.2f} ulps "
                f"({d['elements_over_2_ulps']} elements > 2); step term K=4 max ratio "
                f"{d['step_term_k4_max_ratio']:.2f}; reproduces {d['reproduces_explained_update']}"
            )
        else:
            print(f"{key}: {d['rule']}")
    for key, d in result["scalars"].items():
        print(
            f"{key}: diff {d['diff']:+.3e} = {d['diff_fp32_ulps']:+.2f} "
            f"FP32 ulps of {d['left']:.6g}"
        )


if __name__ == "__main__":
    main()
