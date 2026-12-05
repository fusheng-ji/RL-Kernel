"""T14d: how far the text-encoder states move when the encoder runs off cuDNN SDPA.

    python cost.py <OUT> [<T14B_OUT>]

Reads ``prompt_embeds`` (BF16 [tokens, 5120]) from each T14d process (cuDNN SDPA off) and, when
T14b's output folder from the same node is given, from T14b's four processes (cuDNN SDPA on) and
T14b's Diffusers bundle for ``t2i_upscaled`` (the reference encoder). Writes ``cost.json``: per
pair, the number of differing elements, the largest and the mean absolute difference, and the
largest difference relative to the reference's largest magnitude.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

RUNS = ("observe-1", "observe-2", "strict-1", "strict-2")


def embeds(folder: Path, name: str) -> torch.Tensor | None:
    arm = "P-P" if name.startswith("observe") else "P-R"
    path = folder / "c" / name / "arms" / f"t2i_upscaled.{arm}.r0.start.safetensors"
    return load_file(str(path))["prompt_embeds"] if path.exists() else None


def diff(a: torch.Tensor, b: torch.Tensor, scale: float) -> dict:
    d = (a.double() - b.double()).abs()
    return {
        "differing": int((a.view(torch.int16) != b.view(torch.int16)).sum()),
        "elements": a.numel(),
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "max_rel_to_ref_max": float(d.max()) / scale,
    }


def main() -> int:
    out = Path(sys.argv[1])
    old = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
    new = {f"t14d {n}": embeds(out, n) for n in RUNS}
    res: dict = {"missing": [k for k, v in new.items() if v is None], "pairs": {}}
    ref = None
    if old is not None:
        bundle = old / "bundles" / "t2i_upscaled.safetensors"
        ref = load_file(str(bundle))["prompt_embeds"] if bundle.exists() else None
        for n in RUNS:
            new[f"t14b {n}"] = embeds(old, n)
        res["missing"] += [k for k, v in new.items() if v is None and k.startswith("t14b")]
        if ref is None:
            res["missing"].append("t14b bundles/t2i_upscaled.safetensors")
    scale = float(ref.double().abs().max()) if ref is not None else 1.0
    res["ref_max_abs"] = scale if ref is not None else None
    have = {k: v for k, v in new.items() if v is not None}
    first = have.get("t14d observe-1")
    if first is not None:
        for k, v in have.items():
            if k != "t14d observe-1":
                res["pairs"][f"t14d observe-1 vs {k}"] = diff(first, v, scale)
    if ref is not None:
        for k, v in have.items():
            res["pairs"][f"{k} vs reference (Diffusers bundle)"] = diff(v, ref, scale)
    (out / "cost.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
