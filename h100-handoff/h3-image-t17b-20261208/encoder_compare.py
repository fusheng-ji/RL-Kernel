"""T17b: compare rollout captures bit for bit.

    python -I encoder_compare.py <out.json> --gate <a> <b> [<c> ...] [--info NAME=<x>:<y> ...]

Each argument is a rollout folder holding ``tensors.pt`` (and, from encoder_rollout.py,
``encoder.json``).
``--gate``: every folder must equal the first, tensor for tensor, and every encoder.json must be ok.
``--info``: pairs that are reported only (named NAME).
For each pair: the number of tensors, whether ``prompt_embeds`` are equal, and the first differing
names.
"""

import argparse
import json
import sys
from pathlib import Path

import torch


def _tensors(folder: Path) -> dict:
    def walk(d, prefix=""):
        if isinstance(d, dict):
            for k, v in d.items():
                yield from walk(v, f"{prefix}{k}/")
        elif isinstance(d, (list, tuple)):
            for i, v in enumerate(d):
                yield from walk(v, f"{prefix}{i}/")
        elif torch.is_tensor(d):
            yield prefix[:-1], d

    return dict(walk(torch.load(folder / "tensors.pt", map_location="cpu", weights_only=False)))


def _pair(a: Path, b: Path) -> dict:
    if not (a / "tensors.pt").is_file() or not (b / "tensors.pt").is_file():
        return {"missing": True, "equal": False}
    ta, tb = _tensors(a), _tensors(b)
    differ = sorted(
        k
        for k in set(ta) | set(tb)
        if k not in ta or k not in tb or ta[k].shape != tb[k].shape or not torch.equal(ta[k], tb[k])
    )
    embeds = [k for k in ta if k.endswith("prompt_embeds")]
    return {
        "tensors": len(ta),
        "equal": not differ,
        "prompt_embeds_equal": all(k not in differ for k in embeds),
        "differ_count": len(differ),
        "differ": differ[:12],
    }


def _encoder(folder: Path) -> dict:
    p = folder / "encoder.json"
    if not p.is_file():
        return {"missing": True, "ok": False}
    r = json.loads(p.read_text())
    return {k: r.get(k) for k in ("requested_text_encoder_cudnn_sdp", "readback_cudnn_sdp", "ok")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--gate", nargs="+", type=Path, default=[])
    ap.add_argument("--info", nargs="*", default=[])
    args = ap.parse_args()
    res: dict = {"gate": {}, "encoders": {}, "info": {}}

    def name(f: Path) -> str:
        return f"{f.parent.name}/{f.name}"

    for f in args.gate:
        res["encoders"][name(f)] = _encoder(f)
    for f in args.gate[1:]:
        res["gate"][f"{name(args.gate[0])} vs {name(f)}"] = _pair(args.gate[0], f)
    for item in args.info:
        label, pair = item.split("=", 1)
        a, b = pair.split(":", 1)
        res["info"][label] = _pair(Path(a), Path(b))
    res["ok"] = (
        bool(args.gate)
        and all(p["equal"] for p in res["gate"].values())
        and all(e.get("ok") for e in res["encoders"].values())
    )
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
