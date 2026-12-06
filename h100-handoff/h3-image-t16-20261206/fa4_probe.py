"""T16 probe: FA4 loads in this venv, leaves PyTorch's SDPA backends alone, and gives fixed bytes.

    python fa4_probe.py run <out.json>                  # one GPU, from a built tree (PYTHONPATH)
    python -I fa4_probe.py compare <out.json> <a.json> <b.json> ...   # stdlib only

run      resolves the stack's FA4 core (fa4_attention.core) and records what it runs, PyTorch's
         SDPA backends before and after, and sha256 of out / dQ / dK / dV of the H3 attention at
         276, 4,409, 8,473 and 18,867 rows (56 heads x 128, BF16), each computed twice. Inputs are
         drawn on the CPU from a fixed seed, so every venv and every GPU sees the same bytes.
compare  writes whether every file loaded FA4, left the SDPA backends as they were, repeated its
         own bytes, and whether the files agree with each other. Exit 1 unless all four hold.
"""

import hashlib
import json
import sys
from pathlib import Path

SIZES = (276, 4409, 8473, 18867)
HEADS, HEAD_DIM = 56, 128


def run(out: Path) -> int:
    import importlib.metadata

    import torch

    from rl_engine.backends.cuda.model_specific.minimax_h3 import fa4_attention as fa4

    def sha(t) -> str:
        raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()[:16]

    def version(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "absent"

    res: dict = {
        "torch": torch.__version__,
        "capability": list(torch.cuda.get_device_capability()),
        "packages": {
            n: version(n) for n in ("triton", "vllm", "flash-attn", "nvidia-cutlass-dsl", "sglang")
        },
        "sdpa_backends_before": fa4.sdpa_backends(),
    }
    try:
        res["readback"] = fa4.readback()
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
        res["sdpa_backends_after"] = fa4.sdpa_backends()
        out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
        print(res["error"])
        return 1
    res["sdpa_backends_after"] = fa4.sdpa_backends()
    res["sizes"] = {}
    for rows in SIZES:
        g = torch.Generator().manual_seed(rows)
        q, k, v, upstream = (
            torch.randn(1, rows, HEADS, HEAD_DIM, generator=g).to(torch.bfloat16) for _ in range(4)
        )
        passes = []
        for _ in range(2):
            a, b, c = (x.cuda().requires_grad_(True) for x in (q, k, v))
            y = fa4.attention(a, b, c)
            y.backward(upstream.cuda())
            passes.append({"out": sha(y), "dq": sha(a.grad), "dk": sha(b.grad), "dv": sha(c.grad)})
            del a, b, c, y
        res["sizes"][str(rows)] = {**passes[0], "repeat_equal": passes[0] == passes[1]}
        print(rows, res["sizes"][str(rows)], flush=True)
        torch.cuda.empty_cache()
    res["sdpa_backends_after_calls"] = fa4.sdpa_backends()
    out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


def compare(out: Path, files: list[Path]) -> int:
    runs = {p.stem: json.loads(p.read_text()) for p in files if p.exists()}
    missing = [p.name for p in files if not p.exists()]
    loaded = not missing and all("error" not in r for r in runs.values())
    sdpa = all(
        r["sdpa_backends_before"]
        == r["sdpa_backends_after"]
        == r.get("sdpa_backends_after_calls", r["sdpa_backends_after"])
        for r in runs.values()
    )
    repeats = loaded and all(s["repeat_equal"] for r in runs.values() for s in r["sizes"].values())
    names = sorted(runs)
    differ = {}
    if loaded:
        for rows in map(str, SIZES):
            for field in ("out", "dq", "dk", "dv"):
                seen = {n: runs[n]["sizes"][rows][field] for n in names}
                if len(set(seen.values())) > 1:
                    differ[f"{rows}/{field}"] = seen
    summary = {
        "missing": missing,
        "fa4_loaded_everywhere": loaded,
        "sdpa_backends_unchanged": sdpa,
        "repeats_equal": repeats,
        "equal_across_files": loaded and not differ,
        "differ": differ,
        "readback": {n: runs[n].get("readback", runs[n].get("error")) for n in names},
        "builds": {n: {"torch": runs[n]["torch"], **runs[n]["packages"]} for n in names},
        "capability": {n: runs[n]["capability"] for n in names},
    }
    out.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: summary[k] for k in list(summary)[:6]}, sort_keys=True))
    return 0 if loaded and sdpa and repeats and not differ else 1


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "run":
        return run(Path(sys.argv[2]))
    if len(sys.argv) >= 4 and sys.argv[1] == "compare":
        return compare(Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
