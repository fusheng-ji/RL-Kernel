"""SHA-256 of every per-layer cell output, for a cross-node bitwise check (item 38 S1b).

Usage: PYTHONPATH=<RLK> python cell_digests.py <OUT>/S1/layers > digests.txt

One line per saved tensor: ``<impl>/<layer>/<cell>/<file>:<key> <sha256>``. ``boundaries`` hashes
every boundary record (layer, op, placement, fingerprint bytes) in order. ``seconds`` is skipped.
Two runs are bitwise equal when their files are identical (``cmp``).
"""

import hashlib
import sys
from pathlib import Path

import torch


def _tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def main() -> None:
    root = Path(sys.argv[1]) / "layer_cells"
    files = sorted(root.rglob("*.pt"))
    if not files:
        raise SystemExit(f"no cell outputs under {root.name}/")
    for f in files:
        rel = f.relative_to(root).as_posix()
        d = torch.load(f, map_location="cpu", weights_only=False)
        for key in ("h_out", "blocks_out", "selected_logp", "lse"):
            v = d.get(key)
            print(f"{rel}:{key} {'none' if v is None else _tensor_sha(v)}")
        h = hashlib.sha256()
        for r in d["boundaries"]:
            h.update(f"{r.layer}|{r.op}|{r.placement}|".encode())
            h.update(r.fingerprints.contiguous().view(torch.uint8).numpy().tobytes())
        print(f"{rel}:boundaries {h.hexdigest()}")
    print(f"# files {len(files)}", file=sys.stderr)


if __name__ == "__main__":
    main()
