"""Fetch the two small public index files the row 29 gate compares its target set with.

    python fetch.py [--verify-only] <META_DIR>

From the public Hugging Face repo ``GensPI/Vidu-S3`` at a pinned revision: ``config.json`` and
``model.safetensors.index.json`` of the Avatar-Mini BF16 backbone (53 KB in all, no weights),
each checked against a pinned size and SHA-256 and written under
``<META_DIR>/avatar-mini/backbone/bf16/``. Exit 0 when both verify, 5 on a size / hash mismatch
(or a missing file with ``--verify-only``), 6 when the download fails.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "GensPI/Vidu-S3"
REVISION = "7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6"
FILES = {
    "avatar-mini/backbone/bf16/config.json": (
        344,
        "06b97b30f1e9714c3ec54487136ffa53e1e5c8ad24ec17492184e12ac4f0e9ff",
    ),
    "avatar-mini/backbone/bf16/model.safetensors.index.json": (
        53062,
        "1e09ac2c966dea23ae4b9041dc9d1923445e3dd46c395f4757c6f5c60b412177",
    ),
}


def ok(path: Path, size: int, sha: str) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == size
        and hashlib.sha256(path.read_bytes()).hexdigest() == sha
    )


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--verify-only"]
    verify_only = "--verify-only" in sys.argv[1:]
    if len(args) != 1:
        print(__doc__)
        return 2
    root = Path(args[0])
    rc = 0
    for rel, (size, sha) in FILES.items():
        p = root / rel
        if ok(p, size, sha):
            print(f"ok      {rel}")
            continue
        if verify_only:
            print(f"MISSING-OR-WRONG {rel}")
            rc = 5
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{rel}"
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
        except Exception as exc:  # noqa: BLE001
            print(f"download failed {rel}: {type(exc).__name__}")
            return 6
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        if not ok(p, size, sha):
            print(f"HASH MISMATCH {rel}")
            rc = 5
        else:
            print(f"fetched {rel}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
