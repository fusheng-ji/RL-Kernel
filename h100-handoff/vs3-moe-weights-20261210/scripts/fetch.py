"""Fetch the four Vidu S3 files the rows 18-20 real-weight cells read, and verify them.

    python fetch.py [--verify-only] <VS3_WEIGHTS>

Downloads, from the public Hugging Face repo GensPI/Vidu-S3 at a pinned revision,
only ``avatar-pro/backbone/bf16/{config.json, model.safetensors.index.json,
model-00001-of-00056.safetensors, model-00002-of-00056.safetensors}`` (12.7 GB).
Blocks 0-1 and the embeddings all live in shards 1-2. Files already present with the
right SHA-256 are kept; ``--verify-only`` never downloads. Exit 0 when all four
verify, 5 on a hash or size mismatch (or a missing file with ``--verify-only``),
6 when the download fails (no network, proxy, ...).

The weights stay under <VS3_WEIGHTS>, outside the checkout and outside the results.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

REPO = "GensPI/Vidu-S3"
REVISION = "7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6"
SUBDIR = "avatar-pro/backbone/bf16"
FILES = {
    "config.json": (448, "61eb6232fc53d578a0787b77df6532508fddbd06ca231ed0746197a77d640d6e"),
    "model.safetensors.index.json": (
        71361,
        "db92ba1dd5051e6fdf0c6e00db549c95e0c7de1cf8b389a52e9d1b6ab23d8274",
    ),
    "model-00001-of-00056.safetensors": (
        7274510816,
        "18b8d3fceb6994c53cac69b10b5264149f08436b51b45d0dcc642e09ba55498a",
    ),
    "model-00002-of-00056.safetensors": (
        5402369752,
        "614bc3b2f3c77480d9988c864f0ab5969a4d2d4574b11a066623f6467b63f9ea",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, dst: Path) -> None:
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{SUBDIR}/{name}"
    part = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, part.open("wb") as out:
        while block := resp.read(1 << 24):
            out.write(block)
    part.replace(dst)


def main() -> int:
    args = sys.argv[1:]
    verify_only = "--verify-only" in args
    args = [a for a in args if a != "--verify-only"]
    if len(args) != 1:
        print(__doc__)
        return 2
    root = Path(args[0]) / SUBDIR
    root.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, (size, digest) in FILES.items():
        dst = root / name
        if not dst.is_file() and verify_only:
            print(f"{name}: missing")
            return 5
        if not verify_only and not (
            dst.is_file() and dst.stat().st_size == size and sha256(dst) == digest
        ):
            try:
                download(name, dst)
            except OSError as exc:  # URLError is an OSError
                print(f"{name}: download failed: {type(exc).__name__}: {exc}")
                return 6
        got_size, got = dst.stat().st_size, sha256(dst)
        ok = got_size == size and got == digest
        bad += not ok
        print(f"{name} size={got_size} sha256={got} {'OK' if ok else 'MISMATCH'}")
    print(f"revision {REVISION}: {'all files verified' if not bad else f'{bad} file(s) failed'}")
    os.sync()
    return 5 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
