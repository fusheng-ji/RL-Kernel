"""Fetch the three Vidu S3 files the row 14 real-weight fixture reads, and verify them.

    python fetch.py [--verify-only] <VS3_WEIGHTS>

Downloads, from the public Hugging Face repo GensPI/Vidu-S3 at a pinned revision,
only ``avatar-mini/backbone/bf16/{config.json, model.safetensors.index.json,
model-00001-of-00005.safetensors}`` (7.9 GB). Layers 0-1, the patch embedding,
timestep MLP and final layer all live in shard 1. Files already present with the
right SHA-256 are kept; ``--verify-only`` never downloads. Exit 0 when all three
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
SUBDIR = "avatar-mini/backbone/bf16"
FILES = {
    "config.json": (344, "06b97b30f1e9714c3ec54487136ffa53e1e5c8ad24ec17492184e12ac4f0e9ff"),
    "model.safetensors.index.json": (
        53062,
        "1e09ac2c966dea23ae4b9041dc9d1923445e3dd46c395f4757c6f5c60b412177",
    ),
    "model-00001-of-00005.safetensors": (
        7906068096,
        "cf1a161a07368d8fb79d329f74155397a72c4b6c827931a842b72a8550649558",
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
