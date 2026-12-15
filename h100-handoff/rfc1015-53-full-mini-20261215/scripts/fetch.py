"""Fetch the Avatar-Mini BF16 backbone (public weights, 38 GB) and verify it against pinned hashes.

    python fetch.py [--verify-only] <WEIGHTS_DIR>

From the public Hugging Face repo ``GensPI/Vidu-S3`` at a pinned revision, the 8 files of
``avatar-mini/backbone/bf16/`` are written under ``<WEIGHTS_DIR>/``. No token is needed. Each file is
checked against its pinned size and SHA-256 (git blob id for the two small JSON files that carry no
SHA-256), a half-downloaded shard is resumed, and a wrong file is removed. Exit 0 when all 8 verify, 5 on a size / hash
mismatch (or a missing file with ``--verify-only``), 6 when a download fails.
Weights stay outside the checkout and are never copied into results.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "GensPI/Vidu-S3"
REVISION = "7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6"
PREFIX = "avatar-mini/backbone/bf16/"
# name: (size, sha256 or None, git blob sha1 or None)
FILES = {
    "config.json": (344, None, "56ecf42121d49ff0bf2b3486a0d3eda9d4e98204"),
    "export_manifest.json": (972, None, "935e091ac9b38fb401d957ae397cd841098f8599"),
    "model-00001-of-00005.safetensors": (
        7906068096,
        "cf1a161a07368d8fb79d329f74155397a72c4b6c827931a842b72a8550649558",
        None,
    ),
    "model-00002-of-00005.safetensors": (
        7903641728,
        "fc5a1880fdd545311fc1fbe155853d16d3943603685ed94cd67a1fece8215451",
        None,
    ),
    "model-00003-of-00005.safetensors": (
        7937163248,
        "e52f8484325075591bf8ddbc979e2e3b4a455f7eacf455f7d5211fd198c501f1",
        None,
    ),
    "model-00004-of-00005.safetensors": (
        7971831984,
        "bf5458a21aa7ac8c0f9984d1c5e5c7972e36328e9f7c9d7ff891341ab11491d7",
        None,
    ),
    "model-00005-of-00005.safetensors": (
        6697674680,
        "5fc146b2edc4567817e5041ef35815562d0def374ecacd7f62bf89795a531438",
        None,
    ),
    "model.safetensors.index.json": (53062, None, "91a59c87fb04fe2c0f4ed4a627860c745dc2bda6"),
}


def digest(path: Path, sha1_blob: bool) -> str:
    if sha1_blob:
        data = path.read_bytes()
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, size: int, sha: str | None, oid: str | None) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    return digest(path, sha is None) == (sha or oid)


def download(url: str, path: Path, size: int) -> None:
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        if have and r.status != 206:
            have = 0
        with open(part, "ab" if have else "wb") as f:
            while True:
                chunk = r.read(1 << 24)
                if not chunk:
                    break
                f.write(chunk)
    if part.stat().st_size != size:
        raise OSError("short download")
    part.replace(path)


def main() -> int:
    args = [a for a in sys.argv[1:] if a != "--verify-only"]
    verify_only = "--verify-only" in sys.argv[1:]
    if len(args) != 1:
        print(__doc__)
        return 2
    root = Path(args[0]) / PREFIX
    rc = 0
    for name, (size, sha, oid) in FILES.items():
        p = root / name
        if verify(p, size, sha, oid):
            print(f"ok      {name}")
            continue
        if verify_only:
            print(f"MISSING-OR-WRONG {name}")
            rc = 5
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{PREFIX}{name}"
        try:
            download(url, p, size)
        except Exception as exc:  # noqa: BLE001
            print(f"download failed {name}: {type(exc).__name__}")
            return 6
        if verify(p, size, sha, oid):
            print(f"fetched {name}")
        else:
            print(f"HASH MISMATCH {name}")
            p.unlink(missing_ok=True)
            rc = 5
    return rc


if __name__ == "__main__":
    sys.exit(main())
