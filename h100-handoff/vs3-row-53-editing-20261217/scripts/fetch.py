"""Fetch the Editing-Mini BF16 backbone (public weights, 24 GB) and verify it against pinned hashes.

    python fetch.py [--verify-only] <WEIGHTS_DIR>

From the public Hugging Face repo ``GensPI/Vidu-S3`` at a pinned revision, the 7 files of
``editing-mini/backbone/bf16/`` are written under ``<WEIGHTS_DIR>/``. No token is needed. Each file is
checked against its pinned size and SHA-256 (git blob id for the two small JSON files that carry no
SHA-256), a half-downloaded shard is resumed, and a wrong file is removed. Exit 0 when all 7 verify, 5 on a size / hash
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
PREFIX = "editing-mini/backbone/bf16/"
# name: (size, sha256 or None, git blob sha1 or None)
FILES = {
    "config.json": (220, None, "4052e8e9f9107d991ae25487317bd38657261f42"),
    "export_manifest.json": (386, None, "5f0f72a5069635a55cfed9a7715dce5e3a56da11"),
    "model-00001-of-00004.safetensors": (
        7943264192,
        "30aa4de8ad490f2b0619aa80bd42b4a3f0793546967ef925285814cf6ec135c1",
        None,
    ),
    "model-00002-of-00004.safetensors": (
        7993809392,
        "6bd3a290fddd921fbe6d2982d98dd5b0056327eac617f821c7db62c553f5cb3b",
        None,
    ),
    "model-00003-of-00004.safetensors": (
        7903630664,
        "120c386e59f481d7f1c7136f16d8f6eccf72668b4d115e5213476d9790f6b287",
        None,
    ),
    "model-00004-of-00004.safetensors": (
        1708233144,
        "514e9766b33bcf71bb79458e69a04b59053734277e389b9d78b74260a9bb016d",
        None,
    ),
    "model.safetensors.index.json": (34086, None, "662dfeb39042b6ff7d6c6930fcadd50cf4c6489e"),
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
