"""Fetch and verify the files the released Vidu S3 offline CLI reads (row 40), Mini first.

    python fetch.py [--verify-only] [--set mini|pro-avatar|pro-editing]... <MODEL_ROOT>

``reference/files.json`` (next to the scripts directory) pins every file by repo, commit,
path, size and SHA-256:

* ``GensPI/Vidu-S3`` at ``7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6``: the INT8 Mini backbones, the
  INT8 refiners, the light VAE decoder and the audio VAE (set ``mini``); the W4A8 Pro backbone of
  one task (sets ``pro-avatar`` / ``pro-editing``, optional).
* ``Wan-AI/Wan2.2-TI2V-5B`` (``Wan2.2_VAE.pth``), ``facebook/wav2vec2-base-960h`` and
  ``google/t5gemma-9b-9b-prefixlm-it`` at the commits in the file (set ``mini``).

``google/t5gemma-9b-9b-prefixlm-it`` is **gated** on Hugging Face: the account behind the token
must have accepted its licence. Export the token as ``HF_TOKEN`` (it is sent only to
huggingface.co, only for that repo, and never printed). Without it that repo is skipped
and the exit code is 7.

Files already present with the right size and SHA-256 are kept; ``--verify-only`` never
downloads. Layout under <MODEL_ROOT> = the ``--model-root`` layout the CLI expects (the
``dest`` field). Exit 0 all verified, 5 hash/size mismatch or missing (verify-only), 6 download
failed, 7 gated repo without a token or without access.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

GATED = {"google/t5gemma-9b-9b-prefixlm-it"}
MANIFEST = Path(__file__).resolve().parent.parent / "reference" / "files.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def download(entry: dict, dst: Path, token: str | None) -> None:
    url = f"https://huggingface.co/{entry['repo']}/resolve/{entry['revision']}/{entry['path']}"
    req = urllib.request.Request(url)
    if token and entry["repo"] in GATED:
        req.add_header("Authorization", f"Bearer {token}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, part.open("wb") as out:
        while block := resp.read(1 << 24):
            out.write(block)
    part.replace(dst)


def main() -> int:
    args = sys.argv[1:]
    verify_only = "--verify-only" in args
    sets: list[str] = []
    rest: list[str] = []
    it = iter(args)
    for a in it:
        if a == "--verify-only":
            continue
        if a == "--set":
            sets.append(next(it))
        else:
            rest.append(a)
    if len(rest) != 1:
        print(__doc__)
        return 2
    sets = sets or ["mini"]
    root = Path(rest[0])
    token = os.environ.get("HF_TOKEN") or None
    entries = [e for e in json.loads(MANIFEST.read_text()) if e["set"] in sets]
    bad = gated_skipped = 0
    for e in entries:
        path = root / e["dest"]
        ok = path.is_file() and path.stat().st_size == e["size"] and sha256(path) == e["sha256"]
        if not ok and not verify_only:
            if e["repo"] in GATED and not token:
                print(f"SKIP (gated, no HF_TOKEN) {e['dest']}", flush=True)
                gated_skipped += 1
                continue
            print(f"downloading {e['dest']} ({e['size'] / 1e9:.2f} GB)", flush=True)
            try:
                download(e, path, token)
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403) and e["repo"] in GATED:
                    print(
                        f"gated repo {e['repo']}: HTTP {exc.code}; the token's account has no access"  # noqa: E501
                    )
                    return 7
                print(f"download failed: {e['dest']}: HTTP {exc.code}")
                return 6
            except OSError as exc:
                print(f"download failed: {e['dest']}: {type(exc).__name__}")
                return 6
            ok = path.stat().st_size == e["size"] and sha256(path) == e["sha256"]
        print(f"{'ok ' if ok else 'BAD'} {e['dest']}", flush=True)
        bad += not ok
    if gated_skipped:
        print(f"{gated_skipped} gated file(s) skipped: set HF_TOKEN")
        return 7
    if bad:
        print(f"{bad} file(s) missing or mismatched")
        return 5
    total = sum(e["size"] for e in entries)
    print(f"all files verified ({len(entries)} files, {total / 1e9:.1f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
