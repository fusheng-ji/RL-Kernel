"""Copy one row 43 handoff run into the results tree, redacted.

    python collect.py <run dir> <results dir>/<stage>

Copies JSON, logs and text files; never ``.private`` and never anything under a ``private/``
directory (the gate keeps its reports and manifests, which hold hashes of decoded
frames and audio, there: they derive from the weights). Replaces the checkout, run, results,
native dir (weights, upstream code, env), Python env and home paths (as given and resolved)
with placeholders, masks host lines, GPU UUIDs, PCI ids and private IPs, then refuses any
file that still holds a value from <run>/.private (host, user, job id, node, home, native
dir) or an ``hf_...`` token (the token itself is read from ``HF_TOKEN`` at collect time) or
a JSON key named ``digest`` / ``file_sha256``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

KEEP = (".json", ".log", ".txt")
FORBIDDEN_KEYS = {"digest", "file_sha256"}
TOKEN = re.compile(r"hf_[A-Za-z0-9]{20,}")


def keys(node: Any):
    if isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from keys(v)
    elif isinstance(node, list):
        for v in node:
            yield from keys(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    private = [
        tok
        for line in (args.run / ".private").read_text().splitlines()
        for tok in line.split()
        if len(tok) >= 4
    ]
    if os.environ.get("HF_TOKEN"):
        private.append(os.environ["HF_TOKEN"])
    named = [
        (os.environ.get("RLK", ""), "<RLK>"),
        (str(args.run), "<RUN>"),
        (os.environ.get("OUT", ""), "<OUT>"),
        (os.environ.get("NATIVE_DIR", ""), "<NATIVE>"),
        (sys.prefix, "<ENV>"),
        (sys.base_prefix, "<ENV>"),
        (os.path.expanduser("~"), "<HOME>"),
        *((p, "<EXTRA>") for p in os.environ.get("COLLECT_EXTRA", "").split(":") if p),
    ]
    subs = sorted(
        {(p, tag) for raw, tag in named if raw for p in (raw, os.path.realpath(raw))},
        key=lambda s: -len(s[0]),
    )
    paths = args.run / ".paths"  # node-local source / cache dirs written by stage.sh
    if paths.exists():
        subs += [(line.strip(), "<SRC>") for line in paths.read_text().splitlines() if line.strip()]
        subs.sort(key=lambda s: -len(s[0]))
    pyhome = re.compile(
        r"/\S*?/cpython-[\w.+-]+"
    )  # uv-managed base interpreter, shown in tracebacks
    tmp = re.compile(r"/\S*?/vs3g-[\w.-]+")
    site = re.compile(r"(?<![\w.>-])/\S*?/(site|dist)-packages/")
    host = re.compile(r"^(\s*host\s*:\s*)\S+\s*$", re.M)
    uuid = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}")
    sep = r"(?:\.|%2[Ee])"
    head = rf"(?:10{sep}\d{{1,3}}|172{sep}(?:1[6-9]|2\d|3[01])|192{sep}168)"
    ip = re.compile(rf"(?<![\d.]){head}{sep}\d{{1,3}}{sep}\d{{1,3}}(?!\d)")
    pci = re.compile(r"\b[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d\b")
    residue: list[str] = []
    for src in sorted(args.run.rglob("*")):
        rel = src.relative_to(args.run)
        if (
            not src.is_file()
            or src.suffix not in KEEP
            or src.name == ".private"
            or "private" in rel.parts
        ):
            continue
        text = src.read_text(errors="replace")
        if src.suffix == ".json":
            try:
                bad = FORBIDDEN_KEYS & set(keys(json.loads(text)))
            except ValueError:
                bad = set()
            if bad:
                residue.append(f"{rel}: forbidden key(s) {sorted(bad)}")
                continue
        for old, new in subs:
            text = text.replace(old, new)
        text = tmp.sub("<SRC>", text)
        text = pyhome.sub("<PYTHON>", text)
        text = site.sub("<ENV>/site-packages/", text)
        text = host.sub(r"\1<HOST>", text)
        text = uuid.sub("<GPU-UUID>", text)
        text = pci.sub("<PCI>", text)
        text = ip.sub("<ip>", text)
        hits = [tok for tok in private if tok in text]
        if TOKEN.search(text):
            hits.append("hf_token_pattern")
        if hits:
            residue.append(f"{rel}: {len(hits)} private value(s)")
            continue
        dst = args.dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
    if residue:
        print("REFUSED (private residue, file not copied):", *residue, sep="\n  ")
        return 3
    print(f"collected into {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
