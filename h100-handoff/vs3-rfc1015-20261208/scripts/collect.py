"""Copy one handoff run into the results tree, redacted.

    python collect.py <run dir> <results dir>/<stage>

Copies JSON, logs and text files (never .private). Replaces the checkout, run,
results, Python env and home paths (as given and resolved) with placeholders,
masks torchrun's "host :" lines, then refuses any file that still holds a value
from <run>/.private (host, user, job id, node, home).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

KEEP = (".json", ".log", ".txt")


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
    named = [
        (os.environ.get("RLK", ""), "<RLK>"),
        (str(args.run), "<RUN>"),
        (os.environ.get("OUT", ""), "<OUT>"),
        (sys.prefix, "<ENV>"),
        (sys.base_prefix, "<ENV>"),
        (os.path.expanduser("~"), "<HOME>"),
    ]
    # each path both as given and resolved (a symlinked checkout logs its real path)
    subs = sorted(
        {(p, tag) for raw, tag in named if raw for p in (raw, os.path.realpath(raw))},
        key=lambda s: -len(s[0]),
    )
    # a path not already rewritten to a placeholder (no "<ENV><ENV>/site-packages")
    site = re.compile(r"(?<![\w.>-])/\S*?/(site|dist)-packages/")
    # torchrun's failure summary names the host on "host : <name>" lines
    host = re.compile(r"^(\s*host\s*:\s*)\S+\s*$", re.M)
    uuid = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}")
    pci = re.compile(r"\b[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d\b")
    residue: list[str] = []
    for src in sorted(args.run.rglob("*")):
        if not src.is_file() or src.suffix not in KEEP or src.name == ".private":
            continue
        text = src.read_text(errors="replace")
        for old, new in subs:
            text = text.replace(old, new)
        text = site.sub("<ENV>/site-packages/", text)
        text = host.sub(r"\1<HOST>", text)
        text = uuid.sub("<GPU-UUID>", text)
        text = pci.sub("<PCI>", text)
        hits = [tok for tok in private if tok in text]
        if hits:
            residue.append(f"{src.relative_to(args.run)}: {len(hits)} private value(s)")
            continue
        dst = args.dest / src.relative_to(args.run)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
    if residue:
        print("REFUSED (private residue, file not copied):", *residue, sep="\n  ")
        return 3
    print(f"collected into {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
