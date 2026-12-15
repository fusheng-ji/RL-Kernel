"""Copy one rows 30 / 37 handoff run into the results tree, redacted.

    python collect.py <run dir> <results dir>/<stage>

Copies JSON, logs and text files (never dotfiles). Replaces the checkout, run, results, node-local
source / cache, Python env and home paths (as given and resolved) with placeholders, masks GPU
UUIDs, PCI ids, private IPv4 addresses and the ``host`` field, then refuses any file that still
holds a value from <run>/.private (host, user, job id, node, home). Exit 3 means refused: fix and
rerun, never copy
by hand. Real-weight results (real encoder, real y_proj) keep counts, tolerances and tables; their
digests are masked and never leave the H100 side. Set VS3_T5_ENCODER and VS3_WEIGHTS as for the run.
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
HEX = re.compile(r"\b[0-9a-f]{32,}\b")
MASK = "<real-weight-digest>"


def mask(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: mask(v) for k, v in node.items()}
    if isinstance(node, list):
        return [mask(v) for v in node]
    if isinstance(node, str):
        return HEX.sub(MASK, node)
    return node


def strip_real(node: Any) -> Any:
    """Real-weight results carry counts and tolerances only: every hex digest under a ``real*``
    section of a gate report, and every digest keyed ``real...``, becomes a mask."""
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k.startswith("real") or k == "projection_real":
            out[k] = mask(v)
        elif k == "digests" and isinstance(v, dict):
            out[k] = {dk: (mask(dv) if dk.startswith("real") else dv) for dk, dv in v.items()}
        else:
            out[k] = strip_real(v)
    return out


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
        (os.environ.get("VS3_T5_ENCODER", ""), "<ENCODER>"),
        (os.environ.get("VS3_WEIGHTS", ""), "<WEIGHTS>"),
        (sys.prefix, "<ENV>"),
        (sys.base_prefix, "<ENV>"),
        (os.path.expanduser("~"), "<HOME>"),
    ]
    paths = args.run / ".paths"  # node-local source / cache dirs written by stage.sh
    if paths.exists():
        named += [
            (line.strip(), "<SRC>") for line in paths.read_text().splitlines() if line.strip()
        ]
    # each path both as given and resolved (a symlinked checkout logs its real path)
    subs = sorted(
        {(p, tag) for raw, tag in named if raw for p in (raw, os.path.realpath(raw))},
        key=lambda s: -len(s[0]),
    )
    tmp = re.compile(r"/\S*?/vs3-(?:r30|r37)-[\w.-]+")
    site = re.compile(r"(?<![\w.>-])/\S*?/(site|dist)-packages/")
    host = re.compile(r"^(\s*host\s*:\s*)\S+\s*$", re.M)
    uuid = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}")
    sep = r"(?:\.|%2[Ee])"
    head = rf"(?:10{sep}\d{{1,3}}|172{sep}(?:1[6-9]|2\d|3[01])|192{sep}168)"
    ip = re.compile(rf"(?<![\d.]){head}{sep}\d{{1,3}}{sep}\d{{1,3}}(?!\d)")
    pci = re.compile(r"\b[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d\b")
    residue: list[str] = []
    for src in sorted(args.run.rglob("*")):
        if not src.is_file() or src.suffix not in KEEP or src.name == ".private":
            continue
        text = src.read_text(errors="replace")
        if src.suffix == ".json":
            text = json.dumps(strip_real(json.loads(text)), indent=2, sort_keys=True) + "\n"
        elif src.suffix == ".log":
            text = "".join(
                HEX.sub(MASK, line) if "real" in line else line
                for line in text.splitlines(keepends=True)
            )
        for old, new in subs:
            text = text.replace(old, new)
        text = tmp.sub("<SRC>", text)
        text = site.sub("<ENV>/site-packages/", text)
        text = host.sub(r"\1<HOST>", text)
        text = uuid.sub("<GPU-UUID>", text)
        text = pci.sub("<PCI>", text)
        text = ip.sub("<ip>", text)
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
