"""Copy one handoff run into the results tree, redacted.

    python collect.py <run dir> <results dir>/<stage>

Copies JSON, logs and text files (never .private). Replaces the checkout, run,
results, weights, Python env and home paths (as given and resolved) with
placeholders, then refuses any file that still holds a value from <run>/.private
(host, user, job id, node, home, weights dir).

Real-weight results carry counts and pass/fail only: in ``row14.json`` every run of
the real-weight fixture loses its ``final_latent`` digest, and any hex digest left
under a real-weight run or failure becomes ``<real-weight-digest>``; in the logs any
hex digest on a line naming the real-weight fixture is replaced the same way.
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
REAL = "real"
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


def strip_real(doc: dict[str, Any]) -> dict[str, Any]:
    runs = []
    for run in doc.get("runs", []):
        if REAL in str(run.get("fixture", "")):
            run = mask({k: v for k, v in run.items() if k != "final_latent"})
        runs.append(run)
    if "runs" in doc:
        doc["runs"] = runs
    summary = doc.get("summary")
    if isinstance(summary, dict) and isinstance(summary.get("first_failures"), list):
        summary["first_failures"] = [
            mask(f) if REAL in json.dumps(f) else f for f in summary["first_failures"]
        ]
    return doc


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
        (os.environ.get("VS3_WEIGHTS", ""), "<WEIGHTS>"),
        (sys.prefix, "<ENV>"),
        (sys.base_prefix, "<ENV>"),
        (os.path.expanduser("~"), "<HOME>"),
    ]
    # each path both as given and resolved (a symlinked checkout logs its real path)
    subs = sorted(
        {(p, tag) for raw, tag in named if raw for p in (raw, os.path.realpath(raw))},
        key=lambda s: -len(s[0]),
    )
    site = re.compile(r"/\S*?/(site|dist)-packages/")
    uuid = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}")
    pci = re.compile(r"\b[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d\b")
    residue: list[str] = []
    for src in sorted(args.run.rglob("*")):
        if not src.is_file() or src.suffix not in KEEP or src.name == ".private":
            continue
        text = src.read_text(errors="replace")
        if src.name == "row14.json":
            text = json.dumps(strip_real(json.loads(text)), indent=2, sort_keys=True) + "\n"
        elif src.suffix == ".log":
            text = "".join(
                HEX.sub(MASK, line) if REAL in line else line
                for line in text.splitlines(keepends=True)
            )
        for old, new in subs:
            text = text.replace(old, new)
        text = site.sub("<ENV>/site-packages/", text)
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
