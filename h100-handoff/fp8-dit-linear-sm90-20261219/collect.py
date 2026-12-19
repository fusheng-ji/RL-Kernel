"""Copy the results that may be published, redacted: ``python collect.py <OUT> <DEST>``.

Run it where the stages ran, with the same environment variables. It replaces the known local
paths and the host name by placeholders, then refuses a file that still holds a private value.
Nothing derived from the weights is copied: the trajectory artifacts stay behind, only the
reports and the logs leave.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import sys
from pathlib import Path

KEEP = [
    "summary.json",
    "rc/*.tsv",
    "*/*.log",
    "*/*.txt",
    "build/environment.json",
    "probe/*.json",
    "traj/*.json",
    "traj/*/report.json",
    "bench/*.json",
]
NAMES = (
    "RLK",
    "CKPT",
    "WEIGHTS",
    "PROVIDER",
    "OVERLAY",
    "DEEPGEMM",
    "CUDA_HOME",
    "LOCAL_TMP",
    "OUT",
)
HOME = str(Path.home())


def replacements() -> list[tuple[str, str]]:
    pairs = []
    for name in NAMES:  # both forms: a path reached through a symlink appears either way
        value = os.environ.get(name)
        if not value:
            continue
        pairs.append((value, f"<{name}>"))
        resolved = str(Path(value).resolve())
        if resolved != value:
            pairs.append((resolved, f"<{name}>"))
    pairs.sort(key=lambda pair: len(pair[0]), reverse=True)  # the longest path first
    pairs += [
        (socket.gethostname(), "<HOST>"),
        (str(Path(HOME).resolve()), "<HOME>"),
        (HOME, "<HOME>"),
        (os.environ.get("USER", "\0"), "<USER>"),
    ]
    return [(needle, mask) for needle, mask in pairs if needle and needle != "\0"]


def main() -> None:
    out, dest = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    dest.mkdir(parents=True, exist_ok=True)
    pairs = replacements()
    leaks: list[str] = []
    copied = 0
    for pattern in KEEP:
        for path in sorted(out.glob(pattern)):
            if not path.is_file():
                continue
            target = dest / path.relative_to(out)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                shutil.copy2(path, target)
                copied += 1
                continue
            for needle, mask in pairs:
                text = text.replace(needle, mask)
            target.write_text(text)
            copied += 1
            for hit in re.findall(r"/(?:home|data|mnt|scratch|lustre)/[\w./-]+", text):
                leaks.append(f"{target.relative_to(dest)}: {hit}")
    print(f"copied {copied} files to {dest}")
    if leaks:
        print(f"\n{len(leaks)} path(s) left in the copy; edit or delete them before sending:")
        for leak in sorted(set(leaks))[:40]:
            print(f"  {leak}")
        raise SystemExit(1)
    print("no local path left in the copy")


if __name__ == "__main__":
    main()
