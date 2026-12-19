"""Copy the results that may be published, redacted: ``python collect.py <OUT> <DEST>``.

Run it where the stages ran, with the same environment variables. It replaces the known local
paths by placeholders, then refuses a file that still holds a private value or an unknown path.
Nothing derived from the weights is copied except the sampler states of the small random fixture.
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
    "strict/*.json",
    "strict/*.safetensors",
    "dual/*/*.json",
    "dual/*/*.safetensors",
    "policy/*.json",
    "tiers/bounds.json",
    "tiers/tiers-report.json",
    "fp8/*.json",
    "gate/*/selfcheck.json",
    "gate/*/*/report.json",
]
SKIP = {"heldout-seed.txt"}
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
MASKS = [
    (re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}"), "<GPU-UUID>"),
    (
        re.compile(r"(?<![0-9A-Fa-f:])[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]"),
        "<PCI>",
    ),
    (re.compile(r"(?<![\d.])(?:10|172|192)\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])"), "<IP>"),
    (re.compile(r"/tmp/h3j\.\w+"), "<TMP>"),
    (re.compile(r"(?<![\w.>/-])/[^\s'\":,]*?/(?:site|dist)-packages"), "<ENV>/site-packages"),
]
# An absolute path that no placeholder covered; system locations are the same everywhere.
PATH = re.compile(
    r"(?<![\w.>/<:-])/(?!usr/|lib|bin/|opt/|proc/|dev/|etc/|sys/)[A-Za-z][\w.-]*/[\w.-]+"
)


def private_values() -> list[str]:
    host = socket.gethostname()
    values = [host, host.split(".")[0], os.path.expanduser("~")]
    for key in ("USER", "LOGNAME", "SLURM_JOB_USER", "SLURM_JOB_ID", "SLURM_JOB_ACCOUNT"):
        values.append(os.environ.get(key, ""))
    for key in ("SLURM_NODELIST", "SLURMD_NODENAME", "SLURM_JOB_PARTITION"):
        values.append(os.environ.get(key, ""))
    return [v for v in values if len(v) >= 4]


def main() -> int:
    out, dest = Path(sys.argv[1]), Path(sys.argv[2])
    named = [(os.environ.get(n, ""), f"<{n}>") for n in NAMES]
    named += [
        (sys.prefix, "<ENV>"),
        (sys.base_prefix, "<ENV>"),
        (os.path.expanduser("~"), "<HOME>"),
    ]
    pairs = {(p, tag) for raw, tag in named if raw for p in (raw, os.path.realpath(raw))}
    replace = sorted(pairs, key=lambda pair: -len(pair[0]))
    private, refused, copied = private_values(), [], 0
    for path in sorted({p for pattern in KEEP for p in out.glob(pattern)}):
        target = dest / path.relative_to(out)
        if path.name in SKIP:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".safetensors":
            shutil.copyfile(path, target)
            copied += 1
            continue
        text = path.read_text(errors="replace")
        for old, new in replace:
            text = text.replace(old, new)
        for pattern, new in MASKS:
            text = pattern.sub(new, text)
        # Counts only: printing the value would leak it into the caller's log.
        left = sum(v in text for v in private) + len(PATH.findall(text))
        if left:
            refused.append(f"{path.relative_to(out)}: {left}")
            continue
        target.write_text(text)
        copied += 1
    print(f"copied {copied} files")
    for line in refused:
        print("REFUSED, private values or unknown paths left in", line)
    return 3 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
