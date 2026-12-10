# SPDX-License-Identifier: Apache-2.0
"""Copy one H100 run of item 40 into the results branch layout, redacted.

    python3 collect.py <run dir> <results dir>/results/k31-40-g08/<TAG> [--extra-secret STR ...]

Copies the gate verdicts, recompute reports, the last readback line per rank, the probe
outputs (gzip), env / identity / gpu / pytest / summary, and the tails of stage.log and of
any server log that holds an error. Absolute paths, the user name, host names, PCI ids and
GPU UUIDs are replaced, and every IPv4 address but 127.0.0.1 / 0.0.0.0 becomes <ip>: plain,
URL-encoded (``%3A%2F%2F<ip>%3A``) or inside an ANSI color code (Ray's
``\x1b[1m<ip>\x1b[22m``). A final scan refuses (exit 1) if anything is left. Plain Python,
no torch.
"""

from __future__ import annotations

import argparse
import getpass
import glob
import gzip
import json
import os
import re
import shutil
import socket
import sys

HEX = "[0-9A-Fa-f]"
# PCI bus ids with a 4- or 8-hex domain (NCCL logs use both)
PCI = re.compile(
    rf"(?<!{HEX[:-1]}:])(?:{HEX}{{8}}|{HEX}{{4}}):{HEX}{{2}}:{HEX}{{2}}\.[0-7](?!{HEX})"
)
UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
ROOTS = "home|data|scratch|work|gpfs|lustre|mnt|net|users|project|projects|tmp"
ABS = re.compile(rf"(?<![\w.])/(?:{ROOTS})/[^\s\"',;:)\]]*")
DOT = r"(?:\.|%2[eE]|\\u002[eE])"
# Left anchor: no digit or dot. A letter may touch an address: a URL-encoded ":" or "/"
# and an ANSI bold code (``\x1b[1m``) end in one.
IPV4 = re.compile(r"(?<![0-9.])(?:\d{1,3}" + DOT + r"){3}\d{1,3}(?!\d)(?!" + DOT + r"\d)")
LOCAL = {"127.0.0.1", "0.0.0.0"}


def secrets(run: str, extra: list[str]) -> list[str]:
    host = socket.gethostname()
    found = [
        os.path.realpath(run),
        run,
        os.path.expanduser("~"),
        getpass.getuser(),
        host,
        host.split(".")[0],
        *extra,
    ]
    return sorted({s for s in found if s and len(s) > 2}, key=len, reverse=True)


def redact(text: str, words: list[str]) -> str:
    for w in words:
        text = text.replace(w, "<redacted>")
    text = ABS.sub("<path>", text)
    text = PCI.sub("<pci>", text)
    text = IPV4.sub(lambda m: m.group(0) if m.group(0) in LOCAL else "<ip>", text)
    return UUID.sub("<gpu-uuid>", text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("dst")
    ap.add_argument("--extra-secret", action="append", default=[])
    a = ap.parse_args()
    words = secrets(a.run, a.extra_secret)
    if os.path.exists(a.dst):
        print(f"refusing to overwrite {a.dst}")
        return 2
    os.makedirs(a.dst)

    def put(name: str, text: str, gz: bool = False) -> None:
        path = os.path.join(a.dst, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = redact(text, words).encode()
        if gz:
            with gzip.GzipFile(path + ".gz", "wb", mtime=0) as f:
                f.write(data)
        else:
            with open(path, "wb") as f:
                f.write(data)

    def read(name: str) -> str | None:
        p = os.path.join(a.run, name)
        return open(p, errors="replace").read() if os.path.exists(p) else None

    for name in (
        "gates.json",
        "env.json",
        "recompute-strict.json",
        "recompute-noop_control.json",
        "identity.txt",
        "gpu.txt",
        "summary.txt",
        "pytest.log",
    ):
        text = read(name)
        if text is not None:
            put(name, text)
    stage = read("stage.log") or ""
    put("stage-tail.txt", "\n".join(stage.splitlines()[-200:]) + "\n")
    for p in sorted(glob.glob(os.path.join(a.run, "probe-*.json"))):
        put(os.path.basename(p), open(p).read(), gz=True)
    for d in sorted(glob.glob(os.path.join(a.run, "readback-*"))):
        for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            lines = [x for x in open(f) if x.strip()]
            if lines:
                put(
                    f"{os.path.basename(d)}/{os.path.basename(f)[:-6]}.last.json",
                    json.dumps(json.loads(lines[-1]), indent=1, sort_keys=True),
                )
    for p in sorted(glob.glob(os.path.join(a.run, "server-*.log"))):
        lines = open(p, errors="replace").read().splitlines()
        if any(k in x for x in lines for k in ("Traceback", "Error", "error:", "out of memory")):
            put(f"server-tails/{os.path.basename(p)}.tail.txt", "\n".join(lines[-120:]) + "\n")

    # residue scan over everything written (gzip included)
    bad = []
    for root, _, files in os.walk(a.dst):
        for fn in files:
            p = os.path.join(root, fn)
            raw = gzip.open(p).read() if fn.endswith(".gz") else open(p, "rb").read()
            text = raw.decode(errors="replace")
            hits = [w for w in words if w in text]
            hits += ABS.findall(text)[:3] + PCI.findall(text)[:3] + UUID.findall(text)[:3]
            hits += [m.group(0) for m in IPV4.finditer(text) if m.group(0) not in LOCAL][:3]
            if hits:
                bad.append((os.path.relpath(p, a.dst), hits[:3]))
    if bad:
        for p, h in bad:
            print("RESIDUE", p, h)
        shutil.rmtree(a.dst)
        return 1
    print(f"collected {sum(len(f) for _, _, f in os.walk(a.dst))} files into {a.dst}; scan clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
