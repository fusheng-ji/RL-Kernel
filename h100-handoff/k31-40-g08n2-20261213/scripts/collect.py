# SPDX-License-Identifier: Apache-2.0
"""Copy one 2-node H100 run of item 40 into the results branch layout, redacted.

    python3 collect.py <run dir> <results dir>/results/k31-40-g08n2/<TAG> \
        [--extra-secret STR ...]

Copies the gate verdicts, recompute reports, the last readback line per rank, the probe
outputs (gzip), env / identity / gpu (per node) / pids / pytest / summary, the tails of each
node's stage log and of any server log (either node) that holds an error. The handoff
checkout becomes <W> and the work directory <WORK>; every other absolute path outside the
image's system prefixes (/usr, /opt, /root, /sgl-workspace, ...) becomes <path>, whatever
file system it is on. The user name, host names, PCI ids and GPU UUIDs are replaced, and
every IPv4 address but 127.0.0.1 / 0.0.0.0 becomes <ip>: plain, URL-encoded
(``%3A%2F%2F<ip>%3A``) or inside an ANSI color code (Ray's ``\x1b[1m<ip>\x1b[22m``). A final
scan refuses (exit 1) if any address or foreign path is left, also right after a
placeholder. Plain Python, no torch.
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
# Paths the image itself owns stay; every other absolute path is rewritten whole, on any
# file system (a site root such as /fsx or /cm is not in any fixed list).
SYSTEM = (
    "/usr/",
    "/opt/",
    "/root/",
    "/sgl-workspace/",
    "/lib",
    "/bin/",
    "/sbin/",
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
)
ANSI = r"(?<=\[\dm)|(?<=\[\d\dm)"  # right after an ANSI color code such as ``\x1b[1m``
ABS_ANY = re.compile(rf"(?:{ANSI}|(?<![\w.<>/-]))/(?:[\w.+@%~-]+/)*[\w.+@%~-]+/?")


# the scan also looks right after a placeholder or a redacted word (``<redacted>/work/...``),
# once the <W>/... and <WORK>/... paths this script writes on purpose are taken out
SCAN_PATH = re.compile(rf"(?:{ANSI}|(?<![\w./-]))/(?:[\w.+@%~-]+/)*[\w.+@%~-]+")
OURS = re.compile(r"<(?:W|WORK)>(?:/[\w.+@%~-]+)*/?")


def _foreign(m: re.Match) -> bool:
    """A path to rewrite: not the image's own, nor a one-segment HTTP endpoint (POST /generate)."""
    path = m.group(0)
    if path == "/" or path.startswith(SYSTEM) or path in ("/root", "/usr", "/opt"):
        return False
    http = m.string[max(0, m.start() - 7) : m.start()].endswith(("POST ", "GET ", "PUT "))
    return not (http and path.count("/") == 1)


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


def redact(text: str, words: list[str], roots: list[tuple[str, str]]) -> str:
    for prefix, name in roots:
        text = re.sub(re.escape(prefix) + r"(?=[/\"'\s,;:)\]]|$)", name, text)
    # whole paths before single words: a name replaced first would cut a path in two
    text = ABS_ANY.sub(lambda m: "<path>" if _foreign(m) else m.group(0), text)
    for w in words:
        text = text.replace(w, "<redacted>")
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
    w = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
    work = os.path.dirname(os.path.dirname(os.path.abspath(a.run)))
    pairs = {(w, "<W>"), (work, "<WORK>")}
    pairs |= {(os.path.realpath(p), n) for p, n in pairs}
    roots = sorted((x for x in pairs if len(x[0]) > 1), key=lambda x: len(x[0]), reverse=True)
    if os.path.exists(a.dst):
        print(f"refusing to overwrite {a.dst}")
        return 2
    os.makedirs(a.dst)

    def put(name: str, text: str, gz: bool = False) -> None:
        path = os.path.join(a.dst, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = redact(text, words, roots).encode()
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
        "identity-node0.txt",
        "identity-node1.txt",
        "gpu-node0.txt",
        "gpu-node1.txt",
        "pids.txt",
        "summary.txt",
        "pytest.log",
    ):
        text = read(name)
        if text is not None:
            put(name, text)
    for node in (0, 1):
        stage = read(f"stage-node{node}.log")
        if stage is not None:
            put(f"stage-node{node}-tail.txt", "\n".join(stage.splitlines()[-200:]) + "\n")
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
            rest = OURS.sub("", text)
            hits += [m.group(0) for m in SCAN_PATH.finditer(rest) if _foreign(m)][:3]
            hits += PCI.findall(text)[:3] + UUID.findall(text)[:3]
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
