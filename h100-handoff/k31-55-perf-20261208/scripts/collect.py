# SPDX-License-Identifier: Apache-2.0
"""Copy one finished row 55 cell into the results tree, redacted, and re-probe it.

    python3 collect.py --run <WORK>/runs/k31-55-<cell>-<TAG> --w <W> --work <WORK> --res <RES>

Writes <res>/k31-55/<cell>-<TAG>/ with the cell folder (#995 layout), gates.json, summary.txt and
the preflight records. Redacts host names (and their DNS domain, also when it is only printed
after a host in a log), interface addresses, network-device names (NCCL/GLOO *_IFNAME, *_HCA
values and --ifname, as <IFACE>), every private IPv4 (as <ip>, also inside URL-encoded URLs),
the user, the job id, <W> and <WORK> paths, GPU UUIDs and PCI bus ids, then
re-creates the #995 probe on the redacted copy and verifies it. Exit 1 (and the copy is
removed) when anything sensitive is left; nothing is committed by this script.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PRIVATE_IP = re.compile(
    r"(?<![\d.])(?:10\.\d+|172\.(?:1[6-9]|2\d|3[01])|192\.168"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\.\d+\.\d+(?![\d.])"
)
ANY_IP = re.compile(r"(?<![\d.])\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?![\d.])")
UUID = re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F-]{27}")
PCI = re.compile(
    r"\b[0-9A-Fa-f]{8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d\b"
    r"|\b0000:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.\d\b"
)
IP_TAG = "<ip>"  # every private address, plain or inside a URL-encoded URL (%2F<ip>%3A)
KEEP_IPS = {"127.0.0.1", "0.0.0.0"}
# DNS suffix after a host label: two or more labels, the last one alphabetic (".ai.example.org")
DNS_SUFFIX = r"((?:\.[A-Za-z0-9][A-Za-z0-9-]*)*\.[A-Za-z][A-Za-z0-9-]*\.[A-Za-z]{2,})(?![\w-])"
# network-device settings (NCCL_SOCKET_IFNAME=ib0, "GLOO_SOCKET_IFNAME": "ib0", NCCL_IB_HCA=mlx5_0)
IFACE_KEY = re.compile(
    r"\b((?:NCCL|GLOO|UCX|NVSHMEM|TP|MC_TCP|SGLANG|MOONCAKE)[A-Z_]*"
    r"(?:IFNAME|HCA|NET_DEVICES|NETDEVICES|INTERFACE))\b"
    r"(['\"]?\s*[=:]\s*['\"]?)(\^?=?)([A-Za-z][\w.:,-]*)"
)
IFACE_TAG = "<IFACE>"
# a placeholder host still followed by a domain (residue check)
NODE_FQDN = re.compile(r"\bnode\d+\.[A-Za-z][\w-]*\.[A-Za-z]")


class Redactor:
    def __init__(self, secrets: list[str], ifaces: list[str] | None = None):
        self.ips: dict[str, str] = {}
        hosts, self.words = [], []
        for s in secrets:
            if ANY_IP.fullmatch(s):
                self.ip(s)
            elif s.isdigit():
                self.words.append((s, "JOB"))
            else:
                hosts.append(s)
        self.user = os.environ.get("SECRET_USER") or os.environ.get("USER") or ""
        hosts = [h for h in hosts if h != self.user]
        self.domains = sorted(
            {h.split(".", 1)[1] for h in hosts if "." in h}, key=len, reverse=True
        )
        short = sorted({h.split(".", 1)[0] for h in hosts if h}, key=len, reverse=True)
        self.short = short
        self.hosts = {h: f"node{i}" for i, h in enumerate(sorted(set(short)))}
        self.host_re = re.compile("|".join(re.escape(h) for h in short)) if short else None
        self.ifaces: set[str] = {i for i in (ifaces or []) if i}

    def learn(self, text: str) -> None:
        """Domains that follow a known host, and device names in NCCL/GLOO settings."""
        for h in self.short:
            for m in re.finditer(rf"(?<![\w-]){re.escape(h)}{DNS_SUFFIX}", text):
                self.domains.append(m.group(1)[1:])
        for m in IFACE_KEY.finditer(text):
            for v in m.group(4).split(","):
                v = v.split(":", 1)[0].lstrip("^=")
                if v and v != IFACE_TAG.strip("<>"):
                    self.ifaces.add(v)
        self.domains = sorted(set(self.domains), key=len, reverse=True)

    def ip(self, s: str) -> str:
        if s in KEEP_IPS:
            return s
        return self.ips.setdefault(s, IP_TAG)

    def _rest(self, s: str) -> str:
        s = IFACE_KEY.sub(lambda m: m.group(1) + m.group(2) + m.group(3) + IFACE_TAG, s)
        for i in sorted(self.ifaces, key=len, reverse=True):
            s = re.sub(rf"(?<![\w-]){re.escape(i)}(?![\w-])", IFACE_TAG, s)
        for d in self.domains:
            s = s.replace("." + d, "").replace(d, "<domain>")
        if self.host_re:
            s = self.host_re.sub(lambda m: self.hosts[m.group(0)], s)
        s = re.sub(rf"\b(node\d+){DNS_SUFFIX}", r"\1", s)
        for old, new in self.words:
            s = re.sub(rf"(?<![\d.]){re.escape(old)}(?!\d)", new, s)
        s = PRIVATE_IP.sub(lambda m: self.ip(m.group(0)), s)
        # public interface addresses from the secrets files (private ones are caught above)
        s = ANY_IP.sub(lambda m: self.ips.get(m.group(0), m.group(0)), s)
        s = UUID.sub("GPU-<uuid>", s)
        s = PCI.sub("<pci>", s)
        if self.user:
            s = re.sub(rf"(?<![A-Za-z0-9]){re.escape(self.user)}(?![A-Za-z0-9])", "user", s)
        return s


RES = ""
LINKS: set[tuple[str, str]] = set()


# top-level directories of the image that may show in logs; any other top-level directory that
# also exists on this host (a site file system such as /data or /scratch) is refused as residue
IMAGE_ROOTS = {"opt", "tmp", "sgl-workspace", "root", "__w", "proc", "bin", "usr", "lib", "lib64"}
IMAGE_ROOTS |= {"dev", "sys", "etc", "var", "run", "home"}  # home: user part checked separately
ABS_PATH = re.compile(r"(?<![\w.<>%:-])/([A-Za-z_][\w.-]*)/")


def work_links(work: str) -> set[tuple[str, str]]:
    """Targets of symlinks under <WORK> (two levels), mapped back to their <WORK> spelling."""
    pairs = set()
    for d in (work, *(os.path.join(work, x) for x in os.listdir(work))):
        if not os.path.isdir(d):
            continue
        for x in os.listdir(d):
            q = os.path.join(d, x)
            if os.path.islink(q):
                pairs.add((os.path.realpath(q), "<WORK>" + q[len(work.rstrip("/")) :]))
    return pairs


def redact_paths(red: Redactor, s: str, w: str, work: str) -> str:
    pairs = {
        (work.rstrip("/"), "<WORK>"),
        (os.path.realpath(work), "<WORK>"),
        (w.rstrip("/"), "<W>"),
        (os.path.realpath(w), "<W>"),
    }
    pairs |= LINKS
    pairs |= (
        {
            (RES, "<RES>"),
            (os.path.realpath(RES), "<RES>"),
            (os.path.dirname(sys.executable), "<python>"),
        }
        if RES
        else set()
    )
    for p, tag in sorted(
        pairs,
        key=lambda x: len(x[0]),
        reverse=True,
    ):
        s = s.replace(p, tag)
    s = re.sub(r"/home/[^/\s\"']+", "/home/user", s)
    return red._rest(s)


def residue(red: Redactor, blob: str, secrets: list[str], w: str, work: str) -> list[str]:
    bad = []
    for s in secrets:
        if len(s) >= 4 and re.search(rf"(?<![\d.A-Za-z]){re.escape(s)}(?![\dA-Za-z])", blob):
            bad.append(f"secret {s[:3]}...")
    for d in red.domains:
        if d in blob:
            bad.append("dns domain")
    if NODE_FQDN.search(blob):
        bad.append("dns domain after a host")
    for i in red.ifaces:
        if re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", blob):
            bad.append("interface name")
    for m in IFACE_KEY.finditer(blob):  # a redacted value is <IFACE>, which the pattern skips
        bad.append(f"interface setting {m.group(1)}")
    for p in (work, w, os.path.realpath(work), os.path.realpath(w), RES):
        if p.rstrip("/") in blob:
            bad.append("site path")
    if red.user and re.search(rf"(?<![A-Za-z0-9]){re.escape(red.user)}(?![A-Za-z0-9])", blob):
        bad.append("user name")
    for m in PRIVATE_IP.finditer(blob):  # no placeholder addresses either: all become <ip>
        bad.append(f"private ip {m.group(0)[:4]}...")
    if UUID.search(blob):
        bad.append("gpu uuid")
    if PCI.search(blob):
        bad.append("pci id")
    if re.search(r"/home/(?!user\b)", blob):
        bad.append("home path")
    for m in ABS_PATH.finditer(blob):
        top = m.group(1)
        if top not in IMAGE_ROOTS and os.path.isdir("/" + top):
            bad.append(f"site path /{top}/")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--w", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--res", type=Path, required=True)
    ap.add_argument(
        "--ifname",
        default=os.environ.get("IFNAME", ""),
        help="the IFNAME the cells ran with (comma-separated); values in NCCL/GLOO settings"
        " are also found in the logs",
    )
    a = ap.parse_args()
    global RES, LINKS
    RES = str(a.res).rstrip("/")
    LINKS = work_links(a.work)
    run = a.run
    secrets: list[str] = []
    for f in sorted(run.glob(".secrets-r*")):
        secrets += [x.strip() for x in f.read_text().splitlines() if x.strip()]
    secrets = sorted(set(secrets), key=len, reverse=True)
    red = Redactor(secrets, a.ifname.split(","))
    out = a.res / "k31-55" / run.name.removeprefix("k31-55-")
    if out.exists():
        print(f"{out} exists")
        return 2
    sources = [(run / "cell", "cell")]
    sources += [(run / n, n) for n in ("gates.json", "summary.txt", "commit.txt", "stage.log")]
    sources += [(p, p.name) for p in sorted(run.glob("preflight-r*.json"))]
    sources += [(p, p.name) for p in sorted(run.glob("stage-r*.log"))]
    sources += [(p, f"post/{p.name}") for p in sorted((run / "post").glob("*.log"))]
    sources += [(p, f"post/{p.name}") for p in sorted((run / "post").glob("*.rc"))]
    copies = []
    for src, rel in sources:
        if not src.exists():
            continue
        files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
        copies += [(src, rel, f) for f in files]
    # first pass: domains printed after a host and device names in NCCL/GLOO settings
    for _, _, f in copies:
        red.learn(f.read_bytes().decode("latin-1"))
    for src, rel, f in copies:
        sub = rel if src.is_file() else f"{rel}/{f.relative_to(src)}"
        if Path(sub).name.startswith("bundle-probe"):
            continue  # re-created below on the redacted bytes
        dst = out / redact_paths(red, sub, a.w, a.work)
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = f.read_bytes()
        try:
            dst.write_text(redact_paths(red, raw.decode(), a.w, a.work))
        except UnicodeDecodeError:
            dst.write_bytes(raw)  # charts: no text inside
    cell = out / "cell"
    rev = (run / "commit.txt").read_text().strip()
    arts = sorted(
        str(p.relative_to(cell))
        for p in cell.rglob("*")
        if p.is_file() and not p.name.startswith("bundle-")
    )
    tool = [
        sys.executable,
        os.path.join(a.w, "tools", "validation", "kimi_k31_evidence_bundle.py"),
        "--root",
        str(cell),
        "--manifest",
        str(cell / "bundle-probe.json"),
    ]
    art_args = [x for p in arts for x in ("--artifact", p)]
    probe = subprocess.run(
        tool + ["create-probe", "--revision", rev, *art_args], capture_output=True, text=True
    )
    verify = subprocess.run(tool + ["verify"], capture_output=True, text=True)
    (out / "post").mkdir(exist_ok=True)
    (out / "post" / "bundle-probe-redacted.log").write_text(
        redact_paths(red, probe.stdout + probe.stderr + verify.stdout + verify.stderr, a.w, a.work)
    )
    left = []
    for f in sorted(p for p in out.rglob("*") if p.is_file()):
        blob = f.read_bytes().decode("latin-1")
        left += [
            f"{f.relative_to(out)}: {b}"
            for b in residue(red, blob + "\n" + str(f.relative_to(out)), secrets, a.w, a.work)
        ]
    if left:
        shutil.rmtree(out)
        print(
            "REFUSED: sensitive residue left (copy removed):", *sorted(set(left))[:50], sep="\n  "
        )
        return 1
    ok = probe.returncode == 0 and verify.returncode == 0
    print(
        json.dumps(
            {
                "out": str(out.relative_to(a.res)),
                "files": len(arts),
                "probe_verified": ok,
                "hosts": len(red.hosts),
                "ips": len(red.ips),  # distinct addresses replaced by <ip>
            }
        )
    )
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
