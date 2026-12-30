"""Copy the smoke's artefacts into a redacted directory for the results branch.

Replaced by placeholders: every configured path, any other absolute path outside the system
directories, home directories, the user name and UID, the two host names (node-a, node-b), IPv4
addresses, GPU and other UUIDs, Ray session names and the job id. The copy is then scanned again;
exit 1 if anything is left. Checkpoints, rollout dumps and name_resolve are never copied.

usage: python3 t19s_collect.py --out DIR --hosts HOST_A,HOST_B --job JOB_ID
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOTS = {
    "T19S_TREE": "<TREE>", "T19S_AREAL": "<AREAL>", "T19S_OUT": "<OUT>", "T17_DATA": "<DATA>",
    "T17_MODEL": "<MODEL>", "T17_AREAL_ROOT": "<PILOT_A_AREAL>", "AREAL_BUNDLE": "<BUNDLE>",
    "T17_BUNDLE_SCRIPTS": "<BUNDLE_SCRIPTS>", "HOME": "<HOME>",
}  # fmt: skip
TOP = ("t19s.log", "retime.json", "retime.md", "pins.json",
       "pins-snapshot.json", "pilot-a-areal.json",
       "build/build-check.txt", "build/fastpaths.txt", "build/gemm-cache.txt",
       "build/build.log", "prepare/prepare.log")  # fmt: skip
RUN = ("*.json", "*.txt", "driver.log", "snap/*.txt", "logs/check.log", "logs/probe-*",
       "launch/config.yaml", "launch/run.json", "launch/stats.jsonl", "launch/trainer.log",
       "launch/readback/*.json", "launch/fileroot/**/*.log")  # fmt: skip
TAIL_LINES = 3000
# Counts and versions in structured files must survive, so they skip the bare-number rules.
STRUCTURED = (".json", ".jsonl")

_HEX = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])"
_DOT = r"(?:\.|%2[eE])"
# Also inside ANSI colour codes and URL-encoded; not a pip pin such as ==10.4.0.35.
PRIVATE_IP = re.compile(
    rf"(?<![0-9.])(?<!==)(?:10(?:{_DOT}{_OCTET}){{3}}"
    rf"|172{_DOT}(?:1[6-9]|2[0-9]|3[01])(?:{_DOT}{_OCTET}){{2}}"
    rf"|192{_DOT}168(?:{_DOT}{_OCTET}){{2}})(?![0-9]|\.[0-9])"
)
ANY_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
UUID = re.compile(rf"\b{_HEX}\b")
# Any other absolute path of two or more parts outside the system directories: the environment may
# live on a file system that no configured path is on. A slash inside a relative path or a URL is no
# start; one after a compiler flag, an escaped newline, a colour code or `file://` is.
SYSTEM = "bin|dev|etc|lib|lib64|opt|proc|run|sbin|sys|tmp|usr|var"
ABSOLUTE = re.compile(
    r"(?:(?<![\w.>/~$}*-])|(?<=-[ILBF])|(?<=isystem)|(?<=\\[nrt])|(?<=\dm)|(?<=file://))"
    rf"(?P<fs>/(?!(?:{SYSTEM})/)[A-Za-z][\w.-]*/[\w.<>-]+)[^\s\"',;:)\\]*"
)


def file_systems() -> list[str]:
    """First two components of every configured path."""

    found = set()
    for name in ROOTS:
        value = os.environ.get(name)
        for path in {value, os.path.realpath(value)} if value else ():
            parts = Path(path).parts
            if len(parts) >= 3 and parts[1] not in ("tmp", "usr", "opt", "proc", "dev"):
                found.add("/" + "/".join(parts[1:3]))
    return sorted(found, key=len, reverse=True)


def rules(hosts: list[str], job: str) -> list[tuple[re.Pattern, str, bool]]:
    """(pattern, placeholder, also in structured files)"""

    paths = {}
    for name, label in ROOTS.items():
        value = os.environ.get(name)
        if value and len(value) > 1:
            paths[value] = paths[os.path.realpath(value)] = label
    out = [(re.compile(re.escape(path)), paths[path], True)
           for path in sorted(paths, key=len, reverse=True)]  # fmt: skip
    for index, host in enumerate(hosts):
        for name in (host, host.split(".")[0]):
            label = f"node-{'ab'[index]}" if index < 2 else "node-x"
            out.append((re.compile(re.escape(name)), label, True))
    out += [
        (re.compile(r"/home/[^/\s:;,=\"']+"), "<HOME>", True),
        (UUID, "<UUID>", True),
        (PRIVATE_IP, "<IP>", True),
        (ANY_IP, "<IP>", False),
        (re.compile(r"session_\d{4}-\d{2}-\d{2}_[\d_-]+"), "session_<ID>", True),
        (re.compile(rf"(?<![\d.]){os.getuid()}(?![\d.])"), "<UID>", False),
    ]
    if job:
        out.append((re.compile(rf"(?<!\d){re.escape(job)}(?!\d)"), "<JOB>", True))
    if os.environ.get("USER"):
        out.append((re.compile(re.escape(os.environ["USER"])), "<USER>", True))
    for prefix in file_systems():
        out.append((re.compile(rf"{re.escape(prefix)}/[^\s\"',;:)\\]*"), "<FS>/...", True))
    out.append((ABSOLUTE, "<FS>/...", True))
    return out


def copy(source: Path, out: Path, name: Path, active, seen: set[str]) -> None:
    """One file; its path is redacted too (AReaL's log directories carry the user name).

    ``seen`` collects the file systems ABSOLUTE found, so the scan can look for them everywhere.
    """

    text, rel = source.read_text(encoding="utf-8", errors="replace"), str(name)
    if source.suffix == ".log":
        text = "\n".join(text.splitlines()[-TAIL_LINES:]) + "\n"
    for pattern, label, always in active:
        if pattern is ABSOLUTE:
            seen.update(match["fs"] for match in pattern.finditer(text))
        if always or source.suffix not in STRUCTURED:
            text = pattern.sub(label, text)
        if always:
            rel = pattern.sub(label.strip("<>"), rel)
    target = out / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def leaks(root: Path, hosts: list[str], job: str, seen: set[str]) -> list[str]:
    needles = [os.environ.get(name, "") for name in (*ROOTS, "USER")] + file_systems()
    needles += [host.split(".")[0] for host in hosts]
    found = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        name = path.relative_to(root)
        text = f"{name}\n" + path.read_text(encoding="utf-8")
        found += [
            f"{name}: configured value" for needle in needles if len(needle) > 2 and needle in text
        ]
        found += [f"{name}: path on a file system seen elsewhere" for fs in seen if fs in text]
        for label, pattern in (
            ("absolute path", ABSOLUTE),
            ("UUID", UUID),
            ("private IP", PRIVATE_IP),
            ("home", re.compile("/home/")),
        ):
            if pattern.search(text):
                found.append(f"{name}: {label}")
        if job and re.search(rf"(?<!\d){re.escape(job)}(?!\d)", text):
            found.append(f"{name}: job id")
        if path.suffix not in STRUCTURED and ANY_IP.search(text):
            found.append(f"{name}: IPv4")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--hosts", required=True, help="the two host names, node-a first")
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists; choose a new directory")
    source = Path(os.environ["T19S_OUT"])
    hosts = [host for host in args.hosts.split(",") if host]
    active, seen = rules(hosts, args.job), set()
    for name in TOP:
        if (source / name).is_file():
            copy(source / name, args.out, Path(name), active, seen)
    for kind in ("runs", "not-green"):
        for run in sorted((source / kind).iterdir()) if (source / kind).is_dir() else []:
            for pattern in RUN:
                for path in sorted(run.glob(pattern)):
                    copy(path, args.out, path.relative_to(source), active, seen)
    found = leaks(args.out, hosts, args.job, seen)
    for line in found:
        print(f"LEAK {line}")
    print("REDACTION OK" if not found else f"REDACTION FAILED ({len(found)})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
