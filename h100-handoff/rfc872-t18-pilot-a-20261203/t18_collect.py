"""Copy the t18 results into a redacted directory for the results branch.

The same rules as task 17's t17_collect.py (output roots, trees, bundle, model and home paths, user
name and UID, host names to node-a/node-b, IPv4, Ray session directories), plus the t18 output root
and tree, GPU and other UUIDs (the 2026-12-08 run's logs carried four GPU UUIDs that only the
coordinator's second pass caught), and the files pilot a adds per run (consistency and matching
checks, the projection). The
task 17 runs B1 was compared with are not copied (task 17 returns them); the pilot-a report carries
their numbers. Checkpoints, rollout dumps and name_resolve are never copied.

usage: python3 t18_collect.py --out DIR --hosts HOST_A,HOST_B --job JOB_ID
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rfc872-t17-baseline-20261201"))
import t17_collect as C  # noqa: E402

C.RUN_FILES = C.RUN_FILES + (
    "consistency.json", "consistency-early.json", "matching-preflight.json", "matching.json",
    "code_fingerprint.json", "projection.txt", "logs/consistency-early.log",
)  # fmt: skip

_HEX_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
# GPU and MIG device UUIDs (nvidia-smi, NVML, NCCL and vLLM logs), then any other dashed UUID.
UUID_RULES = [
    (re.compile(rf"\b(GPU|MIG)-{_HEX_UUID}\b"), r"\1-<UUID>"),
    (re.compile(rf"\b{_HEX_UUID}\b"), "<UUID>"),
]
# Private IPv4 (10/8, 172.16/12, 192.168/16): plain, inside ANSI colour codes (Ray prints
# "\x1b[1m10.0.0.2\x1b[22m", which defeats \b) and URL-encoded (10%2E0%2E0%2E2). No digit or dot may
# precede or follow, and none may follow "==" (pip pins such as nvidia-curand-cu12==10.4.0.35).
_OCTET = r"(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])"
_DOT = r"(?:\.|%2[eE])"
_PRIVATE = (
    rf"(?:10(?:{_DOT}{_OCTET}){{3}}|172{_DOT}(?:1[6-9]|2[0-9]|3[01])(?:{_DOT}{_OCTET}){{2}}"
    rf"|192{_DOT}168(?:{_DOT}{_OCTET}){{2}})"
)
IP_RULE = (
    re.compile(rf"(?<![0-9.])(?<!==){_PRIVATE}(?![0-9]|\.[0-9])"),
    "<ip>",
)


def replacements(hosts: list[str], job: str) -> list:
    pairs = []
    for var, label in (("T18_TREE", "<T18_TREE>"), ("T18_OUT", "<T18_OUT>")):
        value = os.environ.get(var)
        if value and len(value) > 1:
            pairs.append((value, label))
            real = os.path.realpath(value)
            if real != value:
                pairs.append((real, label))
    pairs.sort(key=lambda item: -len(item[0]))
    rules = [(re.compile(re.escape(value)), label) for value, label in pairs]
    rules += C.replacements(hosts, "")
    rules += UUID_RULES + [IP_RULE]
    if job:
        rules.append((re.compile(rf"\b{re.escape(job)}\b"), "<JOB_T18>"))
    # Catch-all: any other path under the shared filesystems the roots live on.
    for prefix in fs_prefixes():
        rules.append((re.compile(rf"{re.escape(prefix)}/[^\s\"',;:)]*"), "<FS>/..."))
    return rules


def fs_prefixes() -> list[str]:
    """First two components of every configured root (e.g. the shared filesystem's mount)."""

    out = set()
    for var in ("T18_OUT", "T18_TREE", "T17_OUT", "T17_TREE", "AREAL_BUNDLE", "T17_MODEL", "HOME"):
        value = os.environ.get(var)
        if not value:
            continue
        for path in {value, os.path.realpath(value)}:
            parts = Path(path).parts
            if len(parts) >= 3 and parts[1] not in ("tmp", "usr", "opt", "proc", "dev"):
                out.add("/" + "/".join(parts[1:3]))
    return sorted(out, key=len, reverse=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hosts", required=True, help="the job's two host names, node-a first")
    parser.add_argument("--job", default="", help="the allocation's job id")
    args = parser.parse_args()
    t18_out = Path(os.environ["T18_OUT"])
    hosts = [h for h in args.hosts.split(",") if h]
    rules = replacements(hosts, args.job)
    if args.out.exists():
        shutil.rmtree(args.out)
    for run in sorted((t18_out / "runs").iterdir()):
        if run.is_dir():
            C.collect_run(run, args.out / "runs" / run.name, rules)
    # Another seed: t18_b0.sh's B0 runs live under T18_OUT (T18_B0_OUT); collect them as b0/.
    b0_out = os.environ.get("T18_B0_OUT", "")
    if b0_out and str(Path(b0_out).resolve()).startswith(str(t18_out.resolve()) + os.sep):
        b0_root = Path(b0_out)
        for run in sorted((b0_root / "runs").iterdir()) if (b0_root / "runs").is_dir() else []:
            if run.is_dir():
                C.collect_run(run, args.out / "b0" / "runs" / run.name, rules)
        for rel in ("pins.json", "t17.log", "protocol-seeds.txt"):
            if (b0_root / rel).is_file():
                C.copy_text(b0_root / rel, args.out / "b0" / rel, rules)
    for rel in ("build/build-check.txt", "build/build.log", "pins.json", "pins-snapshot.json",
                "pins-vs-t17.txt", "t18.log", "protocol-seeds.txt"):  # fmt: skip
        if (t18_out / rel).is_file():
            C.copy_text(t18_out / rel, args.out / rel, rules)
    if (t18_out / "reports").is_dir():
        for path in sorted((t18_out / "reports").rglob("*")):
            if not path.is_file():
                continue
            dst = args.out / "reports" / path.relative_to(t18_out / "reports")
            if path.suffix == ".png":
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dst)
            else:
                C.copy_text(path, dst, rules)
    found = C.leaks(args.out, hosts, args.job)
    needles = [os.environ.get(v, "") for v in ("T18_OUT", "T18_TREE")] + fs_prefixes()
    for path in args.out.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            found += [
                f"{path.relative_to(args.out)}: {n[:4]}…"
                for n in needles
                if len(n) > 2 and n in text
            ]
            if path.suffix != ".png" and UUID_RULES[1][0].search(text):
                found.append(f"{path.relative_to(args.out)}: UUID")
            if path.suffix != ".png" and IP_RULE[0].search(text):
                found.append(f"{path.relative_to(args.out)}: private IP")
    for line in found:
        print(f"LEAK {line}")
    print("REDACTION OK" if not found else f"REDACTION FAILED ({len(found)})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
