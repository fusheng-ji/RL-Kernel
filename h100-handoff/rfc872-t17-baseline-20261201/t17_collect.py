"""Copy the t17 results into a redacted directory for the results branch.

Copies the run artefacts the report is built from (stats, evaluations, run records, checks, configs,
revisions, snapshots, log tails) and the reports, replacing every site-specific value by a
placeholder, then scans the copy for leftovers. Exit 1 if anything is left; fix and rerun.

Replaced: the t17 output root, tree, bundle, bundle scripts and model paths; $HOME and any
/home/<name>; the user name and UID; the job's host names (-> node-a, node-b, from --hosts); IPv4
addresses; Ray session directories. Checkpoints, rollout dumps and name_resolve are never copied.

usage: python3 t17_collect.py --out DIR --hosts HOST_A,HOST_B --job JOB_ID
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

TAIL_LINES = 3000
RUN_FILES = (
    "run_spec.json", "arm.json", "revisions.json", "run_record.json", "check.json", "probe.json",
    "run-args.txt", "driver-exit.txt", "driver-status.txt", "driver-import.txt", "fusion-early.txt",
    "job-cpus-tres.txt", "step-head.txt", "step-worker.txt", "step-driver.txt", "STOP.txt",
    "cancelled-steps.txt", "launch/run.json", "launch/config.yaml", "launch/stats.jsonl",
)  # fmt: skip
# Structured data (stats, records, revisions, evaluations): only the path, user, host and job rules,
# so numbers and 4-part version strings are never rewritten by the IPv4/UID patterns.
STRUCTURED = (".json", ".jsonl")
NUMERIC_LABELS = ("<IP>", "<UID>")
FUSION_LINE = re.compile(r"native RoPE|apply_rope_fusion|strict training route installed")


def replacements(hosts: list[str], job: str) -> list[tuple[re.Pattern, str]]:
    env = os.environ
    pairs: list[tuple[str, str]] = []
    for var, label in (
        ("T17_TREE", "<T17_TREE>"), ("T17_DATA", "<T17_DATA>"), ("T17_OUT", "<T17_OUT>"),
        ("T17_MODEL", "<MODEL>"), ("T17_AREAL_ROOT", "<AREAL_ROOT>"),
        ("T17_BUNDLE_SCRIPTS", "<BUNDLE_SCRIPTS>"), ("AREAL_BUNDLE", "<BUNDLE>"),
        ("HOME", "<HOME>"),
    ):  # fmt: skip
        value = env.get(var)
        if value and len(value) > 1:
            pairs.append((value, label))
            real = os.path.realpath(value)
            if real != value:
                pairs.append((real, label))
    pairs.sort(key=lambda item: -len(item[0]))  # longest path first
    rules = [(re.compile(re.escape(value)), label) for value, label in pairs]
    for index, host in enumerate(hosts):
        label = f"node-{'ab'[index]}" if index < 2 else f"node-x{index}"
        short = host.split(".")[0]
        rules.append((re.compile(rf"\b{re.escape(host)}\b"), label))
        rules.append((re.compile(rf"\b{re.escape(short)}\b"), label))
    user = env.get("USER", "")
    rules += [
        (re.compile(r"/home/[^/\s:;,=\"']+"), "<HOME>"),
        (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<IP>"),
        (re.compile(r"ray-\d+"), "ray-<UID>"),
        (re.compile(rf"\b{os.getuid()}\b"), "<UID>"),
        (re.compile(r"session_\d{4}-\d{2}-\d{2}_[\d_-]+"), "session_<ID>"),
    ]
    if job:
        rules.append((re.compile(rf"\b{re.escape(job)}\b"), "<JOB_T17>"))
    if user:
        rules.append((re.compile(rf"\b{re.escape(user)}\b"), "<USER>"))
    return rules


def redact(text: str, rules, *, structured: bool = False) -> str:
    for pattern, label in rules:
        if structured and label in NUMERIC_LABELS:
            continue
        text = pattern.sub(label, text)
    return text


def copy_text(src: Path, dst: Path, rules, *, tail: int | None = None) -> None:
    text = src.read_text(encoding="utf-8", errors="replace")
    if tail is not None:
        text = "\n".join(text.splitlines()[-tail:]) + "\n"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(redact(text, rules, structured=src.suffix in STRUCTURED), encoding="utf-8")


def collect_run(run: Path, out: Path, rules) -> None:
    for name in RUN_FILES:
        if (run / name).is_file():
            copy_text(run / name, out / name, rules)
    for sub in ("snap", "eval"):
        for path in sorted((run / sub).rglob("*")) if (run / sub).is_dir() else []:
            if path.is_file() and path.suffix in (".txt", ".json"):
                copy_text(path, out / path.relative_to(run), rules)
    for path in sorted(run.glob("probe-*.json")):
        copy_text(path, out / path.name, rules)
    for path in sorted((run / "eval-logs").glob("*.log")) if (run / "eval-logs").is_dir() else []:
        copy_text(path, out / "eval-logs" / path.name, rules, tail=200)
    if (run / "launch" / "trainer.log").is_file():
        copy_text(run / "launch" / "trainer.log", out / "launch" / "trainer.tail.log", rules,
                  tail=TAIL_LINES)  # fmt: skip
    if (run / "driver.log").is_file():
        copy_text(run / "driver.log", out / "driver.log", rules, tail=TAIL_LINES)
    fusion = []
    for path in sorted((run / "launch").rglob("*.log")):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if FUSION_LINE.search(line):
                fusion.append(f"{path.name}: {line.strip()}")
    if fusion:
        (out / "fusion-lines.txt").write_text(redact("\n".join(fusion) + "\n", rules))


def leaks(root: Path, hosts: list[str], job: str = "") -> list[str]:
    needles = [h.split(".")[0] for h in hosts] + [os.environ.get("USER", ""), job]
    needles += [os.environ.get(v, "") for v in ("HOME", "T17_OUT", "AREAL_BUNDLE", "T17_MODEL")]
    needles = [n for n in needles if n and len(n) > 2]
    found = []
    for path in root.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            for needle in needles:
                if needle in text:
                    found.append(f"{path.relative_to(root)}: {needle[:4]}…")
            if path.suffix not in STRUCTURED and re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text):
                found.append(f"{path.relative_to(root)}: IPv4")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hosts", required=True, help="the job's two host names, node-a first")
    parser.add_argument("--job", default="", help="the allocation's job id")
    args = parser.parse_args()
    t17_out = Path(os.environ["T17_OUT"])
    hosts = [h for h in args.hosts.split(",") if h]
    rules = replacements(hosts, args.job)
    if args.out.exists():
        shutil.rmtree(args.out)
    for run in sorted((t17_out / "runs").iterdir()):
        if run.is_dir():
            collect_run(run, args.out / "runs" / run.name, rules)
    for rel in ("build/build-check.txt", "build/build.log", "pins.json", "pins-snapshot.json",
                "data/manifest.json", "t17.log"):  # fmt: skip
        if (t17_out / rel).is_file():
            copy_text(t17_out / rel, args.out / rel, rules)
    if (t17_out / "reports").is_dir():
        for path in sorted((t17_out / "reports").rglob("*")):
            if not path.is_file():
                continue
            dst = args.out / "reports" / path.relative_to(t17_out / "reports")
            if path.suffix == ".png":
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dst)
            else:
                copy_text(path, dst, rules)
    found = leaks(args.out, hosts, args.job)
    for line in found:
        print(f"LEAK {line}")
    print("REDACTION OK" if not found else f"REDACTION FAILED ({len(found)})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
