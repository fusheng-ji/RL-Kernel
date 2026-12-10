"""Copy one stage's results into the results checkout, redacted. Refuses to write residue.

    python3 collect.py <RUN> <RESULTS_CHECKOUT>/results/<run dir name>

Copies the stage files (summary.txt, gates.json, identity, stage logs, extension and GPU
records, fixture manifests) and, per cell: launch.json, row54/{report,checker,steps}.json, the
per-step token captures (gzipped), the last readback record of every process, the trainer's
weight-sync records (digests dropped), the evidence log and the last 300 lines of the cell log.
No Triton cache, no Ray logs, no weights.

Absolute paths outside the image's system prefixes become <W>, <WORK>, <RUN> or <path>; IPv4
addresses become <ip>, plain, URL-encoded or inside ANSI color codes. Every text is then
scanned for the run's host names, IPs, user, job id, PCI ids, GPU UUIDs and absolute paths;
any hit deletes the output and exits 2.
"""

import gzip
import json
import re
import shutil
import sys
from pathlib import Path

SYSTEM = (
    "/opt/",
    "/usr/",
    "/root/",
    "/lib",
    "/bin/",
    "/etc/",
    "/proc/",
    "/dev/null",
    "/sys/",
    "/sgl-workspace/",
)
PATH = re.compile(r"(?<![\w.<>/-])/(?:[\w.+@-]+/)*[\w.+@-]+")
PCI = re.compile(
    r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{8}|[0-9A-Fa-f]{4})"
    r":[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7](?![0-9A-Fa-f])"
)
UUID = re.compile(r"GPU-[0-9a-fA-F-]{20,}|MIG-[0-9a-fA-F-]{20,}")
DOT = r"(?:\.|%2[eE]|\\u002[eE])"
# Left anchor: no digit or dot. A letter may touch an address: a URL-encoded ":" or "/"
# (``%3A%2F%2F<ip>``) and an ANSI bold code (Ray's ``\x1b[1m<ip>\x1b[22m``) end in one.
IPV4 = re.compile(r"(?<![0-9.])(?:\d{1,3}" + DOT + r"){3}\d{1,3}(?!\d)(?!" + DOT + r"\d)")
# the same for host names and other run values: after a URL-encoded ":" / "/" or an ANSI code
BEFORE = r"(?:(?<=%2[fF])|(?<=%3[aA])|(?<=\[\dm)|(?<=\[\d\dm)|(?<![\w-]))"
LOCAL = {"127.0.0.1", "0.0.0.0"}


def main() -> int:
    run, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    values = {
        s for s in (run / ".private").read_text().split() if len(s) >= 3 and s != "root"
    } - LOCAL
    private = [
        re.compile(BEFORE + re.escape(s) + r"(?![\w-])")
        for s in sorted(values, key=len, reverse=True)
    ]
    w = Path(__file__).resolve().parents[3]
    roots = [(str(run), "<RUN>"), (str(run.parent.parent), "<WORK>"), (str(w), "<W>")]

    def red(text: str) -> str:
        for prefix, name in roots:
            text = text.replace(prefix, name)
        text = re.sub(
            r"(?<![\w.<>-])/[^\s\"',:]*/(rl_engine|tests|scripts|csrc|h100-handoff)/",
            r"<W>/\1/",
            text,
        )

        def sub(mm):
            p = mm.group(0)
            return p if p.startswith(SYSTEM) or p == "/" else "<path>"

        text = PATH.sub(sub, text)
        text = IPV4.sub(lambda m: m.group(0) if m.group(0) in LOCAL else "<ip>", text)
        for rx in private:
            text = rx.sub("<redacted>", text)
        return text

    if dst.exists():
        print(f"{dst} exists; pick a new name")
        return 2
    dst.mkdir(parents=True)
    hits: list[str] = []

    def scan(rel: str, text: str) -> None:
        for rx in private:
            if rx.search(text):
                hits.append(f"{rel}: private value")
        for rx, what in ((PCI, "PCI id"), (UUID, "GPU UUID")):
            if rx.search(text):
                hits.append(f"{rel}: {what}")
        for mm in IPV4.finditer(text):
            if mm.group(0) not in LOCAL:
                hits.append(f"{rel}: IPv4 {mm.group(0)}")
                break
        for mm in PATH.finditer(text):
            if not mm.group(0).startswith(SYSTEM) and mm.group(0) != "/":
                hits.append(f"{rel}: path {mm.group(0)[:40]}")
                break

    def write(rel: str, text: str, gz: bool = False) -> None:
        text = red(text)
        scan(rel, text)
        p = dst / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if gz:
            with gzip.open(str(p) + ".gz", "wt") as f:
                f.write(text)
        else:
            p.write_text(text)

    def put(src: Path, rel: str, tail: int | None = None, gz: bool = False) -> None:
        if not src.exists():
            return
        text = src.read_text(errors="replace")
        if tail:
            text = "\n".join(text.splitlines()[-tail:]) + "\n"
        write(rel, text, gz)

    for f in sorted(run.iterdir()):
        if f.is_file() and (
            f.name
            in (
                "summary.txt",
                "gates.json",
                "tree_after.txt",
                "rl_engine_C.txt",
                "gpu.txt",
                "miles_rev.txt",
                "rlk_rev.txt",
            )
            or re.fullmatch(r"(identity|stage)-node\d+\.(json|log)", f.name)
            or re.fullmatch(r"fixture-\d+l-manifest\.json", f.name)
            or f.suffix in (".rc", ".failfast")
            or f.name == "ray-stop-jobs.log"
        ):
            put(f, f.name)
        elif f.is_file() and re.fullmatch(r"fixture-\d+l\.log", f.name):
            put(f, f.name, tail=40)
    put(run / "build.log", "build.log.tail", tail=30)

    for cell in sorted(p for p in run.iterdir() if p.is_dir() and (p / "launch.json").exists()):
        c = cell.name
        put(cell / "launch.json", f"{c}/launch.json")
        for f in sorted((cell / "row54").glob("*")) if (cell / "row54").is_dir() else []:
            put(f, f"{c}/row54/{f.name}", gz=f.suffix == ".jsonl")
        records = []
        for f in (
            sorted((cell / "readback").glob("*.jsonl")) if (cell / "readback").is_dir() else []
        ):
            lines = [ln for ln in f.read_text(errors="replace").splitlines() if ln.strip()]
            if lines:
                rec = json.loads(lines[-1])
                rec.pop("pid", None)
                rec["file"] = re.sub(r"-p\d+", "-p<pid>", f.name)
                records.append(rec)
        if records:
            write(f"{c}/readback-summary.json", json.dumps(records, indent=1, default=str))
        syncs = []
        for f in (
            sorted((cell / "evidence").glob("trainer-syncs-r*.jsonl"))
            if (cell / "evidence").is_dir()
            else []
        ):
            for ln in f.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    r.pop("adapter_sha256", None)
                    r["lora_shards"] = len(r.get("lora_shards", []))
                    r["file"] = f.name
                    syncs.append(r)
        if syncs:
            write(f"{c}/trainer-syncs-summary.json", json.dumps(syncs, indent=1))
        put(run / f"{c}.evidence.log", f"{c}/evidence.log", tail=60)
        put(run / f"{c}.log", f"{c}/cell.log.tail", tail=300)

    if hits:
        shutil.rmtree(dst)
        print("residue found, nothing written:\n  " + "\n  ".join(hits[:20]))
        return 2
    n = sum(1 for f in dst.rglob("*") if f.is_file())
    print(f"collected {n} files into {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
