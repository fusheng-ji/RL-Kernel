"""Copy one stage's results into the results checkout, redacted. Refuses to write residue.

    python3 collect.py <RUN> <RESULTS_CHECKOUT>/results/<run dir name>

Copies summary.txt, gates.json, identity.json, stage.log, gates.txt, the build log tail, pytest.log,
the probe, every comparison, each arm's result.json and readback (no .pt, no triton cache), and
the TP results. Absolute paths outside the image's system prefixes become <W>, <WORK>, <RUN> or
<path>. Then every written file is scanned for the run's host names, user, job id, PCI ids, GPU
UUIDs and absolute paths; any hit deletes the output and exits 2.
"""

import json
import re
import shutil
import sys
from pathlib import Path

SYSTEM = ("/opt/", "/usr/", "/root/", "/lib", "/bin/", "/etc/", "/proc/", "/dev/null", "/sys/")
PATH = re.compile(r"(?<![\w.<>/-])/(?:[\w.+@-]+/)*[\w.+@-]+")
PCI = re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{8}|[0-9A-Fa-f]{4}):[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7](?![0-9A-Fa-f])")
UUID = re.compile(r"GPU-[0-9a-fA-F-]{20,}|MIG-[0-9a-fA-F-]{20,}")


def main():
    run, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    values = {s for s in (run / ".private").read_text().split() if len(s) >= 3 and s != "root"}
    private = [re.compile(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])") for s in sorted(values, key=len, reverse=True)]
    roots = [(str(run), "<RUN>"), (str(run.parent.parent), "<WORK>")]

    def red(text):
        for prefix, name in roots:
            text = text.replace(prefix, name)
        text = re.sub(r"(?<![\w.<>-])/[^\s\"',:]*/(rl_engine|tests|scripts|csrc|h100-handoff)/", r"<W>/\1/", text)

        def sub(mm):
            p = mm.group(0)
            return p if p.startswith(SYSTEM) or p == "/" else "<path>"
        text = PATH.sub(sub, text)
        for rx in private:
            text = rx.sub("<redacted>", text)
        return text

    if dst.exists():
        print(f"{dst} exists; pick a new name"); return 2
    dst.mkdir(parents=True)

    def put(src, rel, tail=None):
        if not src.exists():
            return
        text = src.read_text(errors="replace")
        if tail:
            text = "\n".join(text.splitlines()[-tail:]) + "\n"
        p = dst / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(red(text))

    for name in ("summary.txt", "gates.json", "identity.json", "stage.log", "gates.txt", "tree_after.txt",
                 "rl_engine_C.txt", "tp2.json", "tp4.json"):
        put(run / name, name)
    for name in ("tp2.log", "tp4.log"):
        put(run / name, name, tail=60)
    put(run / "build.log", "build.log.tail", tail=30)
    g = run / "gates"
    if g.is_dir():
        put(g / "build.log", "gates/build.log.tail", tail=30)
        for name in ("pytest.log", "logp_paths_probe.json", "logp_paths_probe.log", "gpu.txt", "miles_rev.txt",
                     "rlk_rev.txt", "rl_engine_C.txt", "kda_norm_latency.json"):
            put(g / name, f"gates/{name}")
        for f in sorted(g.glob("cmp-*.json")):
            put(f, f"gates/{f.name}")
        for f in sorted(g.glob("*.log")):
            if f.name != "build.log":
                put(f, f"gates/{f.name}", tail=80)
        for arm in sorted(p for p in g.iterdir() if p.is_dir()):
            put(arm / "result.json", f"gates/{arm.name}/result.json")
            for jl in sorted((arm / "rb").glob("*.jsonl")) if (arm / "rb").is_dir() else []:
                lines = [ln for ln in jl.read_text().splitlines() if ln.strip()]
                d = json.loads(lines[-1])
                d.pop("pid", None)
                p = dst / "gates" / arm.name / "readback" / f"{d.get('side', 'trainer')}-r{d.get('rank', 0)}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(red(json.dumps(d, indent=1, sort_keys=True)) + "\n")

    hits = []
    for f in sorted(dst.rglob("*")):
        if not f.is_file():
            continue
        text = f.read_text(errors="replace")
        for rx in private:
            if rx.search(text):
                hits.append(f"{f.relative_to(dst)}: private value")
        for rx, what in ((PCI, "PCI id"), (UUID, "GPU UUID")):
            if rx.search(text):
                hits.append(f"{f.relative_to(dst)}: {what}")
        for mm in PATH.finditer(text):
            if not mm.group(0).startswith(SYSTEM) and mm.group(0) != "/":
                hits.append(f"{f.relative_to(dst)}: path {mm.group(0)[:40]}")
                break
    if hits:
        shutil.rmtree(dst)
        print("residue found, nothing written:\n  " + "\n  ".join(hits[:20]))
        return 2
    n = sum(1 for f in dst.rglob("*") if f.is_file())
    print(f"collected {n} files into {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
