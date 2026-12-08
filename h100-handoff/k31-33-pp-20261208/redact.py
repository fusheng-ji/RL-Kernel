# SPDX-License-Identifier: Apache-2.0
"""Copy the item-33 H100 outputs into a results tree with paths removed.

``python redact.py <OUT> <RESULTS>`` copies the H0 text logs, every ``rank*.json`` and every
``summary.{json,md}`` of H0-H2. Absolute paths become placeholders; ``.pt`` files and cell logs are
skipped. It then lists any string left that looks like a path, host name or address; fix those by
hand before pushing.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

SUSPECT = re.compile(
    r"/(home|data|tmp|scratch|lustre|gpfs)/"
    r"|\b(\d{1,3}\.){3}\d{1,3}\b"
    r"|[a-z0-9-]+\.(local|cluster|internal)\b"
)


def red(v):
    if isinstance(v, dict):
        return {k: red(x) for k, x in v.items()}
    if isinstance(v, list):
        return [red(x) for x in v]
    if isinstance(v, str) and v.startswith("/"):
        return "<RLK>/rl_engine/" + Path(v).name if v.endswith(".so") else "<OUT>"
    return v


def main() -> int:
    out, res = Path(sys.argv[1]), Path(sys.argv[2])
    for f in sorted(out.rglob("*")):
        rel = f.relative_to(out)
        if not f.is_file() or rel.parts[0] not in ("H0", "H1", "H2"):
            continue
        dst = res / rel
        if f.suffix == ".json":
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(red(json.loads(f.read_text())), indent=1) + "\n")
        elif f.name == "summary.md" or (rel.parts[0] == "H0" and f.suffix == ".txt"):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
    files = [p for p in res.rglob("*") if p.is_file()]
    hits = [(p, m.group(0)) for p in files for m in SUSPECT.finditer(p.read_text(errors="ignore"))]
    for p, h in hits[:50]:
        print(f"CHECK {p.relative_to(res)}: {h}")
    print(f"{len(files)} files, {len(hits)} strings to check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
