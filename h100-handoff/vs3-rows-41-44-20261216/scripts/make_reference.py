"""Build reference/b200-reference.json from a B200 run of this package (counts and names only).

    python make_reference.py <run dir> > ../reference/b200-reference.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

FILES = {"g41": "g41_p1", "g44n10": "g44n10_p1", "g44n100": "g44n100"}


def main() -> int:
    run = Path(sys.argv[1])
    log = (run / "pytest.log").read_text()
    sk = re.search(r"(\d+) skipped", log)
    out: dict = {
        "_note": "B200 results of PR #1179 (rows 41 and 44, head b414552de), one B200, torch 2.13.0+cu130. "
        "Counts, check names and structural lists only: digests, losses and timings are never compared "
        "across GPU types. Synthetic random weights; no released tensor is read.",
        "pytest": {
            "passed": int(re.search(r"(\d+) passed", log).group(1)),  # type: ignore[union-attr]
            "skipped": int(sk.group(1)) if sk else 0,
        },
        "gates": {},
    }
    for key, name in FILES.items():
        d = json.loads((run / f"{name}.json").read_text())
        out["gates"][key] = {
            "gate": d["gate"],
            "gated": d["gated"],
            "seconds": d["seconds"],
            "checks": [c["name"] for c in d["checks"]],
            "digest_keys": sorted(d["digests"]),
            "structural_notes": [n for n in d["notes"] if "without gradient" in n] or None,
        }
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
