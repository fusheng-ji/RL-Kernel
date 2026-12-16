"""Build ``reference/b200-reference.json`` from a B200 run of the row 54 gate (report + pytest
log)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text())
    pytest_log = Path(sys.argv[2]).read_text()
    out = Path(sys.argv[3])
    passed = int(re.search(r"(\d+) passed", pytest_log).group(1))  # type: ignore[union-attr]
    runs = report["runs"]
    ref = {
        "note": "B200 (SM100), 4 cards. Final-latent digests are architecture specific:"
        " on H100 they are reported, not gated.",
        "pytest_passed": passed,
        "layers": report["layers_total"],
        "gpus": report["gpus"],
        "layers_per_gpu": report["layers_per_gpu"],
        "compared_entries": report["summary"]["compared_entries"],
        "run_keys": [f"{r['arm']}|{r['window']}|{r['placement']}" for r in runs],
        "final_latents": {
            f"{r['arm']}|{r['window']}|{r['placement']}": r["final_latent"] for r in runs
        },
        "b200_seconds": report["seconds"],
        "b200_load_seconds": report["load_seconds"],
        "b200_peak_memory_gib": report["peak_memory_gib"],
    }
    out.write_text(json.dumps(ref, indent=1) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
