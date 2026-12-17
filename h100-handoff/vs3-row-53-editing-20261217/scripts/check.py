"""Verdict of a row 53 Editing-Mini H100 stage: ``check.py w53e|e53 <run> --reference <b200-reference.json>``.

w53e: the fetch exited 0. e53 (each ``GATE`` line prints PASS or FAIL): the weights verify (size and
SHA-256); the unit tests pass; both gate repeats exit 0, load all 24 of 24 blocks and pass every run;
the GPU is compute capability 9.0; the set of runs (arm, window, placement) equals the B200
reference; the two repeats agree on the final-latent digest of every run. The gate seconds, peak
memory and whether the H100 digests equal the B200 ones are NOTE lines, never gated (the GEMM code
generation is per architecture). Exit code 0 whatever the verdict: the verdict is the printed text.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def key(r: dict) -> str:
    return f"{r['arm']}|{r['window']}|{r['placement']}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    a = ap.parse_args()
    ok = True

    def gate(name: str, cond: bool, extra: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"GATE {name} {'PASS' if cond else 'FAIL'} {extra}".rstrip())

    rcs = (a.run / "rc.txt").read_text() if (a.run / "rc.txt").exists() else ""
    if a.stage == "w53e":
        gate("fetch_rc0", "fetch rc=0" in rcs)
        print(f"STAGE w53e {'PASS' if ok else 'FAIL'}")
        return 0
    ref = json.loads(a.reference.read_text())
    gate("weights_verified", "weights-verify rc=0" in rcs)
    gate("pytest_rc0", "pytest rc=0" in rcs)
    log = (a.run / "pytest.log").read_text() if (a.run / "pytest.log").exists() else ""
    m = re.search(r"(\d+) passed", log)
    gate(
        "pytest_count", bool(m) and int(m.group(1)) >= ref["pytest_passed"], m.group(0) if m else ""
    )
    reps = []
    for rep in (0, 1):
        p = a.run / f"row53-rep{rep}.json"
        reps.append(json.loads(p.read_text()) if p.exists() else None)
    for rep, r in enumerate(reps):
        gate(f"rep{rep}.report_exists", r is not None)
        if r is None:
            continue
        gate(f"rep{rep}.rc0", f"row53-rep{rep} rc=0" in rcs)
        gate(f"rep{rep}.variant", r["variant"] == ref["variant"], r["variant"])
        gate(f"rep{rep}.sm90", r["capability"] == [9, 0], r["device"])
        gate(
            f"rep{rep}.all_layers",
            r["full_model"] and r["layers_loaded"] == ref["layers"] == r["layers_total"],
            f"{r['layers_loaded']}/{r['layers_total']}",
        )
        gate(
            f"rep{rep}.all_runs_pass",
            r["pass"] and r["summary"]["passed"] == r["summary"]["runs"],
            f"{r['summary']['passed']}/{r['summary']['runs']}",
        )
        gate(
            f"rep{rep}.same_runs_as_reference",
            sorted(key(x) for x in r["runs"]) == sorted(ref["run_keys"]),
        )
        gate(
            f"rep{rep}.entries_compared",
            r["summary"]["compared_entries"] >= ref["compared_entries"],
            str(r["summary"]["compared_entries"]),
        )
    if all(reps):
        d0 = {key(x): x["final_latent"] for x in reps[0]["runs"]}
        d1 = {key(x): x["final_latent"] for x in reps[1]["runs"]}
        gate("repeats.same_final_latents", d0 == d1)
        same = {k: ref["final_latents"].get(k) == v for k, v in d0.items()}
        print(
            f"NOTE final-latent digests equal to the B200 reference: {sum(same.values())}/{len(same)}"
        )
        print(f"NOTE gate seconds: {reps[0]['seconds']}, {reps[1]['seconds']}")
        print(f"NOTE load seconds: {reps[0]['load_seconds']}, {reps[1]['load_seconds']}")
        print(f"NOTE peak memory GiB: {reps[0]['peak_memory_gib']}, {reps[1]['peak_memory_gib']}")
    print(f"STAGE e53 {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
