"""Verdict of a row 54 H100 stage: ``check.py w54|f54 <run> --reference <b200-reference.json>``.

w54: the fetch exited 0. f54 (each ``GATE`` line prints PASS or FAIL): the weights verify; the
unit tests pass; each gate repeat exits 0, runs on compute capability 9.0 over the expected
number of cards, loads all 29 of 29 blocks and passes every run; the set of runs (arm, window,
placement) equals the B200 reference; autograd ran single-threaded; the repeats agree on the
final-latent digest of every run. An out-of-memory error is a FINDING line (which card, which
phase), not a failure to retry: the stage is reported as FAIL with that line. The gate seconds,
peak memory per card and whether the H100 digests equal the B200 ones are NOTE lines, never
gated (the GEMM code generation is per architecture). Exit code 0 whatever the verdict: the
verdict is the printed text.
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
    if a.stage == "w54":
        gate("fetch_rc0", "fetch rc=0" in rcs)
        print(f"STAGE w54 {'PASS' if ok else 'FAIL'}")
        return 0
    ref = json.loads(a.reference.read_text())
    gate("weights_verified", "weights-verify rc=0" in rcs)
    gate("pytest_rc0", "pytest rc=0" in rcs)
    log = (a.run / "pytest.log").read_text() if (a.run / "pytest.log").exists() else ""
    m = re.search(r"(\d+) passed", log)
    gate(
        "pytest_count", bool(m) and int(m.group(1)) >= ref["pytest_passed"], m.group(0) if m else ""
    )
    nrep = len(list(a.run.glob("row54-rep*.log")))
    reps = []
    for rep in range(nrep):
        p = a.run / f"row54-rep{rep}.json"
        reps.append(json.loads(p.read_text()) if p.exists() else None)
        lg = a.run / f"row54-rep{rep}.log"
        if lg.exists() and "OutOfMemoryError" in lg.read_text(errors="replace"):
            for line in lg.read_text(errors="replace").splitlines():
                if "OutOfMemoryError" in line:
                    print(f"FINDING rep{rep}: {line.strip()[:240]}")
                    break
            done = re.findall(r"^\S+ \S+ (?:golden|strict) .* (?:PASS|FAIL)$", lg.read_text(), re.M)
            print(f"FINDING rep{rep}: runs finished before the error: {len(done)}")
    gate("gate_ran", nrep >= 1, f"{nrep} repeat(s)")
    for rep, r in enumerate(reps):
        gate(f"rep{rep}.report_exists", r is not None)
        if r is None:
            continue
        gate(f"rep{rep}.rc0", f"row54-rep{rep} rc=0" in rcs)
        gate(f"rep{rep}.sm90", r["capability"] == [9, 0], r["device"])
        gate(f"rep{rep}.cards", r["gpus"] == ref["gpus"], f"{r['gpus']} (B200 {ref['gpus']})")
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
        gate(f"rep{rep}.single_threaded_autograd", r["autograd_multithreading"] is False)
    if len(reps) >= 2 and all(reps):
        d0 = {key(x): x["final_latent"] for x in reps[0]["runs"]}
        d1 = {key(x): x["final_latent"] for x in reps[1]["runs"]}
        gate("repeats.same_final_latents", d0 == d1)
    if reps and reps[0]:
        d0 = {key(x): x["final_latent"] for x in reps[0]["runs"]}
        same = {k: ref["final_latents"].get(k) == v for k, v in d0.items()}
        n_same = sum(same.values())
        print(f"NOTE final-latent digests equal to the B200 reference: {n_same}/{len(same)}")
        print(f"NOTE gate seconds: {[r['seconds'] for r in reps if r]}")
        print(f"NOTE load seconds: {[r['load_seconds'] for r in reps if r]}")
        print(f"NOTE peak memory GiB per card: {[r['peak_memory_gib'] for r in reps if r]}")
    print(f"STAGE f54 {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
