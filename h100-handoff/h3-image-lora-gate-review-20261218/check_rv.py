"""PASS / FAIL gates of RV, then the report-only comparisons.

    python check_rv.py <OUT/RV> <results/LG> <reference>

Gates: build, the FP64 reference test (5 passed), the gate tests (none failed), the capture, the
layouts equal to LG's, both canonical runs ``ok`` and, on this GPU's inputs, the velocity digests
of t2i steps 0 and 4 equal to LG's canonical run (same hardware, same inputs). Report: which input
tensors equal the B200 capture, and the gradient norms per group next to LG and B200.
"""

import json
import re
import sys
from pathlib import Path

GROUPS = ("lora_A", "lora_B", "block_shards", "boundary", "pdd_head", "image_rows", "prompt_embeds")


def _exits(o: Path) -> dict:
    out = {}
    if (o / "exits.txt").exists():
        for line in (o / "exits.txt").read_text().splitlines():
            name, _, rc = line.partition(" exit=")
            out[name] = rc
    return out


def _pytest(path: Path) -> dict:
    if not path.exists():
        return {}
    text = path.read_text()
    tail = text.strip().splitlines()[-1] if text.strip() else ""
    return {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|error|errors)", tail)}


def _summary(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def main() -> int:
    o, lg, ref = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    exits = _exits(o)
    gates = {}
    gates["build"] = exits.get("build") == "0"
    r = _pytest(o / "pytest-reference.txt")
    gates["reference_test_5_passed"] = r.get("passed") == 5 and not (
        r.get("failed") or r.get("error") or r.get("errors")
    )
    g = _pytest(o / "pytest-gate.txt")
    gates["gate_tests_none_failed"] = g.get("passed", 0) > 0 and not (
        g.get("failed") or g.get("error") or g.get("errors")
    )
    gates["capture"] = exits.get("capture") == "0"
    gates["layouts_equal_lg"] = all(
        (o / "inputs" / f"{f}.inputs.json").exists()
        and (o / "inputs" / f"{f}.inputs.json").read_text()
        == (lg / "inputs" / f"{f}.inputs.json").read_text()
        for f in ("t2i_upscaled", "edit_two_refs")
    )
    own = _summary(o / "canonical-own-inputs" / "summary.json")
    b200in = _summary(o / "canonical-b200-inputs" / "summary.json")
    lgs = _summary(lg / "canonical" / "summary.json")
    gates["canonical_own_inputs_ok"] = bool(own and own.get("ok"))
    gates["canonical_b200_inputs_ok"] = bool(b200in and b200in.get("ok"))
    gates["own_velocity_equals_lg"] = bool(own and lgs) and all(
        own["fixtures"]["t2i_upscaled"]["steps"][k]["velocity_sha256"]
        == lgs["fixtures"]["t2i_upscaled"]["steps"][k]["velocity_sha256"]
        for k in ("0", "4")
    )
    print("environment:", (own or {}).get("environment"))
    print("pytest reference:", r, " gate:", g)
    for name, ok in gates.items():
        print(f"{'PASS' if ok else 'FAIL'} {name}")

    print("\nreport: inputs against the B200 capture")
    if (o / "inputs-vs-b200.txt").exists():
        print((o / "inputs-vs-b200.txt").read_text().rstrip())
    print("\nreport: gradient norms per group, t2i_upscaled")
    b200 = _summary(ref / "b200" / "canonical-own-inputs" / "summary.json")
    rows = [
        ("LG (H100, own inputs)", lgs),
        ("this run, own inputs", own),
        ("this run, B200 inputs", b200in),
        ("B200, B200 inputs", b200),
    ]
    for k in ("0", "4"):
        print(f"step {k}: " + " | ".join(GROUPS))
        for label, s in rows:
            try:
                n = s["fixtures"]["t2i_upscaled"]["steps"][k]["norms"]
                print(f"  {label:24s} " + " ".join(f"{n[x]:9.1f}" for x in GROUPS))
            except (TypeError, KeyError):
                print(f"  {label:24s} -")
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
