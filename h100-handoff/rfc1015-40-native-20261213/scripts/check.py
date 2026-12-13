"""Verdict for one stage of the RFC #1015 row 40 (Vidu S3 native baseline) H100 handoff.

    python check.py p0|w0|e0|n0|n1|n2|n3 <run dir> --reference <b200-reference.json>

Prints one line per gate and a final ``STAGE <s> PASS|FAIL``. A gate is a hard fact about the
run (it completed, outputs are finite, the call counts equal the B200 reference, the released
attention path for this GPU was taken). Latency and repeat bit-equality are REPORTED, never gated:
the baseline measures what the released engine does on this card, it does not qualify it.
H100 numbers are never compared with B200 numbers except as a printed side-by-side.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

PINS = {"torch": "2.11.0+cu130", "sageattention": "2.2.0", "flash-attn": "2.8.3.post2"}
SCENARIOS = {
    "n0": ("smoke",),
    "n1": ("avatar-mini-30s",),
    "n2": ("editing-mini",),
    "n3": ("avatar-pro-4s",),
}


def rc_lines(run: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    f = run / "rc.txt"
    if f.exists():
        for m in re.finditer(r"^(\S+) rc=(-?\d+)", f.read_text(), re.M):
            out[m.group(1)] = int(m.group(2))
    return out


class Report:
    def __init__(self) -> None:
        self.ok = True

    def gate(self, name: str, passed: bool, detail: str = "") -> None:
        self.ok &= passed
        print(f"GATE {name} {'PASS' if passed else 'FAIL'}{(' ' + detail) if detail else ''}")

    def note(self, text: str) -> None:
        print(f"NOTE {text}")


def fmt(x: float) -> str:
    return f"{x * 1000:.0f} ms"


def check_native(stage: str, run: Path, ref: dict[str, Any], rep: Report) -> None:
    rcs = rc_lines(run)
    if stage == "n0":
        for t in ("avatar", "editing"):
            rep.gate(f"check_only_{t}", rcs.get(f"check_{t}") == 0, f"rc={rcs.get(f'check_{t}')}")
    for name in SCENARIOS[stage]:
        base = run / "native" / name
        rc = rcs.get(name)
        rep.gate(f"{name}.exit", rc == 0, f"rc={rc}")
        reps = sorted(base.glob("rep*/native_report.json"))
        if rc != 0 or not reps:
            rep.gate(f"{name}.report", False, "no native_report.json")
            continue
        expect = ref.get("scenarios", {}).get(name, {})
        for r in reps:
            doc = json.loads(r.read_text())
            tag = f"{name}/{r.parent.name}"
            rep.gate(
                f"{tag}.upstream_status",
                doc["upstream"]["status"] == "passed",
                doc["upstream"]["status"],
            )
            rep.gate(f"{tag}.finite", bool(doc["finite"]))
            env = doc["env"]
            rep.gate(
                f"{tag}.attention_path",
                env["attention_path"] != "unsupported",
                env["attention_path"],
            )
            counts = {role: doc["latency"][role]["all"]["count"] for role in doc["latency"]}
            if expect:
                want = expect["calls"]
                rep.gate(f"{tag}.calls", counts == want, f"{counts} vs B200 {want}")
            else:
                rep.note(f"{tag}: no B200 reference for call counts: {counts}")
            lat = doc["latency"]
            if "backbone" in lat:
                a = lat["backbone"]["steady"]
                ref_p50 = expect.get("backbone_steady_p50_s")
                rep.note(
                    f"{tag}: backbone steady chunk p50 (chunks 2+) {fmt(a['p50'])} p90 {fmt(a['p90'])} max {fmt(a['max'])}"  # noqa: E501
                    f" first {fmt(lat['backbone']['per_call_seconds'][0])}; keeps up with 0.5 s/chunk:"  # noqa: E501
                    f" {doc['realtime']['backbone_keeps_up']}"
                    + (f"; B200 p50 {fmt(ref_p50)}" if ref_p50 else "")
                )
            for role in ("refiner", "decode"):
                if role in lat:
                    s = lat[role]["all"]
                    rep.note(
                        f"{tag}: {role} window p50 {fmt(s['p50'])} max {fmt(s['max'])} ({s['count']} calls)"  # noqa: E501
                    )
        cmp_f = base / "repeat_compare.json"
        if cmp_f.exists():
            cmp = json.loads(cmp_f.read_text())
            drift = next((p["first_drift"] for p in cmp["per_rank"] if p["first_drift"]), None)
            rep.note(
                f"{name}: repeat run bitwise equal = {cmp['bitwise_equal']}"
                + (
                    f" (first drift {drift['name']} chunk {drift['chunk']}, {drift['reason']})"
                    if drift
                    else ""
                )
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("p0", "w0", "e0", *SCENARIOS))
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    ref = json.loads(args.reference.read_text())
    rcs = rc_lines(args.run)
    rep = Report()
    if args.stage == "p0":
        rep.gate(
            "preflight",
            rcs.get("preflight") == 0,
            f"rc={rcs.get('preflight')} (10 network, 11 token, 12 gated access, 13 disk, 14 driver, 15 tool)",  # noqa: E501
        )
    elif args.stage == "w0":
        rep.gate(
            "fetch",
            rcs.get("fetch") == 0,
            f"rc={rcs.get('fetch')} (5 hash, 6 download, 7 gated repo / token)",
        )
    elif args.stage == "e0":
        rep.gate("env", rcs.get("env") == 0, f"rc={rcs.get('env')}")
        txt = (args.run / "env.txt").read_text() if (args.run / "env.txt").exists() else ""
        have = dict(re.findall(r"^(torch|sageattention|flash-attn) (\S+)", txt, re.M))
        for k, v in PINS.items():
            rep.gate(f"pin.{k}", have.get(k) == v, f"{have.get(k)} (pin {v})")
        rep.gate("pin.python", bool(re.search(r"^python 3\.14\.", txt, re.M)))
        rep.gate(
            "pin.upstream",
            any(
                "upstream 8bbc0e7fa769" in line
                for line in (args.run / "rc.txt").read_text().splitlines()
            ),
        )
    else:
        check_native(args.stage, args.run, ref, rep)
    print(f"STAGE {args.stage} {'PASS' if rep.ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
