"""One line per EP size from the reports. Usage: python collect.py <OUT>/raw

Exits 1 if a report did not pass or if the prefill bytes depend on the EP size. The comparison with
the B200 bytes is information only.
"""

import json
import pathlib
import sys

NAMES = ("out_fp32", "dx_fp32", "dweights_fp32")
# sha256 of the prefill case on B200, equal at EP2 to EP32.
B200 = {
    "out_fp32": "4bad00359ce8837dc5e71758524f2513f126ffd789feab4f8b764ab9c354557b",
    "dx_fp32": "58f3abe6f693ea87dda60e46941cc0ef2f05b27a0c814b488eee0643204c9087",
    "dweights_fp32": "cc9cbcf0ea6f8e3e584dcb3936f24484837a0245c1b7b1d8982c9ee8b21993f4",
}

raw = pathlib.Path(sys.argv[1])
ok, seen = True, {name: {} for name in NAMES}
print("EP | nodes | cases | ownership errors | FP32 values unlike EP1 | layer ms | experts ms")
for ep in (2, 4, 8, 16, 32):
    path = raw / f"ep{ep}_report.json"
    if not path.is_file():
        print(f"{ep} | no report")
        continue
    r = json.loads(path.read_text())
    cases, controls = r["cases"].values(), r["ownership_controls"].values()
    values = [v for c in cases for v in c["vs_ep1"].values()]
    differ = sum(v.get("mismatched", v.get("elements", 1)) for v in values)
    t = r.get("prefill_forward_ms", {"wall": float("nan"), "reference_experts": float("nan")})
    print(
        f"{ep} | {r['environment']['nodes']} | {sum(c['pass'] for c in cases)} of {len(cases)}"
        f" | {sum(c['pass'] for c in controls)} of {len(controls)}"
        f" | {differ} of {sum(v.get('elements', 0) for v in values)}"
        f" | {t['wall']:.1f} | {t['reference_experts']:.1f}"
    )
    ok &= r["pass"] and len(cases) == 5 and len(controls) == 3
    for name in NAMES:
        seen[name][ep] = r["cases"]["prefill"]["vs_ep1"][name]["sha256"]
for name, by_ep in seen.items():
    same = len(set(by_ep.values())) == 1
    ok &= same
    b200 = "equal to" if set(by_ep.values()) == {B200[name]} else "differs from"
    print(
        f"prefill {name}: {'EQUAL' if same else 'NOT EQUAL'} across EP {sorted(by_ep)}"
        f"; {b200} B200 (not gated)"
    )
    if not same:
        print("  " + ", ".join(f"EP{ep} {sha[:16]}" for ep, sha in by_ep.items()))
sys.exit(0 if ok else 1)
