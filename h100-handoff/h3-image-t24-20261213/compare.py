"""T24: per-phase medians (steps 2 on) of the triton and quack arms, from each arm's summary.json.

    python compare.py <OUT>

Writes <OUT>/compare.json. Exit 0 when both arms' summaries say ok (T23's six gates);
the timings are reported, not gated.
"""

import json
import os
import sys


def main() -> int:
    out = sys.argv[1]
    arms = {}
    for arm in ("triton", "quack"):
        path = os.path.join(out, arm, "summary.json")
        arms[arm] = json.load(open(path)) if os.path.exists(path) else None
    result = {"ok": all(s is not None and s.get("ok") for s in arms.values())}
    for arm, s in arms.items():
        result[arm] = (
            None
            if s is None
            else {
                "ok": s.get("ok"),
                "gates": s.get("gates"),
                "steps_logged": s.get("steps_logged"),
                "median_steps_2_on_s": s.get("median_steps_2_on_s"),
                "gpu_peak_mib_max": max((s.get("gpu_peak_mib") or {"-": 0}).values()),
            }
        )
    if arms["triton"] and arms["quack"]:
        t = arms["triton"]["median_steps_2_on_s"]
        q = arms["quack"]["median_steps_2_on_s"]
        result["quack_over_triton"] = {k: round(q[k] / t[k], 3) for k in t if k in q and t[k]}
    json.dump(result, open(os.path.join(out, "compare.json"), "w"), indent=1)
    print(json.dumps(result, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
