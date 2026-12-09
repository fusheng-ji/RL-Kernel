"""T18: each arm of this run against the same arm of T14 (reported, not a gate).

usage: python -I vs_t14.py <OUT>/final.json <T14OUT>/final.json <OUT>/vs-t14.json

An arm is (runtime, fixture, arm, repeat, topology). For each, the final rows' SHA-256 and
the decoded image's SHA-256 are compared with T14's. The two runs share the hardware, the
venvs and the fixtures. They differ in two commits:
- the FP32 chunk merge order, which changes the strict transformer's head projection on SM90
  (P/R, R/R arms);
- the vLLM-Omni text encoder off cuDNN SDPA, which changes the prompt embeddings of the
  vLLM-Omni arms that encode their own prompt (P/P, P/R).
So the runtimes' own transformers (P/P, R/P) should keep T14's bytes, except vLLM-Omni P/P.
Standard library only; exit 0 unless a file cannot be read.
"""

import json
import sys
from collections import Counter


def arms(final):
    out = {}
    for rec in final.get("arms", []) + final.get("topology_arms", []):
        key = "/".join(
            str(rec.get(k))
            for k in ("runtime", "fixture", "arm", "repeat", "topology_arm")
            if rec.get(k) is not None
        )
        decoded = rec.get("decoded") or {}
        out[key] = {
            "final_rows": rec.get("final_rows_sha256"),
            "decoded": decoded.get("sha256") if isinstance(decoded, dict) else None,
        }
    return out


def main():
    new_path, old_path, out_path = sys.argv[1:4]
    new = arms(json.load(open(new_path)))
    old = arms(json.load(open(old_path)))
    pairs = {}
    for key in sorted(set(new) | set(old)):
        if key not in new or key not in old:
            pairs[key] = {"only_in": "T18" if key in new else "T14"}
            continue
        pairs[key] = {
            "final_rows_equal": new[key]["final_rows"] == old[key]["final_rows"],
            "decoded_equal": new[key]["decoded"] == old[key]["decoded"],
        }
    groups = Counter()
    for key, p in pairs.items():
        if "only_in" in p:
            groups["only_in_one_run"] += 1
            continue
        runtime, _, arm = key.split("/")[:3]
        arm = arm + "/" + key.split("/")[3]  # "P/P" is split by "/"
        state = "equal" if p["final_rows_equal"] else "differ"
        groups[f"{runtime} {arm} final_rows {state}"] += 1
    report = {"pairs": pairs, "groups": dict(sorted(groups.items()))}
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    for name, count in sorted(groups.items()):
        print(f"{count:3d}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
