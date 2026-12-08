"""Compact one-line-per-candidate summary of the raw probe JSONs.

    python summarize.py <raw dir> > summary.txt
"""

import glob
import json
import os
import sys


def acc(d):
    if not isinstance(d, dict) or "bi" not in d:
        return str(d)
    if d["bi"]:
        return f"BI ({d['cases']} cases)"
    return (f"NOT BI {d['failing']}/{d['cases']} max|d|={d['max_abs']:.3g} "
            f"({d.get('max_ulp_of_ref', d.get('max_ulp'))} ulp) sizes={d.get('failing_sizes', '?')}")


for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
    data = json.load(open(path))
    print(f"### {os.path.basename(path)}  env={data.get('env', {}).get('gpu')} shape={data.get('shape')}"
          f" cublas_env={data.get('cublas_env')}")
    for name, r in data.items():
        if name in ("env", "shape", "mode", "part", "cublas_env"):
            continue
        if "error" in r:
            print(f"- {name}: ERROR {r['error'][:200]}")
            continue
        parts = []
        for k, v in r.items():
            if k in ("seeds", "sizes", "positions", "seconds", "wall_s", "rowgrad_names", "grid", "sizes_T",
                     "probe_id_counts"):
                continue
            parts.append(f"{k}: {acc(v)}")
        print(f"- {name}: " + " | ".join(parts))
    print()
