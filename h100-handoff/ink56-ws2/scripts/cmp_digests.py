#!/usr/bin/env python3
"""Compare the per-rank step digests of two Miles runs (RL_KERNEL_INKLING2_STEP_DIGEST_DIR).

usage: cmp_digests.py <run_a digest dir> <run_b digest dir> <out.json>

Per (step, kind in grad/param): how many parameters differ on any rank, which,
and, from the saved leading samples, the largest absolute difference.
Exit 0 always; the verdict is in the JSON (`bitwise_equal`).
"""

import glob
import json
import os
import sys
from collections import defaultdict

import torch


def load(directory):
    lines = defaultdict(dict)  # (step, kind) -> rank -> line
    for path in sorted(glob.glob(os.path.join(directory, "rank*.jsonl"))):
        for raw in open(path):
            line = json.loads(raw)
            lines[(line["step"], line["kind"])][line["rank"]] = line
    return lines


def main(a_dir, b_dir, out):
    a, b = load(a_dir), load(b_dir)
    result = {"a": a_dir, "b": b_dir, "steps": [], "bitwise_equal": True}
    for key in sorted(set(a) | set(b)):
        step, kind = key
        ra, rb = a.get(key, {}), b.get(key, {})
        entry = {"step": step, "kind": kind, "ranks_a": len(ra), "ranks_b": len(rb)}
        differing = set()
        tensors = 0
        for rank in sorted(set(ra) & set(rb)):
            da, db = ra[rank]["digests"], rb[rank]["digests"]
            tensors = max(tensors, len(da))
            differing |= {n for n in set(da) | set(db) if da.get(n) != db.get(n)}
        max_abs = 0.0
        examples = []
        for rank in sorted(set(ra) & set(rb)):
            pa = os.path.join(a_dir, f"rank{rank}-{kind}-step{step}.pt")
            pb = os.path.join(b_dir, f"rank{rank}-{kind}-step{step}.pt")
            if not (differing and os.path.exists(pa) and os.path.exists(pb)):
                continue
            sa, sb = torch.load(pa), torch.load(pb)
            for name in differing & set(sa) & set(sb):
                diff = (sa[name] - sb[name]).abs().max().item() if sa[name].numel() else 0.0
                if diff > max_abs:
                    max_abs = diff
                examples.append((diff, name))
        examples.sort(reverse=True)
        entry.update(
            tensors=tensors,
            differing=len(differing),
            differing_names=sorted(differing)[:50],
            sample_max_abs_diff=max_abs,
            largest=[{"name": n, "sample_max_abs_diff": d} for d, n in examples[:10]],
            combined_equal=all(ra[r]["combined"] == rb[r]["combined"] for r in set(ra) & set(rb))
            and set(ra) == set(rb),
        )
        result["bitwise_equal"] &= entry["combined_equal"] and not differing and bool(ra)
        result["steps"].append(entry)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    summary = [(s["step"], s["kind"], s["differing"], s["tensors"]) for s in result["steps"]]
    print(json.dumps({"bitwise_equal": result["bitwise_equal"], "differing": summary}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
