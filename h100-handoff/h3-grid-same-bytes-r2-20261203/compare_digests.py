"""Compare the digest dumps of two pra-digests runs (#889's head vs #889 + PR A), byte equality.

    python compare_digests.py results/digests-889-<job> results/digests-pra-<job>

For every run directory present in both: every rank's dump must be equal value for value. G5 dumps
hold the losses and norms too (floats from the same bytes compare equal). The rollout reports'
per-call video digests are compared as well. Prints one line per run and a verdict.
"""

import json
import sys
from pathlib import Path


def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def _video_digests(report: Path):
    data = json.loads(report.read_text())
    return sorted(v for k, v in _flatten(data) if k.endswith("video_digest"))


def main(ref_dir: str, new_dir: str) -> int:
    ref, new = Path(ref_dir), Path(new_dir)
    ok = True
    for run in sorted(p.name for p in ref.iterdir() if p.is_dir()):
        if not (new / run).is_dir():
            print(f"{run}: missing in {new.name}")
            ok = False
            continue
        dumps = sorted((ref / run).glob("digests-rank*.json"))
        if dumps:
            compared = differ = 0
            first = None
            for d in dumps:
                other = new / run / d.name
                if not other.exists():
                    print(f"{run}: {d.name} missing")
                    ok = False
                    continue
                a = dict(_flatten(json.loads(d.read_text())))
                b = dict(_flatten(json.loads(other.read_text())))
                keys = set(a) | set(b)
                compared += len(keys)
                bad = sorted(k for k in keys if a.get(k) != b.get(k))
                differ += len(bad)
                if bad and first is None:
                    first = (d.name, bad[:3])
            print(
                f"{run}: {compared} values over {len(dumps)} ranks, {differ} differ"
                + (f", first {first}" if first else "")
            )
            ok &= differ == 0 and compared > 0
        reports = sorted((ref / run).glob("**/report*.json"))
        for r in reports:
            v_ref = _video_digests(r)
            other = new / run / r.relative_to(ref / run)
            if v_ref and other.exists():
                v_new = _video_digests(other)
                same = v_ref == v_new
                print(f"{run}/{r.name}: {len(v_ref)} video digests, equal={same}")
                ok &= same
    print("VERDICT", "byte-equal" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
