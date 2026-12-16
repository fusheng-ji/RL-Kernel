# SPDX-License-Identifier: Apache-2.0
"""Verdict for the RFC #1015 (Vidu S3) row 43 H100 handoff.

    python check.py <run dir> --reference <b200-reference.json>

Prints one line per fact and a final ``STAGE g43 PASS|FAIL``. Gated: both gate processes exit 0;
every gated check of both reports passes; the check names equal the B200 reference; the spec
digest equals the B200 one (same pinned VAE files and the same decode spec; the digest is built
from public file hashes only); the frame counts equal the B200 ones. Reported, never gated:
whether decoding all latent frames in one call equals the chunked decode, the device, and
timing. Frame, PCM and manifest hashes are never compared with B200 and never printed: they
derive from the weights. Writes ``out/summary.json`` (no hashes) for collect.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    args = ap.parse_args()
    ref = json.loads(args.reference.read_text())["stage"]
    run = args.run
    lines: list[str] = []
    ok = False
    summary: dict[str, Any] = {"stage": "g43"}
    try:
        rc_text = (run / "rc.txt").read_text() if (run / "rc.txt").exists() else ""
        rc = "gate1 rc=0" in rc_text and "gate2 rc=0" in rc_text
        lines.append(
            f"gate processes {'PASS' if rc else 'FAIL (rc not 0; see gate1.log, gate2.log)'}"
        )
        reps = [load(run / "private" / f"p{i}.json") for i in (1, 2)]
        if any(r is None for r in reps):
            lines.append("FAIL: a gate report is missing (private/p1.json, private/p2.json)")
        else:
            bad: list[str] = []
            for i, (rep, names) in enumerate(
                zip(reps, (ref["check_names_p1"], ref["check_names_p2"])), 1
            ):
                assert rep is not None
                gated = [c for c in rep["checks"] if c.get("gated", True)]
                for c in rep["checks"]:
                    tag = (
                        "PASS"
                        if c["pass"]
                        else ("FAIL" if c.get("gated", True) else "reported-False")
                    )
                    lines.append(f"  p{i} [{tag}] {c['name']}")
                bad += [f"p{i}:{c['name']}" for c in gated if not c["pass"]]
                got = [c["name"] for c in rep["checks"]]
                if got != names:
                    lines.append(
                        f"  FINDING: p{i} check names differ: {sorted(set(got) ^ set(names))}"
                    )
                    bad.append(f"p{i}:names")
            p1 = reps[0]
            assert p1 is not None
            spec_equal = p1["digests"]["spec"] == ref["spec_digest"]
            lines.append(
                f"  [{'PASS' if spec_equal else 'FAIL'}] spec digest equals B200 "
                "(same pinned VAE files and decode spec)"
            )
            counts = next(
                c for c in p1["checks"] if c["name"] == "frame_counts_follow_released_rule"
            )["counts"]
            counts_equal = counts == ref["frame_counts"]
            lines.append(
                f"  [{'PASS' if counts_equal else 'FAIL'}] frame counts {counts} "
                f"equal B200 {ref['frame_counts']}"
            )
            whole = next(
                c for c in p1["checks"] if c["name"] == "whole_decode_equals_chunked_decode"
            )["pass"]
            lines.append(
                f"  reported: whole decode equals chunked decode: {whole} "
                f"(B200 {ref['whole_equals_chunked']})"
            )
            lines.append(
                f"device {p1['device']} cc {p1['capability']}; torch {p1['torch']}; "
                f"{p1['seconds']:.0f} s (process 1)"
            )
            ok = rc and not bad and spec_equal and counts_equal
            lines.append("frame / PCM / manifest hashes are not compared with B200 and not printed")
            summary.update(
                device=p1["device"],
                capability=p1["capability"],
                torch=p1["torch"],
                checks={
                    f"p{i}": [
                        {"name": c["name"], "pass": c["pass"], "gated": c.get("gated", True)}
                        for c in r["checks"]
                    ]
                    for i, r in enumerate(reps, 1)
                },  # type: ignore[index]
                spec_digest_equals_b200=spec_equal,
                frame_counts=counts,
                whole_decode_equals_chunked=whole,
            )
    except (KeyError, ValueError, TypeError, OSError, StopIteration) as exc:
        lines.append(f"FAIL: could not read the results ({type(exc).__name__}: {exc})")
        ok = False
    summary["pass"] = ok
    (run / "out").mkdir(exist_ok=True)
    (run / "out" / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    for line in lines:
        print(line)
    print(f"STAGE g43 {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
