"""Verdict of a Vidu S3 trajectory-contract stage.

    check.py w0|c0 <run> --reference <b200-reference.json>

w0: the fetch exited 0. c0 (each ``GATE`` line prints PASS or FAIL): the weights verify; the unit
tests pass; the contract run and the fresh-process run exit 0 on compute capability 9.0 with all
24 of 24 blocks and nothing NOT RUN; for each arm (``golden``, ``strict``): the repeat and both
training replays (forced, free-running) pass with zero bitwise differences and no cache rebuild,
the one-ulp perturbation is caught at exactly the declared step, the changed timesteps and seed
are input mismatches, every step and noise draw equals ``streaming.rollout``, and the
fresh-process re-capture has the same artifact hash. Capture seconds, peak memory and the
strict-vs-golden metrics are NOTE lines, never gated. Exit code 0 whatever the verdict.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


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
    if a.stage == "w0":
        gate("fetch_rc0", "fetch rc=0" in rcs)
        print(f"STAGE w0 {'PASS' if ok else 'FAIL'}")
        return 0
    ref = json.loads(a.reference.read_text())
    gate("weights_verified", "weights-verify rc=0" in rcs)
    gate("pytest_rc0", "pytest rc=0" in rcs)
    log = (a.run / "pytest.log").read_text() if (a.run / "pytest.log").exists() else ""
    m = re.search(r"(\d+) passed", log)
    gate(
        "pytest_count", bool(m) and int(m.group(1)) >= ref["pytest_passed"], m.group(0) if m else ""
    )
    gate("contract_rc0", "contract rc=0" in rcs)
    gate("fresh_rc0", "fresh rc=0" in rcs)

    def load(name: str) -> dict | None:
        p = a.run / name
        return json.loads(p.read_text()) if p.exists() else None

    r, f = load("report.json"), load("fresh-process.json")
    gate("report_exists", r is not None)
    gate("fresh_report_exists", f is not None)
    if r is not None:
        gate("sm90", r["device"]["capability"] == [9, 0], r["device"]["name"])
        gate("all_layers", r["full_model"] and r["layers_loaded"] == 24, f"{r['layers_loaded']}/24")
        gate("nothing_not_run", not r["not_run"], "; ".join(r["not_run"]))
        for arm in ref["arms"]:
            e = r["arms"].get(arm)
            gate(f"{arm}.present", e is not None)
            if e is None:
                continue
            n = e["num_steps"]
            gate(f"{arm}.num_steps", n == ref["num_steps"], str(n))
            for k in ("repeat", "replay_forced", "replay_free_running"):
                s = e[k].get("summary") or {}
                gate(
                    f"{arm}.{k}",
                    e[k]["verdict"] == "pass" and s.get("bitwise_differing") == 0,
                    f"{s.get('bitwise_differing')}/{s.get('compared')} differ",
                )
            for k in ("replay_forced", "replay_free_running"):
                gate(f"{arm}.{k}.no_rebuild", e[k].get("cache_rebuilds") == 0)
            fd = e["neg_perturb"].get("first_divergence") or {}
            gate(
                f"{arm}.neg_perturb",
                e["neg_perturb"]["verdict"] == "fail"
                and fd.get("step") == ref["perturb_step"]
                and fd.get("boundary") == "velocity",
                f"step {fd.get('step')}",
            )
            gate(
                f"{arm}.neg_timesteps",
                "input mismatch: solver differs" in e["neg_timesteps"]["reasons"],
            )
            gate(
                f"{arm}.neg_seed",
                any(
                    x.startswith("input mismatch: random draws differ")
                    for x in e["neg_seed"]["reasons"]
                ),
            )
            eq = e["rollout_equivalence"]
            gate(
                f"{arm}.rollout_equivalence",
                eq["pass"]
                and eq["compared_steps"] == n
                and eq["compared_noise_draws"] == ref["noise_draws"],
                f"{len(eq['mismatches'])} mismatches",
            )
            b200 = ref["capture_seconds"][arm]
            print(f"NOTE {arm}.capture_seconds {e['capture_seconds']:.2f} (B200 {b200})")
        if f is not None:
            for arm in ref["arms"]:
                fp = (f["arms"].get(arm) or {}).get("fresh_process") or {}
                gate(
                    f"{arm}.fresh_process",
                    fp.get("artifact_sha256_equal") is True and fp.get("verdict") == "pass",
                )
        sg = r.get("strict_vs_golden") or {}
        fd = sg.get("first_divergence") or {}
        state = (sg.get("summary") or {}).get("state_rel_l2_max")
        print(
            f"NOTE strict_vs_golden first step {fd.get('step')} velocity rel_l2 {fd.get('rel_l2')} "
            f"state max {state} (B200 {ref['strict_vs_golden']})"
        )
        print(f"NOTE peak_memory_gib {r['peak_memory_gib']:.1f} (B200 {ref['peak_memory_gib']})")
    print(f"STAGE c0 {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
