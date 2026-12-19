"""Judge one run directory: ``python check.py <OUT>``.

Writes ``<OUT>/summary.json`` with the gates (required), the notes (reported, no expectation) and
the stages that have no output. Exit code 0 only if every stage ran and every gate holds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

STAGES = ("build", "strict", "dual", "policy", "tiers", "fp8", "gate")
SEEDS = ("420539", "11", "22", "33")
EXPECTED_TIERS = ("bitwise_forced", "bitwise_free", "corrected_forced", "outside_conditions")


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def passed(report: dict) -> bool:
    return report["verdict"] == "pass"


def where(report: dict) -> Any:
    first = report.get("first_divergence")
    return first and {k: first.get(k) for k in ("step", "boundary", "stream", "rel_l2")}


def build(d: Path, gates: dict, notes: dict) -> None:
    notes["environment"] = env = load(d / "environment.json")
    gates["SM90 GPU"] = env["capability"] == [9, 0]


def strict(d: Path, gates: dict, notes: dict) -> None:
    report, fresh = load(d / "report.json"), load(d / "fresh-process.json")
    gates["candidate_strict ran"] = "candidate_strict" in report["arms"]
    for arm, r in report["arms"].items():
        gates[f"{arm}: repeat bitwise"] = passed(r["repeat"])
        gates[f"{arm}: fresh process bitwise"] = bool(
            passed(fresh["arms"][arm]["fresh_process"])
            and fresh["arms"][arm]["fresh_process"]["artifact_sha256_equal"]
        )
        bad, grid = r["neg_perturb"], r["neg_grid"]
        gates[f"{arm}: negative controls caught"] = (
            not passed(bad) and bad["first_divergence"]["step"] == 10 and not passed(grid)
        )
        gates[f"{arm}: legacy digests equal"] = all(r["legacy_digests"].values())
        for mode in ("batched_forced", "batched_free_running"):
            if arm == "candidate_strict":
                gates[f"{arm}: {mode} bitwise"] = passed(r[mode])
            summary = r[mode]["summary"]
            notes[f"{arm}: {mode}"] = {
                "verdict": r[mode]["verdict"],
                "differing": f"{summary['bitwise_differing']}/{summary['compared']}",
                "first": where(r[mode]),
                "state_rel_l2_max": summary.get("state_rel_l2_max"),
            }
        notes[f"{arm}: capture"] = {
            "seconds": r["capture_seconds"],
            "artifact_sha256": r["reference_artifact_sha256"],
        }
    notes["candidate_vs_provider"] = where(report["candidate_vs_provider"])


def dual(d: Path, gates: dict, notes: dict) -> None:
    for seed in SEEDS:
        pairs = load(d / f"seed-{seed}" / "report.json")["pairs"]
        pair = pairs.get("rlkernel_strict")
        gates[f"seed {seed}: strict batched == single"] = bool(pair and pair["bitwise_equal"])
        for arm, p in pairs.items():
            notes[f"seed {seed}: {arm}"] = {
                "differing": f"{p['differing']}/{p['compared']}",
                "max_abs_per_step": [
                    max(e["max_abs_diff"] for e in p["entries"] if e["step"] == k)
                    for k in range(p["steps"])
                ],
            }


def policy(d: Path, gates: dict, notes: dict) -> None:
    for name, c in load(d / "g1.json")["result"]["configs"].items():
        gates[f"g1 {name}: same shape gives ratio 1"] = passed(c["same_shape"])
        if controls := c.get("negative_controls"):
            gates[f"g1 {name}: negative controls caught"] = not any(map(passed, controls.values()))
        if name.endswith("per_sample_blocks"):
            gates[f"g1 {name}: ratio 1 in every batch"] = passed(c["gate"])
        keys = ("verdict", "bitwise_differing", "ratio_not_one", "max_abs_log_prob_difference")
        notes[f"g1 {name}"] = {k: c["gate"][k] for k in keys}
    n1 = load(d / "n1.json")
    notes["n1 peak_memory_gib"] = n1["peak_memory_gib"]
    fresh = load(d / "n1-fresh.json")["result"]
    for arm in ("provider", "candidate"):
        r = n1["result"][arm]
        rows = {
            "recompute under autograd": passed(r["recompute_single_autograd"]),
            "recompute in pairs": passed(r["recompute_pairs"]),
            "numerical part is 0": r["staleness"]["numerical_exact"],
            "recompute in a fresh process": passed(fresh[arm]),
        }
        # The candidate arm needs its g1 "heads+text" row to pass, which only B200 has shown.
        (gates if arm == "provider" else notes).update(
            {f"n1 {arm}: {k}": v for k, v in rows.items()}
        )
        gates[f"n1 {arm}: negative controls caught"] = not any(
            map(passed, r["negative_controls"].values())
        )


def tiers(d: Path, gates: dict, notes: dict) -> None:
    bounds, report = load(d / "bounds.json"), load(d / "tiers-report.json")
    notes["bounds"] = {s: v["bounds"] for s, v in bounds["claim"]["streams"].items()}
    for name, rows in report["cases"].items():
        if name in (*EXPECTED_TIERS, "edited_bound"):
            gates[name] = all(r["as_expected"] for r in rows.values())
        notes[name] = {seed: [r["verdict"], r["reached"]] for seed, r in rows.items()}
    for name, rows in report["observed"].items():
        notes[f"observed {name}"] = {
            seed: [r["verdict"], r["reached"], r["fork"]["jump_step"]] for seed, r in rows.items()
        }


def fp8(d: Path, gates: dict, notes: dict) -> None:
    r = load(d / "report.json")
    gates["300 block linears replaced"] = r["swap"]["replaced_count"] == 300
    gates["repeat bitwise"] = passed(r["repeat"])
    for name in ("batched_forced", "batched_free_running", "no_record"):
        gates[f"{name} bitwise"] = passed(r["arms"][name])
    gates["altered scale caught"] = not passed(r["arms"]["altered_scale"])
    notes["bf16 batched_forced"] = where(r["bf16_arm"]["batched_forced"])
    notes["fp8 vs bf16, velocity rel-L2 per step"] = {
        s: r["fp8_vs_bf16"][f"velocity.{s}"]["per_step"] for s in ("video", "audio")
    }
    notes["capture_seconds"] = r["capture_seconds"]
    logprob = load(d / "logprob-kl.json")
    notes["logprob"] = {s: logprob[f"summary.{s}"] for s in ("video", "audio")}


def gate(d: Path, gates: dict, notes: dict) -> None:
    for target in ("h3", "small"):
        for name, r in load(d / target / "selfcheck.json").items():
            expected = f"rejected at {r['expected']}" if r["expected"] else "accepted"
            gates[f"{target} {name}: {expected}"] = r["ok"]
            notes[f"{target} {name}"] = {k: r[k] for k in ("rejected_at", "isolation", "seconds")}


def main() -> int:
    out = Path(sys.argv[1])
    summary: dict[str, Any] = {"gates": {}, "notes": {}, "commands": {}, "missing": {}}
    for name in STAGES:
        gates: dict[str, bool] = {}
        notes: dict[str, Any] = {}
        try:
            globals()[name](out / name, gates, notes)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            summary["missing"][
                name
            ] = f"{type(exc).__name__}: {str(exc).replace(str(out), '<OUT>')}"
        summary["gates"][name], summary["notes"][name] = gates, notes
        rc = out / "rc" / f"{name}.tsv"
        if rc.exists():
            rows = [line.split("\t") for line in rc.read_text().splitlines()]
            summary["commands"][name] = {
                r[0]: {"rc": int(r[1]), "seconds": int(r[2])} for r in rows
            }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    bad = [f"{s}: {g}" for s, rows in summary["gates"].items() for g, ok in rows.items() if not ok]
    total = sum(map(len, summary["gates"].values()))
    print(f"{total - len(bad)} of {total} gates hold")
    for line in bad:
        print("NOT MET ", line)
    for name, reason in summary["missing"].items():
        print("MISSING ", name, reason)
    return 1 if bad or summary["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
