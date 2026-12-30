"""Verdict of the re-times: is native AReaL (B0) on this tree as fast as in pilot a?

The rule was fixed before the runs. For updates 2-30, take B0's time per generated token (update
time without saving and evaluation, divided by the update's generated tokens), and divide it by the
same update of pilot a's seed-1 B0. If the mean of these 29 ratios is outside [0.95, 1.05], the
speed changed. There is no interval test: update times are autocorrelated and 29 are few.
B1's re-time must pass the strict gate; if it fails, that is reported, not rerun.

  KEEP      B0's mean ratio is inside the band
  RERUN     it is outside
  NO_RESULT B0's re-time is missing, not TRUSTED, or not pilot a's configuration

B1's status and its time against B0 are reported beside this and do not change the verdict. The
same holds for B1-nocache: B1 without the cached cuBLASLt GEMM (RL_KERNEL_DET_GEMM_LT_CACHE=0),
timed against the B1 of the same allocation.

usage: python3 t19r_verdict.py OUT_DIR              writes retime.json and retime.md there;
                                                    exit 0 KEEP, 10 RERUN, 1 NO_RESULT
       python3 t19r_verdict.py --spec RUN_DIR ARM   only compare run_spec.json with pilot a's
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

LOW, HIGH = 0.95, 1.05
UPDATES = 30
COMPARED = range(2, UPDATES + 1)
REFERENCE = Path(__file__).resolve().parent / "pilot_a_reference.json"
# Names and paths of the run, and its length. `deviations_from_protocol` must be exactly the length.
SPEC_MAY_DIFFER = {"run_id", "steps", "model", "train_data", "deviations_from_protocol"}
PHASES = ("rollout", "recompute_logp", "train_step", "update_weights")
NOCACHE = "B1-nocache"
# What a variant sets on top of its arm; anything else is a problem.
EXTRA_ENV = {NOCACHE: {"RL_KERNEL_DET_GEMM_LT_CACHE": "0"}}
# The four published launches of B0 differ from each other by up to this much over updates 2-30.
NOISE = 0.03


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def rows_of(record: dict) -> dict[int, dict]:
    """Update -> seconds (without save and evaluation), tokens and phase seconds."""

    return {
        int(step["updates"]): {
            "seconds": float(step["duration_s"]) - float(step.get("excluded_s") or 0.0),
            "tokens": float(step.get("generated_tokens") or 0.0),
            **{name: float(step["timeperf"][name]) for name in PHASES},
        }
        for step in record.get("steps") or []
    }


def spec_problems(spec: dict | None, reference: dict, extra_env: dict | None = None) -> list[str]:
    if spec is None:
        return ["run_spec.json missing"]
    deviations: dict = {"steps": UPDATES}
    if extra_env:
        reference = {**reference, "extra_env": extra_env}
        deviations["extra_env"] = extra_env
    out = [
        f"{key}: {spec.get(key)!r} (pilot a: {reference.get(key)!r})"
        for key in sorted((set(spec) | set(reference)) - SPEC_MAY_DIFFER)
        if spec.get(key) != reference.get(key)
    ]
    if spec.get("deviations_from_protocol") != deviations:
        out.append(f"deviations_from_protocol: {spec.get('deviations_from_protocol')!r}")
    if spec.get("steps") != UPDATES:
        out.append(f"steps: {spec.get('steps')!r}")
    return out


def compare(mine: dict[int, dict], base: dict[int, dict]) -> dict:
    """Paired ratios mine/base over updates 2-30, or the updates that cannot be paired."""

    bad = [
        update
        for update in COMPARED
        for rows in (mine, base)
        if not (
            update in rows
            and math.isfinite(rows[update]["seconds"])
            and rows[update]["seconds"] > 0
            and rows[update]["tokens"] > 0
        )
    ]
    if bad:
        return {"unusable_updates": sorted(set(bad))}
    per_token = {
        update: (mine[update]["seconds"] / mine[update]["tokens"])
        / (base[update]["seconds"] / base[update]["tokens"])
        for update in COMPARED
    }
    values = sorted(per_token.values())

    def total(rows, name):
        return sum(rows[update][name] for update in COMPARED)

    time_ratio = total(mine, "seconds") / total(base, "seconds")
    token_ratio = total(mine, "tokens") / total(base, "tokens")
    return {
        "mean_ratio": sum(values) / len(values),
        "median_ratio": values[len(values) // 2],
        "min_ratio": values[0],
        "max_ratio": values[-1],
        "per_update": per_token,
        "ratio_of_totals": time_ratio / token_ratio,
        "time_ratio_total": time_ratio,
        "token_ratio_total": token_ratio,
        "phase_ratio_total": {
            name: total(mine, name) / total(base, name) for name in PHASES if total(base, name)
        },
        "phase_per_token": {
            name: total(mine, name) / total(base, name) / token_ratio
            for name in PHASES
            if total(base, name)
        },
    }


def arm_result(out: Path, label: str, reference: dict) -> tuple[list[str], dict[int, dict]]:
    run, arm = out / "runs" / label, label.partition("-")[0]
    record, check = _json(run / "run_record.json"), _json(run / "check.json")
    if record is None or check is None:
        return ["no finished run"], {}
    problems = [] if check.get("verdict") == "TRUSTED" else [f"check.json: {check.get('problems')}"]
    if record.get("arm") != arm or record.get("status") != "completed":
        problems.append(f"record: arm {record.get('arm')}, status {record.get('status')}")
    problems += spec_problems(
        _json(run / "run_spec.json"), reference["runs"][arm]["spec"], EXTRA_ENV.get(label)
    )
    return problems, rows_of(record)


def judge(out: Path) -> dict:
    reference = _json(REFERENCE)
    pilot = {
        arm: {int(update): row for update, row in run["updates"].items()}
        for arm, run in reference["runs"].items()
    }
    problems, rows = {}, {}
    for arm in ("B0", "B1", NOCACHE):
        problems[arm], rows[arm] = arm_result(out, arm, reference)
    comparisons = {
        "B0_retime_vs_pilot_a_B0": compare(rows["B0"], pilot["B0"]),
        "B1_retime_vs_pilot_a_B1": compare(rows["B1"], pilot["B1"]),
        "B1_retime_vs_B0_retime": compare(rows["B1"], rows["B0"]),
        "pilot_a_B1_vs_pilot_a_B0": compare(pilot["B1"], pilot["B0"]),
        f"{NOCACHE}_retime_vs_B1_retime": compare(rows[NOCACHE], rows["B1"]),
        f"{NOCACHE}_retime_vs_B0_retime": compare(rows[NOCACHE], rows["B0"]),
    }
    judged = comparisons["B0_retime_vs_pilot_a_B0"]
    if "mean_ratio" not in judged and not problems["B0"]:
        problems["B0"].append(f"unusable updates {judged['unusable_updates']}")
    if problems["B0"]:
        verdict = "NO_RESULT"
    else:
        verdict = "KEEP" if LOW <= judged["mean_ratio"] <= HIGH else "RERUN"
    gates = {
        arm: (_json(out / "runs" / arm / "consistency.json") or {}).get("verdict")
        for arm in ("B1", NOCACHE)
    }
    return {
        "verdict": verdict,
        "band": [LOW, HIGH],
        "updates": [COMPARED[0], COMPARED[-1]],
        "problems": problems,
        "b1_strict_gate": gates["B1"],
        "b1_nocache_strict_gate": gates[NOCACHE],
        "comparisons": comparisons,
        "reference": {k: v for k, v in reference.items() if k != "runs"},
    }


MEANING = {
    "KEEP": "native AReaL is as fast here as in pilot a",
    "RERUN": "native AReaL's speed differs from pilot a's",
    "NO_RESULT": "B0's re-time cannot be judged; see the problems",
}


def markdown(result: dict) -> str:
    lines = [
        f"**{result['verdict']}**: {MEANING[result['verdict']]}.",
        "",
        "Time per generated token, updates 2-30, paired by update:",
        "",
        "| comparison | mean ratio | median | min-max | ratio of totals | time | tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in result["comparisons"].items():
        label = name.replace("_", " ")
        if "mean_ratio" not in item:
            lines.append(f"| {label} | not available | | | | | |")
            continue
        lines.append(
            f"| {label} | {item['mean_ratio']:.3f} | {item['median_ratio']:.3f} "
            f"| {item['min_ratio']:.3f}-{item['max_ratio']:.3f} "
            f"| {item['ratio_of_totals']:.3f} | {item['time_ratio_total']:.3f} "
            f"| {item['token_ratio_total']:.3f} |"
        )
    lines += [
        "",
        f"Only the first row's mean ratio is judged, against [{LOW}, {HIGH}].",
        f"Strict gate: B1 {result['b1_strict_gate'] or 'no result'}, "
        f"{NOCACHE} {result['b1_nocache_strict_gate'] or 'no result'}.",
    ]
    uncached = result["comparisons"][f"{NOCACHE}_retime_vs_B1_retime"]
    if "mean_ratio" in uncached:
        ratios = uncached["phase_per_token"]
        phases = ", ".join(f"{name} {ratios[name]:.3f}" for name in PHASES[:3] if name in ratios)
        lines += [
            f"{NOCACHE} against B1 per phase, time per token (ratio of totals): {phases}.",
            f"This is one pair of runs. Published launches of B0 differ by up to {NOISE:.0%}, "
            "so a smaller difference is no result.",
        ]
    for arm, found in result["problems"].items():
        lines += [f"- {arm}: {line}" for line in found]
    return "\n".join(lines) + "\n"


def main() -> int:
    if sys.argv[1] == "--spec":
        run, arm = Path(sys.argv[2]), sys.argv[3]
        spec = _json(REFERENCE)["runs"][arm.partition("-")[0]]["spec"]
        found = spec_problems(_json(run / "run_spec.json"), spec, EXTRA_ENV.get(arm))
        same = "EQUAL" + (" but for the variable it sets" if arm in EXTRA_ENV else "")
        print(f"{arm} spec against pilot a: {same if not found else 'DIFFERENT'}")
        for line in found:
            print(f"  {line}")
        return 1 if found else 0
    out = Path(sys.argv[1])
    result = judge(out)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    (out / "retime.json").write_text(text, encoding="utf-8")
    (out / "retime.md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))
    return {"KEEP": 0, "RERUN": 10}.get(result["verdict"], 1)


if __name__ == "__main__":
    sys.exit(main())
