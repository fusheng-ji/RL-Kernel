# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""#872 task 25 R3 control: compare R3 on and off per seed and MoE arm.

Reads ``<root>/s<seed>/<moe>-<r3>/{stats.jsonl,verdict.json}`` (stage ``H3R``) and writes
``<root>/compare.json`` and ``<root>/compare.md``.

Per seed and MoE arm (native, strict), for R3 on and R3 off: the verdict, and per step the
rollout/train log-prob statistics that ``compute_logp`` logs in both modes
(``rollout_train_logp_abs_diff``, ``rollout_train_k3_kl``, ``rollout_train_extreme_frac_tau2``),
the token count and the task reward.

Step 1 is the paired comparison: both runs of a seed start from the same weights and the same
prompts, so the only intended difference is whether training replays the rollout's routes.
``same_rollout_step1`` records whether the step-1 rollouts look identical (equal valid-token
count and task reward); vLLM sampling with a fixed seed usually gives the same tokens, but this
is not guaranteed across runs. Later steps are recorded too, but the weights have moved by then,
so they are not paired.

Decision rule, per MoE arm: "R3 lowers the step-1 rollout/train mismatch" holds if the step-1
``rollout_train_logp_abs_diff`` avg is lower with R3 on than off in every seed; "does not
lower" if it is lower with R3 off in every seed; "mixed" otherwise. Only seeds whose on and off
verdicts both pass count; fewer valid seeds than requested gives "incomplete".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

METRICS = {
    "logp_abs_diff": "compute_logp/r3/rollout_train_logp_abs_diff/avg",
    "k3_kl": "compute_logp/r3/rollout_train_k3_kl/avg",
    "extreme_frac_tau2": "compute_logp/r3/rollout_train_extreme_frac_tau2/avg",
    "n_valid_tokens": "compute_logp/r3/n_valid_tokens",
    "task_reward": "ppo_actor/task_reward/avg",
}


def run_record(path: Path) -> dict[str, Any]:
    stats = path / "stats.jsonl"
    verdict = path / "verdict.json"
    rows = [json.loads(x) for x in stats.read_text().splitlines()] if stats.exists() else []
    return {
        "pass": json.loads(verdict.read_text())["pass"] if verdict.exists() else False,
        "steps": [{name: row.get(key) for name, key in METRICS.items()} for row in rows],
    }


def compare(root: Path, seeds: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {"seeds": {}, "decision": {}}
    for seed in seeds:
        per_moe = {}
        for moe in ("native", "strict"):
            on = run_record(root / f"s{seed}" / f"{moe}-on")
            off = run_record(root / f"s{seed}" / f"{moe}-off")
            pair: dict[str, Any] = {"on": on, "off": off, "valid": on["pass"] and off["pass"]}
            if on["steps"] and off["steps"]:
                a, b = on["steps"][0], off["steps"][0]
                pair["step1"] = {
                    "logp_abs_diff_on": a["logp_abs_diff"],
                    "logp_abs_diff_off": b["logp_abs_diff"],
                    "off_over_on": (
                        b["logp_abs_diff"] / a["logp_abs_diff"]
                        if a["logp_abs_diff"] and b["logp_abs_diff"] is not None
                        else None
                    ),
                    "same_rollout_step1": a["n_valid_tokens"] == b["n_valid_tokens"]
                    and a["task_reward"] == b["task_reward"],
                }
            per_moe[moe] = pair
        out["seeds"][str(seed)] = per_moe
    for moe in ("native", "strict"):
        pairs = [out["seeds"][str(s)][moe] for s in seeds]
        valid = [
            p
            for p in pairs
            if p["valid"]
            and p.get("step1")
            and p["step1"]["logp_abs_diff_on"] is not None
            and p["step1"]["logp_abs_diff_off"] is not None
        ]
        lower = [p["step1"]["logp_abs_diff_on"] < p["step1"]["logp_abs_diff_off"] for p in valid]
        if len(valid) < len(seeds):
            verdict = "incomplete"
        elif all(lower):
            verdict = "R3 lowers the step-1 rollout/train mismatch"
        elif not any(lower):
            verdict = "R3 does not lower the step-1 rollout/train mismatch"
        else:
            verdict = "mixed"
        out["decision"][moe] = {"valid_seeds": len(valid), "on_lower": lower, "verdict": verdict}
    return out


def fmt(x: Any) -> str:
    return "-" if x is None else (f"{x:.5f}" if isinstance(x, float) else str(x))


def markdown(result: dict[str, Any]) -> str:
    lines = [
        "| seed | MoE | verdict on / off | step-1 logp abs diff, on | off | off / on "
        "| same step-1 rollout |",
        "|---|---|---|---|---|---|---|",
    ]
    for seed, per_moe in result["seeds"].items():
        for moe, p in per_moe.items():
            s1 = p.get("step1", {})
            lines.append(
                f"| {seed} | {moe} | {p['on']['pass']} / {p['off']['pass']} | "
                f"{fmt(s1.get('logp_abs_diff_on'))} | {fmt(s1.get('logp_abs_diff_off'))} | "
                f"{fmt(s1.get('off_over_on'))} | {s1.get('same_rollout_step1', '-')} |"
            )
    lines.append("")
    for moe, d in result["decision"].items():
        lines.append(
            f"- {moe}: {d['verdict']} (valid seeds {d['valid_seeds']}, on lower {d['on_lower']})"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2, 3])
    args = parser.parse_args()
    result = compare(args.root, args.seeds)
    (args.root / "compare.json").write_text(json.dumps(result, indent=1) + "\n")
    (args.root / "compare.md").write_text(markdown(result))
    sys.stdout.write(markdown(result))
    return 0


if __name__ == "__main__":
    os.umask(0o022)
    sys.exit(main())
