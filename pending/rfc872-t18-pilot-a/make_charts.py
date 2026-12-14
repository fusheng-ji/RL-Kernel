# SPDX-License-Identifier: Apache-2.0
"""Charts for the task 18 PR (RFC #872, pilot a), computed with the PR's own code.

Run from an RL-Kernel checkout of the PR branch (or with it on ``PYTHONPATH``):

    python make_charts.py --out charts/ [--preflight preflight_counts.json]

1. ``t18-gate-round1.png``: what the strict zero-mismatch gate checks, on the round-1 H100 async
   runs (test fixtures): the share of same-version tokens whose training and rollout logp differ,
   per update, fused native vs strict; ``consistency_gate.evaluate`` gives the totals and verdicts.
2. ``t18-step-breakdown-round1.png``: the pilot-a report's step-time breakdown
   (``pilot_a_report.step_breakdown``) on the same two runs, B1/B0 per phase. A preview of the
   report's output on 10-update GSM8K runs; not pilot-a data.
3. ``t18-matched-controls.png``: keys the matched-controls preflight compared per protocol control
   for B1 (t18 handoff tree) against B0 (t17 handoff tree) with the real prototype launcher, AReaL
   b7ae403 and the task 17 data manifest, on CPU (``preflight_counts.json``).

With ``--results DIR`` (the pilot-a report directory of the H100 results, ``reports/pilot_a``),
from the report's own outputs (``per_eval.csv``, ``per_step.csv``, ``pilot_a.json``):

4. ``t18-pilot-a-heldout.png``: held-out scores of B0 and B1 against updates, generated tokens,
   wall-clock and GPU-hours, with the protocol's targets.
5. ``t18-pilot-a-step-breakdown.png``: the steady-state step-time breakdown of the pilot runs.
6. ``t18-pilot-a-gate-staleness.png``: same-version mismatch rate per update and realized
   staleness of the pilot runs.

With ``--seed2 DIR`` as well (seed 2's ``reports/pilot_a``, the protocol's multi-seed check):

7. ``t18-pilot-a-two-seed.png``: MATH-500 of both seeds against updates on seed 1's frozen targets;
   B1/B0 time to target per seed with the one-evaluation grid range (``protocol``'s sustained rule);
   B1/B0 cost per update and per generated token per seed.

With ``--seed3 DIR`` as well (seed 3's ``reports/pilot_a``, the multi-seed check's other seed):

8. ``t18-pilot-a-three-seed.png``: MATH-500 per seed against updates on seed 1's frozen targets;
   B1/B0 time to target per seed with the one-evaluation grid range; B1/B0 cost per update and
   per generated token; generated tokens per update per arm and seed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import rl_engine  # noqa: E402
from rl_engine.integrations.orchestrators.areal.experiments import protocol  # noqa: E402
from rl_engine.integrations.orchestrators.areal.experiments.outcome import (  # noqa: E402
    capture,
    consistency_gate,
    pilot_a_report,
)

REPO = Path(rl_engine.__file__).resolve().parents[1]
ROUND1 = REPO / "tests/integrations/orchestrators/areal/outcome/fixtures/round1"
B0_RUN, B1_RUN = "Y3-async-native-fused", "Y2-async-rlk-round1"
SOURCE_NOTE = (
    "Qwen3-8B, GSM8K, batch 32 x 4, async (max offpolicyness 1), Megatron TP4 + vLLM TP4 on "
    "2 x 4 H100, 10 updates; round-1 H100 re-run stats (test fixtures)"
)

# Reference palette (dataviz skill), light mode; the same arm colours as the task 17 charts.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
COLOR = {"B0": "#2a78d6", "B1": "#eb6834"}
LABEL = {"B0": "B0 native, fused kernels", "B1": "B1 strict (RL-Kernel round 1)"}
AQUA = "#1baf7a"
MUTED = "#b9b8b1"
WIDTH_IN, DPI = 12.3, 130  # ~1600 px


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12.5,
            "axes.titlelocation": "left",
            "axes.labelsize": 10.5,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "legend.frameon": False,
            "font.size": 10.5,
        }
    )


def _note(fig: Any, text: str, width: int = 170) -> None:
    import textwrap

    lines = [line for part in text.split("\n") for line in textwrap.wrap(part, width)]
    fig.text(0.01, 0.01, "\n".join(lines), ha="left", va="bottom", fontsize=9, color=INK_2)


def _rows(name: str) -> list[dict[str, Any]]:
    return capture.read_stats(ROUND1 / name / "stats.jsonl")


def _record(name: str) -> dict[str, Any]:
    run = ROUND1 / name
    return capture.capture(run, stats_path=run / "stats.jsonl", run_json=run / "run.json")


# 1 -------------------------------------------------------------------------------------------


def gate_chart(out: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    per_update: dict[str, dict[int, tuple[float, float]]] = {}
    for arm, name in (("B0", B0_RUN), ("B1", B1_RUN)):
        rows = _rows(name)
        result = consistency_gate.evaluate(rows, expect="strict")
        summary[arm] = {
            k: result[k]
            for k in ("verdict", "same_version_tokens", "same_version_mismatch",
                      "same_version_mismatch_rate", "first_mismatch_update",
                      "updates_with_same_version_tokens", "stale_mismatch_rate")
        }  # fmt: skip
        per_update[arm] = {}
        for row in rows:
            counts = consistency_gate.row_counts(row["stats"])
            same = counts["same_version_tokens"] or 0.0
            if same:
                per_update[arm][int(row["global_step"]) + 1] = (
                    same,
                    (counts["same_version_mismatch"] or 0.0) / same,
                )
    updates = sorted(set(per_update["B0"]) | set(per_update["B1"]))
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 5.4))
    width, gap = 0.36, 0.04
    for i, arm in enumerate(("B0", "B1")):
        for j, u in enumerate(updates):
            if u not in per_update[arm]:
                continue
            _, rate = per_update[arm][u]
            x = j + (i - 0.5) * (width + gap)
            ax.bar(x, rate * 100, width, color=COLOR[arm], zorder=2)
            if not rate:  # a zero bar is invisible: mark the arm at the baseline
                ax.plot([x - width / 2, x + width / 2], [0.4, 0.4], color=COLOR[arm], lw=4,
                        solid_capstyle="round", zorder=3)  # fmt: skip
            text = f"{rate * 100:.1f} %" if rate else "0"
            ax.text(x, rate * 100 + 1.2, text, ha="center", va="bottom", fontsize=10,
                    color=INK if rate else INK_2)  # fmt: skip
    ax.set_xticks(range(len(updates)), [f"update {u}" for u in updates])
    ax.tick_params(axis="x", length=0, labelsize=10.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(updates) - 0.4)
    ax.set_ylabel("same-version tokens with train != rollout logp (%)")
    b0, b1 = summary["B0"], summary["B1"]
    ax.set_title(
        "Strict gate: fused native fails at update "
        f"{b0['first_mismatch_update']}; strict has 0 of {b1['same_version_tokens']:,.0f} "
        "same-version tokens differing"
    )
    ax.legend(
        handles=[
            Patch(color=COLOR["B0"], label=f"{LABEL['B0']}: {b0['verdict']} "
                  f"({b0['same_version_mismatch']:,.0f} of {b0['same_version_tokens']:,.0f})"),
            Patch(color=COLOR["B1"], label=f"{LABEL['B1']}: {b1['verdict']} "
                  f"(0 of {b1['same_version_tokens']:,.0f})"),
        ],
        loc="upper right",
    )  # fmt: skip
    _note(
        fig,
        "Updates with same-version tokens only: in async mode every other update is all lag-1 "
        "(policy lag, not numerical error, so not gated).\n"
        "Gate = consistency_gate.evaluate(expect='strict') on each run's stats. "
        + SOURCE_NOTE
        + ".",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "t18-gate-round1.png", dpi=DPI)
    plt.close(fig)
    return summary


# 2 -------------------------------------------------------------------------------------------

PHASE_LABEL = {
    "rollout": "rollout wait",
    "recompute_logp": "recompute logp",
    "compute_advantage": "advantage",
    "train_step": "train step",
    "update_weights": "weight update",
    "clear_batches": "clear batches",
    "other": "rest of the step",
    "step": "step (total)",
}


def breakdown_chart(out: Path) -> dict[str, Any]:
    b0 = pilot_a_report.step_breakdown(_record(B0_RUN))
    b1 = pilot_a_report.step_breakdown(_record(B1_RUN))
    _draw_breakdown(
        out / "t18-step-breakdown-round1.png", b0, b1,
        xlabel="steady-state seconds per update (mean of updates 2-10)",
        title="Step-time breakdown as the pilot-a report computes it (round-1 async runs, "
              "not pilot-a data)",
        note=SOURCE_NOTE + ".",
    )  # fmt: skip
    return {"B0": b0, "B1": b1}


def _draw_breakdown(path: Path, b0: dict, b1: dict, *, xlabel: str, title: str, note: str) -> None:
    phases = [p for p in (*pilot_a_report.PHASES, "other") if (b0.get(p) or 0) > 0.05
              or (b1.get(p) or 0) > 0.05] + ["step"]  # fmt: skip
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 5.8))
    height, gap = 0.36, 0.04
    top = max(b0["step"] or 0, b1["step"] or 0)
    for j, phase in enumerate(phases):
        y = len(phases) - 1 - j
        for i, (arm, data) in enumerate((("B0", b0), ("B1", b1))):
            value = data.get(phase) or 0.0
            yy = y + (0.5 - i) * (height + gap)
            ax.barh(yy, value, height, color=COLOR[arm], zorder=2)
            ax.text(value + top * 0.008, yy, f"{value:.2f} s", va="center", fontsize=9.5,
                    color=INK_2)  # fmt: skip
        ratio = (b1.get(phase) or 0) / (b0.get(phase) or 1)
        ax.text(top * 1.17, y, f"{ratio:.2f}x", va="center", ha="right", fontsize=11,
                fontweight="bold" if phase == "step" else "normal")  # fmt: skip
    ax.set_yticks(range(len(phases)), [PHASE_LABEL[p] for p in reversed(phases)])
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, top * 1.2)
    ax.text(top * 1.17, len(phases) - 0.35, "B1 / B0", ha="right", va="bottom", fontsize=10,
            color=INK_2)  # fmt: skip
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(handles=[Patch(color=COLOR[a], label=LABEL[a]) for a in ("B0", "B1")],
              loc="center", bbox_to_anchor=(0.62, 0.5))  # fmt: skip
    _note(
        fig,
        "pilot_a_report.step_breakdown: AReaL timeperf phases; "
        "'rest of the step' = step time minus "
        "the phases. In async mode rollout overlaps training, so the rollout row is the wait for "
        "the next batch.\n" + note,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# 3 -------------------------------------------------------------------------------------------

CONTROL_LABEL = {
    "checkpoint": "checkpoint",
    "data_order_and_split": "data order and split",
    "reward_and_grader": "reward and grader",
    "algorithm_and_hyperparameters": "algorithm and hyperparameters",
    "rollout_and_eval_sampling": "rollout and eval sampling",
    "optimizer": "optimizer",
    "effective_batch": "effective batch",
    "staleness_setting": "staleness setting",
    "hardware_and_layout": "hardware and layout",
    "software_revisions": "software revisions",
    "cuda_graph_mode": "CUDA graph mode",
    "protocol": "protocol",
    "other": "other config keys",
}


def matched_chart(out: Path, counts: dict[str, Any]) -> dict[str, Any]:
    controls = counts["controls"]
    order = [c for c in CONTROL_LABEL if c in controls]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 5.8))
    top = max(v["compared"] for v in controls.values())
    for j, name in enumerate(order):
        y = len(order) - 1 - j
        entry = controls[name]
        ax.barh(y, entry["compared"], 0.62, color=AQUA, zorder=2)
        status = "matched" if not entry["differences"] else f"{entry['differences']} differ"
        ax.text(entry["compared"] + top * 0.01, y, f"{entry['compared']}  {status}",
                va="center", fontsize=10, color=INK_2)  # fmt: skip
    ax.set_yticks(range(len(order)), [CONTROL_LABEL[c] for c in reversed(order)])
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, top * 1.25)
    ax.set_xlabel(
        "keys compared (run spec, AReaL config, revisions, data manifest, code fingerprints)"
    )
    total = sum(v["compared"] for v in controls.values())
    ax.set_title(f"B1 vs B0 preflight: {total} keys over the protocol's matched controls, "
                 "all equal")  # fmt: skip
    allowed = ", ".join(k.replace("revisions.", "") for k in counts["allowed_revision_differences"])
    _note(
        fig,
        f"Excluded as arm-only: {counts['arm_only_keys']['candidate']} keys of B1 (strict worker "
        f"environment, worker command, arm) and {counts['arm_only_keys']['reference']} of B0 "
        f"(fused-RoPE flag, observe mode, ...). Allowed by name: {allowed} (t18 tree = t17 tree + "
        "added files;\nthe _C hash is compared). pilot_a.py --preflight-only on CPU: B1 from the "
        "t18 handoff tree, B0 run_arm --dry-run from the t17 handoff tree, "
        "real prototype launcher, "
        "AReaL b7ae403 parser, task 17 data.",
    )
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(out / "t18-matched-controls.png", dpi=DPI)
    plt.close(fig)
    return {"total_keys": total, **counts}


# 4-6: pilot a on H100 ---------------------------------------------------------------------------

PILOT_NOTE = (
    "Pilot a on 2 x 4 H100: Qwen3-8B-Base, async GRPO (max offpolicyness 1), Megatron TP4 + vLLM "
    "TP4, seed 1, 300 updates, #906 protocol areal-dense-v0. B0 = task 17's run; B1 = this PR's "
    "run on the same tree, pins and data. One seed per arm."
)
BENCH_LABEL = {"math500": "MATH-500 (primary)", "aime2024": "AIME 2024", "gsm8k": "GSM8K"}


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def heldout_chart(out: Path, results: Path, report: dict[str, Any]) -> dict[str, Any]:
    rows = _csv(results / "per_eval.csv")
    axes_spec = (
        ("updates", "updates", 1.0),
        ("generated_tokens", "generated tokens (millions)", 1e-6),
        ("wall_clock_h", "wall-clock (h)", 1.0),
        ("gpu_hours", "GPU-hours", 1.0),
    )
    benches = ("math500", "aime2024", "gsm8k")
    fig, axes = plt.subplots(len(benches), len(axes_spec), figsize=(WIDTH_IN, 9.6), sharey="row")
    finals: dict[str, Any] = {}
    for i, bench in enumerate(benches):
        for arm in ("B0", "B1"):
            series = sorted(
                (r for r in rows if r["arm"] == arm and r["benchmark"] == bench),
                key=lambda r: int(r["updates"]),
            )
            finals.setdefault(bench, {})[arm] = report["arms"][arm]["final"][bench]
            for j, (key, _, scale) in enumerate(axes_spec):
                axes[i][j].plot(
                    [float(r[key]) * scale for r in series], [float(r["score"]) for r in series],
                    color=COLOR[arm], lw=1.8, marker="o", ms=2.8, zorder=3, label=LABEL[arm],
                )  # fmt: skip
        target = report["targets"].get(bench)
        for j, (_, xlabel, _) in enumerate(axes_spec):
            ax = axes[i][j]
            if target is not None:
                ax.axhline(target, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=2)
                if j == 0:
                    ax.text(150, target, f"target {target:.3f}", va="bottom", fontsize=9,
                            color=INK_2)  # fmt: skip
            if i == len(benches) - 1:
                ax.set_xlabel(xlabel)
            if j == 0:
                ax.set_ylabel(BENCH_LABEL[bench])
    ttt = report["time_to_target"]["math500"]
    fig.suptitle(
        "Held-out scores: B1 reaches the MATH-500 target at the same update as B0 "
        f"({ttt['B0']['steps']}), {ttt['hours_ratio']:.2f}x later in wall-clock",
        x=0.01, ha="left", fontsize=12.5, color=INK,
    )  # fmt: skip
    axes[0][0].legend(loc="lower right", fontsize=9)
    b0f, b1f = finals["math500"]["B0"], finals["math500"]["B1"]
    _note(
        fig,
        "Score = math_verify grader on the protocol's eval sets "
        "(base model, then every 10 updates). "
        f"Final (mean of the last 3 evaluations): MATH-500 B0 {b0f:.3f}, B1 {b1f:.3f}. B0's "
        "MATH-500 falls after update ~130; B1's stays at 0.80-0.87 until it drops at update 300. "
        "Targets = "
        "s0 + 0.8 x (B0 final - s0); GSM8K has none. Wall-clock and GPU-hours exclude evaluation "
        "and checkpoint time.\n" + PILOT_NOTE,
    )
    fig.tight_layout(rect=(0, 0.095, 1, 0.97))
    fig.savefig(out / "t18-pilot-a-heldout.png", dpi=DPI)
    plt.close(fig)
    return {"finals": finals, "time_to_target": report["time_to_target"]}


def pilot_breakdown_chart(out: Path, report: dict[str, Any]) -> dict[str, Any]:
    b0 = report["arms"]["B0"]["step_breakdown"]
    b1 = report["arms"]["B1"]["step_breakdown"]
    ci = report["decision_row"]["step_time_vs_native_ci95"]
    _draw_breakdown(
        out / "t18-pilot-a-step-breakdown.png", b0, b1,
        xlabel="steady-state seconds per update (first update skipped, checkpoint and eval time "
               "removed)",
        title=f"Pilot a: B1 takes {b1['step'] / b0['step']:.2f}x B0's time per update "
              f"(95 % CI {ci[0]:.2f}-{ci[1]:.2f}); most of the extra is the rollout wait",
        note=PILOT_NOTE,
    )  # fmt: skip
    return {"B0": b0, "B1": b1, "ci95": ci}


def gate_staleness_chart(out: Path, results: Path, report: dict[str, Any]) -> dict[str, Any]:
    rows = _csv(results / "per_step.csv")
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(WIDTH_IN, 5.6), gridspec_kw={"width_ratios": [3, 1]}
    )
    for arm in ("B0", "B1"):
        pts = [
            (int(r["updates"]), float(r["same_version_mismatch_rate"]) * 100)
            for r in rows
            if r["arm"] == arm and r["same_version_mismatch_rate"] not in ("", "nan", "None")
        ]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR[arm],
                lw=1.2 if arm == "B0" else 2.8, zorder=3 if arm == "B1" else 2,
                label=LABEL[arm])  # fmt: skip
    c0, c1 = report["arms"]["B0"]["consistency"], report["arms"]["B1"]["consistency"]
    ax.set_ylim(-2, 100)
    ax.set_xlabel("update")
    ax.set_ylabel("same-version tokens with train != rollout logp (%)")
    ax.set_title(
        f"Strict gate PASS: 0 of {c1['same_version_tokens'] / 1e6:.1f} M same-version tokens "
        f"differ (B0: {c0['same_version_mismatch_rate'] * 100:.0f} %)"
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.05), ncol=2, fontsize=9.5)
    lags = ("lag0_fraction", "lag1_fraction", "lag2plus_fraction")
    shades = {"lag0_fraction": AQUA, "lag1_fraction": "#8fb8e8", "lag2plus_fraction": MUTED}
    names = {"lag0_fraction": "lag 0", "lag1_fraction": "lag 1", "lag2plus_fraction": "lag 2+"}
    stale = {arm: report["arms"][arm]["realized_staleness"] for arm in ("B0", "B1")}
    for k, arm in enumerate(("B0", "B1")):
        bottom = 0.0
        for lag in lags:
            value = stale[arm][lag]
            bx.bar(k, value, 0.6, bottom=bottom, color=shades[lag], zorder=2,
                   label=names[lag] if k == 0 else None)  # fmt: skip
            bx.text(k, bottom + value / 2, f"{value:.3f}", ha="center", va="center", fontsize=9.5)
            bottom += value
    bx.set_xticks([0, 1], ["B0", "B1"])
    bx.set_ylim(0, 1)
    bx.grid(axis="x", visible=False)
    bx.set_ylabel("token fraction")
    diff = abs(stale["B1"]["lag0_fraction"] - stale["B0"]["lag0_fraction"])
    bx.set_title(f"Realized staleness\n(lag-0 differs by {diff:.3f})")
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=9)
    _note(
        fig,
        "Gate = consistency_gate.evaluate(expect='strict') over all 300 updates "
        f"({c1['updates_with_same_version_tokens']:.0f} of them with same-version tokens); B0 is "
        "observed, not gated. Staleness is token-weighted; the protocol's confound flag needs a "
        "lag-0 difference above 0.10.\n" + PILOT_NOTE,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "t18-pilot-a-gate-staleness.png", dpi=DPI)
    plt.close(fig)
    return {"consistency": {"B0": c0, "B1": c1}, "staleness": stale}


# 7 -------------------------------------------------------------------------------------------


def _seed_numbers(results: Path, targets: dict[str, float], report: dict[str, Any]) -> dict:
    """Time to the frozen MATH-500 target per arm (sustained rule) and the cost ratios."""

    rows = [r for r in _csv(results / "per_eval.csv") if r["benchmark"] == "math500"]
    arms: dict[str, Any] = {}
    for arm in ("B0", "B1"):
        pts = sorted((r for r in rows if r["arm"] == arm), key=lambda r: int(r["updates"]))
        evals = [protocol.EvalPoint(int(r["updates"]), float(r["wall_clock_h"]), float(r["score"]))
                 for r in pts if int(r["updates"]) > 0]  # fmt: skip
        hit = protocol.sustained_time_to_target(evals, targets["math500"], 3)
        clock = {int(r["updates"]): float(r["wall_clock_h"]) for r in pts}
        last = pts[-1]
        mtok = float(last["generated_tokens"]) / 1e6
        arms[arm] = {
            "curve": [(int(r["updates"]), float(r["score"])) for r in pts],
            "hit_step": hit.step if hit else None,
            "hit_hours": clock[hit.step] if hit else None,
            "clock": clock,
            "final": protocol.final_window_score([float(r["score"]) for r in pts[1:]], 3),
            "s_per_mtok": float(last["wall_clock_h"]) * 3600 / mtok,
        }
    b0, b1 = arms["B0"], arms["B1"]
    step = b1["hit_step"]
    brk = report["arms"]
    return {
        "arms": arms,
        "time_ratio": b1["hit_hours"] / b0["hit_hours"],
        "earlier": b1["clock"].get(step - 10, float("nan")) / b0["hit_hours"],
        "later": b1["clock"].get(step + 10, float("nan")) / b0["hit_hours"],
        "per_update": brk["B1"]["step_breakdown"]["step"] / brk["B0"]["step_breakdown"]["step"],
        "per_token": b1["s_per_mtok"] / b0["s_per_mtok"],
        "final_diff": b1["final"] - b0["final"],
    }


def two_seed_chart(out: Path, seed1: Path, seed2: Path) -> dict[str, Any]:
    r1 = json.loads((seed1 / "pilot_a.json").read_text())
    r2 = json.loads((seed2 / "pilot_a.json").read_text())
    frozen = r1["targets"]  # frozen after pilot-a B0 (seed 1)
    seeds = {1: _seed_numbers(seed1, frozen, r1), 2: _seed_numbers(seed2, frozen, r2)}
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(WIDTH_IN, 4.9), gridspec_kw={"width_ratios": [1.55, 1, 1]}
    )
    dash = {1: "-", 2: (0, (5, 2.5))}
    for seed, num in seeds.items():
        for arm in ("B0", "B1"):
            xs, ys = zip(*num["arms"][arm]["curve"], strict=True)
            ax1.plot(xs, ys, color=COLOR[arm], ls=dash[seed], lw=1.8, zorder=3,
                     label=f"{arm} seed {seed}")  # fmt: skip
    ax1.axhline(frozen["math500"], color=INK_2, lw=1, ls=(0, (4, 3)), zorder=2)
    ax1.text(300, frozen["math500"] - 0.012, f"frozen target {frozen['math500']:.3f}", ha="right",
             va="top", fontsize=9, color=INK_2)  # fmt: skip
    ax1.set_xlabel("updates")
    ax1.set_ylabel("MATH-500")
    ax1.set_title("MATH-500, both seeds")
    ax1.legend(loc="lower right", fontsize=9, ncol=2)

    ys = [1, 0]
    for y, num in zip(ys, seeds.values(), strict=True):
        ax2.plot([num["earlier"], num["later"]], [y, y], color=MUTED, lw=6, solid_capstyle="round",
                 zorder=2)  # fmt: skip
        ax2.plot(num["time_ratio"], y, "o", ms=10, color=COLOR["B1"], mec=SURFACE, mew=2, zorder=3)
        ax2.text(num["time_ratio"], y + 0.2, f"{num['time_ratio']:.2f}", ha="center", fontsize=10)
        ax2.text(num["earlier"], y - 0.24, f"{num['earlier']:.2f}", ha="center", fontsize=9,
                 color=INK_2)  # fmt: skip
        ax2.text(num["later"], y - 0.24, f"{num['later']:.2f}", ha="center", fontsize=9,
                 color=INK_2)  # fmt: skip
    ax2.axvline(0.95, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax2.text(0.93, 1.55, "faster \u2264 0.95", ha="right", fontsize=9, color=INK_2)
    ax2.set_yticks(ys, [f"seed {s}" for s in seeds])
    ax2.set_ylim(-0.6, 1.75)
    ax2.set_xlim(0.6, 2.1)
    ax2.set_xlabel("B1 / B0 wall-clock to the MATH-500 target")
    ax2.set_title("Time to target (grey: B1 \u00b1 1 eval)")
    ax2.grid(axis="y", visible=False)

    width = 0.34
    for i, (key, label, color) in enumerate(
        (("per_update", "per update", MUTED), ("per_token", "per generated token", COLOR["B1"]))
    ):
        xs = [k - 1 + (i - 0.5) * width for k in seeds]
        vals = [seeds[k][key] for k in seeds]
        ax3.bar(xs, vals, width=width - 0.03, color=color, label=label, zorder=3)
        for x, v in zip(xs, vals, strict=True):
            ax3.text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=9.5)
    ax3.axhline(1, color=INK_2, lw=1)
    ax3.set_xticks([0, 1], [f"seed {s}" for s in seeds])
    ax3.set_ylim(0, 2.1)
    ax3.set_ylabel("B1 / B0")
    ax3.set_title("Cost of the strict path")
    ax3.legend(loc="upper left", fontsize=9, ncol=2)
    ax3.grid(axis="x", visible=False)

    s1, s2 = seeds[1], seeds[2]
    fig.suptitle(
        f"Two seeds: B1 reaches the frozen MATH-500 target at the same update as B0 "
        f"({s1['arms']['B1']['hit_step']} and {s2['arms']['B1']['hit_step']}), "
        f"{s1['time_ratio']:.2f}x and {s2['time_ratio']:.2f}x later in wall-clock",
        x=0.01, ha="left", fontsize=12.5, color=INK,
    )  # fmt: skip
    _note(
        fig,
        "Targets frozen after pilot-a B0, seed 1 (MATH-500 "
        f"{frozen['math500']:.3f}); time to target = first of 3 consecutive evaluations at or "
        "above it; evaluations every 10 updates, so the grey range is B1 reaching it one "
        "evaluation earlier or later. Final MATH-500 (last 3 evaluations), B1 - B0: "
        f"{s1['final_diff']:+.3f} (seed 1), {s2['final_diff']:+.3f} (seed 2). Cost per update = "
        "steady-state step time; per generated token = wall-clock / generated tokens over all "
        "300 updates. Seed 2 ran on protocol_v0 with pilot_a seeds [1, 2, 3] registered (no "
        "other change).\n"
        "Pilot a on 2 x 4 H100: Qwen3-8B-Base, async GRPO (max offpolicyness 1), Megatron TP4 + "
        "vLLM TP4, 300 updates, #906 protocol areal-dense-v0. Seed 1: B0 = task 17's run, B1 = "
        "this PR's. Seed 2: B0 then B1 in one allocation, same trees, pins, data and _C. "
        "Two seeds per arm.",
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    fig.savefig(out / "t18-pilot-a-two-seed.png", dpi=DPI)
    plt.close(fig)
    return {
        str(k): {key: v[key] for key in
                 ("time_ratio", "earlier", "later", "per_update", "per_token", "final_diff")}
        | {"hit": {a: v["arms"][a]["hit_step"] for a in ("B0", "B1")}}
        for k, v in seeds.items()
    }  # fmt: skip


# 8 -------------------------------------------------------------------------------------------


def three_seed_chart(out: Path, dirs: list[Path]) -> dict[str, Any]:
    reports = [json.loads((d / "pilot_a.json").read_text()) for d in dirs]
    frozen = reports[0]["targets"]  # frozen after pilot-a B0 (seed 1)
    pairs = zip(dirs, reports, strict=True)
    seeds = {k: _seed_numbers(d, frozen, r) for k, (d, r) in enumerate(pairs, 1)}
    for k, d in enumerate(dirs, 1):
        last = {r["arm"]: r for r in _csv(d / "per_eval.csv")
                if r["benchmark"] == "math500" and int(r["updates"]) == 300}  # fmt: skip
        seeds[k]["tokens_per_update"] = {a: float(last[a]["generated_tokens"]) / 300 for a in last}
    n = len(seeds)
    fig = plt.figure(figsize=(WIDTH_IN, 8.6))
    grid = fig.add_gridspec(2, 3 * n, height_ratios=[1, 1], hspace=0.55, wspace=1.2)
    curve_axes = [fig.add_subplot(grid[0, 3 * i : 3 * i + 3]) for i in range(n)]
    for ax, (seed, num) in zip(curve_axes, seeds.items(), strict=True):
        for arm in ("B0", "B1"):
            xs, ys = zip(*num["arms"][arm]["curve"], strict=True)
            ax.plot(xs, ys, color=COLOR[arm], lw=1.8, zorder=3, label=LABEL[arm])
            hit = num["arms"][arm]["hit_step"]
            if hit is not None:
                ax.plot(hit, dict(num["arms"][arm]["curve"])[hit], "o", ms=8, color=COLOR[arm],
                        mec=SURFACE, mew=2, zorder=4)  # fmt: skip
        ax.axhline(frozen["math500"], color=INK_2, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.set_ylim(0.55, 0.9)
        ax.set_xlabel("updates")
        ax.set_title(f"Seed {seed}: final B1 - B0 {num['final_diff']:+.3f}")
    curve_axes[0].set_ylabel("MATH-500")
    curve_axes[0].text(300, frozen["math500"] - 0.008, f"frozen target {frozen['math500']:.3f}",
                       ha="right", va="top", fontsize=9, color=INK_2)  # fmt: skip
    for ax in curve_axes[1:]:
        ax.tick_params(labelleft=False)
    curve_axes[-1].legend(loc="lower right", fontsize=9)

    ax2 = fig.add_subplot(grid[1, 0:n])
    ys = list(range(n - 1, -1, -1))
    for y, num in zip(ys, seeds.values(), strict=True):
        ax2.plot([num["earlier"], num["later"]], [y, y], color=MUTED, lw=6, solid_capstyle="round",
                 zorder=2)  # fmt: skip
        ax2.plot(num["time_ratio"], y, "o", ms=10, color=COLOR["B1"], mec=SURFACE, mew=2, zorder=3)
        ax2.text(num["time_ratio"], y + 0.22, f"{num['time_ratio']:.2f}", ha="center", fontsize=10)
        for key in ("earlier", "later"):
            ax2.text(num[key], y - 0.3, f"{num[key]:.2f}", ha="center", fontsize=9, color=INK_2)
    ax2.axvline(0.95, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax2.text(0.93, n - 0.45, "faster \u2264 0.95", ha="right", fontsize=9, color=INK_2)
    ax2.set_yticks(ys, [f"seed {s}" for s in seeds])
    ax2.set_ylim(-0.7, n - 0.2)
    ax2.set_xlim(0.6, 2.1)
    ax2.set_xlabel("B1 / B0 wall-clock to the MATH-500 target")
    ax2.set_title("Time to target (grey: B1 \u00b1 1 eval)")
    ax2.grid(axis="y", visible=False)

    ax3 = fig.add_subplot(grid[1, n : 2 * n])
    width = 0.36
    for i, (key, label, color) in enumerate(
        (("per_update", "per update", MUTED), ("per_token", "per generated token", COLOR["B1"]))
    ):
        xs = [k - 1 + (i - 0.5) * width for k in seeds]
        vals = [seeds[k][key] for k in seeds]
        ax3.bar(xs, vals, width=width - 0.04, color=color, label=label, zorder=3)
        for x, v in zip(xs, vals, strict=True):
            ax3.text(x, v + 0.03, f"{v:.2f}", ha="center", fontsize=9.5)
    ax3.axhline(1, color=INK_2, lw=1)
    ax3.set_xticks(range(n), [f"seed {s}" for s in seeds])
    ax3.set_ylim(0, 2.1)
    ax3.set_ylabel("B1 / B0")
    ax3.set_title("Cost of the strict path")
    ax3.legend(loc="upper left", fontsize=9, ncol=2)
    ax3.grid(axis="x", visible=False)

    ax4 = fig.add_subplot(grid[1, 2 * n : 3 * n])
    for i, arm in enumerate(("B0", "B1")):
        xs = [k - 1 + (i - 0.5) * width for k in seeds]
        vals = [seeds[k]["tokens_per_update"][arm] / 1e3 for k in seeds]
        ax4.bar(xs, vals, width=width - 0.04, color=COLOR[arm], label=arm, zorder=3)
        for x, v in zip(xs, vals, strict=True):
            ax4.text(x, v + 10, f"{v:.0f}k", ha="center", fontsize=9.5)
    ax4.set_xticks(range(n), [f"seed {s}" for s in seeds])
    ax4.set_ylim(0, 800)
    ax4.set_ylabel("tokens per update (thousands)")
    ax4.set_title("Output length")
    ax4.legend(loc="upper right", fontsize=9, ncol=2)
    ax4.grid(axis="x", visible=False)

    ratios = [v["time_ratio"] for v in seeds.values()]
    geo = 1.0
    for r in ratios:
        geo *= r
    geo **= 1 / len(ratios)
    fig.suptitle(
        f"{n} seeds: B1 hits the frozen MATH-500 target at B0's update, "
        f"{' / '.join(f'{r:.2f}' for r in ratios)}x B0's wall-clock (geometric mean {geo:.2f})",
        x=0.01, ha="left", fontsize=12.5, color=INK,
    )  # fmt: skip
    _note(
        fig,
        "Targets frozen after pilot-a B0, seed 1 (MATH-500 "
        f"{frozen['math500']:.3f}); time to target = first of 3 consecutive evaluations at or "
        "above it (dots on the curves); evaluations every 10 updates, so the grey range is B1 "
        "reaching it one evaluation earlier or later. Final = mean of the last 3 evaluations. "
        "Cost per update = steady-state step time; per generated token = wall-clock / generated "
        "tokens over all 300 updates. Seeds 2 and 3 ran on protocol_v0 with pilot_a seeds "
        "[1, 2, 3] registered (no other change).\n"
        "Pilot a on 2 x 4 H100: Qwen3-8B-Base, async GRPO (max offpolicyness 1), Megatron TP4 + "
        "vLLM TP4, 300 updates, #906 protocol areal-dense-v0. Seed 1: B0 = task 17's run, B1 = "
        "this PR's. Seeds 2 and 3: B0 then B1 in one allocation each, same trees, pins, data and "
        "_C.",
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.17)
    fig.savefig(out / "t18-pilot-a-three-seed.png", dpi=DPI)
    plt.close(fig)
    return {
        str(k): {key: v[key] for key in
                 ("time_ratio", "earlier", "later", "per_update", "per_token", "final_diff",
                  "tokens_per_update")}
        | {"hit": {a: v["arms"][a]["hit_step"] for a in ("B0", "B1")}}
        for k, v in seeds.items()
    } | {"geomean_time_ratio": geo}  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, help="preflight_counts.json")
    parser.add_argument("--results", type=Path, help="the H100 results' reports/pilot_a directory")
    parser.add_argument("--seed2", type=Path, help="seed 2's reports/pilot_a directory")
    parser.add_argument("--seed3", type=Path, help="seed 3's reports/pilot_a directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _style()
    numbers: dict[str, Any] = {"gate": gate_chart(args.out),
                               "breakdown": breakdown_chart(args.out)}  # fmt: skip
    if args.preflight:
        numbers["preflight"] = matched_chart(args.out, json.loads(args.preflight.read_text()))
    if args.results:
        report = json.loads((args.results / "pilot_a.json").read_text())
        numbers["pilot_a"] = {
            "heldout": heldout_chart(args.out, args.results, report),
            "breakdown": pilot_breakdown_chart(args.out, report),
            "gate_staleness": gate_staleness_chart(args.out, args.results, report),
            "decision_row": report["decision_row"],
        }
        if args.seed2:
            numbers["two_seed"] = two_seed_chart(args.out, args.results, args.seed2)
            if args.seed3:
                numbers["three_seed"] = three_seed_chart(
                    args.out, [args.results, args.seed2, args.seed3]
                )
    (args.out / "chart_numbers.json").write_text(
        json.dumps(numbers, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(numbers, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
