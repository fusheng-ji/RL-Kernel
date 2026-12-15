# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""#872 task 25 vLLM R3 handoff, H3 verdict for one arm.

Reads ``<run>/stats.jsonl`` (``h3_run.py``), ``<run>/probe/megatron-rank*.json``
(``t25_r3_backend.py``) and ``<run>/marks/vllm-*.jsonl`` (the ``t25_r3`` vLLM plugin), and
writes ``<run>/verdict.json``.

Gates, both arms:

* ``steps``: at least ``--min-steps`` training steps committed;
* ``routes``: every step has R3 replay on all micro-batches of the router stages
  (``replay_fraction_active == 1``, ``skip_fraction_active == 0``, no invalid samples), so
  every sample carried routes;
* ``logp_stats``: every step logs ``_log_r3_rollout_train_logp_stats``'s metrics
  (``rollout_train_logp_abs_diff``);
* ``probe``: all ``--layers`` MoE layers saw ``REPLAY_FORWARD`` with target rows equal to
  the layer's token rows (``row_mismatch == 0``).

Strict arm only:

* ``megatron_strict``: on every actor rank the strict operator bound all local MoE layers
  (their sum over one pipeline is ``--layers``) and consumed Megatron replay entries
  (``replayed_calls.megatron > 0``);
* ``vllm_strict``: every vLLM process that built the model bound all ``--layers`` layers
  and wired all of them to vLLM's router (``capture == --layers``). This counts layers whose
  vLLM router exposes ``capture_fn``; it shows the wiring, not that capture ran (vLLM installs a
  real ``capture_fn`` only with ``enable_return_routed_experts``). Routes that vLLM really
  returned show up in ``routes`` and ``probe``.

Native arm only: no strict operator anywhere and the plugin loaded with ``strict: false``.

With ``--r3 off`` (the R3-off control: rollout without ``return_routed_experts``, Megatron
without router replay) the R3 gates become proofs that R3 was off while everything else ran:

* ``routes``: every step logs ``compute_logp/r3/enabled == 0``, and no replay is reported
  (every ``replay_fraction_active`` and ``replayed_microbatches`` value, if logged, is 0);
* ``probe``: all ``--layers`` MoE layers ran (calls > 0 summed over ranks), none replayed;
* strict arm: Megatron bound its layers and consumed no replay entries
  (``replayed_calls.megatron == 0``); every model-building vLLM process bound all layers.
  ``capture`` is recorded, not gated: vLLM gives every router a ``capture_fn`` attribute (None
  until it installs a capturer), so the bind-time count is ``--layers`` with R3 on or off. That R3
  was off in vLLM is shown by ``routes`` (no replay) and by Megatron replaying nothing.

Recorded, not gated: per-layer and total agreement between the replayed ids and the layer's
own route on the training inputs (``agreement``), and the logp-diff statistics.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any


def _find(row: dict[str, Any], suffix: str) -> list[float]:
    return [v for k, v in row.items() if k.endswith(suffix) and isinstance(v, float)]


def check(run: Path, arm: str, layers: int, min_steps: int, r3: str = "on") -> dict[str, Any]:
    on = r3 == "on"
    gates: dict[str, Any] = {}
    stats_path = run / "stats.jsonl"
    rows = (
        [json.loads(x) for x in stats_path.read_text().splitlines()] if stats_path.exists() else []
    )
    gates["steps"] = {"ok": len(rows) >= min_steps, "committed": len(rows)}

    per_step = []
    for row in rows:
        replay = _find(row, "r3/replay_fraction_active")
        skip = _find(row, "r3/skip_fraction_active")
        invalid = _find(row, "r3/invalid_samples")
        enabled = _find(row, "compute_logp/r3/enabled")
        replayed_mb = _find(row, "r3/replayed_microbatches")
        if on:
            ok = (
                bool(replay)
                and all(v == 1.0 for v in replay)
                and all(v == 0.0 for v in skip)
                and all(v == 0.0 for v in invalid)
            )
        else:
            ok = (
                bool(enabled)
                and all(v == 0.0 for v in enabled)
                and all(v == 0.0 for v in replay)
                and all(v == 0.0 for v in replayed_mb)
            )
        per_step.append(
            {
                "replay_fraction_active": replay,
                "skip_fraction_active": skip,
                "invalid_samples": invalid,
                "compute_logp_r3_enabled": enabled,
                "replayed_microbatches": replayed_mb,
                "ok": ok,
            }
        )
    gates["routes"] = {"ok": bool(per_step) and all(s["ok"] for s in per_step), "steps": per_step}

    logp = [
        {
            k.split("/", 1)[-1] if "/" in k else k: v
            for k, v in row.items()
            if "rollout_train" in k or "n_valid_tokens" in k
        }
        for row in rows
    ]
    gates["logp_stats"] = {
        "ok": bool(rows) and all(_find(row, "rollout_train_logp_abs_diff/avg") for row in rows),
        "steps": logp,
    }

    probes = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(run / "probe/*.json")))]
    seen: dict[int, dict[str, int]] = {}
    for probe in probes:
        for key, layer in probe["layers"].items():
            agg = seen.setdefault(
                int(key),
                {"replay_calls": 0, "rows": 0, "rows_equal": 0, "row_mismatch": 0, "calls": 0},
            )
            for f in ("replay_calls", "rows", "rows_equal", "row_mismatch"):
                agg[f] += int(layer[f])
            agg["calls"] += sum(int(c) for c in layer["calls"].values())
    covered = sorted(k for k, v in seen.items() if v["replay_calls"] > 0)
    ran = sorted(k for k, v in seen.items() if v["calls"] > 0)
    all_layers = list(range(1, layers + 1))
    gates["probe"] = {
        "ok": (
            covered == all_layers and all(v["row_mismatch"] == 0 for v in seen.values())
            if on
            else ran == all_layers and not covered
        ),
        "layers_ran": len(ran),
        "ranks": len(probes),
        "layers_replayed": len(covered),
        "row_mismatch": sum(v["row_mismatch"] for v in seen.values()),
        "experts": sorted({x["experts"] for p in probes for x in p["layers"].values()}),
        "config": probes[0]["config"] if probes else None,
    }
    rows_total = sum(v["rows"] for v in seen.values())
    agreement = {
        "rows": rows_total,
        "rows_equal": sum(v["rows_equal"] for v in seen.values()),
        "fraction": (
            (sum(v["rows_equal"] for v in seen.values()) / rows_total) if rows_total else None
        ),
        "per_layer": {
            str(k): round(v["rows_equal"] / v["rows"], 6) if v["rows"] else None
            for k, v in sorted(seen.items())
        },
    }

    marks = []
    for path in sorted(glob.glob(str(run / "marks/vllm-*.jsonl"))):
        events = [json.loads(x) for x in Path(path).read_text().splitlines() if x]
        binds = [e for e in events if e["event"] == "bind"]
        plugin = [e for e in events if e["event"] == "plugin"]
        marks.append(
            {
                "strict": [e.get("strict") for e in plugin],
                "rl_engine_from_rlk": [e.get("rl_engine_from_rlk") for e in plugin],
                "bound": binds[-1]["bound_layers"] if binds else 0,
                "capture": binds[-1]["capture_layers"] if binds else 0,
            }
        )
    operators = [p["operator"] for p in probes]
    if arm == "strict":
        bound = [o["bound_layers"] if o else 0 for o in operators]
        replayed = [(o or {}).get("replayed_calls", {}).get("megatron", 0) for o in operators]
        gates["megatron_strict"] = {
            "ok": bool(operators)
            and all(o is not None for o in operators)
            and all(b > 0 for b in bound)
            and all((r > 0) if on else (r == 0) for r in replayed)
            and sum(bound) % layers == 0,
            "bound_layers": bound,
            "replayed_calls_megatron": replayed,
            "provenance": operators[0] if operators else None,
        }
        builders = [m for m in marks if m["bound"]]
        gates["vllm_strict"] = {
            "ok": bool(builders)
            and all(m["bound"] == layers and (m["capture"] == layers or not on) for m in builders)
            and all(all(m["rl_engine_from_rlk"]) for m in builders),
            "processes": marks,
        }
    else:
        gates["native"] = {
            "ok": bool(probes)
            and all(o is None for o in operators)
            and bool(marks)
            and all(m["strict"] and not any(m["strict"]) for m in marks if m["strict"])
            and not any(m["bound"] for m in marks),
            "processes": marks,
        }
    return {
        "arm": arm,
        "r3": r3,
        "pass": all(g["ok"] for g in gates.values()),
        "gates": gates,
        "agreement": agreement,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--arm", choices=("native", "strict"), required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--min-steps", type=int, default=3)
    parser.add_argument("--r3", choices=("on", "off"), default="on")
    args = parser.parse_args()
    verdict = check(args.run, args.arm, args.layers, args.min_steps, args.r3)
    (args.run / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    summary = {k: v["ok"] for k, v in verdict["gates"].items()}
    print(
        json.dumps(
            {
                "arm": args.arm,
                "r3": args.r3,
                "pass": verdict["pass"],
                **summary,
                "agreement": verdict["agreement"]["fraction"],
            }
        )
    )
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    os.umask(0o022)
    sys.exit(main())
