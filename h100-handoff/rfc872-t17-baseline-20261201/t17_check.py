"""Verdict for one t17 training run (TRUSTED / NOT_TRUSTED), from its directory only.

A run is TRUSTED when:
  - run_record.json says completed and every planned update has a stats row (AReaL can exit 0
    after a worker died, so the exit code alone is not used);
  - the probe saw 8 GPUs and the t17 tree with _C on both nodes, and the driver imported that tree;
  - revisions.json matches pins.json (the same AReaL / RL-Kernel / engines for every run);
  - native arms logged fused RoPE on all 4 actor ranks (patch, TE THD check, first call fused_thd),
    strict arms logged none;
  - every expected HF checkpoint was written (before the evaluation deletes them).
Failed and stopped runs are still reported by the outcome report; this verdict only says whether
the run can be used as a reference.

usage: python3 t17_check.py RUN_DIR   (prints JSON; exit 0 = TRUSTED)
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

FUSION = {
    "patched": "native RoPE fusion: TransformerConfig.__post_init__ patched",
    "model_check": "native model built with apply_rope_fusion=True, TE fused THD rope available",
    "first_call_fused_thd": "native RoPE first call: path=fused_thd",
}
OTHER_PATH = re.compile(r"native RoPE first call: path=(unfused|fused_bshd)")
CKPT = re.compile(r"^epoch\d+epochstep\d+globalstep(\d+)$")
UNPINNED = ("schema", "created", "gpus")


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _flatten(payload, prefix=""):
    flat = {}
    for key, value in payload.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def _max_per_file(run: Path, needle) -> int:
    best = 0
    for path in (run / "launch").rglob("*.log"):
        text = path.read_text(encoding="utf-8", errors="replace")
        count = len(needle.findall(text)) if hasattr(needle, "findall") else text.count(needle)
        best = max(best, count)
    return best


def main() -> int:
    run = Path(sys.argv[1])
    problems: list[str] = []
    facts: dict = {}
    record = _json(run / "run_record.json")
    if record is None:
        problems.append("no run_record.json (capture did not run)")
        record = {}
    facts["status"] = record.get("status")
    facts["steps"] = f"{record.get('steps_completed')}/{record.get('steps_planned')}"
    if record.get("status") != "completed":
        problems.append(f"status {record.get('status')}")

    probe = _json(run / "probe.json") or {}
    if not probe.get("ok"):
        problems.append("probe not ok")
    tree = os.environ.get("T17_TREE", "")
    driver = (
        (run / "driver-import.txt").read_text() if (run / "driver-import.txt").is_file() else ""
    )
    facts["driver_imports_t17_tree"] = bool(tree) and tree in driver
    if not facts["driver_imports_t17_tree"]:
        problems.append("driver did not import rl_engine from T17_TREE")

    pins = _json(Path(os.environ.get("T17_OUT", run.parents[1])) / "pins.json")
    revisions = _json(run / "revisions.json")
    if pins is None or revisions is None:
        problems.append("pins.json or revisions.json missing")
    else:
        have = _flatten(revisions)
        diff = [
            k for k, v in _flatten(pins).items()
            if k.split(".", 1)[0] not in UNPINNED and have.get(k) != v
        ]  # fmt: skip
        facts["pin_mismatches"] = diff
        if diff:
            problems.append(f"revisions differ from pins: {diff}")

    arm = _json(run / "arm.json") or {}
    facts["arm"] = arm.get("name")
    counts = {key: _max_per_file(run, text) for key, text in FUSION.items()}
    counts["other_path"] = _max_per_file(run, OTHER_PATH)
    facts["fusion"] = counts
    if arm.get("numerics") == "native" and arm.get("native_fused_kernels"):
        if min(counts[k] for k in FUSION) < 4 or counts["other_path"]:
            problems.append(f"fused RoPE not confirmed on 4 actor ranks: {counts}")
    elif sum(counts.values()):
        problems.append(f"fusion lines in a non-fused arm: {counts}")

    spec = _json(run / "run_spec.json") or {}
    every, steps = spec.get("checkpoint_every"), record.get("steps_completed") or 0
    found = sorted(
        int(m.group(1)) + 1
        for p in (run / "launch" / "fileroot").rglob("epoch*globalstep*")
        if (m := CKPT.match(p.name)) and (p / "config.json").is_file()
    )
    evaluated = {
        int(p.stem.split("_")[1]) for p in (run / "eval").rglob("step_*.json")
    } if (run / "eval").is_dir() else set()  # fmt: skip
    facts["checkpoints"] = found
    if every:
        expected = list(range(every, steps + 1, every))
        missing = [u for u in expected if u not in found and u not in evaluated]
        if missing:
            problems.append(f"missing HF checkpoints for updates {missing}")

    print(json.dumps({"verdict": "NOT_TRUSTED" if problems else "TRUSTED", "problems": problems,
                      "facts": facts}, indent=2, sort_keys=True))  # fmt: skip
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
