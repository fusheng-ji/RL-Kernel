# SPDX-License-Identifier: Apache-2.0
"""Path-free per-run summary of a Task 46 SGLang round: python summarize.py RUNS_DIR OUT.json.

RUNS_DIR holds one directory per run (tp1-observe, ...), each with the run.json written by
``tools/validation/models/qwen3_5_moe_sglang_rollout.py run``. The summary keeps only results
(checks, readback, implementations, shadow, refusal text), so the H100 file can be diffed against
``reference/b200-summary.json`` directly.
"""

import json
import re
import sys
from pathlib import Path

ABSOLUTE = re.compile(r"(?<![\w.])(/[\w.\-]+){2,}")


def scrub(text):
    return ABSOLUTE.sub("<PATH>", text) if isinstance(text, str) else text


def summarize(run):
    ranks = run.get("ranks") or {}
    out = {
        "mode": run.get("mode"),
        "tp": run.get("tp"),
        "engine_args": {
            k: v for k, v in (run.get("engine_args") or {}).items() if k != "model_path"
        },
        "seconds": run.get("seconds"),
        "fixture": run.get("fixture"),  # round 3 (tree C) on; absent before
        "checks": run.get("checks"),
        "ranks": {},
    }
    for name, report in sorted(ranks.items()):
        out["ranks"][name] = {
            "refused": scrub(report.get("refused")),
            "forwards": report.get("forwards"),
            "sites": len(report.get("sites", [])),
            "readback": report.get("readback"),
            "families": {k: v.get("status") for k, v in (report.get("families") or {}).items()},
            "shadow": report.get("shadow"),
            "overrides": report.get("overrides"),
            "engine_config": report.get("engine_config"),
            "capture": {
                k: v
                for k, v in (report.get("target_logprob") or {}).items()
                if k in ("contract", "kernel", "tp", "forwards", "rows", "vs_sglang_sampler")
            },
            "sglang": {
                k: v for k, v in (report.get("sglang") or {}).items() if k not in ("source_root",)
            },
        }
    return out


def main():
    root, dest = Path(sys.argv[1]), Path(sys.argv[2])
    runs = {
        d.name: summarize(json.loads((d / "run.json").read_text()))
        for d in sorted(root.iterdir())
        if (d / "run.json").is_file()
    }
    text = json.dumps(runs, indent=1, sort_keys=True)
    text = ABSOLUTE.sub("<PATH>", text)
    dest.write_text(text + "\n")
    print(f"{len(runs)} runs -> {dest}")


if __name__ == "__main__":
    main()
