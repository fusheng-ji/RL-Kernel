# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""#872 task 25 vLLM R3 handoff, H3 driver: AReaL's GSM8K R3 example, stats to JSON lines.

Runs ``examples.r3.gsm8k_rlvr.main`` from the patched AReaL clone unchanged. The only addition:
``StatsLogger.commit`` also appends each committed stats dict, with its step, to
``$T25_R3_STATS`` (one JSON object per line), which ``h3_check.py`` reads. AReaL only prints
them otherwise.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any


def _plain(value: Any) -> Any:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return value if math.isfinite(value) else str(value)


def install_stats_tap(path: str) -> None:
    from areal.utils import stats_logger

    original = stats_logger.StatsLogger.commit

    def commit(self: Any, epoch: int, step: int, global_step: int, data: Any) -> Any:
        rows = [data] if isinstance(data, dict) else list(data)
        with open(path, "a") as handle:
            for i, item in enumerate(rows):
                record = {k: _plain(v) for k, v in item.items() if not k.endswith("__count")}
                record["_global_step"] = global_step
                record["_item"] = i
                handle.write(json.dumps(record) + "\n")
        return original(self, epoch, step, global_step, data)

    stats_logger.StatsLogger.commit = commit  # type: ignore[method-assign]


def main() -> None:
    install_stats_tap(os.environ["T25_R3_STATS"])
    from examples.r3.gsm8k_rlvr import main as rlvr_main

    rlvr_main(sys.argv[1:])


if __name__ == "__main__":
    main()
