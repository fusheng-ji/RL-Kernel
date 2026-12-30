"""Matched controls of one arm against B0, written to <candidate>/matching.json.

B1 must match on every control. B2 must match through the pilot summary's B2 view, except for the
its phase, which is pilot_b, and a group list given by hand (T19S_GROUPS), which is recorded as a
deviation. B1-nocache (of the re-time
package) must match on every control but the one variable it sets.

usage: python t19s_match.py B0_RUN_DIR CANDIDATE_RUN_DIR     (exit 0 = as expected)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rl_engine.integrations.orchestrators.areal.experiments.outcome import matching, pilot_summary
from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol

SMOKE_ONLY = ("spec.phase", "spec.deviations_from_protocol.groups")
CACHE_ENV = "RL_KERNEL_DET_GEMM_LT_CACHE"
CACHE_ONLY = {
    f"spec.extra_env.{CACHE_ENV}": "0",
    f"spec.deviations_from_protocol.extra_env.{CACHE_ENV}": "0",
    "spec.extra_env": None,  # B0's empty mapping is one entry of its own
}


def match(reference: Path, candidate: Path) -> dict:
    runs = [
        matching.RunArtefacts.from_dir(path, tree=matching.REPO_ROOT)
        for path in (reference, candidate)
    ]
    result = matching.compare(*runs, protocol=load_protocol(None))
    allowed: tuple[str, ...] = ()
    if result["candidate"]["arm"] == "B2":
        result, allowed = pilot_summary.b2_view(result), SMOKE_ONLY
    left = [diff for control in result["controls"].values() for diff in control["differences"]]
    unexpected = [
        diff
        for diff in left
        if not any(
            str(diff["key"]) == key or str(diff["key"]).startswith(f"{key}.") for key in allowed
        )
    ]
    if candidate.name == "B1-nocache":
        unexpected = [
            diff
            for diff in unexpected
            if diff["key"] not in CACHE_ONLY or diff["candidate"] != CACHE_ONLY[diff["key"]]
        ]
    result["smoke_only_differences"] = [diff for diff in left if diff not in unexpected]
    result["unexpected_differences"] = unexpected
    return result


def main() -> int:
    reference, candidate = Path(sys.argv[1]), Path(sys.argv[2])
    result = match(reference, candidate)
    text = json.dumps(result, indent=2, sort_keys=True, default=str) + "\n"
    (candidate / "matching.json").write_text(text, encoding="utf-8")
    bad = [f"{diff['key']}: {diff.get('reference')!r} vs {diff.get('candidate')!r}"
           for diff in result["unexpected_differences"]]  # fmt: skip
    print(f"{candidate.name} vs {reference.name}: {'MATCHED' if not bad else 'NOT MATCHED'}")
    for line in bad[:20]:
        print(f"  {line}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
