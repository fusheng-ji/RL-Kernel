"""What this process imports: the RL-Kernel tree and its _C, the AReaL commit, and the two plug-ins.

AReaL finds the RL-Kernel backend, and vLLM its plug-in, by entry-point name. The bundle's
environment holds an older RL-Kernel install whose metadata has no AReaL entry point, so the tree
needs its own egg-info ahead of it (t19s_build.sh writes it).

usage: python t19s_imports.py EXPECTED_TREE_ID [FILE]

The last line printed is the JSON report, also written to FILE: importing rl_engine logs to stdout,
so redirected stdout is no JSON file. Exit 0 = as expected.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

HOOKS = {"areal.megatron_numerics_backends": "rl_kernel", "vllm.general_plugins": "rl_kernel"}


def report() -> dict:
    out: dict = {}
    try:
        import rl_engine

        root = Path(rl_engine.__file__).resolve().parents[1]
        tree_id = root / "RLK_TREE_ID"
        out["tree_id"] = tree_id.read_text().strip() if tree_id.is_file() else None
        import rl_engine._C as c_ext

        path = Path(c_ext.__file__).resolve()
        out["c_ext_in_tree"] = path.parent == root / "rl_engine"
        out["c_ext_sha256_16"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        import areal

        areal_root = Path(areal.__file__).resolve().parents[1]
        out["areal_pinned"] = areal_root == Path(os.environ["T19S_AREAL"]).resolve()
        git = ["git", "-C", str(areal_root), "rev-parse", "HEAD"]
        out["areal_commit"] = subprocess.run(
            git, capture_output=True, text=True, check=False
        ).stdout.strip()
        from areal.engine.megatron_utils.numerics_backend import _resolve_factory

        for group, name in HOOKS.items():
            found = [ep for ep in entry_points(group=group) if ep.name == name]
            out[group] = sorted(ep.value for ep in found)
        factory = _resolve_factory("rl_kernel")
        module = sys.modules[factory.__module__]
        out["backend_in_tree"] = str(Path(module.__file__).resolve()).startswith(f"{root}{os.sep}")
    except Exception as exc:  # report it, do not hide it
        out["error"] = repr(exc)
    return out


def problems(found: dict, expected_tree_id: str, areal_commit: str) -> list[str]:
    checks = {
        "error": found.get("error") is None,
        "tree_id": found.get("tree_id") == expected_tree_id,
        "c_ext": found.get("c_ext_in_tree") is True,
        "areal": found.get("areal_pinned") is True and found.get("areal_commit") == areal_commit,
        "areal hook": found.get("backend_in_tree") is True,
        "vllm plug-in": len(found.get("vllm.general_plugins") or []) == 1,
    }
    return [name for name, ok in checks.items() if not ok]


def pinned_areal_commit() -> str:
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import pilot_summary

    return pilot_summary.B2_AREAL["commit"]


def main() -> int:
    found = report()
    bad = problems(found, sys.argv[1], pinned_areal_commit())
    line = json.dumps({"ok": not bad, "problems": bad, **found}, sort_keys=True)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(line + "\n", encoding="utf-8")
    print(line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
