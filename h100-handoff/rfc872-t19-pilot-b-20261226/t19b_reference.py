"""Pilot a's runs captured again with this tree's capture.py, and the code tree B0 ran.

`capture.py` changed after pilot a (RL-Align/RL-Kernel#1268: four more columns, a status for runs
stopped by hand). It defines the clocks behind time-to-target, so it stays a matched control and all
arms are captured with one version. The original run directories are only read. Every value of the
published record must come out unchanged; new columns may be added.

B1's matched check against B0 is written again too: pilot a's matching.json does not name the two
launches it compared, and the pilot summary counts only files that do. The rule is pilot a's: only
RL-Kernel's git revision and tree id may differ, because B1's tree added files to B0's.

usage: python t19b_reference.py OUT_DIR RL_KERNEL_TREE B0_RUN B1_RUN    (exit 0 = nothing changed)
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path

from rl_engine.integrations.orchestrators.areal.experiments.outcome import capture, matching
from rl_engine.integrations.orchestrators.areal.experiments.protocol import load_protocol

CAPTURE = "rl_engine/integrations/orchestrators/areal/experiments/outcome/capture.py"
CODE = ("csrc", "rl_engine", "configs")
B1_ALLOWED = ("rl_kernel.git", "rl_kernel.tree_id")  # as pilot a launched B1
SKIP = shutil.ignore_patterns("fileroot", "logs", "eval-logs", "snap", "*.log", "preflight")


def lost(old, new, path: str = "") -> list[str]:
    """Values of ``old`` that ``new`` lacks or has differently."""

    if isinstance(old, dict) and isinstance(new, dict):
        return [
            line
            for key, value in old.items()
            for line in (
                lost(value, new[key], f"{path}.{key}") if key in new else [f"{path}.{key} missing"]
            )
        ]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [
            line for i, pair in enumerate(zip(old, new)) for line in lost(*pair, f"{path}[{i}]")
        ]
    return [] if old == new or (old != old and new != new) else [f"{path}: {old!r} -> {new!r}"]


def recapture(source: Path, target: Path) -> list[str]:
    if target.exists():
        shutil.rmtree(target)  # this script's own earlier copy
    shutil.copytree(source, target, ignore=SKIP)
    old = json.loads((source / "run_record.json").read_text(encoding="utf-8"))
    capture.write_record(target, capture.capture(target))
    new = json.loads((target / "run_record.json").read_text(encoding="utf-8"))
    return lost(old, new, source.name)


def code_tree(repo: Path, run: Path, target: Path) -> str:
    """The code of ``run``'s commit in ``target``, with this tree's capture.py."""

    git = json.loads((run / "revisions.json").read_text(encoding="utf-8"))["rl_kernel"]["git"]
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", git["commit"], *CODE], capture_output=True, check=True
    )
    subprocess.run(["tar", "-x", "-C", str(target)], input=archive.stdout, check=True)
    shutil.copyfile(repo / CAPTURE, target / CAPTURE)
    return git["commit"]


def match_b1(b0: Path, b1: Path, b0_tree: Path) -> list[str]:
    reference = matching.RunArtefacts.from_dir(b0, tree=b0_tree)
    candidate = matching.RunArtefacts.from_dir(b1)
    if not candidate.code:
        return ["pilot_a-B1-s1 has no code_fingerprint.json"]
    captured_with = {"software.capture": reference.code["software.capture"]}
    candidate = dataclasses.replace(candidate, code={**candidate.code, **captured_with})
    result = matching.compare(
        reference, candidate, protocol=load_protocol(None), allow_revision_keys=B1_ALLOWED
    )
    result["stage"] = "captured again"
    text = json.dumps(result, indent=2, sort_keys=True, default=str) + "\n"
    (b1 / "matching.json").write_text(text, encoding="utf-8")
    return [
        f"B1 against B0: {diff['key']} {diff.get('reference')!r} -> {diff.get('candidate')!r}"
        for control in result["controls"].values()
        for diff in control["differences"]
    ]


def main() -> int:
    out, repo, b0, b1 = (Path(arg) for arg in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    for name, run in (("pilot_a-B0-s1", b0), ("pilot_a-B1-s1", b1)):
        changed = recapture(run, out / name)
        print(f"{name}: {'unchanged' if not changed else f'{len(changed)} values changed'}")
        problems += changed
    print(f"b0-tree: {code_tree(repo, b0, out / 'b0-tree')[:9]} with this tree's capture.py")
    unmatched = match_b1(out / "pilot_a-B0-s1", out / "pilot_a-B1-s1", out / "b0-tree")
    print(f"B1 against B0: {'MATCHED' if not unmatched else 'NOT MATCHED'}")
    problems += unmatched
    for line in problems[:20]:
        print(f"  {line}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
