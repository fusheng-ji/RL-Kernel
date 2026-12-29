"""Data, package versions, model and AReaL commit of this run against pilot a's.

Also compares pilot a's AReaL directory (T17_AREAL_ROOT, which recorded no commit) with the commit
the B2 comparison assumes it was, file by file. That result is a report, not a condition.

usage: python t19s_versions.py     (reads the t19s environment; exit 0 = as expected)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPARED = ("areal", "examples/math")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def expected_values(pins: dict, expected: dict) -> list[str]:
    out = [
        f"{key}: {pins.get(key)} (pilot a: {expected[key]})"
        for key in ("python", "torch_cuda")
        if pins.get(key) != expected[key]
    ]
    for block in ("packages", "model"):
        have = pins.get(block) or {}
        out += [
            f"{block}.{key}: {have.get(key)} (pilot a: {value})"
            for key, value in expected[block].items()
            if have.get(key) != value
        ]
    return out


def data_problems(manifest: Path, expected: dict) -> list[str]:
    if not manifest.is_file():
        return ["data: no manifest.json under T17_DATA"]
    files = _load(manifest)["files"]
    return [
        f"data: {name}"
        for name, value in expected["files"].items()
        if any((files.get(name) or {}).get(key) != value[key] for key in ("sha256", "rows"))
    ]


def weight_problems(model: Path) -> list[str]:
    """Weight files that the checkpoint's index names and the directory lacks. The pins hash only
    the index, so without this a missing file shows after ten minutes, when the actor loads."""

    index = model / "model.safetensors.index.json"
    if not index.is_file():
        return ["model: no model.safetensors.index.json"]
    names = sorted(set(_load(index)["weight_map"].values()))
    missing = [n for n in names if not (model / n).is_file() or not (model / n).stat().st_size]
    return [f"model: {len(missing)} of {len(names)} weight files missing: {missing}"] * bool(
        missing
    )


def git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def compare_checkout(repo: Path, commit: str, directory: Path) -> dict:
    """Files of ``directory`` that differ from ``commit``, for the parts a run imports."""

    listing = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", commit, "--", *COMPARED],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    blobs = {}
    for line in listing.splitlines():
        meta, name = line.split("\t", 1)
        blobs[name] = meta.split()[2]
    result: dict = {"commit": commit, "files": len(blobs), "missing": [], "different": []}
    for name, blob in blobs.items():
        path = directory / name
        if not path.is_file():
            result["missing"].append(name)
        elif git_blob(path) != blob:
            result["different"].append(name)
    result["extra"] = sorted(
        str(path.relative_to(directory))
        for part in COMPARED
        for path in (directory / part).rglob("*.py")
        if str(path.relative_to(directory)) not in blobs
    )
    result["identical"] = not (result["missing"] or result["different"] or result["extra"])
    return result


def main() -> int:
    from rl_engine.integrations.orchestrators.areal.experiments.outcome import pilot_summary

    out = Path(os.environ["T19S_OUT"])
    pins = _load(out / "pins.json")
    problems = expected_values(pins, _load(HERE / "expected_versions.json"))
    problems += data_problems(
        Path(os.environ["T17_DATA"]) / "manifest.json", _load(HERE / "expected_data.json")
    )
    problems += weight_problems(Path(os.environ["T17_MODEL"]))
    areal = pins.get("areal") or {}
    for key, value in pilot_summary.B2_AREAL.items():
        if areal.get(key) != value:
            problems.append(f"areal.{key}: {areal.get(key)} (expected {value})")
    if areal.get("dirty"):
        problems.append("areal: local changes")
    pilot = compare_checkout(
        Path(os.environ["T19S_AREAL"]),
        pilot_summary.PILOT_A_AREAL["commit"],
        Path(os.environ["T17_AREAL_ROOT"]),
    )
    (out / "pilot-a-areal.json").write_text(json.dumps(pilot, indent=2, sort_keys=True) + "\n")
    counts = {key: len(pilot[key]) for key in ("missing", "different", "extra")}
    print(f"pilot a's AReaL is commit {pilot['commit'][:9]}: {pilot['identical']} {counts}")
    for line in problems:
        print(f"UNEXPECTED {line}")
    print("versions, model, data, AReaL: " + ("OK" if not problems else "DIFFER"))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
