# SPDX-License-Identifier: Apache-2.0
"""Round-3 verdict: python compare_r3.py --out OUT --reference SUMMARY.json --forwards N.

Reads OUT/S1, OUT/S2 and OUT/S3 as written by run_r3.sh and prints one JSON verdict:
``must_hold`` (each item true or false), ``all_must_hold``, and ``reported`` (every summary
value of the two runs that differs from the reference, for information). Exit 0 when every
must-hold item is true, 1 otherwise.
"""

import argparse
import json
import re
import sys
from pathlib import Path

RUNS = ("tp1-partial", "tp2-partial")
FIXTURE_SHA256 = "c407f1dfb3d605e5b313c8e066729045eda9ac91fa717c32c4482e06f2b686ab"
PIN_DIGEST = "8a300d058c58b82ce78bcc22d0e307a3b772057e2e3f050b0719b79eeab2aa59"
IMAGE_DIGEST_PREFIX = "17e5b35b"
NOT_COMPARED = {"seconds", "fixture"}  # timing; fixture is new in round 3 (checked on its own)


def _json(path):
    try:
        return json.loads(path.read_text())  # strict: the whole file must be one JSON value
    except (OSError, ValueError):
        return None


def _leaves(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{prefix}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{prefix}[{index}]")
    else:
        yield prefix, value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--forwards", type=int, required=True)
    args = parser.parse_args()
    out = Path(args.out)
    ref = json.loads(Path(args.reference).read_text())
    summary = _json(out / "S3/summary.json") or {}
    hold = {}

    loaded = _json(out / "S1/fixture-load.json") or {}
    hold["S1 fixture load: weights verified, sha256 c407f1df, 3 GDN + 1 attention"] = (
        loaded.get("weights_verified") is True
        and loaded.get("model_safetensors_sha256") == FIXTURE_SHA256
        and loaded.get("diagnostic_topology") is True
    )

    build_rc = (out / "S2/build-rc.txt").read_text().strip() if (out / "S2/build-rc.txt").is_file() else ""
    flags = (out / "S2/std-flags.txt").read_text() if (out / "S2/std-flags.txt").is_file() else ""
    c20 = re.search(r"-std=c\+\+20 lines: (\d+)", flags)
    c17 = re.search(r"-std=c\+\+17 lines: (\d+)", flags)
    hold["S2 unpatched _C build: rc 0, host -std=c++20, no -std=c++17"] = (
        build_rc == "build rc=0"
        and bool(c20) and int(c20.group(1)) > 0
        and bool(c17) and int(c17.group(1)) == 0
    )
    c_check = (out / "S2/c_check.txt").read_text() if (out / "S2/c_check.txt").is_file() else ""
    hold["S2 _C available"] = "_C available True" in c_check
    tests = (out / "S2/tests-C.txt").read_text() if (out / "S2/tests-C.txt").is_file() else ""
    last = tests.strip().splitlines()[-1] if tests.strip() else ""
    hold["S2 tests: no failure or error"] = "passed" in last and not re.search(r"\b(failed|error)", last)

    overlay = _json(out / "S3/check-overlay.json")
    image = _json(out / "S3/check-image.json")

    def rc(name):
        path = out / f"S3/{name}.rc.txt"
        return path.read_text().strip() if path.is_file() else ""

    hold["S3 check-sglang stdout is pure JSON (overlay and image)"] = overlay is not None and image is not None
    hold["S3 check-sglang overlay: rc 0, matches the pin 8a300d05"] = (
        rc("check-overlay") == "rc=0"
        and overlay is not None
        and overlay.get("matches_pin") is True
        and overlay.get("digest") == PIN_DIGEST
    )
    hold["S3 check-sglang image SGLang: rc 1, digest 17e5b35b, refused"] = (
        rc("check-image") == "rc=1"
        and image is not None
        and image.get("matches_pin") is False
        and str(image.get("digest") or "").startswith(IMAGE_DIGEST_PREFIX)
    )

    reported = {}
    for name in RUNS:
        run, base = summary.get(name), ref.get(name)
        if run is None or base is None:
            hold[f"{name}: present"] = False
            continue
        checks, ranks = run["checks"], run["ranks"]
        hold[f"{name}: pass"] = checks.get("pass") is True
        hold[f"{name}: readback clean on every rank"] = bool(checks.get("readback_clean")) and all(
            checks["readback_clean"].values()
        )
        hold[f"{name}: {args.forwards} forwards per rank"] = bool(checks.get("forwards")) and all(
            v == args.forwards for v in checks["forwards"].values()
        )
        hold[f"{name}: implementations as round 2"] = checks.get("implementations") == base["checks"].get(
            "implementations"
        )
        hold[f"{name}: sites per rank as round 2"] = {k: v["sites"] for k, v in ranks.items()} == {
            k: v["sites"] for k, v in base["ranks"].items()
        }
        repeat = checks.get("batch_repeat") or {}
        hold[f"{name}: batch_repeat 64/64 bitwise"] = repeat.get("rows") == 64 and repeat.get(
            "bitwise_equal_rows"
        ) == 64
        hold[f"{name}: TritonAttnBackend on every rank"] = all(
            (r.get("engine_config") or {}).get("full_attn_backend_class") == "TritonAttnBackend"
            for r in ranks.values()
        )
        if run.get("tp") == 2:
            hold[f"{name}: capture identical across ranks"] = (
                checks.get("capture_identical_across_ranks") is True
            )
        fixture = run.get("fixture") or {}
        hold[f"{name}: run.json records the fixture (c407f1df, 3 GDN + 1 attention)"] = (
            fixture.get("model_safetensors_sha256") == FIXTURE_SHA256
            and fixture.get("diagnostic_topology") is True
        )
        if name == "tp1-partial":
            hold[f"{name}: fixture weights verified before the engine"] = fixture.get("weights_verified") is True
        mine = dict(_leaves({k: v for k, v in run.items() if k not in NOT_COMPARED}))
        theirs = dict(_leaves({k: v for k, v in base.items() if k not in NOT_COMPARED}))
        diff = {
            key: {"round3": mine.get(key, "<absent>"), "round2": theirs.get(key, "<absent>")}
            for key in sorted(set(mine) | set(theirs))
            if mine.get(key, "<absent>") != theirs.get(key, "<absent>")
        }
        equal = sum(1 for key in set(mine) & set(theirs) if mine[key] == theirs[key])
        reported[name] = {"values_equal": equal, "differ": diff}

    verdict = {"all_must_hold": all(hold.values()), "must_hold": hold, "reported": reported}
    print(json.dumps(verdict, indent=1))
    return 0 if verdict["all_must_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
