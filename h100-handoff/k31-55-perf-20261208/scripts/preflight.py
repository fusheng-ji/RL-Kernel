# SPDX-License-Identifier: Apache-2.0
"""Row 55 H100 preflight, run inside the Miles Kimi-K3.1 image on every node of a cell.

    python3 preflight.py --w <W> --work <WORK> --layers 4 --gpus 4 [--node-only] --out <json>

Exit 3: identity, tree or input mismatch (a setup problem, not a result).
Exit 96: a visible GPU holds memory (busy node; rerun with a new TAG, not a result).
--node-only checks only the GPUs and the image (the second node of a 2-node cell).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = json.load(open(os.path.join(HERE, "..", "reference", "expected_identity.json")))


def git(repo: str, *args: str) -> str:
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else f"ERR {r.stderr.strip()[:200]}"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--idle-max-mib", type=int, default=1024)
    ap.add_argument("--node-only", action="store_true")
    ap.add_argument(
        "--capability", default="9.0", help="9.0 on H100; 10.0 only for the B200 dry run"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    got: dict = {}
    bad: list[str] = []

    import torch

    got["torch"], got["cuda"] = torch.__version__, torch.version.cuda
    got["triton"] = importlib.import_module("triton").__version__
    sglang_dir = os.path.dirname(str(importlib.import_module("sglang").__file__))
    got["sglang_commit"] = git(sglang_dir, "rev-parse", "HEAD")
    got["image_miles_commit"] = git("/root/miles", "rev-parse", "HEAD")
    got["megatron_commit"] = git("/root/Megatron-LM", "rev-parse", "HEAD")
    for k in ("torch", "cuda", "triton", "sglang_commit", "image_miles_commit", "megatron_commit"):
        if got[k] != EXPECTED[k]:
            bad.append(f"{k}: {got[k]} != {EXPECTED[k]}")

    n = torch.cuda.device_count()
    caps = {tuple(torch.cuda.get_device_capability(i)) for i in range(n)}
    got["gpus"], got["capability"] = n, sorted(caps)
    want = tuple(int(x) for x in a.capability.split("."))
    if n != a.gpus or caps != {want}:
        bad.append(f"need {a.gpus} visible GPUs of capability {want}, got {n} with {sorted(caps)}")
    used = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout.split()
    got["gpu_used_mib"] = [int(x) for x in used]
    busy = [int(x) for x in used if int(x) > a.idle_max_mib]

    if not a.node_only:
        got["w_head"] = git(a.w, "rev-parse", "HEAD")
        dirty = git(a.w, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            bad.append(f"<W> tree is not clean: {dirty[:300]}")
        miles = os.path.join(a.work, "src", "miles-e48b551")
        got["miles_commit"] = git(miles, "rev-parse", "HEAD")
        if got["miles_commit"] != EXPECTED["miles_commit"]:
            bad.append(f"Miles {got['miles_commit']} != {EXPECTED['miles_commit']}")
        if git(miles, "status", "--porcelain", "--untracked-files=no"):
            bad.append("Miles checkout is not clean")
        fix = os.path.join(a.work, "fixtures", f"k31-{a.layers}l-896e")
        man = os.path.join(fix, "fixture_manifest.json")
        if not os.path.isfile(man):
            bad.append(f"no fixture for {a.layers} layers: run stage P0 first")
        else:
            m = json.load(open(man))
            exp = EXPECTED["fixture_b200"][str(a.layers)]
            got["fixture"] = {
                k: m.get(k) for k in ("keyset_sha256", "weights_sha256", "total_bytes")
            }
            if m.get("keyset_sha256") != exp["keyset_sha256"]:
                bad.append(
                    "fixture keyset differs from the B200 fixture (wrong template or layers)"
                )
            # weights: reported, not gated (generated on the local GPU)
            got["fixture_weights_equal_b200"] = m.get("weights_sha256") == exp["weights_sha256"]
            for f, h in EXPECTED["tokenizer_sha256"].items():
                if f == "config.json":  # the fixture writes its own config, cut to the layers
                    continue
                p = os.path.join(fix, f)
                if not os.path.isfile(p) or sha256(p) != h:
                    bad.append(f"fixture tokenizer file {f} missing or not the pinned revision")
        data = os.path.join(a.work, "data", "dapo-math-17k", "dapo-math-17k.jsonl")
        if not os.path.isfile(data):
            bad.append("no dapo-math-17k.jsonl: run stage P0 first")
        else:
            got["dataset_sha256"] = sha256(data)
            got["dataset_equal_b200"] = got["dataset_sha256"] == EXPECTED["dataset_sha256_b200"]
        digest = os.path.join(a.work, "images", "miles-kimi-k31.sqsh.sha256")
        if not os.path.isfile(digest):
            bad.append("no image digest file: run stage P0 first")

    got["problems"] = bad
    got["busy_gpus_mib"] = busy
    with open(a.out, "w") as f:
        json.dump(got, f, indent=1, sort_keys=True)
    print(json.dumps(got, indent=1, sort_keys=True))
    if bad:
        print("PREFLIGHT FAILED (exit 3):", *bad, sep="\n  ")
        return 3
    if busy:
        print(f"GPUs not idle ({busy} MiB > {a.idle_max_mib}): exit 96, rerun with a new TAG")
        return 96
    return 0


if __name__ == "__main__":
    sys.exit(main())
