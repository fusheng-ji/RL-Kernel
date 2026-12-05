# SPDX-License-Identifier: Apache-2.0
"""Compare two digest.py outputs from separate processes (and B200 for information).

    python compare.py <digest-a.json> <digest-b.json> <b200-digest.json>
"""

from __future__ import annotations

import json
import sys


def main() -> int:
    a, b = (json.load(open(path)) for path in sys.argv[1:3])
    same = a["rows"] == b["rows"]
    print("two_processes_identical", same)
    if not same:
        for name in a["rows"]:
            if a["rows"][name] != b["rows"].get(name):
                print("  differs", name)
    failed = a["failed_checks"] + b["failed_checks"]
    checks = sum(isinstance(v, bool) for row in a["rows"].values() for v in row.values())
    print("same_device_checks", checks, "failed", failed)
    try:  # informational only: bits may differ between B200 and H100
        ref = json.load(open(sys.argv[3]))["rows"]
        for name, row in a["rows"].items():
            keys = [k for k in row if k.endswith("_sha256")]
            same_keys = [k for k in keys if ref.get(name, {}).get(k) == row[k]]
            print(
                "informational_same_bits_as_b200", name, f"{len(same_keys)}/{len(keys)}", same_keys
            )
    except Exception as exc:  # noqa: BLE001
        print("informational_b200_compare_error", type(exc).__name__, exc)
    ok = same and not failed
    print("VERDICT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
