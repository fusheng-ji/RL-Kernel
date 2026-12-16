# SPDX-License-Identifier: Apache-2.0
"""Build reference/b200-reference.json from a B200 run of this package.

Names, spec digest and counts only.

    python make_reference.py <g43 run dir> > ../reference/b200-reference.json

Frame, PCM and manifest hashes are deliberately not recorded: they derive from the weights.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    run = Path(sys.argv[1])
    p1, p2 = (json.loads((run / "private" / f"p{i}.json").read_text()) for i in (1, 2))
    counts = next(c for c in p1["checks"] if c["name"] == "frame_counts_follow_released_rule")[
        "counts"
    ]
    whole = next(c for c in p1["checks"] if c["name"] == "whole_decode_equals_chunked_decode")[
        "pass"
    ]
    out = {
        "_note": "B200 results of the row 43 commit (3e5505f04, one B200, torch 2.11.0+cu130, "
        "the released engine's env). Check names, the spec digest (built from public file "
        "hashes), frame counts. No frame, PCM or manifest hash.",
        "stage": {
            "check_names_p1": [c["name"] for c in p1["checks"]],
            "check_names_p2": [c["name"] for c in p2["checks"]],
            "spec_digest": p1["digests"]["spec"],
            "frame_counts": counts,
            "whole_equals_chunked": whole,
        },
    }
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
