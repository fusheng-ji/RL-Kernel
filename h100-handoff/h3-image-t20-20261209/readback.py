"""T20: write <run>/encoder.json from the rollout tool's own rollout.json.

encoder_compare.py (T17b) gates on encoder.json, which T17b's encoder_rollout.py writes for the
control tree. At b83bdd64b the tool itself sets text_encoder_cudnn_sdp=False and reads every rank
back into rollout.json.
"""

import json
import sys
from pathlib import Path

for run in map(Path, sys.argv[1:]):
    r = json.loads((run / "rollout.json").read_text())
    ranks = r.get("text_encoder_cudnn_sdp_per_rank") or []
    out = {
        "source": "rollout.json",
        "requested_text_encoder_cudnn_sdp": r.get("text_encoder_cudnn_sdp"),
        "readback_cudnn_sdp": [str(x) for x in ranks],
        "ok": r.get("text_encoder_cudnn_sdp") is False and bool(ranks) and not any(ranks),
    }
    (run / "encoder.json").write_text(json.dumps(out, indent=1) + "\n")
    print(run.name, out)
