# SPDX-License-Identifier: Apache-2.0
"""S3 preflight: SGLang must be imported from the <SGL> overlay, with the validated source digest.

usage: python preflight_gate.py <SGL>   (run with PYTHONPATH=<SGL>/python:<A>)

The image's pip metadata says sglang 0.5.24.dev105+g6840aa6 whatever is on PYTHONPATH; the adapter
does not use that string. It hashes the 15 seam files of the SGLang it actually imports and accepts
only sglang-miles 297e54fd. Exit 97 (with STOP and the reason) when that would fail, so no engine
run starts on the wrong SGLang.
"""

import json
import pathlib
import sys

import sglang

from rl_engine.integrations.engines.rollout.sglang import qwen3_5_moe as q

overlay = (pathlib.Path(sys.argv[1]) / "python" / "sglang").resolve()
root = pathlib.Path(sglang.__file__).resolve().parent
identity = q.sglang_identity(root)
refusal = q.source_refusal(identity)
print(
    json.dumps(
        {
            "imported_from_overlay": root == overlay,
            "dist_version": identity["dist_version"],
            "digest": identity["digest"],
            "tested": identity["tested"],
            "refusal": refusal,
        },
        indent=1,
    )
)
if root != overlay:
    print(f"STOP: sglang is imported from {root}, not from the <SGL> overlay {overlay}")
    sys.exit(97)
if refusal:
    print(f"STOP: {refusal}")
    sys.exit(97)
print(
    "OK: the imported SGLang is sglang-miles 297e54fd; the dist version above is the image's pip "
    "metadata and is expected to differ"
)
