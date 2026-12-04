# SPDX-License-Identifier: Apache-2.0
"""AK0: record versions, the GPU and the code identity (git blob hashes of the kernel files)."""

import hashlib
import json
import os
import sys


def blob_sha1(path):
    with open(path, "rb") as f:
        data = f.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main(out_path):
    import torch
    import triton

    repo = os.environ["REPO"]
    this = os.environ["THIS"]
    expected = {}
    with open(os.path.join(this, "reference", "code-blobs.txt")) as f:
        for line in f:
            if line.strip():
                sha, rel = line.split()
                expected[rel] = sha
    blobs = {rel: blob_sha1(os.path.join(repo, rel)) for rel in expected}
    import rl_engine.models.inkling2.strict_attention  # noqa: F401  (pure Triton, no _C)

    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": "%d.%d" % torch.cuda.get_device_capability(),
        "blobs": blobs,
        "blobs_match": blobs == expected,
        "rl_engine_C_imported": any(m.startswith("rl_engine._C") for m in sys.modules),
    }
    try:
        from sglang.kernels.ops.attention import flash_attention_v4  # noqa: F401

        info["fa4_importable"] = True
    except Exception as exc:  # noqa: BLE001 - FA4 is an optional comparator
        info["fa4_importable"] = False
        info["fa4_import_error"] = repr(exc)[:300]
    with open(out_path, "w") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    print(json.dumps(info, indent=1, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
