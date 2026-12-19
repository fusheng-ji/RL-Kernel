"""Record the build and the GPU, and refuse a GPU this handoff is not for."""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import triton

from rl_engine.backends.extension import _C

query = ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"]
capability = torch.cuda.get_device_capability(0)
record = {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "triton": triton.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "capability": list(capability),
    "driver_and_memory": subprocess.check_output(query, text=True).splitlines()[0],
    # both sides resolved: a checkout reached through a symlink answers with either form
    "extension_in_tree": Path(_C.__file__).resolve().is_relative_to(Path.cwd().resolve()),
    "extension": _C.__file__,
}
try:  # the backend is the point of this handoff, so record why it is missing when it is
    from rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear import resolve_backend

    name, module, info = resolve_backend(torch.device("cuda", 0))
    record["backend"] = {
        "name": name,
        "deep_gemm": info.version,
        "nvcc": info.nvcc_version,
        "num_sms": info.num_sms,
    }
except Exception as error:  # noqa: BLE001 - the message is the result
    record["backend"] = {"error": f"{type(error).__name__}: {error}"}
Path(sys.argv[1]).write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record))
assert record["extension_in_tree"], "rl_engine loads an extension from another checkout"
# FP8SM90_DRY_RUN=1 is for a rehearsal on another GPU; check.py then reports the SM90 gates
# as not met, because nothing this handoff asks about was measured.
assert capability == (9, 0) or os.environ.get("FP8SM90_DRY_RUN") == "1", "not an SM90 GPU"
