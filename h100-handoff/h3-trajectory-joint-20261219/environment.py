"""Record the build and the GPU, and refuse a GPU this handoff is not for."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import triton

from rl_engine.backends.extension import _C

h3 = importlib.import_module("rl_engine._H3_C")
query = ["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"]
capability = torch.cuda.get_device_capability(0)
record = {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "triton": triton.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "capability": list(capability),
    "driver_and_memory": subprocess.check_output(query, text=True).splitlines()[0],
    "extensions_in_tree": all(m.__file__.startswith(os.getcwd()) for m in (_C, h3)),
}
Path(sys.argv[1]).write_text(json.dumps(record, indent=1) + "\n")
print(json.dumps(record))
assert record["extensions_in_tree"], "rl_engine loads an extension from another checkout"
# H3J_DRY_RUN=1 is for a rehearsal on another GPU; check.py then reports its SM90 gates as not met.
assert capability == (9, 0) or os.environ.get("H3J_DRY_RUN") == "1", "not an SM90 GPU"
