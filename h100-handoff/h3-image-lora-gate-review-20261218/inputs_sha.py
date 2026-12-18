"""SHA-256 of every captured input tensor, compared with the B200 capture's (report only).

    python inputs_sha.py <capture dir> <b200-inputs-sha256.json> <out json>
"""

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file


def sha(t):
    t = t.contiguous().cpu()
    return hashlib.sha256(t.view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def main() -> int:
    capture, b200_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    b200 = json.loads(b200_path.read_text())
    record = {}
    for name in ("t2i_upscaled", "edit_two_refs"):
        tensors = load_file(str(capture / f"{name}.inputs.safetensors"))
        mine = {k: sha(v) for k, v in sorted(tensors.items())}
        record[name] = mine
        theirs = b200[f"b200.{name}"]
        same = sorted(k for k in mine if theirs.get(k) == mine[k])
        differ = sorted(k for k in mine if theirs.get(k) != mine[k])
        print(f"{name}: {len(same)} tensors equal to B200, {len(differ)} differ")
        print(f"  equal: {' '.join(same) or '-'}")
        print(f"  differ: {' '.join(differ) or '-'}")
    out.write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
