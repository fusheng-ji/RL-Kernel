# T14 (reported, not a gate): each runtime's own preprocessing (P start, last repeat) against the
# R bundle's start and against Diffusers' P start, split into reference rows and target (noise)
# rows. CPU only; run with the Diffusers venv after merge.
# usage: python -I start_diff.py RESULTS_DIR OUT_JSON
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

res, out = Path(sys.argv[1]), Path(sys.argv[2])
DIRS = [
    d for d in ("diffusers", "vllm_omni", "vllm_omni_tp4", "sglang") if (res / d / "arms").is_dir()
]


def rel(a, b):
    a, b = a.float(), b.float()
    n = b.norm().item()
    return 0.0 if torch.equal(a, b) else ((a - b).norm().item() / n if n else float("inf"))


report = {"dirs": DIRS}
for fx in ["t2i_upscaled", "edit_two_refs"]:
    rec = json.loads((res / "diffusers" / "arms" / f"{fx}.R-R.r1.json").read_text())
    nref = int(rec["inputs"].get("num_reference_rows") or 0)
    bundle = load_file(str(res / "diffusers" / "arms" / f"{fx}.R-R.r1.start.safetensors"))
    starts = {d: load_file(str(res / d / "arms" / f"{fx}.P-P.r1.start.safetensors")) for d in DIRS}
    for base_name, base in [("R bundle", bundle), ("Diffusers P", starts["diffusers"])]:
        for d, s in starts.items():
            a, b = s["start_rows"], base["start_rows"]
            report[f"{fx}/{d} P vs {base_name}"] = {
                "text_token_tags_equal": bool(
                    torch.equal(s["text_token_tags"], base["text_token_tags"])
                ),
                "prompt_embeds_rel_l2": rel(s["prompt_embeds"], base["prompt_embeds"]),
                "reference_rows_rel_l2": rel(a[:nref], b[:nref]) if nref else None,
                "target_rows_rel_l2": rel(a[nref:], b[nref:]),
            }
out.write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps(report, indent=1))
