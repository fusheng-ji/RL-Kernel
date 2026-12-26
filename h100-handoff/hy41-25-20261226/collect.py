"""One line per layout from the test reports. Usage: python collect.py <OUT>/raw"""

import json
import pathlib
import sys

out = pathlib.Path(sys.argv[1])
print("Mean absolute log-prob difference per token, vLLM against the FP32 PyTorch reference")
head = (
    "layout",
    "targets",
    "no LoRA",
    "same LoRA",
    "LoRA effect",
    "worst",
    "zero-B",
    "stale",
    "reset",
)
print(" | ".join(head))
for name in ("vl", "text", "tp2", "ep2", "tp4", "ep4"):
    path = out / f"report-{name}.json"
    if not path.is_file():
        print(f"{name} | no report")
        continue
    d = json.loads(path.read_text())
    rows = [r for k, r in d["targets"].items() if k.split(":")[0] == name]
    if not rows:
        print(f"{name} | no target ran")
        continue
    same = [r["vs_reference_mean"] for r in rows]
    without = [r["vs_reference_without_lora_mean"] for r in rows]
    zero = [r["changed"] for r in d.get(f"zero_b_vs_base_{name}", []) if r["prompt"] == "short"]
    stale = d.get(f"stale_prefix_{name}", {})
    print(
        f"{name} | {len(rows)} | {d.get(f'base_vs_reference_mean_{name}', float('nan')):.3f}"
        f" | {min(same):.3f}-{max(same):.3f} | {min(without):.2f}-{max(without):.2f}"
        f" | {max(a / b for a, b in zip(same, without)):.2f}"
        f" | {max(zero) if zero else 'not run'}"
        f" | {stale.get('stale_vs_fresh', float('nan')):.2f}"
        f" | {stale.get('reset_vs_fresh', float('nan')):.2f}"
    )
print("worst: largest 'same LoRA' / 'without LoRA' of a target (the tests need < 0.5)")
print("zero-B: log-probs of the 192-token prompt, of 191, that a zero-B adapter changes")
print("stale / reset: first new token, old cache pages / pages after a reset, against fresh ones")
