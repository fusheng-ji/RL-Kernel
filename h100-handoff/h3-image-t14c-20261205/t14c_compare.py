"""T14c: compare the outputs and write summary.json (standard library only).

    python -I t14c_compare.py <OUT>

A  op traces (T14b's part A, unchanged): per pin, whether torch 2.13 and 2.14 give the same
   step-0 velocity of t2i_upscaled R/R, and the first node that differs.
B  the Diffusers strict arms replayed in torch 2.14 (T14b's part B, unchanged).
H  the head check: per case, whether the two builds give the same chunk-GEMM partials, the same
   merge (this branch) and the same tl.sum merge (the replaced one).
"""

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "t14b_compare", HERE.parent / "h3-image-t14b-20261203" / "t14b_compare.py"
)
t14b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t14b)


def part_h(out: Path) -> dict:
    a, b = t14b.load(out / "head-213.json"), t14b.load(out / "head-214.json")
    if a is None or b is None:
        return {
            "missing": [n for n, x in (("head-213.json", a), ("head-214.json", b)) if x is None]
        }
    res: dict = {
        "builds": [f"{a['torch']} triton {a['triton']}", f"{b['torch']} triton {b['triton']}"],
        "capability": [a["capability"], b["capability"]],
        "cases": {},
    }
    for name, x in a["cases"].items():
        y = b["cases"][name]
        res["cases"][name] = {
            "shape": x["shape"],
            "chunks": x["chunks"],
            "partials_equal": x["partial"] == y["partial"],
            "merge_equal": x["merge"] == y["merge"],
            "merge_tl_sum_equal": x["merge_tl_sum"] == y["merge_tl_sum"],
            "wrapper_equal": x["wrapper"] == y["wrapper"],
            "wrapper_is_merge": [x["wrapper_is_merge"], y["wrapper_is_merge"]],
            "max_rel_err": {
                "merge": [x["max_rel_err_merge"], y["max_rel_err_merge"]],
                "merge_tl_sum": [x["max_rel_err_merge_tl_sum"], y["max_rel_err_merge_tl_sum"]],
            },
        }
    return res


def main() -> int:
    out = Path(sys.argv[1])
    summary = {
        "A_op_trace": t14b.part_a(out),
        "B_candidate_replay": t14b.part_b(out),
        "H_head_check": part_h(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
