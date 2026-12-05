"""T14d: compare the four encoder processes on every rank and write summary.json (stdlib only).

    python -I t14d_compare.py <OUT>

For observe-1, observe-2, strict-1 and strict-2 (vLLM-Omni DiT TP 4, text encoder TP 4):
* setting: each rank's ``text_encoder_cudnn_sdp`` from ``rlk_e2e_install`` and whether cuDNN SDPA
  was enabled at the encoder's first forward (the diagnostic's process state);
* per pair of processes: whether ``prompt_embeds`` is equal, and per rank the first differing
  encoder record and the differing all-reduces of the encoder group;
* the cost (``cost.json``, from cost.py), when present.
"""

import itertools
import json
import sys
from pathlib import Path

RUNS = ("observe-1", "observe-2", "strict-1", "strict-2")


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def run(out: Path, name: str) -> dict:
    d = out / "c" / name
    mode = name.split("-")[0]
    arm = "P-P" if mode == "observe" else "P-R"
    rec = load(d / "arms" / f"t2i_upscaled.{arm}.r0.json")
    diag = load(d / f"diag-encoder-{mode}.json")
    proc = load(d / f"process-{mode}.json")
    return {
        "prompt_embeds": rec["inputs"]["prompt_embeds"] if rec else None,
        "ranks": diag["ranks"] if diag else None,
        "e2e_install": proc.get("e2e_install") if proc else None,
    }


def first_record(a: dict, b: dict):
    for ra, rb in zip(a["records"], b["records"]):
        if (ra["module"], ra["call"]) != (rb["module"], rb["call"]):
            return {"order_differs": [ra["module"], rb["module"]]}
        fields = [f for f in ("in", "partial", "out") if ra.get(f) != rb.get(f)]
        if fields:
            return {"module": ra["module"], "call": ra["call"], "fields": fields}
    return None


def main() -> int:
    out = Path(sys.argv[1])
    runs = {n: run(out, n) for n in RUNS}
    setting = {}
    for n, r in runs.items():
        setting[n] = {
            "text_encoder_cudnn_sdp": (
                [x.get("text_encoder_cudnn_sdp") for x in r["e2e_install"]]
                if r["e2e_install"]
                else None
            ),
            "cudnn_sdpa_at_first_forward": (
                [x["state"]["first_forward"]["sdpa"]["cudnn"] for x in r["ranks"]]
                if r["ranks"]
                else None
            ),
        }
    pairs = {}
    for x, y in itertools.combinations(RUNS, 2):
        a, b = runs[x], runs[y]
        pair: dict = {
            "prompt_embeds_equal": a["prompt_embeds"] is not None
            and a["prompt_embeds"] == b["prompt_embeds"]
        }
        if a["ranks"] and b["ranks"]:
            pair["ranks"] = {}
            for ra, rb in zip(a["ranks"], b["ranks"]):
                ars = [
                    i
                    for i, (p, q) in enumerate(zip(ra["all_reduces"], rb["all_reduces"]))
                    if p != q
                ]
                pair["ranks"][str(ra["rank"])] = {
                    "first_differing_record": first_record(ra, rb),
                    "differing_all_reduces": ars,
                }
        pairs[f"{x} vs {y}"] = pair
    all_equal = all(p["prompt_embeds_equal"] for p in pairs.values()) and all(
        r["first_differing_record"] is None and not r["differing_all_reduces"]
        for p in pairs.values()
        for r in p.get("ranks", {"x": {"first_differing_record": "missing"}}).values()
    )
    off = all(
        s["text_encoder_cudnn_sdp"]
        and not any(s["text_encoder_cudnn_sdp"])
        and s["cudnn_sdpa_at_first_forward"] is not None
        and not any(s["cudnn_sdpa_at_first_forward"])
        for s in setting.values()
    )
    summary = {
        "cudnn_sdpa_off_everywhere": off,
        "all_four_processes_equal_on_every_rank": all_equal,
        "setting": setting,
        "pairs": pairs,
        "cost": load(out / "cost.json"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
