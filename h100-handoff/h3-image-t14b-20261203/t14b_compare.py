"""T14b: compare the diagnostic outputs and write summary.json (standard library only).

    python -I t14b_compare.py <OUT>

A  op traces: op-<build>-pin<on|off>.json, the first node whose digest differs between the two
   builds (pin on, pin off), and the interim GEMM's PTX instruction mix.
B  the candidate's cross-build replay (replay-stack-in-vllm-build.json) and the Diffusers repeats.
C  the vLLM-Omni TP 4 text encoder in four processes (observe-1, observe-2, strict-1, strict-2):
   prompt_embeds per process, and for each pair the first differing encoder record and the
   first differing all-reduce of the encoder group, and the process-state fields that differ.
"""

import json
import sys
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def first_diff(a, b):
    for name in a["order"]:
        if a["digests"].get(name) != b["digests"].get(name):
            return name
    return None


def part_a(out: Path) -> dict:
    res = {}
    for pin in ("on", "off"):
        a, b = load(out / f"op-213-pin{pin}.json"), load(out / f"op-214-pin{pin}.json")
        if a is None or b is None:
            res[f"pin {pin}"] = "missing"
            continue
        res[f"pin {pin}"] = {
            "builds": [f"{a['torch']} triton {a['triton']}", f"{b['torch']} triton {b['triton']}"],
            "velocity_equal": a["velocity"] == b["velocity"],
            "first_differing_node": first_diff(a, b),
            "nodes": len(a["order"]),
            "ptx_213": a["interim_gemm_ptx"],
            "ptx_214": b["interim_gemm_ptx"],
        }
    on13, off13 = load(out / "op-213-pinon.json"), load(out / "op-213-pinoff.json")
    if on13 and off13:
        res["torch 2.13: pin on = pin off"] = on13["velocity"] == off13["velocity"]
        # the arm is this run's Diffusers R/R (torch 2.13, pin on): its recorded step-0 velocity
        res["torch 2.13 pin on velocity = the Diffusers arm's step 0"] = (
            on13["velocity"] == on13.get("recorded_step0_velocity")
        )
    return res


def part_b(out: Path) -> dict:
    replay = load(out / "replay-stack-in-vllm-build.json")
    res: dict = {"replay": None, "diffusers_repeats_equal": {}}
    if replay:
        res["replay"] = {
            k: {"equal": v.get("equal"), "first_drift": v.get("first_drift")}
            for k, v in replay["replays"].items()
        }
    arms = out / "diffusers" / "arms"
    for r0 in sorted(arms.glob("*.r0.json")) if arms.exists() else []:
        r1 = r0.with_name(r0.name.replace(".r0.json", ".r1.json"))
        a, b = load(r0), load(r1)
        if a and b:
            res["diffusers_repeats_equal"][r0.name[: -len(".r0.json")]] = (
                a.get("final_rows_sha256") == b.get("final_rows_sha256") and not a.get("error")
            )
    return res


def flat(o, p=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(flat(v, f"{p}/{k}"))
    else:
        out[p] = o
    return out


def part_c(out: Path) -> dict:
    runs = {}
    for name in ("observe-1", "observe-2", "strict-1", "strict-2"):
        d = out / "c" / name
        mode = name.split("-")[0]
        diag = load(d / f"diag-encoder-{mode}.json")
        arm = "P-P" if mode == "observe" else "P-R"
        rec = load(d / "arms" / f"t2i_upscaled.{arm}.r0.json")
        runs[name] = {
            "prompt_embeds": rec["inputs"]["prompt_embeds"] if rec else None,
            "diag": diag["ranks"][0] if diag else None,
        }
    res: dict = {"prompt_embeds": {k: v["prompt_embeds"] for k, v in runs.items()}, "pairs": {}}
    for x, y in (("observe-1", "observe-2"), ("strict-1", "strict-2"), ("observe-1", "strict-1")):
        a, b = runs[x]["diag"], runs[y]["diag"]
        pair: dict = {"prompt_embeds_equal": runs[x]["prompt_embeds"] == runs[y]["prompt_embeds"]}
        if a and b:
            first = None
            for ra, rb in zip(a["records"], b["records"]):
                if (ra["module"], ra["call"]) != (rb["module"], rb["call"]):
                    first = {"order_differs": [ra["module"], rb["module"]]}
                    break
                fields = [f for f in ("in", "partial", "out") if ra.get(f) != rb.get(f)]
                if fields:
                    first = {"module": ra["module"], "class": ra["class"], "call": ra["call"],
                             "fields": fields}
                    break
            pair["first_differing_record"] = first
            # the encoder group's all-reduces: input (the local partial) and reduced output
            pair["all_reduces"] = [len(a["all_reduces"]), len(b["all_reduces"])]
            first_ar = None
            for i, (ra, rb) in enumerate(zip(a["all_reduces"], b["all_reduces"])):
                fields = sorted(k for k in set(ra) | set(rb) if ra.get(k) != rb.get(k))
                if fields:
                    first_ar = {"index": i, "call": ra.get("call"), "fields": fields}
                    break
            pair["first_differing_all_reduce"] = first_ar
            for when in ("install", "first_forward"):
                fa, fb = flat(a["state"][when] or {}), flat(b["state"][when] or {})
                pair[f"state_differs_{when}"] = {
                    k: [fa.get(k), fb.get(k)]
                    for k in sorted(set(fa) | set(fb))
                    if fa.get(k) != fb.get(k) and "free_bytes" not in k
                }
        res["pairs"][f"{x} vs {y}"] = pair
    return res


def main() -> int:
    out = Path(sys.argv[1])
    summary = {"A_op_trace": part_a(out), "B_candidate_replay": part_b(out), "C_encoder": part_c(out)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
