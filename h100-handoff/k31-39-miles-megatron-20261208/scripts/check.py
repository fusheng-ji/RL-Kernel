"""Gates of the item 39 H100 handoff, from a stage's run directory.

    python3 check.py g1|g2 <RUN> --reference <b200-reference.json>

Writes <RUN>/gates.json and <RUN>/summary.txt. The last line of summary.txt is
K31_39_<STAGE>_PASS or K31_39_<STAGE>_FAIL <failed gates>. Gates never compare H100 bits with
B200 bits: the reference supplies only structure (arm list, test count, visit counts per layer).
Arms in the reference's "reported_arms" (the 13-layer native arms, which need more than 80 GB)
are reported, never gated: their comparisons are skipped when they did not run.
"""

import argparse
import json
import re
import sys
from pathlib import Path


def load_json(path):
    text = Path(path).read_text()
    return json.loads(text[text.index("{"):])


def g1(run, ref):
    from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import readback

    out = run / "gates"
    gates, report = {}, {}

    log = (out / "pytest.log").read_text() if (out / "pytest.log").exists() else ""
    last = log.strip().splitlines()[-1] if log.strip() else ""
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", last)) else 0
    bad = re.search(r"\d+ (failed|error)", last)
    gates["G1.T unit tests"] = passed == ref["tests_passed"] and not bad
    report["pytest"] = last

    try:
        probe = load_json(out / "logp_paths_probe.json")
        kda = [e for p in probe.get("kda_paths", {}).values() for e in p.values()]
        gates["G1.P logprob-path probe"] = bool(probe.get("ok")) and len(kda) == 3 and all(
            e["exists"] and e["hooked"] for e in kda)
    except Exception as exc:
        gates["G1.P logprob-path probe"] = False
        report["probe_error"] = repr(exc)

    txt = (run / "gates.txt").read_text() if (run / "gates.txt").exists() else ""
    rcs = dict(re.findall(r"^(\S+) rc=(\d+)$", txt, re.M))
    optional = set(ref.get("reported_arms", ()))
    report["arm_rc"] = {a: rcs.get(a) for a in ref["arms"]}
    report["reported_arms_rc"] = {a: rcs.get(a) for a in sorted(optional)}
    gates["G1.A all gated arms ran"] = all(
        rcs.get(a) == "0" for a in ref["arms"] if a not in optional
    )

    cmp = {}
    for f in out.glob("cmp-*.json"):
        try:
            cmp[f.stem[4:]] = load_json(f)
        except Exception:
            pass
    report["compare"] = {k: {x: v.get(x) for x in ("logp_mismatched", "logp_tokens", "logp_max_abs",
                                                   "selected_mismatched", "selected_values",
                                                   "dx_mismatched")} for k, v in sorted(cmp.items())}

    def zero(pair):
        c = cmp.get(pair)
        return c is not None and c["logp_mismatched"] == 0 and c.get("selected_mismatched") in (None, 0)

    gates["G1.R strict repeatable (logp, selected)"] = all(zero(p) for p in (
        "l4-strict-a--l4-strict-b", "l13-strict-a--l13-strict-b",
        "sc-l4-strict-a--sc-l4-strict-b", "sc-l13-strict-a--sc-l13-strict-b"))
    gates["G1.N passthrough == native"] = all(zero(p) for p in (
        "l4-native--l4-pass", "sc-l4-native--sc-l4-pass"))
    v2v3 = cmp.get("l4-strict-v2--l4-strict-a")
    norm_w = "layers.0.self_attention.linear_attn.norm.weight"
    report["v2_vs_v3_norm_weight_grad_equal"] = None if v2v3 is None else v2v3.get(
        "grad_sha_equal", {}).get(norm_w)
    gates["G1.V ARITH v3 forward == v2 forward (logp)"] = zero("l4-strict-v2--l4-strict-a")

    rb_ok, rb_report = True, {}
    for arm in ref["arms"]:
        rbdir = out / arm / "rb"
        if not rbdir.is_dir():
            continue
        records = readback.load(rbdir, side="trainer")
        s = readback.summarize(records)
        profiles = {op: v.get("profile") for r in records for op, v in r["ops"].items()}
        layers = "13" if "l13" in arm else "4"
        visits = {op: v["visits"] for op, v in s["ops"].items()}
        entry = {op: v.get("entries") for op, v in s["ops"].items() if v.get("entries")}
        rb_report[arm] = {"arith": s["arith"], "complete": s["complete"], "profiles": profiles,
                          "fallback_free": s["fallback_free"], "visits": visits, "entries": entry,
                          "actual": {op: v["actual"] for op, v in s["ops"].items()}}
        if arm.endswith("-pass"):
            ok = (not s["fallback_free"]) and all(
                v["actual"] in ([], ["native"]) for v in s["ops"].values())
        elif arm == "l4-strict-v2":
            ok = (s["arith"] == ["v2"] and s["complete"] and s["fallback_free"]
                  and visits == ref["visits"][layers]
                  and s["ops"]["kda_norm"]["actual"] == ["cuda"]
                  and profiles.get("kda_norm") == "rmsnorm-gated-sigmoid-cuda-v1")
        elif arm == "l4-strict-v1":
            ok = (s["arith"] == ["v1"] and s["complete"] and s["fallback_free"]
                  and all(s["ops"][op]["requested"] == "native" and s["ops"][op]["actual"] in ([], ["native"])
                          for op in ("kda_conv", "kda_norm"))
                  and sum(1 for u in s["unbound"] if u.startswith(("kda_short_conv", "kda_gated_output_norm"))) == 2)
        else:
            logp_entry = "selected_log_probs_and_entropy" if arm.startswith("sc-") else "compute_log_probs"
            ok = (s["arith"] == ["v3"] and s["complete"] and s["fallback_free"]
                  and visits == ref["visits"][layers]
                  and profiles.get("kda_norm") == "rmsnorm-gated-sigmoid-cuda-v2"
                  and s["ops"]["kda_conv"]["actual"] == ["cuda"]
                  and s["ops"]["kda_norm"]["actual"] == ["cuda"]
                  and set(s["ops"]["kda_conv"]["entries"]) == {"weight_float32"}
                  and s["ops"]["logp"]["entries"] == {logp_entry: {"cuda": 1}})
        rb_report[arm]["ok"] = ok
        rb_ok &= ok
    expected_rb = [a for a in ref["arms"] if "strict" in a or a.endswith("-pass")]
    gates["G1.L readback (v3, complete, fallback-free, KDA conv/norm on cuda only)"] = rb_ok and all(
        a in rb_report for a in expected_rb)
    report["readback"] = rb_report

    dtype_ok, shas = True, {}
    for arm in ref["arms"]:
        f = out / arm / "result.json"
        if not f.exists():
            dtype_ok &= arm in optional
            continue
        r = json.loads(f.read_text())
        shas[arm] = {"logp_sha256": r.get("logp_sha256"), "selected_sha256": r.get("selected_sha256"),
                     "seconds": r.get("seconds"), "device": r.get("device")}
        conv = {k: v for k, v in r.get("forced_param_dtypes", {}).items() if "conv1d.weight" in k}
        dtype_ok &= bool(r.get("finite")) and bool(conv) and set(conv.values()) == {"torch.float32"}
    gates["G1.D finite, KDA conv weights FP32 as get_model leaves them"] = dtype_ok
    report["arms"] = shas
    lat = out / "kda_norm_latency.json"
    report["kda_norm_latency"] = json.loads(lat.read_text()) if lat.exists() else None
    return gates, report


def g2(run, ref):
    gates, report = {}, {}
    for tp in (2, 4):
        key = f"G2.TP{tp} strict == TP1 and run-to-run (logp, grad)"
        try:
            d = load_json(run / f"tp{tp}.json")
        except Exception as exc:
            gates[key] = False
            report[f"tp{tp}"] = f"no result: {exc!r}"
            continue
        report[f"tp{tp}"] = d
        gates[key] = (d.get("tp") == tp and all(d.get(k) is True for k in (
            "all_ranks_bitwise_logp", "strict_run_to_run_logp_bitwise", "strict_run_to_run_grad_bitwise",
            "strict_tp_vs_tp1_logp_bitwise", "strict_tp_vs_tp1_grad_bitwise", "padded_ids_zero"))
            and d.get("readback_entry_visits") == ref["tp_readback_entry_visits"])
    return gates, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("g1", "g2"))
    ap.add_argument("run")
    ap.add_argument("--reference", required=True)
    a = ap.parse_args()
    run, ref = Path(a.run), json.load(open(a.reference))
    gates, report = (g1 if a.stage == "g1" else g2)(run, ref)
    failed = [k for k, v in gates.items() if not v]
    (run / "gates.json").write_text(json.dumps({"gates": gates, "report": report}, indent=1, sort_keys=True))
    lines = [f"{'PASS' if v else 'FAIL'}  {k}" for k, v in gates.items()]
    if a.stage == "g1":
        for pair, c in report["compare"].items():
            sel = "" if c["selected_mismatched"] is None else f" selected {c['selected_mismatched']}/{c['selected_values']}"
            lines.append(f"  cmp {pair:40s} logp {c['logp_mismatched']}/{c['logp_tokens']}{sel}")
        lines.append(f"  reported arms rc {report['reported_arms_rc']}")
        lines.append(f"  v2 vs v3 KDA norm weight grad equal: {report['v2_vs_v3_norm_weight_grad_equal']}")
        for row in (report["kda_norm_latency"] or {}).get("rows", []):
            lines.append(f"  latency {row['impl']:20s} fwd {row['fwd_ms']:.3f} ms  fwd+bwd {row['fwd_bwd_ms']:.3f} ms")
    tag = f"K31_39_{a.stage.upper()}"
    lines.append(f"{tag}_PASS" if not failed else f"{tag}_FAIL {'; '.join(failed)}")
    (run / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
