"""Gates of the row 54 H100 handoff. Writes <RUN>/gates.json and <RUN>/summary.txt.

    python3 check.py f0|s1|s2|s3|s3n2|s4 <RUN> --reference <b200-reference.json> \
        [--nodes N --gpus-per-node G]

summary.txt ends with K31_54_<STAGE>_PASS or K31_54_<STAGE>_FAIL. Every value the gates do not
decide
(step-0 gap, per-step gaps, seconds, the B200 numbers) is reported next to them.
"""

import argparse
import json
import sys
from pathlib import Path

UPDATES = {"u10": 10, "u3": 3}


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def idle(r: dict) -> bool:
    """A process that loaded the bindings but never ran the model (e.g. Miles' driver)."""
    ops = r.get("ops")
    return (
        isinstance(ops, dict)
        and bool(ops)
        and all(isinstance(v, dict) and not v.get("visits") for v in ops.values())
    )


def readback(cell: Path) -> list:
    out = []
    for f in sorted((cell / "readback").glob("*.jsonl")) if (cell / "readback").is_dir() else []:
        lines = [ln for ln in f.read_text(errors="replace").splitlines() if ln.strip()]
        if lines:
            try:
                out.append(json.loads(lines[-1]))
            except ValueError:
                out.append(
                    {"side": "?", "complete": False, "fallback_free": False, "unreadable": f.name}
                )
    return out


def ledger_through_updates(cell: Path) -> dict:
    """Per rollout file: does the SGLang ledger keep counting across weight updates?

    S3N2 runs with SGLang's base host copy off, so every update releases and resumes the
    weights region. In r3 the ledger's counters came back zeroed after the first update.
    Per rank: ``resets`` (cumulative) on the last line, and each seam's strict count on
    the last line against the last line still at the first weight version.
    """
    out = {}
    d = cell / "readback"
    for f in sorted(d.glob("rollout-*.jsonl")) if d.is_dir() else []:
        first_v = pre = last = None
        n = 0
        with f.open(errors="replace") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if idle(r) or not isinstance(r.get("ledger"), dict):
                    continue
                n += 1
                v = r.get("weight_version")
                if first_v is None:
                    first_v = v
                if v == first_v:
                    pre = r
                last = r
        if last is None:
            continue
        seams_pre = (pre or {}).get("ledger", {}).get("seams", {})
        seams_last = last["ledger"].get("seams", {})
        ran = sorted(s for s, x in seams_pre.items() if x.get("strict"))
        out[f.name] = {
            "lines": n,
            "first_weight_version": first_v,
            "last_weight_version": last.get("weight_version"),
            "resets": last["ledger"].get("resets"),
            "forwards_pre_update": (pre or {}).get("ledger", {}).get("forwards"),
            "forwards_last": last["ledger"].get("forwards"),
            "seams_not_growing": [
                s
                for s in ran
                if int(seams_last.get(s, {}).get("strict") or 0)
                <= int(seams_pre[s].get("strict") or 0)
            ],
            "native_last": sum(int(x.get("native") or 0) for x in seams_last.values()),
        }
    return out


def cell_gates(run: Path, name: str, ranks: int) -> tuple[dict, dict]:
    cell = run / name
    rc = (run / f"{name}.rc").read_text().split() if (run / f"{name}.rc").exists() else ["?", "?"]
    rep = load(cell / "row54" / "report.json")
    launch = load(cell / "launch.json") or {}
    g: dict = {"rc0": rc[0] == "0", "report": rep is not None}
    info: dict = {"rc": rc[0], "seconds": rc[1] if len(rc) > 1 else None}
    if rep is None:
        return g, info
    s, steps, ups = rep["summary"], rep["steps"], rep["updates"]
    strict = launch.get("arm") == "strict"
    control = launch.get("control", "none")
    info.update(
        {
            "arm": launch.get("arm"),
            "control": control,
            "loss": launch.get("loss"),
            "layout": {"trainer": launch.get("trainer"), "rollout": launch.get("rollout")},
            "updates": s["updates"],
            "valid_updates": s["valid_updates"],
            "checker_accepted": s["checker_accepted"],
            "checker_pass": s["checker_pass"],
            "checker_error": s["checker_error"],
            "step0_mean_abs_diff": s.get("step0_mean_abs_diff"),
            "kernel_mean_abs_diff_median": s["kernel_mean_abs_diff_median"],
            "kernel_mismatch_tokens": s["kernel_mismatch_tokens"],
            "kernel_compared_tokens": s["kernel_compared_tokens"],
            "per_step": [
                {
                    k: x.get(k)
                    for k in (
                        "step",
                        "mean_abs_diff",
                        "max_abs_diff",
                        "mismatched_tokens",
                        "tokens",
                        "version_lag",
                        "adapter_lag",
                        "rollout_ranks",
                        "same_policy",
                        "sample_mean_abs_diff_max",
                        "outlier_samples",
                    )
                }
                for x in steps
            ],
            "outlier_samples": s.get("outlier_samples"),
        }
    )
    g["observer_errors_none"] = not rep.get("observer_errors")
    if control == "none":
        want = UPDATES[name.rsplit("-", 1)[-1]]
        g["updates"] = (
            s["updates"] == want and s["valid_updates"] == want and s["all_updates_valid"]
        )
        g["on_trainer_policy"] = (
            s["every_rollout_on_trainer_policy"]
            and s["max_version_lag"] == 0
            and s["max_adapter_lag"] == 0
            and s["stale_or_lagged_steps"] == []
        )
        g["checker_accepted"] = bool(s["checker_accepted"])
        g["rollout_ranks"] = all(
            x["rollout_ranks"] == ranks and x["rollout_ranks_agree"] for x in steps
        )
        g["updates_audited"] = all(
            u["base_unchanged"]
            and (u["lora_changed_elements"] or 0) > 0
            and u["rollout_acked_new_adapter"]
            for u in ups
        )
        if launch.get("layers") == 13:
            args = launch.get("recipe_args", "")
            g["score_centering"] = (
                launch.get("loss") == "recipe"
                and "--loss-type score_centering" in args
                and "--rollout-top-logprobs-num 128" in args
            )
        if strict:
            g["no_outlier_sample"] = not s.get("outlier_samples")
    else:
        # the controls: the checker must refuse, and the lag must be found and kept out of
        # the kernel totals
        sync = launch.get("control_sync", 2)
        lagged = [x["step"] for x in steps if x["lag_or_stale"]]
        g["checker_refused"] = not s["checker_accepted"]
        g["lag_from_control_sync"] = lagged == list(range(sync, len(steps)))
        g["lag_kept_out_of_kernel_totals"] = all(
            x["kernel_mismatch"] is None for x in steps if x["lag_or_stale"]
        )
        g["valid_before_control"] = s["valid_updates"] == sync - 1
        if control == "skip_sync":
            g["version_lag"] = [x["version_lag"] for x in steps if x["step"] >= sync] == list(
                range(1, len(steps) - sync + 1)
            )
        else:
            g["adapter_lag"] = all(
                x["version_lag"] == 0 and (x["adapter_lag"] or 0) >= 1
                for x in steps
                if x["step"] >= sync
            )
    rb_all = readback(cell)
    rb = [r for r in rb_all if not idle(r)]
    sides = sorted({r.get("side") for r in rb})
    info["readback"] = {
        "records": len(rb),
        "idle_records_excluded": len(rb_all) - len(rb),
        "sides": sides,
        "complete": sorted({bool(r.get("complete")) for r in rb}),
        "fallback_free": sorted({bool(r.get("fallback_free")) for r in rb}),
        "arith": sorted({str(r.get("arith")) for r in rb}),
        "bound_seams": sorted({s for r in rb for s in (r.get("bound_seams") or [])}),
    }
    if strict:
        g["readback_strict"] = {"rollout", "trainer"} <= set(sides) and all(
            r.get("complete") and r.get("fallback_free") for r in rb
        )
        lu = ledger_through_updates(cell)
        info["ledger_through_updates"] = lu
        # every serving rank saw an update, lost no counters, and kept counting after it
        g["ledger_through_updates"] = bool(lu) and all(
            x["resets"] == 0
            and x["last_weight_version"] != x["first_weight_version"]
            and x["forwards_last"] > (x["forwards_pre_update"] or 0)
            and not x["seams_not_growing"]
            and x["native_last"] == 0
            for x in lu.values()
        )
    return g, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("run", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--nodes", type=int, default=1)
    ap.add_argument("--gpus-per-node", type=int, default=4)
    a = ap.parse_args()
    ref = load(a.reference) or {}
    run = a.run
    gates: dict = {}
    # S3N2 has the B200 13-layer layout (8 GPUs, TP8): S3's B200 numbers are its reference
    report: dict = {
        "stage": a.stage,
        "b200_reference": ref.get({"s3n2": "s3"}.get(a.stage, a.stage)),
    }
    c = (run / "rl_engine_C.txt").read_text().split() if (run / "rl_engine_C.txt").exists() else []
    gates["extension"] = len(c) >= 2 and c[-1] == "True"
    if a.stage == "f0":
        want = (ref.get("f0") or {}).get("hf_files_sha256") or {}
        got_hf = {}
        if (run / "hf_sha256.txt").exists():
            for ln in (run / "hf_sha256.txt").read_text().splitlines():
                parts = ln.split()
                if len(parts) == 2 and len(parts[0]) == 64:
                    got_hf[parts[1]] = parts[0]
        gates["hf_files"] = bool(want) and got_hf == want
        report["hf_files_differing"] = sorted(k for k in want if got_hf.get(k) != want[k])
        for L in (4, 13):
            m = load(run / f"fixture-{L}l-manifest.json")
            gates[f"fixture_{L}l"] = m is not None
            if m is not None:
                keys = (
                    "layers",
                    "seed",
                    "num_tensors",
                    "total_bytes",
                    "keyset_sha256",
                    "weights_sha256",
                )
                got = {k: m.get(k) for k in keys}
                b200 = (ref.get("f0") or {}).get(f"fixture_{L}l") or {}
                report[f"fixture_{L}l"] = {
                    **got,
                    "weights_equal_b200": got["weights_sha256"] == b200.get("weights_sha256"),
                }
                # the tensor names, shapes and dtypes must be the release schema's; the weight
                # bytes come from
                # seeded CUDA generators and are reported, not gated
                gates[f"fixture_{L}l_keyset"] = got["keyset_sha256"] == b200.get(
                    "keyset_sha256"
                ) and got["num_tensors"] == b200.get("num_tensors")
    else:
        ranks = a.nodes * a.gpus_per_node
        cells = sorted(p.name[: -len(".rc")] for p in run.glob("*.rc"))
        expected = {"s1": 2, "s2": 2, "s3": 2, "s3n2": 2, "s4": 1}[a.stage]
        gates["cells_ran"] = len(cells) == expected
        for name in cells:
            g, info = cell_gates(run, name, ranks)
            # the 13-layer native cell is reported, not gated (stock SGLang / Miles kernels)
            gated = not (a.stage in ("s3", "s3n2") and info.get("arm") == "native")
            report[name] = {"gated": gated, "gates": g, **info}
            # only S3N2 releases and resumes the weights at every update (base host copy
            # off); with the copy on the weight version never moves, so elsewhere it is
            # reported, not gated
            if a.stage != "s3n2" and "ledger_through_updates" in g:
                report[name]["ledger_through_updates_ok"] = g.pop("ledger_through_updates")
            if gated:
                for k, v in g.items():
                    gates[f"{name}.{k}"] = bool(v)
    ok = all(gates.values())
    verdict = f"K31_54_{a.stage.upper()}_{'PASS' if ok else 'FAIL'}"
    (run / "gates.json").write_text(
        json.dumps({"gates": gates, "report": report}, indent=1, default=str) + "\n"
    )
    lines = [f"stage {a.stage}"]
    for k, v in gates.items():
        lines.append(f"  {'ok  ' if v else 'FAIL'} {k}")
    for name, r in report.items():
        if isinstance(r, dict) and "step0_mean_abs_diff" in r:
            per = ", ".join(
                f"{x['mean_abs_diff']:.4f}" if x["mean_abs_diff"] is not None else "-"
                for x in r["per_step"]
            )
            lines.append(
                f"  {name}: updates {r['valid_updates']}/{r['updates']}, checker accepted "
                f"{r['checker_accepted']}, step 0 mean |d| {r['step0_mean_abs_diff']}, "
                f"per step [{per}], "
                f"seconds {r['seconds']}{'' if r['gated'] else ' (reported, not gated)'}"
            )
    lines.append(verdict)
    (run / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
