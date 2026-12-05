# SPDX-License-Identifier: Apache-2.0
"""Write <RUN>/verdict.json for one stage (AK0..AK3) and print PASS / FAIL per gate.

The thresholds are the B200 ones (see README); bitwise gates are exact.
"""

import json
import os
import re
import sys


def gate(rows, name, value, ok, rule):
    rows.append({"gate": name, "value": value, "rule": rule, "pass": bool(ok)})


def ak0(run, rows):
    env = json.load(open(os.path.join(run, "env.json")))
    git = open(os.path.join(run, "git.txt")).read()
    status = git.split("status_porcelain_uno_begin\n")[1].split("status_porcelain_uno_end")[0]
    gate(
        rows, "torch", env["torch"], env["torch"] == "2.14.1+cu130", "== 2.14.1+cu130 (miles image)"
    )
    gate(rows, "triton", env["triton"], env["triton"] == "3.8.0", "== 3.8.0 (miles image)")
    cc = os.environ.get("EXPECT_CC", "9.0")
    gate(
        rows,
        "compute_capability",
        env["compute_capability"],
        env["compute_capability"] == cc,
        f"== {cc}",
    )
    gate(rows, "code_blobs", env["blobs_match"], env["blobs_match"], "kernel files == reference")
    gate(rows, "repo_clean", status.strip() == "", status.strip() == "", "git status -uno empty")
    gate(
        rows,
        "no_C_extension",
        not env["rl_engine_C_imported"],
        not env["rl_engine_C_imported"],
        "rl_engine._C not imported",
    )


def ak1(run, rows):
    log = open(os.path.join(run, "pytest.log")).read()
    last = [ln for ln in log.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    summary = last[-1] if last else ""
    count = {
        k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|error|errors)", summary)
    }
    gate(
        rows,
        "pytest_summary",
        summary.strip(),
        count.get("passed") == 48 and len(count) == 1,
        "48 passed, nothing failed / skipped / errored",
    )


def ak2(run, rows):
    res = {r["case"]: r for r in json.load(open(os.path.join(run, "bench.json")))}
    sem = res["semantics local bias[1023]=8"]
    gate(
        rows,
        "window1023_vs_flex_lse",
        sem["vs_flex_lse_window1023"],
        sem["vs_flex_lse_window1023"] <= 1e-4,
        "<= 1e-4 (B200 1.9e-6)",
    )
    gate(
        rows,
        "window1022_vs_flex_lse",
        sem["vs_flex_lse_window1022"],
        sem["vs_flex_lse_window1022"] >= 0.1,
        ">= 0.1 (B200 2.12): boundary is sensitive",
    )
    gate(
        rows,
        "window1024_vs_flex_lse",
        sem["vs_flex_lse_window1024"],
        sem["vs_flex_lse_window1024"] >= 2e-4,
        ">= 2e-4 (B200 9.5e-4): boundary is sensitive",
    )
    full = res["semantics full bias[1023]=8"]
    gate(
        rows,
        "full_extent_vs_flex_lse",
        full["vs_flex_lse_windowNone"],
        full["vs_flex_lse_windowNone"] <= 1e-4,
        "<= 1e-4 (B200 1.9e-6)",
    )
    for key in ("vs_fa4_lse_window1023",):
        if key in sem:  # FA4 is optional; recorded, gated only when it ran
            gate(rows, "window1023_vs_fa4_lse", sem[key], sem[key] <= 1e-3, "<= 1e-3 (B200 6.7e-6)")
    for case, r in res.items():
        if case.startswith(("local ", "full ")):
            gate(
                rows,
                f"{case}: lse vs flex",
                r["vs_flex_lse"]["max_abs"],
                r["vs_flex_lse"]["max_abs"] <= 1e-4,
                "max_abs <= 1e-4 (B200 3.8e-6)",
            )
            gate(
                rows,
                f"{case}: out vs flex",
                r["vs_flex_out"]["rel_l2"],
                r["vs_flex_out"]["rel_l2"] <= 5e-3,
                "rel_l2 <= 5e-3 (B200 1.7e-3)",
            )
            worst = max(g["rel_l2"] for g in r["vs_flex_grad"].values())
            gate(
                rows,
                f"{case}: grads vs flex",
                worst,
                worst <= 1e-2,
                "max rel_l2 <= 1e-2 (B200 3.4e-3)",
            )
        if case.startswith("decode "):
            gate(
                rows,
                f"{case}: bitwise vs training",
                r["bitwise_vs_training"],
                r["bitwise_vs_training"] is True,
                "bitwise",
            )


def ak3(run, rows):
    raw = [open(os.path.join(run, f"digest_{i}.json"), "rb").read() for i in (1, 2, 3)]
    gate(rows, "digest_run1_eq_run2", raw[0] == raw[1], raw[0] == raw[1], "byte-identical")
    gate(
        rows,
        "digest_run1_eq_run3_fresh_cache",
        raw[0] == raw[2],
        raw[0] == raw[2],
        "byte-identical",
    )
    d = json.loads(raw[0])
    for key in sorted(k for k in d if k.endswith("_equals_varlen")):
        gate(rows, key, d[key], d[key] is True, "bitwise")


def ak4(run, rows):
    res = json.load(open(os.path.join(run, "config_sweep.json")))
    measured = [r for r in res["rows"] if r.get("ms") is not None]
    gate(rows, "candidates_measured", len(measured), len(measured) > 0, "> 0 (performance only)")
    worst = max((r.get("max_abs_vs_default", 0.0) for r in measured), default=0.0)
    gate(rows, "fwd_candidates_close_to_default", worst, worst <= 2e-2, "max abs <= 2e-2")
    bwd = [r for r in measured if r["kernel"] in ("dq", "dkv")]
    worst = max((r.get("grad_rel_l2_vs_default", 0.0) for r in bwd), default=0.0)
    gate(
        rows,
        "bwd_candidates_close_to_default",
        worst,
        worst <= 1e-2,
        "max grad rel_l2 <= 1e-2 (bits reported, not gated)",
    )


def main(stage, run):
    rows = []
    {"AK0": ak0, "AK1": ak1, "AK2": ak2, "AK3": ak3, "AK4": ak4}[stage](run, rows)
    verdict = {"stage": stage, "pass": all(r["pass"] for r in rows), "gates": rows}
    with open(os.path.join(run, "verdict.json"), "w") as f:
        json.dump(verdict, f, indent=1)
    for r in rows:
        print(("PASS " if r["pass"] else "FAIL ") + f"{r['gate']}: {r['value']} ({r['rule']})")
    print(f"{stage} {'PASS' if verdict['pass'] else 'FAIL'}")
    sys.exit(0 if verdict["pass"] else 1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
