#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pass/fail gates of the INK-54 SGLang strict binding stages.

Prints one line per gate, then ALL_PASS or FAIL.

usage: gate.py S1|S2|S3 <stage output dir>
"""

import glob
import json
import os
import re
import sys

import torch

stage, out = sys.argv[1], sys.argv[2]
results = []


def gate(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}".rstrip())


def log(name):
    path = os.path.join(out, name)
    return open(path, errors="replace").read() if os.path.exists(path) else ""


def zero(row):
    return row.get("values", 0) > 0 and row["bit_mismatch"] == 0 and row["token_mismatch_rows"] == 0


def update_ok(probe):
    update = probe.get("weight_update", {})
    responses = update.get("responses", [])
    # pause, flush, begin, one bucket per updated tensor, end, continue
    expected = 5 + len(update.get("updated", []))
    return len(responses) == expected and all(
        r.get("success", True) is not False for r in responses
    )


def strict_common(server_log):
    gate("strict package active", "model package active, mode=strict" in server_log)
    gate(
        "CUDA graphs as configured",
        "decode and prefill CUDA graphs disabled" in server_log  # binding before the decode graph
        or "prefill CUDA graphs disabled, decode CUDA graphs" in server_log,
    )
    m = re.search(r"weight views vs checkpoint: (\{.*\})", server_log)
    views = json.loads(m.group(1)) if m else {}
    gate(
        "weight views == checkpoint",
        views.get("checked") == 694 and views.get("mismatched") == [],
        json.dumps(views),
    )
    gate("no scheduler exception", "Scheduler hit an exception" not in server_log)
    lines = [
        json.loads(x)
        for f in glob.glob(os.path.join(out, "readback", "*.jsonl"))
        for x in open(f)
        if x.strip()
    ]
    if "decode CUDA graphs kept" in server_log:
        replays = sum(1 for x in lines if x.get("graph_replay"))
        gate("decode CUDA graphs replayed", replays > 0, f"{replays} replays")
    gate(
        "readback: every forward 48 visits, fallback_free",
        lines
        and all(x["logical_visits"] == 48 and x["fallback_free"] and x["complete"] for x in lines),
        f"{len(lines)} forwards",
    )
    want = os.environ.get("RL_KERNEL_INKLING2_ARITH")  # stage.sh exports it before the gate
    arith = sorted({str(x.get("arith")) for x in lines})
    gate("readback: ARITH as staged", arith == [want], f"{arith} (staged {want})")
    # provenance: every forward names its kernel ids, and one stage runs one set of kernels
    kernels = sorted({";;".join(x.get("kernels") or []) for x in lines})
    gate(
        "readback: kernel ids recorded, one set per stage",
        len(kernels) == 1 and kernels[0] != "",
        f"{len(kernels)} distinct",
    )
    for k in kernels:
        print(f"INFO kernel ids {k}")
    rec = json.loads(log("recompute.json") or "{}")
    for key, row in sorted(rec.items()):
        gate(f"bitwise {key}", zero(row), json.dumps(row))
    return rec


if stage == "S1":
    cmp = json.loads(log("compare.json") or "{}")
    gate(
        "passthrough package active",
        "model package active, mode=passthrough" in log("server_passthrough.log"),
    )
    # native concurrent requests are not reproducible run to run (batching depends on arrival):
    # gate the single-request rows, report the concurrent ones
    for key in ("prefill_solo", "gen_solo", "prefill_solo_upd", "gen_solo_upd"):
        gate(
            f"bitwise native vs passthrough {key}",
            key in cmp and zero(cmp[key]),
            json.dumps(cmp.get(key)),
        )
    for key in ("prefill_conc16", "gen_conc16", "gen_conc16_upd"):
        print(f"INFO native vs passthrough {key} {json.dumps(cmp.get(key))}")
    for name in ("native.pt", "passthrough.pt"):
        probe = torch.load(os.path.join(out, name), weights_only=False)
        gate(f"weight update session ok ({name})", update_ok(probe))
        print(
            f"INFO throughput {name} {json.dumps(probe.get('throughput'))}"
            f" seconds {json.dumps(probe.get('seconds'))}"
        )
elif stage in ("S2", "S3"):
    rec = strict_common(log("server_strict.log"))
    gate("recompute covered every probed set", len(rec) == 8, f"{len(rec)} sets")
    probe = torch.load(os.path.join(out, "strict.pt"), weights_only=False)
    gate("weight update session ok", update_ok(probe))
    print(
        f"INFO throughput {json.dumps(probe.get('throughput'))}"
        f" seconds {json.dumps(probe.get('seconds'))}"
    )
    if stage == "S2":
        selfc = json.loads(log("self_compare.json") or "{}")
        for key in (
            "a:prefill_solo_vs_prefill_conc16",
            "a:gen_solo_vs_gen_conc16",
            "a:gen_solo_upd_vs_gen_conc16_upd",
        ):
            gate(
                f"bitwise strict {key[2:]}",
                key in selfc and zero(selfc[key]),
                json.dumps(selfc.get(key)),
            )
        gate("routes recorded", len(glob.glob(os.path.join(out, "routes", "*.pt"))) > 0)
    else:
        chunks = len(re.findall(r"Prefill batch.*#new-token: 512,", log("server_strict.log")))
        gate("prefill ran in 512-token chunks", chunks > 0, f"{chunks} chunk batches")
else:
    sys.exit(f"unknown stage {stage}")
print("ALL_PASS" if results and all(results) else "FAIL")
