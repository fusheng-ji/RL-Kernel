#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Per-decode-step summary of an nsys SQLite export. Standard library only.

A step is one decode CUDA graph launch. The window runs from the first kernel of
the first complete launch to the first kernel of the last one, so it holds a
whole number of steps. Kernel families come from kernel names and, for GEMMs
that several operators share, from the neighbouring kernels (a heuristic: check
the top-kernel table).

usage:
  summarize.py summary <trace.sqlite> <meta.json> <out dir>
  summarize.py compare <native summary.json> <strict summary.json>
  summarize.py collect <run dir> <destination dir>     (redacted copies only)

exit codes: 0 ok, 2 usage, 94 the trace holds no usable decode steps
"""

import json
import os
import re
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict

FAMILIES = (
    "attention",
    "router",
    "moe_expert_gemm",
    "dense_gemm",
    "attnres_norm_gate",
    "conv_cache_gather_scatter",
    "lm_head",
    "logprob",
    "other",
)
# first match wins, on "<short name> <demangled name>", lower case
RULES = (
    ("attnres_norm_gate", r"attn_res"),
    ("lm_head", r"lm_head|^_?mm_kernel\b"),
    ("moe_expert_gemm", r"swiglu|silu|combine_slot|merge_fwd|block_schedule|split3|moe|expert"),
    ("logprob", r"logp|log_softmax|softcap_tile|logsumexp|nll_loss"),
    ("attention", r"ink2_attn|sink_gate|rel_proj|fa4|flashattention|fmha|attention|attn_fwd"),
    ("router", r"sigmoid|radix_?sort|router|route|topk"),
    ("gemm?", r"grouped|cutlass|cublas|det_gemm|rowwise|gemm"),
    (
        "attnres_norm_gate",
        r"rmsnorm|rms_fwd|rms_norm|norm|clip|log_scale|rstd|blend|skinny_partial|residual|gate",
    ),
    (
        "conv_cache_gather_scatter",
        r"short_conv|next_state|conv|index_put|index_copy|index_select|gather|scatter|\bindex",
    ),
)
SYNC = re.compile(r"Synchronize|^(cuda|cu)Memcpy(?!.*Async)", re.I)
PATH = re.compile(r"(?<![\w.<>])/(?:[\w.+@=-]+/)*[\w.+@=-]+/?")
IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
UUID = re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}", re.I)


def redact(text: str) -> str:
    for name in (os.environ.get("USER"), os.uname().nodename):
        if name and len(name) > 2 and name not in ("root", "node"):
            text = text.replace(name, "<NAME>")
    return PATH.sub("<PATH>", IP.sub("<IP>", UUID.sub("<GPU>", text)))


def die(msg: str):
    print(f"ERROR {msg}")
    sys.exit(94)


def tables(db) -> set:
    return {
        r[0] for r in db.execute("select name from sqlite_master where type in ('table','view')")
    }


def rows(db, have, table, columns):
    if table not in have:
        return []
    return db.execute(f"select {columns} from {table}").fetchall()


def pid_of(global_id: int) -> int:
    return global_id >> 24  # nsys serialised GlobalId: the low 24 bits are the thread


def union(intervals) -> list:
    out: list = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def covered(merged, lo, hi) -> int:
    return sum(max(0, min(e, hi) - max(s, lo)) for s, e in merged if e > lo and s < hi)


def base_family(text: str) -> str:
    for family, pattern in RULES:
        if re.search(pattern, text):
            return family
    return "other"


def resolve_gemms(families: list, texts: list) -> list:
    """GEMMs shared by several operators, told apart by the nearest non-GEMM kernels."""
    others = [i for i, f in enumerate(families) if f != "gemm?"]
    out, k = list(families), 0
    for i, family in enumerate(families):
        if family != "gemm?":
            continue
        while k < len(others) and others[k] < i:
            k += 1
        before = [texts[j] for j in others[max(0, k - 1) : k]]
        after = [texts[j] for j in others[k : k + 2]]
        if after and re.search("sigmoid", after[0]):
            out[i] = "router"
        elif any(re.search("tanh", t) for t in after):
            out[i] = "lm_head"
        elif any(re.search("swiglu|silu", t) for t in before + after[:1]):
            out[i] = "moe_expert_gemm"
        else:
            out[i] = "dense_gemm"
    return out


def stats(values) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(values) / 1e3,
        "median": statistics.median(values) / 1e3,
        "p90": ordered[int(0.9 * (len(ordered) - 1))] / 1e3,
    }


def summarise(sqlite_path: str, meta: dict) -> dict:
    db = sqlite3.connect(sqlite_path)
    have = tables(db)
    for need in ("StringIds", "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_RUNTIME"):
        if need not in have:
            die(f"no table {need}: nothing was traced")
    strings = dict(db.execute("select id, value from StringIds"))
    api = [
        (s, e, tid, corr, strings.get(n, str(n)))
        for s, e, tid, corr, n in rows(
            db, have, "CUPTI_ACTIVITY_KIND_RUNTIME", "start,end,globalTid,correlationId,nameId"
        )
    ]
    kernels = rows(
        db,
        have,
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "start,end,globalPid,correlationId,shortName,demangledName,"
        "gridX,gridY,gridZ,blockX,blockY,blockZ",
    )
    launches: dict = {}
    for s, _e, tid, corr, name in api:
        if re.match(r"(cuda|cu)GraphLaunch", name):
            key = (pid_of(tid), corr)
            launches[key] = min(s, launches.get(key, s))
    if not launches:
        die("no CUDA graph launches in the trace: are decode graphs on?")
    pid = Counter(k[0] for k in launches).most_common(1)[0][0]
    kernels = sorted(k for k in kernels if pid_of(k[2]) == pid)
    spans: dict = {}
    for k in kernels:
        key = (pid, k[3])
        if key in launches:
            s, e, n = spans.get(key, (k[0], k[1], 0))
            spans[key] = (min(s, k[0]), max(e, k[1]), n + 1)
    steps = sorted(spans.values())
    if meta.get("capture") == "full":
        origin = db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
        lo, hi = (t - origin for t in meta["window_epoch_ns"])
        steps = [x for x in steps if lo <= x[0] < hi]
    if len(steps) < 3:
        die(
            f"{len(launches)} graph launches but only {len(steps)} with traced node kernels;"
            " rerun with CAPTURE=full (graphs captured before collection started)"
        )
    n = len(steps) - 1
    t0, t1 = steps[0][0], steps[-1][0]

    texts = [f"{strings.get(k[4], '')} {strings.get(k[5], '')}".lower() for k in kernels]
    families = resolve_gemms(
        [base_family(f"{strings.get(k[4], '').lower()} {t}") for k, t in zip(kernels, texts)],
        texts,
    )
    fam_ns: dict = defaultdict(int)
    fam_count: dict = defaultdict(int)
    top: dict = {}
    in_graph = outside = 0
    activity = []
    for k, family in zip(kernels, families):
        s, e = k[0], k[1]
        activity.append((s, e))
        if not t0 <= s < t1:
            continue
        fam_ns[family] += e - s
        fam_count[family] += 1
        if (pid, k[3]) in launches:
            in_graph += 1
        else:
            outside += 1
        name = strings.get(k[4], str(k[4]))[:120]
        entry = top.setdefault((name, family), [0, 0, Counter()])
        entry[0] += e - s
        entry[1] += 1
        entry[2][f"grid {k[6]}x{k[7]}x{k[8]} block {k[9]}x{k[10]}x{k[11]}"] += 1

    copies: dict = {}
    kinds = dict(rows(db, have, "ENUM_CUDA_MEMCPY_OPER", "id,label"))
    for s, e, size, kind, gpid in rows(
        db, have, "CUPTI_ACTIVITY_KIND_MEMCPY", "start,end,bytes,copyKind,globalPid"
    ):
        if pid_of(gpid) != pid:
            continue
        activity.append((s, e))
        if t0 <= s < t1:
            c = copies.setdefault(str(kinds.get(kind, kind)), [0, 0, 0])
            c[0] += 1
            c[1] += size
            c[2] += e - s
    for s, e, gpid in rows(db, have, "CUPTI_ACTIVITY_KIND_MEMSET", "start,end,globalPid"):
        if pid_of(gpid) == pid:
            activity.append((s, e))
    busy = union(activity)
    gaps, gap_idle = [], []
    for (_s, end, _n), (nxt, _e, _m) in zip(steps, steps[1:]):
        gap = max(0, nxt - end)
        gaps.append(gap)
        gap_idle.append(gap - covered(busy, end, end + gap))

    # host calls between the first and the last graph launch call of the window
    first = {v: key for key, v in spans.items()}
    h0, h1 = launches[first[steps[0]]], launches[first[steps[-1]]]
    seen: set = set()
    host: dict = defaultdict(lambda: [0, 0])
    for s, e, tid, corr, name in sorted(api, key=lambda r: (r[0], -r[1])):
        if pid_of(tid) != pid or not h0 <= s < h1 or corr in seen:
            continue  # a driver call nested in a runtime call shares its correlation id
        seen.add(corr)
        short = re.sub(r"_(v\d+|ptsz|ptds)\w*$", "", name)
        host[short][0] += 1
        host[short][1] += e - s

    samples: dict = defaultdict(int)
    total = 0
    if {"COMPOSITE_EVENTS", "SAMPLING_CALLCHAINS"} <= have:
        try:
            leaves = db.execute(
                "select c.symbol, c.module, e.globalTid from COMPOSITE_EVENTS e"
                " join SAMPLING_CALLCHAINS c on c.id = e.id"
                " where c.stackDepth = 0 and e.start >= ? and e.start < ?",
                (t0, t1),
            ).fetchall()
        except sqlite3.OperationalError as exc:  # another export schema: keep the GPU summary
            print(f"WARNING CPU samples not summarised: {exc}")
            leaves = []
        for symbol, module, tid in leaves:
            if pid_of(tid) == pid:
                total += 1
                module = os.path.basename(str(strings.get(module, module)))
                samples[f"{module} {str(strings.get(symbol, symbol))[:100]}"] += 1

    def us(ns):
        return ns / n / 1e3

    return {
        "meta": meta,
        "steps": n,
        "window_ms": (t1 - t0) / 1e6,
        "step_us": us(t1 - t0),
        "gpu_busy_us_per_step": us(covered(busy, t0, t1)),
        "gpu_idle_us_per_step": us(t1 - t0 - covered(busy, t0, t1)),
        "inter_graph_gap_us": stats(gaps),
        "inter_graph_idle_us": stats(gap_idle),
        "kernel_us_per_step": {f: us(fam_ns[f]) for f in FAMILIES},
        "kernels_per_step": {f: fam_count[f] / n for f in FAMILIES},
        "kernels_per_step_in_graph": in_graph / n,
        "kernels_per_step_outside_graph": outside / n,
        "memcpy_per_step": {
            k: {"count": c / n, "bytes": b / n, "us": us(t)} for k, (c, b, t) in copies.items()
        },
        "host_sync_calls_per_step": sum(c for k, (c, _) in host.items() if SYNC.search(k)) / n,
        "host_sync_us_per_step": us(sum(t for k, (_, t) in host.items() if SYNC.search(k))),
        "host_api_per_step": {
            k: {"count": c / n, "us": us(t)}
            for k, (c, t) in sorted(host.items(), key=lambda x: -x[1][1])[:20]
        },
        "cpu_samples": total,
        "cpu_leaf_top": sorted(samples.items(), key=lambda x: -x[1])[:20],
        "top_kernels": [
            {
                "name": name,
                "family": family,
                "us_per_step": us(ns),
                "per_step": count / n,
                "common_shape": shapes.most_common(1)[0][0],
            }
            for (name, family), (ns, count, shapes) in sorted(top.items(), key=lambda x: -x[1][0])[
                :60
            ]
        ],
    }


def text_report(s: dict) -> str:
    m = s["meta"]
    lines = [
        f"mode={m.get('mode')} capture={m.get('capture')} concurrency={m.get('concurrency')}"
        f" cpu_sampling={m.get('cpu_sampling')}",
        f"tokens/s untraced={m.get('untraced_tokens_per_s')} traced={m.get('traced_tokens_per_s')}"
        f" running={m.get('traced_running_req')}",
        f"steps={s['steps']} step_us={s['step_us']:.1f} busy_us={s['gpu_busy_us_per_step']:.1f}"
        f" idle_us={s['gpu_idle_us_per_step']:.1f} (traced; node tracing adds overhead)",
        f"inter-graph gap us {json.dumps(s['inter_graph_gap_us'])}",
        f"host sync calls/step={s['host_sync_calls_per_step']:.2f}"
        f" us/step={s['host_sync_us_per_step']:.1f}",
        f"kernels/step in graph={s['kernels_per_step_in_graph']:.1f}"
        f" outside={s['kernels_per_step_outside_graph']:.1f}",
        "",
        f"{'family':28} {'us/step':>10} {'kernels/step':>13}",
    ]
    lines += [
        f"{f:28} {s['kernel_us_per_step'][f]:10.1f} {s['kernels_per_step'][f]:13.1f}"
        for f in FAMILIES
    ]
    lines += ["", "top kernels: us/step, launches/step, family, name, shape"]
    lines += [
        f"{k['us_per_step']:9.1f} {k['per_step']:7.1f} {k['family']:26}"
        f" {k['name']} [{k['common_shape']}]"
        for k in s["top_kernels"][:40]
    ]
    lines += ["", "host CUDA calls: count/step, us/step, name"]
    lines += [f"{v['count']:8.2f} {v['us']:10.1f} {k}" for k, v in s["host_api_per_step"].items()]
    lines += ["", f"CPU leaf samples in window: {s['cpu_samples']}"]
    lines += [f"{c:8d} {name}" for name, c in s["cpu_leaf_top"]]
    return "\n".join(lines) + "\n"


def compare(a: dict, b: dict) -> str:
    def row(label, x, y):
        ratio = f"{y / x:8.2f}" if x else "       -"
        return f"{label:36} {x:12.1f} {y:12.1f} {y - x:12.1f} {ratio}"

    lines = [f"{'per decode step':36} {'native':>12} {'strict':>12} {'diff':>12} {'ratio':>8}"]
    for key in ("step_us", "gpu_busy_us_per_step", "gpu_idle_us_per_step"):
        lines.append(row(key, a[key], b[key]))
    for f in FAMILIES:
        lines.append(row(f"us {f}", a["kernel_us_per_step"][f], b["kernel_us_per_step"][f]))
    for f in FAMILIES:
        lines.append(row(f"kernels {f}", a["kernels_per_step"][f], b["kernels_per_step"][f]))
    lines.append(
        row("host sync calls", a["host_sync_calls_per_step"], b["host_sync_calls_per_step"])
    )
    return "\n".join(lines) + "\n"


KEEP = ("meta.json", "summary.json", "summary.txt", "decode_lines.txt")
KEEP_TOP = ("stage.log", "gpu.txt", "env.txt", "nsys-env.txt", "compare.txt")


def collect(run: str, dest: str) -> None:
    wanted = list(KEEP_TOP) + [os.path.join(m, f) for m in ("native", "strict") for f in KEEP]
    for rel in wanted:
        src = os.path.join(run, rel)
        if not os.path.exists(src):
            print(f"missing {rel}")
            continue
        os.makedirs(os.path.dirname(os.path.join(dest, rel)), exist_ok=True)
        with open(src, errors="replace") as f, open(os.path.join(dest, rel), "w") as g:
            g.write(redact(f.read().replace("\r", "\n")))


def main(argv: list) -> None:
    if len(argv) == 4 and argv[0] == "summary":
        result = summarise(argv[1], json.load(open(argv[2])))
        os.makedirs(argv[3], exist_ok=True)
        with open(os.path.join(argv[3], "summary.json"), "w") as f:
            f.write(redact(json.dumps(result, indent=1)))
        report = redact(text_report(result))
        with open(os.path.join(argv[3], "summary.txt"), "w") as f:
            f.write(report)
        print(report)
    elif len(argv) == 3 and argv[0] == "compare":
        print(compare(json.load(open(argv[1])), json.load(open(argv[2]))), end="")
    elif len(argv) == 3 and argv[0] == "collect":
        collect(argv[1], argv[2])
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
