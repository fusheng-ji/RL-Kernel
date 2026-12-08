"""Sum a torch-profiler chrome trace: GPU kernel time by name, sync / memcpy calls.
argv: trace.json(.gz) [top]"""

import collections
import gzip
import json
import sys

path = sys.argv[1]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 30
op = gzip.open if path.endswith(".gz") else open
ev = json.load(op(path, "rt"))["traceEvents"]
kern = collections.Counter()
kcount = collections.Counter()
rt = collections.Counter()
rtt = collections.Counter()
span = [float("inf"), 0.0]
for e in ev:
    if e.get("ph") != "X":
        continue
    cat = e.get("cat", "")
    if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
        name = e["name"] if cat == "kernel" else cat
        kern[name[:110]] += e.get("dur", 0)
        kcount[name[:110]] += 1
        span[0] = min(span[0], e["ts"])
        span[1] = max(span[1], e["ts"] + e.get("dur", 0))
    elif cat == "cuda_runtime" or cat == "cuda_driver":
        n = e["name"]
        if any(k in n for k in ("Synchronize", "Memcpy", "GraphLaunch", "LaunchKernel", "EventQuery")):
            rt[n] += 1
            rtt[n] += e.get("dur", 0)
tot = sum(kern.values())
print(f"{path.split('/')[-1]}: GPU busy {tot/1e3:.1f} ms over a {(span[1]-span[0])/1e3:.1f} ms window, {sum(kcount.values())} kernels")
for n, t in kern.most_common(top):
    print(f"  {t/1e3:9.2f} ms {100*t/tot:5.1f}% x{kcount[n]:6d}  {n}")
print("  runtime:", {k: (rt[k], round(rtt[k] / 1e3, 1)) for k in sorted(rt)})
