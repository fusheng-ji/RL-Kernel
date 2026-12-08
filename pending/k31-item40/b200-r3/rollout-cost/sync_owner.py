"""For each cudaStreamSynchronize / D2H memcpy in a trace: the enclosing CPU ops (innermost first)."""
import collections, gzip, json, sys
ev = json.load(gzip.open(sys.argv[1], "rt"))["traceEvents"]
cpu = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "python_function", "user_annotation")]
tgt = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "cuda_runtime" and e["name"] in sys.argv[2].split(",")]
by_tid = collections.defaultdict(list)
for e in cpu:
    by_tid[e["tid"]].append(e)
c = collections.Counter()
for t in tgt:
    enc = [e for e in by_tid[t["tid"]] if e["ts"] <= t["ts"] and e["ts"] + e.get("dur", 0) >= t["ts"] + t.get("dur", 0)]
    enc.sort(key=lambda e: e.get("dur", 0))
    c[" < ".join(e["name"][:60] for e in enc[:6])] += 1
for k, n in c.most_common(15):
    print(n, k)
