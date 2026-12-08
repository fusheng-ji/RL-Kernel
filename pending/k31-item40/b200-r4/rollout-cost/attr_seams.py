import gzip,json,collections,sys,bisect
f=sys.argv[1]
ev=json.load(gzip.open(f,"rt"))["traceEvents"]
rt={}
for e in ev:
    if e.get("cat") in("cuda_runtime","cuda_driver") and "args" in e and "correlation" in e["args"]:
        rt[e["args"]["correlation"]]=e
py=collections.defaultdict(list)
for e in ev:
    if e.get("cat")=="python_function" and e.get("ph")=="X":
        py[e["tid"]].append(e)
for t in py: py[t].sort(key=lambda e:e["ts"])
starts={t:[e["ts"] for e in py[t]] for t in py}
def frames(r):
    L=py.get(r["tid"],[]);S=starts.get(r["tid"],[])
    i=bisect.bisect_right(S,r["ts"])
    out=[]
    # scan back limited
    for j in range(i-1,max(-1,i-20000),-1):
        e=L[j]
        if e["ts"]<=r["ts"]<=e["ts"]+e["dur"]:
            out.append(e["name"])
    return out
key=sys.argv[2] if len(sys.argv)>2 else "kimi_k31_strict"
agg=collections.Counter();cnt=collections.Counter();tot=0
for e in ev:
    if e.get("cat")!="kernel": continue
    tot+=e["dur"]
    r=rt.get(e["args"].get("correlation"))
    fr=frames(r) if r else []
    # innermost frame matching key, plus innermost overall short
    owner=next((x for x in fr if key in x),"<other>")
    inner=fr[0] if fr else "?"
    k=(owner.split("/")[-1][:70], e["name"][:95])
    agg[k]+=e["dur"];cnt[k]+=1
print("total GPU ms",tot/1e3)
by=collections.Counter()
for (o,n),d in agg.items(): by[o]+=d
for o,d in by.most_common(25): print(f"{d/1e3:8.2f} ms {o}")
print()
for (o,n),d in agg.most_common(400):
    if o!="<other>": print(f"{d/1e3:8.2f} ms x{cnt[(o,n)]:5d} {o} | {n}")
