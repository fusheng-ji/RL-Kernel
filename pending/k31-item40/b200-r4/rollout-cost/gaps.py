import gzip,json,collections,sys,bisect
ev=json.load(gzip.open(sys.argv[1],"rt"))["traceEvents"]
k=sorted([e for e in ev if e.get("cat") in("kernel","gpu_memcpy","gpu_memset") and e.get("ph")=="X"],key=lambda e:e["ts"])
py=[e for e in ev if e.get("cat")=="python_function" and e.get("ph")=="X"]
print("python events",len(py))
gaps=[];end=k[0]["ts"]+k[0]["dur"]
for e in k[1:]:
    if e["ts"]-end>15: gaps.append((end,e["ts"]-end,e["name"][:50]))
    end=max(end,e["ts"]+e["dur"])
print("gaps>15us:",len(gaps),"total ms",sum(g[1] for g in gaps)/1e3)
# what was the CPU doing during each gap: innermost seam-ish python frames overlapping gap midpoint
agg=collections.Counter()
key=("kimi_k31_strict","logprob","sampler","scheduler","model_runner","cuda_graph")
for s,d,n in gaps:
    m=s+d/2
    fr=[e for e in py if e["ts"]<=m<=e["ts"]+e["dur"]]
    fr.sort(key=lambda e:e["dur"])
    lab=next((e["name"].split("/")[-1][:60] for e in fr if any(x in e["name"] for x in key[:3])), None) or (fr[0]["name"].split("/")[-1][:60] if fr else "?")
    agg[lab]+=d
for l,d in agg.most_common(15): print(f"{d/1e3:7.2f} ms  {l}")
