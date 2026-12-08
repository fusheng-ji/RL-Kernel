"""INK-06: is the Triton sorted-segment backward bitwise equal to weight[ids] (index_put accumulate)?"""
import json, sys
import torch
import torch.nn.functional as F
from rl_engine.models.inkling2.token_embedding import token_embedding_triton

res = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
V, H = 201024, 2304
cases = []
for seed in range(3):
    for T in (1, 7, 64, 1000, 4096, 16384):
        for dt in (torch.bfloat16, torch.float32):
            g = torch.Generator(device="cuda").manual_seed(seed)
            w = (torch.randn(V, H, device="cuda", generator=g) * 0.02).to(dt)
            # Heavy duplication: ids drawn from a small pool plus a few ids appearing many times.
            ids = torch.randint(0, 50, (T,), device="cuda", generator=g)
            ids[::3] = torch.randint(0, V, (len(ids[::3]),), device="cuda", generator=g)
            up = torch.randn(T, H, device="cuda", generator=g).to(dt)
            out = {}
            for name, fn in (("triton", lambda w_: token_embedding_triton(ids, w_, validate=False)),
                             ("index", lambda w_: w_[ids]),
                             ("F.embedding", lambda w_: F.embedding(ids, w_))):
                w_ = w.clone().requires_grad_()
                y = fn(w_)
                y.backward(up)
                out[name] = (y.detach(), w_.grad)
            cases.append({"seed": seed, "T": T, "dtype": str(dt),
                          "fwd_triton_eq_index": bool(torch.equal(out["triton"][0], out["index"][0])),
                          "dW_triton_eq_index": bool(torch.equal(out["triton"][1], out["index"][1])),
                          "dW_triton_eq_F_embedding": bool(torch.equal(out["triton"][1], out["F.embedding"][1])),
                          "dW_index_max_abs_diff": float((out["triton"][1].float() - out["index"][1].float()).abs().max())})
            del w, out
res["cases"] = cases
res["all_dW_triton_eq_index"] = all(c["dW_triton_eq_index"] for c in cases)

# CUDA graph capture of the weight[ids] backward.
w = (torch.randn(V, H, device="cuda") * 0.02).bfloat16().requires_grad_()
ids = torch.randint(0, V, (4096,), device="cuda"); up = torch.randn(4096, H, device="cuda").bfloat16()
for name, fn in (("index", lambda: w[ids]), ("triton", lambda: token_embedding_triton(ids, w, validate=False))):
    try:
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                w.grad = None; fn().backward(up)
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph(); w.grad = None
        with torch.cuda.graph(graph):
            fn().backward(up)
        graph.replay(); torch.cuda.synchronize()
        res[f"graph_capture_{name}"] = "ok"
    except Exception as e:  # noqa: BLE001
        res[f"graph_capture_{name}"] = f"{type(e).__name__}: {str(e)[:200]}"
print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=1))
print([c for c in res["cases"] if not c["dW_triton_eq_index"]][:5])
json.dump(res, open(sys.argv[1], "w"), indent=1)
