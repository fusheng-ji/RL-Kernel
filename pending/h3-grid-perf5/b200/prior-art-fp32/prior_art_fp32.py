"""Prior art for the two FP32 kernels: do one-call torch expressions give the eager bytes?"""
import json, time, torch
torch.manual_seed(0)
dev = "cuda"
out = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
def same(a, b):
    return bool(torch.equal(a.view(torch.int16) if a.dtype != torch.float32 else a.view(torch.int32),
                            b.view(torch.int16) if b.dtype != torch.float32 else b.view(torch.int32)))
def t(fn, n=20):
    fn(); torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - s) / n * 1e3
# LoRA epilogue: cast(base + scale * low)
rows = []
for shape in [(4296, 5376), (1008, 5376), (4296, 1344)]:
    for scale in [0.5, 1.0, 0.3, 2.0 / 3.0]:
        base = torch.randn(shape, device=dev) * 3; low = torch.randn(shape, device=dev) * 0.01
        for dt in [torch.bfloat16, torch.float32]:
            ref = (base + scale * low).to(dt)
            r = {"shape": list(shape), "scale": scale, "dtype": str(dt).split(".")[-1]}
            r["add_alpha_bitwise"] = same(torch.add(base, low, alpha=scale).to(dt), ref)
            r["addcmul_bitwise"] = same(torch.addcmul(base, low, torch.tensor(scale, device=dev)).to(dt), ref)
            r["diff_add_alpha"] = int((torch.add(base, low, alpha=scale).to(dt) != ref).sum())
            if shape == (4296, 5376) and scale == 0.3:
                r["ms_eager"] = t(lambda: (base + scale * low).to(dt))
                r["ms_add_alpha"] = t(lambda: torch.add(base, low, alpha=scale).to(dt))
            rows.append(r)
out["epilogue"] = rows
# unit sum: ((u0 + u1) + (u2 + u3)) + ... over 8 parts; one-call alternatives
sums = []
for shape in [(4296, 5376), (1008, 1344)]:
    parts = [torch.randn(shape, device=dev) * (10.0 ** (i % 3)) for i in range(8)]
    ref = ((parts[0] + parts[1]) + (parts[2] + parts[3])) + ((parts[4] + parts[5]) + (parts[6] + parts[7]))
    st = torch.stack(parts)
    r = {"shape": list(shape)}
    r["stack_sum_bitwise"] = same(st.sum(0), ref); r["diff_stack_sum"] = int((st.sum(0) != ref).sum())
    r["sequential_bitwise"] = same(sum(parts[1:], parts[0]), ref)
    if shape == (4296, 5376):
        r["ms_eager_tree"] = t(lambda: ((parts[0] + parts[1]) + (parts[2] + parts[3])) + ((parts[4] + parts[5]) + (parts[6] + parts[7])))
        r["ms_stack_sum"] = t(lambda: torch.stack(parts).sum(0))
    sums.append(r)
out["unit_sum"] = sums
try:
    from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel as P
    from rl_engine.backends.extension import _C
    base = torch.randn((4296, 5376), device=dev) * 3; low = torch.randn((4296, 5376), device=dev) * 0.01
    own = {"_C": "loaded"}
    for dt in [torch.bfloat16, torch.float32]:
        k = str(dt).split(".")[-1]
        own["epilogue_bitwise_" + k] = same(P.scaled_add_cast(base, low, 0.3, dt), (base + 0.3 * low).to(dt))
        own["ms_epilogue_" + k] = t(lambda: P.scaled_add_cast(base, low, 0.3, dt))
    parts = [torch.randn((4296, 5376), device=dev) * (10.0 ** (i % 3)) for i in range(8)]
    ref = ((parts[0] + parts[1]) + (parts[2] + parts[3])) + ((parts[4] + parts[5]) + (parts[6] + parts[7]))
    own["unit_sum_bitwise"] = same(P.unit_sum([[x] for x in parts]), ref)
    own["ms_unit_sum"] = t(lambda: P.unit_sum([[x] for x in parts]))
    out["own_kernels"] = own
except Exception as e:  # report, the torch rows stand on their own
    out["own_kernels"] = {"error": repr(e)}
print(json.dumps(out, indent=1))
