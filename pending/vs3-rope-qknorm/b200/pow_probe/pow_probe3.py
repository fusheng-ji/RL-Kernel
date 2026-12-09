"""Golden pow256_f32 vs Triton libdevice.pow (fusion off) over all 2i/w exponents. Out-of-repo probe."""
import json, sys
sys.path.insert(0, sys.argv[1])
import torch, triton, triton.language as tl
from triton.language.extra.cuda import libdevice
from rl_engine.reference.vidu_s3.rope import pow256_f32

@triton.jit
def k(E, P, F, N, BLOCK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = o < N
    p = libdevice.pow(256.0, tl.load(E + o, m))
    tl.store(P + o, p, m)
    tl.store(F + o, tl.div_rn(1.0, p), m)

dev = torch.device("cuda")
es = []
for w in range(2, 1025, 2):
    inv = torch.tensor(1.0 / w, dtype=torch.float32)
    es += [((torch.tensor(float(i)) * 2.0) * inv).item() for i in range(w // 2)]
g = torch.Generator().manual_seed(0)
e = torch.cat([torch.tensor(es), torch.rand(1 << 20, generator=g)]).float().to(dev)
P, F = torch.empty_like(e), torch.empty_like(e)
k[(triton.cdiv(e.numel(), 256),)](e, P, F, e.numel(), 256, enable_fp_fusion=False)
ours = pow256_f32(e)
out = {"n_table_exponents": len(es), "n_random": 1 << 20,
       "pow_mismatch_table": int((ours[:len(es)] != P[:len(es)]).sum()),
       "pow_mismatch_random": int((ours[len(es):] != P[len(es):]).sum()),
       "freq_mismatch_all": int((1.0 / ours != F).sum()),
       "torch_pow_mismatch_table": int((torch.pow(torch.tensor(256.0, device=dev), e[:len(es)]) != P[:len(es)]).sum())}
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[2], "w"), indent=1)
