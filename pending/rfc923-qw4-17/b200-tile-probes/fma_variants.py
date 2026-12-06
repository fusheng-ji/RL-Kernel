"""QW4-17 probe 3: explicit-FMA state update variants vs the canonical kernel, across V tiles; CPU golden bits."""
import importlib.util, json, os, sys, tempfile
import torch
import rl_engine.backends.shared.triton.linear_attn.gated_delta_rule as gdr
from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.reference.linear_attn import gated_delta_rule_sequence

H, HV, K, V = 16, 32, 128, 128
DEV = "cuda"
contract = GDNContract(H, HV, K, V, scale=K**-0.5, use_qk_l2norm=True)
src = open(gdr.__file__).read()
OLD_UPD = "        b_h += b_v[:, None] * b_k[None, :]\n"
assert OLD_UPD in src
variants = {
    "fma_vk": OLD_UPD.replace("b_h += b_v[:, None] * b_k[None, :]", "b_h = tl.fma(b_v[:, None], b_k[None, :], b_h)"),
    "fma_he": None,  # h' = fma(h, e, v*k): needs decay moved
}
mods = {"canonical": gdr}
d = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
def load(name, text):
    p = os.path.join(d, f"gdr_{name}.py"); open(p, "w").write(text)
    spec = importlib.util.spec_from_file_location(f"gdr_{name}", p); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m
mods["fma_vk"] = load("fma_vk", src.replace(OLD_UPD, variants["fma_vk"]))
OLD_DEC = "        b_h *= tl.exp(g_val)\n"
assert OLD_DEC in src
he = src.replace(OLD_DEC, "        decay = tl.exp(g_val)\n        b_h_old = b_h\n").replace(
    "        b_v -= tl.sum(b_h * b_k[None, :], 1)\n", "        b_h = b_h_old * decay\n        b_v -= tl.sum(b_h * b_k[None, :], 1)\n").replace(
    OLD_UPD, "        b_h = tl.fma(b_h_old, decay, b_v[:, None] * b_k[None, :])\n")
mods["fma_he"] = load("fma_he", he)
nofma = src.replace(OLD_UPD, "        b_h += tl.inline_asm_elementwise('mul.rn.f32 $0, $1, $2;', '=r,r,r', [b_v[:, None], b_k[None, :]], dtype=tl.float32, is_pure=True, pack=1)\n")
mods["nofma"] = load("nofma", nofma)

def bits(t):
    t = t.contiguous(); return t.view(torch.int16 if t.element_size() == 2 else torch.int32)
def nd(a, b): return int((bits(a) != bits(b)).sum())

def case(lengths, sd, seed):
    g = torch.Generator().manual_seed(seed)
    T = sum(lengths)
    qkv = torch.randn(T, 2 * H * K + HV * V, generator=g).bfloat16()
    a = torch.randn(T, HV, generator=g).bfloat16(); b = torch.randn(T, HV, generator=g).bfloat16()
    A_log = torch.empty(HV).uniform_(0, 2.7, generator=g); dt = torch.randn(HV, generator=g)
    st = (torch.randn(len(lengths) + 2, HV, V, K, generator=g) * 0.1).to(sd)
    slots = torch.randperm(len(lengths) + 2, generator=g)[: len(lengths)]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    return [t.to(DEV) for t in (qkv, a, b, A_log, dt, st, slots)], cu

def run(mod, bv, args, cu):
    mod.BLOCK_V = bv
    qkv, a, b, A_log, dt, st, slots = args
    return mod.launch_gated_delta_rule_recurrent(qkv, a, b, A_log, dt, st, slots, cu.to(DEV), num_k_heads=H, scale=K**-0.5, use_qk_l2norm=True)

rows = []
for sd in (torch.float32, torch.bfloat16):
    for lengths in ([1] * 8, [5, 1, 9]):
        args, cu = case(lengths, sd, 3)
        base_o, base_s = run(gdr, 32, args, cu)
        cpu_o, cpu_s = gated_delta_rule_sequence(*[t.cpu() for t in args], cu, contract=contract)
        row = {"state": str(sd)[6:], "lengths": lengths, "canonical_bv32_vs_cpu": {"out": nd(base_o.cpu(), cpu_o), "state": nd(base_s.cpu(), cpu_s)}}
        for name, mod in mods.items():
            for bv in (4, 8, 16, 32, 64, 128):
                o, s = run(mod, bv, args, cu)
                row[f"{name}_bv{bv}"] = {"out_vs_canon": nd(o, base_o), "state_vs_canon": nd(s, base_s),
                                         "out_vs_cpu": nd(o.cpu(), cpu_o), "state_vs_cpu": nd(s.cpu(), cpu_s)}
            mod.BLOCK_V = 32
        rows.append(row); print(json.dumps(row), flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
