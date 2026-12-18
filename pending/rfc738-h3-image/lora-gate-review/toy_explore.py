"""Toy (released shapes, 2 blocks): strict Grid(1,1) gradients vs FP64 / FP32 eager autograd."""
import json, sys, time
import torch
sys.path.insert(0, ".")
from tests.models.minimax_h3_image import test_h3_image_parallel as base
from tests.models.minimax_h3_image.test_h3_image_lora_gate import SPEC
from rl_engine.validation.models import h3_image_lora_gate as gate
from rl_engine.validation.models import h3_image_parallel as hp
from rl_engine.validation.models import h3_image_grad_reference as ref
import importlib.util
from pathlib import Path
spec_ = importlib.util.spec_from_file_location("lg", "tools/validation/models/h3_image_lora_gate.py")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from diffusers import MiniMaxH3ImageTransformer2DModel as M

def group(n):
    if n.startswith("block."):
        leaf = n.split(".", 2)[2]
        if leaf.startswith("lora."):
            return "lora_A" if leaf.endswith(".A") else "lora_B"
        return "block_shards"
    if n.startswith("pdd_proj_out."): return "pdd_head"
    if n in gate.INPUTS: return n
    return "boundary"

weights = base._weights()
print("params", sum(t.numel() for t in weights.values()) / 1e9, "B", flush=True)
strict = base._strict(weights)

def model(dtype):
    with torch.device("meta"):
        m = M(num_layers=base.BLOCKS)
    sd = {k: v.to(dtype) for k, v in weights.items()}
    missing, unexpected = m.load_state_dict(sd, strict=True, assign=True)
    assert not missing and not unexpected
    m.rope = type(m.rope)(rope_freq_dim=16, rope_theta=10000.0).cuda()
    return m.eval()

m64 = model(torch.float64)
out = {}
for task in ("t2i", "edit"):
    for step in (0, 2, 5):
        inputs = base._inputs(task, step=step)
        lora = gate.make_lora(SPEC, base.BLOCKS)
        up = gate.generated_upstream(inputs, 7)
        t0 = time.time()
        s = gate.train_step(strict, hp.canonical_grid(), inputs, SPEC, up, lora=lora)
        r = ref.reference_step(m64, inputs, SPEC, up, lora=lora)
        assert set(s["grads"]) == set(r["grads"]), (set(s["grads"]) ^ set(r["grads"]))
        e = ref.errors(s["grads"], r["grads"])
        ve = float((s["velocity"].double() - r["velocity"].double()).norm() / r["velocity"].double().norm())
        g = ref.group_errors(s["grads"], r["grads"], group)
        worst = sorted(e.items(), key=lambda kv: -kv[1])[:5]
        key = f"{task}.{step}"
        out[key] = {"velocity_error": ve, "groups": g, "worst": worst, "max": worst[0][1]}
        print(key, "vel", f"{ve:.2e}", "max", f"{worst[0][1]:.2e}", worst[0][0],
              {k: f"{v['error']:.2e}" for k, v in g.items()}, f"{time.time()-t0:.1f}s", flush=True)
        if task == "t2i" and step == 2:
            dc = ref.directional_check(m64, inputs, SPEC, up, r["grads"], lora=lora, epsilon=1e-4)
            print("fd64", dc, flush=True); out["fd64"] = dc
            dc2 = ref.directional_check(m64, inputs, SPEC, up, r["grads"], lora=lora, epsilon=1e-3)
            print("fd64 e1e-3", dc2, flush=True)
            # strict vs FP64 along the same direction (the strict gradient's directional derivative)
            dcs = ref.directional_check(m64, inputs, SPEC, up, s["grads"], lora=lora, epsilon=1e-4)
            print("strict-dir", dcs, flush=True); out["strict_dir"] = dcs
            # planted wrong VJPs
            bad = dict(s["grads"]); n = "block.1.lora.attn.to_v.B"; bad[n] = bad[n] * 1.05
            print("planted x1.05", ref.errors(bad, r["grads"])[n], flush=True)
        del s, r
        torch.cuda.empty_cache()
del m64; torch.cuda.empty_cache()
m32 = model(torch.float32)
m64 = None
for task, step in (("t2i", 2), ("edit", 5)):
    inputs = base._inputs(task, step=step)
    lora = gate.make_lora(SPEC, base.BLOCKS)
    up = gate.generated_upstream(inputs, 7)
    r32 = ref.reference_step(m32, inputs, SPEC, up, lora=lora)
    s = gate.train_step(strict, hp.canonical_grid(), inputs, SPEC, up, lora=lora)
    g = ref.group_errors(s["grads"], r32["grads"], group)
    print("strict vs fp32", task, step, {k: f"{v['error']:.2e}" for k, v in g.items()}, flush=True)
    out[f"fp32.{task}.{step}"] = {k: {"r32": r32["grads"][k].double().norm().item()} for k in list(r32["grads"])[:0]}
    torch.save({k: v.cpu() for k, v in r32["grads"].items()}, f"/tmp/r32_{task}{step}.pt")
del m32; torch.cuda.empty_cache()
m64 = model(torch.float64)
for task, step in (("t2i", 2), ("edit", 5)):
    inputs = base._inputs(task, step=step)
    lora = gate.make_lora(SPEC, base.BLOCKS)
    up = gate.generated_upstream(inputs, 7)
    r64 = ref.reference_step(m64, inputs, SPEC, up, lora=lora)
    r32 = torch.load(f"/tmp/r32_{task}{step}.pt")
    g = ref.group_errors(r32, {k: v.cpu() for k, v in r64["grads"].items()}, group)
    print("fp32 vs fp64", task, step, {k: f"{v['error']:.2e}" for k, v in g.items()}, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
