"""Released weights, B200, t2i_upscaled steps 0 and 4 (B200 inputs): FP32 reference gradients
(saved), native Diffusers BF16 autograd gradients, and per-block error profiles of strict BF16
and native BF16 against FP32."""
import json, sys, time
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
sys.path.insert(0, ".")
import importlib.util
spec_ = importlib.util.spec_from_file_location("lg", "tools/validation/models/h3_image_lora_gate.py")
LG = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(LG)
from rl_engine.validation.models import h3_image_lora_gate as gate
from rl_engine.validation.models import h3_image_grad_reference as ref
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from diffusers import MiniMaxH3ImageTransformer2DModel as M

root, prev, out, inp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
plan = [("t2i_upscaled", 0), ("t2i_upscaled", 4)]
loaded = LG.STEP_TOOL.load_inputs(inp, "t2i_upscaled")[1]
spec = LG._spec(50)
lora = gate.make_lora(spec, 50, device="cpu")

def run(dtype, tag):
    model = M.from_pretrained(str(root / "transformer_diffusers"), torch_dtype=dtype).to("cuda").eval().requires_grad_(False)
    model.enable_gradient_checkpointing()
    for f, k in plan:
        inputs = loaded[k]
        up = gate.generated_upstream(inputs, 1000 * k + 17)
        t0 = time.time()
        r = ref.reference_step(model, inputs, spec, up, lora=lora)
        g = {n: v.detach().float().contiguous().cpu() for n, v in r["grads"].items()}
        g["__velocity"] = r["velocity"].float().contiguous().cpu()
        save_file(g, str(out / f"{tag}.{f}.{k}.safetensors"))
        print(tag, f, k, f"{time.time()-t0:.0f}s", flush=True)
        del r; torch.cuda.empty_cache()
    del model; torch.cuda.empty_cache()

if not (out / "fp32.t2i_upscaled.4.safetensors").exists():
    run(torch.float32, "fp32")
run(torch.bfloat16, "native_bf16")

def block_of(n):
    return int(n.split(".")[1]) if n.startswith("block.") else None

report = {}
for f, k in plan:
    r32 = load_file(str(out / f"fp32.{f}.{k}.safetensors"))
    v32 = r32.pop("__velocity")
    for tag, path in (("strict", prev / f"strict.b200.{f}.{k}.safetensors"), ("native_bf16", out / f"native_bf16.{f}.{k}.safetensors")):
        g = load_file(str(path)); v = g.pop("__velocity")
        fam = ref.group_errors(g, r32, LG._group)
        per_block = {}
        for n in r32:
            b = block_of(n)
            if b is None or ".lora." not in n:
                continue
            s = per_block.setdefault(b, [0.0, 0.0])
            d = g[n].double() - r32[n].double()
            s[0] += float(d.pow(2).sum()); s[1] += float(r32[n].double().pow(2).sum())
        prof = {b: (a / c) ** 0.5 for b, (a, c) in sorted(per_block.items())}
        ve = float((v.double() - v32.double()).norm() / v32.double().norm())
        report[f"{tag}.{f}.{k}"] = {"velocity_error": ve, "families": fam, "lora_error_by_block": prof}
        print(tag, f, k, "vel", f"{ve:.3e}", {a: f"{b['error']:.3f}/{b['cosine']:.3f}" for a, b in fam.items()}, flush=True)
        print("   lora err by block", " ".join(f"{b}:{e:.2f}" for b, e in prof.items()), flush=True)
(out / "report2.json").write_text(json.dumps(report, indent=1) + "\n")
print("done", flush=True)
