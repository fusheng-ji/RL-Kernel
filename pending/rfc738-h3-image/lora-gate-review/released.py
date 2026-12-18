"""Released weights, one B200: strict Grid(1,1) BF16 gradients vs FP32 eager autograd of the
Diffusers transformer, on the B200 inputs and on the same inputs with prompt_embeds moved by one
BF16 ulp on 1 %. Phase "strict" saves gradients; phase "reference" compares."""
import hashlib, json, sys, time
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
sys.path.insert(0, ".")
import importlib.util
spec_ = importlib.util.spec_from_file_location("lg", "tools/validation/models/h3_image_lora_gate.py")
LG = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(LG)
from rl_engine.models.minimax_h3_image import pdd_head as ph
from rl_engine.validation.models import h3_image_lora_gate as gate
from rl_engine.validation.models import h3_image_parallel as hp
from rl_engine.validation.models import h3_image_step as hs
from rl_engine.validation.models import h3_image_grad_reference as ref
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

phase, root, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sets = {"b200": Path(sys.argv[4]), "pert": Path(sys.argv[5])}
plan = [("t2i_upscaled", 0), ("t2i_upscaled", 4), ("edit_two_refs", 0)]
out.mkdir(parents=True, exist_ok=True)

def sha(t):
    t = t.contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()

loaded = {(s, f): LG.STEP_TOOL.load_inputs(d, f) for s, d in sets.items() for f in {f for f, _ in plan}}
if phase == "inputs":
    rec = {}
    for (s, f), (meta, steps) in loaded.items():
        raw = load_file(str(sets[s] / f"{f}.inputs.safetensors"))
        rec[f"{s}.{f}"] = {k: sha(v) for k, v in sorted(raw.items())}
    (out / "inputs-sha256.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1)); raise SystemExit(0)

spec = LG._spec(50)
lora = gate.make_lora(spec, 50, device="cpu")
if phase == "strict":
    model = LG.STEP_TOOL._transformer(root, torch.device("cuda"))
    strict = hs.StrictImageTransformer(dict(model.named_parameters()), ph.from_diffusers(model), require_attention_row=True)
    lora_cuda = [{t: {p: v.cuda() for p, v in d.items()} for t, d in b.items()} for b in lora]
    for s in sets:
        for f, k in plan:
            inputs = loaded[(s, f)][1][k]
            up = gate.generated_upstream(inputs, 1000 * k + 17)
            t0 = time.time()
            run = gate.train_step(strict, hp.canonical_grid(), inputs, spec, up, lora=lora_cuda)
            torch.cuda.synchronize()
            g = {n: v.detach().contiguous().cpu() for n, v in run["grads"].items()}
            g["__velocity"] = run["velocity"].contiguous().cpu()
            save_file(g, str(out / f"strict.{s}.{f}.{k}.safetensors"))
            print("strict", s, f, k, "vel", gate.digest(run["velocity"])[:12], {a: round(b, 1) for a, b in LG._norms(run["grads"]).items()}, f"{time.time()-t0:.0f}s", flush=True)
            del run; torch.cuda.empty_cache()
    raise SystemExit(0)

# reference
from diffusers import MiniMaxH3ImageTransformer2DModel as M
model = M.from_pretrained(str(root / "transformer_diffusers"), torch_dtype=torch.float32)
model = model.to("cuda").eval().requires_grad_(False)
model.enable_gradient_checkpointing()
print("fp32 model loaded", torch.cuda.memory_allocated() / 2**30, "GiB", flush=True)
report = {}
refs = {}
for f, k in plan:
    for s in sets:
        inputs = loaded[(s, f)][1][k]
        up = gate.generated_upstream(inputs, 1000 * k + 17)
        t0 = time.time()
        try:
            r = ref.reference_step(model, inputs, spec, up, lora=lora)
        except torch.OutOfMemoryError as e:
            print("OOM", s, f, k, flush=True); torch.cuda.empty_cache(); continue
        sg = load_file(str(out / f"strict.{s}.{f}.{k}.safetensors"))
        vel = sg.pop("__velocity")
        rg = {n: v.detach().float().cpu() for n, v in r["grads"].items()}
        ve = float((vel.double() - r["velocity"].cpu().double()).norm() / r["velocity"].cpu().double().norm())
        groups = ref.group_errors(sg, rg, LG._group)
        per = ref.errors(sg, rg)
        worst = sorted(per.items(), key=lambda kv: -kv[1])[:8]
        key = f"{s}.{f}.{k}"
        report[key] = {"velocity_error": ve, "groups": groups, "worst": worst,
                       "reference_norms": {a: round(b, 2) for a, b in LG._norms(rg).items()}}
        print(key, "vel err", f"{ve:.3e}", f"{time.time()-t0:.0f}s", flush=True)
        for gname, v in groups.items():
            print(f"   {gname:14s} ref {v['reference_norm']:10.1f} strict {v['norm']:10.1f} err {v['error']:.3e} cos {v['cosine']:.5f}", flush=True)
        print("   worst", [(n, round(e, 4)) for n, e in worst[:4]], flush=True)
        refs[s] = rg
        del r; torch.cuda.empty_cache()
    if len(refs) == 2:  # the true change from the 1-ulp move: FP32 reference b200 vs pert
        groups = ref.group_errors(refs["pert"], refs["b200"], LG._group)
        report[f"ref-pert-vs-ref-b200.{f}.{k}"] = groups
        print(f"ref pert vs ref b200 {f} {k}", {g: f"{v['error']:.3e}" for g, v in groups.items()}, flush=True)
    refs = {}
    (out / "reference-report.json").write_text(json.dumps(report, indent=1) + "\n")
print("done", flush=True)
