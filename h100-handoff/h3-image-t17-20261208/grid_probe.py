"""T17 grid probe: do two trees give the same bytes on one GPU?

    python grid_probe.py run --root <H3-Image> --capture <tensors.pt> \
        --reference <#888 reference> --out <file.json>
    python -I grid_probe.py compare <out.json> --head <head.json> --sync <sync.json> \
        [--base <t15.json>]
    python -I grid_probe.py tensors <out.json> <T15 results folder> <T17 results folder>

``run`` (from the tree under test, PYTHONPATH=<tree>):
  FA4 (the op the grid binds, deterministic, num_splits 1): sha256 of out / dQ / dK / dV at 276,
  4,409, 8,473 and 18,867 rows, 56 heads x 128. Inputs are drawn on the CPU.
  The image grid block, Grid(1, 1), attention h3_full and fa4, cases rl (step 0 of a captured
  request) and t2i_square_2048: sha256 of the forward (no LoRA, twice), of old_log_prob (LoRA),
  of the training output and of the LoRA gradients.
``compare`` (reads the JSON files only): the head against the sync-only commit must be equal
  everywhere; the sync-only commit against T15's head may differ in the LoRA gradients only.
``tensors``: every tensor of the four rollout captures of two runs, bit for bit.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import traceback
from pathlib import Path

import torch


def sha(t) -> str:
    raw = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def fa4_part(sizes: list[int]) -> dict:
    from rl_engine.backends.cuda.attention import flash_attn as fa

    op, package_version, source = fa._load_fa4_cute_op()
    res: dict = {"source": source, "package_version": package_version, "sizes": {}}
    for s in sizes:
        try:
            g = torch.Generator().manual_seed(s)
            q, k, v, go = (
                torch.randn(1, s, 56, 128, generator=g).to(torch.bfloat16).cuda() for _ in range(4)
            )
            q, k, v = (x.requires_grad_(True) for x in (q, k, v))
            out = op(
                q,
                k,
                v,
                softmax_scale=1.0 / math.sqrt(128),
                causal=False,
                num_splits=1,
                deterministic=True,
            )
            out = out[0] if isinstance(out, tuple) else out
            out.backward(go)
            res["sizes"][str(s)] = {
                "inputs": sha(torch.cat([q.detach().flatten()[:4096], go.flatten()[:4096]])),
                "out": sha(out),
                "dq": sha(q.grad),
                "dk": sha(k.grad),
                "dv": sha(v.grad),
            }
            del q, k, v, go, out
            torch.cuda.empty_cache()
        except Exception as exc:
            traceback.print_exc()
            res["sizes"][str(s)] = {"error": f"{type(exc).__name__}: {exc}"}
        print("fa4", s, res["sizes"][str(s)], flush=True)
    return res


def model_part(args: argparse.Namespace) -> dict:
    from rl_engine.integrations.engines.rollout.vllm import h3_image_omni_worker as wk
    from rl_engine.validation.models import h3_full_model as hfm
    from rl_engine.validation.models import h3_image_lora_gate as gate
    from rl_engine.validation.models import h3_image_parallel as hp
    from tools.validation.models import h3_image_profile as ip

    device = torch.device("cuda", 0)
    strict, _heads = wk.load_strict(str(args.root / "transformer_diffusers"), device)
    spec = gate.TrainSpec(lora=True, lora_rank=64, lora_alpha=128, checkpoint_blocks=True)
    held = gate.shard_lora(gate.make_lora(spec, strict.num_layers, device=device), spec, 1, 0)
    res: dict = {}
    for att in args.attentions.split(","):
        model = hp.ParallelImageTransformer(strict, hp.canonical_grid(att))
        for case in args.cases.split(","):
            key = f"{att}/{case}"
            entry: dict = {}
            try:
                if case == "rl":
                    inputs = ip._rl_inputs(args.capture, device)
                else:
                    inputs = ip._fixture_inputs(args.reference, case, device)
                entry["rows"] = int(inputs.layout.sequence_length)
                entry["inputs"] = sha(inputs.image_rows)
                with torch.no_grad():
                    entry["forward"] = sha(model(inputs, training=hp.GridTraining(lora=None)))
                    entry["forward_repeat"] = sha(
                        model(inputs, training=hp.GridTraining(lora=None))
                    )
                    entry["old_log_prob"] = sha(model(inputs, training=hp.GridTraining(lora=held)))
                if case in args.train_cases.split(","):
                    grads: dict = {}

                    def sink(block: int, name: str, grad, grads=grads) -> None:
                        k = f"{block}:{name}"
                        grads[k] = grads[k] + grad.float() if k in grads else grad.float().clone()

                    training = hp.GridTraining(lora=held, grad_sink=sink, checkpoint_blocks=True)
                    upstream = gate.generated_upstream(inputs, 0)
                    with hfm._canonical_session(True):
                        out = model(inputs, training=training)
                        out.backward(upstream.to(out))
                    entry["train_out"] = sha(out)
                    h = hashlib.sha256()
                    for name in sorted(grads):
                        h.update(name.encode())
                        h.update(sha(grads[name]).encode())
                    entry["train_grads"] = h.hexdigest()[:16]
                    entry["train_grad_tensors"] = len(grads)
                del inputs
            except Exception as exc:
                traceback.print_exc()
                entry["error"] = f"{type(exc).__name__}: {exc}"
            res[key] = entry
            print(key, entry, flush=True)
            torch.cuda.empty_cache()
    return res


def cmd_run(args: argparse.Namespace) -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import triton

    import rl_engine._C as c

    here = os.path.realpath(os.getcwd())
    res: dict = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "vllm": version("vllm"),
        "flash-attn": version("flash-attn"),
        "cutlass-dsl": version("nvidia-cutlass-dsl"),
        "quack-kernels": version("quack-kernels"),
        "capability": list(torch.cuda.get_device_capability()),
        "ext_from_tree": os.path.realpath(c.__file__).startswith(here),
        "base_gemm": _base_gemm(),
    }
    res["fa4"] = fa4_part([int(s) for s in args.sizes.split(",")])
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    res["model"] = model_part(args)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    return 1 if any("error" in e for e in res["model"].values()) else 0


def _base_gemm() -> dict | None:
    """The backend of the grid's base GEMMs, where the tree has ``base_gemm`` (the head does)."""

    try:
        from rl_engine.backends.cuda.model_specific.minimax_h3 import base_gemm
    except ImportError:
        return None
    return base_gemm.readback()


def _flat(d, prefix="") -> dict:
    out: dict = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}{k}/"))
    else:
        out[prefix[:-1]] = d
    return out


def _differ(a: dict, b: dict) -> dict:
    fa, fb = _flat(a), _flat(b)
    return {k: [fa.get(k), fb.get(k)] for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}


def cmd_compare(args: argparse.Namespace) -> int:
    head, sync = (json.loads(p.read_text()) for p in (args.head, args.sync))
    res: dict = {
        "errors": sorted(
            f"{name}:{k}"
            for name, r in (("head", head), ("sync", sync))
            for k, e in r["model"].items()
            if "error" in e
        ),
        "forward_repeats": all(
            e.get("forward") == e.get("forward_repeat")
            for r in (head, sync)
            for e in r["model"].values()
        ),
        "head_vs_sync": {"model": _differ(sync["model"], head["model"])},
        "fa4_head_vs_sync": _differ(sync["fa4"]["sizes"], head["fa4"]["sizes"]),
        "digests": len(_flat(head["model"])),
        "base_gemm": head.get("base_gemm"),
    }
    res["head_equals_sync"] = not res["head_vs_sync"]["model"] and not res["fa4_head_vs_sync"]
    ok = res["head_equals_sync"] and res["forward_repeats"] and not res["errors"]
    if args.base is not None:
        base = json.loads(args.base.read_text())
        d = _differ(base["model"], sync["model"])
        res["sync_vs_t15"] = d
        res["sync_vs_t15_only_lora_gradients"] = all(k.endswith("/train_grads") for k in d)
        res["fa4_sync_vs_t15"] = _differ(base["fa4"]["sizes"], sync["fa4"]["sizes"])
        ok = ok and res["sync_vs_t15_only_lora_gradients"] and not res["fa4_sync_vs_t15"]
    res["ok"] = ok
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if ok else 1


def _tensors(path: Path) -> dict:
    def walk(d, prefix=""):
        if isinstance(d, dict):
            for k, v in d.items():
                yield from walk(v, f"{prefix}{k}/")
        elif isinstance(d, (list, tuple)):
            for i, v in enumerate(d):
                yield from walk(v, f"{prefix}{i}/")
        elif torch.is_tensor(d):
            yield prefix[:-1], d

    return dict(walk(torch.load(path, map_location="cpu", weights_only=False)))


def cmd_tensors(args: argparse.Namespace) -> int:
    res: dict = {"captures": {}}
    for att in ("h3_full", "fa4"):
        for lane in ("a", "b"):
            rel = f"rr-{att}/rollout-strict-{lane}/tensors.pt"
            if not (args.a / rel).is_file() or not (args.b / rel).is_file():
                res["captures"][rel] = {"missing": True}
                continue
            a, b = _tensors(args.a / rel), _tensors(args.b / rel)
            differ = sorted(
                k
                for k in set(a) | set(b)
                if k not in a
                or k not in b
                or a[k].shape != b[k].shape
                or not torch.equal(a[k], b[k])
            )
            res["captures"][rel] = {"tensors": len(a), "differ": differ[:20], "equal": not differ}
    res["ok"] = all(c.get("equal") for c in res["captures"].values())
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--capture", type=Path, required=True)
    run.add_argument("--reference", type=Path, required=True)
    run.add_argument("--attentions", default="h3_full,fa4")
    run.add_argument("--cases", default="rl,t2i_square_2048")
    run.add_argument("--train-cases", default="rl,t2i_square_2048")
    run.add_argument("--sizes", default="276,4409,8473,18867")
    run.add_argument("--out", type=Path, required=True)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("out", type=Path)
    cmp_.add_argument("--head", type=Path, required=True)
    cmp_.add_argument("--sync", type=Path, required=True)
    cmp_.add_argument("--base", type=Path)
    ten = sub.add_parser("tensors")
    ten.add_argument("out", type=Path)
    ten.add_argument("a", type=Path)
    ten.add_argument("b", type=Path)
    args = ap.parse_args()
    return {"run": cmd_run, "compare": cmd_compare, "tensors": cmd_tensors}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
