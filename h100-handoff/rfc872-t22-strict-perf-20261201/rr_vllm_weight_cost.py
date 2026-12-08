"""Round 3, tier 0: per-call host cost of strict_rms_norm with vLLM's ModelWeightParameter weight.

Runs on whichever tree is on PYTHONPATH; registers vLLM's parameter class the way the vLLM
integration does when the tree has the registration (the fix tree). One H100, 5 samples each.
usage: python rr_vllm_weight_cost.py OUT_JSON
"""

import json
import sys
import time

import torch
from vllm.model_executor.parameter import BasevLLMParameter, ModelWeightParameter

from rl_engine.reference.norm import rms_norm
from rl_engine.utils import eager_dispatch

registered = None
if hasattr(eager_dispatch, "register_dispatch_transparent_type"):
    registered = eager_dispatch.register_dispatch_transparent_type(BasevLLMParameter)


def per_call_us(call, iterations=3000):
    for _ in range(200):
        call()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e6 / iterations


device = torch.device("cuda", 0)
x = torch.randn(65, 4096, device=device, dtype=torch.bfloat16)
plain = torch.nn.Parameter(
    torch.ones(4096, device=device, dtype=torch.bfloat16), requires_grad=False
)
vllm_weight = torch.Tensor._make_subclass(ModelWeightParameter, plain.detach().clone(), False)
rows = {}
with torch.inference_mode():
    takes_fast_path = eager_dispatch.direct_call_allowed(x, vllm_weight)
    assert torch.equal(
        rms_norm.strict_rms_norm(x, plain, eps=1e-6),
        rms_norm.strict_rms_norm(x, vllm_weight, eps=1e-6),
    )
    for _ in range(5):
        rows.setdefault("wrapper_plain_parameter", []).append(
            per_call_us(lambda: rms_norm.strict_rms_norm(x, plain, eps=1e-6))
        )
        rows.setdefault("wrapper_vllm_weight", []).append(
            per_call_us(lambda: rms_norm.strict_rms_norm(x, vllm_weight, eps=1e-6))
        )
        rows.setdefault("registered_op_vllm_weight", []).append(
            per_call_us(lambda: torch.ops.rl_kernel.strict_rms_norm(x, vllm_weight, 1e-6))
        )
out = {"registration": registered, "vllm_weight_takes_fast_path": takes_fast_path}
out.update({k: {"samples_us": v, "median_us": sorted(v)[len(v) // 2]} for k, v in rows.items()})
json.dump(out, open(sys.argv[1], "w"), indent=1)
print({k: (round(v["median_us"], 2) if isinstance(v, dict) else v) for k, v in out.items()})
