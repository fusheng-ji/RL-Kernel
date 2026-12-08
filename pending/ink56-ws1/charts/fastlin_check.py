"""tc forward logits vs fast_linear(out_dtype=fp32) and the dW kernel id at the PR head."""
import json, sys
import torch
from rl_engine.backends.shared.triton.inkling2_ws1 import lm_head_tc
from rl_engine.models.inkling2.dense_linear import fast_linear

torch.manual_seed(0)
h = torch.randn(1024, 2304, device="cuda").bfloat16()
w = (torch.randn(201024, 2304, device="cuda") * 0.02).bfloat16()
a = lm_head_tc.materialized_logits(h, w)
b = fast_linear(h, w, out_dtype=torch.float32)
res = {"tc_logits_eq_fast_linear_fp32": bool(torch.equal(a, b)), "max_abs": float((a - b).abs().max()),
       "lm_head_kernel_id": lm_head_tc.KERNEL_ID}
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[1], "w"), indent=1)
