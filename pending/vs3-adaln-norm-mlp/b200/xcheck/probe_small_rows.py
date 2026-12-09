"""Does the released RMSNorm statistic change with the row count? (out-of-repo probe)"""
import json, sys
import torch
sys.path.insert(0, sys.argv[1])
from rl_engine.reference.vidu_s3 import ops
out = {}
g = torch.Generator(device="cpu").manual_seed(0)
for H in (512, 1024, 2048, 3072, 4096, 5120):
    big = (torch.randn(64, H, generator=g) * 3).to(torch.bfloat16).cuda()
    for w32, name in ((False, "pro"), (True, "mini")):
        ref = ops.rms_norm(big, None, weight_in_fp32=w32)
        bad = []
        for n in list(range(1, 33)) + [48, 63]:
            for start in (0, 64 - n):
                o = ops.rms_norm(big[start:start + n].clone(), None, weight_in_fp32=w32)
                if not torch.equal(o, ref[start:start + n]):
                    bad.append([n, start, int((o != ref[start:start + n]).sum())])
        out[f"{name}.H{H}"] = bad
        print(name, H, "mismatching (n,start,count):", bad, flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
