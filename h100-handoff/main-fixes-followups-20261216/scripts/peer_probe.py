"""Old _C (no device guard), peer access enabled: does a values-only check pass, and on which device do the kernels run?"""
import sys
import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile
import rl_engine._C as C
from rl_engine.backends.cuda.norm.rmsnorm import rmsnorm_cuda
print("_C:", C.__file__)
print("can_device_access_peer(0,1):", torch.cuda.can_device_access_peer(0, 1))
# A device-to-device copy makes PyTorch enable peer access between the pair.
torch.ones(4, device="cuda:0").copy_(torch.ones(4, device="cuda:1")); torch.cuda.synchronize(0); torch.cuda.synchronize(1)
torch.manual_seed(0)
x = torch.randn(64, 4096, dtype=torch.bfloat16); w = torch.randn(4096, dtype=torch.bfloat16); dy = torch.randn(64, 4096, dtype=torch.bfloat16)
def run():
    xr = x.to("cuda:1").requires_grad_(True); wr = w.to("cuda:1").requires_grad_(True)
    y = rmsnorm_cuda(xr, wr); y.backward(dy.to("cuda:1"))
    return y.detach(), xr.grad, wr.grad
with torch.cuda.device(1):
    want = run(); torch.cuda.synchronize(1)
with torch.cuda.device(0):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        have = run(); torch.cuda.synchronize(0); torch.cuda.synchronize(1)
print("values equal:", all(torch.equal(a, b) for a, b in zip(want, have)))
print("rmsnorm kernel devices:", sorted({e.device_index for e in prof.events() if e.device_type == DeviceType.CUDA and "rmsnorm" in e.name}))
