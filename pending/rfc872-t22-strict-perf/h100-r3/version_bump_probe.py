import torch
from torch.autograd.graph import increment_version
def body(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
    torch.mm(a, b, out=x)
op = torch.library.custom_op("vbump_probe::mm_into", body, mutates_args={"x"})
def fast(x, a, b):
    body(x, a, b); increment_version(x)
a = torch.randn(4, 4); b = torch.randn(4, 4)
res = {}
for name, fn in (("op", op), ("fast", fast)):
    x = torch.zeros(4, 4)
    v0 = x._version
    with torch.inference_mode():
        fn(x, a, b)
    d = x._version - v0
    # saved-tensor check
    w = torch.randn(4, 4, requires_grad=True)
    loss = (w * x).sum()
    with torch.inference_mode():
        fn(x, a, b)
    try:
        loss.backward(); raised = False
    except RuntimeError as e:
        raised = "modified by an inplace operation" in str(e)
    res[name] = (d, raised)
print(torch.__version__, res)
