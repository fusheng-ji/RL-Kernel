"""Compare two rollout_tp4/calls dirs (call*.pt) value for value, bitwise for tensors."""
import sys, glob, os, torch
def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items(): yield from flat(v, f"{p}.{k}" if p else str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o): yield from flat(v, f"{p}[{i}]")
    else: yield p, o
def eq(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8) if a.is_floating_point() else a, b.view(torch.uint8) if b.is_floating_point() else b)
    return a == b
ref, new = sys.argv[1], sys.argv[2]
n = d = 0; firsts = []
for f in sorted(glob.glob(f"{ref}/calls/*.pt")):
    g = os.path.join(new, "calls", os.path.basename(f))
    A = dict(flat(torch.load(f, map_location="cpu", weights_only=False)))
    B = dict(flat(torch.load(g, map_location="cpu", weights_only=False)))
    for k in set(A) | set(B):
        n += 1
        if k not in A or k not in B or not eq(A[k], B[k]):
            d += 1
            if len(firsts) < 3: firsts.append((os.path.basename(f), k))
print(f"{n} values, {d} differ", firsts)
