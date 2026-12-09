"""D2 extra (CPU only): per-tensor sha256 of the G1 and H1 call dumps (same request). usage: compare_calls.py G1/calls H1/calls"""
import hashlib, sys
import torch
A, B = sys.argv[1], sys.argv[2]
def flat(o, p=''):
    if isinstance(o, torch.Tensor): yield p, o
    elif isinstance(o, dict):
        for k, v in o.items(): yield from flat(v, f'{p}.{k}' if p else str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o): yield from flat(v, f'{p}[{i}]')
    else: yield p, o
def h(t):
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes() if t.numel() else b'').hexdigest()[:16]
for c in ('call0.pt', 'call1.pt'):
    a = dict(flat(torch.load(f'{A}/{c}', map_location='cpu', weights_only=True)))
    b = dict(flat(torch.load(f'{B}/{c}', map_location='cpu', weights_only=True)))
    print(f'== {c}: keys G1 {len(a)} H1 {len(b)}, same key set {set(a) == set(b)}')
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor):
            hx, hy = h(x), h(y); same = hx == hy
            d = '' if same or x.shape != y.shape or not x.is_floating_point() else f' max_abs {(x.float() - y.float()).abs().max().item():.6g}'
            print(f'  {k:55s} {str(tuple(x.shape)):18s} {str(x.dtype):15s} {"SAME" if same else "DIFF"} G1 {hx} H1 {hy}{d}')
        else:
            print(f'  {k:55s} non-tensor {"SAME" if x == y else "DIFF"}')
