"""Do the two tile shapes of the fallback Triton kernel give the same bytes on this GPU?

One line per product, input spread and row count: how many FP32 outputs differ, and by how much.
Only needed if cuBLAS does not keep a row's bytes here. ``fallback_kernel.py`` is the 17a kernel of
commit c48fdeb52, unchanged.
"""

import fallback_kernel as op
import torch

H, L = op.HIDDEN, op.LATENT


def main():
    g = torch.Generator(device="cuda").manual_seed(0)

    def rand(shape, spread, std=1.0):
        x = torch.randn(shape, generator=g, device="cuda") * std
        if spread:
            x *= 2.0 ** torch.randint(-spread, spread + 1, shape, generator=g, device="cuda")
        return x.bfloat16()

    print(torch.cuda.get_device_name(), "SM%d%d" % torch.cuda.get_device_capability())
    total = 0
    for spread in (0, 12):
        for t in (1, 67, 1000, 1024, 4096):
            x, lat, res = rand((t, H), spread), rand((t, L), spread), rand((t, H), 0)
            down = rand((L, H), spread, H**-0.5)
            up = rand((H, L), spread, L**-0.5)
            for name, a, b, r in (
                ("down", x, down.t(), None),
                ("up+shared", lat, up.t(), res),
                ("dx up", x, up, None),
                ("dx down", lat, down, res),
                ("dW up", x.t(), lat, None),
                ("dW down", lat.t(), x, None),
            ):
                p, q = (op.gemm_cuda(a, b, r, torch.float32, k) for k in (op.TILE, op.WIDE_TILE))
                n = int((p.view(torch.int32) != q.view(torch.int32)).sum())
                gap = float((p - q).abs().max())
                total += n
                case = f"spread {spread:>2} T {t:>4} {name:>9}"
                print(f"{case}: {n} of {p.numel()} differ, max {gap:.3e}")
    print("TILES", "EQUAL" if total == 0 else f"DIFFER in {total} elements")


if __name__ == "__main__":
    main()
