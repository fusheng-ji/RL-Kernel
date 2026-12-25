"""At which batch sizes does a 17a row change its bytes on this GPU?

The test suite asserts that there are none. This lists them for each operator, input spread and
PyTorch BLAS backend, so that a failure tells how far it goes.
"""

import torch

from rl_engine.kernels.ops.cuda.moe import hy41_latent_proj as op

H, L, BIG = op.HIDDEN, op.LATENT, 4096
SIZES = (*range(1, 1101), 1536, 2000, 2047, 2048, 3000, 4000)
FP32 = torch.float32


def ranges(sizes):
    out = []
    for t in sizes:
        if out and out[-1][1] == t - 1:
            out[-1][1] = t
        else:
            out.append([t, t])
    text = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out[:20])
    return text + (" ..." if len(out) > 20 else "")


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
        x, lat, res = rand((BIG, H), spread), rand((BIG, L), spread), rand((BIG, H), 0)
        down, up = rand((L, H), spread, H**-0.5), rand((H, L), spread, L**-0.5)
        ops = {
            "down BF16": lambda r: op.down_proj_cuda(x[r], down),
            "down FP32": lambda r: op.gemm_cuda(x[r], down.t(), None, FP32),
            "up+shared FP32": lambda r: op.up_proj_cuda(lat[r], up, res[r], FP32),
            "dx up BF16": lambda r: op.up_backward_cuda(x[r], up),
            "dx up FP32": lambda r: op.gemm_cuda(x[r], up, None, FP32),
            "dx down FP32": lambda r: op.down_backward_cuda(lat[r], down, res[r], FP32),
        }
        for backend in ("cublas", "cublaslt"):
            torch.backends.cuda.preferred_blas_library(backend)
            for name, fn in ops.items():
                full, bad, worst = fn(slice(None)), [], 0.0
                for t in SIZES:
                    share = 0.0
                    for r in (slice(0, t), slice(BIG - t, BIG)):
                        got = fn(r)
                        if not torch.equal(got, full[r]):
                            share = max(share, float((got != full[r]).float().mean()))
                    if share:
                        bad.append(t)
                        worst = max(worst, share)
                if backend == "cublas":  # PyTorch's default, and what the tests gate
                    total += len(bad)
                case = f"{backend:>8} spread {spread:>2} {name:>14}"
                print(
                    f"{case}: {len(bad)} of {len(SIZES)} sizes, worst {worst:.2%} | {ranges(bad)}"
                )
    print("ROWS", "EQUAL" if total == 0 else f"CHANGE in {total} cases")


if __name__ == "__main__":
    main()
