// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Batch-invariant FP32 GEMM with one written-out reduction order.
//
//   acc = bias[n] (or 0);  for k ascending: acc = rn32(acc + rn32(a[m,k] * b[n,k]))
//
// For the projections a quantized diffusion transformer keeps in FP32 (patch,
// timestep and output heads). cuBLAS picks its kernel, and so its reduction
// order, from M: on SM100 the FP32 output heads are what moves a batched
// trajectory away from the single one. Here each output element is one
// sequential chain, so it cannot depend on M, on the row position or on the tile
// that computes it.
//
// mul.rn and add.rn are separate, non-.ftz PTX instructions (no contraction to
// FMA), so the bytes equal the PyTorch golden ordered_matmul_fp32; the file
// refuses --use_fast_math. One block computes a 16 x 16 output tile: its threads
// load a K chunk of 16 A rows and 16 B rows into shared memory, then run 256
// chains.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>

#if defined(__USE_FAST_MATH__)
#error "ordered_gemm_fp32 requires precise FP32 math; disable --use_fast_math"
#endif

namespace {

constexpr int kTile = 16;
constexpr int kThreads = kTile * kTile;
constexpr int kChunk = 128;

__device__ __forceinline__ float add_product(float acc, float a, float b) {
  float product, sum;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(product) : "f"(a), "f"(b));
  asm("add.rn.f32 %0, %1, %2;" : "=f"(sum) : "f"(acc), "f"(product));
  return sum;
}

__global__ void __launch_bounds__(kThreads) ordered_gemm_fp32_kernel(
    const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ bias,
    float* __restrict__ out, int64_t rows, int64_t cols, int64_t depth) {
  __shared__ float sa[kChunk][kTile];
  __shared__ float sb[kChunk][kTile];
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kTile;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kTile;
  const int row = threadIdx.x / kTile;
  const int col = threadIdx.x % kTile;
  const bool live = m0 + row < rows && n0 + col < cols;
  float acc = (live && bias != nullptr) ? bias[n0 + col] : 0.0f;

  for (int64_t k0 = 0; k0 < depth; k0 += kChunk) {
    const int width = static_cast<int>(depth - k0 < kChunk ? depth - k0 : kChunk);
    for (int i = threadIdx.x; i < kTile * kChunk; i += kThreads) {
      const int lane = i / kChunk;
      const int k = i % kChunk;
      if (k >= width) continue;
      sa[k][lane] = m0 + lane < rows ? a[(m0 + lane) * depth + k0 + k] : 0.0f;
      sb[k][lane] = n0 + lane < cols ? b[(n0 + lane) * depth + k0 + k] : 0.0f;
    }
    __syncthreads();
    for (int k = 0; k < width; ++k) acc = add_product(acc, sa[k][row], sb[k][col]);
    __syncthreads();
  }
  if (live) out[(m0 + row) * cols + n0 + col] = acc;
}

void check_operand(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.dim() == 2 && t.scalar_type() == torch::kFloat &&
                  t.is_contiguous(),
              "ordered_gemm_fp32: ", name, " must be a contiguous 2-D FP32 CUDA tensor");
}

}  // namespace

// a [M, K], b [N, K], bias [N] or empty -> a @ b^T + bias, FP32 [M, N].
torch::Tensor ordered_gemm_fp32_forward(torch::Tensor a, torch::Tensor b,
                                        torch::optional<torch::Tensor> bias) {
  check_operand(a, "a");
  check_operand(b, "b");
  const int64_t rows = a.size(0);
  const int64_t cols = b.size(0);
  const int64_t depth = a.size(1);
  TORCH_CHECK(depth == b.size(1) && depth > 0 && a.device() == b.device(),
              "ordered_gemm_fp32: a and b must share a device and a positive K");
  const float* bias_ptr = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->device() == a.device() && bias->dim() == 1 &&
                    bias->size(0) == cols && bias->scalar_type() == torch::kFloat &&
                    bias->is_contiguous(),
                "ordered_gemm_fp32: bias must be a contiguous FP32 [N] tensor on a's device");
    bias_ptr = bias->data_ptr<float>();
  }
  const c10::cuda::CUDAGuard guard(a.device());
  auto out = torch::empty({rows, cols}, a.options());
  if (rows == 0 || cols == 0) return out;
  const int64_t tiles_n = (cols + kTile - 1) / kTile;
  const int64_t tiles_m = (rows + kTile - 1) / kTile;
  TORCH_CHECK(tiles_n <= INT32_MAX, "ordered_gemm_fp32: N too large");
  auto stream = at::cuda::getCurrentCUDAStream();
  // Grid Y is limited to 65535 blocks; further rows go out in separate launches.
  constexpr int64_t kMaxGridY = 65535;
  for (int64_t tile = 0; tile < tiles_m; tile += kMaxGridY) {
    const int64_t count = tiles_m - tile < kMaxGridY ? tiles_m - tile : kMaxGridY;
    const int64_t first = tile * kTile;
    const dim3 grid(static_cast<unsigned>(tiles_n), static_cast<unsigned>(count));
    ordered_gemm_fp32_kernel<<<grid, kThreads, 0, stream>>>(
        a.data_ptr<float>() + first * depth, b.data_ptr<float>(), bias_ptr,
        out.data_ptr<float>() + first * cols, rows - first, cols, depth);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
