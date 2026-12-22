// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// MXFP4 (E2M1 nibbles, one E8M0 scale per 32 elements) -> BF16 for the strict Kimi-K3.1 experts.
//
// out[g, r, c] = BF16(E2M1(nibble c of packed[index[g], r]) * 2^(scale[index[g], r, c / 32] - 127))
//
// Low nibble first.  Elementwise FP32 product and one rounding, as the PyTorch LUT version
// (kimi_k31_strict_math.dequant_mxfp4), so stacking or reordering experts changes no bit.  The
// experts are read through ``index`` in place: no gathered copy of the packed bytes.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int kBlock = 32;  // elements per E8M0 scale
constexpr int kThreads = 256;

__device__ __forceinline__ float e2m1(uint32_t code) {
  const uint32_t e = (code >> 1) & 3u;
  const float m = static_cast<float>(code & 1u);
  const float mag = e == 0 ? 0.5f * m : (1.0f + 0.5f * m) * static_cast<float>(1u << e) * 0.5f;
  return (code & 8u) ? -mag : mag;
}

// One thread per 32-element block.
__global__ void k31_mxfp4_dequant_kernel(const uint8_t* __restrict__ packed,
                                         const uint8_t* __restrict__ scale,
                                         const int64_t* __restrict__ index,
                                         __nv_bfloat16* __restrict__ out, int64_t total, int rows,
                                         int blocks, int64_t packed_expert, int64_t packed_row,
                                         int64_t scale_expert, int64_t scale_row) {
  const int64_t id = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (id >= total) return;
  const int b = static_cast<int>(id % blocks);
  const int64_t gr = id / blocks;
  const int64_t e = index[gr / rows];
  const int64_t r = gr % rows;
  const uint8_t* src = packed + e * packed_expert + r * packed_row + b * (kBlock / 2);
  const float sc = ldexpf(1.0f, static_cast<int>(scale[e * scale_expert + r * scale_row + b]) - 127);
  __nv_bfloat16* dst = out + id * kBlock;
  for (int i = 0; i < kBlock / 2; ++i) {
    const uint32_t byte = src[i];
    const __nv_bfloat162 pair =
        __floats2bfloat162_rn(e2m1(byte & 0xFu) * sc, e2m1(byte >> 4) * sc);
    *reinterpret_cast<__nv_bfloat162*>(dst + 2 * i) = pair;
  }
}

}  // namespace

// packed uint8 [E, R, C / 2], scale uint8 [E, R, C / 32] (last dims contiguous, other strides
// free), index int64 [G] -> BF16 [G, R, C].
torch::Tensor k31_mxfp4_dequant_cuda(torch::Tensor packed, torch::Tensor scale,
                                     torch::Tensor index) {
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == torch::kUInt8 && packed.dim() == 3,
              "k31_mxfp4_dequant: packed must be CUDA uint8 [E, R, C/2]");
  TORCH_CHECK(scale.device() == packed.device() && scale.scalar_type() == torch::kUInt8 &&
                  scale.dim() == 3,
              "k31_mxfp4_dequant: scale must be uint8 [E, R, C/32] on the same device");
  TORCH_CHECK(index.device() == packed.device() && index.scalar_type() == torch::kInt64 &&
                  index.dim() == 1,
              "k31_mxfp4_dequant: index must be int64 [G] on the same device");
  const int64_t rows = packed.size(1), blocks = scale.size(2), groups = index.size(0);
  TORCH_CHECK(scale.size(0) == packed.size(0) && scale.size(1) == rows &&
                  packed.size(2) == blocks * (kBlock / 2),
              "k31_mxfp4_dequant: packed and scale shapes do not match");
  if (packed.size(2) > 1 && packed.stride(2) != 1) packed = packed.contiguous();
  if (blocks > 1 && scale.stride(2) != 1) scale = scale.contiguous();
  index = index.contiguous();
  auto out = torch::empty({groups, rows, blocks * kBlock}, packed.options().dtype(torch::kBFloat16));
  const int64_t total = groups * rows * blocks;
  if (total == 0) return out;
  TORCH_CHECK(packed.size(0) > 0, "k31_mxfp4_dequant: no experts to index");
  const int64_t ctas = (total + kThreads - 1) / kThreads;
  TORCH_CHECK(ctas <= INT32_MAX, "k31_mxfp4_dequant: launch grid is too large");
  k31_mxfp4_dequant_kernel<<<static_cast<unsigned int>(ctas), kThreads, 0,
                             at::cuda::getCurrentCUDAStream()>>>(
      packed.data_ptr<uint8_t>(), scale.data_ptr<uint8_t>(), index.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), total,
      static_cast<int>(rows), static_cast<int>(blocks), packed.stride(0), packed.stride(1),
      scale.stride(0), scale.stride(1));
  return out;
}
