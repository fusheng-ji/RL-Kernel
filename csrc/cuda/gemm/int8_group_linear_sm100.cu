// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Grouped INT8 linear for B200 (sm_100a). Byte-equal to the PyTorch golden
// rl_engine.kernels.ops.pytorch.quant.int8_group_linear, which states the rule.
//
// int8_group_quantize       BF16 [M, K] -> q INT8, base INT32 [M], shift UINT8 [M, K / 256]
// int8_group_quantize_grad  the same on FP32(dy * scale)
// int8_group_gemm           BF16(FP32(FP32(FP32(sum (q << shift) * qw) * scale) * 2^base + bias))
//
// The GEMM multiplies with tcgen05 INT8 instructions, one 256-channel group at a
// time, and applies the shift, the scales and the BF16 rounding while reading
// tensor memory. Sums are INT32 and cannot overflow (the golden's shift cap), so
// tiling and grid size do not affect a bit.
//
// Compiled only with KERNEL_ALIGN_INT8_SM100=1. The two-CTA load / multiply /
// epilogue pipeline is modelled on DeepGEMM's sm100 kernel (MIT).

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>
#include <vector>

#include "sm100_primitives.cuh"

namespace {

using namespace rlk_sm100;

constexpr int kGroup = 256;
constexpr int kMaxGroups = 112;
constexpr int kMaxShift = 15;
constexpr int kZeroExponent = -200;        // group maximum below the smallest normal FP32
constexpr int kNonfiniteExponent = 1000;   // the group holds a NaN or an infinity
constexpr int kNonfiniteBase = 128;        // 2^128 has the FP32 bits of +inf

// ---- Quantization ----------------------------------------------------------

// Smallest e with 127 * 2^e >= the value whose FP32 bits (sign cleared) are given.
__device__ __forceinline__ int group_exponent(uint32_t bits) {
  if (bits >= 0x7F800000u) return kNonfiniteExponent;
  if (bits < 0x800000u) return kZeroExponent;
  return static_cast<int>(bits >> 23) - 133 + ((bits & 0x7FFFFFu) > 0x7E0000u);
}

__device__ __forceinline__ uint32_t round_to_int8_bits(float v, float inv_scale) {
  // v * 2^-e + 1.5 * 2^23: one rounding, half to even; the low byte is the integer.
  return __float_as_uint(__fmaf_rn(v, inv_scale, 12582912.0f));
}

__device__ __forceinline__ uint32_t pack4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}

// Eight FP32 values per lane: BF16 widened exactly, times the output scale for
// gradients. The maximum of an activation group is taken on the BF16 bits.
template <bool kGrad>
struct Source {
  const float4* scale;

  __device__ __forceinline__ void values(const uint4& v, int offset, float (&g)[8]) const {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      g[2 * j] = __uint_as_float(w[j] << 16);
      g[2 * j + 1] = __uint_as_float(w[j] & 0xFFFF0000u);
    }
    if constexpr (kGrad) {
      const float4 a = __ldg(scale + offset * 2), b = __ldg(scale + offset * 2 + 1);
      const float s[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) g[j] = __fmul_rn(g[j], s[j]);
    }
  }

  __device__ __forceinline__ uint32_t max_bits(const uint4& v, int offset) const {
    if constexpr (kGrad) {
      float g[8];
      values(v, offset, g);
      uint32_t m = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) m = max(m, __float_as_uint(g[j]) & 0x7FFFFFFFu);
      return m;
    } else {
      uint32_t a = v.x & 0x7FFF7FFF, b = v.y & 0x7FFF7FFF, c = v.z & 0x7FFF7FFF,
               d = v.w & 0x7FFF7FFF;
      asm("max.u16x2 %0, %0, %1;" : "+r"(a) : "r"(b));
      asm("max.u16x2 %0, %0, %1;" : "+r"(c) : "r"(d));
      asm("max.u16x2 %0, %0, %1;" : "+r"(a) : "r"(c));
      return max(a & 0xFFFFu, a >> 16) << 16;
    }
  }
};

// One warp per row, 8 values per lane and group, kUnroll groups in flight. Pass
// one finds the group exponents, pass two rounds. Short rows stay in registers
// between the passes, long rows are read again.
template <bool kGrad, int kUnroll>
__global__ void int8_group_quantize_kernel(const uint4* __restrict__ x, Source<kGrad> source,
                                           uint2* __restrict__ q, int* __restrict__ base,
                                           uint8_t* __restrict__ shift, int rows, int groups,
                                           int cap) {
  extern __shared__ int16_t exponent_smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  int16_t* exponent = exponent_smem + warp * kMaxGroups;
  const bool keep = groups <= kUnroll;

  for (int64_t row = static_cast<int64_t>(blockIdx.x) * warps + warp; row < rows;
       row += static_cast<int64_t>(gridDim.x) * warps) {
    const uint4* px = x + row * groups * 32;
    int row_exponent = kZeroExponent;
    uint4 v[kUnroll];
#pragma unroll 1
    for (int first = 0; first < groups; first += kUnroll) {
      uint32_t bits[kUnroll];
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        v[u] = make_uint4(0, 0, 0, 0);
        if (first + u < groups) v[u] = __ldg(px + (first + u) * 32 + lane);
      }
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        bits[u] = first + u < groups ? source.max_bits(v[u], (first + u) * 32 + lane) : 0u;
      }
#pragma unroll
      for (int step = 16; step; step >>= 1) {
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
          bits[u] = max(bits[u], __shfl_xor_sync(~0u, bits[u], step));
        }
      }
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int e = group_exponent(bits[u]);
        if (lane == 0 && first + u < groups) exponent[first + u] = e;
        row_exponent = max(row_exponent, e);
      }
    }
    __syncwarp();

    const bool finite = row_exponent < kNonfiniteExponent;
    const int row_base = finite ? min(max(row_exponent - cap, -126), 120) : kNonfiniteBase;
    if (lane == 0) base[row] = row_base;
#pragma unroll 1
    for (int first = 0; first < groups; first += kUnroll) {
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        if (!keep && first + u < groups) v[u] = __ldg(px + (first + u) * 32 + lane);
      }
#pragma unroll
      for (int u = 0; u < kUnroll; ++u) {
        const int c = first + u;
        if (c >= groups) continue;
        const int s = min(max(exponent[c] - row_base, 0), kMaxShift);
        if (lane == 0) shift[row * groups + c] = s;
        const float inv_scale = __uint_as_float(static_cast<uint32_t>(127 - row_base - s) << 23);
        float g[8];
        source.values(v[u], c * 32 + lane, g);
        uint32_t r[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) r[j] = round_to_int8_bits(g[j], inv_scale);
        q[(row * groups + c) * 32 + lane] =
            make_uint2(pack4(r[0], r[1], r[2], r[3]), pack4(r[4], r[5], r[6], r[7]));
      }
    }
    __syncwarp();
  }
}

// ---- GEMM ------------------------------------------------------------------

// Two CTAs form one 256 x 256 (rows x columns) output block: CTA `rank` holds rows
// [128 rank, 128 rank + 128). Tiles are 128 x 128 bytes; a group is two K tiles.
constexpr int kTile = 128;
constexpr int kStages = 4;   // operand tiles in flight
constexpr int kColumnsPerLoad = 16;
constexpr int kLoadWarp = 0, kMmaWarp = 1, kEpilogueWarp = 2, kEpilogueWarps = 8, kScaleWarp = 10;
constexpr int kGemmThreads = 11 * 32;

struct BlockScales {
  float scale[2 * kTile], bias[2 * kTile];
  float row_scale[kTile];              // 2^base
  uint8_t shift[kTile][kMaxGroups];
};

struct GemmSmem {
  int8_t a[kStages][kTile * kTile];
  int8_t b[kStages][kTile * kTile];
  uint8_t out[2][2][kTile * kTile];    // [column half][64-column box]: 128 rows x 64 BF16
  BlockScales scales[2];
  Barrier full[kStages], empty[kStages];             // operand tiles
  Barrier sum_full[2], sum_empty[2];                 // INT32 blocks in tensor memory
  Barrier scales_full[2], scales_empty[2];
  uint32_t tmem;
};

// Output blocks dealt round-robin to the clusters. If the last round would leave
// at least half of the clusters idle, its blocks are cut into two 128-column halves.
struct BlockIterator {
  int column_blocks, clusters, cluster, whole, rest, index;
  int row = 0, column = 0, columns = 0;
  bool split;

  __device__ BlockIterator(int M, int N, int clusters_, int cluster_)
      : column_blocks((N + 255) / 256), clusters(clusters_), cluster(cluster_), index(cluster_) {
    const int total = (M + 255) / 256 * column_blocks;
    rest = total % clusters;
    split = rest > 0 && rest * 2 <= clusters;
    whole = split ? total - rest : total;
  }
  __device__ bool next() {
    if (index < whole) {
      row = index / column_blocks * 256;
      column = index % column_blocks * 256;
      columns = 256;
      index += clusters;
      return true;
    }
    if (!split || cluster >= rest * 2) return false;
    const int block = whole + cluster / 2;
    row = block / column_blocks * 256;
    column = block % column_blocks * 256 + cluster % 2 * 128;
    columns = 128;
    split = false;
    return true;
  }
};

// Ring position with the parity bit the mbarriers expect.
struct Stage {
  int slot = 0, phase = 0;
  __device__ __forceinline__ void advance() {
    slot = slot == kStages - 1 ? 0 : slot + 1;
    phase ^= slot == 0;
  }
};

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  const nv_bfloat162 r = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void load_tiles(GemmSmem& s, BlockIterator block, int groups, int rank,
                                           const CUtensorMap& map_a, const CUtensorMap& map_b) {
  Stage st;
  while (block.next()) {
    for (int k = 0; k < 2 * groups; ++k, st.advance()) {
      s.empty[st.slot].wait(st.phase ^ 1);
      tma_load_2d_2cta(&map_a, &s.full[st.slot], s.a[st.slot], k * kTile, block.row + rank * kTile);
      const int half = block.columns / 2;
      for (int n = 0; n < half; n += 64) {
        tma_load_2d_2cta(&map_b, &s.full[st.slot], s.b[st.slot] + n * kTile, k * kTile,
                         block.column + rank * half + n);
      }
      if (rank == 0) {
        s.full[st.slot].arrive_expect_tx((kTile + half) * kTile * 2);
      } else {
        s.full[st.slot].arrive_remote(0);
      }
    }
  }
}

// Every group starts a fresh INT32 block; two blocks alternate in tensor memory.
__device__ __forceinline__ void multiply(GemmSmem& s, BlockIterator block, int groups) {
  const TileDescriptor a(s.a[0]), b(s.b[0]);
  Stage st;
  int it = 0;
  while (block.next()) {
    const uint32_t descriptor = int8_mma_descriptor_2cta(block.columns);
    for (int c = 0; c < groups; ++c, ++it) {
      s.sum_empty[it & 1].wait((it >> 1 & 1) ^ 1);
#pragma unroll
      for (int tile = 0; tile < 2; ++tile, st.advance()) {
        s.full[st.slot].wait(st.phase);
        tcgen05_after_thread_sync();
        if (elect_one()) {
#pragma unroll
          for (int k = 0; k < kTile / 32; ++k) {  // 32 channels per instruction
            const uint32_t offset = st.slot * kTile * kTile + k * 32;
            int8_mma_2cta(a.at(offset), b.at(offset), (it & 1) * 256, tile + k > 0, descriptor);
          }
        }
        __syncwarp();
        s.empty[st.slot].arrive_after_mma_2cta();
        if (tile == 1) s.sum_full[it & 1].arrive_after_mma_2cta();
        __syncwarp();
      }
    }
  }
  // Both CTAs signal these barriers: stay until the last blocks have been read.
  if (it > 0) s.sum_empty[(it - 1) & 1].wait((it - 1) >> 1 & 1);
  if (it > 1) s.sum_empty[it & 1].wait((it - 2) >> 1 & 1);
}

// Fetches scales, bias, 2^base and shifts one block ahead of the epilogue.
__device__ __forceinline__ void load_scales(GemmSmem& s, BlockIterator block, int groups, int rank,
                                            int lane, const int* base, const uint8_t* shift,
                                            const float* scale, const float* bias, int M) {
  for (int j = 0; block.next(); ++j) {
    BlockScales& d = s.scales[j & 1];
    s.scales_empty[j & 1].wait((j >> 1 & 1) ^ 1);
    const float4* ps = reinterpret_cast<const float4*>(scale + block.column);
    const float4* pb = reinterpret_cast<const float4*>(bias + block.column);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int from = block.columns == 256 ? i * 32 + lane : lane;
      reinterpret_cast<float4*>(d.scale)[i * 32 + lane] = __ldg(ps + from);
      reinterpret_cast<float4*>(d.bias)[i * 32 + lane] = __ldg(pb + from);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = i * 32 + lane, m = min(block.row + rank * kTile + row, M - 1);
      const uint8_t* from = shift + static_cast<int64_t>(m) * groups;
      d.row_scale[row] = __int_as_float((__ldg(base + m) + 127) << 23);
#pragma unroll 4
      for (int c = 0; c < groups; ++c) d.shift[row][c] = __ldg(from + c);
    }
    s.scales_full[j & 1].arrive();
  }
}

// One thread owns one row and kColumns columns: shift, accumulate, scale, round.
template <int kColumns>
__device__ __forceinline__ void epilogue_block(GemmSmem& s, const BlockIterator& block, int groups,
                                               int rank, int half, int row, bool issuer, int j,
                                               int& it, const CUtensorMap& map_out, int M, int N) {
  constexpr int kLoads = kColumns / kColumnsPerLoad;
  const BlockScales& d = s.scales[j & 1];
  s.scales_full[j & 1].wait(j >> 1 & 1);
  int sum[kColumns];
#pragma unroll
  for (int n = 0; n < kColumns; ++n) sum[n] = 0;
#pragma unroll 1
  for (int c = 0; c < groups; ++c, ++it) {
    const int factor = 1 << d.shift[row][c];
    const uint32_t tmem = (it & 1) * 256 + half * kColumns;
    uint32_t v[2][kColumnsPerLoad];
    s.sum_full[it & 1].wait(it >> 1 & 1);
    tcgen05_after_thread_sync();
    tmem_load_x16(tmem, v[0]);
    tmem_load_wait();
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {  // the next load is in flight while this one is added
      if (i + 1 < kLoads) tmem_load_x16(tmem + (i + 1) * kColumnsPerLoad, v[(i + 1) & 1]);
#pragma unroll
      for (int l = 0; l < kColumnsPerLoad; ++l) {
        sum[i * kColumnsPerLoad + l] += static_cast<int>(v[i & 1][l]) * factor;
      }
      if (i + 1 < kLoads) tmem_load_wait();
      if (i + 2 == kLoads) {  // all loads are done
        tcgen05_before_thread_sync();
        s.sum_empty[it & 1].arrive_remote(0);
      }
    }
  }

  const float2 row_scale = make_float2(d.row_scale[row], d.row_scale[row]);
  if (issuer) tma_store_wait();  // the previous block has left shared memory
  named_barrier_sync<128>(1 + half);  // barrier 0 belongs to __syncthreads
  const float4* ps = reinterpret_cast<const float4*>(d.scale + half * kColumns);
  const float4* pb = reinterpret_cast<const float4*>(d.bias + half * kColumns);
#pragma unroll
  for (int g = 0; g < kColumns / 8; ++g) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float4 sw = ps[g * 2 + i], b = pb[g * 2 + i];
      const int* y = sum + g * 8 + i * 4;
      // Scaling by 2^base is exact, so the FMA rounds once, with the bias.
      auto convert = [&](int y0, int y1, float s0, float s1, float b0, float b1) {
        const float2 scaled = __fmul2_rn(
            make_float2(static_cast<float>(y0), static_cast<float>(y1)), make_float2(s0, s1));
        const float2 f = __ffma2_rn(scaled, row_scale, make_float2(b0, b1));
        return pack_bf16(f.x, f.y);
      };
      w[i * 2] = convert(y[0], y[1], sw.x, sw.y, b.x, b.y);
      w[i * 2 + 1] = convert(y[2], y[3], sw.z, sw.w, b.z, b.w);
    }
    // 128-byte swizzle: 16-byte chunk index XOR row.
    uint8_t* line = s.out[half][g / 8] + row * 128;
    store_shared(line + (((g % 8) ^ (row & 7)) << 4), w[0], w[1], w[2], w[3]);
  }
  s.scales_empty[j & 1].arrive();
  tma_store_fence();
  named_barrier_sync<128>(1 + half);
  if (issuer && elect_one()) {
    const int m0 = block.row + rank * kTile, n0 = block.column + half * kColumns;
    for (int n = 0; n < kColumns; n += 64) {
      if (n0 + n < N && m0 < M) tma_store_2d(&map_out, s.out[half][n / 64], n0 + n, m0);
    }
    tma_store_commit();
  }
  __syncwarp();
}

__global__ void __launch_bounds__(kGemmThreads, 1) __cluster_dims__(2, 1, 1)
    int8_group_gemm_kernel(const __grid_constant__ CUtensorMap map_a,
                           const __grid_constant__ CUtensorMap map_b,
                           const __grid_constant__ CUtensorMap map_out, const int* base,
                           const uint8_t* shift, const float* scale, const float* bias, int M,
                           int N, int groups) {
  extern __shared__ __align__(1024) uint8_t smem[];
  GemmSmem& s = *reinterpret_cast<GemmSmem*>(smem);
  // The shuffle tells the compiler that the warp index is uniform within a warp;
  // without it the tensor-memory addresses take slower, per-thread code.
  const int warp = __shfl_sync(~0u, threadIdx.x >> 5, 0), lane = lane_id();
  const int rank = cluster_rank();
  cluster_sync();
  if (warp == 1 && elect_one()) {
#pragma unroll
    for (int i = 0; i < kStages; ++i) {
      s.full[i].init(2);
      s.empty[i].init(1);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      s.sum_full[i].init(1);
      s.sum_empty[i].init(2 * kEpilogueWarps * 32);
      s.scales_full[i].init(32);
      s.scales_empty[i].init(kEpilogueWarps * 32);
    }
    fence_barrier_init();
  } else if (warp == 0) {
    tmem_alloc_all_2cta(&s.tmem);
  }
  cluster_sync();

  BlockIterator block(M, N, gridDim.x / 2, blockIdx.x / 2);
  if (warp == kLoadWarp) {
    if (elect_one()) load_tiles(s, block, groups, rank, map_a, map_b);
  } else if (warp == kMmaWarp) {
    if (rank == 0) multiply(s, block, groups);
  } else if (warp == kScaleWarp) {
    load_scales(s, block, groups, rank, lane, base, shift, scale, bias, M);
  } else {
    // Four warps cover 128 rows; the two sets of four take one column half each.
    // Tensor memory fixes the rows a warp can read: 32 * (warp % 4) onwards.
    const int epilogue = warp - kEpilogueWarp, half = epilogue / 4;
    const int row = warp % 4 * 32 + lane;
    const bool issuer = epilogue % 4 == 0;
    int it = 0;
    for (int j = 0; block.next(); ++j) {
      if (block.columns == 256) {
        epilogue_block<128>(s, block, groups, rank, half, row, issuer, j, it, map_out, M, N);
      } else {
        epilogue_block<64>(s, block, groups, rank, half, row, issuer, j, it, map_out, M, N);
      }
    }
    if (issuer) tma_store_wait();
  }
  cluster_sync();
  if (warp == 0) tmem_free_all_2cta();
}

// ---- Host side -------------------------------------------------------------

CUtensorMap make_map(const void* data, CUtensorMapDataType type, int bytes, uint64_t width,
                     uint64_t height, uint32_t box_width, uint32_t box_height) {
  CUtensorMap map;
  const cuuint64_t size[2] = {width, height}, stride[1] = {width * bytes};
  const cuuint32_t box[2] = {box_width, box_height}, element_stride[2] = {1, 1};
  const CUresult result = cuTensorMapEncodeTiled(
      &map, type, 2, const_cast<void*>(data), size, stride, box, element_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(result == CUDA_SUCCESS, "int8_group_gemm: cuTensorMapEncodeTiled failed, error ",
              static_cast<int>(result));
  return map;
}

void check_tensor(const torch::Tensor& t, const char* name, at::ScalarType dtype,
                  at::IntArrayRef shape, c10::Device device) {
  TORCH_CHECK(t.is_cuda() && t.device() == device, "int8_group_linear: ", name,
              " must be on ", device);
  TORCH_CHECK(t.scalar_type() == dtype, "int8_group_linear: ", name, " must be ", dtype);
  TORCH_CHECK(t.sizes() == shape, "int8_group_linear: ", name, " must have shape ", shape,
              ", got ", t.sizes());
  TORCH_CHECK(t.is_contiguous(), "int8_group_linear: ", name, " must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "int8_group_linear: ", name,
              " must be 16-byte aligned");
}

int64_t padded_columns(int64_t n) { return (n + 255) / 256 * 256; }

int check_channels(int64_t channels) {
  TORCH_CHECK(channels > 0 && channels % kGroup == 0 && channels <= kGroup * kMaxGroups,
              "int8_group_linear: the summed dimension must be a multiple of ", kGroup, " up to ",
              kGroup * kMaxGroups, ", got ", channels);
  return static_cast<int>(channels / kGroup);
}

int multiprocessors() {
  int device = 0, count = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
  return count / 2 * 2;
}

template <bool kGrad>
std::vector<torch::Tensor> quantize(const torch::Tensor& x, const float* scale, int64_t cap) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2, "int8_group_linear: the input must be a 2-D CUDA tensor");
  check_tensor(x, "the input", torch::kBFloat16, x.sizes(), x.device());
  const int groups = check_channels(x.size(1));
  TORCH_CHECK(cap >= 0 && cap <= kMaxShift, "int8_group_linear: cap must be in [0, 15]");
  TORCH_CHECK(x.size(0) <= INT32_MAX / 2, "int8_group_linear: too many rows");
  const c10::cuda::CUDAGuard guard(x.device());
  auto q = torch::empty(x.sizes(), x.options().dtype(torch::kInt8));
  auto base = torch::empty({x.size(0)}, x.options().dtype(torch::kInt32));
  auto shift = torch::empty({x.size(0), groups}, x.options().dtype(torch::kUInt8));
  if (x.size(0) == 0) return {q, base, shift};

  // Measured on B200: rows up to 1536 channels fit in registers, longer ones are
  // read twice and prefer fewer blocks with more loads in flight.
  constexpr int kWarps = 8;
  const bool short_row = groups <= 6;
  const int blocks = multiprocessors() * (short_row ? 4 : 3);
  auto kernel = short_row ? int8_group_quantize_kernel<kGrad, 6> : int8_group_quantize_kernel<kGrad, 8>;
  const Source<kGrad> source{reinterpret_cast<const float4*>(scale)};
  auto stream = at::cuda::getCurrentCUDAStream();
  kernel<<<blocks, kWarps * 32, kWarps * kMaxGroups * sizeof(int16_t), stream>>>(
      reinterpret_cast<const uint4*>(x.data_ptr()), source, reinterpret_cast<uint2*>(q.data_ptr()),
      base.data_ptr<int>(), shift.data_ptr<uint8_t>(), static_cast<int>(x.size(0)), groups,
      static_cast<int>(cap));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, base, shift};
}

}  // namespace

std::vector<torch::Tensor> int8_group_quantize(torch::Tensor x, int64_t cap) {
  return quantize<false>(x, nullptr, cap);
}

std::vector<torch::Tensor> int8_group_quantize_grad(torch::Tensor dy, torch::Tensor scale,
                                                    int64_t cap) {
  TORCH_CHECK(dy.dim() == 2, "int8_group_linear: dy must be 2-D");
  check_tensor(scale, "scale", torch::kFloat, {padded_columns(dy.size(1))}, dy.device());
  return quantize<true>(dy, scale.data_ptr<float>(), cap);
}

torch::Tensor int8_group_gemm(torch::Tensor q, torch::Tensor base, torch::Tensor shift,
                              torch::Tensor qw, torch::Tensor scale, torch::Tensor bias) {
  TORCH_CHECK(q.dim() == 2 && qw.dim() == 2, "int8_group_linear: q and qw must be 2-D");
  const int64_t M = q.size(0), K = q.size(1), N = qw.size(0);
  const int groups = check_channels(K);
  TORCH_CHECK(N > 0 && N % 8 == 0, "int8_group_linear: out_features must be a multiple of 8, got ",
              N);
  TORCH_CHECK((M + 255) / 256 * ((N + 255) / 256) <= INT32_MAX / 2 && M <= INT32_MAX / 2,
              "int8_group_linear: output too large");
  const auto device = q.device();
  check_tensor(q, "q", torch::kInt8, {M, K}, device);
  check_tensor(qw, "qw", torch::kInt8, {N, K}, device);
  check_tensor(base, "base", torch::kInt32, {M}, device);
  check_tensor(shift, "shift", torch::kUInt8, {M, groups}, device);
  check_tensor(scale, "scale", torch::kFloat, {padded_columns(N)}, device);
  check_tensor(bias, "bias", torch::kFloat, {padded_columns(N)}, device);
  const c10::cuda::CUDAGuard guard(device);
  auto out = torch::empty({M, N}, q.options().dtype(torch::kBFloat16));
  if (M == 0) return out;

  const CUtensorMap map_a =
      make_map(q.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, M, kTile, kTile);
  const CUtensorMap map_b =
      make_map(qw.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, N, kTile, 64);
  const CUtensorMap map_out =
      make_map(out.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, M, 64, kTile);
  C10_CUDA_CHECK(cudaFuncSetAttribute(int8_group_gemm_kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      sizeof(GemmSmem)));
  auto stream = at::cuda::getCurrentCUDAStream();
  int8_group_gemm_kernel<<<multiprocessors(), kGemmThreads, sizeof(GemmSmem), stream>>>(
      map_a, map_b, map_out, base.data_ptr<int>(), shift.data_ptr<uint8_t>(),
      scale.data_ptr<float>(), bias.data_ptr<float>(), static_cast<int>(M), static_cast<int>(N),
      groups);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
