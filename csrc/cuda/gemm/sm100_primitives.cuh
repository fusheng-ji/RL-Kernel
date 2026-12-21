// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 RL-Kernel Contributors
//
// Minimal sm_100a building blocks: cluster barriers, TMA copies, tensor memory
// and the INT8 tcgen05 multiply. Only valid when compiled for sm_100a.
//
// The instruction sequences and descriptor bit layouts follow CUTLASS
// (Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES, BSD-3-Clause) and
// DeepGEMM (Copyright (c) 2025 DeepSeek, MIT).

#pragma once

#include <cstdint>

namespace rlk_sm100 {

#define RLK_SM100_FN __device__ __forceinline__

RLK_SM100_FN uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

RLK_SM100_FN uint32_t lane_id() {
  uint32_t lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  return lane;
}

RLK_SM100_FN uint32_t cluster_rank() {
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  return rank;
}

RLK_SM100_FN void cluster_sync() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::);
}

// True on exactly one lane of a fully active warp.
RLK_SM100_FN bool elect_one() {
  uint32_t lane = 0, elected = 0;
  asm volatile(
      "{\n"
      ".reg .b32 rx;\n"
      ".reg .pred px;\n"
      "elect.sync rx|px, %2;\n"
      "@px mov.s32 %1, 1;\n"
      "mov.s32 %0, rx;\n"
      "}"
      : "+r"(lane), "+r"(elected)
      : "r"(0xFFFFFFFF));
  return elected != 0;
}

template <int kThreads>
RLK_SM100_FN void named_barrier_sync(uint32_t id) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(kThreads));
}

// Phase-counted mbarrier in shared memory.
struct Barrier {
  uint64_t state;

  RLK_SM100_FN void init(uint32_t count) const {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(&state)), "r"(count));
  }
  RLK_SM100_FN void wait(uint32_t phase) const {
    asm volatile(
        "{\n"
        ".reg .pred P;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1, %2;\n"
        "@!P bra LAB_WAIT;\n"
        "}" ::"r"(smem_addr(&state)),
        "r"(phase), "r"(10000000u));
  }
  RLK_SM100_FN void arrive() const {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(&state)));
  }
  // Arrive on the same barrier in another CTA of the cluster.
  RLK_SM100_FN void arrive_remote(uint32_t cta) const {
    asm volatile(
        "{\n"
        ".reg .b32 remote;\n"
        "mapa.shared::cluster.u32 remote, %0, %1;\n"
        "mbarrier.arrive.shared::cluster.b64 _, [remote];\n"
        "}" ::"r"(smem_addr(&state)),
        "r"(cta));
  }
  RLK_SM100_FN void arrive_expect_tx(uint32_t bytes) const {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(&state)),
                 "r"(bytes));
  }
  // Arrive on this barrier in both CTAs once the issued multiplies complete.
  RLK_SM100_FN void arrive_after_mma_2cta() const {
    if (elect_one()) {
      asm volatile(
          "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 "
          "[%0], %1;" ::"r"(smem_addr(&state)),
          "h"(static_cast<uint16_t>(3)));
    }
  }
};

RLK_SM100_FN void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::); }

// ---- TMA -------------------------------------------------------------------

// One box global -> this CTA's shared memory. Clearing the peer bit of the barrier
// address counts the bytes on the leader CTA (rank 0) of the two-CTA cluster.
constexpr uint32_t kPeerBitMask = 0xFEFFFFFF;
RLK_SM100_FN void tma_load_2d_2cta(const void* map, const Barrier* barrier, void* smem, int x,
                                   int y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%3, %4}], [%2];" ::"r"(smem_addr(smem)),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(smem_addr(&barrier->state) & kPeerBitMask),
      "r"(x), "r"(y)
      : "memory");
}
RLK_SM100_FN void tma_store_2d(const void* map, const void* smem, int x, int y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];" ::"l"(
          reinterpret_cast<uint64_t>(map)),
      "r"(smem_addr(smem)), "r"(x), "r"(y)
      : "memory");
}
RLK_SM100_FN void tma_store_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
RLK_SM100_FN void tma_store_commit() { asm volatile("cp.async.bulk.commit_group;" ::); }
// Wait until shared memory of every committed store has been read.
RLK_SM100_FN void tma_store_wait() {
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}

RLK_SM100_FN void store_shared(void* dst, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(__cvta_generic_to_shared(dst)),
               "r"(x), "r"(y), "r"(z), "r"(w));
}

// ---- Tensor memory ---------------------------------------------------------

constexpr int kTmemColumns = 512;

RLK_SM100_FN void tmem_alloc_all_2cta(uint32_t* smem_dst) {
  asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
                   smem_addr(smem_dst)),
               "r"(kTmemColumns));
}
// The whole tensor memory was allocated, so its base address is 0.
RLK_SM100_FN void tmem_free_all_2cta() {
  asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(0),
               "r"(kTmemColumns));
}
RLK_SM100_FN void tcgen05_before_thread_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" ::);
}
RLK_SM100_FN void tcgen05_after_thread_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" ::);
}

// 32 rows (one per lane) x 16 columns of 32-bit values; asynchronous.
RLK_SM100_FN void tmem_load_x16(uint32_t addr, uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]),
        "=r"(v[7]), "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]),
        "=r"(v[14]), "=r"(v[15])
      : "r"(addr));
}
RLK_SM100_FN void tmem_load_wait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::); }

// ---- INT8 multiply ---------------------------------------------------------

// Descriptor of a K-major 128-byte-swizzled operand tile, 128 bytes wide.
struct TileDescriptor {
  uint32_t lo, hi;
  RLK_SM100_FN explicit TileDescriptor(const void* smem)
      : lo(smem_addr(smem) >> 4 & 0x3FFF),  // bits 0-13: address / 16, CTA bits dropped
        hi((8 * 128) >> 4          // bits 32-45: stride between 8-row atoms / 16
           | 1u << 14              // bits 46-47: descriptor version
           | 2u << 29) {}          // bits 61-63: 128-byte swizzle
  RLK_SM100_FN uint64_t at(uint32_t byte_offset) const {
    return static_cast<uint64_t>(hi) << 32 | (lo + (byte_offset >> 4));
  }
};

// S8 x S8 -> S32, both operands K-major, 256 rows x `columns` over two CTAs.
RLK_SM100_FN uint32_t int8_mma_descriptor_2cta(uint32_t columns) {
  return 2u << 4                 // S32 result
         | 1u << 7               // signed A
         | 1u << 10              // signed B
         | (columns >> 3) << 17  // N / 8
         | (256u >> 4) << 24;    // M / 16
}

RLK_SM100_FN void int8_mma_2cta(uint64_t a, uint64_t b, uint32_t tmem, bool accumulate,
                                uint32_t descriptor) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %4, 0;\n"
      "tcgen05.mma.cta_group::2.kind::i8 [%0], %1, %2, %3, p;\n"
      "}" ::"r"(tmem),
      "l"(a), "l"(b), "r"(descriptor), "r"(static_cast<uint32_t>(accumulate)));
}

#undef RLK_SM100_FN

}  // namespace rlk_sm100
