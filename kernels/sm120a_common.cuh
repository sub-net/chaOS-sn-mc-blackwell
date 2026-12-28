#pragma once
// Shared clean-room Blackwell (sm_120a) inline PTX & sampling primitives
// used by `qwen4_sm120a.cu`, `nemochonk_sm120a.cu`, and `glimmer_sm120a.cu`.
//
// All helpers here are strictly PTX-identical across the model kernels so
// extracting them preserves bit-identical SASS, register counts, and
// `tools/check_pdl_order.py` / `tools/check_uniform.py` proofs.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Programmatic Dependent Launch (PDL) barriers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void sm120_pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void sm120_pdl_trigger() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ---------------------------------------------------------------------------
// Coherent L1-data loads (no `.CONSTANT` RO cache) for mutable GPU scratch
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t sm120_ld_u32_coh(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float sm120_ld_f32_coh(const void* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint64_t sm120_ld_u64_coh(const void* p) {
    uint64_t v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

// ---------------------------------------------------------------------------
// L2 streaming eviction policy & weight loads
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t sm120_l2_evict_first_policy() {
    unsigned long long p = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return static_cast<uint64_t>(p);
}

__device__ __forceinline__ uint4 sm120_ld_v4_evict(const void* p, uint64_t pol) {
    uint4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint4 sm120_ld_v4_evict128(const void* p, uint64_t pol) {
    uint4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint2 sm120_ld_v2_evict(const void* p, uint64_t pol) {
    uint2 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(r.x), "=r"(r.y)
        : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t sm120_ld_u32_evict(const void* p, uint64_t pol) {
    uint32_t r;
    asm volatile(
        "ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(r)
        : "l"(p), "l"(pol));
    return r;
}

// ---------------------------------------------------------------------------
// Shared-memory addressing, ldmatrix, and cp.async
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t sm120_smem_u32addr(const void* ptr) {
    uint32_t addr;
    asm("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
        : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ void sm120_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
}

__device__ __forceinline__ void sm120_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void sm120_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void sm120_cp_async_ca_16(
    uint32_t smem_addr, const void* gmem_ptr, bool pred
) {
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile(
        "cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void sm120_cp_async_cg_16(
    uint32_t smem_addr, const void* gmem_ptr, bool pred
) {
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void sm120_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void sm120_cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// ---------------------------------------------------------------------------
// Warp / sub-warp reductions & scalar activations
// ---------------------------------------------------------------------------

__device__ __forceinline__ float sm120_warp_sum_xor(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, d);
    }
    return x;
}

__device__ __forceinline__ float sm120_warp_max_xor(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
    }
    return x;
}

__device__ __forceinline__ float sm120_block16_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float sm120_sigmoid_fast(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// ---------------------------------------------------------------------------
// BF16 / FP8 E4M3 / NVFP4 E2M1 / UE8M0 conversions
// ---------------------------------------------------------------------------

__device__ __forceinline__ float sm120_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t sm120_f32_to_bf16_rn(float f) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ void sm120_e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(w));
}

__device__ __forceinline__ uint8_t sm120_f32x2_to_e2m1x2(float lo, float hi) {
    uint32_t out;
    asm("{ .reg .b8 r; cvt.rn.satfinite.e2m1x2.f32 r, %2, %1; cvt.u32.u8 %0, r; }"
        : "=r"(out)
        : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(out);
}

__device__ __forceinline__ uint8_t sm120_f32_to_ue4m3(float v) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
    uint32_t u = static_cast<uint32_t>(r & 0x7Fu);
    return (u == 0x7Fu) ? static_cast<uint8_t>(0x7Eu) : static_cast<uint8_t>(u);
}

__device__ __forceinline__ uint32_t sm120_clean_ue4m3(uint32_t v) {
    v &= 0x7F7F7F7Fu;
    return v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
}

__device__ __forceinline__ __half2 sm120_ue4m3x2_h2(uint16_t u8_pair) {
    uint32_t h2_bits;
    asm("{ .reg .b16 b; mov.b16 b, %1; cvt.rn.f16x2.e4m3x2 %0, b; }"
        : "=r"(h2_bits) : "h"(u8_pair));
    return *reinterpret_cast<const __half2*>(&h2_bits);
}

__device__ __forceinline__ float4 sm120_e4m3x4_f32(uint32_t packed) {
    uint32_t lo, hi;
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2;\n"
        " cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi)
        : "r"(packed));
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&lo));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint32_t sm120_f32x4_to_e4m3x4(float4 v) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(v.x), "f"(v.y));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(v.z), "f"(v.w));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void sm120_ue8m0_from_amax(
    float amax, float inv_max_code, uint8_t& ue8m0_out, float& inv_sc_out
) {
    const float raw = amax * inv_max_code;
    if (!(raw > 0.0f)) {
        ue8m0_out = 0x7Fu;
        inv_sc_out = 0.0f;
        return;
    }
    uint32_t bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
    uint32_t e = bits >> 23;
    if (e < 1u) e = 1u;
    if (e > 254u) e = 254u;
    ue8m0_out = static_cast<uint8_t>(e);
    inv_sc_out = (e < 254u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
}

// ---------------------------------------------------------------------------
// Native sm_120a Tensor Core MMA instructions
// ---------------------------------------------------------------------------

__device__ __forceinline__ void sm120_mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    constexpr uint16_t kId = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId),
          "r"(sfb), "h"(kId), "h"(kId));
}

template <uint16_t BID>
__device__ __forceinline__ void sm120_mma_m16n8k32_mxf8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    constexpr uint16_t kTid = 0u;
    constexpr uint16_t kBid = BID;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid),
          "r"(sfb), "h"(kBid), "h"(kTid));
}

__device__ __forceinline__ void sm120_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void sm120_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---------------------------------------------------------------------------
// Shared Ring-0 sampling / penalty / Q2 quant helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void sm120_load_samp_cfg(
    const uint32_t* cfg,
    float& top_p,
    float& min_p,
    uint32_t& top_k,
    float& pres_pen,
    float& freq_pen,
    const uint8_t*& pen_ptr
) {
    if (cfg == nullptr) {
        top_p = 1.0f;
        min_p = 0.0f;
        top_k = 0u;
        pres_pen = 0.0f;
        freq_pen = 0.0f;
        pen_ptr = nullptr;
        return;
    }
    top_p = sm120_ld_f32_coh(reinterpret_cast<const float*>(cfg + 0));
    min_p = sm120_ld_f32_coh(reinterpret_cast<const float*>(cfg + 1));
    top_k = sm120_ld_u32_coh(cfg + 2);
    pres_pen = sm120_ld_f32_coh(reinterpret_cast<const float*>(cfg + 3));
    freq_pen = sm120_ld_f32_coh(reinterpret_cast<const float*>(cfg + 4));
    const uint64_t pva = sm120_ld_u64_coh(reinterpret_cast<const uint64_t*>(cfg + 6));
    pen_ptr = reinterpret_cast<const uint8_t*>(pva);
}

__device__ __forceinline__ float sm120_apply_penalty(
    float logit,
    uint32_t row,
    const uint8_t* pen_ptr,
    float pres_pen,
    float freq_pen
) {
    if (pen_ptr != nullptr) {
        const uint32_t c = static_cast<uint32_t>(__ldg(pen_ptr + row));
        if (c > 0u) {
            logit -= pres_pen + freq_pen * static_cast<float>(c);
        }
    }
    return logit;
}

__device__ __forceinline__ int sm120_q2_level(float w, float sh) {
    return (w >= -sh) + (w >= 0.0f) + (w >= sh);
}
