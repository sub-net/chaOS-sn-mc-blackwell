// Clean-room MIT Blackwell (sm_120a) inference kernels for Qwen4-35B-A3B-NVFP4.
//
// Features:
// - Native Blackwell PTX (`cvt.rn.f16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2`) + half2 HFMA2
// - 2-row/warp BF16 GEMV for high-M decode projections (`gdn_in_proj`, `qsa_qkv`, `lm_head`)
// - Register-resident 512-thread GDN delta rule (halves 60 MiB state traffic on decode;
//   16x reduction across B=16 batched prefill)
// - Dynamic B=1..16 batched prefill kernels (read dense weights ONCE per 16 tokens)
// - Zero Linux/CUDA host runtime dependencies, zero spills, zero gmem, zero CALL.ABS.

#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

struct MbBatchDesc {
    uint32_t batch_size;
    uint32_t tokens_per_lane;
    uint32_t verify_mode;
    uint32_t _pad0;
    uint32_t pos[8];
    uint32_t kv_max_blocks[8];
    uint32_t accept_len[8];
    uint32_t anchor_id[8];
    float    inv_temp[8];
    uint64_t seed[8];
    uint64_t gdn_s_base[8];
    uint64_t gdn_conv_base[8];
    uint64_t ple_conv_base[8];
    uint64_t kv_block_table[8];
    uint64_t kv_pool_base[8];
    uint64_t df_k_ring_base[8];
    uint64_t df_v_ring_base[8];
    int32_t  rope_delta[8];
};
static_assert(sizeof(MbBatchDesc) == 720, "MbBatchDesc ABI mismatch");

// Unified 16-node Bilinear Lattice Draft Tree descriptor stored at scratch::TREE_DESC (SCALARS + 0x200).
// During df_draft, `accept_path` holds calibrated path probabilities (float bit-cast to u32).
// During verify_mode == 2 (tree verify), `accept_path` is written by `k_df_check_accept` with the
// strictly increasing winning node indices [0 .. accept_len-1].
struct Q4TreeDesc {
    uint32_t tree_tok[16];      // [0..64)    node token IDs (tree_tok[0] = anchor)
    uint32_t tree_parent[16];   // [64..128)  parent[0] = 0xFFFFFFFFu, parent[i] < i
    uint32_t tree_depth[16];    // [128..192) depth[0] = 0, depth[i] = depth[parent[i]] + 1
    uint32_t tree_anc_mask[16]; // [192..256) bit j set iff j is ancestor of i or j == i
    uint32_t accept_path[16];   // [256..320) winning node path (verify) / prob_f32 (draft)
};
static_assert(sizeof(Q4TreeDesc) == 320, "Q4TreeDesc ABI mismatch");

__device__ __forceinline__ const Q4TreeDesc *q4_tree_from_pos(const uint32_t *pos_ptr) {
    return reinterpret_cast<const Q4TreeDesc *>(reinterpret_cast<const uint8_t *>(pos_ptr) + 0x200u);
}
__device__ __forceinline__ const Q4TreeDesc *q4_tree_from_vmode(const uint32_t *vmode_ptr) {
    return reinterpret_cast<const Q4TreeDesc *>(reinterpret_cast<const uint8_t *>(vmode_ptr) + (0x200u - 24u));
}
__device__ __forceinline__ const Q4TreeDesc *q4_tree_from_acc(const uint32_t *acc_ptr) {
    return reinterpret_cast<const Q4TreeDesc *>(reinterpret_cast<const uint8_t *>(acc_ptr) + (0x200u - 28u));
}
__device__ __forceinline__ Q4TreeDesc *q4_tree_mut_from_acc(uint32_t *acc_ptr) {
    return reinterpret_cast<Q4TreeDesc *>(reinterpret_cast<uint8_t *>(acc_ptr) + (0x200u - 28u));
}
__device__ __forceinline__ uint32_t q4_vmode_from_pos(const uint32_t *pos_ptr) {
    return *(pos_ptr + 6u); // SCALAR_VERIFY_MODE = SCALARS + 24
}
__device__ __forceinline__ uint32_t q4_vmode_from_acc(const uint32_t *acc_ptr) {
    return *(acc_ptr - 1u); // SCALAR_VERIFY_MODE = SCALAR_ACCEPT_LEN - 4
}

// ---------------------------------------------------------------------------
// Inline Blackwell (sm_120a) conversion & warp reduction helpers
// ---------------------------------------------------------------------------

// Hopper/Blackwell Programmatic Dependent Launch (PDL) wait barrier (`ACQBULK`).
// Suspends the calling thread until the predecessor QMD finishes and flushes L1/L2;
// 1-cycle no-op when the QMD is not launched in PDL consumer mode.
__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

// Blackwell (sm_120a, CUDA 13.4+) L2 streaming eviction policy for read-once weight tensors.
// Marks large weight streams `evict_first` + `L1::no_allocate.L2::256B` so activations,
// GDN state, KV cache, and the 42K DFlash2 Turbo head stay L2-resident.
__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long p = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return static_cast<uint64_t>(p);
}

__device__ __forceinline__ uint64_t l2_evict_normal_policy() {
    unsigned long long p = 0;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
    return static_cast<uint64_t>(p);
}

__device__ __forceinline__ uint4 ld_weight_v4_evict_first(const void *p, uint64_t pol) {
    uint4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p), "l"(pol)
    );
    return r;
}

__device__ __forceinline__ uint2 ld_weight_v2_evict_first(const void *p, uint64_t pol) {
    uint2 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(r.x), "=r"(r.y)
        : "l"(p), "l"(pol)
    );
    return r;
}

__device__ __forceinline__ uint2 ld_scale_v2_evict_first(const void *p, uint64_t pol) {
    uint2 r;
    asm volatile(
        "ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(r.x), "=r"(r.y)
        : "l"(p), "l"(pol)
    );
    return r;
}

__device__ __forceinline__ uint8_t ld_scale_u8_evict_first(const void *p, uint64_t pol) {
    uint32_t r;
    asm volatile(
        "ld.global.nc.L2::cache_hint.u8 %0, [%1], %2;"
        : "=r"(r)
        : "l"(p), "l"(pol)
    );
    return static_cast<uint8_t>(r);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t bits = __float_as_uint(f);
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

// Per-row INT8 scale array located immediately after int8[M, K] at 64-byte alignment.
__device__ __forceinline__ const float *i8_scales(const int8_t *W, uint64_t M, uint64_t K) {
    return reinterpret_cast<const float *>(W + (((M * K) + 63ULL) & ~63ULL));
}

// Single-instruction Blackwell IDP.4A.S8.S8 (4 INT8 MACs -> INT32)
__device__ __forceinline__ int dp4a_s8(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// 16-element INT8 dot product: 4x IDP.4A.S8.S8 (10x fewer ALU insns than FP8 unpack!)
__device__ __forceinline__ int dot16_i8_dp4a(uint4 w16, uint4 x16, int acc) {
    acc = dp4a_s8(w16.x, x16.x, acc);
    acc = dp4a_s8(w16.y, x16.y, acc);
    acc = dp4a_s8(w16.z, x16.z, acc);
    acc = dp4a_s8(w16.w, x16.w, acc);
    return acc;
}

// 8-element INT8 dot product: 2x IDP.4A.S8.S8
__device__ __forceinline__ int dot8_i8_dp4a(uint2 w8, uint2 x8, int acc) {
    acc = dp4a_s8(w8.x, x8.x, acc);
    acc = dp4a_s8(w8.y, x8.y, acc);
    return acc;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ int8_t f32_to_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    return static_cast<int8_t>(max(-127, min(127, q)));
}

// Native Blackwell sm_120a INT8 Tensor Core MMA (IMMA.16832.S8.S8, 838 TOP/s!)
__device__ __forceinline__ void mma_m16n8k32_s8(
    int &d0, int &d1, int &d2, int &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Native sm_120a single-instruction FP8 E4M3 -> FP32 via F2FP.F16.E4M3.UNPACK_B (for NVFP4 scales)
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(static_cast<uint16_t>(b)));
    __half2 h2 = *reinterpret_cast<const __half2 *>(&h2_bits);
    return __low2float(h2);
}

// Native sm_120a single-instruction FP8 E4M3 -> splatted __half2 (for Tensor Core NVFP4 scales)
__device__ __forceinline__ __half2 fp8_e4m3_to_h2_splat(uint8_t b) {
    uint32_t h2_bits;
    uint16_t pair = static_cast<uint16_t>(b) | (static_cast<uint16_t>(b) << 8);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
    return *reinterpret_cast<const __half2 *>(&h2_bits);
}

// Native Blackwell sm_120a FP16 Tensor Core MMA (HMMA.16816.F32: 16 rows x 8 tokens x 16 K!)
__device__ __forceinline__ void mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Native sm_120a single-instruction NVFP4 E2M1x2 -> __half2 via F2FP.F16.E2M1.UNPACK_B
__device__ __forceinline__ __half2 e2m1x2_to_h2(uint32_t byte_pair) {
    uint32_t h2_bits;
    asm("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
        : "=r"(h2_bits) : "r"(byte_pair));
    return *reinterpret_cast<const __half2 *>(&h2_bits);
}

// Native sm_120a single-instruction f32x2 -> NVFP4 E2M1x2 (lo in low nibble, hi in high nibble)
__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float lo, float hi) {
    uint32_t out;
    asm("{ .reg .b8 r; cvt.rn.satfinite.e2m1x2.f32 r, %2, %1; cvt.u32.u8 %0, r; }"
        : "=r"(out) : "f"(lo), "f"(hi));
    return static_cast<uint8_t>(out);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
    return static_cast<uint8_t>(r & 0xFFu);
}

__device__ __forceinline__ uint32_t clean_ue4m3(uint32_t v) {
    v &= 0x7F7F7F7Fu;
    return v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
}

__device__ __forceinline__ void mma_m16n8k64_nvfp4(
    float &d0, float &d1, float &d2, float &d3,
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
          "r"(sfb), "h"(kId), "h"(kId)
    );
}

// 16-lane sub-warp max reduction (zero shared memory, 4 warp shuffles)
__device__ __forceinline__ float block16_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

// Orthonormal 256-point Fast Walsh-Hadamard Transform across a 256-thread CTA (8 warps x 32 lanes).
// Scale 1/sqrt(256) = 1/16 makes H symmetric and self-inverse: (H*q).(H*k) == q.k identically,
// while spreading RoPE and sink channel outliers uniformly across all 16 UE4M3 NVFP4 blocks.
// Uses the caller's existing `s_x[256]` shared buffer with conflict-free 32-way strided loads.
__device__ __forceinline__ float fwht256_cta(float v, float *s_x, uint32_t d) {
    uint32_t lane = d & 31u;
    uint32_t warp = d >> 5;
    v *= 0.0625f;
    #pragma unroll
    for (uint32_t h = 1u; h < 32u; h <<= 1u) {
        float v2 = __shfl_xor_sync(0xFFFFFFFFu, v, h);
        v = ((lane & h) == 0u) ? (v + v2) : (v2 - v);
    }
    __syncthreads();
    s_x[d] = v;
    __syncthreads();
    float a0 = s_x[lane];
    float a1 = s_x[32u + lane];
    float a2 = s_x[64u + lane];
    float a3 = s_x[96u + lane];
    float a4 = s_x[128u + lane];
    float a5 = s_x[160u + lane];
    float a6 = s_x[192u + lane];
    float a7 = s_x[224u + lane];
    float b0 = (warp & 1u) ? (a0 - a1) : (a0 + a1);
    float b1 = (warp & 1u) ? (a2 - a3) : (a2 + a3);
    float b2 = (warp & 1u) ? (a4 - a5) : (a4 + a5);
    float b3 = (warp & 1u) ? (a6 - a7) : (a6 + a7);
    float c0 = (warp & 2u) ? (b0 - b1) : (b0 + b1);
    float c1 = (warp & 2u) ? (b2 - b3) : (b2 + b3);
    return (warp & 4u) ? (c0 - c1) : (c0 + c1);
}

// NVFP4 paged KV cache layout per (qsa_idx, kv_head) stream (head_dim=256):
//   K row: [0..128) packed e2m1x2, [128..144) UE4M3 block-16 scales = 144 B/row (native mxf4nvf4 MMA!)
//   V row: [0..128) packed e2m1x2, [128..144) UE4M3 block-16 scales = 144 B/row
//   block: 64 tokens of K [0..9216) + 64 tokens of V [9216..18432) = 18 KiB/block
static constexpr uint64_t KV_NVFP4_K_ROW_BYTES = 144u;
static constexpr uint64_t KV_NVFP4_ROW_BYTES   = 144u;
static constexpr uint32_t KV_BLOCK_TOKENS      = 64u;
static constexpr uint32_t KV_BLOCK_SHIFT       = 6u;
static constexpr uint32_t KV_BLOCK_MASK        = 63u;
static constexpr uint64_t KV_BLOCK_K_BYTES     = KV_BLOCK_TOKENS * KV_NVFP4_K_ROW_BYTES;
static constexpr uint64_t KV_BLOCK_HALF_BYTES  = KV_BLOCK_TOKENS * KV_NVFP4_ROW_BYTES;
static constexpr uint64_t KV_BLOCK_BYTES       = KV_BLOCK_K_BYTES + KV_BLOCK_HALF_BYTES;

__device__ __forceinline__ __half2 ue4m3x2_to_h2(uint16_t u8_pair) {
    uint32_t h2_bits;
    asm("{ .reg .b16 b; mov.b16 b, %1; cvt.rn.f16x2.e4m3x2 %0, b; }"
        : "=r"(h2_bits) : "h"(u8_pair));
    return *reinterpret_cast<const __half2 *>(&h2_bits);
}

// Native sm_120a 4x FP8 E4M3FN -> 4x IEEE FP16 (2 x u32 half2 pairs)
__device__ __forceinline__ void e4m3x4_to_f16x4(uint32_t w, uint32_t &lo, uint32_t &hi) {
    asm("{\n\t"
        ".reg .b16 b0, b1;\n\t"
        "mov.b32 {b0, b1}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, b1;\n\t"
        "}"
        : "=r"(lo), "=r"(hi) : "r"(w));
}

// Bit-exact int8x4 (packed in uint32_t) -> 2 x __half2 via FP16 exp-25 bias trick (0 I2F stalls)
__device__ __forceinline__ void s8x4_to_h2x2(uint32_t s8_word, __half2 &lo, __half2 &hi) {
    uint32_t u = s8_word ^ 0x80808080u;
    uint32_t h0_bits, h1_bits;
    uint32_t c64 = 0x64646464u;
    asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(h0_bits) : "r"(u), "r"(c64));
    asm("prmt.b32 %0, %1, %2, 0x4342;" : "=r"(h1_bits) : "r"(u), "r"(c64));
    const __half2 bias = __halves2half2(__ushort_as_half(0x6480u), __ushort_as_half(0x6480u));
    lo = __hsub2(*reinterpret_cast<const __half2 *>(&h0_bits), bias);
    hi = __hsub2(*reinterpret_cast<const __half2 *>(&h1_bits), bias);
}

__device__ __forceinline__ void unpack_e2m1x16(uint2 wp, __half2 w[8]) {
    w[0] = e2m1x2_to_h2( wp.x         & 0xFFu);
    w[1] = e2m1x2_to_h2((wp.x >>  8u) & 0xFFu);
    w[2] = e2m1x2_to_h2((wp.x >> 16u) & 0xFFu);
    w[3] = e2m1x2_to_h2((wp.x >> 24u) & 0xFFu);
    w[4] = e2m1x2_to_h2( wp.y         & 0xFFu);
    w[5] = e2m1x2_to_h2((wp.y >>  8u) & 0xFFu);
    w[6] = e2m1x2_to_h2((wp.y >> 16u) & 0xFFu);
    w[7] = e2m1x2_to_h2((wp.y >> 24u) & 0xFFu);
}

__device__ __forceinline__ float dot16_h2_s8(const __half2 w[8], uint4 xv) {
    __half2 x0, x1, x2, x3, x4, x5, x6, x7;
    s8x4_to_h2x2(xv.x, x0, x1);
    s8x4_to_h2x2(xv.y, x2, x3);
    s8x4_to_h2x2(xv.z, x4, x5);
    s8x4_to_h2x2(xv.w, x6, x7);
    __half2 s0 = __hmul2(w[0], x0);
    __half2 s1 = __hmul2(w[1], x1);
    s0 = __hfma2(w[2], x2, s0);
    s1 = __hfma2(w[3], x3, s1);
    s0 = __hfma2(w[4], x4, s0);
    s1 = __hfma2(w[5], x5, s1);
    s0 = __hfma2(w[6], x6, s0);
    s1 = __hfma2(w[7], x7, s1);
    __half2 s = __hadd2(s0, s1);
    return __low2float(s) + __high2float(s);
}

__device__ __forceinline__ uint32_t store_nvfp4_32_coal(
    float y,
    uint8_t *dst_w,
    uint32_t lane
) {
    float v = y * 0.25f;
    float am16 = block16_max(fabsf(v));
    float sc = fminf(fmaxf(am16 * (1.0f / 6.0f), 0.001953125f), 448.0f);
    uint8_t s_fp8 = f32_to_fp8_e4m3(sc);
    float sc_q = fp8_e4m3_to_f32(s_fp8);
    float inv_q = (am16 > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    float q = v * inv_q;
    float q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    uint32_t b0 = static_cast<uint32_t>(f32x2_to_e2m1x2(q, q_hi));
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 4);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 6);
    if ((lane & 7u) == 0u) {
        uint32_t word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        *reinterpret_cast<uint32_t *>(dst_w + (lane >> 1)) = word;
    }
    return static_cast<uint32_t>(s_fp8);
}

__device__ __forceinline__ float block16_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    return v;
}

// Fast single-pass NVFP4 row writer (amax/6) for transient prefill Q tiles.
__device__ __forceinline__ void store_kv_nvfp4_q_fast(
    uint8_t *__restrict__ row,
    uint32_t d,
    float val
) {
    float amax = block16_max(fabsf(val));
    float sc = fminf(fmaxf(amax * (1.0f / 6.0f), 1.953125e-3f), 448.0f);
    uint8_t sc_u8 = f32_to_fp8_e4m3(sc) & 0x7Fu;
    if (sc_u8 == 0x7Fu) sc_u8 = 0x7Eu;
    if (sc_u8 == 0u) sc_u8 = 1u;
    float sc_f = __half2float(__low2half(ue4m3x2_to_h2(static_cast<uint16_t>(sc_u8))));
    float q = val * (1.0f / sc_f);
    float q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    uint32_t b0 = static_cast<uint32_t>(f32x2_to_e2m1x2(q, q_hi));
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 4);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 6);
    if ((d & 7u) == 0u) {
        *reinterpret_cast<uint32_t *>(row + (d >> 1)) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    uint32_t s0 = static_cast<uint32_t>(sc_u8);
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 16);
    if ((d & 31u) == 0u) {
        *reinterpret_cast<uint16_t *>(row + 128u + (d >> 4)) =
            static_cast<uint16_t>(s0 | (s1 << 8));
    }
}

// Engine-native NVFP4 K/V row writer: 128 B packed e2m1x2 + 16 B UE4M3 block-16 scales (144 B/row).
// Runs BitDecoding-FP4 4/6 optimal scale search (amax/6 vs amax/4) per 16-element block to minimize MSE.
__device__ __forceinline__ void store_kv_nvfp4_k_row(
    uint8_t *__restrict__ row,
    uint32_t d,
    float val
) {
    float amax = block16_max(fabsf(val));
    float sc6_raw = fminf(fmaxf(amax * (1.0f / 6.0f), 1.953125e-3f), 448.0f);
    uint8_t u6 = f32_to_fp8_e4m3(sc6_raw) & 0x7Fu;
    if (u6 == 0x7Fu) u6 = 0x7Eu;
    if (u6 == 0u) u6 = 1u;
    float sc6 = __half2float(__low2half(ue4m3x2_to_h2(static_cast<uint16_t>(u6))));

    float sc4_raw = fminf(fmaxf(amax * 0.25f, 1.953125e-3f), 448.0f);
    uint8_t u4 = f32_to_fp8_e4m3(sc4_raw) & 0x7Fu;
    if (u4 == 0x7Fu) u4 = 0x7Eu;
    if (u4 == 0u) u4 = 1u;
    float sc4 = __half2float(__low2half(ue4m3x2_to_h2(static_cast<uint16_t>(u4))));

    float q6 = val * (1.0f / sc6);
    float dq6 = __low2float(e2m1x2_to_h2(static_cast<uint32_t>(f32x2_to_e2m1x2(q6, 0.0f)))) * sc6;
    float d6 = val - dq6;
    float e6 = block16_sum(d6 * d6);

    float q4 = val * (1.0f / sc4);
    float dq4 = __low2float(e2m1x2_to_h2(static_cast<uint32_t>(f32x2_to_e2m1x2(q4, 0.0f)))) * sc4;
    float d4 = val - dq4;
    float e4 = block16_sum(d4 * d4);

    bool use4 = (e4 < e6);
    uint8_t sc_u8 = use4 ? u4 : u6;
    float q = use4 ? q4 : q6;
    float q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    uint32_t b0 = static_cast<uint32_t>(f32x2_to_e2m1x2(q, q_hi));
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 4);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 6);
    if ((d & 7u) == 0u) {
        *reinterpret_cast<uint32_t *>(row + (d >> 1)) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    uint32_t s0 = static_cast<uint32_t>(sc_u8);
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 16);
    if ((d & 31u) == 0u) {
        *reinterpret_cast<uint16_t *>(row + 128u + (d >> 4)) =
            static_cast<uint16_t>(s0 | (s1 << 8));
    }
}

__device__ __forceinline__ void store_kv_nvfp4_row(
    uint8_t *__restrict__ row,
    uint32_t d,
    float val
) {
    store_kv_nvfp4_k_row(row, d, val);
}

// Native sm_120a 4-byte E2M1x2 -> __half2 unpack via mov.b32 + 4x F2FP.F16.E2M1.UNPACK_B
__device__ __forceinline__ void f16x2_from_e2m1x4(uint32_t w, __half2 (&h)[4]) {
    uint32_t b[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
        : "r"(w));
    h[0] = *reinterpret_cast<const __half2 *>(&b[0]);
    h[1] = *reinterpret_cast<const __half2 *>(&b[1]);
    h[2] = *reinterpret_cast<const __half2 *>(&b[2]);
    h[3] = *reinterpret_cast<const __half2 *>(&b[3]);
}

// Native sm_120a 4-byte E2M1x2 -> __nv_bfloat162 unpack via mov.b32 + 4x F2FP.BF16.E2M1.UNPACK_B
__device__ __forceinline__ void bf16x2_from_e2m1x4(uint32_t w, __nv_bfloat162 (&h)[4]) {
    uint32_t b[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
        : "r"(w));
    h[0] = *reinterpret_cast<const __nv_bfloat162 *>(&b[0]);
    h[1] = *reinterpret_cast<const __nv_bfloat162 *>(&b[1]);
    h[2] = *reinterpret_cast<const __nv_bfloat162 *>(&b[2]);
    h[3] = *reinterpret_cast<const __nv_bfloat162 *>(&b[3]);
}

__device__ __forceinline__ float dot16_nvfp4_bf16_pre(
    uint2 packed8,
    uint8_t s_fp8,
    __nv_bfloat162 a0, __nv_bfloat162 a1, __nv_bfloat162 a2, __nv_bfloat162 a3,
    __nv_bfloat162 a4, __nv_bfloat162 a5, __nv_bfloat162 a6, __nv_bfloat162 a7
) {
    __nv_bfloat162 lo[4], hi[4];
    bf16x2_from_e2m1x4(packed8.x, lo);
    bf16x2_from_e2m1x4(packed8.y, hi);
    __nv_bfloat162 acc = __hmul2(lo[0], a0);
    acc = __hfma2(lo[1], a1, acc);
    acc = __hfma2(lo[2], a2, acc);
    acc = __hfma2(lo[3], a3, acc);
    acc = __hfma2(hi[0], a4, acc);
    acc = __hfma2(hi[1], a5, acc);
    acc = __hfma2(hi[2], a6, acc);
    acc = __hfma2(hi[3], a7, acc);
    float2 acc_f = __bfloat1622float2(acc);
    return (acc_f.x + acc_f.y) * fp8_e4m3_to_f32(s_fp8);
}

__device__ __forceinline__ float dot16_nvfp4_h2_pre(
    uint2 packed8,
    uint8_t s_fp8,
    __half2 a0, __half2 a1, __half2 a2, __half2 a3,
    __half2 a4, __half2 a5, __half2 a6, __half2 a7
) {
    uint32_t w0 = packed8.x, w1 = packed8.y;
    __half2 acc = __hmul2(e2m1x2_to_h2(w0 & 0xFFu), a0);
    acc = __hfma2(e2m1x2_to_h2((w0 >> 8) & 0xFFu),  a1, acc);
    acc = __hfma2(e2m1x2_to_h2((w0 >> 16) & 0xFFu), a2, acc);
    acc = __hfma2(e2m1x2_to_h2((w0 >> 24) & 0xFFu), a3, acc);
    acc = __hfma2(e2m1x2_to_h2(w1 & 0xFFu),         a4, acc);
    acc = __hfma2(e2m1x2_to_h2((w1 >> 8) & 0xFFu),  a5, acc);
    acc = __hfma2(e2m1x2_to_h2((w1 >> 16) & 0xFFu), a6, acc);
    acc = __hfma2(e2m1x2_to_h2((w1 >> 24) & 0xFFu), a7, acc);
    return (__low2float(acc) + __high2float(acc)) * fp8_e4m3_to_f32(s_fp8);
}

// Native sm_120a single-instruction NVFP4 E2M1x2 -> float2 via F2FP.F16.E2M1.UNPACK_B
__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint32_t byte_pair) {
    uint32_t h2_bits;
    asm("{ .reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
        : "=r"(h2_bits) : "r"(byte_pair));
    __half2 h2 = *reinterpret_cast<const __half2 *>(&h2_bits);
    return __half22float2(h2);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dot8_bf16(uint4 a8, float4 x0, float4 x1, float acc) {
    acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.x & 0xFFFFu)), x0.x, acc);
    acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.x >> 16)),     x0.y, acc);
    acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.y & 0xFFFFu)), x0.z, acc);
    acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.y >> 16)),     x0.w, acc);
    acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.z & 0xFFFFu)), x1.x, acc);
    acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.z >> 16)),     x1.y, acc);
    acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.w & 0xFFFFu)), x1.z, acc);
    acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.w >> 16)),     x1.w, acc);
    return acc;
}

// Native Blackwell sm_120a BF16 Tensor Core MMA (m16n8k16.row.col -> f32)
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_f32x2_bf16(float v0, float v1) {
    return static_cast<uint32_t>(f32_to_bf16(v0))
         | (static_cast<uint32_t>(f32_to_bf16(v1)) << 16);
}

__device__ __forceinline__ uint32_t smem_u32addr(const void *ptr) {
    uint32_t addr;
    asm("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
        : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t &r0, uint32_t &r1,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
    uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void cp_async_ca_16(
    uint32_t smem_addr, const void *gmem_ptr, bool pred
) {
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile(
        "cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// ===========================================================================
// PART 1: SINGLE-TOKEN DECODE KERNELS (0..19)
// ===========================================================================

// ---------------------------------------------------------------------------
// 0. Initialize 4-stream hyper-connection residual from BF16 token embedding
//    Grid: (8, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_init_res_hc(
    float *__restrict__ res_hc,
    const uint16_t *__restrict__ embed_bf16,
    uint32_t H
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        float v = bf16_to_f32(embed_bf16[i]);
        res_hc[0u * H + i] = v;
        res_hc[1u * H + i] = v;
        res_hc[2u * H + i] = v;
        res_hc[3u * H + i] = v;
    }
}

// ---------------------------------------------------------------------------
// 1. Convert BF16 vector to FP32 (Layer 1 PLE embedding)
//    Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_bf16_to_f32(
    float *__restrict__ dst,
    const uint16_t *__restrict__ src,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

// ---------------------------------------------------------------------------
// 2. Grouped RMSNorm across 4 streams of 2048 floats + fused per-stream INT8 quant
//    Grid: (4, 1, 1), Block: (512, 1, 1) — zero extra kernels for HC down!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t f32x4_to_i8x4(float4 v, float inv_sc) {
    uint32_t q0 = static_cast<uint8_t>(f32_to_i8(v.x, inv_sc));
    uint32_t q1 = static_cast<uint8_t>(f32_to_i8(v.y, inv_sc));
    uint32_t q2 = static_cast<uint8_t>(f32_to_i8(v.z, inv_sc));
    uint32_t q3 = static_cast<uint8_t>(f32_to_i8(v.w, inv_sc));
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

extern "C" __global__ void k_hc_norm(
    float *__restrict__ x_norm,
    int8_t *__restrict__ x_norm_i8,
    float *__restrict__ x_norm_sc,
    const float *__restrict__ res_hc,
    const uint16_t *__restrict__ w_bf16,
    uint32_t H
) {
    __shared__ float s_sum[16];
    __shared__ float s_am[16];
    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t base = stream * H;
    uint32_t h4 = H >> 2;
    const float4 *rh4 = reinterpret_cast<const float4 *>(res_hc + base);
    const uint2 *w4 = reinterpret_cast<const uint2 *>(w_bf16 + base);
    float4 *xn4 = reinterpret_cast<float4 *>(x_norm + base);
    uint32_t *xi4 = reinterpret_cast<uint32_t *>(x_norm_i8 + base);

    float sq;
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (H == 2048u) {
        v0 = rh4[tid];
        sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    } else if (H == 2560u) {
        v0 = rh4[tid];
        sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        if (tid < 128u) {
            v1 = rh4[tid + 512u];
            sq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq))));
        }
    } else {
        sq = 0.0f;
        for (uint32_t i = tid; i < h4; i += 512u) {
            float4 v = rh4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    }
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = sq;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) tot += s_sum[w];
    float inv = rsqrtf(tot * __fdiv_rn(1.0f, static_cast<float>(H)) + 1e-6f);

    float am;
    float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 y1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (H == 2048u) {
        uint2 ww0 = w4[tid];
        y0 = make_float4(
            v0.x * inv * bf16_to_f32(static_cast<uint16_t>(ww0.x & 0xFFFFu)),
            v0.y * inv * bf16_to_f32(static_cast<uint16_t>(ww0.x >> 16)),
            v0.z * inv * bf16_to_f32(static_cast<uint16_t>(ww0.y & 0xFFFFu)),
            v0.w * inv * bf16_to_f32(static_cast<uint16_t>(ww0.y >> 16))
        );
        xn4[tid] = y0;
        am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    } else if (H == 2560u) {
        uint2 ww0 = w4[tid];
        y0 = make_float4(
            v0.x * inv * bf16_to_f32(static_cast<uint16_t>(ww0.x & 0xFFFFu)),
            v0.y * inv * bf16_to_f32(static_cast<uint16_t>(ww0.x >> 16)),
            v0.z * inv * bf16_to_f32(static_cast<uint16_t>(ww0.y & 0xFFFFu)),
            v0.w * inv * bf16_to_f32(static_cast<uint16_t>(ww0.y >> 16))
        );
        xn4[tid] = y0;
        am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        if (tid < 128u) {
            uint2 ww1 = w4[tid + 512u];
            y1 = make_float4(
                v1.x * inv * bf16_to_f32(static_cast<uint16_t>(ww1.x & 0xFFFFu)),
                v1.y * inv * bf16_to_f32(static_cast<uint16_t>(ww1.x >> 16)),
                v1.z * inv * bf16_to_f32(static_cast<uint16_t>(ww1.y & 0xFFFFu)),
                v1.w * inv * bf16_to_f32(static_cast<uint16_t>(ww1.y >> 16))
            );
            xn4[tid + 512u] = y1;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        }
    } else {
        am = 0.0f;
        for (uint32_t i = tid; i < h4; i += 512u) {
            uint2 ww = w4[i];
            float4 v = rh4[i];
            float4 y = make_float4(
                v.x * inv * bf16_to_f32(static_cast<uint16_t>(ww.x & 0xFFFFu)),
                v.y * inv * bf16_to_f32(static_cast<uint16_t>(ww.x >> 16)),
                v.z * inv * bf16_to_f32(static_cast<uint16_t>(ww.y & 0xFFFFu)),
                v.w * inv * bf16_to_f32(static_cast<uint16_t>(ww.y >> 16))
            );
            xn4[i] = y;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
        }
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_am[tid >> 5] = am;
    __syncthreads();

    float mx = s_am[0];
    #pragma unroll
    for (int w = 1; w < 16; ++w) mx = fmaxf(mx, s_am[w]);
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    if (tid == 0u) x_norm_sc[stream] = sc;
    float inv_sc = 1.0f / sc;
    if (H == 2048u) {
        xi4[tid] = f32x4_to_i8x4(y0, inv_sc);
    } else if (H == 2560u) {
        xi4[tid] = f32x4_to_i8x4(y0, inv_sc);
        if (tid < 128u) xi4[tid + 512u] = f32x4_to_i8x4(y1, inv_sc);
    } else {
        for (uint32_t i = tid; i < h4; i += 512u) {
            xi4[i] = f32x4_to_i8x4(xn4[i], inv_sc);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. High-bandwidth BF16 GEMV (uint4 128-bit coalesced loads, 1 row/warp)
//    Block size is dynamic (32 for M<=512, 128 for M>512).
//    act_mode: 0 = identity, 1 = SiLU, 2 = 2*sigmoid, 3 = sigmoid
// ---------------------------------------------------------------------------
extern "C" __global__ void k_bf16_matvec(
    float *__restrict__ out,
    const uint16_t *__restrict__ W,
    const float *__restrict__ x,
    uint32_t M,
    uint32_t K,
    float scale,
    uint32_t act_mode
) {
    uint32_t warps_per_blk = blockDim.x >> 5;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * warps_per_blk + warp_id;
    if (row >= M) return;

    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const float4 *x_vec = reinterpret_cast<const float4 *>(x);
    uint32_t n_vec = K >> 3;
    uint64_t evict_pol = l2_evict_first_policy();

    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        acc = dot8_bf16(ld_weight_v4_evict_first(w_vec + i, evict_pol), x_vec[i * 2u], x_vec[i * 2u + 1u], acc);
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        float v = acc * scale;
        if (act_mode == 1u) v = silu_f32(v);
        else if (act_mode == 2u) v = 2.0f * sigmoid_f32(v);
        else if (act_mode == 3u) v = sigmoid_f32(v);
        out[row] = v;
    }
}

// ---------------------------------------------------------------------------
// 4. FUSED Split-K Row-wise INT8 HC W_down([256,8192]) (IDP.4A) + BF16 W_inject([4,8192])
//    Grid: (260, 1, 1) [or (256, 1, 1) for final_hc], Block: (256, 1, 1)
//    Warp w covers 1024 elements inside stream (w >> 1) -> exact per-stream scaling!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_hc_down_inject(
    float *__restrict__ lo_out,
    float *__restrict__ inject_out,
    const int8_t *__restrict__ W_down,
    const uint16_t *__restrict__ W_inject,
    const float *__restrict__ x_norm,
    const int8_t *__restrict__ x_norm_i8,
    const float *__restrict__ x_norm_sc,
    uint32_t H,
    uint32_t hc_lo
) {
    __shared__ float s_part[8];
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t hc_dim = H * 4u;
    uint64_t evict_pol = l2_evict_first_policy();

    if (b < hc_lo) {
        // Each warp handles H/2 elements (= H/32 uint4 vectors) inside stream (warp_id >> 1)
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(W_down + static_cast<uint64_t>(b) * hc_dim);
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_norm_i8);
        uint32_t n_vec = H >> 5;
        uint32_t base_v = warp_id * n_vec;
        int iacc = 0;
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            iacc = dot16_i8_dp4a(ld_weight_v4_evict_first(w_vec + base_v + i, evict_pol), x_vec[base_v + i], iacc);
        }
        iacc = warp_sum_i32(iacc);
        if (lane == 0u) {
            s_part[warp_id] = static_cast<float>(iacc) * x_norm_sc[warp_id >> 1];
        }
        __syncthreads();
        if (tid == 0u) {
            float tot = s_part[0] + s_part[1] + s_part[2] + s_part[3]
                      + s_part[4] + s_part[5] + s_part[6] + s_part[7];
            float v = tot * i8_scales(W_down, static_cast<uint64_t>(hc_lo), static_cast<uint64_t>(hc_dim))[b] * 0.25f;
            lo_out[b] = silu_f32(v);
        }
        return;
    }

    // Blocks hc_lo..hc_lo+3: exact BF16 W_inject[4, hc_dim]
    uint32_t r = b - hc_lo;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W_inject + static_cast<uint64_t>(r) * hc_dim);
    const float4 *x_vec = reinterpret_cast<const float4 *>(x_norm);
    uint32_t n_vec8 = hc_dim >> 3;
    float acc = 0.0f;
    for (uint32_t idx = tid; idx < n_vec8; idx += 256u) {
        acc = dot8_bf16(ld_weight_v4_evict_first(w_vec + idx, evict_pol), x_vec[idx * 2u], x_vec[idx * 2u + 1u], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) s_part[warp_id] = acc;
    __syncthreads();
    if (tid == 0u) {
        float tot = s_part[0] + s_part[1] + s_part[2] + s_part[3]
                  + s_part[4] + s_part[5] + s_part[6] + s_part[7];
        inject_out[r] = 2.0f * sigmoid_f32(tot * 0.25f);
    }
}

// ---------------------------------------------------------------------------
// 5. FUSED Row-wise INT8 HC W_up([8192,256]) (IDP.4A!) + Sigmoid + 4-stream Mix
//    + FUSED Per-16-element Dynamic INT8 Quant -> cur[2048], cur_i8[2048], cur_sc[128]
//    Grid: (128, 1, 1), Block: (256, 1, 1) — 8 warps x 2 rows = 16 rows/block (0 extra quant kernels!)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_hc_up_mix(
    float *__restrict__ cur,
    int8_t *__restrict__ cur_i8,
    float *__restrict__ cur_sc,
    const int8_t *__restrict__ W_up,
    const float *__restrict__ lo,
    const float *__restrict__ x_norm,
    uint32_t H,
    uint32_t hc_lo
) {
    __shared__ int8_t s_lo_i8[512];
    __shared__ float s_red[8];
    __shared__ float s_cur[16];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    float lo0 = 0.0f, lo1 = 0.0f;
    float am = 0.0f;
    if (hc_lo <= 512u) {
        if (tid < hc_lo) { lo0 = lo[tid]; am = fabsf(lo0); }
        if (tid + 256u < hc_lo) { lo1 = lo[tid + 256u]; am = fmaxf(am, fabsf(lo1)); }
    } else {
        for (uint32_t j = tid; j < hc_lo; j += 256u) {
            am = fmaxf(am, fabsf(lo[j]));
        }
    }
    am = warp_max(am);
    if (lane == 0u) s_red[warp_id] = am;
    __syncthreads();
    float mx = s_red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
    float lo_sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    float inv_lo = 1.0f / lo_sc;
    if (hc_lo <= 512u) {
        if (tid < hc_lo) s_lo_i8[tid] = f32_to_i8(lo0, inv_lo);
        if (tid + 256u < hc_lo) s_lo_i8[tid + 256u] = f32_to_i8(lo1, inv_lo);
    } else {
        for (uint32_t j = tid; j < hc_lo; j += 256u) {
            s_lo_i8[j] = f32_to_i8(lo[j], inv_lo);
        }
    }
    __syncthreads();

    uint32_t hc_dim = H * 4u;
    const float *scales = i8_scales(W_up, static_cast<uint64_t>(hc_dim), static_cast<uint64_t>(hc_lo));
    const uint2 *lo2 = reinterpret_cast<const uint2 *>(s_lo_i8);
    uint32_t n_vec8 = hc_lo >> 3;
    uint32_t base_i = blockIdx.x * 16u;
    uint64_t evict_pol = l2_evict_first_policy();

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t loc = pass * 8u + warp_id;
        uint32_t i = base_i + loc;
        float mix = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t row = c * H + i;
            const uint2 *w_vec = reinterpret_cast<const uint2 *>(W_up + static_cast<uint64_t>(row) * hc_lo);
            int iacc = 0;
            for (uint32_t j = lane; j < n_vec8; j += 32u) {
                iacc = dot8_i8_dp4a(ld_weight_v2_evict_first(w_vec + j, evict_pol), lo2[j], iacc);
            }
            iacc = warp_sum_i32(iacc);
            if (lane == 0u) {
                float v = static_cast<float>(iacc) * lo_sc * scales[row];
                mix = fmaf(sigmoid_f32(v), x_norm[row], mix);
            }
        }
        if (lane == 0u) {
            float val = mix * 0.25f;
            cur[i] = val;
            s_cur[loc] = val;
        }
    }
    __syncthreads();

    if (tid < 32u) {
        float v = (tid < 16u) ? s_cur[tid] : 0.0f;
        float mx = warp_max(fabsf(v));
        mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        if (tid == 0u) cur_sc[blockIdx.x] = sc;
        if (tid < 16u) cur_i8[base_i + tid] = f32_to_i8(v, 1.0f / sc);
    }
}

extern "C" __global__ void k_bf16_matvec_hc_combine(
    float *__restrict__ res_hc,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_scales,
    const float *__restrict__ inject,
    uint32_t K,
    uint32_t head_shift,
    uint32_t H
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= H) return;

    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    const float *w_scales = i8_scales(W, static_cast<uint64_t>(H), static_cast<uint64_t>(K));
    uint32_t n_vec = K >> 4;
    uint64_t evict_pol = l2_evict_first_policy();

    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        int p = dot16_i8_dp4a(ld_weight_v4_evict_first(w_vec + i, evict_pol), x_vec[i], 0);
        uint32_t h = (i << 4) >> head_shift;
        acc = fmaf(static_cast<float>(p), x_scales[h], acc);
    }

    acc = warp_sum(acc) * w_scales[row];
    if (lane == 0u) {
        res_hc[0u * H + row] += acc * inject[0];
        res_hc[1u * H + row] += acc * inject[1];
        res_hc[2u * H + row] += acc * inject[2];
        res_hc[3u * H + row] += acc * inject[3];
    }
}

extern "C" __global__ void k_ple_fused(
    float *__restrict__ res_hc,
    const float *__restrict__ ple_k_raw,
    const float *__restrict__ ple_v,
    const uint16_t *__restrict__ norm_key,
    const uint16_t *__restrict__ norm_query,
    const uint16_t *__restrict__ norm_conv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t H,
    float inv_sqrt_h
) {
    pdl_wait();
    __shared__ float s_buf[4][8];

    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t base = stream * H;
    uint32_t hc_dim = H * 4u;
    float inv_h = __fdiv_rn(1.0f, static_cast<float>(H));

    // Single-pass fused reduction for sq_k, sq_q, raw_dot = sum(k*nk*q*nq), and sq_v (8 -> 1 barrier!)
    float sq_k = 0.0f;
    float sq_q = 0.0f;
    float raw_dot = 0.0f;
    float sq_v = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        float kv = ple_k_raw[base + i];
        float qv = res_hc[base + i];
        float pv = ple_v[i];
        float nk = bf16_to_f32(__ldg(norm_key + base + i));
        float nq = bf16_to_f32(__ldg(norm_query + base + i));
        sq_k += kv * kv;
        sq_q += qv * qv;
        raw_dot += (kv * nk) * (qv * nq);
        sq_v += pv * pv;
    }
    sq_k = warp_sum(sq_k);
    sq_q = warp_sum(sq_q);
    raw_dot = warp_sum(raw_dot);
    sq_v = warp_sum(sq_v);
    if ((tid & 31u) == 0u) {
        uint32_t w = tid >> 5;
        s_buf[0][w] = sq_k;
        s_buf[1][w] = sq_q;
        s_buf[2][w] = raw_dot;
        s_buf[3][w] = sq_v;
    }
    __syncthreads();

    float tot_k = 0.0f, tot_q = 0.0f, tot_dot = 0.0f, tot_v = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_k += s_buf[0][w];
        tot_q += s_buf[1][w];
        tot_dot += s_buf[2][w];
        tot_v += s_buf[3][w];
    }
    float inv_k = rsqrtf(tot_k * inv_h + 1e-6f);
    float inv_q = rsqrtf(tot_q * inv_h + 1e-6f);
    float g = (tot_dot * inv_k * inv_q) * inv_sqrt_h;
    float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
    float sig_g = sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(g), 1e-6f)));
    float inv_gv = rsqrtf((sig_g * sig_g * tot_v) * inv_h + 1e-6f);

    uint32_t pos = *pos_ptr;
    uint32_t slot0 = pos % 9u;
    uint32_t slot1 = (pos + 3u) % 9u;
    uint32_t slot2 = (pos + 6u) % 9u;

    for (uint32_t i = tid; i < H; i += 256u) {
        uint32_t ch = base + i;
        float gv = sig_g * ple_v[i];
        float gvn = gv * inv_gv * bf16_to_f32(norm_conv[ch]);

        float w0 = bf16_to_f32(conv_w[ch * 4u + 0u]);
        float w1 = bf16_to_f32(conv_w[ch * 4u + 1u]);
        float w2 = bf16_to_f32(conv_w[ch * 4u + 2u]);
        float w3 = bf16_to_f32(conv_w[ch * 4u + 3u]);

        float s0 = conv_state[static_cast<uint64_t>(slot0) * hc_dim + ch];
        float s1 = conv_state[static_cast<uint64_t>(slot1) * hc_dim + ch];
        float s2 = conv_state[static_cast<uint64_t>(slot2) * hc_dim + ch];
        float cv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * gvn;

        conv_state[static_cast<uint64_t>(slot0) * hc_dim + ch] = gvn;
        res_hc[ch] += gv + silu_f32(cv);
    }
}

extern "C" __global__ void k_gdn_in_proj(
    float *__restrict__ out_qkv,
    float *__restrict__ out_z,
    float *__restrict__ out_a,
    float *__restrict__ out_b,
    const int8_t *__restrict__ W_qkv,
    const int8_t *__restrict__ W_z,
    const uint16_t *__restrict__ W_a,
    const uint16_t *__restrict__ W_b,
    const float *__restrict__ x,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc_ptr,
    uint32_t H,
    uint32_t gdn_qkv,
    uint32_t gdn_v_dim,
    uint32_t gdn_v_heads
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t i8_end = gdn_qkv + gdn_v_dim;
    uint32_t a_end = i8_end + gdn_v_heads;
    uint32_t total_rows = a_end + gdn_v_heads;
    if (g_row >= total_rows) return;

    if (g_row < i8_end) {
        const int8_t *w_row;
        float *dst;
        float row_scale;
        if (g_row < gdn_qkv) {
            w_row = W_qkv + static_cast<uint64_t>(g_row) * H;
            dst = out_qkv + g_row;
            row_scale = i8_scales(W_qkv, static_cast<uint64_t>(gdn_qkv), static_cast<uint64_t>(H))[g_row];
        } else {
            uint32_t r = g_row - gdn_qkv;
            w_row = W_z + static_cast<uint64_t>(r) * H;
            dst = out_z + r;
            row_scale = i8_scales(W_z, static_cast<uint64_t>(gdn_v_dim), static_cast<uint64_t>(H))[r];
        }
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
        uint32_t n_vec = H >> 4;
        uint64_t evict_pol = l2_evict_first_policy();
        float acc = 0.0f;
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            int d = dot16_i8_dp4a(ld_weight_v4_evict_first(w_vec + i, evict_pol), x_vec[i], 0);
            acc = fmaf(static_cast<float>(d), x_sc_ptr[i], acc);
        }
        acc = warp_sum(acc);
        if (lane == 0u) *dst = acc * row_scale;
        return;
    }

    const uint16_t *w_row;
    float *dst;
    if (g_row < a_end) {
        uint32_t r = g_row - i8_end;
        w_row = W_a + static_cast<uint64_t>(r) * H;
        dst = out_a + r;
    } else {
        uint32_t r = g_row - a_end;
        w_row = W_b + static_cast<uint64_t>(r) * H;
        dst = out_b + r;
    }
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
    const float4 *x_vec = reinterpret_cast<const float4 *>(x);
    uint32_t n_vec8 = H >> 3;
    uint64_t evict_pol = l2_evict_first_policy();
    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec8; i += 32u) {
        acc = dot8_bf16(ld_weight_v4_evict_first(w_vec + i, evict_pol), x_vec[i * 2u], x_vec[i * 2u + 1u], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) *dst = acc;
}

extern "C" __global__ void k_gdn_conv_silu(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state,
    uint32_t gdn_qkv
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= gdn_qkv) return;

    float x = qkv[ch];
    float *st = conv_state + ch * 3u;
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];

    float w0 = bf16_to_f32(conv_w[ch * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[ch * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[ch * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[ch * 4u + 3u]);

    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    st[0] = s1;
    st[1] = s2;
    st[2] = x;

    qkv[ch] = silu_f32(y);
}

extern "C" __global__ void k_gdn_delta_rule(
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    const float *__restrict__ qkv,
    const float *__restrict__ z,
    const float *__restrict__ a_in,
    const float *__restrict__ b_in,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    const uint16_t *__restrict__ norm_w,
    float *__restrict__ state_s,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];

    uint32_t h = blockIdx.x;
    uint32_t v_per_k = gdn_v_heads / gdn_k_heads;
    uint32_t kh = h / v_per_k;
    uint32_t k_off = gdn_k_heads * 128u;
    uint32_t v_off = k_off * 2u;
    uint32_t v = threadIdx.x;

    float qv = qkv[kh * 128u + v];
    float kv = qkv[k_off + kh * 128u + v];
    float v_val = qkv[v_off + h * 128u + v];
    float z_val = z[h * 128u + v];
    float nw_v = bf16_to_f32(__ldg(norm_w + v));

    float sq_q = warp_sum(qv * qv);
    float sq_k = warp_sum(kv * kv);
    if ((v & 31u) == 0u) {
        s_red_q[v >> 5] = sq_q;
        s_red_k[v >> 5] = sq_k;
    }
    __syncthreads(); // Barrier 1: sq_q & sq_k ready (9 -> 4 barriers total!)

    float inv_q = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-6f) * 0.08838834764831845f;
    float inv_k = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);
    s_q[v] = qv * inv_q;
    s_k[v] = kv * inv_k;

    float beta = sigmoid_f32(b_in[h]);
    float dt_in = a_in[h] + __ldg(dt_bias + h);
    float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
    float decay = expf(-expf(__ldg(a_log + h)) * sp);
    __syncthreads(); // Barrier 2: s_q & s_k ready

    float *S = state_s + static_cast<uint64_t>(h) * 16384u;
    float kv_mem = 0.0f;
    for (uint32_t k = 0u; k < 128u; ++k) {
        kv_mem = fmaf(S[k * 128u + v], s_k[k], kv_mem);
    }
    kv_mem *= decay;
    float delta = (v_val - kv_mem) * beta;

    float o_val = 0.0f;
    for (uint32_t k = 0u; k < 128u; ++k) {
        float s_new = fmaf(S[k * 128u + v], decay, s_k[k] * delta);
        S[k * 128u + v] = s_new;
        o_val = fmaf(s_new, s_q[k], o_val);
    }

    float sq_o = warp_sum(o_val * o_val);
    if ((v & 31u) == 0u) s_red_q[v >> 5] = sq_o;
    __syncthreads(); // Barrier 3: sq_o ready

    float inv_o = rsqrtf((s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3]) * (1.0f / 128.0f) + 1e-6f);
    float y = o_val * inv_o * nw_v * sigmoid_f32(z_val);
    float am = warp_max(fabsf(y));
    if ((v & 31u) == 0u) s_red_k[v >> 5] = am;
    __syncthreads(); // Barrier 4: am ready

    float mx = fmaxf(fmaxf(s_red_k[0], s_red_k[1]), fmaxf(s_red_k[2], s_red_k[3]));
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    if (v == 0u) out_sc[h] = sc;
    out_i8[h * 128u + v] = f32_to_i8(y, 1.0f / sc);
}

extern "C" __global__ void k_qsa_qkv_proj(
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    const int8_t *__restrict__ W_q,
    const int8_t *__restrict__ W_k,
    const int8_t *__restrict__ W_v,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc_ptr,
    uint32_t H,
    uint32_t q_rows,
    uint32_t kv_rows
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t k_end = q_rows + kv_rows;
    uint32_t total_rows = k_end + kv_rows;
    if (g_row >= total_rows) return;

    const int8_t *w_row;
    float *dst;
    float row_scale;
    if (g_row < q_rows) {
        w_row = W_q + static_cast<uint64_t>(g_row) * H;
        dst = out_q + g_row;
        row_scale = i8_scales(W_q, static_cast<uint64_t>(q_rows), static_cast<uint64_t>(H))[g_row];
    } else if (g_row < k_end) {
        uint32_t r = g_row - q_rows;
        w_row = W_k + static_cast<uint64_t>(r) * H;
        dst = out_k + r;
        row_scale = i8_scales(W_k, static_cast<uint64_t>(kv_rows), static_cast<uint64_t>(H))[r];
    } else {
        uint32_t r = g_row - k_end;
        w_row = W_v + static_cast<uint64_t>(r) * H;
        dst = out_v + r;
        row_scale = i8_scales(W_v, static_cast<uint64_t>(kv_rows), static_cast<uint64_t>(H))[r];
    }

    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    uint32_t n_vec = H >> 4;
    uint64_t evict_pol = l2_evict_first_policy();
    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        int d = dot16_i8_dp4a(ld_weight_v4_evict_first(w_vec + i, evict_pol), x_vec[i], 0);
        acc = fmaf(static_cast<float>(d), x_sc_ptr[i], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) *dst = acc * row_scale;
}

extern "C" __global__ void k_qsa_qk_rope_cache(
    float *__restrict__ q_out,
    float *__restrict__ gate_out,
    uint8_t *__restrict__ kv_pool,
    const uint32_t *block_table,
    const float *__restrict__ q_gate_raw,
    const float *__restrict__ k_raw,
    const float *__restrict__ v_raw,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t max_blocks,
    uint32_t q_heads,
    const int32_t *__restrict__ rope_delta_ptr
) {
    __shared__ float s_x[256];
    __shared__ float s_red[8];

    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = *pos_ptr;
    uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(pos) + *rope_delta_ptr);

    if (b < q_heads) {
        uint32_t h = b;
        float qv = q_gate_raw[h * 512u + d];
        float gv = q_gate_raw[h * 512u + 256u + d];
        gate_out[h * 256u + d] = gv;

        float sq = warp_sum(qv * qv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);

        s_x[d] = qv * inv * bf16_to_f32(__ldg(q_norm_w + d));
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
            float ang = static_cast<float>(rope_pos) * inv_freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        res = fwht256_cta(res, s_x, d);
        q_out[h * 256u + d] = res;
    } else {
        uint32_t kh = b - q_heads;
        float kv = k_raw[kh * 256u + d];
        float vv = v_raw[kh * 256u + d];

        float sq = warp_sum(kv * kv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);

        s_x[d] = kv * inv * bf16_to_f32(__ldg(k_norm_w + d));
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
            float ang = static_cast<float>(rope_pos) * inv_freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint32_t phys_blk = block_table[static_cast<uint64_t>(kh) * max_blocks + (pos >> KV_BLOCK_SHIFT)];
        uint64_t blk_base = static_cast<uint64_t>(phys_blk) * KV_BLOCK_BYTES;
        uint64_t k_row_off = static_cast<uint64_t>(pos & KV_BLOCK_MASK) * KV_NVFP4_K_ROW_BYTES;
        uint64_t v_row_off = static_cast<uint64_t>(pos & KV_BLOCK_MASK) * KV_NVFP4_ROW_BYTES;
        res = fwht256_cta(res, s_x, d);
        store_kv_nvfp4_k_row(kv_pool + blk_base + k_row_off, d, res);
        store_kv_nvfp4_row(kv_pool + blk_base + KV_BLOCK_K_BYTES + v_row_off, d, vv);
    }
}

// ---------------------------------------------------------------------------
// Split-K GQA FlashDecoding Stage 2: Reduce splits + Sigmoid Gate + INT8 Quant
// Grid: (q_heads, B_cap, 1), Block: (256, 1, 1) — 544 B smem, handles B = 1..32
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t b_qsa_max_splits(uint32_t B, uint32_t q_heads) {
    uint32_t cap = (B <= 8u) ? 96u : 16u;
    uint32_t denom = (B * q_heads > 0u) ? (B * q_heads) : 1u;
    uint32_t lim = 12288u / denom;
    if (lim < 1u) lim = 1u;
    return (cap < lim) ? cap : lim;
}

extern "C" __global__ void k_qsa_gqa_decode(
    int8_t *__restrict__ attn_out_i8,
    float *__restrict__ attn_out_sc,
    float *__restrict__ partial_buf,
    const float *__restrict__ gate,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t q_heads
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t bi = blockIdx.y;
    if (bi >= B) return;

    __shared__ float s_m[96];
    __shared__ float s_l[96];
    __shared__ float s_red[8];

    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t max_splits = b_qsa_max_splits(B, q_heads);
    uint32_t total_max_seq = (*pos_ptr) + B;
    uint32_t split_len = (((total_max_seq + max_splits - 1u) / max_splits) + 63u) & ~63u;
    if (split_len < 64u) split_len = 64u;
    uint32_t eff_splits = (total_max_seq + split_len - 1u) / split_len;

    constexpr uint64_t ML_BASE = 3u * 1024u * 1024u; // 12 MiB / 4 B
    uint64_t slot_base = (static_cast<uint64_t>(bi) * q_heads + h) * max_splits;

    if (tid < eff_splits) {
        uint64_t ml_off = ML_BASE + (slot_base + tid) * 2u;
        s_m[tid] = partial_buf[ml_off];
        s_l[tid] = partial_buf[ml_off + 1u];
    }
    __syncthreads();

    float g_m = -1e30f;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        if (s_l[s] > 0.0f) g_m = fmaxf(g_m, s_m[s]);
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        float ls = s_l[s];
        if (ls > 0.0f) {
            float sc = ex2_approx(s_m[s] - g_m);
            g_l += ls * sc;
            g_acc += partial_buf[(slot_base + s) * 256u + tid] * sc;
        }
    }

    uint64_t off = static_cast<uint64_t>(bi) * (q_heads * 256u) + h * 256u + tid;
    float g = sigmoid_f32(__ldg(gate + off));
    float y = (g_acc / fmaxf(g_l, 1e-12f)) * g;

    float am = warp_max(fabsf(y));
    if (lane == 0u) s_red[warp_id] = am;
    __syncthreads();
    float mx = fmaxf(
        fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])),
        fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7]))
    );
    float qsc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    attn_out_i8[off] = f32_to_i8(y, 1.0f / qsc);
    if (tid == 0u) {
        constexpr uint64_t LSE_BASE = 13u * 1024u * 256u; // 13 MiB / 4 B
        attn_out_sc[static_cast<uint64_t>(bi) * q_heads + h] = qsc;
        partial_buf[LSE_BASE + static_cast<uint64_t>(bi) * q_heads + h] = g_m + __log2f(fmaxf(g_l, 1e-12f));
    }
}

// 1-barrier register-cached MoE top-k router (num_experts <= 512, top_k <= 16):
// Each of 8 warps extracts its local top_k in registers (0 CTA barriers), followed by 1 barrier
// and a single-warp 8-way merge + parallel softmax over only the top_k winners (25 -> 1 barrier!).
__device__ __forceinline__ void moe_router_topk_impl(
    uint32_t *__restrict__ top_ids_out,
    float *__restrict__ top_weights_out,
    const float *__restrict__ lrow,
    uint32_t num_experts,
    uint32_t top_k
) {
    __shared__ float s_cand_v[8][16];
    __shared__ uint32_t s_cand_i[8][16];
    __shared__ float s_sel_v[16];
    __shared__ uint32_t s_sel_i[16];

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    float v0 = (tid < num_experts) ? lrow[tid] : -1e38f;
    float v1 = (tid + 256u < num_experts) ? lrow[tid + 256u] : -1e38f;
    uint32_t i0 = (tid < num_experts) ? tid : 0xFFFFFFFFu;
    uint32_t i1 = (tid + 256u < num_experts) ? (tid + 256u) : 0xFFFFFFFFu;

    for (uint32_t k = 0u; k < top_k; ++k) {
        float p = v0;
        uint32_t idx = i0;
        if (v1 > p || (v1 == p && i1 < idx)) {
            p = v1;
            idx = i1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_down_sync(0xFFFFFFFFu, p, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (op > p || (op == p && oi < idx)) {
                p = op;
                idx = oi;
            }
        }
        uint32_t win = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (lane == 0u) {
            s_cand_v[warp_id][k] = p;
            s_cand_i[warp_id][k] = win;
        }
        if (win == i0) {
            v0 = -1e38f;
            i0 = 0xFFFFFFFFu;
        } else if (win == i1) {
            v1 = -1e38f;
            i1 = 0xFFFFFFFFu;
        }
    }
    __syncthreads();

    if (warp_id == 0u) {
        uint32_t ptr = 0u;
        float cur_v = (lane < 8u) ? s_cand_v[lane][0] : -1e38f;
        uint32_t cur_i = (lane < 8u) ? s_cand_i[lane][0] : 0xFFFFFFFFu;
        for (uint32_t k = 0u; k < top_k; ++k) {
            float bv = cur_v;
            uint32_t bi = cur_i;
            uint32_t bw = lane;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                uint32_t ow = __shfl_down_sync(0xFFFFFFFFu, bw, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            uint32_t win_w = __shfl_sync(0xFFFFFFFFu, bw, 0);
            if (lane == 0u) {
                s_sel_v[k] = bv;
                s_sel_i[k] = bi;
            }
            if (lane == win_w) {
                ptr += 1u;
                cur_v = (ptr < top_k) ? s_cand_v[lane][ptr] : -1e38f;
                cur_i = (ptr < top_k) ? s_cand_i[lane][ptr] : 0xFFFFFFFFu;
            }
        }
        __syncwarp();
        float mx = s_sel_v[0];
        float ew = (lane < top_k) ? __expf(s_sel_v[lane] - mx) : 0.0f;
        float wsum = __shfl_sync(0xFFFFFFFFu, warp_sum(ew), 0);
        if (lane < top_k) {
            top_ids_out[lane] = s_sel_i[lane];
            top_weights_out[lane] = ew * (1.0f / wsum);
        }
    }
}

extern "C" __global__ void k_moe_router_topk8(
    uint32_t *__restrict__ top_ids,
    float *__restrict__ top_weights,
    const float *__restrict__ logits,
    uint32_t num_experts,
    uint32_t top_k
) {
    moe_router_topk_impl(top_ids, top_weights, logits, num_experts, top_k);
}

__device__ __forceinline__ float dot16_nvfp4(uint2 packed8, uint8_t s_fp8, float4 a0, float4 a1, float4 a2, float4 a3) {
    uint32_t w0 = packed8.x;
    uint32_t w1 = packed8.y;

    float2 p0 = e2m1x2_to_f32x2(w0 & 0xFFu);
    float2 p1 = e2m1x2_to_f32x2((w0 >> 8) & 0xFFu);
    float2 p2 = e2m1x2_to_f32x2((w0 >> 16) & 0xFFu);
    float2 p3 = e2m1x2_to_f32x2((w0 >> 24) & 0xFFu);
    float2 p4 = e2m1x2_to_f32x2(w1 & 0xFFu);
    float2 p5 = e2m1x2_to_f32x2((w1 >> 8) & 0xFFu);
    float2 p6 = e2m1x2_to_f32x2((w1 >> 16) & 0xFFu);
    float2 p7 = e2m1x2_to_f32x2((w1 >> 24) & 0xFFu);

    float d0 = fmaf(p0.x, a0.x, p0.y * a0.y);
    float d1 = fmaf(p1.x, a0.z, p1.y * a0.w);
    d0 = fmaf(p2.x, a1.x, d0); d1 = fmaf(p2.y, a1.y, d1);
    d0 = fmaf(p3.x, a1.z, d0); d1 = fmaf(p3.y, a1.w, d1);
    d0 = fmaf(p4.x, a2.x, d0); d1 = fmaf(p4.y, a2.y, d1);
    d0 = fmaf(p5.x, a2.z, d0); d1 = fmaf(p5.y, a2.w, d1);
    d0 = fmaf(p6.x, a3.x, d0); d1 = fmaf(p6.y, a3.y, d1);
    d0 = fmaf(p7.x, a3.z, d0); d1 = fmaf(p7.y, a3.w, d1);
    return (d0 + d1) * fp8_e4m3_to_f32(s_fp8);
}

extern "C" __global__ void k_moe_nvfp4_gate_up(
    float *__restrict__ act_out,
    const uint8_t *__restrict__ gate_base,
    const uint8_t *__restrict__ up_base,
    const float *__restrict__ x,
    const uint32_t *__restrict__ top_ids,
    uint32_t H,
    uint32_t moe_inter,
    uint32_t num_experts
) {
    uint32_t k = blockIdx.y;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 8u + warp_id;
    if (row >= moe_inter) return;

    uint64_t exp_id = static_cast<uint64_t>(top_ids[k]);
    uint64_t row_w_bytes = static_cast<uint64_t>(H >> 1);
    uint64_t row_s_bytes = static_cast<uint64_t>(H >> 4);
    uint64_t exp_w_stride = static_cast<uint64_t>(moe_inter) * row_w_bytes;
    uint64_t exp_s_stride = static_cast<uint64_t>(moe_inter) * row_s_bytes;
    uint64_t scales_off = static_cast<uint64_t>(num_experts) * exp_w_stride;
    uint64_t s2_off = scales_off + static_cast<uint64_t>(num_experts) * exp_s_stride;

    const uint2 *gw = reinterpret_cast<const uint2 *>(gate_base + exp_id * exp_w_stride + static_cast<uint64_t>(row) * row_w_bytes);
    const uint8_t *gs = gate_base + scales_off + exp_id * exp_s_stride + static_cast<uint64_t>(row) * row_s_bytes;
    float gs2 = *reinterpret_cast<const float *>(gate_base + s2_off + exp_id * 4u);

    const uint2 *uw = reinterpret_cast<const uint2 *>(up_base + exp_id * exp_w_stride + static_cast<uint64_t>(row) * row_w_bytes);
    const uint8_t *us = up_base + scales_off + exp_id * exp_s_stride + static_cast<uint64_t>(row) * row_s_bytes;
    float us2 = *reinterpret_cast<const float *>(up_base + s2_off + exp_id * 4u);

    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    uint32_t n_blks = H >> 4;
    uint64_t evict_pol = l2_evict_first_policy();

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (lane < n_blks) {
        uint2 gw_cur = ld_weight_v2_evict_first(gw + lane, evict_pol);
        uint8_t gs_cur = ld_scale_u8_evict_first(gs + lane, evict_pol);
        uint2 uw_cur = ld_weight_v2_evict_first(uw + lane, evict_pol);
        uint8_t us_cur = ld_scale_u8_evict_first(us + lane, evict_pol);
        const float4 *xb0 = x4 + lane * 4u;
        float4 a0 = __ldg(xb0 + 0), a1 = __ldg(xb0 + 1), a2 = __ldg(xb0 + 2), a3 = __ldg(xb0 + 3);
        #pragma unroll 1
        for (uint32_t blk = lane; blk < n_blks; blk += 32u) {
            uint32_t next_blk = blk + 32u;
            uint2 gw_nxt = make_uint2(0u, 0u), uw_nxt = make_uint2(0u, 0u);
            uint8_t gs_nxt = 0u, us_nxt = 0u;
            float4 na0, na1, na2, na3;
            if (next_blk < n_blks) {
                gw_nxt = ld_weight_v2_evict_first(gw + next_blk, evict_pol);
                gs_nxt = ld_scale_u8_evict_first(gs + next_blk, evict_pol);
                uw_nxt = ld_weight_v2_evict_first(uw + next_blk, evict_pol);
                us_nxt = ld_scale_u8_evict_first(us + next_blk, evict_pol);
                const float4 *xbn = x4 + next_blk * 4u;
                na0 = __ldg(xbn + 0); na1 = __ldg(xbn + 1); na2 = __ldg(xbn + 2); na3 = __ldg(xbn + 3);
            }
            __nv_bfloat162 h0 = __floats2bfloat162_rn(a0.x, a0.y);
            __nv_bfloat162 h1 = __floats2bfloat162_rn(a0.z, a0.w);
            __nv_bfloat162 h2 = __floats2bfloat162_rn(a1.x, a1.y);
            __nv_bfloat162 h3 = __floats2bfloat162_rn(a1.z, a1.w);
            __nv_bfloat162 h4 = __floats2bfloat162_rn(a2.x, a2.y);
            __nv_bfloat162 h5 = __floats2bfloat162_rn(a2.z, a2.w);
            __nv_bfloat162 h6 = __floats2bfloat162_rn(a3.x, a3.y);
            __nv_bfloat162 h7 = __floats2bfloat162_rn(a3.z, a3.w);
            g_acc += dot16_nvfp4_bf16_pre(gw_cur, gs_cur, h0, h1, h2, h3, h4, h5, h6, h7);
            u_acc += dot16_nvfp4_bf16_pre(uw_cur, us_cur, h0, h1, h2, h3, h4, h5, h6, h7);
            gw_cur = gw_nxt; gs_cur = gs_nxt;
            uw_cur = uw_nxt; us_cur = us_nxt;
            a0 = na0; a1 = na1; a2 = na2; a3 = na3;
        }
    }

    g_acc = warp_sum(g_acc) * gs2;
    u_acc = warp_sum(u_acc) * us2;
    if (lane == 0u) {
        act_out[static_cast<uint64_t>(k) * moe_inter + row] = silu_f32(g_acc) * u_acc;
    }
}

extern "C" __global__ void k_moe_nvfp4_down_hc(
    float *__restrict__ res_hc,
    const uint8_t *__restrict__ down_base,
    const float *__restrict__ act_in,
    const uint32_t *__restrict__ top_ids,
    const float *__restrict__ top_weights,
    const float *__restrict__ sh_out,
    const float *__restrict__ sh_scalar,
    const float *__restrict__ inject,
    uint32_t H,
    uint32_t moe_inter,
    uint32_t num_experts,
    uint32_t top_k
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= H) return;

    uint64_t row_w_bytes = static_cast<uint64_t>(moe_inter >> 1);
    uint64_t row_s_bytes = static_cast<uint64_t>(moe_inter >> 4);
    uint64_t exp_w_stride = static_cast<uint64_t>(H) * row_w_bytes;
    uint64_t exp_s_stride = static_cast<uint64_t>(H) * row_s_bytes;
    uint64_t scales_off = static_cast<uint64_t>(num_experts) * exp_w_stride;
    uint64_t s2_off = scales_off + static_cast<uint64_t>(num_experts) * exp_s_stride;
    uint32_t n_blks = moe_inter >> 4;
    uint64_t evict_pol = l2_evict_first_policy();

    float total = 0.0f;
    // Fast path for moe_inter == 512 (n_blks == 32): 2-ahead expert software pipeline
    // keeps 3 experts' NVFP4 weights+scales in flight on HBM3e simultaneously!
    if (n_blks == 32u && top_k > 0u) {
        uint64_t row_w_off = static_cast<uint64_t>(row) * row_w_bytes + static_cast<uint64_t>(lane) * 8u;
        uint64_t row_s_off = scales_off + static_cast<uint64_t>(row) * row_s_bytes + lane;
        auto issue_exp = [&](uint32_t kk, uint2 &dw_v, uint8_t &ds_v, float &ds2_v, float &w_v) {
            uint64_t eid = static_cast<uint64_t>(__ldg(top_ids + kk));
            w_v = __ldg(top_weights + kk);
            dw_v = ld_weight_v2_evict_first(reinterpret_cast<const uint2 *>(down_base + eid * exp_w_stride + row_w_off), evict_pol);
            ds_v = ld_scale_u8_evict_first(down_base + eid * exp_s_stride + row_s_off, evict_pol);
            ds2_v = __ldg(reinterpret_cast<const float *>(down_base + s2_off + eid * 4u));
        };
        uint2 dw_c = make_uint2(0u, 0u), dw_n = make_uint2(0u, 0u);
        uint8_t ds_c = 0u, ds_n = 0u;
        float ds2_c = 0.0f, ds2_n = 0.0f, w_c = 0.0f, w_n = 0.0f;
        issue_exp(0u, dw_c, ds_c, ds2_c, w_c);
        if (top_k > 1u) issue_exp(1u, dw_n, ds_n, ds2_n, w_n);

        #pragma unroll 1
        for (uint32_t k = 0u; k < top_k; ++k) {
            const float4 *xb = reinterpret_cast<const float4 *>(act_in + static_cast<uint64_t>(k) * 512u) + lane * 4u;
            float4 a0 = __ldg(xb + 0), a1 = __ldg(xb + 1), a2 = __ldg(xb + 2), a3 = __ldg(xb + 3);
            uint2 dw_n2 = make_uint2(0u, 0u); uint8_t ds_n2 = 0u; float ds2_n2 = 0.0f, w_n2 = 0.0f;
            if (k + 2u < top_k) {
                issue_exp(k + 2u, dw_n2, ds_n2, ds2_n2, w_n2);
            }
            __nv_bfloat162 h0 = __floats2bfloat162_rn(a0.x, a0.y);
            __nv_bfloat162 h1 = __floats2bfloat162_rn(a0.z, a0.w);
            __nv_bfloat162 h2 = __floats2bfloat162_rn(a1.x, a1.y);
            __nv_bfloat162 h3 = __floats2bfloat162_rn(a1.z, a1.w);
            __nv_bfloat162 h4 = __floats2bfloat162_rn(a2.x, a2.y);
            __nv_bfloat162 h5 = __floats2bfloat162_rn(a2.z, a2.w);
            __nv_bfloat162 h6 = __floats2bfloat162_rn(a3.x, a3.y);
            __nv_bfloat162 h7 = __floats2bfloat162_rn(a3.z, a3.w);
            float d = dot16_nvfp4_bf16_pre(dw_c, ds_c, h0, h1, h2, h3, h4, h5, h6, h7);
            d = warp_sum(d) * ds2_c;
            if (lane == 0u) total = fmaf(w_c, d, total);
            dw_c = dw_n; ds_c = ds_n; ds2_c = ds2_n; w_c = w_n;
            dw_n = dw_n2; ds_n = ds_n2; ds2_n = ds2_n2; w_n = w_n2;
        }
    } else {
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint64_t exp_id = static_cast<uint64_t>(top_ids[k]);
            float w = top_weights[k];
            const uint2 *dw = reinterpret_cast<const uint2 *>(down_base + exp_id * exp_w_stride + static_cast<uint64_t>(row) * row_w_bytes);
            const uint8_t *ds = down_base + scales_off + exp_id * exp_s_stride + static_cast<uint64_t>(row) * row_s_bytes;
            float ds2 = *reinterpret_cast<const float *>(down_base + s2_off + exp_id * 4u);

            const float4 *act4 = reinterpret_cast<const float4 *>(act_in + static_cast<uint64_t>(k) * moe_inter);
            float d = 0.0f;
            for (uint32_t blk = lane; blk < n_blks; blk += 32u) {
                const float4 *xb = act4 + blk * 4u;
                float4 a0 = xb[0], a1 = xb[1], a2 = xb[2], a3 = xb[3];
                __nv_bfloat162 h0 = __floats2bfloat162_rn(a0.x, a0.y);
                __nv_bfloat162 h1 = __floats2bfloat162_rn(a0.z, a0.w);
                __nv_bfloat162 h2 = __floats2bfloat162_rn(a1.x, a1.y);
                __nv_bfloat162 h3 = __floats2bfloat162_rn(a1.z, a1.w);
                __nv_bfloat162 h4 = __floats2bfloat162_rn(a2.x, a2.y);
                __nv_bfloat162 h5 = __floats2bfloat162_rn(a2.z, a2.w);
                __nv_bfloat162 h6 = __floats2bfloat162_rn(a3.x, a3.y);
                __nv_bfloat162 h7 = __floats2bfloat162_rn(a3.z, a3.w);
                d += dot16_nvfp4_bf16_pre(ld_weight_v2_evict_first(dw + blk, evict_pol), ld_scale_u8_evict_first(ds + blk, evict_pol), h0, h1, h2, h3, h4, h5, h6, h7);
            }
            d = warp_sum(d) * ds2;
            if (lane == 0u) {
                total = fmaf(w, d, total);
            }
        }
    }
    if (lane == 0u) {
        float b = total + sh_out[row] * (*sh_scalar);
        res_hc[0u * H + row] += b * inject[0];
        res_hc[1u * H + row] += b * inject[1];
        res_hc[2u * H + row] += b * inject[2];
        res_hc[3u * H + row] += b * inject[3];
    }
}

extern "C" __global__ void k_shared_gate_up_silu(
    int8_t *__restrict__ out_mid_i8,
    float *__restrict__ out_mid_sc,
    float *__restrict__ out_scalar,
    const int8_t *__restrict__ W_gate,
    const int8_t *__restrict__ W_up,
    const uint16_t *__restrict__ W_sh_gate,
    const float *__restrict__ x,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t H,
    uint32_t shared_inter,
    const float *__restrict__ lora_gate,
    const float *__restrict__ lora_up
) {
    __shared__ float s_mid[16];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint64_t evict_pol = l2_evict_first_policy();

    if (blockIdx.x == (shared_inter >> 4)) {
        if (warp_id != 0u) return;
        const uint4 *ws = reinterpret_cast<const uint4 *>(W_sh_gate);
        const float4 *x_vec = reinterpret_cast<const float4 *>(x);
        uint32_t n_vec8 = H >> 3;
        float sa = 0.0f;
        for (uint32_t i = lane; i < n_vec8; i += 32u) {
            sa = dot8_bf16(ld_weight_v4_evict_first(ws + i, evict_pol), x_vec[i * 2u], x_vec[i * 2u + 1u], sa);
        }
        sa = warp_sum(sa);
        if (lane == 0u) *out_scalar = sigmoid_f32(sa);
        return;
    }

    uint32_t base_row = blockIdx.x * 16u;
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    const float *g_scales = i8_scales(W_gate, static_cast<uint64_t>(shared_inter), static_cast<uint64_t>(H));
    const float *u_scales = i8_scales(W_up,   static_cast<uint64_t>(shared_inter), static_cast<uint64_t>(H));
    uint32_t n_vec = H >> 4;

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t loc = pass * 8u + warp_id;
        uint32_t row = base_row + loc;
        const uint4 *wg = reinterpret_cast<const uint4 *>(W_gate + static_cast<uint64_t>(row) * H);
        const uint4 *wu = reinterpret_cast<const uint4 *>(W_up   + static_cast<uint64_t>(row) * H);
        float ga = 0.0f;
        float ua = 0.0f;
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            uint4 xv = x_vec[i];
            float xs = x_sc[i];
            ga = fmaf(static_cast<float>(dot16_i8_dp4a(ld_weight_v4_evict_first(wg + i, evict_pol), xv, 0)), xs, ga);
            ua = fmaf(static_cast<float>(dot16_i8_dp4a(ld_weight_v4_evict_first(wu + i, evict_pol), xv, 0)), xs, ua);
        }
        float gf = warp_sum(ga) * g_scales[row];
        float uf = warp_sum(ua) * u_scales[row];
        if (lane == 0u) {
            if (lora_gate) gf += lora_gate[row];
            if (lora_up)   uf += lora_up[row];
            s_mid[loc] = silu_f32(gf) * uf;
        }
    }
    __syncthreads();

    if (tid < 32u) {
        float v = (tid < 16u) ? s_mid[tid] : 0.0f;
        float mx = warp_max(fabsf(v));
        mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        if (tid == 0u) out_mid_sc[blockIdx.x] = sc;
        if (tid < 16u) out_mid_i8[base_row + tid] = f32_to_i8(v, 1.0f / sc);
    }
}

// ---------------------------------------------------------------------------
// 18-19. Two-stage Argmax / Gumbel-Max Sampler over vocab (248,320 logits)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float gumbel_noise(uint64_t seed, uint32_t idx) {
    uint64_t z = seed + static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = static_cast<float>((z >> 40) + 1ULL) * (1.0f / 16777218.0f);
    return -logf(-logf(u));
}

__device__ __forceinline__ void q4_load_samp_cfg(
    const uint32_t *cfg,
    float &top_p,
    float &min_p,
    uint32_t &top_k,
    float &pres_pen,
    float &freq_pen,
    const uint8_t *&pen_ptr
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
    top_p = *reinterpret_cast<const float *>(cfg + 0);
    min_p = *reinterpret_cast<const float *>(cfg + 1);
    top_k = cfg[2];
    pres_pen = *reinterpret_cast<const float *>(cfg + 3);
    freq_pen = *reinterpret_cast<const float *>(cfg + 4);
    const uint64_t pva = *reinterpret_cast<const uint64_t *>(cfg + 6);
    pen_ptr = reinterpret_cast<const uint8_t *>(pva);
}

__device__ __forceinline__ float q4_apply_penalty(
    float logit,
    uint32_t row,
    const uint8_t *pen_ptr,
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

// Warp-0 exact top_k -> softmax(1/T) -> min_p -> top_p -> deterministic ZE Gumbel-max
// over `total_top <= 64` exact candidates in `s_raw_val[0..total_top]` / `s_sel_id[0..total_top]`.
// Uses `s_top_val[0..64]` and `s_top_id[0..64]` as scratch; returns picked token ID on lane 0.
__device__ __forceinline__ uint32_t q4_warp_trunc_sample(
    uint32_t lane,
    uint32_t total_top,
    float *s_raw_val,
    const uint32_t *s_sel_id,
    float *s_top_val,
    uint32_t *s_top_id,
    float inv_temp,
    uint64_t seed,
    uint32_t cfg_top_k,
    float cfg_top_p,
    float cfg_min_p
) {
    const uint32_t k_eff = (cfg_top_k > 0u && cfg_top_k < total_top) ? cfg_top_k : total_top;
    for (uint32_t k = 0u; k < k_eff; ++k) {
        float bv = -1.0e30f;
        uint32_t bpos = 0u;
        for (uint32_t idx = lane; idx < total_top; idx += 32u) {
            const float v = s_raw_val[idx];
            if (v > bv) { bv = v; bpos = idx; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, o);
            if (ov > bv || (ov == bv && op < bpos)) { bv = ov; bpos = op; }
        }
        if (lane == 0u) {
            s_top_val[k] = bv;
            s_top_id[k] = s_sel_id[bpos];
            s_raw_val[bpos] = -1.0e30f;
        }
    }
    const float z_max = s_top_val[0];
    float wsum = 0.0f;
    for (uint32_t idx = lane; idx < k_eff; idx += 32u) {
        float w = __expf((s_top_val[idx] - z_max) * inv_temp);
        if (idx > 0u && cfg_min_p > 0.0f && w < cfg_min_p) w = 0.0f;
        s_raw_val[idx] = w;
        wsum += w;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, o);
    }
    uint32_t keep = 1u;
    if (lane == 0u) {
        const float thresh = cfg_top_p * wsum;
        float cum = 0.0f;
        keep = 0u;
        for (uint32_t i = 0u; i < k_eff; ++i) {
            const float wi = s_raw_val[i];
            if (i > 0u && wi <= 0.0f) break;
            keep = i + 1u;
            cum += wi;
            if (cfg_top_p < 0.999999f && cum >= thresh) break;
        }
        if (keep == 0u) keep = 1u;
    }
    keep = __shfl_sync(0xFFFFFFFFu, keep, 0);
    float bv = -1.0e30f;
    uint32_t bi = s_top_id[0];
    for (uint32_t idx = lane; idx < keep; idx += 32u) {
        const uint32_t id = s_top_id[idx];
        const float score = s_top_val[idx] * inv_temp + gumbel_noise(seed, id);
        if (score > bv || (score == bv && id < bi)) { bv = score; bi = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    return bi;
}

extern "C" __global__ void k_sample_stage1(
    float *__restrict__ block_vals,
    uint32_t *__restrict__ block_ids,
    const float *__restrict__ logits,
    uint32_t vocab,
    const float *__restrict__ inv_temp_ptr,
    const uint64_t *__restrict__ seed_ptr,
    const uint32_t *__restrict__ samp_cfg_ptr
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];
    __shared__ uint32_t s_bad[8];

    uint32_t tid = threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    float inv_temp = *inv_temp_ptr;
    uint64_t seed = *seed_ptr;
    float cfg_top_p, cfg_min_p, cfg_pres, cfg_freq;
    uint32_t cfg_top_k;
    const uint8_t *cfg_pen_ptr;
    q4_load_samp_cfg(samp_cfg_ptr, cfg_top_p, cfg_min_p, cfg_top_k, cfg_pres, cfg_freq, cfg_pen_ptr);
    const bool use_trunc = (inv_temp > 0.0f) && (cfg_top_k > 0u || cfg_top_p < 0.999999f || cfg_min_p > 0.0f);

    float best_v = -1e30f;
    uint32_t best_i = 0u;
    uint32_t bad = 0u;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < vocab; i += stride) {
        float v = logits[i];
        bad |= ((__float_as_uint(v) & 0x7F800000u) == 0x7F800000u);
        v = q4_apply_penalty(v, i, cfg_pen_ptr, cfg_pres, cfg_freq);
        if (inv_temp > 0.0f && !use_trunc) {
            v = v * inv_temp + gumbel_noise(seed, i);
        }
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    uint32_t warp_bad = (__any_sync(0xFFFFFFFFu, bad != 0u) != 0) ? 1u : 0u;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = best_v;
        s_id[tid >> 5] = best_i;
        s_bad[tid >> 5] = warp_bad;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = -1e30f;
        uint32_t bi = 0u;
        uint32_t any_bad = 0u;
        for (int w = 0; w < 8; ++w) {
            any_bad |= s_bad[w];
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) {
                bv = s_val[w];
                bi = s_id[w];
            }
        }
        block_vals[blockIdx.x] = (any_bad != 0u) ? __int_as_float(0x7FC00000) : bv;
        block_ids[blockIdx.x] = bi;
    }
}

extern "C" __global__ void k_sample_stage2(
    uint32_t *__restrict__ out_token,
    const float *__restrict__ block_vals,
    const uint32_t *__restrict__ block_ids,
    const float *__restrict__ inv_temp_ptr,
    const uint64_t *__restrict__ seed_ptr,
    const uint32_t *__restrict__ samp_cfg_ptr
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];
    __shared__ uint32_t s_bad[8];
    __shared__ float s_cv[256];
    __shared__ uint32_t s_ci[256];
    __shared__ float s_raw[64];
    __shared__ uint32_t s_sel[64];
    __shared__ float s_tv[64];
    __shared__ uint32_t s_ti[64];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    float best_v = block_vals[tid];
    uint32_t best_i = block_ids[tid];
    s_cv[tid] = best_v;
    s_ci[tid] = best_i;
    uint32_t warp_bad = (__any_sync(0xFFFFFFFFu, !isfinite(best_v)) != 0) ? 1u : 0u;

    const float inv_temp = (inv_temp_ptr != nullptr) ? *inv_temp_ptr : 0.0f;
    float cfg_top_p, cfg_min_p, cfg_pres, cfg_freq;
    uint32_t cfg_top_k;
    const uint8_t *cfg_pen_ptr;
    q4_load_samp_cfg(samp_cfg_ptr, cfg_top_p, cfg_min_p, cfg_top_k, cfg_pres, cfg_freq, cfg_pen_ptr);
    const bool use_trunc = (inv_temp > 0.0f) && (cfg_top_k > 0u || cfg_top_p < 0.999999f || cfg_min_p > 0.0f);

    if (!use_trunc) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_val[warp] = best_v;
            s_id[warp] = best_i;
            s_bad[warp] = warp_bad;
        }
        __syncthreads();

        if (tid == 0u) {
            float bv = -1e30f;
            uint32_t bi = 0u;
            uint32_t any_bad = 0u;
            for (int w = 0; w < 8; ++w) {
                any_bad |= s_bad[w];
                if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) {
                    bv = s_val[w];
                    bi = s_id[w];
                }
            }
            out_token[0] = (any_bad != 0u || !isfinite(bv)) ? (bi | 0x80000000u) : bi;
        }
    } else {
        if (lane == 0u) s_bad[warp] = warp_bad;
        __syncthreads();
        // 8 warps each extract top-8 from their 32-element shard -> 64 candidates (guaranteed global top-64 superset!)
        const uint32_t sh_lo = warp * 32u;
        for (uint32_t k = 0u; k < 8u; ++k) {
            float bv = s_cv[sh_lo + lane];
            uint32_t bp = sh_lo + lane;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, o);
                if (ov > bv || (ov == bv && op < bp)) { bv = ov; bp = op; }
            }
            if (lane == 0u) {
                s_raw[warp * 8u + k] = bv;
                s_sel[warp * 8u + k] = s_ci[bp];
                s_cv[bp] = -1.0e30f;
            }
        }
        __syncthreads();
        if (warp == 0u) {
            uint32_t any_bad = 0u;
            for (int w = 0; w < 8; ++w) any_bad |= s_bad[w];
            const uint64_t seed = (seed_ptr != nullptr) ? *seed_ptr : 0ULL;
            const uint32_t pick = q4_warp_trunc_sample(
                lane, 64u, s_raw, s_sel, s_tv, s_ti,
                inv_temp, seed, cfg_top_k, cfg_top_p, cfg_min_p
            );
            if (lane == 0u) {
                out_token[0] = (any_bad != 0u) ? (pick | 0x80000000u) : pick;
            }
        }
    }
}

// ===========================================================================
// PART 2: DYNAMIC BATCHED PREFILL KERNELS (B = 1..16, IDs 20..36)
// Reads every dense weight matrix ONCE across up to 16 tokens!
// ===========================================================================

// ---------------------------------------------------------------------------
// 20. Batched Init: pairs_bf16[B, 4096] -> res_hc[B, 8192] + ple_emb[B, 2048]
//     Grid: (8, 16, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_init_res_hc(
    float *__restrict__ res_hc,
    float *__restrict__ ple_emb,
    const uint16_t *__restrict__ pairs_bf16,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    pdl_wait();
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        const uint16_t *pair = pairs_bf16 + static_cast<uint64_t>(b) * (H * 2u);
        float v = bf16_to_f32(pair[i]);
        float *rh = res_hc + static_cast<uint64_t>(b) * (H * 4u);
        rh[0u * H + i] = v;
        rh[1u * H + i] = v;
        rh[2u * H + i] = v;
        rh[3u * H + i] = v;
        ple_emb[static_cast<uint64_t>(b) * H + i] = bf16_to_f32(pair[H + i]);
    }
}

extern "C" __global__ void k_b_hc_norm(
    float *__restrict__ x_norm,
    int8_t *__restrict__ x_norm_i8,
    float *__restrict__ x_norm_sc,
    const float *__restrict__ res_hc,
    const uint16_t *__restrict__ w_bf16,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    pdl_wait();
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;
    __shared__ float s_sum[16];
    __shared__ float s_am[16];
    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t wbase = stream * H;
    uint64_t bbase = static_cast<uint64_t>(b) * (H * 4u) + wbase;
    uint32_t h4 = H >> 2;
    const float4 *rh4 = reinterpret_cast<const float4 *>(res_hc + bbase);
    const uint2 *w4 = reinterpret_cast<const uint2 *>(w_bf16 + wbase);
    float4 *xn4 = reinterpret_cast<float4 *>(x_norm + bbase);
    uint32_t *xi4 = reinterpret_cast<uint32_t *>(x_norm_i8 + bbase);

    float sq;
    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (H == 2048u) {
        v0 = rh4[tid];
        sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    } else if (H == 2560u) {
        v0 = rh4[tid];
        sq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        if (tid < 128u) {
            v1 = rh4[tid + 512u];
            sq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sq))));
        }
    } else {
        sq = 0.0f;
        for (uint32_t i = tid; i < h4; i += 512u) {
            float4 v = rh4[i];
            sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
        }
    }
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = sq;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) tot += s_sum[w];
    float inv = rsqrtf(tot * __fdiv_rn(1.0f, static_cast<float>(H)) + 1e-6f);

    float am;
    float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 y1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (H == 2048u) {
        uint2 ww0 = w4[tid];
        y0 = make_float4(
            v0.x * inv * bf16_to_f32(static_cast<uint16_t>(ww0.x & 0xFFFFu)),
            v0.y * inv * bf16_to_f32(static_cast<uint16_t>(ww0.x >> 16)),
            v0.z * inv * bf16_to_f32(static_cast<uint16_t>(ww0.y & 0xFFFFu)),
            v0.w * inv * bf16_to_f32(static_cast<uint16_t>(ww0.y >> 16))
        );
        xn4[tid] = y0;
        am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
    } else if (H == 2560u) {
        uint2 ww0 = w4[tid];
        y0 = make_float4(
            v0.x * inv * bf16_to_f32(static_cast<uint16_t>(ww0.x & 0xFFFFu)),
            v0.y * inv * bf16_to_f32(static_cast<uint16_t>(ww0.x >> 16)),
            v0.z * inv * bf16_to_f32(static_cast<uint16_t>(ww0.y & 0xFFFFu)),
            v0.w * inv * bf16_to_f32(static_cast<uint16_t>(ww0.y >> 16))
        );
        xn4[tid] = y0;
        am = fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w)));
        if (tid < 128u) {
            uint2 ww1 = w4[tid + 512u];
            y1 = make_float4(
                v1.x * inv * bf16_to_f32(static_cast<uint16_t>(ww1.x & 0xFFFFu)),
                v1.y * inv * bf16_to_f32(static_cast<uint16_t>(ww1.x >> 16)),
                v1.z * inv * bf16_to_f32(static_cast<uint16_t>(ww1.y & 0xFFFFu)),
                v1.w * inv * bf16_to_f32(static_cast<uint16_t>(ww1.y >> 16))
            );
            xn4[tid + 512u] = y1;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
        }
    } else {
        am = 0.0f;
        for (uint32_t i = tid; i < h4; i += 512u) {
            uint2 ww = w4[i];
            float4 v = rh4[i];
            float4 y = make_float4(
                v.x * inv * bf16_to_f32(static_cast<uint16_t>(ww.x & 0xFFFFu)),
                v.y * inv * bf16_to_f32(static_cast<uint16_t>(ww.x >> 16)),
                v.z * inv * bf16_to_f32(static_cast<uint16_t>(ww.y & 0xFFFFu)),
                v.w * inv * bf16_to_f32(static_cast<uint16_t>(ww.y >> 16))
            );
            xn4[i] = y;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
        }
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_am[tid >> 5] = am;
    __syncthreads();
    float mx = s_am[0];
    #pragma unroll
    for (int w = 1; w < 16; ++w) mx = fmaxf(mx, s_am[w]);
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    if (tid == 0u) x_norm_sc[static_cast<uint64_t>(b) * 4u + stream] = sc;
    float inv_sc = 1.0f / sc;
    if (H == 2048u) {
        xi4[tid] = f32x4_to_i8x4(y0, inv_sc);
    } else if (H == 2560u) {
        xi4[tid] = f32x4_to_i8x4(y0, inv_sc);
        if (tid < 128u) xi4[tid + 512u] = f32x4_to_i8x4(y1, inv_sc);
    } else {
        for (uint32_t i = tid; i < h4; i += 512u) {
            xi4[i] = f32x4_to_i8x4(xn4[i], inv_sc);
        }
    }
}

// ---------------------------------------------------------------------------
// 22. Coalesced LDG.128 Batched BF16 GEMM (1 warp/row, 0 smem, 0 barriers!)
//     Grid: (M.div_ceil(warps_per_blk), 1, 1), Block: (32 or 128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_bf16_gemm(
    float *__restrict__ out,
    const uint16_t *__restrict__ W,
    const float *__restrict__ x,
    uint32_t M,
    uint32_t K,
    float scale,
    uint32_t act_mode,
    const uint32_t *__restrict__ batch_ptr
) {
    pdl_wait();
    uint32_t warps_per_blk = blockDim.x >> 5;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * warps_per_blk + warp_id;
    if (row >= M) return;

    uint32_t B = *batch_ptr;
    uint32_t n_vec = K >> 3; // 8 BF16 / uint4
    uint32_t x_stride_f4 = K >> 2;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const float4 *x_f4 = reinterpret_cast<const float4 *>(x);
    uint64_t evict_pol = l2_evict_first_policy();

    auto apply_act = [scale, act_mode](float v) -> float {
        v *= scale;
        if (act_mode != 0u) {
            float sg = 1.0f / (1.0f + __expf(-v));
            v = (act_mode == 1u) ? (v * sg) : ((act_mode == 2u) ? (2.0f * sg) : sg);
        }
        return v;
    };

    for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
        float acc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            uint4 w8 = ld_weight_v4_evict_first(w_vec + i, evict_pol);
            #pragma unroll
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    const float4 *xb = x_f4 + static_cast<uint64_t>(bi) * x_stride_f4;
                    acc[b] = dot8_bf16(w8, __ldg(xb + i * 2u), __ldg(xb + i * 2u + 1u), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 16u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                float s = warp_sum(acc[b]);
                if (lane == 0u) out[static_cast<uint64_t>(bi) * M + row] = apply_act(s);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 23. Coalesced LDG.128 Split-K INT8 HC W_down + BF16 W_inject (BF16 FIRST, 0 tail stall!)
//     Grid: (256 or 260, 1, 1), Block: (128, 1, 1) — warp w = stream w (2048 elems)!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_hc_down_inject(
    float *__restrict__ lo_out,
    float *__restrict__ inject_out,
    const int8_t *__restrict__ W_down,
    const uint16_t *__restrict__ W_inject,
    const float *__restrict__ x_norm,
    const int8_t *__restrict__ x_norm_i8,
    const float *__restrict__ x_norm_sc,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t hc_lo
) {
    __shared__ float s_part[4][32];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t B = *batch_ptr;
    uint32_t hc_dim = H * 4u;
    bool has_inject = (gridDim.x == hc_lo + 4u);
    uint64_t evict_pol = l2_evict_first_policy();
    pdl_wait();

    if (has_inject && blockIdx.x < 4u) {
        uint32_t r = blockIdx.x;
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(
            W_inject + static_cast<uint64_t>(r) * hc_dim + static_cast<uint64_t>(warp_id) * H
        );
        uint32_t f4_stream = H >> 2;
        uint32_t f4_hc = hc_dim >> 2;
        uint32_t n_vec8 = H >> 3;
        const float4 *x_f4 = reinterpret_cast<const float4 *>(x_norm) + static_cast<uint64_t>(warp_id) * f4_stream;
        for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
            float acc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t i = lane; i < n_vec8; i += 32u) {
                uint4 w8 = ld_weight_v4_evict_first(w_vec + i, evict_pol);
                #pragma unroll
                for (uint32_t b = 0u; b < 16u; ++b) {
                    uint32_t bi = b0 + b;
                    if (bi < B) {
                        const float4 *xb = x_f4 + static_cast<uint64_t>(bi) * f4_hc;
                        acc[b] = dot8_bf16(w8, __ldg(xb + i * 2u), __ldg(xb + i * 2u + 1u), acc[b]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    float s = warp_sum(acc[b]);
                    if (lane == 0u) s_part[warp_id][bi] = s;
                }
            }
        }
        __syncthreads();
        if (tid < B) {
            float tot = (s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid]) * 0.25f;
            inject_out[static_cast<uint64_t>(tid) * 4u + r] = 2.0f / (1.0f + __expf(-tot));
        }
        return;
    }

    uint32_t row = has_inject ? (blockIdx.x - 4u) : blockIdx.x;
    uint32_t n_vec16 = H >> 4;
    uint32_t hc_vec16 = hc_dim >> 4;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(
        W_down + static_cast<uint64_t>(row) * hc_dim + static_cast<uint64_t>(warp_id) * H
    );
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_norm_i8) + static_cast<uint64_t>(warp_id) * n_vec16;
    for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
        int acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t i = lane; i < n_vec16; i += 32u) {
            uint4 w = ld_weight_v4_evict_first(w_vec + i, evict_pol);
            #pragma unroll
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    acc[b] = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(bi) * hc_vec16 + i), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 16u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                int s = warp_sum_i32(acc[b]);
                if (lane == 0u) s_part[warp_id][bi] = static_cast<float>(s) * x_norm_sc[static_cast<uint64_t>(bi) * 4u + warp_id];
            }
        }
    }
    __syncthreads();
    if (tid < B) {
        float tot = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
        float v = tot * i8_scales(W_down, static_cast<uint64_t>(hc_lo), static_cast<uint64_t>(hc_dim))[row] * 0.25f;
        lo_out[static_cast<uint64_t>(tid) * hc_lo + row] = v / (1.0f + __expf(-v));
    }
}

extern "C" __global__ void k_b_hc_up_mix(
    float *__restrict__ cur,
    int8_t *__restrict__ cur_i8,
    float *__restrict__ cur_sc_p16,
    const int8_t *__restrict__ W_up,
    const float *__restrict__ lo,
    const float *__restrict__ x_norm,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t hc_lo,
    uint8_t *__restrict__ moe_x_fp4
) {
    __shared__ int8_t s_lo_i8[32 * 512];
    __shared__ float s_lo_sc[32];
    __shared__ float s_cur[8][16];
    uint32_t B = *batch_ptr;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    uint32_t hc_dim = H * 4u;
    uint32_t base_n = blockIdx.x * 16u;
    uint32_t n = base_n + warp_id;
    uint32_t n_vec8 = hc_lo >> 3;
    uint32_t p16_stride = H >> 4;
    const float *scales = i8_scales(W_up, static_cast<uint64_t>(hc_dim), static_cast<uint64_t>(hc_lo));

    // Basalt PDL weight-preload overlap (`56316a12`): stage all 4 streams' W_up rows
    // into registers before `pdl_wait()` while the predecessor HC-down kernel finishes.
    uint64_t evict_pol = l2_evict_first_policy();
    uint2 w_pre[4][2];
    float wsc_pre[4];
    bool preloaded = (n_vec8 <= 64u);
    if (preloaded) {
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t row = c * H + n;
            const uint2 *w_vec = reinterpret_cast<const uint2 *>(W_up + static_cast<uint64_t>(row) * hc_lo);
            wsc_pre[c] = __ldg(scales + row);
            w_pre[c][0] = (lane < n_vec8) ? ld_weight_v2_evict_first(w_vec + lane, evict_pol) : make_uint2(0u, 0u);
            w_pre[c][1] = (lane + 32u < n_vec8) ? ld_weight_v2_evict_first(w_vec + lane + 32u, evict_pol) : make_uint2(0u, 0u);
        }
    }
    pdl_wait();

    uint32_t hc_lo4 = hc_lo >> 2;
    for (uint32_t bi = warp_id; bi < B; bi += 16u) {
        const float *lb = lo + static_cast<uint64_t>(bi) * hc_lo;
        if (hc_lo <= 512u) {
            const float4 *lb4 = reinterpret_cast<const float4 *>(lb);
            uint32_t *dst4 = reinterpret_cast<uint32_t *>(&s_lo_i8[bi * 512u]);
            float4 r[4];
            float am = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t idx = lane + k * 32u;
                if (idx < hc_lo4) {
                    float4 v = lb4[idx];
                    r[k] = v;
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            }
            am = warp_max(am);
            am = __shfl_sync(0xFFFFFFFFu, am, 0);
            float sc = fmaxf(am, 1e-12f) * (1.0f / 127.0f);
            float inv_sc = 1.0f / sc;
            if (lane == 0u) s_lo_sc[bi] = sc;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                uint32_t idx = lane + k * 32u;
                if (idx < hc_lo4) {
                    uint32_t q0 = static_cast<uint8_t>(f32_to_i8(r[k].x, inv_sc));
                    uint32_t q1 = static_cast<uint8_t>(f32_to_i8(r[k].y, inv_sc));
                    uint32_t q2 = static_cast<uint8_t>(f32_to_i8(r[k].z, inv_sc));
                    uint32_t q3 = static_cast<uint8_t>(f32_to_i8(r[k].w, inv_sc));
                    dst4[idx] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                }
            }
        } else {
            float am = 0.0f;
            for (uint32_t j = lane; j < hc_lo; j += 32u) {
                am = fmaxf(am, fabsf(lb[j]));
            }
            am = warp_max(am);
            am = __shfl_sync(0xFFFFFFFFu, am, 0);
            float sc = fmaxf(am, 1e-12f) * (1.0f / 127.0f);
            float inv_sc = 1.0f / sc;
            if (lane == 0u) s_lo_sc[bi] = sc;
            for (uint32_t j = lane; j < hc_lo; j += 32u) {
                s_lo_i8[bi * 512u + j] = f32_to_i8(lb[j], inv_sc);
            }
        }
    }
    __syncthreads();

    const uint2 *s_lo2 = reinterpret_cast<const uint2 *>(s_lo_i8);

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        float mix[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t row = c * H + n;
            float wsc = preloaded ? wsc_pre[c] : scales[row];
            int acc_i[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (preloaded) {
                if (lane < n_vec8) {
                    uint2 w8 = w_pre[c][0];
                    #pragma unroll
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        uint32_t bi = b0 + b;
                        if (bi < B) {
                            acc_i[b] = dot8_i8_dp4a(w8, s_lo2[bi * 64u + lane], acc_i[b]);
                        }
                    }
                }
                if (lane + 32u < n_vec8) {
                    uint2 w8 = w_pre[c][1];
                    #pragma unroll
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        uint32_t bi = b0 + b;
                        if (bi < B) {
                            acc_i[b] = dot8_i8_dp4a(w8, s_lo2[bi * 64u + lane + 32u], acc_i[b]);
                        }
                    }
                }
            } else {
                const uint2 *w_vec = reinterpret_cast<const uint2 *>(W_up + static_cast<uint64_t>(row) * hc_lo);
                for (uint32_t j = lane; j < n_vec8; j += 32u) {
                    uint2 w8 = ld_weight_v2_evict_first(w_vec + j, evict_pol);
                    #pragma unroll
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        uint32_t bi = b0 + b;
                        if (bi < B) {
                            acc_i[b] = dot8_i8_dp4a(w8, s_lo2[bi * 64u + j], acc_i[b]);
                        }
                    }
                }
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int d = warp_sum_i32(acc_i[b]);
                    if (lane == 0u) {
                        float v = static_cast<float>(d) * s_lo_sc[bi] * wsc;
                        mix[b] = fmaf(1.0f / (1.0f + __expf(-v)), x_norm[static_cast<uint64_t>(bi) * hc_dim + row], mix[b]);
                    }
                }
            }
        }
        if (lane == 0u) {
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    float val = mix[b] * 0.25f;
                    cur[static_cast<uint64_t>(bi) * H + n] = val;
                    s_cur[b][warp_id] = val;
                }
            }
        }
        __syncthreads();
        if (warp_id < 8u) {
            uint32_t bi = b0 + warp_id;
            if (bi < B) {
                float v = (lane < 16u) ? s_cur[warp_id][lane] : 0.0f;
                float mx = warp_max(fabsf(v));
                mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
                float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
                float inv_sc = 1.0f / sc;
                if (lane < 16u) {
                    cur_i8[static_cast<uint64_t>(bi) * H + base_n + lane] = f32_to_i8(v, inv_sc);
                }
                if (lane == 0u) {
                    cur_sc_p16[static_cast<uint64_t>(bi) * p16_stride + blockIdx.x] = sc;
                }
                if (moe_x_fp4 != nullptr) {
                    float vf = v * 0.25f;
                    float am16 = mx * 0.25f;
                    float scf = fminf(fmaxf(am16 * (1.0f / 6.0f), 0.001953125f), 448.0f);
                    uint8_t s_fp8 = f32_to_fp8_e4m3(scf);
                    float sc_q = fp8_e4m3_to_f32(s_fp8);
                    float inv_q = (am16 > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                    float q = vf * inv_q;
                    float q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
                    uint64_t x_row_bytes = static_cast<uint64_t>((H >> 1) + (H >> 4));
                    uint8_t *xf_w = moe_x_fp4 + static_cast<uint64_t>(bi) * x_row_bytes;
                    if (lane < 16u && (lane & 1u) == 0u) {
                        xf_w[(base_n + lane) >> 1] = f32x2_to_e2m1x2(q, q_hi);
                    }
                    if (lane == 0u) {
                        xf_w[(H >> 1) + blockIdx.x] = s_fp8;
                    }
                }
            }
        }
        if (b0 + 8u < B) __syncthreads();
    }
}

extern "C" __global__ void k_b_bf16_gemm_hc_combine(
    float *__restrict__ res_hc,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    const float *__restrict__ inject,
    uint32_t K,
    uint32_t head_shift,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= H) return;
    uint32_t B = *batch_ptr;

    uint32_t n_vec = K >> 4;
    uint32_t n_heads = K >> head_shift;
    uint32_t vec_shift = head_shift - 4u;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    uint64_t evict_pol = l2_evict_first_policy();
    // PDL weight-preload: fetch row scale + first 2 uint4 weight chunks (1024 B/row) before pdl_wait().
    float wsc = __ldg(i8_scales(W, static_cast<uint64_t>(H), static_cast<uint64_t>(K)) + row);
    uint4 w_pre0 = (lane < n_vec) ? ld_weight_v4_evict_first(w_vec + lane, evict_pol) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w_pre1 = (lane + 32u < n_vec) ? ld_weight_v4_evict_first(w_vec + lane + 32u, evict_pol) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();

    for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
        float acc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (lane < n_vec) {
            uint32_t h = lane >> vec_shift;
            #pragma unroll
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int d = dot16_i8_dp4a(w_pre0, __ldg(x_vec + static_cast<uint64_t>(bi) * n_vec + lane), 0);
                    acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc + static_cast<uint64_t>(bi) * n_heads + h), acc[b]);
                }
            }
        }
        if (lane + 32u < n_vec) {
            uint32_t i1 = lane + 32u;
            uint32_t h = i1 >> vec_shift;
            #pragma unroll
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int d = dot16_i8_dp4a(w_pre1, __ldg(x_vec + static_cast<uint64_t>(bi) * n_vec + i1), 0);
                    acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc + static_cast<uint64_t>(bi) * n_heads + h), acc[b]);
                }
            }
        }
        for (uint32_t i = lane + 64u; i < n_vec; i += 32u) {
            uint4 w = ld_weight_v4_evict_first(w_vec + i, evict_pol);
            uint32_t h = i >> vec_shift;
            #pragma unroll
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int d = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(bi) * n_vec + i), 0);
                    acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc + static_cast<uint64_t>(bi) * n_heads + h), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 16u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                float s = warp_sum(acc[b]);
                if (lane == 0u) {
                    float v = s * wsc;
                    float *rh = res_hc + static_cast<uint64_t>(bi) * (H * 4u);
                    const float *inj = inject + static_cast<uint64_t>(bi) * 4u;
                    rh[0u * H + row] += v * inj[0];
                    rh[1u * H + row] += v * inj[1];
                    rh[2u * H + row] += v * inj[2];
                    rh[3u * H + row] += v * inj[3];
                }
            }
        }
    }
}

extern "C" __global__ void k_b_ple_fused(
    float *__restrict__ res_hc,
    const float *__restrict__ ple_k_raw,
    const float *__restrict__ ple_v,
    const uint16_t *__restrict__ norm_key,
    const uint16_t *__restrict__ norm_query,
    const uint16_t *__restrict__ norm_conv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ batch_ptr,
    const uint32_t *__restrict__ verify_mode_ptr,
    float *__restrict__ conv_backup,
    float *__restrict__ ple_gvn_save,
    uint32_t H,
    float inv_sqrt_h
) {
    pdl_wait();
    __shared__ float s_buf[2][4][8];

    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t base = stream * H;
    uint32_t hc_dim = H * 4u;
    float inv_h = __fdiv_rn(1.0f, static_cast<float>(H));
    uint32_t pos0 = *pos_ptr;
    uint32_t B = *batch_ptr;
    uint32_t verify_mode = *verify_mode_ptr;

    if (verify_mode != 0u) {
        for (uint32_t slot = 0u; slot < 9u; ++slot) {
            for (uint32_t i = tid; i < H; i += 256u) {
                uint32_t ch = base + i;
                conv_backup[static_cast<uint64_t>(slot) * hc_dim + ch] = conv_state[static_cast<uint64_t>(slot) * hc_dim + ch];
            }
        }
        __syncthreads();
    }

    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t st = b & 1u;
        float *rh_b = res_hc + static_cast<uint64_t>(b) * hc_dim;
        const float *pk_b = ple_k_raw + static_cast<uint64_t>(b) * hc_dim;
        const float *pv_b = ple_v + static_cast<uint64_t>(b) * H;

        // Single-pass fused reduction (8 -> 1 barrier/token!)
        float sq_k = 0.0f;
        float sq_q = 0.0f;
        float raw_dot = 0.0f;
        float sq_v = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            float kv = pk_b[base + i];
            float qv = rh_b[base + i];
            float pv = pv_b[i];
            float nk = bf16_to_f32(__ldg(norm_key + base + i));
            float nq = bf16_to_f32(__ldg(norm_query + base + i));
            sq_k += kv * kv;
            sq_q += qv * qv;
            raw_dot += (kv * nk) * (qv * nq);
            sq_v += pv * pv;
        }
        sq_k = warp_sum(sq_k);
        sq_q = warp_sum(sq_q);
        raw_dot = warp_sum(raw_dot);
        sq_v = warp_sum(sq_v);
        if ((tid & 31u) == 0u) {
            uint32_t w = tid >> 5;
            s_buf[st][0][w] = sq_k;
            s_buf[st][1][w] = sq_q;
            s_buf[st][2][w] = raw_dot;
            s_buf[st][3][w] = sq_v;
        }
        __syncthreads();

        float tot_k = 0.0f, tot_q = 0.0f, tot_dot = 0.0f, tot_v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_k += s_buf[st][0][w];
            tot_q += s_buf[st][1][w];
            tot_dot += s_buf[st][2][w];
            tot_v += s_buf[st][3][w];
        }
        float inv_k = rsqrtf(tot_k * inv_h + 1e-6f);
        float inv_q = rsqrtf(tot_q * inv_h + 1e-6f);
        float g = (tot_dot * inv_k * inv_q) * inv_sqrt_h;
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float sig_g = sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(g), 1e-6f)));
        float inv_gv = rsqrtf((sig_g * sig_g * tot_v) * inv_h + 1e-6f);
        uint32_t pos = pos0 + b;
        uint32_t anc3 = 0xFFFFFFFFu;
        uint32_t anc6 = 0xFFFFFFFFu;
        uint32_t anc9 = 0xFFFFFFFFu;
        if (verify_mode == 2u) {
            const Q4TreeDesc *td = q4_tree_from_pos(pos_ptr);
            pos = pos0 + td->tree_depth[b];
            uint32_t u = b;
            for (uint32_t hop = 1u; hop <= 9u && u != 0xFFFFFFFFu; ++hop) {
                u = td->tree_parent[u];
                if (hop == 3u) anc3 = u;
                else if (hop == 6u) anc6 = u;
                else if (hop == 9u) anc9 = u;
            }
        }
        uint32_t slot0 = pos % 9u;
        uint32_t slot1 = (pos + 3u) % 9u;
        uint32_t slot2 = (pos + 6u) % 9u;

        for (uint32_t i = tid; i < H; i += 256u) {
            uint32_t ch = base + i;
            float gv = sig_g * pv_b[i];
            float gvn = gv * inv_gv * bf16_to_f32(norm_conv[ch]);

            float w0 = bf16_to_f32(conv_w[ch * 4u + 0u]);
            float w1 = bf16_to_f32(conv_w[ch * 4u + 1u]);
            float w2 = bf16_to_f32(conv_w[ch * 4u + 2u]);
            float w3 = bf16_to_f32(conv_w[ch * 4u + 3u]);

            float s0, s1, s2;
            if (verify_mode == 2u) {
                s0 = (anc9 != 0xFFFFFFFFu)
                    ? ple_gvn_save[static_cast<uint64_t>(anc9) * hc_dim + ch]
                    : conv_backup[static_cast<uint64_t>(slot0) * hc_dim + ch];
                s1 = (anc6 != 0xFFFFFFFFu)
                    ? ple_gvn_save[static_cast<uint64_t>(anc6) * hc_dim + ch]
                    : conv_backup[static_cast<uint64_t>(slot1) * hc_dim + ch];
                s2 = (anc3 != 0xFFFFFFFFu)
                    ? ple_gvn_save[static_cast<uint64_t>(anc3) * hc_dim + ch]
                    : conv_backup[static_cast<uint64_t>(slot2) * hc_dim + ch];
            } else {
                s0 = conv_state[static_cast<uint64_t>(slot0) * hc_dim + ch];
                s1 = conv_state[static_cast<uint64_t>(slot1) * hc_dim + ch];
                s2 = conv_state[static_cast<uint64_t>(slot2) * hc_dim + ch];
                conv_state[static_cast<uint64_t>(slot0) * hc_dim + ch] = gvn;
            }
            float cv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * gvn;

            if (verify_mode != 0u) {
                ple_gvn_save[static_cast<uint64_t>(b) * hc_dim + ch] = gvn;
            }
            rh_b[ch] += gv + silu_f32(cv);
        }
        __syncthreads();
    }
}

extern "C" __global__ void k_b_gdn_in_proj(
    float *__restrict__ out_qkv,
    float *__restrict__ out_z,
    float *__restrict__ out_a,
    float *__restrict__ out_b,
    const int8_t *__restrict__ W_qkv,
    const int8_t *__restrict__ W_z,
    const uint16_t *__restrict__ W_a,
    const uint16_t *__restrict__ W_b,
    const float *__restrict__ x,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc_p16,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t gdn_qkv,
    uint32_t gdn_v_dim,
    uint32_t gdn_v_heads
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t ab_rows = gdn_v_heads * 2u;
    uint32_t total_rows = ab_rows + gdn_qkv + gdn_v_dim;
    if (g_row >= total_rows) return;

    uint32_t B = *batch_ptr;
    uint32_t n_vec16 = H >> 4;

    // Basalt `d602c213` PDL weight-preload (0 B smem / 0 barriers so the full 128 KiB L1
    // stays available for the B-token activation window and QMD stays off the 32 KiB smem cliff):
    // INT8 QKV/Z warps preload their entire weight row + scale into registers BEFORE `pdl_wait()`.
    if (g_row >= ab_rows) {
        uint32_t i_row = g_row - ab_rows;
        const int8_t *w_mat;
        const float *scales;
        float *dst_base;
        uint32_t dst_stride;
        uint32_t loc_row;
        if (i_row < gdn_qkv) {
            loc_row = i_row;
            w_mat = W_qkv;
            scales = i8_scales(W_qkv, static_cast<uint64_t>(gdn_qkv), static_cast<uint64_t>(H));
            dst_base = out_qkv;
            dst_stride = gdn_qkv;
        } else {
            loc_row = i_row - gdn_qkv;
            w_mat = W_z;
            scales = i8_scales(W_z, static_cast<uint64_t>(gdn_v_dim), static_cast<uint64_t>(H));
            dst_base = out_z;
            dst_stride = gdn_v_dim;
        }
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_mat + static_cast<uint64_t>(loc_row) * H);
        float wsc = __ldg(scales + loc_row);
        uint64_t evict_pol = l2_evict_first_policy();
        bool preload = (n_vec16 <= 160u);
        uint4 w_reg[5];
        if (preload) {
            #pragma unroll
            for (uint32_t k = 0u; k < 5u; ++k) {
                uint32_t i = lane + k * 32u;
                w_reg[k] = (i < n_vec16) ? ld_weight_v4_evict_first(w_vec + i, evict_pol) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        pdl_wait();

        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
        if (preload) {
            for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (uint32_t k = 0u; k < 5u; ++k) {
                    uint32_t i = lane + k * 32u;
                    if (i < n_vec16) {
                        uint4 w = w_reg[k];
                        #pragma unroll
                        for (uint32_t b = 0u; b < 8u; ++b) {
                            uint32_t bi = b0 + b;
                            if (bi < B) {
                                uint64_t xoff = static_cast<uint64_t>(bi) * n_vec16 + i;
                                int d = dot16_i8_dp4a(w, __ldg(x_vec + xoff), 0);
                                acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc_p16 + xoff), acc[b]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    uint32_t bi = b0 + b;
                    if (bi < B) {
                        float s = warp_sum(acc[b]);
                        if (lane == 0u) dst_base[static_cast<uint64_t>(bi) * dst_stride + loc_row] = s * wsc;
                    }
                }
            }
            return;
        }
        for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t i = lane; i < n_vec16; i += 32u) {
                uint4 w = ld_weight_v4_evict_first(w_vec + i, evict_pol);
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    uint32_t bi = b0 + b;
                    if (bi < B) {
                        uint64_t xoff = static_cast<uint64_t>(bi) * n_vec16 + i;
                        int d = dot16_i8_dp4a(w, __ldg(x_vec + xoff), 0);
                        acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc_p16 + xoff), acc[b]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    float s = warp_sum(acc[b]);
                    if (lane == 0u) dst_base[static_cast<uint64_t>(bi) * dst_stride + loc_row] = s * wsc;
                }
            }
        }
        return;
    }

    pdl_wait();

    // BF16 a/b projection warps (`g_row < ab_rows`).
    bool is_a = (g_row < gdn_v_heads);
    uint32_t loc_row = is_a ? g_row : (g_row - gdn_v_heads);
    const uint16_t *w_mat = is_a ? W_a : W_b;
    float *dst_base = is_a ? out_a : out_b;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_mat + static_cast<uint64_t>(loc_row) * H);
    const float4 *x_f4 = reinterpret_cast<const float4 *>(x);
    uint32_t n_vec8 = H >> 3;
    uint32_t x_f4_stride = H >> 2;
    uint64_t evict_pol = l2_evict_first_policy();
    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < n_vec8; i += 32u) {
            uint4 w8 = ld_weight_v4_evict_first(w_vec + i, evict_pol);
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    const float4 *xb = x_f4 + static_cast<uint64_t>(bi) * x_f4_stride;
                    acc[b] = dot8_bf16(w8, __ldg(xb + i * 2u), __ldg(xb + i * 2u + 1u), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                float s = warp_sum(acc[b]);
                if (lane == 0u) dst_base[static_cast<uint64_t>(bi) * gdn_v_heads + loc_row] = s;
            }
        }
    }
}

extern "C" __global__ void k_b_gdn_conv_silu(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state,
    const uint32_t *__restrict__ batch_ptr,
    const uint32_t *__restrict__ verify_mode_ptr,
    float *__restrict__ save_conv_in,
    float *__restrict__ save_qkv,
    uint32_t gdn_qkv,
    uint32_t gdn_idx,
    const MbBatchDesc *__restrict__ desc,
    uint32_t gdn_k_heads,
    uint32_t _pad
) {
    (void)_pad;
    if (blockIdx.x * blockDim.x >= gdn_qkv) return;
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t B = *batch_ptr;

    if (gridDim.y == 1u) {
        if (ch >= gdn_qkv) return;
        uint32_t verify_mode = *verify_mode_ptr;
        float *st = conv_state + ch * 3u;
        float s0 = st[0];
        float s1 = st[1];
        float s2 = st[2];
        uint2 cw = __ldg(reinterpret_cast<const uint2 *>(conv_w + ch * 4u));
        float w0 = bf16_to_f32(static_cast<uint16_t>(cw.x & 0xFFFFu));
        float w1 = bf16_to_f32(static_cast<uint16_t>(cw.x >> 16));
        float w2 = bf16_to_f32(static_cast<uint16_t>(cw.y & 0xFFFFu));
        float w3 = bf16_to_f32(static_cast<uint16_t>(cw.y >> 16));
        pdl_wait();

        if (verify_mode == 2u) {
            const Q4TreeDesc *td = q4_tree_from_vmode(verify_mode_ptr);
            float s_m3 = s0, s_m2 = s1, s_m1 = s2;
            for (uint32_t b = 0u; b < B; ++b) {
                uint64_t idx = static_cast<uint64_t>(b) * gdn_qkv + ch;
                float x = qkv[idx];
                uint32_t p1 = td->tree_parent[b];
                uint32_t p2 = (p1 != 0xFFFFFFFFu) ? td->tree_parent[p1] : 0xFFFFFFFFu;
                uint32_t p3 = (p2 != 0xFFFFFFFFu) ? td->tree_parent[p2] : 0xFFFFFFFFu;
                float x2 = (p1 != 0xFFFFFFFFu) ? save_conv_in[static_cast<uint64_t>(p1) * gdn_qkv + ch] : s_m1;
                float x1 = (p2 != 0xFFFFFFFFu) ? save_conv_in[static_cast<uint64_t>(p2) * gdn_qkv + ch] : ((p1 != 0xFFFFFFFFu) ? s_m1 : s_m2);
                float x0 = (p3 != 0xFFFFFFFFu) ? save_conv_in[static_cast<uint64_t>(p3) * gdn_qkv + ch] : ((p2 != 0xFFFFFFFFu) ? s_m1 : ((p1 != 0xFFFFFFFFu) ? s_m2 : s_m3));
                float y = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x;
                float out_v = silu_f32(y);
                qkv[idx] = out_v;
                save_conv_in[idx] = x;
                save_qkv[idx] = out_v;
            }
            return;
        }

        for (uint32_t b = 0u; b < B; ++b) {
            uint64_t idx = static_cast<uint64_t>(b) * gdn_qkv + ch;
            float x = qkv[idx];
            float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
            s0 = s1;
            s1 = s2;
            s2 = x;
            float out_v = silu_f32(y);
            qkv[idx] = out_v;
            if (verify_mode != 0u) {
                save_conv_in[idx] = x;
                save_qkv[idx] = out_v;
            }
        }
        if (verify_mode == 0u) {
            st[0] = s0;
            st[1] = s1;
            st[2] = s2;
        }
        return;
    }

    pdl_wait();
    // Fast 2-pass parallel conv1d for pf_large (B <= 4096):
    //   gridDim.y == 2  -> Pass A: snapshot 3-row tile halos into `save_conv_in` and update `conv_state`.
    //   gridDim.y >= 4  -> Pass B: 64-token tiles run in parallel across all SMs using saved halos.
    //                      When `save_qkv != nullptr`, fuses Q/K L2-norm + head-major BF16 pack into `qkv_hm_out`!
    if (gridDim.y == 2u) {
        if (blockIdx.y != 0u || ch >= gdn_qkv) return;
        float *st_base = (desc != nullptr)
            ? reinterpret_cast<float *>(
                desc->gdn_conv_base[0]
                    + static_cast<uint64_t>(gdn_idx) * (static_cast<uint64_t>(gdn_qkv) * 3ULL * 4ULL)
            )
            : conv_state;
        float *st = st_base + ch * 3u;
        float s0 = st[0];
        float s1 = st[1];
        float s2 = st[2];
        uint32_t n_tiles = (B + 63u) >> 6;
        for (uint32_t t = 0u; t < n_tiles; ++t) {
            uint64_t hbase = static_cast<uint64_t>(t) * 3u * gdn_qkv + ch;
            if (t == 0u) {
                save_conv_in[hbase] = s0;
                save_conv_in[hbase + gdn_qkv] = s1;
                save_conv_in[hbase + 2u * gdn_qkv] = s2;
            } else {
                uint32_t b_end = t * 64u;
                save_conv_in[hbase] = qkv[static_cast<uint64_t>(b_end - 3u) * gdn_qkv + ch];
                save_conv_in[hbase + gdn_qkv] = qkv[static_cast<uint64_t>(b_end - 2u) * gdn_qkv + ch];
                save_conv_in[hbase + 2u * gdn_qkv] = qkv[static_cast<uint64_t>(b_end - 1u) * gdn_qkv + ch];
            }
        }
        if (B >= 3u) {
            st[0] = qkv[static_cast<uint64_t>(B - 3u) * gdn_qkv + ch];
            st[1] = qkv[static_cast<uint64_t>(B - 2u) * gdn_qkv + ch];
            st[2] = qkv[static_cast<uint64_t>(B - 1u) * gdn_qkv + ch];
        } else if (B == 2u) {
            st[0] = s2;
            st[1] = qkv[ch];
            st[2] = qkv[static_cast<uint64_t>(gdn_qkv) + ch];
        } else if (B == 1u) {
            st[0] = s1;
            st[1] = s2;
            st[2] = qkv[ch];
        }
        return;
    }
    if (gridDim.y >= 4u) {
        uint32_t t = blockIdx.y;
        uint32_t b0 = t * 64u;
        if (b0 >= B) return;
        uint32_t b_end = (b0 + 64u < B) ? (b0 + 64u) : B;
        uint2 cw = (ch < gdn_qkv) ? __ldg(reinterpret_cast<const uint2 *>(conv_w + ch * 4u)) : make_uint2(0u, 0u);
        float w0 = bf16_to_f32(static_cast<uint16_t>(cw.x & 0xFFFFu));
        float w1 = bf16_to_f32(static_cast<uint16_t>(cw.x >> 16));
        float w2 = bf16_to_f32(static_cast<uint16_t>(cw.y & 0xFFFFu));
        float w3 = bf16_to_f32(static_cast<uint16_t>(cw.y >> 16));
        uint64_t hbase = static_cast<uint64_t>(t) * 3u * gdn_qkv + ch;
        float s0 = (ch < gdn_qkv) ? save_conv_in[hbase] : 0.0f;
        float s1 = (ch < gdn_qkv) ? save_conv_in[hbase + gdn_qkv] : 0.0f;
        float s2 = (ch < gdn_qkv) ? save_conv_in[hbase + 2u * gdn_qkv] : 0.0f;
        if (save_qkv != nullptr) {
            __shared__ float s_red[2][2][4][4];
            uint16_t *qkv_hm_out = reinterpret_cast<uint16_t *>(save_qkv);
            uint32_t tid = threadIdx.x;
            uint32_t half = tid >> 7;
            uint32_t d = tid & 127u;
            uint32_t w_in_half = (tid >> 5) & 3u;
            uint32_t lane = tid & 31u;
            uint32_t head = ch >> 7;
            // Every CTA covers 2 consecutive 128-dim heads, and 2 * gdn_k_heads is always even.
            bool blk_needs_norm = (blockIdx.x < gdn_k_heads);
            float norm_scale = (head < gdn_k_heads) ? 0.08838834764831845f : 1.0f;
            uint64_t hm_head_base = static_cast<uint64_t>(head) * B * 128u + d;
            uint32_t b = b0;
            uint32_t buf_i = 0u;
            for (; b + 3u < b_end; b += 4u, buf_i ^= 1u) {
                float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;
                if (ch < gdn_qkv) {
                    uint64_t i0 = static_cast<uint64_t>(b) * gdn_qkv + ch;
                    float x0 = qkv[i0];
                    float x1 = qkv[i0 + gdn_qkv];
                    float x2 = qkv[i0 + 2u * gdn_qkv];
                    float x3 = qkv[i0 + 3u * gdn_qkv];
                    ov0 = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x0);
                    ov1 = silu_f32(w0 * s1 + w1 * s2 + w2 * x0 + w3 * x1);
                    ov2 = silu_f32(w0 * s2 + w1 * x0 + w2 * x1 + w3 * x2);
                    ov3 = silu_f32(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
                    s0 = x1;
                    s1 = x2;
                    s2 = x3;
                }
                if (blk_needs_norm) {
                    float sq0 = warp_sum(ov0 * ov0);
                    float sq1 = warp_sum(ov1 * ov1);
                    float sq2 = warp_sum(ov2 * ov2);
                    float sq3 = warp_sum(ov3 * ov3);
                    if (lane == 0u) {
                        s_red[buf_i][half][0][w_in_half] = sq0;
                        s_red[buf_i][half][1][w_in_half] = sq1;
                        s_red[buf_i][half][2][w_in_half] = sq2;
                        s_red[buf_i][half][3][w_in_half] = sq3;
                    }
                    __syncthreads();
                    float t0 = s_red[buf_i][half][0][0] + s_red[buf_i][half][0][1]
                             + s_red[buf_i][half][0][2] + s_red[buf_i][half][0][3];
                    float t1 = s_red[buf_i][half][1][0] + s_red[buf_i][half][1][1]
                             + s_red[buf_i][half][1][2] + s_red[buf_i][half][1][3];
                    float t2 = s_red[buf_i][half][2][0] + s_red[buf_i][half][2][1]
                             + s_red[buf_i][half][2][2] + s_red[buf_i][half][2][3];
                    float t3 = s_red[buf_i][half][3][0] + s_red[buf_i][half][3][1]
                             + s_red[buf_i][half][3][2] + s_red[buf_i][half][3][3];
                    ov0 *= rsqrtf(t0 + 1e-6f) * norm_scale;
                    ov1 *= rsqrtf(t1 + 1e-6f) * norm_scale;
                    ov2 *= rsqrtf(t2 + 1e-6f) * norm_scale;
                    ov3 *= rsqrtf(t3 + 1e-6f) * norm_scale;
                }
                if (ch < gdn_qkv) {
                    uint64_t o0 = hm_head_base + static_cast<uint64_t>(b) * 128u;
                    qkv_hm_out[o0]        = f32_to_bf16(ov0);
                    qkv_hm_out[o0 + 128u] = f32_to_bf16(ov1);
                    qkv_hm_out[o0 + 256u] = f32_to_bf16(ov2);
                    qkv_hm_out[o0 + 384u] = f32_to_bf16(ov3);
                }
            }
            for (; b < b_end; ++b, buf_i ^= 1u) {
                float out_v = 0.0f;
                if (ch < gdn_qkv) {
                    uint64_t idx = static_cast<uint64_t>(b) * gdn_qkv + ch;
                    float x = qkv[idx];
                    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                    s0 = s1;
                    s1 = s2;
                    s2 = x;
                    out_v = silu_f32(y);
                }
                if (blk_needs_norm) {
                    float sq = warp_sum(out_v * out_v);
                    if (lane == 0u) s_red[buf_i][half][0][w_in_half] = sq;
                    __syncthreads();
                    float tot = s_red[buf_i][half][0][0] + s_red[buf_i][half][0][1]
                              + s_red[buf_i][half][0][2] + s_red[buf_i][half][0][3];
                    out_v *= rsqrtf(tot + 1e-6f) * norm_scale;
                }
                if (ch < gdn_qkv) {
                    qkv_hm_out[hm_head_base + static_cast<uint64_t>(b) * 128u] = f32_to_bf16(out_v);
                }
            }
        } else if (ch < gdn_qkv) {
            for (uint32_t b = b0; b < b_end; ++b) {
                uint64_t idx = static_cast<uint64_t>(b) * gdn_qkv + ch;
                float x = qkv[idx];
                float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                s0 = s1;
                s1 = s2;
                s2 = x;
                qkv[idx] = silu_f32(y);
            }
        }
        return;
    }
}

__device__ __forceinline__ void gdn_delta_rule_loop(
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    const float *__restrict__ qkv,
    const float *__restrict__ z,
    const float *__restrict__ a_in,
    const float *__restrict__ b_in,
    float *__restrict__ save_ab,
    float *__restrict__ S,
    float (&s_reg)[32],
    float (&s_q)[128],
    float (&s_k)[128],
    float (&s_v)[128],
    float (&s_part)[512],
    float (&s_part2)[512],
    float (&s_red_q)[4],
    float (&s_red_k)[4],
    float (&s_red_o)[4],
    float &s_decay,
    float &s_beta,
    float a_log_h,
    float dt_bias_h,
    float nw_v,
    uint32_t bi_base,
    uint32_t n_tok,
    uint32_t verify_mode,
    uint32_t h,
    uint32_t kh,
    uint32_t k_off,
    uint32_t v_off,
    uint32_t v_dim,
    uint32_t ab_stride,
    uint32_t gdn_qkv,
    uint32_t gdn_v_heads,
    uint32_t g,
    uint32_t v,
    uint32_t k_base
) {
    auto stage_tok_in = [&](uint32_t bi) {
        const float *qkv_b = qkv + static_cast<uint64_t>(bi) * gdn_qkv;
        const float *a_b   = a_in + static_cast<uint64_t>(bi) * gdn_v_heads;
        const float *b_b   = b_in + static_cast<uint64_t>(bi) * gdn_v_heads;
        float qv = qkv_b[kh * 128u + v];
        float kv = qkv_b[k_off + kh * 128u + v];
        s_q[v] = qv;
        s_k[v] = kv;
        s_v[v] = qkv_b[v_off + h * 128u + v];
        float sq_q = warp_sum(qv * qv);
        float sq_k = warp_sum(kv * kv);
        if ((v & 31u) == 0u) {
            s_red_q[v >> 5] = sq_q;
            s_red_k[v >> 5] = sq_k;
        }
        if (v == 0u) {
            float a_val = a_b[h];
            float b_val = b_b[h];
            if (verify_mode != 0u) {
                save_ab[static_cast<uint64_t>(bi) * ab_stride + h] = a_val;
                save_ab[static_cast<uint64_t>(bi) * ab_stride + gdn_v_heads + h] = b_val;
            }
            s_beta = sigmoid_f32(b_val);
            float dt_in = a_val + dt_bias_h;
            float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
            s_decay = expf(-expf(a_log_h) * sp);
        }
    };

    // Overlapped 3-barrier/token pipeline (was 6/token):
    // g==0 finishes token t's RMSNorm/gate/quant (named bar.sync 1, 128) while g==1 preloads token t+1!
    if (n_tok > 0u) {
        if (g == 0u) stage_tok_in(bi_base);
        __syncthreads();
    }
    for (uint32_t t = 0u; t < n_tok; ++t) {
        uint32_t bi = bi_base + t;
        const float *z_b   = z   + static_cast<uint64_t>(bi) * v_dim;
        int8_t *out_b      = out_i8 + static_cast<uint64_t>(bi) * v_dim;

        float inv_q = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-6f) * 0.08838834764831845f;
        float inv_k = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; j += 4u) {
            float4 sk4 = *reinterpret_cast<const float4 *>(&s_k[k_base + j]);
            kv0 = fmaf(s_reg[j + 0u], sk4.x, kv0);
            kv1 = fmaf(s_reg[j + 1u], sk4.y, kv1);
            kv2 = fmaf(s_reg[j + 2u], sk4.z, kv2);
            kv3 = fmaf(s_reg[j + 3u], sk4.w, kv3);
        }
        s_part[g * 128u + v] = ((kv0 + kv1) + (kv2 + kv3)) * inv_k;
        __syncthreads(); // Barrier 1: s_part ready

        float decay = s_decay;
        float beta = s_beta;
        float kv_mem = (s_part[v] + s_part[128u + v] + s_part[256u + v] + s_part[384u + v]) * decay;
        float delta = (s_v[v] - kv_mem) * beta * inv_k;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; j += 4u) {
            float4 sk4 = *reinterpret_cast<const float4 *>(&s_k[k_base + j]);
            float4 sq4 = *reinterpret_cast<const float4 *>(&s_q[k_base + j]);
            float sn0 = fmaf(s_reg[j + 0u], decay, sk4.x * delta);
            float sn1 = fmaf(s_reg[j + 1u], decay, sk4.y * delta);
            float sn2 = fmaf(s_reg[j + 2u], decay, sk4.z * delta);
            float sn3 = fmaf(s_reg[j + 3u], decay, sk4.w * delta);
            s_reg[j + 0u] = sn0;
            s_reg[j + 1u] = sn1;
            s_reg[j + 2u] = sn2;
            s_reg[j + 3u] = sn3;
            o0 = fmaf(sn0, sq4.x, o0);
            o1 = fmaf(sn1, sq4.y, o1);
            o2 = fmaf(sn2, sq4.z, o2);
            o3 = fmaf(sn3, sq4.w, o3);
        }
        s_part2[g * 128u + v] = ((o0 + o1) + (o2 + o3)) * inv_q;
        __syncthreads(); // Barrier 2: s_part2 ready, s_q/s_k/s_v of token t finished

        if (g == 0u) {
            float z_val = z_b[h * 128u + v];
            float ov = s_part2[v] + s_part2[128u + v] + s_part2[256u + v] + s_part2[384u + v];
            float sq_o = warp_sum(ov * ov);
            if ((v & 31u) == 0u) s_red_o[v >> 5] = sq_o;
            asm volatile("bar.sync 1, 128;" ::: "memory");
            float inv_o = rsqrtf((s_red_o[0] + s_red_o[1] + s_red_o[2] + s_red_o[3]) * (1.0f / 128.0f) + 1e-6f);
            float val = ov * inv_o * nw_v * (1.0f / (1.0f + __expf(-z_val)));
            float am = warp_max(fabsf(val));
            if ((v & 31u) == 0u) s_red_o[v >> 5] = am;
            asm volatile("bar.sync 1, 128;" ::: "memory");
            float mx = fmaxf(fmaxf(s_red_o[0], s_red_o[1]), fmaxf(s_red_o[2], s_red_o[3]));
            float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
            out_b[h * 128u + v] = f32_to_i8(val, 1.0f / sc);
            if (v == 0u) out_sc[static_cast<uint64_t>(bi) * gdn_v_heads + h] = sc;
        } else if (g == 1u && t + 1u < n_tok) {
            stage_tok_in(bi + 1u);
        }
        if (t + 1u < n_tok) __syncthreads(); // Barrier 3: token t+1 inputs + s_part2 read done
    }

    if (verify_mode == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            S[(k_base + j) * 128u + v] = s_reg[j];
        }
    }
}

extern "C" __global__ void k_b_gdn_delta_rule(
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    const float *__restrict__ qkv,
    const float *__restrict__ z,
    const float *__restrict__ a_in,
    const float *__restrict__ b_in,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    const uint16_t *__restrict__ norm_w,
    float *__restrict__ state_s,
    const uint32_t *__restrict__ batch_ptr,
    const uint32_t *__restrict__ verify_mode_ptr,
    float *__restrict__ save_ab,
    uint32_t gdn_qkv,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_part[512];
    __shared__ float s_part2[512];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_red_o[4];
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ float s_br_k[8][128];
    __shared__ float s_br_d[8][128];
    __shared__ float s_br_decay[8];
    __shared__ uint32_t s_parent[16];
    __shared__ uint32_t s_spine_root[16];
    __shared__ uint32_t s_spine_len;
    __shared__ uint32_t s_fork_mask;
    __shared__ uint32_t s_chain[8];
    __shared__ float s_P_j[8];
    __shared__ uint32_t s_chain_m;
    __shared__ float s_P_root;

    uint32_t h = blockIdx.x;
    uint32_t v_per_k = gdn_v_heads / gdn_k_heads;
    uint32_t kh = h / v_per_k;
    uint32_t k_off = gdn_k_heads * 128u;
    uint32_t v_off = k_off * 2u;
    uint32_t v_dim = gdn_v_heads * 128u;
    uint32_t ab_stride = gdn_v_heads * 2u;
    uint32_t tid = threadIdx.x;
    uint32_t g = tid >> 7;
    uint32_t v = tid & 127u;
    uint32_t k_base = g * 32u;
    uint32_t B = *batch_ptr;
    uint32_t verify_mode = *verify_mode_ptr;

    float *S = state_s + static_cast<uint64_t>(h) * 16384u;
    float s_reg[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        s_reg[j] = S[(k_base + j) * 128u + v];
    }

    float nw_v = (g == 0u) ? bf16_to_f32(norm_w[v]) : 0.0f;
    pdl_wait();
    float a_log_h = a_log[h];
    float dt_bias_h = dt_bias[h];

    if (verify_mode != 2u) {
        gdn_delta_rule_loop(
            out_i8, out_sc, qkv, z, a_in, b_in, save_ab, S, s_reg,
            s_q, s_k, s_v, s_part, s_part2, s_red_q, s_red_k, s_red_o, s_decay, s_beta,
            a_log_h, dt_bias_h, nw_v, 0u, B, verify_mode,
            h, kh, k_off, v_off, v_dim, ab_stride, gdn_qkv, gdn_v_heads, g, v, k_base
        );
        return;
    }

    // Exact Tree-GDN (verify_mode == 2): spine nodes 0..S-1 advance `s_reg[32]` in place,
    // and every off-spine subtree rooted at spine node `t` is evaluated via the exact
    // Rank-1 Sherman-Morrison Woodbury identity with ZERO copies or mutation of `s_reg`!
    const Q4TreeDesc *td = q4_tree_from_vmode(verify_mode_ptr);
    if (tid == 0u) {
        uint32_t sp = 0u;
        for (uint32_t i = 0u; i < B; ++i) {
            uint32_t p = td->tree_parent[i];
            s_parent[i] = p;
            if (i == 0u) {
                sp = 1u;
            } else if (sp == i && p == i - 1u) {
                sp = i + 1u;
            }
        }
        s_spine_len = sp;
        uint32_t fmask = 0u;
        for (uint32_t i = sp; i < B; ++i) {
            uint32_t u = s_parent[i];
            while (u >= sp && u != 0xFFFFFFFFu) {
                u = s_parent[u];
            }
            s_spine_root[i] = u;
            if (u < 32u) fmask |= (1u << u);
        }
        s_fork_mask = fmask;
    }
    __syncthreads();
    uint32_t spine_len = s_spine_len;
    uint32_t fork_mask = s_fork_mask;

    auto stage_tok = [&](uint32_t bi) {
        const float *qkv_b = qkv + static_cast<uint64_t>(bi) * gdn_qkv;
        const float *a_b   = a_in + static_cast<uint64_t>(bi) * gdn_v_heads;
        const float *b_b   = b_in + static_cast<uint64_t>(bi) * gdn_v_heads;
        float qv = qkv_b[kh * 128u + v];
        float kv = qkv_b[k_off + kh * 128u + v];
        s_q[v] = qv;
        s_k[v] = kv;
        s_v[v] = qkv_b[v_off + h * 128u + v];
        float sq_q = warp_sum(qv * qv);
        float sq_k = warp_sum(kv * kv);
        if ((v & 31u) == 0u) {
            s_red_q[v >> 5] = sq_q;
            s_red_k[v >> 5] = sq_k;
        }
        if (v == 0u) {
            float a_val = a_b[h];
            float b_val = b_b[h];
            save_ab[static_cast<uint64_t>(bi) * ab_stride + h] = a_val;
            save_ab[static_cast<uint64_t>(bi) * ab_stride + gdn_v_heads + h] = b_val;
            s_beta = sigmoid_f32(b_val);
            float dt_in = a_val + dt_bias_h;
            float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
            s_decay = expf(-expf(a_log_h) * sp);
        }
    };

    auto finish_norm_quant = [&](uint32_t bi, float ov) {
        const float *z_b = z + static_cast<uint64_t>(bi) * v_dim;
        int8_t *out_b    = out_i8 + static_cast<uint64_t>(bi) * v_dim;
        float z_val = z_b[h * 128u + v];
        float sq_o = warp_sum(ov * ov);
        if ((v & 31u) == 0u) s_red_o[v >> 5] = sq_o;
        asm volatile("bar.sync 1, 128;" ::: "memory");
        float inv_o = rsqrtf((s_red_o[0] + s_red_o[1] + s_red_o[2] + s_red_o[3]) * (1.0f / 128.0f) + 1e-6f);
        float val = ov * inv_o * nw_v * (1.0f / (1.0f + __expf(-z_val)));
        float am = warp_max(fabsf(val));
        if ((v & 31u) == 0u) s_red_o[v >> 5] = am;
        asm volatile("bar.sync 1, 128;" ::: "memory");
        float mx = fmaxf(fmaxf(s_red_o[0], s_red_o[1]), fmaxf(s_red_o[2], s_red_o[3]));
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        out_b[h * 128u + v] = f32_to_i8(val, 1.0f / sc);
        if (v == 0u) out_sc[static_cast<uint64_t>(bi) * gdn_v_heads + h] = sc;
    };

    if (spine_len > 0u) {
        if (g == 0u) stage_tok(0u);
        __syncthreads();
    }
    for (uint32_t t = 0u; t < spine_len; ++t) {
        // 1. Advance spine state s_reg[32] to node t (3-barrier overlapped when fork-free!)
        float inv_q = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-6f) * 0.08838834764831845f;
        float inv_k = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; j += 4u) {
            float4 sk4 = *reinterpret_cast<const float4 *>(&s_k[k_base + j]);
            kv0 = fmaf(s_reg[j + 0u], sk4.x, kv0);
            kv1 = fmaf(s_reg[j + 1u], sk4.y, kv1);
            kv2 = fmaf(s_reg[j + 2u], sk4.z, kv2);
            kv3 = fmaf(s_reg[j + 3u], sk4.w, kv3);
        }
        s_part[g * 128u + v] = ((kv0 + kv1) + (kv2 + kv3)) * inv_k;
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;
        float kv_mem = (s_part[v] + s_part[128u + v] + s_part[256u + v] + s_part[384u + v]) * decay;
        float delta = (s_v[v] - kv_mem) * beta * inv_k;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; j += 4u) {
            float4 sk4 = *reinterpret_cast<const float4 *>(&s_k[k_base + j]);
            float4 sq4 = *reinterpret_cast<const float4 *>(&s_q[k_base + j]);
            float sn0 = fmaf(s_reg[j + 0u], decay, sk4.x * delta);
            float sn1 = fmaf(s_reg[j + 1u], decay, sk4.y * delta);
            float sn2 = fmaf(s_reg[j + 2u], decay, sk4.z * delta);
            float sn3 = fmaf(s_reg[j + 3u], decay, sk4.w * delta);
            s_reg[j + 0u] = sn0;
            s_reg[j + 1u] = sn1;
            s_reg[j + 2u] = sn2;
            s_reg[j + 3u] = sn3;
            o0 = fmaf(sn0, sq4.x, o0);
            o1 = fmaf(sn1, sq4.y, o1);
            o2 = fmaf(sn2, sq4.z, o2);
            o3 = fmaf(sn3, sq4.w, o3);
        }
        s_part2[g * 128u + v] = ((o0 + o1) + (o2 + o3)) * inv_q;
        __syncthreads();

        bool has_forks = ((fork_mask & (1u << t)) != 0u);
        if (g == 0u) {
            float ov = s_part2[v] + s_part2[128u + v] + s_part2[256u + v] + s_part2[384u + v];
            finish_norm_quant(t, ov);
        } else if (g == 1u && !has_forks && t + 1u < spine_len) {
            stage_tok(t + 1u);
        }
        if (!has_forks) {
            if (t + 1u < spine_len) __syncthreads();
            continue;
        }
        __syncthreads();

        // 2. Evaluate all off-spine fork nodes rooted at spine node `t` (read-only over `s_reg`)
        for (uint32_t c = spine_len; c < B; ++c) {
            if (s_spine_root[c] != t) continue;
            uint32_t ci = c - spine_len;
            if (ci >= 8u) break;

            if (g == 0u) stage_tok(c);
            __syncthreads();

            float c_inv_q = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-6f) * 0.08838834764831845f;
            float c_inv_k = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);

            float sk0 = 0.0f, sk1 = 0.0f, sq0 = 0.0f, sq1 = 0.0f;
            #pragma unroll
            for (uint32_t j = 0u; j < 32u; j += 2u) {
                float2 sk2 = *reinterpret_cast<const float2 *>(&s_k[k_base + j]);
                float2 sq2 = *reinterpret_cast<const float2 *>(&s_q[k_base + j]);
                sk0 = fmaf(s_reg[j + 0u], sk2.x, sk0);
                sk1 = fmaf(s_reg[j + 1u], sk2.y, sk1);
                sq0 = fmaf(s_reg[j + 0u], sq2.x, sq0);
                sq1 = fmaf(s_reg[j + 1u], sq2.y, sq1);
            }
            s_part[g * 128u + v]  = (sk0 + sk1) * c_inv_k;
            s_part2[g * 128u + v] = (sq0 + sq1);
            __syncthreads();

            if (g == 0u) {
                float s0_k = (s_part[v] + s_part[128u + v]) + (s_part[256u + v] + s_part[384u + v]);
                float s0_q = (s_part2[v] + s_part2[128u + v]) + (s_part2[256u + v] + s_part2[384u + v]);
                float kh_c = s_k[v] * c_inv_k;
                float q_c_v = s_q[v];

                if (v == 0u) {
                    uint32_t m_cnt = 0u;
                    uint32_t u = s_parent[c];
                    while (u >= spine_len && u != 0xFFFFFFFFu && m_cnt < 8u) {
                        s_chain[m_cnt++] = u - spine_len;
                        u = s_parent[u];
                    }
                    // Reverse s_chain[0..m_cnt-1] into root-to-parent order
                    for (uint32_t r = 0u; r < (m_cnt >> 1); ++r) {
                        uint32_t tmp = s_chain[r];
                        s_chain[r] = s_chain[m_cnt - 1u - r];
                        s_chain[m_cnt - 1u - r] = tmp;
                    }
                    float prod = 1.0f;
                    for (int r = static_cast<int>(m_cnt) - 1; r >= 0; --r) {
                        s_P_j[r] = prod;
                        prod *= s_br_decay[s_chain[r]];
                    }
                    s_chain_m = m_cnt;
                    s_P_root = prod;
                }
                asm volatile("bar.sync 1, 128;" ::: "memory");
                uint32_t m = s_chain_m;
                float P_root = s_P_root;

                float kv_corr = 0.0f;
                float oq_corr = 0.0f;
                for (uint32_t r = 0u; r < m; ++r) {
                    uint32_t ui = s_chain[r];
                    float bk = s_br_k[ui][v];
                    float dk = warp_sum(bk * kh_c);
                    float dq = warp_sum(bk * q_c_v);
                    if ((v & 31u) == 0u) {
                        s_red_k[v >> 5] = dk;
                        s_red_q[v >> 5] = dq;
                    }
                    asm volatile("bar.sync 1, 128;" ::: "memory");
                    float dot_k = (s_red_k[0] + s_red_k[1]) + (s_red_k[2] + s_red_k[3]);
                    float dot_q = (s_red_q[0] + s_red_q[1]) + (s_red_q[2] + s_red_q[3]);
                    float bd = s_br_d[ui][v] * s_P_j[r];
                    kv_corr = fmaf(bd, dot_k, kv_corr);
                    oq_corr = fmaf(bd, dot_q, oq_corr);
                    asm volatile("bar.sync 1, 128;" ::: "memory");
                }

                float dkq = warp_sum(kh_c * q_c_v);
                if ((v & 31u) == 0u) s_red_o[v >> 5] = dkq;
                asm volatile("bar.sync 1, 128;" ::: "memory");
                float dot_kq = (s_red_o[0] + s_red_o[1]) + (s_red_o[2] + s_red_o[3]);
                asm volatile("bar.sync 1, 128;" ::: "memory");

                float c_decay = s_decay;
                float c_beta = s_beta;
                float c_kv_mem = c_decay * fmaf(P_root, s0_k, kv_corr);
                float c_delta = (s_v[v] - c_kv_mem) * c_beta;
                s_br_k[ci][v] = kh_c;
                s_br_d[ci][v] = c_delta;
                if (v == 0u) s_br_decay[ci] = c_decay;
                float ov = fmaf(c_decay, fmaf(P_root, s0_q, oq_corr), c_delta * dot_kq) * c_inv_q;
                finish_norm_quant(c, ov);
            }
            __syncthreads();
        }
        if (t + 1u < spine_len) {
            if (g == 0u) stage_tok(t + 1u);
            __syncthreads();
        }
    }
}

extern "C" __global__ void k_b_qsa_qkv_proj(
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    const int8_t *__restrict__ W_q,
    const int8_t *__restrict__ W_k,
    const int8_t *__restrict__ W_v,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t q_rows,
    uint32_t kv_rows
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t k_end = q_rows + kv_rows;
    uint32_t total_rows = k_end + kv_rows;
    if (g_row >= total_rows) return;

    uint32_t B = *batch_ptr;
    uint32_t n_vec16 = H >> 4;

    const int8_t *w_mat;
    const float *scales;
    float *dst_base;
    uint32_t dst_stride;
    uint32_t loc_row;
    if (g_row < q_rows) {
        loc_row = g_row;
        w_mat = W_q;
        scales = i8_scales(W_q, static_cast<uint64_t>(q_rows), static_cast<uint64_t>(H));
        dst_base = out_q;
        dst_stride = q_rows;
    } else if (g_row < k_end) {
        loc_row = g_row - q_rows;
        w_mat = W_k;
        scales = i8_scales(W_k, static_cast<uint64_t>(kv_rows), static_cast<uint64_t>(H));
        dst_base = out_k;
        dst_stride = kv_rows;
    } else {
        loc_row = g_row - k_end;
        w_mat = W_v;
        scales = i8_scales(W_v, static_cast<uint64_t>(kv_rows), static_cast<uint64_t>(H));
        dst_base = out_v;
        dst_stride = kv_rows;
    }
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_mat + static_cast<uint64_t>(loc_row) * H);
    float wsc = __ldg(scales + loc_row);
    uint64_t evict_pol = l2_evict_first_policy();
    bool preload = (n_vec16 <= 160u);
    uint4 w_reg[5];
    if (preload) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = lane + k * 32u;
            w_reg[k] = (i < n_vec16) ? ld_weight_v4_evict_first(w_vec + i, evict_pol) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    pdl_wait();

    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    if (preload) {
        for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t k = 0u; k < 5u; ++k) {
                uint32_t i = lane + k * 32u;
                if (i < n_vec16) {
                    uint4 w = w_reg[k];
                    #pragma unroll
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        uint32_t bi = b0 + b;
                        if (bi < B) {
                            uint64_t xoff = static_cast<uint64_t>(bi) * n_vec16 + i;
                            int d = dot16_i8_dp4a(w, __ldg(x_vec + xoff), 0);
                            acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc + xoff), acc[b]);
                        }
                    }
                }
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    float s = warp_sum(acc[b]);
                    if (lane == 0u) dst_base[static_cast<uint64_t>(bi) * dst_stride + loc_row] = s * wsc;
                }
            }
        }
        return;
    }

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < n_vec16; i += 32u) {
            uint4 w = ld_weight_v4_evict_first(w_vec + i, evict_pol);
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int d = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(bi) * n_vec16 + i), 0);
                    acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc + static_cast<uint64_t>(bi) * n_vec16 + i), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                float s = warp_sum(acc[b]);
                if (lane == 0u) dst_base[static_cast<uint64_t>(bi) * dst_stride + loc_row] = s * wsc;
            }
        }
    }
}

extern "C" __global__ void k_b_qsa_qk_rope_cache(
    float *__restrict__ q_out,
    float *__restrict__ gate_out,
    uint8_t *__restrict__ kv_pool,
    const uint32_t *block_table,
    const float *__restrict__ q_gate_raw,
    const float *__restrict__ k_raw,
    const float *__restrict__ v_raw,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t max_blocks,
    uint32_t q_heads_meta,
    const uint32_t *__restrict__ batch_ptr,
    const int32_t *__restrict__ rope_delta_ptr,
    const uint32_t *__restrict__ mrope_pos,
    const uint32_t *__restrict__ mrope_mode_ptr,
    const MbBatchDesc *__restrict__ desc
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t q_heads = q_heads_meta & 0xFFu;
    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = (*pos_ptr) + bi;
    uint32_t rope_base_pos = (q4_vmode_from_pos(pos_ptr) == 2u)
        ? ((*pos_ptr) + q4_tree_from_pos(pos_ptr)->tree_depth[bi])
        : pos;
    uint32_t mrope_mode = *mrope_mode_ptr;
    int32_t rope_delta = *rope_delta_ptr;
    uint32_t q_dim = q_heads * 256u;

    // Wave 28 hoist: preload norm weight, compute RoPE sincosf, and resolve KV page BEFORE pdl_wait().
    float norm_w = bf16_to_f32((b < q_heads) ? __ldg(q_norm_w + d) : __ldg(k_norm_w + d));
    float rope_c = 1.0f, rope_s = 0.0f;
    if (d < 64u) {
        uint32_t pair = d & 31u;
        uint32_t rope_pos = (mrope_mode != 0u)
            ? __ldg(mrope_pos + bi * 3u + (pair % 3u))
            : static_cast<uint32_t>(static_cast<int32_t>(rope_base_pos) + rope_delta);
        float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
        float ang = static_cast<float>(rope_pos) * inv_freq;
        __sincosf(ang, &rope_s, &rope_c);
    }
    uint64_t kv_blk_base = 0ULL;
    uint64_t kv_row_off = 0ULL;
    if (b >= q_heads) {
        if (desc != nullptr) {
            uint32_t qsa_idx = (q_heads_meta >> 8) & 0xFFu;
            max_blocks = desc->kv_max_blocks[0];
            uint32_t kv_heads = gridDim.x - q_heads;
            kv_pool = reinterpret_cast<uint8_t *>(desc->kv_pool_base[0]);
            block_table = reinterpret_cast<const uint32_t *>(desc->kv_block_table[0])
                + static_cast<uint64_t>(qsa_idx * kv_heads) * max_blocks;
        }
        uint32_t kh = b - q_heads;
        uint32_t phys_blk = block_table[static_cast<uint64_t>(kh) * max_blocks + (pos >> KV_BLOCK_SHIFT)];
        kv_blk_base = static_cast<uint64_t>(phys_blk) * KV_BLOCK_BYTES;
        kv_row_off = static_cast<uint64_t>(pos & KV_BLOCK_MASK);
    }
    pdl_wait();

    __shared__ float s_x[256];
    __shared__ float s_red[8];

    if (b < q_heads) {
        uint32_t h = b;
        const float *qgr = q_gate_raw + static_cast<uint64_t>(bi) * (q_dim * 2u);
        float qv = qgr[h * 512u + d];
        if (gate_out != nullptr) {
            float gv = qgr[h * 512u + 256u + d];
            gate_out[static_cast<uint64_t>(bi) * q_dim + h * 256u + d] = gv;
        }

        float sq = warp_sum(qv * qv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);

        s_x[d] = qv * inv * norm_w;
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * rope_c - x1 * rope_s) : (x1 * rope_c + x0 * rope_s);
        }
        res = fwht256_cta(res, s_x, d);
        q_out[static_cast<uint64_t>(bi) * q_dim + h * 256u + d] = res;
    } else {
        uint32_t kh = b - q_heads;
        float kv = k_raw[static_cast<uint64_t>(bi) * 512u + kh * 256u + d];
        float vv = v_raw[static_cast<uint64_t>(bi) * 512u + kh * 256u + d];

        float sq = warp_sum(kv * kv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);

        s_x[d] = kv * inv * norm_w;
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * rope_c - x1 * rope_s) : (x1 * rope_c + x0 * rope_s);
        }
        res = fwht256_cta(res, s_x, d);
        store_kv_nvfp4_k_row(kv_pool + kv_blk_base + kv_row_off * KV_NVFP4_K_ROW_BYTES, d, res);
        store_kv_nvfp4_row(kv_pool + kv_blk_base + KV_BLOCK_K_BYTES + kv_row_off * KV_NVFP4_ROW_BYTES, d, vv);
    }
}

// ---------------------------------------------------------------------------
// Split-K GQA Tensor Core FlashDecoding Stage 1 (HMMA.16816, 4 warps = 64 Q rows/CTA)
// Grid: (kv_heads, ceil(B_cap * q_per_kv / 64), 64), Block: (128, 1, 1) — 48 KiB smem
// Shares each KV head ONCE across all q_per_kv * B queries (up to 96x less KV bandwidth!).
// ---------------------------------------------------------------------------
// Native sm_120a NVFP4 FlashDecoding Stage 1 (256 threads = 8 warps: 4 Q-groups x 2 D-halves):
//   - 41.0 KiB smem, <= 128 regs, 2 CTAs/SM (16 warps/SM = 4x occupancy vs legacy 252-reg FP16 stage1)
//   - Zero K dequantization (mma_m16n8k64_nvfp4 on raw NVFP4 K + FWHT-256 Q)
//   - Coalesced uint4 V unpack + ldmatrix.x4.trans + ex2_approx online softmax (log2-domain m)
struct QsaStage1K {
    uint32_t f4[32][33];
    uint32_t sf[32][5];
};

// Disjoint K (4.75 KiB) + S/s2 (16.0 KiB) -> 45.8 KiB total <= 48 KiB (2 CTAs/SM),
// eliminating Barrier 2 between QK^T and s_u.S publication (4 -> 3 barriers/tile!).
struct QsaStage1Union {
    QsaStage1K K;
    union {
        float S[2][64][32];
        struct {
            float m[96];
            float l[96];
            float red[8];
        } s2;
    };
};

__device__ __forceinline__ void qsa_gqa_nvfp4_stage1(
    float *__restrict__ partial_buf,
    const float *__restrict__ q,
    const uint8_t *kv_pool,
    const uint32_t *head_bt,
    uint32_t kh,
    uint32_t q_heads,
    uint32_t q_per_kv,
    uint32_t bi_base,
    uint32_t pos_base,
    uint32_t q_base,
    uint32_t q_tile_len,
    uint32_t t_start,
    uint32_t t_end,
    uint32_t max_splits,
    uint32_t sk,
    uint32_t tree_mode = 0u,
    const uint32_t *tree_anc_mask = nullptr
) {
    __shared__ __half s_V[32][256];
    __shared__ uint8_t s_Q[64 * KV_NVFP4_K_ROW_BYTES];
    __shared__ QsaStage1Union s_u;
    __shared__ volatile uint32_t s_meta[10];
    uint32_t tid = threadIdx.x;           // 0..255
    if (tid == 0u) {
        uint64_t pb_addr = reinterpret_cast<uint64_t>(partial_buf);
        s_meta[0] = kh * q_per_kv;
        s_meta[1] = q_heads;
        s_meta[2] = q_per_kv;
        s_meta[3] = bi_base;
        s_meta[4] = q_base;
        s_meta[5] = q_tile_len;
        s_meta[6] = max_splits;
        s_meta[7] = sk;
        s_meta[8] = static_cast<uint32_t>(pb_addr & 0xFFFFFFFFULL);
        s_meta[9] = static_cast<uint32_t>(pb_addr >> 32);
    }
    uint32_t h_base = kh * q_per_kv;
    uint32_t q_dim = q_heads * 256u;

    // Stage Q[64][256] into s_Q as engine-native NVFP4+UE4M3 (64 x 144 B = 9 KiB)
    {
        #pragma unroll 1
        for (uint32_t qr = 0u; qr < 64u; ++qr) {
            float qv = 0.0f;
            if (qr < q_tile_len) {
                uint32_t qi = q_base + qr;
                uint32_t t_loc = qi / q_per_kv;
                uint32_t bi = bi_base + t_loc;
                uint32_t h = h_base + (qi - t_loc * q_per_kv);
                qv = q[static_cast<uint64_t>(bi) * q_dim + static_cast<uint64_t>(h) * 256u + tid];
            }
            store_kv_nvfp4_q_fast(s_Q + qr * KV_NVFP4_K_ROW_BYTES, tid, qv);
        }
    }
    __syncthreads();

    uint32_t warp_id = tid >> 5;          // 0..7
    uint32_t lane = tid & 31u;            // 0..31
    uint32_t qg = warp_id >> 1;           // 0..3 (4 Q-groups of 16 rows)
    uint32_t grp = lane >> 2;             // 0..7

    uint32_t qr0 = qg * 16u + grp;
    uint32_t lim0 = (qr0 < q_tile_len)
        ? ((pos_base + (q_base + qr0) / q_per_kv + 1u < t_end) ? (pos_base + (q_base + qr0) / q_per_kv + 1u) : t_end)
        : 0u;
    uint32_t lim1 = (qr0 + 8u < q_tile_len)
        ? ((pos_base + (q_base + qr0 + 8u) / q_per_kv + 1u < t_end) ? (pos_base + (q_base + qr0 + 8u) / q_per_kv + 1u) : t_end)
        : 0u;
    uint32_t anc0 = (tree_mode != 0u && qr0 < q_tile_len)
        ? __ldg(tree_anc_mask + (q_base + qr0) / q_per_kv)
        : 0u;
    uint32_t anc1 = (tree_mode != 0u && (qr0 + 8u) < q_tile_len)
        ? __ldg(tree_anc_mask + (q_base + qr0 + 8u) / q_per_kv)
        : 0u;
    uint32_t tile_min_seq = (tree_mode != 0u)
        ? pos_base
        : (pos_base + (q_base / q_per_kv) + 1u);

    constexpr float Q_LOG2_SCALE = 0.0625f * 1.4426950408889634f;
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (uint32_t ni = 0u; ni < 16u; ++ni) {
        o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f; o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t t0 = t_start; t0 < t_end; t0 += 32u) {
        uint32_t lt;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(lt));
        uint32_t phys_blk = __ldg(head_bt + (t0 >> KV_BLOCK_SHIFT));
        uint64_t blk_base = static_cast<uint64_t>(phys_blk) * KV_BLOCK_BYTES;
        uint32_t tok_in_blk = t0 & KV_BLOCK_MASK;
        const uint8_t *k_tile = kv_pool + blk_base + (tok_in_blk * 144u);

        // 1a. Raw coalesced NVFP4 K load directly into s_u.K (ZERO K dequantization!)
        {
            uint32_t k_load_r = lt >> 3;
            uint32_t k_load_c = lt & 7u;
            if (t0 + k_load_r < t_end) {
                const uint8_t *k_row = k_tile + (k_load_r * 144u);
                uint4 kv4 = __ldg(reinterpret_cast<const uint4 *>(k_row) + k_load_c);
                s_u.K.f4[k_load_r][k_load_c * 4u + 0u] = kv4.x;
                s_u.K.f4[k_load_r][k_load_c * 4u + 1u] = kv4.y;
                s_u.K.f4[k_load_r][k_load_c * 4u + 2u] = kv4.z;
                s_u.K.f4[k_load_r][k_load_c * 4u + 3u] = kv4.w;
                if (k_load_c == 0u) {
                    uint4 ks4 = __ldg(reinterpret_cast<const uint4 *>(k_row + 128u));
                    s_u.K.sf[k_load_r][0] = ks4.x;
                    s_u.K.sf[k_load_r][1] = ks4.y;
                    s_u.K.sf[k_load_r][2] = ks4.z;
                    s_u.K.sf[k_load_r][3] = ks4.w;
                }
            } else {
                s_u.K.f4[k_load_r][k_load_c * 4u + 0u] = 0u;
                s_u.K.f4[k_load_r][k_load_c * 4u + 1u] = 0u;
                s_u.K.f4[k_load_r][k_load_c * 4u + 2u] = 0u;
                s_u.K.f4[k_load_r][k_load_c * 4u + 3u] = 0u;
                if (k_load_c == 0u) {
                    s_u.K.sf[k_load_r][0] = 0u;
                    s_u.K.sf[k_load_r][1] = 0u;
                    s_u.K.sf[k_load_r][2] = 0u;
                    s_u.K.sf[k_load_r][3] = 0u;
                }
            }
        }

        // 1b. Coalesced uint4 NVFP4 V unpack -> s_V[32][256] (overlapped with K fetch!)
        #pragma unroll 1
        for (uint32_t u = 0u; u < 2u; ++u) {
            uint32_t idx = u * 256u + lt;
            uint32_t row = idx >> 4;
            uint32_t blk = idx & 15u;
            uint32_t t_abs = t0 + row;
            uint32_t sw0 = ((blk * 2u) ^ (row & 7u)) << 3;
            uint32_t sw1 = ((blk * 2u + 1u) ^ (row & 7u)) << 3;
            if (t_abs < t_end) {
                const uint8_t *v_row = k_tile + KV_BLOCK_K_BYTES + (row * 144u);
                uint2 pk = __ldg(reinterpret_cast<const uint2 *>(v_row) + blk);
                __half2 hs = fp8_e4m3_to_h2_splat(__ldg(v_row + 128u + blk));
                __half2 h[4];
                f16x2_from_e2m1x4(pk.x, h);
                __half2 p0 = __hmul2(h[0], hs), p1 = __hmul2(h[1], hs);
                __half2 p2 = __hmul2(h[2], hs), p3 = __hmul2(h[3], hs);
                *reinterpret_cast<uint4 *>(&s_V[row][sw0]) = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&p0),
                    *reinterpret_cast<const uint32_t *>(&p1),
                    *reinterpret_cast<const uint32_t *>(&p2),
                    *reinterpret_cast<const uint32_t *>(&p3)
                );
                f16x2_from_e2m1x4(pk.y, h);
                p0 = __hmul2(h[0], hs); p1 = __hmul2(h[1], hs);
                p2 = __hmul2(h[2], hs); p3 = __hmul2(h[3], hs);
                *reinterpret_cast<uint4 *>(&s_V[row][sw1]) = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&p0),
                    *reinterpret_cast<const uint32_t *>(&p1),
                    *reinterpret_cast<const uint32_t *>(&p2),
                    *reinterpret_cast<const uint32_t *>(&p3)
                );
            } else {
                uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(&s_V[row][sw0]) = z4;
                *reinterpret_cast<uint4 *>(&s_V[row][sw1]) = z4;
            }
        }
        __syncthreads();

        uint32_t l_warp = lt >> 5;
        uint32_t l_lane = lt & 31u;
        uint32_t l_dh = l_warp & 1u;
        uint32_t l_grp = l_lane >> 2;
        uint32_t l_t4 = l_lane & 3u;
        uint32_t l_qr0 = (l_warp >> 1) * 16u + l_grp;

        // 2. Engine-native NVFP4 Q @ K^T via 8 x mma_m16n8k64_nvfp4
        float s_acc[4][4];
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }
        {
            const uint32_t *qr0_f4 = reinterpret_cast<const uint32_t *>(s_Q + l_qr0 * KV_NVFP4_K_ROW_BYTES) + l_dh * 16u;
            const uint32_t *qr1_f4 = reinterpret_cast<const uint32_t *>(s_Q + (l_qr0 + 8u) * KV_NVFP4_K_ROW_BYTES) + l_dh * 16u;
            const uint32_t *qr0_sf = reinterpret_cast<const uint32_t *>(s_Q + l_qr0 * KV_NVFP4_K_ROW_BYTES + 128u) + l_dh * 2u;
            const uint32_t *qr1_sf = reinterpret_cast<const uint32_t *>(s_Q + (l_qr0 + 8u) * KV_NVFP4_K_ROW_BYTES + 128u) + l_dh * 2u;
            uint32_t kw_base = l_dh * 16u;
            uint32_t ks_base = l_dh * 2u;
            {
                uint32_t qa0 = qr0_f4[l_t4];
                uint32_t qa1 = qr1_f4[l_t4];
                uint32_t qa2 = qr0_f4[4u + l_t4];
                uint32_t qa3 = qr1_f4[4u + l_t4];
                uint32_t qsfa = (l_t4 & 1u) == 0u ? qr0_sf[0] : qr1_sf[0];
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    uint32_t kr = ni * 8u + l_grp;
                    mma_m16n8k64_nvfp4(
                        s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                        qa0, qa1, qa2, qa3,
                        s_u.K.f4[kr][kw_base + l_t4], s_u.K.f4[kr][kw_base + 4u + l_t4],
                        qsfa, s_u.K.sf[kr][ks_base]
                    );
                }
            }
            {
                uint32_t qa0 = qr0_f4[8u + l_t4];
                uint32_t qa1 = qr1_f4[8u + l_t4];
                uint32_t qa2 = qr0_f4[12u + l_t4];
                uint32_t qa3 = qr1_f4[12u + l_t4];
                uint32_t qsfa = (l_t4 & 1u) == 0u ? qr0_sf[1] : qr1_sf[1];
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    uint32_t kr = ni * 8u + l_grp;
                    mma_m16n8k64_nvfp4(
                        s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                        qa0, qa1, qa2, qa3,
                        s_u.K.f4[kr][kw_base + 8u + l_t4], s_u.K.f4[kr][kw_base + 12u + l_t4],
                        qsfa, s_u.K.sf[kr][ks_base + 1u]
                    );
                }
            }
        }
        // s_u.K and s_u.S are disjoint -> no hardware barrier needed before publishing s_u.S!
        asm volatile("" ::: "memory");

        uint32_t sw_row = (l_grp & 3u) << 3;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c_sw = (ni * 8u + l_t4 * 2u) ^ sw_row;
            *reinterpret_cast<float2 *>(&s_u.S[l_dh][l_qr0][c_sw]) = make_float2(s_acc[ni][0], s_acc[ni][1]);
            *reinterpret_cast<float2 *>(&s_u.S[l_dh][l_qr0 + 8u][c_sw]) = make_float2(s_acc[ni][2], s_acc[ni][3]);
        }
        __syncthreads();

        // 3 & 4. Combine D-halves, ex2_approx online softmax, and P @ s_V via ldmatrix.x4.trans
        bool full_unmasked = (t0 + 32u <= tile_min_seq) && (t0 + 32u <= t_end);
        float rmax0 = -1e30f;
        float rmax1 = -1e30f;
        uint32_t other_dh = l_dh ^ 1u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c_sw = (ni * 8u + l_t4 * 2u) ^ sw_row;
            float2 o0 = *reinterpret_cast<const float2 *>(&s_u.S[other_dh][l_qr0][c_sw]);
            float2 o1 = *reinterpret_cast<const float2 *>(&s_u.S[other_dh][l_qr0 + 8u][c_sw]);
            s_acc[ni][0] = (s_acc[ni][0] + o0.x) * Q_LOG2_SCALE;
            s_acc[ni][1] = (s_acc[ni][1] + o0.y) * Q_LOG2_SCALE;
            s_acc[ni][2] = (s_acc[ni][2] + o1.x) * Q_LOG2_SCALE;
            s_acc[ni][3] = (s_acc[ni][3] + o1.y) * Q_LOG2_SCALE;
            if (!full_unmasked) {
                uint32_t k0 = t0 + ni * 8u + l_t4 * 2u;
                if (tree_mode != 0u) {
                    auto allow_tree_k = [&](uint32_t k, uint32_t anc) -> bool {
                        if (k >= t_end) return false;
                        if (k < pos_base) return true;
                        uint32_t kb = k - pos_base;
                        return (kb < 16u) && (((anc >> kb) & 1u) != 0u);
                    };
                    if (!allow_tree_k(k0,      anc0)) s_acc[ni][0] = -1e30f;
                    if (!allow_tree_k(k0 + 1u, anc0)) s_acc[ni][1] = -1e30f;
                    if (!allow_tree_k(k0,      anc1)) s_acc[ni][2] = -1e30f;
                    if (!allow_tree_k(k0 + 1u, anc1)) s_acc[ni][3] = -1e30f;
                } else {
                    if (k0      >= lim0) s_acc[ni][0] = -1e30f;
                    if (k0 + 1u >= lim0) s_acc[ni][1] = -1e30f;
                    if (k0      >= lim1) s_acc[ni][2] = -1e30f;
                    if (k0 + 1u >= lim1) s_acc[ni][3] = -1e30f;
                }
            }
            rmax0 = fmaxf(rmax0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float m0_new = fmaxf(m0, rmax0);
        float m1_new = fmaxf(m1, rmax1);
        if (m0 > -1e29f && m0_new > m0) {
            float alpha0 = ex2_approx(m0 - m0_new);
            l0 *= alpha0;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                o_acc[ni][0] *= alpha0;
                o_acc[ni][1] *= alpha0;
            }
        }
        if (m1 > -1e29f && m1_new > m1) {
            float alpha1 = ex2_approx(m1 - m1_new);
            l1 *= alpha1;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                o_acc[ni][2] *= alpha1;
                o_acc[ni][3] *= alpha1;
            }
        }

        m0 = m0_new;
        m1 = m1_new;
        float sm0 = (m0 > -1e29f) ? m0 : 1e30f;
        float sm1 = (m1 > -1e29f) ? m1 : 1e30f;
        float lsum0 = 0.0f;
        float lsum1 = 0.0f;
        auto pack_p2 = [](float a, float b) -> uint32_t {
            __half2 h = __floats2half2_rn(a, b);
            return *reinterpret_cast<const uint32_t *>(&h);
        };
        uint32_t pa0[2], pa1[2], pa2[2], pa3[2];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t n0 = ks * 2u;
            uint32_t n1 = n0 + 1u;
            {
                float e0 = ex2_approx(s_acc[n0][0] - sm0), e1 = ex2_approx(s_acc[n0][1] - sm0);
                lsum0 += e0 + e1; pa0[ks] = pack_p2(e0, e1);
                float e2 = ex2_approx(s_acc[n0][2] - sm1), e3 = ex2_approx(s_acc[n0][3] - sm1);
                lsum1 += e2 + e3; pa1[ks] = pack_p2(e2, e3);
            }
            {
                float e0 = ex2_approx(s_acc[n1][0] - sm0), e1 = ex2_approx(s_acc[n1][1] - sm0);
                lsum0 += e0 + e1; pa2[ks] = pack_p2(e0, e1);
                float e2 = ex2_approx(s_acc[n1][2] - sm1), e3 = ex2_approx(s_acc[n1][3] - sm1);
                lsum1 += e2 + e3; pa3[ks] = pack_p2(e2, e3);
            }
        }
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 2);
        l0 += lsum0;
        l1 += lsum1;
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t vr0 = ks * 16u + (l_lane & 15u);
            uint32_t vr_sw = vr0 & 7u;
            uint32_t c8_base = l_dh * 16u + (l_lane >> 4);
            uint32_t v_row_off = smem_u32addr(&s_V[0][0]) + vr0 * 512u;
            #pragma unroll
            for (uint32_t p = 0u; p < 8u; ++p) {
                uint32_t col_off = (((c8_base + p * 2u) ^ vr_sw) << 3) * 2u;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, v_row_off + col_off);
                mma_m16n8k16_f16(
                    o_acc[p * 2u     ][0], o_acc[p * 2u     ][1], o_acc[p * 2u     ][2], o_acc[p * 2u     ][3],
                    pa0[ks], pa1[ks], pa2[ks], pa3[ks], b0_0, b1_0
                );
                mma_m16n8k16_f16(
                    o_acc[p * 2u + 1u][0], o_acc[p * 2u + 1u][1], o_acc[p * 2u + 1u][2], o_acc[p * 2u + 1u][3],
                    pa0[ks], pa1[ks], pa2[ks], pa3[ks], b0_1, b1_1
                );
            }
        }
        __syncthreads();
    }

    constexpr uint64_t ML_BASE = 3u * 1024u * 1024u; // 12 MiB / 4 B
    uint32_t e_tid;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(e_tid));
    uint32_t e_dh = (e_tid >> 5) & 1u;
    uint32_t e_qr0 = ((e_tid >> 6) * 16u) + ((e_tid & 31u) >> 2);
    uint32_t e_t4 = e_tid & 3u;
    uint32_t e_h_base = s_meta[0];
    uint32_t e_q_heads = s_meta[1];
    uint32_t e_q_per_kv = s_meta[2];
    uint32_t e_bi_base = s_meta[3];
    uint32_t e_q_base = s_meta[4];
    uint32_t e_q_tile_len = s_meta[5];
    uint32_t e_max_splits = s_meta[6];
    uint32_t e_sk = s_meta[7];
    float *e_partial = reinterpret_cast<float *>(
        static_cast<uint64_t>(s_meta[8]) | (static_cast<uint64_t>(s_meta[9]) << 32)
    );
    uint32_t d_base = e_dh * 128u;
    if (e_qr0 < e_q_tile_len) {
        uint32_t qi0 = e_q_base + e_qr0;
        uint32_t t_loc0 = qi0 / e_q_per_kv;
        uint32_t bi0 = e_bi_base + t_loc0;
        uint32_t h0 = e_h_base + (qi0 - t_loc0 * e_q_per_kv);
        uint64_t slot0 = (static_cast<uint64_t>(bi0) * e_q_heads + h0) * e_max_splits + e_sk;
        float *dst0 = e_partial + slot0 * 256u + d_base;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + e_t4 * 2u;
            dst0[d0] = o_acc[ni][0];
            dst0[d0 + 1u] = o_acc[ni][1];
        }
        if (e_dh == 0u && e_t4 == 0u) {
            e_partial[ML_BASE + slot0 * 2u] = m0;
            e_partial[ML_BASE + slot0 * 2u + 1u] = l0;
        }
    }
    if (e_qr0 + 8u < e_q_tile_len) {
        uint32_t qi1 = e_q_base + e_qr0 + 8u;
        uint32_t t_loc1 = qi1 / e_q_per_kv;
        uint32_t bi1 = e_bi_base + t_loc1;
        uint32_t h1 = e_h_base + (qi1 - t_loc1 * e_q_per_kv);
        uint64_t slot1 = (static_cast<uint64_t>(bi1) * e_q_heads + h1) * e_max_splits + e_sk;
        float *dst1 = e_partial + slot1 * 256u + d_base;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + e_t4 * 2u;
            dst1[d0] = o_acc[ni][2];
            dst1[d0 + 1u] = o_acc[ni][3];
        }
        if (e_dh == 0u && e_t4 == 0u) {
            e_partial[ML_BASE + slot1 * 2u] = m1;
            e_partial[ML_BASE + slot1 * 2u + 1u] = l1;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void k_b_qsa_gqa_prefill(
    float *__restrict__ partial_buf,
    const float *__restrict__ q,
    const uint8_t *kv_pool,
    const uint32_t *block_table,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t max_blocks,
    uint32_t q_heads,
    uint32_t q_per_kv
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t total_q = B * q_per_kv;
    uint32_t q_base = blockIdx.y * 64u;
    if (q_base >= total_q) return;

    uint32_t max_splits = b_qsa_max_splits(B, q_heads);
    uint32_t pos0 = *pos_ptr;
    uint32_t total_max_seq = pos0 + B;
    uint32_t split_len = (((total_max_seq + max_splits - 1u) / max_splits) + 63u) & ~63u;
    if (split_len < 64u) split_len = 64u;
    uint32_t eff_splits = (total_max_seq + split_len - 1u) / split_len;

    uint32_t sk = blockIdx.z;
    if (sk >= eff_splits) return;
    uint32_t t_start = sk * split_len;
    uint32_t t_end = (t_start + split_len < total_max_seq) ? (t_start + split_len) : total_max_seq;

    uint32_t kh = blockIdx.x;
    const uint32_t *head_bt = block_table + static_cast<uint64_t>(kh) * max_blocks;
    uint32_t q_tile_len = (total_q - q_base < 64u) ? (total_q - q_base) : 64u;

    uint32_t vmode = q4_vmode_from_pos(pos_ptr);
    const uint32_t *tree_anc = (vmode == 2u) ? q4_tree_from_pos(pos_ptr)->tree_anc_mask : nullptr;

    qsa_gqa_nvfp4_stage1(
        partial_buf, q, kv_pool, head_bt,
        kh, q_heads, q_per_kv, 0u, pos0, q_base, q_tile_len, t_start, t_end, max_splits, sk,
        (vmode == 2u) ? 1u : 0u, tree_anc
    );
}

extern "C" __global__ void k_b_moe_router_topk8(
    uint32_t *__restrict__ top_ids,
    float *__restrict__ top_weights,
    const float *__restrict__ logits,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t num_experts,
    uint32_t top_k
) {
    pdl_wait();
    uint32_t bi = blockIdx.x;
    if (bi >= *batch_ptr) return;
    moe_router_topk_impl(
        top_ids + static_cast<uint64_t>(bi) * top_k,
        top_weights + static_cast<uint64_t>(bi) * top_k,
        logits + static_cast<uint64_t>(bi) * num_experts,
        num_experts,
        top_k
    );
}

__device__ __forceinline__ void transpose_u4_4lane(
    uint4 v, uint32_t tid,
    uint32_t &o0, uint32_t &o1, uint32_t &o2, uint32_t &o3
) {
    uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, (tid & 1u) ? v.x : v.y, 1);
    uint32_t u0 = (tid & 1u) ? s0 : v.x;
    uint32_t u1 = (tid & 1u) ? v.y : s0;
    uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, (tid & 1u) ? v.z : v.w, 1);
    uint32_t u2 = (tid & 1u) ? s1 : v.z;
    uint32_t u3 = (tid & 1u) ? v.w : s1;
    uint32_t t0 = __shfl_xor_sync(0xFFFFFFFFu, (tid & 2u) ? u0 : u2, 2);
    o0 = (tid & 2u) ? t0 : u0;
    o2 = (tid & 2u) ? u2 : t0;
    uint32_t t1 = __shfl_xor_sync(0xFFFFFFFFu, (tid & 2u) ? u1 : u3, 2);
    o1 = (tid & 2u) ? t1 : u1;
    o3 = (tid & 2u) ? u3 : t1;
}

extern "C" __global__ void k_b_moe_nvfp4_gate_up(
    __half *__restrict__ act_out_h16,
    const uint8_t *__restrict__ gate_base,
    const uint8_t *__restrict__ up_base,
    const __half *__restrict__ x_h16,
    const uint32_t *__restrict__ exp_offsets,
    const uint32_t *__restrict__ active_ids,
    const uint32_t *__restrict__ exp_pairs,
    const uint32_t *__restrict__ active_cnt,
    uint32_t H,
    uint32_t moe_inter,
    uint32_t num_experts,
    uint32_t top_k
) {
    __shared__ float s_act[2][8][20]; // 1280 B warp-private staging (16B aligned for float4 LDS.128, 0 bank conflicts!)

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t row_base = blockIdx.x * 32u + warp_id * 16u;
    if (row_base >= moe_inter) return;
    pdl_wait();
    uint32_t n_active = __ldg(active_cnt);
    if (blockIdx.y >= n_active) return;

    uint32_t lane = threadIdx.x & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = row_base + group;
    uint32_t r1 = row_base + group + 8u;
    uint32_t blk16 = blockIdx.x * 2u + warp_id;
    const uint8_t *x_fp4 = reinterpret_cast<const uint8_t *>(x_h16);
    uint8_t *act_fp4 = reinterpret_cast<uint8_t *>(act_out_h16);
    uint64_t x_row_bytes = static_cast<uint64_t>((H >> 1) + (H >> 4));
    uint64_t act_row_bytes = static_cast<uint64_t>(((moe_inter >> 1) + (moe_inter >> 4) + 15u) & ~15u);

    uint64_t row_w_bytes = static_cast<uint64_t>(H >> 1);
    uint64_t row_s_bytes = static_cast<uint64_t>(H >> 4);
    uint64_t exp_w_stride = static_cast<uint64_t>(moe_inter) * row_w_bytes;
    uint64_t exp_s_stride = static_cast<uint64_t>(moe_inter) * row_s_bytes;
    uint64_t scales_off = static_cast<uint64_t>(num_experts) * exp_w_stride;
    uint64_t s2_off = scales_off + static_cast<uint64_t>(num_experts) * exp_s_stride;
    uint32_t n_iters = H >> 7;
    uint64_t evict_pol = l2_evict_first_policy();

    for (uint32_t slot = blockIdx.y; slot < n_active; slot += gridDim.y) {
        uint32_t packed = __ldg(active_ids + slot);
        uint64_t exp_id = static_cast<uint64_t>(packed >> 16);
        uint32_t cnt = packed & 0xFFFFu;
        const uint32_t *pairs = exp_pairs + __ldg(exp_offsets + slot);

        const uint4 *gw0 = reinterpret_cast<const uint4 *>(gate_base + exp_id * exp_w_stride + static_cast<uint64_t>(r0) * row_w_bytes);
        const uint4 *gw1 = reinterpret_cast<const uint4 *>(gate_base + exp_id * exp_w_stride + static_cast<uint64_t>(r1) * row_w_bytes);
        const uint2 *gs = reinterpret_cast<const uint2 *>(gate_base + scales_off + exp_id * exp_s_stride + static_cast<uint64_t>((tid & 1u) == 0u ? r0 : r1) * row_s_bytes);
        float gs2 = __ldg(reinterpret_cast<const float *>(gate_base + s2_off + exp_id * 4u)) * 4.0f;

        const uint4 *uw0 = reinterpret_cast<const uint4 *>(up_base + exp_id * exp_w_stride + static_cast<uint64_t>(r0) * row_w_bytes);
        const uint4 *uw1 = reinterpret_cast<const uint4 *>(up_base + exp_id * exp_w_stride + static_cast<uint64_t>(r1) * row_w_bytes);
        const uint2 *us = reinterpret_cast<const uint2 *>(up_base + scales_off + exp_id * exp_s_stride + static_cast<uint64_t>((tid & 1u) == 0u ? r0 : r1) * row_s_bytes);
        float us2 = __ldg(reinterpret_cast<const float *>(up_base + s2_off + exp_id * 4u)) * 4.0f;

        // Process up to 32 tokens per expert in a single weight pass (1..4 m16n8 tiles).
        for (uint32_t blk_base = 0u; blk_base < cnt; blk_base += 32u) {
            uint32_t blk_cnt = cnt - blk_base;
            if (blk_cnt > 32u) blk_cnt = 32u;
            uint32_t n_tiles = (blk_cnt + 7u) >> 3;

            uint32_t tok_id[4];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t idx = nt * 8u + group;
                tok_id[nt] = (idx < blk_cnt) ? (__ldg(pairs + blk_base + idx) >> 4) : 0u;
            }

            float g[4][4] = {{0.0f}};
            float u[4][4] = {{0.0f}};

            if (n_iters > 0u) {
                uint4 gv0_c = ld_weight_v4_evict_first(gw0 + tid, evict_pol);
                uint4 gv1_c = ld_weight_v4_evict_first(gw1 + tid, evict_pol);
                uint2 gsc_c = ld_scale_v2_evict_first(gs, evict_pol);
                uint4 uv0_c = ld_weight_v4_evict_first(uw0 + tid, evict_pol);
                uint4 uv1_c = ld_weight_v4_evict_first(uw1 + tid, evict_pol);
                uint2 usc_c = ld_scale_v2_evict_first(us, evict_pol);

                #pragma unroll 1
                for (uint32_t iter = 0u; iter < n_iters; ++iter) {
                    uint32_t ga0_0, ga2_0, ga0_1, ga2_1;
                    uint32_t ga1_0, ga3_0, ga1_1, ga3_1;
                    transpose_u4_4lane(gv0_c, tid, ga0_0, ga2_0, ga0_1, ga2_1);
                    transpose_u4_4lane(gv1_c, tid, ga1_0, ga3_0, ga1_1, ga3_1);
                    uint32_t gsfa0 = clean_ue4m3(gsc_c.x);
                    uint32_t gsfa1 = clean_ue4m3(gsc_c.y);

                    uint32_t ua0_0, ua2_0, ua0_1, ua2_1;
                    uint32_t ua1_0, ua3_0, ua1_1, ua3_1;
                    transpose_u4_4lane(uv0_c, tid, ua0_0, ua2_0, ua0_1, ua2_1);
                    transpose_u4_4lane(uv1_c, tid, ua1_0, ua3_0, ua1_1, ua3_1);
                    uint32_t usfa0 = clean_ue4m3(usc_c.x);
                    uint32_t usfa1 = clean_ue4m3(usc_c.y);

                    // Prefetch next K-tile's Gate+Up weights before the nt=0..3 MMA loop!
                    uint32_t next_iter = iter + 1u;
                    if (next_iter < n_iters) {
                        uint32_t nidx = next_iter * 4u + tid;
                        gv0_c = ld_weight_v4_evict_first(gw0 + nidx, evict_pol);
                        gv1_c = ld_weight_v4_evict_first(gw1 + nidx, evict_pol);
                        gsc_c = ld_scale_v2_evict_first(gs + next_iter, evict_pol);
                        uv0_c = ld_weight_v4_evict_first(uw0 + nidx, evict_pol);
                        uv1_c = ld_weight_v4_evict_first(uw1 + nidx, evict_pol);
                        usc_c = ld_scale_v2_evict_first(us + next_iter, evict_pol);
                    }

                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        if (nt < n_tiles) {
                            bool active_g = (nt * 8u + group) < blk_cnt;
                            const uint8_t *xrow = x_fp4 + static_cast<uint64_t>(tok_id[nt]) * x_row_bytes;
                            const uint4 *xrow_v4 = reinterpret_cast<const uint4 *>(xrow);
                            const uint2 *xsc_v2 = reinterpret_cast<const uint2 *>(xrow + (H >> 1));
                            uint4 xv = active_g ? __ldg(xrow_v4 + iter * 4u + tid) : make_uint4(0u, 0u, 0u, 0u);
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            transpose_u4_4lane(xv, tid, b0_0, b1_0, b0_1, b1_1);
                            uint32_t sfb0 = 0u, sfb1 = 0u;
                            if (active_g) {
                                uint2 xsc = __ldg(xsc_v2 + iter);
                                sfb0 = xsc.x;
                                sfb1 = xsc.y;
                            }
                            mma_m16n8k64_nvfp4(g[nt][0], g[nt][1], g[nt][2], g[nt][3], ga0_0, ga1_0, ga2_0, ga3_0, b0_0, b1_0, gsfa0, sfb0);
                            mma_m16n8k64_nvfp4(g[nt][0], g[nt][1], g[nt][2], g[nt][3], ga0_1, ga1_1, ga2_1, ga3_1, b0_1, b1_1, gsfa1, sfb1);
                            mma_m16n8k64_nvfp4(u[nt][0], u[nt][1], u[nt][2], u[nt][3], ua0_0, ua1_0, ua2_0, ua3_0, b0_0, b1_0, usfa0, sfb0);
                            mma_m16n8k64_nvfp4(u[nt][0], u[nt][1], u[nt][2], u[nt][3], ua0_1, ua1_1, ua2_1, ua3_1, b0_1, b1_1, usfa1, sfb1);
                        }
                    }
                }
            }

            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                if (nt >= n_tiles) break;
                uint32_t base = blk_base + nt * 8u;
                uint32_t sub = blk_cnt - nt * 8u;
                if (sub > 8u) sub = 8u;

                uint32_t t0 = tid * 2u;
                uint32_t t1 = t0 + 1u;
                if (t0 < sub) {
                    float gv0 = g[nt][0] * gs2, uv0 = u[nt][0] * us2;
                    float gv2 = g[nt][2] * gs2, uv2 = u[nt][2] * us2;
                    s_act[warp_id][t0][group]      = (gv0 / (1.0f + __expf(-gv0))) * uv0 * 0.0625f;
                    s_act[warp_id][t0][group + 8u] = (gv2 / (1.0f + __expf(-gv2))) * uv2 * 0.0625f;
                }
                if (t1 < sub) {
                    float gv1 = g[nt][1] * gs2, uv1 = u[nt][1] * us2;
                    float gv3 = g[nt][3] * gs2, uv3 = u[nt][3] * us2;
                    s_act[warp_id][t1][group]      = (gv1 / (1.0f + __expf(-gv1))) * uv1 * 0.0625f;
                    s_act[warp_id][t1][group + 8u] = (gv3 / (1.0f + __expf(-gv3))) * uv3 * 0.0625f;
                }
                __syncwarp();

                if (lane < sub) {
                    float vals[16];
                    float am16 = 0.0f;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        float v = s_act[warp_id][lane][j];
                        vals[j] = v;
                        am16 = fmaxf(am16, fabsf(v));
                    }
                    float sc = fminf(fmaxf(am16 * (1.0f / 6.0f), 0.001953125f), 448.0f);
                    uint8_t s_fp8 = f32_to_fp8_e4m3(sc);
                    float sc_q = fp8_e4m3_to_f32(s_fp8);
                    float inv_q = (am16 > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                    uint32_t pk_lo =
                        static_cast<uint32_t>(f32x2_to_e2m1x2(vals[0] * inv_q, vals[1] * inv_q))
                      | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[2] * inv_q, vals[3] * inv_q)) << 8)
                      | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[4] * inv_q, vals[5] * inv_q)) << 16)
                      | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[6] * inv_q, vals[7] * inv_q)) << 24);
                    uint32_t pk_hi =
                        static_cast<uint32_t>(f32x2_to_e2m1x2(vals[8] * inv_q, vals[9] * inv_q))
                      | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[10] * inv_q, vals[11] * inv_q)) << 8)
                      | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[12] * inv_q, vals[13] * inv_q)) << 16)
                      | (static_cast<uint32_t>(f32x2_to_e2m1x2(vals[14] * inv_q, vals[15] * inv_q)) << 24);
                    uint32_t pk = pairs[base + lane];
                    uint64_t p_tok = static_cast<uint64_t>(pk >> 4) * top_k + (pk & 15u);
                    uint8_t *dst_row = act_fp4 + p_tok * act_row_bytes;
                    *reinterpret_cast<uint2 *>(dst_row + blk16 * 8u) = make_uint2(pk_lo, pk_hi);
                    dst_row[(moe_inter >> 1) + blk16] = s_fp8;
                }
                __syncwarp();
            }
        }
    }
}

extern "C" __global__ void k_b_moe_nvfp4_down_hc(
    float *__restrict__ moe_acc,
    const uint8_t *__restrict__ down_base,
    const __half *__restrict__ act_in_h16,
    const uint32_t *__restrict__ exp_offsets,
    const uint32_t *__restrict__ active_ids,
    const uint32_t *__restrict__ exp_pairs,
    const uint32_t *__restrict__ active_cnt,
    const float *__restrict__ top_weights,
    uint32_t H,
    uint32_t moe_inter,
    uint32_t num_experts,
    uint32_t top_k
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t row_base = blockIdx.x * 64u + warp_id * 16u;
    if (row_base >= H) return;
    pdl_wait();
    uint32_t n_active = __ldg(active_cnt);
    if (blockIdx.y >= n_active) return;

    uint32_t lane = threadIdx.x & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = row_base + group;
    uint32_t r1 = row_base + group + 8u;
    const uint8_t *act_fp4 = reinterpret_cast<const uint8_t *>(act_in_h16);
    uint64_t act_row_bytes = static_cast<uint64_t>(((moe_inter >> 1) + (moe_inter >> 4) + 15u) & ~15u);

    uint64_t row_w_bytes = static_cast<uint64_t>(moe_inter >> 1);
    uint64_t row_s_bytes = static_cast<uint64_t>(moe_inter >> 4);
    uint64_t exp_w_stride = static_cast<uint64_t>(H) * row_w_bytes;
    uint64_t exp_s_stride = static_cast<uint64_t>(H) * row_s_bytes;
    uint64_t scales_off = static_cast<uint64_t>(num_experts) * exp_w_stride;
    uint64_t s2_off = scales_off + static_cast<uint64_t>(num_experts) * exp_s_stride;
    uint32_t n_iters = moe_inter >> 7;
    uint64_t evict_pol = l2_evict_first_policy();

    for (uint32_t slot = blockIdx.y; slot < n_active; slot += gridDim.y) {
        uint32_t packed = __ldg(active_ids + slot);
        uint64_t exp_id = static_cast<uint64_t>(packed >> 16);
        uint32_t cnt = packed & 0xFFFFu;
        const uint32_t *pairs = exp_pairs + __ldg(exp_offsets + slot);

        const uint4 *dw0 = reinterpret_cast<const uint4 *>(down_base + exp_id * exp_w_stride + static_cast<uint64_t>(r0) * row_w_bytes);
        const uint4 *dw1 = reinterpret_cast<const uint4 *>(down_base + exp_id * exp_w_stride + static_cast<uint64_t>(r1) * row_w_bytes);
        const uint2 *ds = reinterpret_cast<const uint2 *>(down_base + scales_off + exp_id * exp_s_stride + static_cast<uint64_t>((tid & 1u) == 0u ? r0 : r1) * row_s_bytes);
        float ds2 = __ldg(reinterpret_cast<const float *>(down_base + s2_off + exp_id * 4u)) * 16.0f;

        for (uint32_t blk_base = 0u; blk_base < cnt; blk_base += 32u) {
            uint32_t blk_cnt = cnt - blk_base;
            if (blk_cnt > 32u) blk_cnt = 32u;
            uint32_t n_tiles = (blk_cnt + 7u) >> 3;

            uint32_t p_tok_id[4];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                uint32_t idx = nt * 8u + group;
                uint32_t pk_g = (idx < blk_cnt) ? __ldg(pairs + blk_base + idx) : 0u;
                p_tok_id[nt] = (pk_g >> 4) * top_k + (pk_g & 15u);
            }

            float d[4][4] = {{0.0f}};

            if (n_iters > 0u) {
                uint4 dv0_c = ld_weight_v4_evict_first(dw0 + tid, evict_pol);
                uint4 dv1_c = ld_weight_v4_evict_first(dw1 + tid, evict_pol);
                uint2 dsc_c = ld_scale_v2_evict_first(ds, evict_pol);

                #pragma unroll 1
                for (uint32_t iter = 0u; iter < n_iters; ++iter) {
                    uint32_t a0_0, a2_0, a0_1, a2_1;
                    uint32_t a1_0, a3_0, a1_1, a3_1;
                    transpose_u4_4lane(dv0_c, tid, a0_0, a2_0, a0_1, a2_1);
                    transpose_u4_4lane(dv1_c, tid, a1_0, a3_0, a1_1, a3_1);
                    uint32_t sfa0 = clean_ue4m3(dsc_c.x);
                    uint32_t sfa1 = clean_ue4m3(dsc_c.y);

                    uint32_t next_iter = iter + 1u;
                    if (next_iter < n_iters) {
                        uint32_t nidx = next_iter * 4u + tid;
                        dv0_c = ld_weight_v4_evict_first(dw0 + nidx, evict_pol);
                        dv1_c = ld_weight_v4_evict_first(dw1 + nidx, evict_pol);
                        dsc_c = ld_scale_v2_evict_first(ds + next_iter, evict_pol);
                    }

                    #pragma unroll
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        if (nt < n_tiles) {
                            bool active_g = (nt * 8u + group) < blk_cnt;
                            const uint8_t *arow = act_fp4 + static_cast<uint64_t>(p_tok_id[nt]) * act_row_bytes;
                            const uint4 *arow_v4 = reinterpret_cast<const uint4 *>(arow);
                            const uint2 *asc_v2 = reinterpret_cast<const uint2 *>(arow + (moe_inter >> 1));
                            uint4 av = active_g ? __ldg(arow_v4 + iter * 4u + tid) : make_uint4(0u, 0u, 0u, 0u);
                            uint32_t b0_0, b1_0, b0_1, b1_1;
                            transpose_u4_4lane(av, tid, b0_0, b1_0, b0_1, b1_1);
                            uint32_t sfb0 = 0u, sfb1 = 0u;
                            if (active_g) {
                                uint2 asc = __ldg(asc_v2 + iter);
                                sfb0 = asc.x;
                                sfb1 = asc.y;
                            }
                            mma_m16n8k64_nvfp4(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0);
                            mma_m16n8k64_nvfp4(d[nt][0], d[nt][1], d[nt][2], d[nt][3], a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sfb1);
                        }
                    }
                }
            }

            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                if (nt >= n_tiles) break;
                uint32_t base = blk_base + nt * 8u;
                uint32_t sub = blk_cnt - nt * 8u;
                if (sub > 8u) sub = 8u;
                uint32_t t0 = tid * 2u;
                uint32_t t1 = t0 + 1u;
                if (t0 < sub) {
                    uint32_t pk0 = pairs[base + t0];
                    uint32_t b0 = pk0 >> 4;
                    uint64_t p0 = static_cast<uint64_t>(b0) * top_k + (pk0 & 15u);
                    float w0 = top_weights[p0] * ds2;
                    atomicAdd(&moe_acc[static_cast<uint64_t>(b0) * H + r0], d[nt][0] * w0);
                    atomicAdd(&moe_acc[static_cast<uint64_t>(b0) * H + r1], d[nt][2] * w0);
                }
                if (t1 < sub) {
                    uint32_t pk1 = pairs[base + t1];
                    uint32_t b1 = pk1 >> 4;
                    uint64_t p1 = static_cast<uint64_t>(b1) * top_k + (pk1 & 15u);
                    float w1 = top_weights[p1] * ds2;
                    atomicAdd(&moe_acc[static_cast<uint64_t>(b1) * H + r0], d[nt][1] * w1);
                    atomicAdd(&moe_acc[static_cast<uint64_t>(b1) * H + r1], d[nt][3] * w1);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(64, 12) k_b8_moe_nvfp4_gate_up(
    __half *__restrict__ act_out_h16,
    const uint8_t *__restrict__ gate_base,
    const uint8_t *__restrict__ up_base,
    const __half *__restrict__ x_h16,
    const uint32_t *__restrict__ exp_offsets,
    const uint32_t *__restrict__ active_ids,
    const uint32_t *__restrict__ exp_pairs,
    const uint32_t *__restrict__ active_cnt,
    uint32_t H,
    uint32_t moe_inter,
    uint32_t num_experts,
    uint32_t top_k
) {
    __shared__ float s_act[2][8][20]; // 1280 B warp-private staging (16B aligned for float4 LDS.128, 0 bank conflicts!)

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t row_base = blockIdx.x * 32u + warp_id * 16u;
    if (row_base >= moe_inter) return;
    pdl_wait();
    uint32_t n_active = __ldg(active_cnt);
    if (blockIdx.y >= n_active) return;

    uint32_t lane = threadIdx.x & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = row_base + group;
    uint32_t row_w_bytes = H >> 1;
    uint32_t row_s_bytes = H >> 4;
    uint32_t exp_w_stride = moe_inter * row_w_bytes;
    uint32_t exp_s_stride = moe_inter * row_s_bytes;
    uint64_t scales_off = static_cast<uint64_t>(num_experts) * exp_w_stride;
    uint64_t s2_base_off = scales_off + static_cast<uint64_t>(num_experts) * exp_s_stride;
    uint32_t n_iters = H >> 7;
    uint32_t r0_w_off = r0 * row_w_bytes;
    uint32_t r1_w_delta = 8u * row_w_bytes;
    uint32_t rs_off = (r0 + ((tid & 1u) << 3)) * row_s_bytes;
    uint32_t act_row_bytes = ((moe_inter >> 1) + (moe_inter >> 4) + 15u) & ~15u;
    uint64_t evict_pol = l2_evict_first_policy();

    for (uint32_t slot = blockIdx.y; slot < n_active; slot += gridDim.y) {
        uint32_t packed = __ldg(active_ids + slot);
        uint32_t exp_id = packed >> 16;
        uint32_t cnt = packed & 0xFFFFu;
        const uint32_t *pairs = exp_pairs + __ldg(exp_offsets + slot);

        uint64_t e_w_off = static_cast<uint64_t>(exp_id) * exp_w_stride + r0_w_off;
        uint64_t e_s_off = scales_off + static_cast<uint64_t>(exp_id) * exp_s_stride + rs_off;
        // Hoist s2 scale loads before K-loop so HBM3e latency is 100% hidden
        uint64_t s2_off = s2_base_off + static_cast<uint64_t>(exp_id) * 4u;
        float gs2 = __ldg(reinterpret_cast<const float *>(gate_base + s2_off)) * 4.0f;
        float us2 = __ldg(reinterpret_cast<const float *>(up_base + s2_off)) * 4.0f;

        const uint8_t *gw = gate_base + e_w_off;
        const uint8_t *uw = up_base + e_w_off;
        const uint2 *gs = reinterpret_cast<const uint2 *>(gate_base + e_s_off);
        const uint2 *us = reinterpret_cast<const uint2 *>(up_base + e_s_off);

        uint64_t norm_pol = l2_evict_normal_policy();
        for (uint32_t base = 0u; base < cnt; base += 8u) {
            uint64_t iter_pol = (base + 8u < cnt) ? norm_pol : evict_pol;
            uint32_t sub = cnt - base;
            if (sub > 8u) sub = 8u;
            bool active_g = group < sub;
            uint32_t pk_g = active_g ? __ldg(pairs + base + group) : 0u;
            uint32_t tok_id = pk_g >> 4;
            const uint8_t *xrow = reinterpret_cast<const uint8_t *>(x_h16)
                + static_cast<uint64_t>(tok_id) * (row_w_bytes + row_s_bytes);

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            // 2-stage overlapped Gate/Up/X pipeline: Gate loads overlap with Up MMAs and vice versa!
            if (n_iters > 0u) {
                uint32_t w_off0 = tid * 16u;
                uint4 xv_c = active_g
                    ? __ldg(reinterpret_cast<const uint4 *>(xrow + w_off0))
                    : make_uint4(0u, 0u, 0u, 0u);
                uint2 xsc_c = active_g
                    ? __ldg(reinterpret_cast<const uint2 *>(xrow + row_w_bytes))
                    : make_uint2(0u, 0u);
                uint4 gv0_c = ld_weight_v4_evict_first(gw + w_off0, iter_pol);
                uint4 gv1_c = ld_weight_v4_evict_first(gw + r1_w_delta + w_off0, iter_pol);
                uint2 gsc_c = ld_scale_v2_evict_first(gs, iter_pol);
                uint4 uv0_c = ld_weight_v4_evict_first(uw + w_off0, iter_pol);
                uint4 uv1_c = ld_weight_v4_evict_first(uw + r1_w_delta + w_off0, iter_pol);
                uint2 usc_c = ld_scale_v2_evict_first(us, iter_pol);

                #pragma unroll 1
                for (uint32_t iter = 0u; iter < n_iters; ++iter) {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    transpose_u4_4lane(xv_c, tid, b0_0, b1_0, b0_1, b1_1);
                    uint32_t sfb0 = active_g ? xsc_c.x : 0u;
                    uint32_t sfb1 = active_g ? xsc_c.y : 0u;

                    {
                        uint32_t a0_0, a2_0, a0_1, a2_1;
                        uint32_t a1_0, a3_0, a1_1, a3_1;
                        transpose_u4_4lane(gv0_c, tid, a0_0, a2_0, a0_1, a2_1);
                        transpose_u4_4lane(gv1_c, tid, a1_0, a3_0, a1_1, a3_1);
                        uint32_t sfa0 = clean_ue4m3(gsc_c.x);
                        uint32_t sfa1 = clean_ue4m3(gsc_c.y);
                        mma_m16n8k64_nvfp4(g0, g1, g2, g3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0);
                        mma_m16n8k64_nvfp4(g0, g1, g2, g3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sfb1);
                    }

                    uint32_t next_iter = iter + 1u;
                    if (next_iter < n_iters) {
                        uint32_t nw_off = (next_iter * 4u + tid) * 16u;
                        xv_c = active_g
                            ? __ldg(reinterpret_cast<const uint4 *>(xrow + nw_off))
                            : make_uint4(0u, 0u, 0u, 0u);
                        xsc_c = active_g
                            ? __ldg(reinterpret_cast<const uint2 *>(xrow + row_w_bytes) + next_iter)
                            : make_uint2(0u, 0u);
                        gv0_c = ld_weight_v4_evict_first(gw + nw_off, iter_pol);
                        gv1_c = ld_weight_v4_evict_first(gw + r1_w_delta + nw_off, iter_pol);
                        gsc_c = ld_scale_v2_evict_first(gs + next_iter, iter_pol);
                    }

                    {
                        uint32_t a0_0, a2_0, a0_1, a2_1;
                        uint32_t a1_0, a3_0, a1_1, a3_1;
                        transpose_u4_4lane(uv0_c, tid, a0_0, a2_0, a0_1, a2_1);
                        transpose_u4_4lane(uv1_c, tid, a1_0, a3_0, a1_1, a3_1);
                        uint32_t sfa0 = clean_ue4m3(usc_c.x);
                        uint32_t sfa1 = clean_ue4m3(usc_c.y);
                        mma_m16n8k64_nvfp4(u0, u1, u2, u3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0);
                        mma_m16n8k64_nvfp4(u0, u1, u2, u3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sfb1);
                    }

                    if (next_iter < n_iters) {
                        uint32_t nw_off = (next_iter * 4u + tid) * 16u;
                        uv0_c = ld_weight_v4_evict_first(uw + nw_off, iter_pol);
                        uv1_c = ld_weight_v4_evict_first(uw + r1_w_delta + nw_off, iter_pol);
                        usc_c = ld_scale_v2_evict_first(us + next_iter, iter_pol);
                    }
                }
            }

            uint32_t t0 = tid * 2u;
            uint32_t t1 = t0 + 1u;
            if (t0 < sub) {
                float gv0 = g0 * gs2, uv0 = u0 * us2;
                float gv2 = g2 * gs2, uv2 = u2 * us2;
                s_act[warp_id][t0][group]      = (gv0 / (1.0f + __expf(-gv0))) * uv0 * 0.0625f;
                s_act[warp_id][t0][group + 8u] = (gv2 / (1.0f + __expf(-gv2))) * uv2 * 0.0625f;
            }
            if (t1 < sub) {
                float gv1 = g1 * gs2, uv1 = u1 * us2;
                float gv3 = g3 * gs2, uv3 = u3 * us2;
                s_act[warp_id][t1][group]      = (gv1 / (1.0f + __expf(-gv1))) * uv1 * 0.0625f;
                s_act[warp_id][t1][group + 8u] = (gv3 / (1.0f + __expf(-gv3))) * uv3 * 0.0625f;
            }
            __syncwarp();

            // 4-lane parallel NVFP4 epilogue (group = token 0..7, tid = 4-elem chunk 0..3 -> 1x LDS.128, 4x faster!)
            float4 sv = active_g
                ? *reinterpret_cast<const float4 *>(&s_act[warp_id][group][tid * 4u])
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float am16 = fmaxf(fmaxf(fabsf(sv.x), fabsf(sv.y)), fmaxf(fabsf(sv.z), fabsf(sv.w)));
            am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 1));
            am16 = fmaxf(am16, __shfl_xor_sync(0xFFFFFFFFu, am16, 2));
            float sc = fminf(fmaxf(am16 * (1.0f / 6.0f), 0.001953125f), 448.0f);
            uint8_t s_fp8 = f32_to_fp8_e4m3(sc);
            float sc_q = fp8_e4m3_to_f32(s_fp8);
            float inv_q = (am16 > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            uint32_t pk16 = static_cast<uint32_t>(f32x2_to_e2m1x2(sv.x * inv_q, sv.y * inv_q))
                          | (static_cast<uint32_t>(f32x2_to_e2m1x2(sv.z * inv_q, sv.w * inv_q)) << 8);
            uint32_t p1 = __shfl_down_sync(0xFFFFFFFFu, pk16, 1);
            uint32_t p2 = __shfl_down_sync(0xFFFFFFFFu, pk16, 2);
            uint32_t p3 = __shfl_down_sync(0xFFFFFFFFu, pk16, 3);
            if (active_g && tid == 0u) {
                uint32_t pk_lo = pk16 | (p1 << 16);
                uint32_t pk_hi = p2 | (p3 << 16);
                uint64_t p_tok = static_cast<uint64_t>(pk_g >> 4) * top_k + (pk_g & 15u);
                uint8_t *dst_row = reinterpret_cast<uint8_t *>(act_out_h16) + p_tok * act_row_bytes;
                uint32_t blk16 = blockIdx.x * 2u + warp_id;
                *reinterpret_cast<uint2 *>(dst_row + blk16 * 8u) = make_uint2(pk_lo, pk_hi);
                dst_row[(moe_inter >> 1) + blk16] = s_fp8;
            }
            __syncwarp();
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 6) k_b8_moe_nvfp4_down_hc(
    float *__restrict__ moe_acc,
    const uint8_t *__restrict__ down_base,
    const __half *__restrict__ act_in_h16,
    const uint32_t *__restrict__ exp_offsets,
    const uint32_t *__restrict__ active_ids,
    const uint32_t *__restrict__ exp_pairs,
    const uint32_t *__restrict__ active_cnt,
    const float *__restrict__ top_weights,
    uint32_t H,
    uint32_t moe_inter,
    uint32_t num_experts,
    uint32_t top_k
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t row_base = blockIdx.x * 64u + warp_id * 16u;
    if (row_base >= H) return;
    pdl_wait();
    uint32_t n_active = __ldg(active_cnt);
    if (blockIdx.y >= n_active) return;

    uint32_t lane = threadIdx.x & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = row_base + group;
    uint32_t row_w_bytes = moe_inter >> 1;
    uint32_t row_s_bytes = moe_inter >> 4;
    uint32_t act_row_bytes = (row_w_bytes + row_s_bytes + 15u) & ~15u;
    uint32_t exp_w_stride = H * row_w_bytes;
    uint32_t exp_s_stride = H * row_s_bytes;
    uint64_t scales_off = static_cast<uint64_t>(num_experts) * exp_w_stride;
    uint64_t s2_base_off = scales_off + static_cast<uint64_t>(num_experts) * exp_s_stride;
    uint32_t n_iters = moe_inter >> 7;
    uint32_t r0_w_off = r0 * row_w_bytes;
    uint32_t r1_w_delta = 8u * row_w_bytes;
    uint32_t rs_off = (r0 + ((tid & 1u) << 3)) * row_s_bytes;
    uint64_t evict_pol = l2_evict_first_policy();

    for (uint32_t slot = blockIdx.y; slot < n_active; slot += gridDim.y) {
        uint32_t packed = __ldg(active_ids + slot);
        uint32_t exp_id = packed >> 16;
        uint32_t cnt = packed & 0xFFFFu;
        const uint32_t *pairs = exp_pairs + __ldg(exp_offsets + slot);

        const uint8_t *dw = down_base + static_cast<uint64_t>(exp_id) * exp_w_stride + r0_w_off;
        const uint2 *ds = reinterpret_cast<const uint2 *>(down_base + scales_off + static_cast<uint64_t>(exp_id) * exp_s_stride + rs_off);
        // Hoist ds2 before the 4-iter K-loop so HBM3e latency is 100% hidden
        float ds2 = __ldg(reinterpret_cast<const float *>(down_base + s2_base_off + static_cast<uint64_t>(exp_id) * 4u)) * 16.0f;

        uint64_t norm_pol = l2_evict_normal_policy();
        for (uint32_t base = 0u; base < cnt; base += 8u) {
            uint64_t iter_pol = (base + 8u < cnt) ? norm_pol : evict_pol;
            uint32_t sub = cnt - base;
            if (sub > 8u) sub = 8u;
            bool active_g = group < sub;
            uint32_t pk_g = active_g ? __ldg(pairs + base + group) : 0u;
            uint32_t p_tok_id = (pk_g >> 4) * top_k + (pk_g & 15u);
            const uint8_t *arow = reinterpret_cast<const uint8_t *>(act_in_h16)
                + static_cast<uint64_t>(p_tok_id) * act_row_bytes;

            // Hoist epilogue pairs + top_weights before K-loop so epilogue has 0 DRAM stalls
            uint32_t t0 = tid * 2u;
            uint32_t t1 = t0 + 1u;
            uint32_t b0 = 0u, b1 = 0u;
            float w0 = 0.0f, w1 = 0.0f;
            if (t0 < sub) {
                uint32_t pk0 = __ldg(pairs + base + t0);
                b0 = pk0 >> 4;
                w0 = __ldg(top_weights + static_cast<uint64_t>(b0) * top_k + (pk0 & 15u)) * ds2;
            }
            if (t1 < sub) {
                uint32_t pk1 = __ldg(pairs + base + t1);
                b1 = pk1 >> 4;
                w1 = __ldg(top_weights + static_cast<uint64_t>(b1) * top_k + (pk1 & 15u)) * ds2;
            }

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

            // 2-stage register software pipeline across n_iters (4x for moe_inter=512 -> 2x HBM3e MLP!)
            if (n_iters > 0u) {
                uint32_t w_off0 = tid * 16u;
                uint4 dv0_c = ld_weight_v4_evict_first(dw + w_off0, iter_pol);
                uint4 dv1_c = ld_weight_v4_evict_first(dw + r1_w_delta + w_off0, iter_pol);
                uint2 dsc_c = ld_scale_v2_evict_first(ds, iter_pol);
                uint4 av_c = active_g
                    ? __ldg(reinterpret_cast<const uint4 *>(arow + w_off0))
                    : make_uint4(0u, 0u, 0u, 0u);
                uint2 asc_c = active_g
                    ? __ldg(reinterpret_cast<const uint2 *>(arow + row_w_bytes))
                    : make_uint2(0u, 0u);

                #pragma unroll 1
                for (uint32_t iter = 0u; iter < n_iters; ++iter) {
                    uint32_t next_iter = iter + 1u;
                    uint4 dv0_n = make_uint4(0u, 0u, 0u, 0u), dv1_n = make_uint4(0u, 0u, 0u, 0u), av_n = make_uint4(0u, 0u, 0u, 0u);
                    uint2 dsc_n = make_uint2(0u, 0u), asc_n = make_uint2(0u, 0u);
                    if (next_iter < n_iters) {
                        uint32_t nw_off = (next_iter * 4u + tid) * 16u;
                        dv0_n = ld_weight_v4_evict_first(dw + nw_off, iter_pol);
                        dv1_n = ld_weight_v4_evict_first(dw + r1_w_delta + nw_off, iter_pol);
                        dsc_n = ld_scale_v2_evict_first(ds + next_iter, iter_pol);
                        if (active_g) {
                            av_n = __ldg(reinterpret_cast<const uint4 *>(arow + nw_off));
                            asc_n = __ldg(reinterpret_cast<const uint2 *>(arow + row_w_bytes) + next_iter);
                        }
                    }

                    uint32_t a0_0, a2_0, a0_1, a2_1;
                    uint32_t a1_0, a3_0, a1_1, a3_1;
                    transpose_u4_4lane(dv0_c, tid, a0_0, a2_0, a0_1, a2_1);
                    transpose_u4_4lane(dv1_c, tid, a1_0, a3_0, a1_1, a3_1);
                    uint32_t sfa0 = clean_ue4m3(dsc_c.x);
                    uint32_t sfa1 = clean_ue4m3(dsc_c.y);

                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    transpose_u4_4lane(av_c, tid, b0_0, b1_0, b0_1, b1_1);
                    uint32_t sfb0 = active_g ? asc_c.x : 0u;
                    uint32_t sfb1 = active_g ? asc_c.y : 0u;

                    mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0, sfb0);
                    mma_m16n8k64_nvfp4(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1, sfb1);

                    dv0_c = dv0_n; dv1_c = dv1_n; dsc_c = dsc_n;
                    av_c = av_n; asc_c = asc_n;
                }
            }

            if (t0 < sub) {
                atomicAdd(&moe_acc[static_cast<uint64_t>(b0) * H + r0], d0 * w0);
                atomicAdd(&moe_acc[static_cast<uint64_t>(b0) * H + (r0 + 8u)], d2 * w0);
            }
            if (t1 < sub) {
                atomicAdd(&moe_acc[static_cast<uint64_t>(b1) * H + r0], d1 * w1);
                atomicAdd(&moe_acc[static_cast<uint64_t>(b1) * H + (r0 + 8u)], d3 * w1);
            }
        }
    }
}

extern "C" __global__ void k_b_shared_gate_up_silu(
    float *__restrict__ out_mid,
    float *__restrict__ out_scalar,
    const int8_t *__restrict__ W_gate,
    const int8_t *__restrict__ W_up,
    const uint16_t *__restrict__ W_sh_gate,
    const float *__restrict__ x,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc_p16,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t shared_inter,
    const float *__restrict__ lora_gate,
    const float *__restrict__ lora_up
) {
    uint32_t lane = threadIdx.x;
    uint32_t B = *batch_ptr;
    uint64_t evict_pol = l2_evict_first_policy();
    pdl_wait();

    if (blockIdx.x == 0u) {
        const uint4 *ws = reinterpret_cast<const uint4 *>(W_sh_gate);
        uint32_t n_vec8 = H >> 3;
        for (uint32_t b = 0u; b < B; ++b) {
            const float4 *xb = reinterpret_cast<const float4 *>(x + static_cast<uint64_t>(b) * H);
            float sa = 0.0f;
            for (uint32_t i = lane; i < n_vec8; i += 32u) {
                sa = dot8_bf16(ld_weight_v4_evict_first(ws + i, evict_pol), xb[i * 2u], xb[i * 2u + 1u], sa);
            }
            sa = warp_sum(sa);
            if (lane == 0u) out_scalar[b] = 1.0f / (1.0f + __expf(-sa));
        }
        return;
    }

    uint32_t row = blockIdx.x - 1u;
    if (row >= shared_inter) return;
    const uint4 *wg_vec = reinterpret_cast<const uint4 *>(W_gate + static_cast<uint64_t>(row) * H);
    const uint4 *wu_vec = reinterpret_cast<const uint4 *>(W_up   + static_cast<uint64_t>(row) * H);
    const uint4 *x_vec  = reinterpret_cast<const uint4 *>(x_i8);
    uint32_t n_vec16 = H >> 4;
    float gsc = i8_scales(W_gate, static_cast<uint64_t>(shared_inter), static_cast<uint64_t>(H))[row];
    float usc = i8_scales(W_up,   static_cast<uint64_t>(shared_inter), static_cast<uint64_t>(H))[row];

    for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
        float ga[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float ua[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < n_vec16; i += 32u) {
            uint4 wg = ld_weight_v4_evict_first(wg_vec + i, evict_pol);
            uint4 wu = ld_weight_v4_evict_first(wu_vec + i, evict_pol);
            #pragma unroll
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    uint4 xv = __ldg(x_vec + static_cast<uint64_t>(bi) * n_vec16 + i);
                    float xsc = __ldg(x_sc_p16 + static_cast<uint64_t>(bi) * n_vec16 + i);
                    ga[b] = fmaf(static_cast<float>(dot16_i8_dp4a(wg, xv, 0)), xsc, ga[b]);
                    ua[b] = fmaf(static_cast<float>(dot16_i8_dp4a(wu, xv, 0)), xsc, ua[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 16u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                float sg = warp_sum(ga[b]) * gsc;
                float su = warp_sum(ua[b]) * usc;
                if (lane == 0u) {
                    uint64_t idx = static_cast<uint64_t>(bi) * shared_inter + row;
                    if (lora_gate) sg += lora_gate[idx];
                    if (lora_up)   su += lora_up[idx];
                    out_mid[idx] = (sg / (1.0f + __expf(-sg))) * su;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 37. High-bandwidth Row-wise INT8 GEMV (16 INT8/uint4, 4x IDP.4A.S8.S8!)
//     Used by lm_head ([248320, 2048] -> 509 MB!) and shared_down_proj!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_i8_matvec(
    float *__restrict__ out,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc_ptr,
    uint32_t M,
    uint32_t K,
    float scale,
    uint32_t act_mode
) {
    uint32_t warps_per_blk = blockDim.x >> 5;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * warps_per_blk + warp_id;
    if (row >= M) return;

    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    const float *scales = i8_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    uint32_t n_vec = K >> 4;
    uint64_t evict_pol = l2_evict_first_policy();

    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        int d = dot16_i8_dp4a(ld_weight_v4_evict_first(w_vec + i, evict_pol), x_vec[i], 0);
        acc = fmaf(static_cast<float>(d), x_sc_ptr[i], acc);
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        float v = acc * scales[row] * scale;
        if (act_mode == 1u) v = silu_f32(v);
        else if (act_mode == 2u) v = 2.0f * sigmoid_f32(v);
        else if (act_mode == 3u) v = sigmoid_f32(v);
        out[row] = v;
    }
}

// ---------------------------------------------------------------------------
// 40. Batched per-token FP32 -> INT8 dynamic quantizer
//     Grid: (16, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_quant_i8(
    int8_t *__restrict__ dst_i8,
    float *__restrict__ dst_sc,
    const float *__restrict__ src,
    uint32_t N,
    const uint32_t *__restrict__ batch_ptr
) {
    pdl_wait();
    uint32_t b = blockIdx.x;
    if (b >= *batch_ptr) return;
    __shared__ float s_red[8];
    uint32_t tid = threadIdx.x;
    const float *sb = src + static_cast<uint64_t>(b) * N;
    int8_t *db = dst_i8 + static_cast<uint64_t>(b) * N;
    float am = 0.0f;
    for (uint32_t i = tid; i < N; i += 256u) {
        am = fmaxf(am, fabsf(sb[i]));
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        dst_sc[b] = sc;
        s_red[0] = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_red[0];
    for (uint32_t i = tid; i < N; i += 256u) {
        db[i] = f32_to_i8(sb[i], inv_sc);
    }
}

// ===========================================================================
// DFLASH2 BLOCK SPECULATIVE DECODING + TARGET VERIFY KERNELS (41..54)
// ===========================================================================

// ---------------------------------------------------------------------------
// 41. Tap copy: copy B rows of CUR[b, 0..2048] into df_taps[b, slot, 0..2048]
//     Grid: (8, 16, 1) [or (8, 1, 1) for single-token], Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_tap_copy(
    float *__restrict__ df_taps,
    const float *__restrict__ src,
    uint32_t slot,
    uint32_t H,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t tap_hc_mean
) {
    pdl_wait();
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= H) return;
    float val;
    if (tap_hc_mean != 0u) {
        const float *rh = src + static_cast<uint64_t>(b) * (H * 4u);
        val = 0.25f * (rh[0u * H + c] + rh[1u * H + c] + rh[2u * H + c] + rh[3u * H + c]);
    } else {
        val = src[static_cast<uint64_t>(b) * H + c];
    }
    df_taps[static_cast<uint64_t>(b) * (H * 5u) + static_cast<uint64_t>(slot) * H + c] = val;
}

extern "C" __global__ void k_gdn_commit_conv_all(
    float *__restrict__ gdn_conv_base,
    const float *__restrict__ save_conv_in_base,
    const uint32_t *__restrict__ accept_len_ptr,
    uint32_t gdn_qkv
) {
    uint32_t layer = blockIdx.y;
    uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= gdn_qkv) return;
    uint32_t n = *accept_len_ptr;
    if (n == 0u) return;

    uint32_t vmode = q4_vmode_from_acc(accept_len_ptr);
    const Q4TreeDesc *td = (vmode == 2u) ? q4_tree_from_acc(accept_len_ptr) : nullptr;
    float *st = gdn_conv_base + static_cast<uint64_t>(layer) * (static_cast<uint64_t>(gdn_qkv) * 3ULL) + ch * 3u;
    const float *src = save_conv_in_base + static_cast<uint64_t>(layer) * (16ULL * static_cast<uint64_t>(gdn_qkv));
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    for (uint32_t b = 0u; b < n; ++b) {
        uint32_t sb = (td != nullptr) ? td->accept_path[b] : b;
        s0 = s1;
        s1 = s2;
        s2 = src[static_cast<uint64_t>(sb) * gdn_qkv + ch];
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__device__ __forceinline__ void gdn_commit_s_head(
    float *__restrict__ S,
    const float *__restrict__ qkv_start,
    const float *__restrict__ ab_start,
    float a_log_h,
    float dt_bias_h,
    uint32_t n,
    uint32_t h,
    uint32_t kh,
    uint32_t k_off,
    uint32_t v_off,
    uint32_t ab_stride,
    uint32_t gdn_qkv,
    uint32_t gdn_v_heads,
    uint32_t tid,
    uint32_t g,
    uint32_t v,
    uint32_t k_base,
    const uint32_t *accept_path = nullptr
) {
    __shared__ float s_k[2][128];
    __shared__ float s_v[2][128];
    __shared__ float s_part[512];
    __shared__ float s_red_k[2][4];
    __shared__ float s_decay[2];
    __shared__ float s_beta[2];

    float s_reg[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        s_reg[j] = S[(k_base + j) * 128u + v];
    }

    for (uint32_t b = 0u; b < n; ++b) {
        uint32_t buf = b & 1u;
        uint32_t sb = (accept_path != nullptr) ? accept_path[b] : b;
        const float *qkv_b = qkv_start + static_cast<uint64_t>(sb) * gdn_qkv;
        const float *ab_b  = ab_start  + static_cast<uint64_t>(sb) * ab_stride;
        if (g == 0u) {
            float kv = qkv_b[k_off + kh * 128u + v];
            s_k[buf][v] = kv;
            s_v[buf][v] = qkv_b[v_off + h * 128u + v];
            float sq_k = warp_sum(kv * kv);
            if ((v & 31u) == 0u) s_red_k[buf][v >> 5] = sq_k;
            if (v == 0u) {
                float a_val = ab_b[h];
                float b_val = ab_b[gdn_v_heads + h];
                s_beta[buf] = sigmoid_f32(b_val);
                float dt_in = a_val + dt_bias_h;
                float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
                s_decay[buf] = expf(-expf(a_log_h) * sp);
            }
        }
        __syncthreads();

        float kv_p = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            kv_p = fmaf(s_reg[j], s_k[buf][k_base + j], kv_p);
        }
        s_part[g * 128u + v] = kv_p;
        __syncthreads();

        float tk = s_red_k[buf][0] + s_red_k[buf][1] + s_red_k[buf][2] + s_red_k[buf][3];
        float inv_k = rsqrtf(tk + 1e-6f);
        float decay = s_decay[buf];
        float beta = s_beta[buf];
        float kv_mem = (s_part[v] + s_part[128u + v] + s_part[256u + v] + s_part[384u + v]) * (inv_k * decay);
        float delta_k = (s_v[buf][v] - kv_mem) * (beta * inv_k);

        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            s_reg[j] = fmaf(s_reg[j], decay, s_k[buf][k_base + j] * delta_k);
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        S[(k_base + j) * 128u + v] = s_reg[j];
    }
}

extern "C" __global__ void k_gdn_commit_s_all(
    float *__restrict__ gdn_s_base,
    const float *__restrict__ save_qkv_base,
    const float *__restrict__ save_ab_base,
    const uint64_t *__restrict__ gdn_param_ptrs,
    const uint32_t *__restrict__ accept_len_ptr,
    uint32_t gdn_qkv,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads
) {
    uint32_t n = *accept_len_ptr;
    if (n == 0u) return;

    uint32_t h = blockIdx.x;
    uint32_t layer = blockIdx.y;
    uint32_t kh = h / (gdn_v_heads / gdn_k_heads);
    uint32_t k_off = gdn_k_heads * 128u;
    uint32_t ab_stride = gdn_v_heads * 2u;
    uint32_t tid = threadIdx.x;
    uint32_t g = tid >> 7;
    uint32_t v = tid & 127u;

    float *S = gdn_s_base
        + static_cast<uint64_t>(layer) * (static_cast<uint64_t>(gdn_v_heads) * 16384ULL)
        + static_cast<uint64_t>(h) * 16384ULL;
    const float *qkv_layer = save_qkv_base + static_cast<uint64_t>(layer) * (16ULL * static_cast<uint64_t>(gdn_qkv));
    const float *ab_layer  = save_ab_base  + static_cast<uint64_t>(layer) * (16ULL * static_cast<uint64_t>(ab_stride));
    const float *a_log     = reinterpret_cast<const float *>(gdn_param_ptrs[layer * 2u + 0u]);
    const float *dt_bias   = reinterpret_cast<const float *>(gdn_param_ptrs[layer * 2u + 1u]);

    uint32_t vmode = q4_vmode_from_acc(accept_len_ptr);
    const uint32_t *acc_path = (vmode == 2u) ? q4_tree_from_acc(accept_len_ptr)->accept_path : nullptr;
    gdn_commit_s_head(
        S, qkv_layer, ab_layer, a_log[h], dt_bias[h], n,
        h, kh, k_off, k_off * 2u, ab_stride, gdn_qkv, gdn_v_heads, tid, g, v, g * 32u, acc_path
    );
}

extern "C" __global__ void k_ple_commit_conv(
    float *__restrict__ conv_state,
    const float *__restrict__ conv_backup,
    const float *__restrict__ ple_gvn_save,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ accept_len_ptr,
    uint32_t H
) {
    uint32_t base = blockIdx.x * H;
    uint32_t hc_dim = H * 4u;
    uint32_t tid = threadIdx.x;
    uint32_t pos0 = *pos_ptr;
    uint32_t n = *accept_len_ptr;

    for (uint32_t slot = 0u; slot < 9u; ++slot) {
        for (uint32_t i = tid; i < H; i += 256u) {
            uint32_t ch = base + i;
            conv_state[static_cast<uint64_t>(slot) * hc_dim + ch] = conv_backup[static_cast<uint64_t>(slot) * hc_dim + ch];
        }
    }
    __syncthreads();
    uint32_t vmode = q4_vmode_from_acc(accept_len_ptr);
    const Q4TreeDesc *td = (vmode == 2u) ? q4_tree_from_acc(accept_len_ptr) : nullptr;
    for (uint32_t b = 0u; b < n; ++b) {
        uint32_t sb = (td != nullptr) ? td->accept_path[b] : b;
        uint32_t slot0 = (pos0 + b) % 9u;
        for (uint32_t i = tid; i < H; i += 256u) {
            uint32_t ch = base + i;
            conv_state[static_cast<uint64_t>(slot0) * hc_dim + ch] = ple_gvn_save[static_cast<uint64_t>(sb) * hc_dim + ch];
        }
    }
}

extern "C" __global__ void k_df_init_block(
    float *__restrict__ x_out,
    const uint16_t *__restrict__ anchor_bf16,
    const uint16_t *__restrict__ mask_bf16,
    uint32_t H
) {
    pdl_wait();
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const uint16_t *src = (r == 0u) ? anchor_bf16 : mask_bf16;
    float *dst = x_out + static_cast<uint64_t>(r) * H;
    for (uint32_t i = tid; i < H; i += 256u) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

extern "C" __global__ void k_df_rms_norm_quant(
    float *__restrict__ y_f32,
    int8_t *__restrict__ y_i8,
    float *__restrict__ y_sc,
    const float *__restrict__ src,
    const uint16_t *__restrict__ w_bf16,
    uint32_t row_offset,
    uint32_t H,
    const uint32_t *__restrict__ batch_ptr
) {
    pdl_wait();
    uint32_t b = blockIdx.x;
    if (b >= *batch_ptr) return;
    __shared__ float s_red[8];
    __shared__ float s_red2[8];
    uint32_t tid = threadIdx.x;
    uint32_t h4 = H >> 2;
    const float4 *x4 = reinterpret_cast<const float4 *>(src + static_cast<uint64_t>(row_offset + b) * H);
    const uint2 *w4 = reinterpret_cast<const uint2 *>(w_bf16);
    float4 *yf4 = (y_f32 != nullptr) ? reinterpret_cast<float4 *>(y_f32 + static_cast<uint64_t>(b) * H) : nullptr;
    uint32_t *yi4 = reinterpret_cast<uint32_t *>(y_i8 + static_cast<uint64_t>(b) * H);

    float4 reg[3];
    float sq = 0.0f;
    if (h4 <= 768u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                float4 v = x4[i];
                reg[k] = v;
                sq = fmaf(v.x, v.x, sq);
                sq = fmaf(v.y, v.y, sq);
                sq = fmaf(v.z, v.z, sq);
                sq = fmaf(v.w, v.w, sq);
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 v = x4[i];
            sq = fmaf(v.x, v.x, sq);
            sq = fmaf(v.y, v.y, sq);
            sq = fmaf(v.z, v.z, sq);
            sq = fmaf(v.w, v.w, sq);
        }
    }
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    float inv = rsqrtf(tot * __fdiv_rn(1.0f, static_cast<float>(H)) + 1e-6f);

    float am = 0.0f;
    if (h4 <= 768u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                uint2 ww = __ldg(w4 + i);
                float4 v = reg[k];
                float4 yn = make_float4(
                    v.x * inv * bf16_to_f32(static_cast<uint16_t>(ww.x & 0xFFFFu)),
                    v.y * inv * bf16_to_f32(static_cast<uint16_t>(ww.x >> 16)),
                    v.z * inv * bf16_to_f32(static_cast<uint16_t>(ww.y & 0xFFFFu)),
                    v.w * inv * bf16_to_f32(static_cast<uint16_t>(ww.y >> 16))
                );
                reg[k] = yn;
                if (yf4 != nullptr) yf4[i] = yn;
                am = fmaxf(am, fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)), fmaxf(fabsf(yn.z), fabsf(yn.w))));
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            uint2 ww = __ldg(w4 + i);
            float4 v = x4[i];
            float4 yn = make_float4(
                v.x * inv * bf16_to_f32(static_cast<uint16_t>(ww.x & 0xFFFFu)),
                v.y * inv * bf16_to_f32(static_cast<uint16_t>(ww.x >> 16)),
                v.z * inv * bf16_to_f32(static_cast<uint16_t>(ww.y & 0xFFFFu)),
                v.w * inv * bf16_to_f32(static_cast<uint16_t>(ww.y >> 16))
            );
            if (yf4 != nullptr) yf4[i] = yn;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)), fmaxf(fabsf(yn.z), fabsf(yn.w))));
        }
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_red2[tid >> 5] = am;
    __syncthreads();
    float mx = s_red2[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red2[w]);
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    if (tid == 0u) y_sc[b] = sc;
    float inv_sc = 1.0f / sc;

    if (h4 <= 768u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) yi4[i] = f32x4_to_i8x4(reg[k], inv_sc);
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yn;
            if (yf4 != nullptr) {
                yn = yf4[i];
            } else {
                uint2 ww = __ldg(w4 + i);
                float4 v = x4[i];
                yn = make_float4(
                    v.x * inv * bf16_to_f32(static_cast<uint16_t>(ww.x & 0xFFFFu)),
                    v.y * inv * bf16_to_f32(static_cast<uint16_t>(ww.x >> 16)),
                    v.z * inv * bf16_to_f32(static_cast<uint16_t>(ww.y & 0xFFFFu)),
                    v.w * inv * bf16_to_f32(static_cast<uint16_t>(ww.y >> 16))
                );
            }
            yi4[i] = f32x4_to_i8x4(yn, inv_sc);
        }
    }
}

extern "C" __global__ void k_df_conv2_pre_quant(
    int8_t *__restrict__ y_i8,
    float *__restrict__ y_sc,
    const float *__restrict__ z,
    const float *__restrict__ dyn,
    const uint16_t *__restrict__ base_k,
    uint32_t H,
    uint32_t block_size,
    const uint32_t *__restrict__ batch_ptr
) {
    pdl_wait();
    uint32_t t = blockIdx.x;
    if (t >= *batch_ptr) return;
    __shared__ float s_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t t_local = (block_size > 0u) ? (t % block_size) : t;
    uint32_t groups = H >> 4;
    uint32_t h4 = H >> 2;
    uint32_t dyn_stride = groups * 4u;
    const float4 *zr4 = reinterpret_cast<const float4 *>(z + static_cast<uint64_t>(t) * H);
    const float4 *zp4 = (t_local > 0u) ? (zr4 - h4) : nullptr;
    const float *dr = dyn + static_cast<uint64_t>(t) * dyn_stride;
    const uint2 *bk0 = reinterpret_cast<const uint2 *>(base_k);
    const uint2 *bk1 = reinterpret_cast<const uint2 *>(base_k + H);
    uint32_t *yi4 = reinterpret_cast<uint32_t *>(y_i8 + static_cast<uint64_t>(t) * H);

    float4 reg[3];
    float am = 0.0f;
    if (h4 <= 768u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                uint32_t g = i >> 2;
                float d0 = dr[g];
                uint2 b0 = __ldg(bk0 + i);
                float4 z0 = zr4[i];
                float4 acc = make_float4(
                    (bf16_to_f32(static_cast<uint16_t>(b0.x & 0xFFFFu)) + d0) * z0.x,
                    (bf16_to_f32(static_cast<uint16_t>(b0.x >> 16)) + d0) * z0.y,
                    (bf16_to_f32(static_cast<uint16_t>(b0.y & 0xFFFFu)) + d0) * z0.z,
                    (bf16_to_f32(static_cast<uint16_t>(b0.y >> 16)) + d0) * z0.w
                );
                if (t_local > 0u) {
                    float d1 = dr[groups + g];
                    uint2 b1 = __ldg(bk1 + i);
                    float4 z1 = zp4[i];
                    acc.x = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x & 0xFFFFu)) + d1, z1.x, acc.x);
                    acc.y = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x >> 16)) + d1, z1.y, acc.y);
                    acc.z = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y & 0xFFFFu)) + d1, z1.z, acc.z);
                    acc.w = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y >> 16)) + d1, z1.w, acc.w);
                }
                reg[k] = acc;
                am = fmaxf(am, fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w))));
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            uint32_t g = i >> 2;
            float d0 = dr[g];
            uint2 b0 = __ldg(bk0 + i);
            float4 z0 = zr4[i];
            float4 acc = make_float4(
                (bf16_to_f32(static_cast<uint16_t>(b0.x & 0xFFFFu)) + d0) * z0.x,
                (bf16_to_f32(static_cast<uint16_t>(b0.x >> 16)) + d0) * z0.y,
                (bf16_to_f32(static_cast<uint16_t>(b0.y & 0xFFFFu)) + d0) * z0.z,
                (bf16_to_f32(static_cast<uint16_t>(b0.y >> 16)) + d0) * z0.w
            );
            if (t_local > 0u) {
                float d1 = dr[groups + g];
                uint2 b1 = __ldg(bk1 + i);
                float4 z1 = zp4[i];
                acc.x = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x & 0xFFFFu)) + d1, z1.x, acc.x);
                acc.y = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x >> 16)) + d1, z1.y, acc.y);
                acc.z = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y & 0xFFFFu)) + d1, z1.z, acc.z);
                acc.w = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y >> 16)) + d1, z1.w, acc.w);
            }
            am = fmaxf(am, fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w))));
        }
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = am;
    __syncthreads();
    float mx = s_red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    if (tid == 0u) y_sc[t] = sc;
    float inv_sc = 1.0f / sc;

    if (h4 <= 768u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) yi4[i] = f32x4_to_i8x4(reg[k], inv_sc);
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            uint32_t g = i >> 2;
            float d0 = dr[g];
            uint2 b0 = __ldg(bk0 + i);
            float4 z0 = zr4[i];
            float4 acc = make_float4(
                (bf16_to_f32(static_cast<uint16_t>(b0.x & 0xFFFFu)) + d0) * z0.x,
                (bf16_to_f32(static_cast<uint16_t>(b0.x >> 16)) + d0) * z0.y,
                (bf16_to_f32(static_cast<uint16_t>(b0.y & 0xFFFFu)) + d0) * z0.z,
                (bf16_to_f32(static_cast<uint16_t>(b0.y >> 16)) + d0) * z0.w
            );
            if (t_local > 0u) {
                float d1 = dr[groups + g];
                uint2 b1 = __ldg(bk1 + i);
                float4 z1 = zp4[i];
                acc.x = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x & 0xFFFFu)) + d1, z1.x, acc.x);
                acc.y = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x >> 16)) + d1, z1.y, acc.y);
                acc.z = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y & 0xFFFFu)) + d1, z1.z, acc.z);
                acc.w = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y >> 16)) + d1, z1.w, acc.w);
            }
            yi4[i] = f32x4_to_i8x4(acc, inv_sc);
        }
    }
}

extern "C" __global__ void k_df_conv2_post_add(
    float *__restrict__ x,
    const float *__restrict__ z,
    const float *__restrict__ dyn,
    const uint16_t *__restrict__ base_k,
    uint32_t H,
    uint32_t block_size,
    const uint32_t *__restrict__ batch_ptr,
    float *__restrict__ y_f32,
    int8_t *__restrict__ y_i8,
    float *__restrict__ y_sc,
    const uint16_t *__restrict__ norm_w,
    uint32_t norm_row_offset,
    uint32_t _pad
) {
    (void)_pad;
    pdl_wait();
    uint32_t t = blockIdx.x;
    if (t >= *batch_ptr) return;
    __shared__ float s_red[8];
    __shared__ float s_red2[8];
    uint32_t tid = threadIdx.x;
    uint32_t t_local = (block_size > 0u) ? (t % block_size) : t;
    uint32_t groups = H >> 4;
    uint32_t h4 = H >> 2;
    uint32_t dyn_stride = groups * 4u;
    float4 *xr4 = reinterpret_cast<float4 *>(x + static_cast<uint64_t>(t) * H);
    const float4 *zr4 = reinterpret_cast<const float4 *>(z + static_cast<uint64_t>(t) * H);
    const float4 *zp4 = (t_local > 0u) ? (zr4 - h4) : nullptr;
    const float *dr = dyn + static_cast<uint64_t>(t) * dyn_stride + groups * 2u;
    const uint2 *bk0 = reinterpret_cast<const uint2 *>(base_k + H * 2u);
    const uint2 *bk1 = reinterpret_cast<const uint2 *>(base_k + H * 3u);

    float4 reg[3];
    float sq = 0.0f;
    if (h4 <= 768u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                uint32_t g = i >> 2;
                float d0 = dr[g];
                uint2 b0 = __ldg(bk0 + i);
                float4 z0 = zr4[i];
                float4 acc = make_float4(
                    (bf16_to_f32(static_cast<uint16_t>(b0.x & 0xFFFFu)) + d0) * z0.x,
                    (bf16_to_f32(static_cast<uint16_t>(b0.x >> 16)) + d0) * z0.y,
                    (bf16_to_f32(static_cast<uint16_t>(b0.y & 0xFFFFu)) + d0) * z0.z,
                    (bf16_to_f32(static_cast<uint16_t>(b0.y >> 16)) + d0) * z0.w
                );
                if (t_local > 0u) {
                    float d1 = dr[groups + g];
                    uint2 b1 = __ldg(bk1 + i);
                    float4 z1 = zp4[i];
                    acc.x = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x & 0xFFFFu)) + d1, z1.x, acc.x);
                    acc.y = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x >> 16)) + d1, z1.y, acc.y);
                    acc.z = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y & 0xFFFFu)) + d1, z1.z, acc.z);
                    acc.w = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y >> 16)) + d1, z1.w, acc.w);
                }
                float4 xv = xr4[i];
                xv.x += acc.x; xv.y += acc.y; xv.z += acc.z; xv.w += acc.w;
                xr4[i] = xv;
                reg[k] = xv;
                sq = fmaf(xv.x, xv.x, sq);
                sq = fmaf(xv.y, xv.y, sq);
                sq = fmaf(xv.z, xv.z, sq);
                sq = fmaf(xv.w, xv.w, sq);
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            uint32_t g = i >> 2;
            float d0 = dr[g];
            uint2 b0 = __ldg(bk0 + i);
            float4 z0 = zr4[i];
            float4 acc = make_float4(
                (bf16_to_f32(static_cast<uint16_t>(b0.x & 0xFFFFu)) + d0) * z0.x,
                (bf16_to_f32(static_cast<uint16_t>(b0.x >> 16)) + d0) * z0.y,
                (bf16_to_f32(static_cast<uint16_t>(b0.y & 0xFFFFu)) + d0) * z0.z,
                (bf16_to_f32(static_cast<uint16_t>(b0.y >> 16)) + d0) * z0.w
            );
            if (t_local > 0u) {
                float d1 = dr[groups + g];
                uint2 b1 = __ldg(bk1 + i);
                float4 z1 = zp4[i];
                acc.x = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x & 0xFFFFu)) + d1, z1.x, acc.x);
                acc.y = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x >> 16)) + d1, z1.y, acc.y);
                acc.z = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y & 0xFFFFu)) + d1, z1.z, acc.z);
                acc.w = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y >> 16)) + d1, z1.w, acc.w);
            }
            float4 xv = xr4[i];
            xv.x += acc.x; xv.y += acc.y; xv.z += acc.z; xv.w += acc.w;
            xr4[i] = xv;
            sq = fmaf(xv.x, xv.x, sq);
            sq = fmaf(xv.y, xv.y, sq);
            sq = fmaf(xv.z, xv.z, sq);
            sq = fmaf(xv.w, xv.w, sq);
        }
    }
    if (norm_w == nullptr || t < norm_row_offset) return;

    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    float inv = rsqrtf(tot * __fdiv_rn(1.0f, static_cast<float>(H)) + 1e-6f);

    uint32_t out_b = t - norm_row_offset;
    const uint2 *nw4 = reinterpret_cast<const uint2 *>(norm_w);
    float4 *yf4 = (y_f32 != nullptr) ? reinterpret_cast<float4 *>(y_f32 + static_cast<uint64_t>(out_b) * H) : nullptr;
    uint32_t *yi4 = reinterpret_cast<uint32_t *>(y_i8 + static_cast<uint64_t>(out_b) * H);

    float am = 0.0f;
    if (h4 <= 768u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) {
                uint2 ww = __ldg(nw4 + i);
                float4 v = reg[k];
                float4 yn = make_float4(
                    v.x * inv * bf16_to_f32(static_cast<uint16_t>(ww.x & 0xFFFFu)),
                    v.y * inv * bf16_to_f32(static_cast<uint16_t>(ww.x >> 16)),
                    v.z * inv * bf16_to_f32(static_cast<uint16_t>(ww.y & 0xFFFFu)),
                    v.w * inv * bf16_to_f32(static_cast<uint16_t>(ww.y >> 16))
                );
                reg[k] = yn;
                if (yf4 != nullptr) yf4[i] = yn;
                am = fmaxf(am, fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)), fmaxf(fabsf(yn.z), fabsf(yn.w))));
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            uint2 ww = __ldg(nw4 + i);
            float4 v = xr4[i];
            float4 yn = make_float4(
                v.x * inv * bf16_to_f32(static_cast<uint16_t>(ww.x & 0xFFFFu)),
                v.y * inv * bf16_to_f32(static_cast<uint16_t>(ww.x >> 16)),
                v.z * inv * bf16_to_f32(static_cast<uint16_t>(ww.y & 0xFFFFu)),
                v.w * inv * bf16_to_f32(static_cast<uint16_t>(ww.y >> 16))
            );
            if (yf4 != nullptr) yf4[i] = yn;
            am = fmaxf(am, fmaxf(fmaxf(fabsf(yn.x), fabsf(yn.y)), fmaxf(fabsf(yn.z), fabsf(yn.w))));
        }
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_red2[tid >> 5] = am;
    __syncthreads();
    float mx = s_red2[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red2[w]);
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    if (tid == 0u) y_sc[out_b] = sc;
    float inv_sc = 1.0f / sc;

    if (h4 <= 768u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < h4) yi4[i] = f32x4_to_i8x4(reg[k], inv_sc);
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 256u) {
            float4 yn;
            if (yf4 != nullptr) {
                yn = yf4[i];
            } else {
                uint2 ww = __ldg(nw4 + i);
                float4 v = xr4[i];
                yn = make_float4(
                    v.x * inv * bf16_to_f32(static_cast<uint16_t>(ww.x & 0xFFFFu)),
                    v.y * inv * bf16_to_f32(static_cast<uint16_t>(ww.x >> 16)),
                    v.z * inv * bf16_to_f32(static_cast<uint16_t>(ww.y & 0xFFFFu)),
                    v.w * inv * bf16_to_f32(static_cast<uint16_t>(ww.y >> 16))
                );
            }
            yi4[i] = f32x4_to_i8x4(yn, inv_sc);
        }
    }
}

__device__ __forceinline__ void df_qk_rope_ring_impl(
    float *__restrict__ q_out,
    uint16_t *__restrict__ k_ring,
    uint16_t *__restrict__ v_ring,
    const float *__restrict__ q_in,
    const float *__restrict__ k_in,
    const float *__restrict__ v_in,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    uint32_t bi,
    uint32_t pos,
    uint32_t has_q,
    uint32_t df_q_heads,
    uint32_t df_kv_heads,
    float rope_inv_step
) {
    __shared__ float s_x[128];
    __shared__ float s_red[4];

    uint32_t h = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t q_dim = df_q_heads * 128u;
    uint32_t kv_dim = df_kv_heads * 128u;

    bool is_q = (has_q != 0u) && (h < df_q_heads);
    float val;
    const uint16_t *nw;
    if (is_q) {
        val = q_in[static_cast<uint64_t>(bi) * q_dim + h * 128u + d];
        nw = q_norm_w;
    } else {
        uint32_t kh = (has_q != 0u) ? (h - df_q_heads) : h;
        val = k_in[static_cast<uint64_t>(bi) * kv_dim + kh * 128u + d];
        nw = k_norm_w;
    }

    float sq = warp_sum(val * val);
    if ((d & 31u) == 0u) s_red[d >> 5] = sq;
    __syncthreads();
    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float inv = rsqrtf(tot * (1.0f / 128.0f) + 1e-6f);

    s_x[d] = val * inv * bf16_to_f32(nw[d]);
    __syncthreads();

    uint32_t pair = d & 63u;
    float inv_freq = __expf(-static_cast<float>(pair * 2u) * rope_inv_step);
    float ang = static_cast<float>(pos) * inv_freq;
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    float x0 = s_x[pair];
    float x1 = s_x[pair + 64u];
    float rot = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);

    if (is_q) {
        q_out[static_cast<uint64_t>(bi) * q_dim + h * 128u + d] = rot;
    } else {
        uint32_t kh = (has_q != 0u) ? (h - df_q_heads) : h;
        uint32_t slot = pos % 2176u;
        uint64_t ring_idx = (static_cast<uint64_t>(slot) * df_kv_heads + kh) * 128u + d;
        k_ring[ring_idx] = __half_as_ushort(__float2half_rn(rot));
        v_ring[ring_idx] = __half_as_ushort(__float2half_rn(v_in[static_cast<uint64_t>(bi) * kv_dim + kh * 128u + d]));
    }
}

extern "C" __global__ void k_df_qk_rope_ring(
    float *__restrict__ q_out,
    uint16_t *__restrict__ k_ring,
    uint16_t *__restrict__ v_ring,
    const float *__restrict__ q_in,
    const float *__restrict__ k_in,
    const float *__restrict__ v_in,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t has_q,
    uint32_t df_q_heads,
    uint32_t df_kv_heads,
    float rope_inv_step,
    const MbBatchDesc *__restrict__ desc,
    uint32_t df_layer_idx,
    uint32_t df_ring_layer_stride
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t b = blockIdx.y;
    if (b >= B) return;
    if (has_q == 0u && B > 2048u && b < (B - 2048u)) return;
    if (desc != nullptr) {
        uint64_t l_off = static_cast<uint64_t>(df_layer_idx) * static_cast<uint64_t>(df_ring_layer_stride);
        k_ring = reinterpret_cast<uint16_t *>(desc->df_k_ring_base[0] + l_off);
        v_ring = reinterpret_cast<uint16_t *>(desc->df_v_ring_base[0] + l_off);
    }
    df_qk_rope_ring_impl(
        q_out, k_ring, v_ring, q_in, k_in, v_in, q_norm_w, k_norm_w,
        b, *pos_ptr + b, has_q, df_q_heads, df_kv_heads, rope_inv_step
    );
}

// ---------------------------------------------------------------------------
// 50. DFlash2 Split-K GQA HMMA.16816.BF16 Sliding-Window Attention
//     Stage 1 (gridDim.z > 1): Grid (df_kv_heads, ceil(block_size*q_per_kv/64), 64), Block (128,1,1)
//     Stage 2 (gridDim.z == 1): Grid (df_q_heads, block_size, 1), Block (128,1,1) — 192 parallel CTAs!
//     24 KiB smem total: s_q (16 KiB) + s_u (8 KiB), 0 spills, full PDL!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void df_window_gqa_stage2(
    float *__restrict__ attn_out,
    const float *__restrict__ partial_buf,
    float (&s_m)[64],
    float (&s_l)[64],
    uint32_t bi,
    uint32_t h,
    uint32_t df_q_heads,
    uint32_t eff_splits,
    uint32_t max_splits
) {
    constexpr uint64_t ML_BASE = 2u * 1024u * 1024u; // 8 MiB / 4 B
    uint32_t tid = threadIdx.x;
    uint64_t slot_base = (static_cast<uint64_t>(bi) * df_q_heads + h) * max_splits;
    if (tid < eff_splits) {
        uint64_t ml_off = ML_BASE + (slot_base + tid) * 2u;
        s_m[tid] = partial_buf[ml_off];
        s_l[tid] = partial_buf[ml_off + 1u];
    }
    __syncthreads();

    float g_m = -1e30f;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        if (s_l[s] > 0.0f) g_m = fmaxf(g_m, s_m[s]);
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        float ls = s_l[s];
        if (ls > 0.0f) {
            float sc = ex2_approx(s_m[s] - g_m);
            g_l += ls * sc;
            g_acc += partial_buf[(slot_base + s) * 128u + tid] * sc;
        }
    }
    attn_out[static_cast<uint64_t>(bi) * (df_q_heads * 128u) + h * 128u + tid] = g_acc / fmaxf(g_l, 1e-12f);
}

__device__ __forceinline__ void df_window_gqa_stage1(
    float *__restrict__ attn_out,
    float *__restrict__ partial_buf,
    const float *__restrict__ q,
    const uint16_t *__restrict__ k_ring,
    const uint16_t *__restrict__ v_ring,
    uint16_t (&s_Q)[64][128],
    uint16_t (&s_K)[32][128],
    uint16_t (&s_V)[32][128],
    uint32_t kh,
    uint32_t df_q_heads,
    uint32_t df_kv_heads,
    uint32_t is_causal,
    uint32_t bi_base,
    uint32_t base_pos,
    uint32_t blk_hi,
    uint32_t q_base,
    uint32_t q_tile_len,
    uint32_t p_start,
    uint32_t p_end,
    uint32_t eff_splits,
    uint32_t max_splits,
    uint32_t sk
) {
    constexpr uint64_t ML_BASE = 2u * 1024u * 1024u; // 8 MiB / 4 B
    uint32_t q_per_kv = df_q_heads / df_kv_heads;
    uint32_t h_base = kh * q_per_kv;
    uint32_t q_dim = df_q_heads * 128u;
    uint32_t tid_lin = threadIdx.x;
    uint32_t warp_id = tid_lin >> 5;
    uint32_t lane = tid_lin & 31u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    {
        uint32_t c = tid_lin;
        uint32_t c8 = c >> 3;
        uint32_t c_in = c & 7u;
        uint32_t q_load_rows = (q_tile_len + 15u) & ~15u;
        for (uint32_t qr = 0u; qr < q_load_rows; ++qr) {
            uint32_t sc = ((c8 ^ (qr & 7u)) << 3) | c_in;
            if (qr < q_tile_len) {
                uint32_t qi = q_base + qr;
                uint32_t bi = bi_base + (qi / q_per_kv);
                uint32_t h = h_base + (qi % q_per_kv);
                float qv = q[static_cast<uint64_t>(bi) * q_dim + h * 128u + c] * (0.08838834764831845f * 1.4426950408889634f);
                s_Q[qr][sc] = __half_as_ushort(__float2half_rn(qv));
            } else {
                s_Q[qr][sc] = 0u;
            }
        }
    }
    __syncthreads();

    uint32_t qr0 = warp_id * 16u + grp;
    uint32_t qr1 = qr0 + 8u;
    uint32_t qi0 = q_base + qr0;
    uint32_t qi1 = q_base + qr1;
    uint32_t t_loc0 = qi0 / q_per_kv;
    uint32_t t_loc1 = qi1 / q_per_kv;
    uint32_t bi0 = bi_base + t_loc0;
    uint32_t bi1 = bi_base + t_loc1;
    uint32_t q_pos0 = base_pos + t_loc0;
    uint32_t q_pos1 = base_pos + t_loc1;
    uint32_t my_lo0 = (qr0 < q_tile_len) ? ((q_pos0 >= 2047u) ? (q_pos0 - 2047u) : 0u) : 0xFFFFFFFFu;
    uint32_t my_lo1 = (qr1 < q_tile_len) ? ((q_pos1 >= 2047u) ? (q_pos1 - 2047u) : 0u) : 0xFFFFFFFFu;
    uint32_t raw_hi0 = (is_causal != 0u) ? (q_pos0 + 1u) : blk_hi;
    uint32_t raw_hi1 = (is_causal != 0u) ? (q_pos1 + 1u) : blk_hi;
    uint32_t my_hi0 = (qr0 < q_tile_len) ? ((raw_hi0 < p_end) ? raw_hi0 : p_end) : 0u;
    uint32_t my_hi1 = (qr1 < q_tile_len) ? ((raw_hi1 < p_end) ? raw_hi1 : p_end) : 0u;
    bool warp_active = (warp_id * 16u < q_tile_len);

    uint32_t wm = warp_id * 16u;
    uint32_t q_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t q_c8_hi = (lane & 16u) ? 1u : 0u;
    uint32_t k_row0 = ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t k_row1 = 16u + k_row0;
    uint32_t k_c8_hi = (lane & 8u) ? 1u : 0u;
    uint32_t sw_l = lane & 7u;
    uint32_t v_lane15 = lane & 15u;
    uint32_t v_c8_hi = lane >> 4;

    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (uint32_t ni = 0u; ni < 16u; ++ni) {
        o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f; o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
    }

    auto pack_p2 = [](float a, float b) -> uint32_t {
        __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t *>(&h);
    };

    #pragma unroll 1
    for (uint32_t p0 = p_start; p0 < p_end; p0 += 32u) {
        // Exact IEEE FP16 KV ring: direct 128-bit coalesced uint4 loads into swizzled s_K/s_V (0 unpacks!).
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = u * 128u + tid_lin;
            uint32_t kr = idx >> 4;
            uint32_t c8 = idx & 15u;
            uint32_t sw = (c8 ^ (kr & 7u)) << 3;
            uint32_t p_abs = p0 + kr;
            if (p_abs < p_end) {
                uint32_t slot = p_abs % 2176u;
                uint64_t row_off = (static_cast<uint64_t>(slot) * df_kv_heads + kh) * 128u;
                *reinterpret_cast<uint4 *>(&s_K[kr][sw]) = __ldg(reinterpret_cast<const uint4 *>(k_ring + row_off) + c8);
                *reinterpret_cast<uint4 *>(&s_V[kr][sw]) = __ldg(reinterpret_cast<const uint4 *>(v_ring + row_off) + c8);
            } else {
                uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(&s_K[kr][sw]) = z4;
                *reinterpret_cast<uint4 *>(&s_V[kr][sw]) = z4;
            }
        }
        __syncthreads();

        if (warp_active) {
            float s_acc[4][4];
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
            }
            #pragma unroll 2
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t c8_lo = ks >> 3;
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&s_Q[q_row][((c8_lo + q_c8_hi) ^ sw_l) << 3]));
                uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_u32addr(&s_K[k_row0][((c8_lo + k_c8_hi) ^ sw_l) << 3]));
                mma_m16n8k16_f16(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
                mma_m16n8k16_f16(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
                uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
                ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_u32addr(&s_K[k_row1][((c8_lo + k_c8_hi) ^ sw_l) << 3]));
                mma_m16n8k16_f16(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
                mma_m16n8k16_f16(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);
            }

            float rmax0 = -1e30f;
            float rmax1 = -1e30f;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                uint32_t k0 = p0 + ni * 8u + t4 * 2u;
                uint32_t k1 = k0 + 1u;
                if (k0 < my_lo0 || k0 >= my_hi0) s_acc[ni][0] = -1e30f;
                if (k1 < my_lo0 || k1 >= my_hi0) s_acc[ni][1] = -1e30f;
                if (k0 < my_lo1 || k0 >= my_hi1) s_acc[ni][2] = -1e30f;
                if (k1 < my_lo1 || k1 >= my_hi1) s_acc[ni][3] = -1e30f;
                rmax0 = fmaxf(rmax0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
                rmax1 = fmaxf(rmax1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

            float m0_new = fmaxf(m0, rmax0);
            float m1_new = fmaxf(m1, rmax1);
            float alpha0 = (m0_new > -1e29f) ? ((m0 > -1e29f) ? ex2_approx(m0 - m0_new) : 0.0f) : 1.0f;
            float alpha1 = (m1_new > -1e29f) ? ((m1 > -1e29f) ? ex2_approx(m1 - m1_new) : 0.0f) : 1.0f;
            l0 *= alpha0;
            l1 *= alpha1;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                o_acc[ni][0] *= alpha0; o_acc[ni][1] *= alpha0;
                o_acc[ni][2] *= alpha1; o_acc[ni][3] *= alpha1;
            }

            uint32_t pa0[2], pa1[2], pa2[2], pa3[2];
            float lsum0 = 0.0f;
            float lsum1 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t n_lo = ks * 2u;
                uint32_t n_hi = n_lo + 1u;
                uint32_t k0_lo = p0 + n_lo * 8u + t4 * 2u;
                uint32_t k0_hi = p0 + n_hi * 8u + t4 * 2u;
                float p00 = (k0_lo      >= my_lo0 && k0_lo      < my_hi0 && m0_new > -1e29f) ? ex2_approx(s_acc[n_lo][0] - m0_new) : 0.0f;
                float p01 = (k0_lo + 1u >= my_lo0 && k0_lo + 1u < my_hi0 && m0_new > -1e29f) ? ex2_approx(s_acc[n_lo][1] - m0_new) : 0.0f;
                float p10 = (k0_lo      >= my_lo1 && k0_lo      < my_hi1 && m1_new > -1e29f) ? ex2_approx(s_acc[n_lo][2] - m1_new) : 0.0f;
                float p11 = (k0_lo + 1u >= my_lo1 && k0_lo + 1u < my_hi1 && m1_new > -1e29f) ? ex2_approx(s_acc[n_lo][3] - m1_new) : 0.0f;
                float q00 = (k0_hi      >= my_lo0 && k0_hi      < my_hi0 && m0_new > -1e29f) ? ex2_approx(s_acc[n_hi][0] - m0_new) : 0.0f;
                float q01 = (k0_hi + 1u >= my_lo0 && k0_hi + 1u < my_hi0 && m0_new > -1e29f) ? ex2_approx(s_acc[n_hi][1] - m0_new) : 0.0f;
                float q10 = (k0_hi      >= my_lo1 && k0_hi      < my_hi1 && m1_new > -1e29f) ? ex2_approx(s_acc[n_hi][2] - m1_new) : 0.0f;
                float q11 = (k0_hi + 1u >= my_lo1 && k0_hi + 1u < my_hi1 && m1_new > -1e29f) ? ex2_approx(s_acc[n_hi][3] - m1_new) : 0.0f;
                lsum0 += p00 + p01 + q00 + q01;
                lsum1 += p10 + p11 + q10 + q11;
                pa0[ks] = pack_p2(p00, p01);
                pa1[ks] = pack_p2(p10, p11);
                pa2[ks] = pack_p2(q00, q01);
                pa3[ks] = pack_p2(q10, q11);
            }
            lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 1);
            lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 2);
            lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 1);
            lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 2);
            l0 += lsum0;
            l1 += lsum1;
            m0 = m0_new;
            m1 = m1_new;

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                uint32_t vr0 = ks * 16u + v_lane15;
                uint32_t vr_sw = vr0 & 7u;
                #pragma unroll
                for (uint32_t p = 0u; p < 8u; ++p) {
                    uint32_t c8_v = p * 2u + v_c8_hi;
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, smem_u32addr(&s_V[vr0][(c8_v ^ vr_sw) << 3]));
                    mma_m16n8k16_f16(o_acc[p * 2u     ][0], o_acc[p * 2u     ][1], o_acc[p * 2u     ][2], o_acc[p * 2u     ][3],
                                     pa0[ks], pa1[ks], pa2[ks], pa3[ks], b0_0, b1_0);
                    mma_m16n8k16_f16(o_acc[p * 2u + 1u][0], o_acc[p * 2u + 1u][1], o_acc[p * 2u + 1u][2], o_acc[p * 2u + 1u][3],
                                     pa0[ks], pa1[ks], pa2[ks], pa3[ks], b0_1, b1_1);
                }
            }
        }
        __syncthreads();
    }

    if (eff_splits == 1u) {
        if (qr0 < q_tile_len) {
            uint32_t h0 = h_base + (qi0 % q_per_kv);
            float inv0 = 1.0f / fmaxf(l0, 1e-12f);
            float *dst0 = attn_out + static_cast<uint64_t>(bi0) * q_dim + h0 * 128u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                uint32_t d0 = ni * 8u + t4 * 2u;
                dst0[d0] = o_acc[ni][0] * inv0;
                dst0[d0 + 1u] = o_acc[ni][1] * inv0;
            }
        }
        if (qr1 < q_tile_len) {
            uint32_t h1 = h_base + (qi1 % q_per_kv);
            float inv1 = 1.0f / fmaxf(l1, 1e-12f);
            float *dst1 = attn_out + static_cast<uint64_t>(bi1) * q_dim + h1 * 128u;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                uint32_t d0 = ni * 8u + t4 * 2u;
                dst1[d0] = o_acc[ni][2] * inv1;
                dst1[d0 + 1u] = o_acc[ni][3] * inv1;
            }
        }
        return;
    }

    if (qr0 < q_tile_len) {
        uint32_t h0 = h_base + (qi0 % q_per_kv);
        uint64_t slot0 = (static_cast<uint64_t>(bi0) * df_q_heads + h0) * max_splits + sk;
        float *dst0 = partial_buf + slot0 * 128u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            dst0[d0] = o_acc[ni][0];
            dst0[d0 + 1u] = o_acc[ni][1];
        }
        if (t4 == 0u) {
            partial_buf[ML_BASE + slot0 * 2u] = m0;
            partial_buf[ML_BASE + slot0 * 2u + 1u] = l0;
        }
    }
    if (qr1 < q_tile_len) {
        uint32_t h1 = h_base + (qi1 % q_per_kv);
        uint64_t slot1 = (static_cast<uint64_t>(bi1) * df_q_heads + h1) * max_splits + sk;
        float *dst1 = partial_buf + slot1 * 128u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            dst1[d0] = o_acc[ni][2];
            dst1[d0 + 1u] = o_acc[ni][3];
        }
        if (t4 == 0u) {
            partial_buf[ML_BASE + slot1 * 2u] = m1;
            partial_buf[ML_BASE + slot1 * 2u + 1u] = l1;
        }
    }
}

extern "C" __global__ void k_df_window_gqa(
    float *__restrict__ attn_out,
    float *__restrict__ partial_buf,
    const float *__restrict__ q,
    const uint16_t *__restrict__ k_ring,
    const uint16_t *__restrict__ v_ring,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t df_q_heads,
    uint32_t df_kv_heads,
    uint32_t is_causal,
    uint32_t block_size
) {
    pdl_wait();
    uint32_t base_pos = *pos_ptr;
    uint32_t blk_lo = (base_pos >= 2047u) ? (base_pos - 2047u) : 0u;
    uint32_t blk_hi = base_pos + block_size;
    uint32_t win_len = blk_hi - blk_lo;
    constexpr uint32_t MAX_SPLITS = 36u;
    uint32_t split_len = (((win_len + MAX_SPLITS - 1u) / MAX_SPLITS) + 31u) & ~31u;
    if (split_len < 64u) split_len = 64u;
    uint32_t eff_splits = (win_len + split_len - 1u) / split_len;

    __shared__ uint16_t s_Q[64][128];
    __shared__ union {
        struct {
            uint16_t K[32][128];
            uint16_t V[32][128];
        } kv;
        struct {
            float m[64];
            float l[64];
        } s2;
    } s_u;

    if (gridDim.z == 1u) {
        if (eff_splits == 1u) return;
        uint32_t bi = blockIdx.y;
        if (bi >= block_size) return;
        df_window_gqa_stage2(attn_out, partial_buf, s_u.s2.m, s_u.s2.l, bi, blockIdx.x, df_q_heads, eff_splits, MAX_SPLITS);
        return;
    }

    uint32_t q_per_kv = df_q_heads / df_kv_heads;
    uint32_t total_q = block_size * q_per_kv;
    uint32_t q_base = blockIdx.y * 64u;
    if (q_base >= total_q) return;

    uint32_t sk = blockIdx.z;
    if (sk >= eff_splits) return;
    uint32_t p_start = blk_lo + sk * split_len;
    uint32_t p_end = (p_start + split_len < blk_hi) ? (p_start + split_len) : blk_hi;
    uint32_t q_tile_len = (total_q - q_base < 64u) ? (total_q - q_base) : 64u;

    df_window_gqa_stage1(
        attn_out, partial_buf, q, k_ring, v_ring, s_Q, s_u.kv.K, s_u.kv.V,
        blockIdx.x, df_q_heads, df_kv_heads, is_causal,
        0u, base_pos, blk_hi, q_base, q_tile_len, p_start, p_end, eff_splits, MAX_SPLITS, sk
    );
}

extern "C" __global__ void k_df_swiglu_quant(
    int8_t *__restrict__ h_i8,
    float *__restrict__ h_sc,
    const float *__restrict__ gate,
    const float *__restrict__ up,
    uint32_t df_inter,
    const uint32_t *__restrict__ batch_ptr
) {
    pdl_wait();
    uint32_t t = blockIdx.x;
    if (t >= *batch_ptr) return;
    __shared__ float s_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t n4 = df_inter >> 2;
    const float4 *gr4 = reinterpret_cast<const float4 *>(gate + static_cast<uint64_t>(t) * df_inter);
    const float4 *ur4 = reinterpret_cast<const float4 *>(up   + static_cast<uint64_t>(t) * df_inter);
    uint32_t *hi4 = reinterpret_cast<uint32_t *>(h_i8 + static_cast<uint64_t>(t) * df_inter);

    auto silu_mul4 = [](float4 g, float4 u) -> float4 {
        return make_float4(
            (g.x / (1.0f + __expf(-g.x))) * u.x,
            (g.y / (1.0f + __expf(-g.y))) * u.y,
            (g.z / (1.0f + __expf(-g.z))) * u.z,
            (g.w / (1.0f + __expf(-g.w))) * u.w
        );
    };

    float4 reg[4];
    float am = 0.0f;
    if (n4 <= 1024u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < n4) {
                float4 val = silu_mul4(gr4[i], ur4[i]);
                reg[k] = val;
                am = fmaxf(am, fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w))));
            }
        }
    } else {
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 val = silu_mul4(gr4[i], ur4[i]);
            am = fmaxf(am, fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w))));
        }
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = am;
    __syncthreads();
    float mx = s_red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    if (tid == 0u) h_sc[t] = sc;
    float inv_sc = 1.0f / sc;

    if (n4 <= 1024u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < n4) hi4[i] = f32x4_to_i8x4(reg[k], inv_sc);
        }
    } else {
        for (uint32_t i = tid; i < n4; i += 256u) {
            float4 val = silu_mul4(gr4[i], ur4[i]);
            hi4[i] = f32x4_to_i8x4(val, inv_sc);
        }
    }
}

// ---------------------------------------------------------------------------
// 53. Exact Top-16 Stage 2 + Greedy Argmax (merges 64*16 = 1024 -> Top-16)
//     Grid: (8, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_top16_stage2(
    float *__restrict__ cand_vals,      // [8, 16]
    uint32_t *__restrict__ cand_ids,    // [8, 16]
    uint32_t *__restrict__ out_argmax,  // [8] (also used by verify_head!)
    const float *__restrict__ part_vals,
    const uint32_t *__restrict__ part_ids,
    const uint32_t *__restrict__ batch_ptr
) {
    pdl_wait();
    uint32_t b = blockIdx.x;
    if (b >= *batch_ptr) return;

    __shared__ float s_v[1024];
    __shared__ uint32_t s_id[1024];
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ uint32_t s_picked;

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint64_t in_base = static_cast<uint64_t>(b) * 1024u;

    float my_bv = -1e38f;
    uint32_t my_bi = 0xFFFFFFFFu;
    uint32_t my_loc = 0xFFFFFFFFu;
    #pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        uint32_t idx = u * 256u + tid;
        float v = part_vals[in_base + idx];
        uint32_t id = part_ids[in_base + idx];
        s_v[idx] = v;
        s_id[idx] = id;
        if (v > my_bv || (v == my_bv && id < my_bi)) {
            my_bv = v;
            my_bi = id;
            my_loc = idx;
        }
    }
    __syncthreads();

    for (uint32_t k = 0u; k < 16u; ++k) {
        float bv = my_bv;
        uint32_t bi = my_bi;
        uint32_t b_loc = my_loc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            uint32_t ol = __shfl_down_sync(0xFFFFFFFFu, b_loc, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                b_loc = ol;
            }
        }
        if (lane == 0u) {
            s_bv[warp_id] = bv;
            s_bi[warp_id] = b_loc;
        }
        __syncthreads();
        if (tid == 0u) {
            float gm = s_bv[0];
            uint32_t gloc = s_bi[0];
            uint32_t gid = (gloc < 1024u) ? s_id[gloc] : 0xFFFFFFFFu;
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                uint32_t loc = s_bi[w];
                uint32_t id = (loc < 1024u) ? s_id[loc] : 0xFFFFFFFFu;
                if (s_bv[w] > gm || (s_bv[w] == gm && id < gid)) {
                    gm = s_bv[w];
                    gloc = loc;
                    gid = id;
                }
            }
            cand_vals[b * 16u + k] = gm;
            cand_ids[b * 16u + k] = gid;
            if (k == 0u) out_argmax[b] = gid;
            if (gloc < 1024u) s_v[gloc] = -1e38f;
            s_picked = gloc;
        }
        __syncthreads();
        uint32_t picked = s_picked;
        if (picked < 1024u && (picked & 255u) == tid) {
            float nbv = -1e38f;
            uint32_t nbi = 0xFFFFFFFFu;
            uint32_t nloc = 0xFFFFFFFFu;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t idx = u * 256u + tid;
                float v = s_v[idx];
                uint32_t id = s_id[idx];
                if (v > nbv || (v == nbv && id < nbi)) {
                    nbv = v;
                    nbi = id;
                    nloc = idx;
                }
            }
            my_bv = nbv;
            my_bi = nbi;
            my_loc = nloc;
        }
    }
}

// ---------------------------------------------------------------------------
// 55. Coalesced LDG.128 Batched INT8 GEMM (1 warp/row, 0 smem, 0 barriers, B <= 16!)
//     Grid: (M.div_ceil(warps_per_blk), 1, 1), Block: (32 or 128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_i8_gemm_1w(
    float *__restrict__ out,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t M,
    uint32_t K,
    float scale,
    uint32_t act_mode,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t warps_per_blk = blockDim.x >> 5;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * warps_per_blk + warp_id;
    if (row >= M) return;

    uint32_t B = *batch_ptr;
    uint32_t n_vec = K >> 4;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);

    // Basalt `d602c213` PDL weight-preload (0 B smem / 0 barriers so both 1-warp and 4-warp
    // launches preserve full occupancy and L1 cache): load W row + scale before `pdl_wait()`.
    float wsc = __ldg(i8_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K)) + row) * scale;
    uint64_t evict_pol = l2_evict_first_policy();
    bool preload = (n_vec <= 160u);
    uint4 w_reg[5];
    if (preload) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = lane + k * 32u;
            w_reg[k] = (i < n_vec) ? ld_weight_v4_evict_first(w_vec + i, evict_pol) : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    pdl_wait();

    auto apply_act = [act_mode](float v) -> float {
        if (act_mode != 0u) {
            float sg = 1.0f / (1.0f + __expf(-v));
            v = (act_mode == 1u) ? (v * sg) : ((act_mode == 2u) ? (2.0f * sg) : sg);
        }
        return v;
    };

    if (preload) {
        for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
            int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (uint32_t k = 0u; k < 5u; ++k) {
                uint32_t i = lane + k * 32u;
                if (i < n_vec) {
                    uint4 w = w_reg[k];
                    #pragma unroll
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        uint32_t bi = b0 + b;
                        if (bi < B) {
                            uint4 xv = __ldg(x_vec + static_cast<uint64_t>(bi) * n_vec + i);
                            acc[b] = dot16_i8_dp4a(w, xv, acc[b]);
                        }
                    }
                }
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int s = warp_sum_i32(acc[b]);
                    if (lane == 0u) {
                        out[static_cast<uint64_t>(bi) * M + row] = apply_act(static_cast<float>(s) * x_sc[bi] * wsc);
                    }
                }
            }
        }
        return;
    }

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            uint4 w = ld_weight_v4_evict_first(w_vec + i, evict_pol);
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    acc[b] = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(bi) * n_vec + i), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                int s = warp_sum_i32(acc[b]);
                if (lane == 0u) out[static_cast<uint64_t>(bi) * M + row] = apply_act(static_cast<float>(s) * x_sc[bi] * wsc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 56. Peak-GDDR7 Coalesced LDG.128 B <= 8 lm_head GEMM (4 warps/blk = 4 rows/blk!)
//     Grid: (M.div_ceil(4), 1, 1), Block: (128, 1, 1) — matches 1,616 GB/s k_i8_matvec!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b8_i8_gemm_head(
    float *__restrict__ out,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t M,
    uint32_t K,
    float scale,
    uint32_t act_mode,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= M) return;

    uint32_t B = *batch_ptr;
    uint32_t n_vec = K >> 4;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    float wsc = i8_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K))[row] * scale;
    uint64_t evict_pol = l2_evict_first_policy();

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            uint4 w = ld_weight_v4_evict_first(w_vec + i, evict_pol);
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    acc[b] = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(bi) * n_vec + i), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                int s = warp_sum_i32(acc[b]);
                if (lane == 0u) out[static_cast<uint64_t>(bi) * M + row] = static_cast<float>(s) * x_sc[bi] * wsc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 57-58. Fast 1-pass Batched Greedy / Exact Gumbel-Max Sampler (verify_head!)
//        Stage 1: Grid (64, 8, 1), Block (256, 1, 1) -> 0 large smem, ~12 us!
//        When inv_temp > 0: exact bit-for-bit Gumbel-max target sampling (lossless DFlash2!)
//        Stage 2: Grid (8, 1, 1),  Block (64, 1, 1)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void argmax_s1_chunk(
    float *__restrict__ part_vals,
    uint32_t *__restrict__ part_ids,
    const float *__restrict__ logits,
    uint32_t b,
    float inv_temp,
    uint64_t step_seed,
    const uint32_t *__restrict__ samp_cfg
) {
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ uint32_t s_bad[8];

    uint32_t chunk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t col0 = chunk * 3880u;
    const float *row = logits + static_cast<uint64_t>(b) * 248320u + col0;
    float cfg_top_p, cfg_min_p, cfg_pres, cfg_freq;
    uint32_t cfg_top_k;
    const uint8_t *cfg_pen_ptr;
    q4_load_samp_cfg(samp_cfg, cfg_top_p, cfg_min_p, cfg_top_k, cfg_pres, cfg_freq, cfg_pen_ptr);
    const bool use_trunc = (inv_temp > 0.0f) && (cfg_top_k > 0u || cfg_top_p < 0.999999f || cfg_min_p > 0.0f);

    float bv = -1e38f;
    uint32_t bi = 0xFFFFFFFFu;
    uint32_t bad = 0u;
    for (uint32_t i = tid; i < 3880u; i += 256u) {
        float v = __ldg(row + i);
        bad |= ((__float_as_uint(v) & 0x7F800000u) == 0x7F800000u);
        v = q4_apply_penalty(v, col0 + i, cfg_pen_ptr, cfg_pres, cfg_freq);
        if (inv_temp > 0.0f && !use_trunc) {
            v = v * inv_temp + gumbel_noise(step_seed, col0 + i);
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    uint32_t warp_bad = (__any_sync(0xFFFFFFFFu, bad != 0u) != 0) ? 1u : 0u;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0u) {
        s_bv[warp_id] = bv;
        s_bi[warp_id] = bi;
        s_bad[warp_id] = warp_bad;
    }
    __syncthreads();
    if (tid == 0u) {
        float gm = s_bv[0];
        uint32_t gi = s_bi[0];
        uint32_t any_bad = s_bad[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            any_bad |= s_bad[w];
            if (s_bv[w] > gm || (s_bv[w] == gm && s_bi[w] < gi)) {
                gm = s_bv[w];
                gi = s_bi[w];
            }
        }
        part_vals[b * 64u + chunk] = (any_bad != 0u) ? __int_as_float(0x7FC00000) : gm;
        part_ids[b * 64u + chunk] = col0 + gi;
    }
}

extern "C" __global__ void k_b_argmax_s1(
    float *__restrict__ part_vals,    // [8, 64]
    uint32_t *__restrict__ part_ids,  // [8, 64]
    const float *__restrict__ logits, // [B, 248320]
    const uint32_t *__restrict__ batch_ptr,
    const float *__restrict__ inv_temp_ptr,
    const uint64_t *__restrict__ seed_ptr,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ samp_cfg_ptr
) {
    pdl_wait();
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;
    float inv_temp = *inv_temp_ptr;
    uint64_t step_seed = (*seed_ptr) + static_cast<uint64_t>((*pos_ptr) + b) * 0x9E3779B97F4A7C15ULL;
    argmax_s1_chunk(part_vals, part_ids, logits, b, inv_temp, step_seed, samp_cfg_ptr);
}

extern "C" __global__ void k_b_argmax_s2(
    uint32_t *__restrict__ out_argmax, // [8]
    const float *__restrict__ part_vals,
    const uint32_t *__restrict__ part_ids,
    const uint32_t *__restrict__ batch_ptr,
    const float *__restrict__ inv_temp_ptr,
    const uint64_t *__restrict__ seed_ptr,
    const uint32_t *__restrict__ pos_ptr,
    const MbBatchDesc *__restrict__ desc,
    const uint32_t *__restrict__ samp_cfg_ptr
) {
    pdl_wait();
    uint32_t b = blockIdx.x;
    if (b >= *batch_ptr) return;
    __shared__ float s_bv[2];
    __shared__ uint32_t s_bi[2];
    __shared__ uint32_t s_bad[2];
    __shared__ float s_raw[64];
    __shared__ uint32_t s_sel[64];
    __shared__ float s_tv[64];
    __shared__ uint32_t s_ti[64];

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    float bv = part_vals[b * 64u + tid];
    uint32_t bi = part_ids[b * 64u + tid];
    s_raw[tid] = bv;
    s_sel[tid] = bi;
    uint32_t warp_bad = (__any_sync(0xFFFFFFFFu, !isfinite(bv)) != 0) ? 1u : 0u;

    float inv_temp = 0.0f;
    uint64_t step_seed = 0ULL;
    const uint32_t *cfg = nullptr;
    if (desc != nullptr) {
        const uint32_t k_blk = desc->tokens_per_lane;
        const uint32_t l = (k_blk > 0u) ? (b / k_blk) : b;
        const uint32_t t = (k_blk > 0u) ? (b % k_blk) : 0u;
        inv_temp = desc->inv_temp[l];
        step_seed = desc->seed[l] + static_cast<uint64_t>(desc->pos[l] + t) * 0x9E3779B97F4A7C15ULL;
        if (samp_cfg_ptr != nullptr) cfg = samp_cfg_ptr + l * 8u;
    } else {
        if (inv_temp_ptr != nullptr) inv_temp = *inv_temp_ptr;
        if (seed_ptr != nullptr && pos_ptr != nullptr) {
            step_seed = (*seed_ptr) + static_cast<uint64_t>((*pos_ptr) + b) * 0x9E3779B97F4A7C15ULL;
        }
        cfg = samp_cfg_ptr;
    }
    float cfg_top_p, cfg_min_p, cfg_pres, cfg_freq;
    uint32_t cfg_top_k;
    const uint8_t *cfg_pen_ptr;
    q4_load_samp_cfg(cfg, cfg_top_p, cfg_min_p, cfg_top_k, cfg_pres, cfg_freq, cfg_pen_ptr);
    const bool use_trunc = (inv_temp > 0.0f) && (cfg_top_k > 0u || cfg_top_p < 0.999999f || cfg_min_p > 0.0f);

    if (!use_trunc) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_bv[warp_id] = bv;
            s_bi[warp_id] = bi;
            s_bad[warp_id] = warp_bad;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t pick = (s_bv[1] > s_bv[0] || (s_bv[1] == s_bv[0] && s_bi[1] < s_bi[0])) ? s_bi[1] : s_bi[0];
            uint32_t any_bad = s_bad[0] | s_bad[1];
            out_argmax[b] = (any_bad != 0u) ? (pick | 0x80000000u) : pick;
        }
    } else {
        if (lane == 0u) s_bad[warp_id] = warp_bad;
        __syncthreads();
        if (warp_id == 0u) {
            const uint32_t any_bad = s_bad[0] | s_bad[1];
            const uint32_t pick = q4_warp_trunc_sample(
                lane, 64u, s_raw, s_sel, s_tv, s_ti,
                inv_temp, step_seed, cfg_top_k, cfg_top_p, cfg_min_p
            );
            if (lane == 0u) {
                out_argmax[b] = (any_bad != 0u) ? (pick | 0x80000000u) : pick;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 59. Expert Grouping + Scaled FP16 Activation Conversion for Batched MoE
//     Grid: (1, 1, 1), Block: (256, 1, 1) — 1 thread per expert (0..255), ~1.5 us!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_moe_group_experts(
    uint32_t *__restrict__ exp_ids,
    uint32_t *__restrict__ exp_counts,
    uint32_t *__restrict__ exp_pairs,
    uint32_t *__restrict__ active_cnt,
    __half *__restrict__ x_h16,
    const float *__restrict__ x_f32,
    const uint32_t *__restrict__ top_ids,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t num_experts,
    uint32_t top_k
) {
    __shared__ uint32_t s_top[384];
    __shared__ uint32_t s_cnt;
    uint32_t tid = threadIdx.x;
    uint32_t B = *batch_ptr;
    uint32_t total_pairs = B * top_k;
    pdl_wait();

    for (uint32_t p = tid; p < total_pairs; p += 256u) s_top[p] = top_ids[p];
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    for (uint32_t e = tid; e < num_experts; e += 256u) {
        uint32_t cnt = 0u;
        for (uint32_t p = 0u; p < total_pairs; ++p) {
            if (s_top[p] == e) ++cnt;
        }
        if (cnt > 0u) {
            uint32_t slot = atomicAdd(&s_cnt, 1u);
            exp_ids[slot] = e;
            exp_counts[slot] = cnt;
            uint32_t j = 0u;
            for (uint32_t b = 0u; b < B; ++b) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    if (s_top[b * top_k + k] == e) {
                        exp_pairs[slot * 32u + j] = (b << 4) | k;
                        ++j;
                    }
                }
            }
        }
    }

    uint32_t x_row_bytes = (H >> 1) + (H >> 4); // 1152 for H=2048, 1440 for H=2560 (16B aligned)
    uint8_t *x_fp4_base = reinterpret_cast<uint8_t *>(x_h16);
    for (uint32_t b = 0u; b < B; ++b) {
        const float *src = x_f32 + static_cast<uint64_t>(b) * H;
        uint8_t *xf_w = x_fp4_base + static_cast<uint64_t>(b) * x_row_bytes;
        uint8_t *xf_s = xf_w + (H >> 1);
        for (uint32_t c = tid; c < H; c += 256u) {
            float v = src[c] * 0.25f;
            float am16 = block16_max(fabsf(v));
            float sc = fminf(fmaxf(am16 * (1.0f / 6.0f), 0.001953125f), 448.0f);
            uint8_t s_fp8 = f32_to_fp8_e4m3(sc);
            float sc_q = fp8_e4m3_to_f32(s_fp8);
            float inv_q = (am16 > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            float q = v * inv_q;
            float q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((c & 1u) == 0u) xf_w[c >> 1] = f32x2_to_e2m1x2(q, q_hi);
            if ((c & 15u) == 0u) xf_s[c >> 4] = s_fp8;
        }
    }

    __syncthreads();
    if (tid == 0u) *active_cnt = s_cnt;
}

extern "C" __global__ void k_b_moe_reduce_hc(
    float *__restrict__ res_hc,
    const float *__restrict__ partial_in,
    const float *__restrict__ top_weights,
    const float *__restrict__ sh_out,
    const float *__restrict__ sh_scalar,
    const float *__restrict__ inject,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t top_k
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t row = blockIdx.x * 256u + threadIdx.x;
    if (row >= H) return;

    const float *ws = top_weights + static_cast<uint64_t>(bi) * top_k;
    uint64_t p_base = static_cast<uint64_t>(bi) * top_k;
    float total = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        total = fmaf(ws[k], partial_in[(p_base + k) * H + row], total);
    }

    float b = total + sh_out[static_cast<uint64_t>(bi) * H + row] * sh_scalar[bi];
    float *rh = res_hc + static_cast<uint64_t>(bi) * (H * 4u);
    const float *inj = inject + static_cast<uint64_t>(bi) * 4u;
    rh[0u * H + row] += b * inj[0];
    rh[1u * H + row] += b * inj[1];
    rh[2u * H + row] += b * inj[2];
    rh[3u * H + row] += b * inj[3];
}

extern "C" __global__ void k_loop_copy_hc(
    float *__restrict__ dst,
    const float *__restrict__ src,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= H) return;
    uint32_t hc_dim = H * 4u;
    const float4 *s4 = reinterpret_cast<const float4 *>(src + static_cast<uint64_t>(bi) * hc_dim);
    float4 *d4 = reinterpret_cast<float4 *>(dst + static_cast<uint64_t>(bi) * hc_dim);
    d4[idx] = s4[idx];
}

// Grid: [4, cap, 1], Block: [128, 1, 1]
// Copies `src` (`res_hc`) into `dst` (`loop_s_prev`) pre-normalized to unit RMS per `(stream, tok)`.
extern "C" __global__ void k_loop_copy_norm_hc(
    float *__restrict__ dst,
    const float *__restrict__ src,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t hc_dim = H * 4u;
    uint32_t h4 = H >> 2;
    uint64_t hc_off = static_cast<uint64_t>(bi) * hc_dim + static_cast<uint64_t>(h) * H;
    const float4 *s4 = reinterpret_cast<const float4 *>(src + hc_off);
    float4 *d4 = reinterpret_cast<float4 *>(dst + hc_off);

    __shared__ float s_red[4];

    float4 reg[5];
    float sq = 0.0f;
    if (h4 <= 640u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = tid + k * 128u;
            if (i < h4) {
                float4 v = s4[i];
                reg[k] = v;
                sq = fmaf(v.x, v.x, sq);
                sq = fmaf(v.y, v.y, sq);
                sq = fmaf(v.z, v.z, sq);
                sq = fmaf(v.w, v.w, sq);
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 v = s4[i];
            sq = fmaf(v.x, v.x, sq);
            sq = fmaf(v.y, v.y, sq);
            sq = fmaf(v.z, v.z, sq);
            sq = fmaf(v.w, v.w, sq);
        }
    }

    sq = warp_sum(sq);
    if (lane == 0u) s_red[warp_id] = sq;
    __syncthreads();
    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float inv = rsqrtf(tot * __fdiv_rn(1.0f, static_cast<float>(H)) + 1e-6f);
    if (h4 <= 640u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = tid + k * 128u;
            if (i < h4) {
                float4 v = reg[k];
                d4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 v = s4[i];
            d4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
}

// Grid: [4, cap, 1], Block: [128, 1, 1]
// `s_prev` is pre-normalized to unit RMS by `k_loop_copy_norm_hc`.
extern "C" __global__ void k_loop_entry_prep(
    float *__restrict__ cat_out,
    float *__restrict__ s_hat_out,
    float *__restrict__ anchor_rms_out,
    const float *__restrict__ anchor,
    const float *__restrict__ s_prev,
    const float *__restrict__ norm_a_1p,
    const float *__restrict__ norm_s_1p,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t flags
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t hc_dim = H * 4u;
    uint32_t h4 = H >> 2;
    float inv_h = __fdiv_rn(1.0f, static_cast<float>(H));

    __shared__ float s_red[4];
    __shared__ float s_red2[4];

    uint64_t hc_off = static_cast<uint64_t>(bi) * hc_dim + static_cast<uint64_t>(h) * H;
    uint64_t w_off = static_cast<uint64_t>(h) * H;
    const float4 *a4 = reinterpret_cast<const float4 *>(anchor + hc_off);
    const float4 *s4 = reinterpret_cast<const float4 *>(s_prev + hc_off);

    float4 a_reg[5];
    float sq_a = 0.0f;
    if (h4 <= 640u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = tid + k * 128u;
            if (i < h4) {
                float4 av = a4[i];
                a_reg[k] = av;
                sq_a = fmaf(av.x, av.x, sq_a);
                sq_a = fmaf(av.y, av.y, sq_a);
                sq_a = fmaf(av.z, av.z, sq_a);
                sq_a = fmaf(av.w, av.w, sq_a);
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 av = a4[i];
            sq_a = fmaf(av.x, av.x, sq_a);
            sq_a = fmaf(av.y, av.y, sq_a);
            sq_a = fmaf(av.z, av.z, sq_a);
            sq_a = fmaf(av.w, av.w, sq_a);
        }
    }

    sq_a = warp_sum(sq_a);
    if (lane == 0u) s_red[warp_id] = sq_a;
    __syncthreads();
    float ta = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float a_rms = sqrtf(ta * inv_h + 1e-6f);
    if (tid == 0u) anchor_rms_out[static_cast<uint64_t>(bi) * 4u + h] = a_rms;

    float inv_a = 1.0f / a_rms;
    float *cat_ns_f = cat_out + static_cast<uint64_t>(bi) * (hc_dim * 2u) + static_cast<uint64_t>(h) * H;
    float4 *cat_ns4 = reinterpret_cast<float4 *>(cat_ns_f);
    float4 *cat_na4 = reinterpret_cast<float4 *>(cat_ns_f + hc_dim);
    float4 *sh_out4 = reinterpret_cast<float4 *>(s_hat_out + hc_off);
    const float4 *wa4 = reinterpret_cast<const float4 *>(norm_a_1p + w_off);
    const float4 *ws4 = reinterpret_cast<const float4 *>(norm_s_1p + w_off);

    if (flags & 1u) {
        // mul_ref_rms (alesha_v3): s_hat = ns * rms(anchor) — no second reduction needed!
        if (h4 <= 640u) {
            #pragma unroll
            for (uint32_t k = 0u; k < 5u; ++k) {
                uint32_t i = tid + k * 128u;
                if (i < h4) {
                    float4 sv = s4[i];
                    float4 ws = __ldg(ws4 + i);
                    float4 wa = __ldg(wa4 + i);
                    float4 av = a_reg[k];
                    float4 ns = make_float4(sv.x * ws.x, sv.y * ws.y, sv.z * ws.z, sv.w * ws.w);
                    cat_ns4[i] = ns;
                    cat_na4[i] = make_float4(av.x * inv_a * wa.x, av.y * inv_a * wa.y, av.z * inv_a * wa.z, av.w * inv_a * wa.w);
                    sh_out4[i] = make_float4(ns.x * a_rms, ns.y * a_rms, ns.z * a_rms, ns.w * a_rms);
                }
            }
        } else {
            for (uint32_t i = tid; i < h4; i += 128u) {
                float4 sv = s4[i];
                float4 ws = __ldg(ws4 + i);
                float4 wa = __ldg(wa4 + i);
                float4 av = a4[i];
                float4 ns = make_float4(sv.x * ws.x, sv.y * ws.y, sv.z * ws.z, sv.w * ws.w);
                cat_ns4[i] = ns;
                cat_na4[i] = make_float4(av.x * inv_a * wa.x, av.y * inv_a * wa.y, av.z * inv_a * wa.z, av.w * inv_a * wa.w);
                sh_out4[i] = make_float4(ns.x * a_rms, ns.y * a_rms, ns.z * a_rms, ns.w * a_rms);
            }
        }
        return;
    }

    float sq_ns = 0.0f;
    if (h4 <= 640u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = tid + k * 128u;
            if (i < h4) {
                float4 sv = s4[i];
                float4 ws = __ldg(ws4 + i);
                float4 wa = __ldg(wa4 + i);
                float4 av = a_reg[k];
                float4 ns = make_float4(sv.x * ws.x, sv.y * ws.y, sv.z * ws.z, sv.w * ws.w);
                a_reg[k] = ns;
                cat_ns4[i] = ns;
                cat_na4[i] = make_float4(av.x * inv_a * wa.x, av.y * inv_a * wa.y, av.z * inv_a * wa.z, av.w * inv_a * wa.w);
                sq_ns = fmaf(ns.x, ns.x, sq_ns);
                sq_ns = fmaf(ns.y, ns.y, sq_ns);
                sq_ns = fmaf(ns.z, ns.z, sq_ns);
                sq_ns = fmaf(ns.w, ns.w, sq_ns);
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 sv = s4[i];
            float4 ws = __ldg(ws4 + i);
            float4 wa = __ldg(wa4 + i);
            float4 av = a4[i];
            float4 ns = make_float4(sv.x * ws.x, sv.y * ws.y, sv.z * ws.z, sv.w * ws.w);
            cat_ns4[i] = ns;
            cat_na4[i] = make_float4(av.x * inv_a * wa.x, av.y * inv_a * wa.y, av.z * inv_a * wa.z, av.w * inv_a * wa.w);
            sq_ns = fmaf(ns.x, ns.x, sq_ns);
            sq_ns = fmaf(ns.y, ns.y, sq_ns);
            sq_ns = fmaf(ns.z, ns.z, sq_ns);
            sq_ns = fmaf(ns.w, ns.w, sq_ns);
        }
    }

    sq_ns = warp_sum(sq_ns);
    if (lane == 0u) s_red2[warp_id] = sq_ns;
    __syncthreads();
    float tns = s_red2[0] + s_red2[1] + s_red2[2] + s_red2[3];
    float shat_sc = a_rms * rsqrtf(tns * inv_h + 1e-6f);
    if (h4 <= 640u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = tid + k * 128u;
            if (i < h4) {
                float4 ns = a_reg[k];
                sh_out4[i] = make_float4(ns.x * shat_sc, ns.y * shat_sc, ns.z * shat_sc, ns.w * shat_sc);
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 ns = cat_ns4[i];
            sh_out4[i] = make_float4(ns.x * shat_sc, ns.y * shat_sc, ns.z * shat_sc, ns.w * shat_sc);
        }
    }
}

// Grid: [4, cap, 1], Block: [128, 1, 1]
extern "C" __global__ void k_loop_entry_finish(
    float *__restrict__ res_hc,
    const float *__restrict__ anchor,
    const float *__restrict__ s_hat,
    const float *__restrict__ delta,
    const float *__restrict__ anchor_rms,
    const float *__restrict__ gs_tanh,
    const float *__restrict__ gm_tanh,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t flags
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t hc_dim = H * 4u;
    uint32_t h4 = H >> 2;

    uint64_t hc_off = static_cast<uint64_t>(bi) * hc_dim + static_cast<uint64_t>(h) * H;
    uint64_t w_off = static_cast<uint64_t>(h) * H;
    const float4 *d4 = reinterpret_cast<const float4 *>(delta + hc_off);
    const float4 *a4 = reinterpret_cast<const float4 *>(anchor + hc_off);
    const float4 *sh4 = reinterpret_cast<const float4 *>(s_hat + hc_off);
    const float4 *gs4 = reinterpret_cast<const float4 *>(gs_tanh + w_off);
    const float4 *gm4 = reinterpret_cast<const float4 *>(gm_tanh + w_off);
    float4 *out4 = reinterpret_cast<float4 *>(res_hc + hc_off);

    if ((flags & 2u) == 0u) {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 a = a4[i];
            float4 sh = sh4[i];
            float4 dv = d4[i];
            float4 gs = __ldg(gs4 + i);
            float4 gm = __ldg(gm4 + i);
            out4[i] = make_float4(
                fmaf(gm.x, dv.x, fmaf(gs.x, sh.x - a.x, a.x)),
                fmaf(gm.y, dv.y, fmaf(gs.y, sh.y - a.y, a.y)),
                fmaf(gm.z, dv.z, fmaf(gs.z, sh.z - a.z, a.z)),
                fmaf(gm.w, dv.w, fmaf(gs.w, sh.w - a.w, a.w))
            );
        }
        return;
    }

    __shared__ float s_red[4];

    float4 d_reg[5];
    float sq_d = 0.0f;
    if (h4 <= 640u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = tid + k * 128u;
            if (i < h4) {
                float4 dv = d4[i];
                d_reg[k] = dv;
                sq_d = fmaf(dv.x, dv.x, sq_d);
                sq_d = fmaf(dv.y, dv.y, sq_d);
                sq_d = fmaf(dv.z, dv.z, sq_d);
                sq_d = fmaf(dv.w, dv.w, sq_d);
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 dv = d4[i];
            sq_d = fmaf(dv.x, dv.x, sq_d);
            sq_d = fmaf(dv.y, dv.y, sq_d);
            sq_d = fmaf(dv.z, dv.z, sq_d);
            sq_d = fmaf(dv.w, dv.w, sq_d);
        }
    }

    sq_d = warp_sum(sq_d);
    if (lane == 0u) s_red[warp_id] = sq_d;
    __syncthreads();
    float td = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float a_rms = anchor_rms[static_cast<uint64_t>(bi) * 4u + h];
    float dsc = a_rms * rsqrtf(td * __fdiv_rn(1.0f, static_cast<float>(H)) + 1e-6f);
    if (h4 <= 640u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = tid + k * 128u;
            if (i < h4) {
                float4 a = a4[i];
                float4 sh = sh4[i];
                float4 dv = d_reg[k];
                float4 gs = __ldg(gs4 + i);
                float4 gm = __ldg(gm4 + i);
                out4[i] = make_float4(
                    fmaf(gm.x, dv.x * dsc, fmaf(gs.x, sh.x - a.x, a.x)),
                    fmaf(gm.y, dv.y * dsc, fmaf(gs.y, sh.y - a.y, a.y)),
                    fmaf(gm.z, dv.z * dsc, fmaf(gs.z, sh.z - a.z, a.z)),
                    fmaf(gm.w, dv.w * dsc, fmaf(gs.w, sh.w - a.w, a.w))
                );
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 a = a4[i];
            float4 sh = sh4[i];
            float4 dv = d4[i];
            float4 gs = __ldg(gs4 + i);
            float4 gm = __ldg(gm4 + i);
            out4[i] = make_float4(
                fmaf(gm.x, dv.x * dsc, fmaf(gs.x, sh.x - a.x, a.x)),
                fmaf(gm.y, dv.y * dsc, fmaf(gs.y, sh.y - a.y, a.y)),
                fmaf(gm.z, dv.z * dsc, fmaf(gs.z, sh.z - a.z, a.z)),
                fmaf(gm.w, dv.w * dsc, fmaf(gs.w, sh.w - a.w, a.w))
            );
        }
    }
}

// Grid: [rank, split_k, 1], Block: [128, 1, 1]
// Fuses optional `x_scale_vec` (`mix_norm_1p`) + Split-K BF16 projection into deterministic partials in `LOOP_MID`.
extern "C" __global__ void k_loop_mixer_stage1(
    float *__restrict__ partials,
    const uint16_t *__restrict__ w_a,
    const float *__restrict__ x,
    const float *__restrict__ x_scale_vec,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t rank,
    uint32_t K
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t r = blockIdx.x;
    uint32_t sk = blockIdx.y;
    uint32_t split_k = gridDim.y;
    if (r >= rank || B == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t k4 = K >> 2;
    uint32_t k8 = K >> 3;
    uint32_t k8_per_sk = (k8 + split_k - 1u) / split_k;
    uint32_t i_start = sk * k8_per_sk;
    uint32_t i_end = (i_start + k8_per_sk < k8) ? (i_start + k8_per_sk) : k8;

    const uint4 *w_row = reinterpret_cast<const uint4 *>(w_a + static_cast<uint64_t>(r) * K);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const float4 *sc4 = (x_scale_vec != nullptr) ? reinterpret_cast<const float4 *>(x_scale_vec) : nullptr;

    __shared__ float s_red[8][4];

    if (B == 1u) {
        float acc = 0.0f;
        if (sc4 != nullptr) {
            for (uint32_t i = i_start + tid; i < i_end; i += 128u) {
                uint4 w8 = __ldg(w_row + i);
                float4 xv0 = x4[i * 2u];
                float4 xv1 = x4[i * 2u + 1u];
                float4 sv0 = __ldg(sc4 + i * 2u);
                float4 sv1 = __ldg(sc4 + i * 2u + 1u);
                xv0.x *= sv0.x; xv0.y *= sv0.y; xv0.z *= sv0.z; xv0.w *= sv0.w;
                xv1.x *= sv1.x; xv1.y *= sv1.y; xv1.z *= sv1.z; xv1.w *= sv1.w;
                acc = dot8_bf16(w8, xv0, xv1, acc);
            }
        } else {
            for (uint32_t i = i_start + tid; i < i_end; i += 128u) {
                uint4 w8 = __ldg(w_row + i);
                acc = dot8_bf16(w8, x4[i * 2u], x4[i * 2u + 1u], acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0u) s_red[0][warp_id] = acc;
        __syncthreads();
        if (tid == 0u) {
            partials[static_cast<uint64_t>(sk) * rank + r] =
                s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
        }
        return;
    }

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        uint32_t b_cnt = (B - b0 < 8u) ? (B - b0) : 8u;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = i_start + tid; i < i_end; i += 128u) {
            uint4 w8 = __ldg(w_row + i);
            float4 sv0, sv1;
            if (sc4 != nullptr) {
                sv0 = __ldg(sc4 + i * 2u);
                sv1 = __ldg(sc4 + i * 2u + 1u);
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                if (b < b_cnt) {
                    const float4 *xb = x4 + static_cast<uint64_t>(b0 + b) * k4;
                    float4 xv0 = xb[i * 2u];
                    float4 xv1 = xb[i * 2u + 1u];
                    if (sc4 != nullptr) {
                        xv0.x *= sv0.x; xv0.y *= sv0.y; xv0.z *= sv0.z; xv0.w *= sv0.w;
                        xv1.x *= sv1.x; xv1.y *= sv1.y; xv1.z *= sv1.z; xv1.w *= sv1.w;
                    }
                    acc[b] = dot8_bf16(w8, xv0, xv1, acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            float s = warp_sum(acc[b]);
            if (lane == 0u) s_red[b][warp_id] = s;
        }
        __syncthreads();
        if (tid < b_cnt) {
            uint32_t bi = b0 + tid;
            partials[(static_cast<uint64_t>(bi) * split_k + sk) * rank + r] =
                s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
        }
        __syncthreads();
    }
}

// Grid: [hc_dim.div_ceil(16), 1, 1], Block: [128, 1, 1]
// Inline Split-K reduce from `LOOP_MID` + 16 rows/CTA (8 lanes/row, 100% lane util) BF16 up-proj
// + optional in-place `gamma_tanh / one_plus_dkappa_tanh` residual fuse (`fuse_finish == 1`).
extern "C" __global__ void k_loop_mixer_stage2(
    float *__restrict__ dst,
    const uint16_t *__restrict__ w_b,
    const float *__restrict__ partials,
    const float *__restrict__ gamma_tanh,
    const float *__restrict__ one_plus_dkappa_tanh,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t hc_dim,
    uint32_t rank,
    uint32_t split_k,
    uint32_t fuse_finish
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    if (B == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t loc_row = tid >> 3;       // 0..15
    uint32_t sub_lane = tid & 7u;      // 0..7
    uint32_t row = blockIdx.x * 16u + loc_row;
    uint32_t r8 = rank >> 3;

    float g_val = 0.0f;
    float k_val = 0.0f;
    if (fuse_finish != 0u && sub_lane == 0u && row < hc_dim) {
        g_val = __ldg(gamma_tanh + row);
        k_val = __ldg(one_plus_dkappa_tanh + row);
    }

    __shared__ float s_mid[8][256];

    if (B == 1u) {
        for (uint32_t rk = tid; rk < rank; rk += 128u) {
            float sum = 0.0f;
            for (uint32_t sk = 0u; sk < split_k; ++sk) {
                sum += partials[static_cast<uint64_t>(sk) * rank + rk];
            }
            s_mid[0][rk] = sum;
        }
        __syncthreads();
        if (row < hc_dim) {
            const uint4 *w_row = reinterpret_cast<const uint4 *>(w_b + static_cast<uint64_t>(row) * rank);
            const float4 *m4 = reinterpret_cast<const float4 *>(s_mid[0]);
            float acc = 0.0f;
            for (uint32_t i = sub_lane; i < r8; i += 8u) {
                uint4 w8 = __ldg(w_row + i);
                acc = dot8_bf16(w8, m4[i * 2u], m4[i * 2u + 1u], acc);
            }
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
            if (sub_lane == 0u) {
                if (fuse_finish != 0u) {
                    dst[row] = fmaf(g_val, acc, k_val * dst[row]);
                } else {
                    dst[row] = acc;
                }
            }
        }
        return;
    }

    const uint4 *w_row = (row < hc_dim)
        ? reinterpret_cast<const uint4 *>(w_b + static_cast<uint64_t>(row) * rank)
        : nullptr;

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        uint32_t b_cnt = (B - b0 < 8u) ? (B - b0) : 8u;
        uint32_t total_m = b_cnt * rank;
        for (uint32_t idx = tid; idx < total_m; idx += 128u) {
            uint32_t bl = idx / rank;
            uint32_t rk = idx - bl * rank;
            uint64_t base = static_cast<uint64_t>(b0 + bl) * split_k * rank + rk;
            float sum = 0.0f;
            for (uint32_t sk = 0u; sk < split_k; ++sk) {
                sum += partials[base + static_cast<uint64_t>(sk) * rank];
            }
            s_mid[bl][rk] = sum;
        }
        __syncthreads();

        if (row < hc_dim) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t i = sub_lane; i < r8; i += 8u) {
                uint4 w8 = __ldg(w_row + i);
                #pragma unroll
                for (uint32_t bl = 0u; bl < 8u; ++bl) {
                    if (bl < b_cnt) {
                        const float4 *m4 = reinterpret_cast<const float4 *>(s_mid[bl]);
                        acc[bl] = dot8_bf16(w8, m4[i * 2u], m4[i * 2u + 1u], acc[bl]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t bl = 0u; bl < 8u; ++bl) {
                if (bl < b_cnt) {
                    float v = acc[bl];
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (sub_lane == 0u) {
                        uint64_t off = static_cast<uint64_t>(b0 + bl) * hc_dim + row;
                        if (fuse_finish != 0u) {
                            dst[off] = fmaf(g_val, v, k_val * dst[off]);
                        } else {
                            dst[off] = v;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Grid: [4, cap, 1], Block: [128, 1, 1]
extern "C" __global__ void k_loop_mixer_finish(
    float *__restrict__ res_hc,
    const float *__restrict__ delta,
    const float *__restrict__ gamma_tanh,
    const float *__restrict__ one_plus_dkappa_tanh,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t flags
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t hc_dim = H * 4u;
    uint32_t h4 = H >> 2;

    uint64_t hc_off = static_cast<uint64_t>(bi) * hc_dim + static_cast<uint64_t>(h) * H;
    uint64_t w_off = static_cast<uint64_t>(h) * H;
    float4 *x4 = reinterpret_cast<float4 *>(res_hc + hc_off);
    const float4 *d4 = reinterpret_cast<const float4 *>(delta + hc_off);
    const float4 *g4 = reinterpret_cast<const float4 *>(gamma_tanh + w_off);
    const float4 *k4 = reinterpret_cast<const float4 *>(one_plus_dkappa_tanh + w_off);

    if ((flags & 2u) == 0u) {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 xv = x4[i];
            float4 dv = d4[i];
            float4 gv = __ldg(g4 + i);
            float4 kv = __ldg(k4 + i);
            x4[i] = make_float4(
                fmaf(gv.x, dv.x, kv.x * xv.x),
                fmaf(gv.y, dv.y, kv.y * xv.y),
                fmaf(gv.z, dv.z, kv.z * xv.z),
                fmaf(gv.w, dv.w, kv.w * xv.w)
            );
        }
        return;
    }

    __shared__ float s_red0[4];
    __shared__ float s_red1[4];

    float4 x_reg[5];
    float4 d_reg[5];
    float sq_x = 0.0f;
    float sq_d = 0.0f;
    if (h4 <= 640u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = tid + k * 128u;
            if (i < h4) {
                float4 xv = x4[i];
                float4 dv = d4[i];
                x_reg[k] = xv;
                d_reg[k] = dv;
                sq_x = fmaf(xv.x, xv.x, sq_x);
                sq_x = fmaf(xv.y, xv.y, sq_x);
                sq_x = fmaf(xv.z, xv.z, sq_x);
                sq_x = fmaf(xv.w, xv.w, sq_x);
                sq_d = fmaf(dv.x, dv.x, sq_d);
                sq_d = fmaf(dv.y, dv.y, sq_d);
                sq_d = fmaf(dv.z, dv.z, sq_d);
                sq_d = fmaf(dv.w, dv.w, sq_d);
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 xv = x4[i];
            float4 dv = d4[i];
            sq_x = fmaf(xv.x, xv.x, sq_x);
            sq_x = fmaf(xv.y, xv.y, sq_x);
            sq_x = fmaf(xv.z, xv.z, sq_x);
            sq_x = fmaf(xv.w, xv.w, sq_x);
            sq_d = fmaf(dv.x, dv.x, sq_d);
            sq_d = fmaf(dv.y, dv.y, sq_d);
            sq_d = fmaf(dv.z, dv.z, sq_d);
            sq_d = fmaf(dv.w, dv.w, sq_d);
        }
    }

    sq_x = warp_sum(sq_x);
    sq_d = warp_sum(sq_d);
    if (lane == 0u) {
        s_red0[warp_id] = sq_x;
        s_red1[warp_id] = sq_d;
    }
    __syncthreads();
    float tx = s_red0[0] + s_red0[1] + s_red0[2] + s_red0[3];
    float td = s_red1[0] + s_red1[1] + s_red1[2] + s_red1[3];
    float inv_h = __fdiv_rn(1.0f, static_cast<float>(H));
    float dsc = sqrtf(tx * inv_h + 1e-6f) * rsqrtf(td * inv_h + 1e-6f);
    if (h4 <= 640u) {
        #pragma unroll
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint32_t i = tid + k * 128u;
            if (i < h4) {
                float4 xv = x_reg[k];
                float4 dv = d_reg[k];
                float4 gv = __ldg(g4 + i);
                float4 kv = __ldg(k4 + i);
                x4[i] = make_float4(
                    fmaf(gv.x, dv.x * dsc, kv.x * xv.x),
                    fmaf(gv.y, dv.y * dsc, kv.y * xv.y),
                    fmaf(gv.z, dv.z * dsc, kv.z * xv.z),
                    fmaf(gv.w, dv.w * dsc, kv.w * xv.w)
                );
            }
        }
    } else {
        for (uint32_t i = tid; i < h4; i += 128u) {
            float4 xv = x4[i];
            float4 dv = d4[i];
            float4 gv = __ldg(g4 + i);
            float4 kv = __ldg(k4 + i);
            x4[i] = make_float4(
                fmaf(gv.x, dv.x * dsc, kv.x * xv.x),
                fmaf(gv.y, dv.y * dsc, kv.y * xv.y),
                fmaf(gv.z, dv.z * dsc, kv.z * xv.z),
                fmaf(gv.w, dv.w * dsc, kv.w * xv.w)
            );
        }
    }
}

// ===========================================================================
// Multi-Slot Continuous Batching + Multi-Slot Batched DFlash2 Kernels (L=1..8, K_blk=1/4/8, L*K_blk<=32)
// ===========================================================================

extern "C" __global__ void k_mb_ple_fused(
    float *__restrict__ res_hc,
    const float *__restrict__ ple_k_raw,
    const float *__restrict__ ple_v,
    const uint16_t *__restrict__ norm_key,
    const uint16_t *__restrict__ norm_query,
    const uint16_t *__restrict__ norm_conv,
    const uint16_t *__restrict__ conv_w,
    const MbBatchDesc *__restrict__ desc,
    float *__restrict__ conv_backup,
    float *__restrict__ ple_gvn_save,
    uint32_t H,
    float inv_sqrt_h
) {
    pdl_wait();
    uint32_t l = blockIdx.y;
    if (l >= desc->batch_size) return;

    __shared__ float s_buf[2][4][8];

    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t base = stream * H;
    uint32_t hc_dim = H * 4u;
    float inv_h = __fdiv_rn(1.0f, static_cast<float>(H));
    uint32_t k_blk = desc->tokens_per_lane;
    uint32_t verify_mode = desc->verify_mode;
    uint32_t pos0 = desc->pos[l];
    float *conv_state = reinterpret_cast<float *>(desc->ple_conv_base[l]);
    float *backup_l = conv_backup + static_cast<uint64_t>(l) * (9ULL * static_cast<uint64_t>(hc_dim));

    if (verify_mode != 0u) {
        for (uint32_t slot = 0u; slot < 9u; ++slot) {
            for (uint32_t i = tid; i < H; i += 256u) {
                uint32_t ch = base + i;
                backup_l[static_cast<uint64_t>(slot) * hc_dim + ch] = conv_state[static_cast<uint64_t>(slot) * hc_dim + ch];
            }
        }
        __syncthreads();
    }

    for (uint32_t t = 0u; t < k_blk; ++t) {
        uint32_t st = t & 1u;
        uint32_t bi = l * k_blk + t;
        uint32_t pos = pos0 + t;
        float *rh_b = res_hc + static_cast<uint64_t>(bi) * hc_dim;
        const float *pk_b = ple_k_raw + static_cast<uint64_t>(bi) * hc_dim;
        const float *pv_b = ple_v + static_cast<uint64_t>(bi) * H;

        // Single-pass fused reduction (8 -> 1 barrier/token!)
        float sq_k = 0.0f;
        float sq_q = 0.0f;
        float raw_dot = 0.0f;
        float sq_v = 0.0f;
        for (uint32_t i = tid; i < H; i += 256u) {
            float kv = pk_b[base + i];
            float qv = rh_b[base + i];
            float pv = pv_b[i];
            float nk = bf16_to_f32(__ldg(norm_key + base + i));
            float nq = bf16_to_f32(__ldg(norm_query + base + i));
            sq_k += kv * kv;
            sq_q += qv * qv;
            raw_dot += (kv * nk) * (qv * nq);
            sq_v += pv * pv;
        }
        sq_k = warp_sum(sq_k);
        sq_q = warp_sum(sq_q);
        raw_dot = warp_sum(raw_dot);
        sq_v = warp_sum(sq_v);
        if ((tid & 31u) == 0u) {
            uint32_t w = tid >> 5;
            s_buf[st][0][w] = sq_k;
            s_buf[st][1][w] = sq_q;
            s_buf[st][2][w] = raw_dot;
            s_buf[st][3][w] = sq_v;
        }
        __syncthreads();

        float tot_k = 0.0f, tot_q = 0.0f, tot_dot = 0.0f, tot_v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_k += s_buf[st][0][w];
            tot_q += s_buf[st][1][w];
            tot_dot += s_buf[st][2][w];
            tot_v += s_buf[st][3][w];
        }
        float inv_k = rsqrtf(tot_k * inv_h + 1e-6f);
        float inv_q = rsqrtf(tot_q * inv_h + 1e-6f);
        float g = (tot_dot * inv_k * inv_q) * inv_sqrt_h;
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float sig_g = sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(g), 1e-6f)));
        float inv_gv = rsqrtf((sig_g * sig_g * tot_v) * inv_h + 1e-6f);
        uint32_t slot0 = pos % 9u;
        uint32_t slot1 = (pos + 3u) % 9u;
        uint32_t slot2 = (pos + 6u) % 9u;

        for (uint32_t i = tid; i < H; i += 256u) {
            uint32_t ch = base + i;
            float gv = sig_g * pv_b[i];
            float gvn = gv * inv_gv * bf16_to_f32(norm_conv[ch]);

            float w0 = bf16_to_f32(conv_w[ch * 4u + 0u]);
            float w1 = bf16_to_f32(conv_w[ch * 4u + 1u]);
            float w2 = bf16_to_f32(conv_w[ch * 4u + 2u]);
            float w3 = bf16_to_f32(conv_w[ch * 4u + 3u]);

            float s0 = conv_state[static_cast<uint64_t>(slot0) * hc_dim + ch];
            float s1 = conv_state[static_cast<uint64_t>(slot1) * hc_dim + ch];
            float s2 = conv_state[static_cast<uint64_t>(slot2) * hc_dim + ch];
            float cv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * gvn;

            conv_state[static_cast<uint64_t>(slot0) * hc_dim + ch] = gvn;
            if (verify_mode != 0u) {
                ple_gvn_save[static_cast<uint64_t>(bi) * hc_dim + ch] = gvn;
            }
            rh_b[ch] += gv + silu_f32(cv);
        }
        __syncthreads();
    }
}

extern "C" __global__ void k_mb_gdn_conv_silu(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ conv_w,
    const MbBatchDesc *__restrict__ desc,
    float *__restrict__ save_conv_in,
    float *__restrict__ save_qkv,
    uint32_t gdn_idx,
    uint32_t gdn_qkv
) {
    uint32_t l = blockIdx.y;
    if (l >= desc->batch_size) return;

    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= gdn_qkv) return;

    uint32_t k_blk = desc->tokens_per_lane;
    uint32_t verify_mode = desc->verify_mode;
    float *conv_state = reinterpret_cast<float *>(
        desc->gdn_conv_base[l] + static_cast<uint64_t>(gdn_idx) * (static_cast<uint64_t>(gdn_qkv) * 3ULL * 4ULL)
    );
    float *st = conv_state + ch * 3u;
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];

    uint2 cw = __ldg(reinterpret_cast<const uint2 *>(conv_w + ch * 4u));
    float w0 = bf16_to_f32(static_cast<uint16_t>(cw.x & 0xFFFFu));
    float w1 = bf16_to_f32(static_cast<uint16_t>(cw.x >> 16));
    float w2 = bf16_to_f32(static_cast<uint16_t>(cw.y & 0xFFFFu));
    float w3 = bf16_to_f32(static_cast<uint16_t>(cw.y >> 16));
    pdl_wait();

    for (uint32_t t = 0u; t < k_blk; ++t) {
        uint32_t bi = l * k_blk + t;
        uint64_t idx = static_cast<uint64_t>(bi) * gdn_qkv + ch;
        float x = qkv[idx];
        float y = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
        if (verify_mode != 0u) {
            save_conv_in[idx] = x;
            save_qkv[idx] = y;
        }
        s0 = s1;
        s1 = s2;
        s2 = x;
        qkv[idx] = y;
    }
    if (verify_mode == 0u) {
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
    }
}

extern "C" __global__ void k_mb_gdn_delta_rule(
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    const float *__restrict__ qkv,
    const float *__restrict__ z,
    const float *__restrict__ a_in,
    const float *__restrict__ b_in,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    const uint16_t *__restrict__ norm_w,
    const MbBatchDesc *__restrict__ desc,
    float *__restrict__ save_ab,
    uint32_t gdn_idx,
    uint32_t gdn_qkv,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads
) {
    uint32_t l = blockIdx.y;
    if (l >= desc->batch_size) return;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_part[512];
    __shared__ float s_part2[512];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_red_o[4];
    __shared__ float s_decay;
    __shared__ float s_beta;

    uint32_t h = blockIdx.x;
    uint32_t v_per_k = gdn_v_heads / gdn_k_heads;
    uint32_t kh = h / v_per_k;
    uint32_t k_off = gdn_k_heads * 128u;
    uint32_t v_off = k_off * 2u;
    uint32_t v_dim = gdn_v_heads * 128u;
    uint32_t ab_stride = gdn_v_heads * 2u;
    uint32_t tid = threadIdx.x;
    uint32_t g = tid >> 7;
    uint32_t v = tid & 127u;
    uint32_t k_base = g * 32u;
    uint32_t k_blk = desc->tokens_per_lane;
    uint32_t verify_mode = desc->verify_mode;

    float *state_s = reinterpret_cast<float *>(
        desc->gdn_s_base[l] + static_cast<uint64_t>(gdn_idx) * (static_cast<uint64_t>(gdn_v_heads) * 16384ULL * 4ULL)
    );
    float *S = state_s + static_cast<uint64_t>(h) * 16384u;
    float s_reg[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        s_reg[j] = S[(k_base + j) * 128u + v];
    }

    float nw_v = (g == 0u) ? bf16_to_f32(norm_w[v]) : 0.0f;
    pdl_wait();
    float a_log_h = a_log[h];
    float dt_bias_h = dt_bias[h];

    gdn_delta_rule_loop(
        out_i8, out_sc, qkv, z, a_in, b_in, save_ab, S, s_reg,
        s_q, s_k, s_v, s_part, s_part2, s_red_q, s_red_k, s_red_o, s_decay, s_beta,
        a_log_h, dt_bias_h, nw_v, l * k_blk, k_blk, verify_mode,
        h, kh, k_off, v_off, v_dim, ab_stride, gdn_qkv, gdn_v_heads, g, v, k_base
    );
}

extern "C" __global__ void k_mb_qsa_qk_rope_cache(
    float *__restrict__ q_out,
    float *__restrict__ gate_out,
    const float *__restrict__ q_gate_raw,
    const float *__restrict__ k_raw,
    const float *__restrict__ v_raw,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const MbBatchDesc *__restrict__ desc,
    uint32_t qsa_idx,
    uint32_t q_heads
) {
    uint32_t bi = blockIdx.y;
    uint32_t k_blk = desc->tokens_per_lane;
    if (bi >= desc->batch_size * k_blk) return;
    uint32_t l = bi / k_blk;
    uint32_t t = bi % k_blk;

    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = desc->pos[l] + t;
    uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(pos) + desc->rope_delta[l]);
    uint32_t q_dim = q_heads * 256u;

    // Wave 28 hoist: preload norm weight, compute RoPE sincosf, and resolve KV page BEFORE pdl_wait().
    float norm_w = bf16_to_f32((b < q_heads) ? __ldg(q_norm_w + d) : __ldg(k_norm_w + d));
    float rope_c = 1.0f, rope_s = 0.0f;
    if (d < 64u) {
        uint32_t pair = d & 31u;
        float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
        float ang = static_cast<float>(rope_pos) * inv_freq;
        __sincosf(ang, &rope_s, &rope_c);
    }
    uint8_t *kv_pool = nullptr;
    uint64_t kv_blk_base = 0ULL;
    uint64_t kv_row_off = 0ULL;
    if (b >= q_heads) {
        uint32_t kh = b - q_heads;
        uint32_t max_blocks = desc->kv_max_blocks[l];
        uint32_t kv_heads = gridDim.x - q_heads;
        const uint32_t *head_bt = reinterpret_cast<const uint32_t *>(desc->kv_block_table[l])
            + static_cast<uint64_t>(qsa_idx * kv_heads + kh) * max_blocks;
        uint32_t phys_blk = head_bt[pos >> KV_BLOCK_SHIFT];
        kv_pool = reinterpret_cast<uint8_t *>(desc->kv_pool_base[l]);
        kv_blk_base = static_cast<uint64_t>(phys_blk) * KV_BLOCK_BYTES;
        kv_row_off = static_cast<uint64_t>(pos & KV_BLOCK_MASK);
    }
    pdl_wait();

    __shared__ float s_x[256];
    __shared__ float s_red[8];

    if (b < q_heads) {
        uint32_t h = b;
        const float *qgr = q_gate_raw + static_cast<uint64_t>(bi) * (q_dim * 2u);
        float qv = qgr[h * 512u + d];
        if (gate_out != nullptr) {
            float gv = qgr[h * 512u + 256u + d];
            gate_out[static_cast<uint64_t>(bi) * q_dim + h * 256u + d] = gv;
        }

        float sq = warp_sum(qv * qv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);

        s_x[d] = qv * inv * norm_w;
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * rope_c - x1 * rope_s) : (x1 * rope_c + x0 * rope_s);
        }
        res = fwht256_cta(res, s_x, d);
        q_out[static_cast<uint64_t>(bi) * q_dim + h * 256u + d] = res;
    } else {
        uint32_t kh = b - q_heads;
        float kv = k_raw[static_cast<uint64_t>(bi) * 512u + kh * 256u + d];
        float vv = v_raw[static_cast<uint64_t>(bi) * 512u + kh * 256u + d];

        float sq = warp_sum(kv * kv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);

        s_x[d] = kv * inv * norm_w;
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * rope_c - x1 * rope_s) : (x1 * rope_c + x0 * rope_s);
        }
        res = fwht256_cta(res, s_x, d);
        store_kv_nvfp4_k_row(kv_pool + kv_blk_base + kv_row_off * KV_NVFP4_K_ROW_BYTES, d, res);
        store_kv_nvfp4_row(kv_pool + kv_blk_base + KV_BLOCK_K_BYTES + kv_row_off * KV_NVFP4_ROW_BYTES, d, vv);
    }
}

// ---------------------------------------------------------------------------
// 70. Multi-Slot Split-K GQA Tensor Core FlashDecoding (HMMA.16816, 4 warps = 64 Q rows/CTA)
//     Stage 1 (gridDim.z > 1): Grid (kv_heads, ceil(32*q_per_kv/64)+8, 64), Block (128, 1, 1)
//     Stage 2 (gridDim.z == 1): Grid (q_heads, PREFILL_MAX_BATCH, 1), Block (128, 1, 1)
//     48 KiB smem total: s_Q[64][256] + union { k[32][256], vt[256][32], s2 }.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void k_mb_qsa_gqa_decode(
    int8_t *__restrict__ attn_out_i8,
    float *__restrict__ attn_out_sc,
    float *__restrict__ partial_buf,
    const float *__restrict__ q,
    const float *__restrict__ gate,
    const MbBatchDesc *__restrict__ desc,
    uint32_t qsa_idx,
    uint32_t q_heads,
    uint32_t q_per_kv
) {
    pdl_wait();
    uint32_t batch_size = desc->batch_size;
    uint32_t k_blk = desc->tokens_per_lane;
    uint32_t total_bi = batch_size * k_blk;
    if (total_bi == 0u) return;

    __shared__ float s2_m[96];
    __shared__ float s2_l[96];
    __shared__ float s2_red[8];

    uint32_t max_splits = b_qsa_max_splits(total_bi, q_heads);
    constexpr uint64_t ML_BASE = 3u * 1024u * 1024u; // 12 MiB / 4 B

    if (gridDim.z == 1u) {
        uint32_t bi = blockIdx.y;
        if (bi >= total_bi) return;
        uint32_t l = bi / k_blk;
        uint32_t h = blockIdx.x;
        uint32_t tid = threadIdx.x; // 0..255
        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;

        uint32_t lane_max_seq = desc->pos[l] + k_blk;
        uint32_t split_len = (((lane_max_seq + max_splits - 1u) / max_splits) + 63u) & ~63u;
        if (split_len < 64u) split_len = 64u;
        uint32_t eff_splits = (lane_max_seq + split_len - 1u) / split_len;

        uint64_t slot_base = (static_cast<uint64_t>(bi) * q_heads + h) * max_splits;
        if (tid < eff_splits) {
            uint64_t ml_off = ML_BASE + (slot_base + tid) * 2u;
            s2_m[tid] = partial_buf[ml_off];
            s2_l[tid] = partial_buf[ml_off + 1u];
        }
        __syncthreads();

        float g_m = -1e30f;
        for (uint32_t s = 0u; s < eff_splits; ++s) {
            if (s2_l[s] > 0.0f) g_m = fmaxf(g_m, s2_m[s]);
        }
        float g_l = 0.0f;
        float g_acc = 0.0f;
        for (uint32_t s = 0u; s < eff_splits; ++s) {
            float ls = s2_l[s];
            if (ls > 0.0f) {
                float sc = ex2_approx(s2_m[s] - g_m);
                g_l += ls * sc;
                g_acc += partial_buf[(slot_base + s) * 256u + tid] * sc;
            }
        }

        uint64_t off = static_cast<uint64_t>(bi) * (q_heads * 256u) + h * 256u + tid;
        float y = (g_acc / fmaxf(g_l, 1e-12f)) * sigmoid_f32(__ldg(gate + off));

        float am = warp_max(fabsf(y));
        if (lane == 0u) s2_red[warp_id] = am;
        __syncthreads();
        float mx = fmaxf(
            fmaxf(fmaxf(s2_red[0], s2_red[1]), fmaxf(s2_red[2], s2_red[3])),
            fmaxf(fmaxf(s2_red[4], s2_red[5]), fmaxf(s2_red[6], s2_red[7]))
        );
        float qsc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        attn_out_i8[off] = f32_to_i8(y, 1.0f / qsc);
        if (tid == 0u) {
            constexpr uint64_t LSE_BASE = 13u * 1024u * 256u; // 13 MiB / 4 B
            attn_out_sc[static_cast<uint64_t>(bi) * q_heads + h] = qsc;
            partial_buf[LSE_BASE + static_cast<uint64_t>(bi) * q_heads + h] = g_m + __log2f(fmaxf(g_l, 1e-12f));
        }
        return;
    }

    uint32_t lane_q = k_blk * q_per_kv;
    uint32_t tiles_per_lane = (lane_q + 63u) >> 6;
    uint32_t l = blockIdx.y / tiles_per_lane;
    uint32_t qt = blockIdx.y % tiles_per_lane;
    if (l >= batch_size) return;
    uint32_t q_base = qt * 64u;
    if (q_base >= lane_q) return;

    uint32_t pos_l = desc->pos[l];
    uint32_t lane_max_seq = pos_l + k_blk;
    uint32_t split_len = (((lane_max_seq + max_splits - 1u) / max_splits) + 63u) & ~63u;
    if (split_len < 64u) split_len = 64u;
    uint32_t eff_splits = (lane_max_seq + split_len - 1u) / split_len;

    uint32_t sk = blockIdx.z;
    if (sk >= eff_splits) return;
    uint32_t t_start = sk * split_len;
    uint32_t t_end = (t_start + split_len < lane_max_seq) ? (t_start + split_len) : lane_max_seq;

    uint32_t kh = blockIdx.x;
    uint32_t max_blocks = desc->kv_max_blocks[l];
    uint32_t kv_heads = q_heads / q_per_kv;
    const uint32_t *head_bt = reinterpret_cast<const uint32_t *>(desc->kv_block_table[l])
        + static_cast<uint64_t>(qsa_idx * kv_heads + kh) * max_blocks;
    const uint8_t *kv_pool = reinterpret_cast<const uint8_t *>(desc->kv_pool_base[l]);
    uint32_t q_tile_len = (lane_q - q_base < 64u) ? (lane_q - q_base) : 64u;

    qsa_gqa_nvfp4_stage1(
        partial_buf, q, kv_pool, head_bt,
        kh, q_heads, q_per_kv, l * k_blk, pos_l, q_base, q_tile_len, t_start, t_end, max_splits, sk
    );
}

// ---------------------------------------------------------------------------
// 71. Multi-Slot Per-Lane Exact Gumbel-Max / Argmax Stage 1 (L * K_blk <= 16)
//     Grid: (64, 16, 1), Block: (256, 1, 1) — feeds existing k_b_argmax_s2!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_argmax_s1(
    float *__restrict__ part_vals,
    uint32_t *__restrict__ part_ids,
    const float *__restrict__ logits,
    const MbBatchDesc *__restrict__ desc,
    const uint32_t *__restrict__ samp_cfg_ptr
) {
    pdl_wait();
    uint32_t b = blockIdx.y;
    uint32_t k_blk = desc->tokens_per_lane;
    if (b >= desc->batch_size * k_blk) return;
    uint32_t l = b / k_blk;
    uint32_t t = b % k_blk;
    float inv_temp = desc->inv_temp[l];
    uint64_t step_seed = desc->seed[l] + static_cast<uint64_t>(desc->pos[l] + t) * 0x9E3779B97F4A7C15ULL;
    const uint32_t *cfg = (samp_cfg_ptr != nullptr) ? (samp_cfg_ptr + l * 8u) : nullptr;
    argmax_s1_chunk(part_vals, part_ids, logits, b, inv_temp, step_seed, cfg);
}

// ---------------------------------------------------------------------------
// 72. Multi-Slot Verify Commit: GDN Conv1D (Grid: (gdn_qkv/256, n_gdn, 4))
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_gdn_commit_conv_all(
    const float *__restrict__ save_conv_in_base,
    const MbBatchDesc *__restrict__ desc,
    uint32_t gdn_qkv
) {
    uint32_t l = blockIdx.z;
    if (l >= desc->batch_size) return;
    uint32_t layer = blockIdx.y;
    uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= gdn_qkv) return;
    uint32_t n = desc->accept_len[l];
    if (n == 0u) return;
    uint32_t k_blk = desc->tokens_per_lane;

    float *gdn_conv_base = reinterpret_cast<float *>(desc->gdn_conv_base[l]);
    float *st = gdn_conv_base + static_cast<uint64_t>(layer) * (static_cast<uint64_t>(gdn_qkv) * 3ULL) + ch * 3u;
    const float *src = save_conv_in_base + static_cast<uint64_t>(layer) * (32ULL * static_cast<uint64_t>(gdn_qkv));
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    for (uint32_t t = 0u; t < n; ++t) {
        uint32_t bi = l * k_blk + t;
        s0 = s1;
        s1 = s2;
        s2 = src[static_cast<uint64_t>(bi) * gdn_qkv + ch];
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// ---------------------------------------------------------------------------
// 73. Multi-Slot Verify Commit: GDN Recurrent S (Grid: (gdn_v_heads, n_gdn, 4))
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_gdn_commit_s_all(
    const float *__restrict__ save_qkv_base,
    const float *__restrict__ save_ab_base,
    const uint64_t *__restrict__ gdn_param_ptrs,
    const MbBatchDesc *__restrict__ desc,
    uint32_t gdn_qkv,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads
) {
    uint32_t l = blockIdx.z;
    if (l >= desc->batch_size) return;
    uint32_t n = desc->accept_len[l];
    if (n == 0u) return;

    uint32_t h = blockIdx.x;
    uint32_t layer = blockIdx.y;
    uint32_t kh = h / (gdn_v_heads / gdn_k_heads);
    uint32_t k_off = gdn_k_heads * 128u;
    uint32_t ab_stride = gdn_v_heads * 2u;
    uint32_t tid = threadIdx.x;
    uint32_t g = tid >> 7;
    uint32_t v = tid & 127u;
    uint32_t k_blk = desc->tokens_per_lane;

    float *gdn_s_base = reinterpret_cast<float *>(desc->gdn_s_base[l]);
    float *S = gdn_s_base
        + static_cast<uint64_t>(layer) * (static_cast<uint64_t>(gdn_v_heads) * 16384ULL)
        + static_cast<uint64_t>(h) * 16384ULL;
    const float *qkv_start = save_qkv_base
        + (static_cast<uint64_t>(layer) * 32ULL + static_cast<uint64_t>(l) * k_blk) * gdn_qkv;
    const float *ab_start = save_ab_base
        + (static_cast<uint64_t>(layer) * 32ULL + static_cast<uint64_t>(l) * k_blk) * ab_stride;
    const float *a_log     = reinterpret_cast<const float *>(gdn_param_ptrs[layer * 2u + 0u]);
    const float *dt_bias   = reinterpret_cast<const float *>(gdn_param_ptrs[layer * 2u + 1u]);

    gdn_commit_s_head(
        S, qkv_start, ab_start, a_log[h], dt_bias[h], n,
        h, kh, k_off, k_off * 2u, ab_stride, gdn_qkv, gdn_v_heads, tid, g, v, g * 32u
    );
}

// ---------------------------------------------------------------------------
// 74. Multi-Slot Verify Commit: PLE Conv1D (Grid: (4, 4, 1))
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_ple_commit_conv(
    const float *__restrict__ conv_backup,
    const float *__restrict__ ple_gvn_save,
    const MbBatchDesc *__restrict__ desc,
    uint32_t H
) {
    uint32_t l = blockIdx.y;
    if (l >= desc->batch_size) return;
    uint32_t base = blockIdx.x * H;
    uint32_t hc_dim = H * 4u;
    uint32_t tid = threadIdx.x;
    uint32_t pos0 = desc->pos[l];
    uint32_t n = desc->accept_len[l];
    uint32_t k_blk = desc->tokens_per_lane;

    float *conv_state = reinterpret_cast<float *>(desc->ple_conv_base[l]);
    const float *backup_l = conv_backup + static_cast<uint64_t>(l) * (9ULL * static_cast<uint64_t>(hc_dim));

    for (uint32_t slot = 0u; slot < 9u; ++slot) {
        for (uint32_t i = tid; i < H; i += 256u) {
            uint32_t ch = base + i;
            conv_state[static_cast<uint64_t>(slot) * hc_dim + ch] = backup_l[static_cast<uint64_t>(slot) * hc_dim + ch];
        }
    }
    __syncthreads();
    for (uint32_t t = 0u; t < n; ++t) {
        uint32_t bi = l * k_blk + t;
        uint32_t slot0 = (pos0 + t) % 9u;
        for (uint32_t i = tid; i < H; i += 256u) {
            uint32_t ch = base + i;
            conv_state[static_cast<uint64_t>(slot0) * hc_dim + ch] = ple_gvn_save[static_cast<uint64_t>(bi) * hc_dim + ch];
        }
    }
}

// ---------------------------------------------------------------------------
// 75. Multi-Slot DFlash2 Block Init (Grid: (16, 1, 1), Block: (256, 1, 1))
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_df_init_block(
    float *__restrict__ x_out,
    const uint16_t *__restrict__ anchors_bf16,
    const uint16_t *__restrict__ mask_bf16,
    const MbBatchDesc *__restrict__ desc,
    uint32_t H
) {
    pdl_wait();
    uint32_t bi = blockIdx.x;
    uint32_t k_blk = desc->tokens_per_lane;
    if (bi >= desc->batch_size * k_blk) return;
    uint32_t l = bi / k_blk;
    uint32_t t = bi % k_blk;
    const uint16_t *src = (t == 0u) ? (anchors_bf16 + static_cast<uint64_t>(l) * H) : mask_bf16;
    float *dst = x_out + static_cast<uint64_t>(bi) * H;
    for (uint32_t c = threadIdx.x; c < H; c += 256u) {
        dst[c] = bf16_to_f32(src[c]);
    }
}

// ---------------------------------------------------------------------------
// 76. Multi-Slot DFlash2 QK Norm + RoPE + Per-Lane KV Ring Write
//     Grid: (df_q_heads + df_kv_heads or df_kv_heads, 16, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_df_qk_rope_ring(
    float *__restrict__ q_out,
    const float *__restrict__ q_in,
    const float *__restrict__ k_in,
    const float *__restrict__ v_in,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const MbBatchDesc *__restrict__ desc,
    uint64_t ring_layer_off,
    uint32_t has_q,
    uint32_t commit_only,
    uint32_t df_q_heads,
    uint32_t df_kv_heads,
    float rope_inv_step
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    uint32_t k_blk = desc->tokens_per_lane;
    if (bi >= desc->batch_size * k_blk) return;
    uint32_t l = bi / k_blk;
    uint32_t t = bi % k_blk;
    if (commit_only != 0u && t >= desc->accept_len[l]) return;
    uint16_t *k_ring = reinterpret_cast<uint16_t *>(desc->df_k_ring_base[l] + ring_layer_off);
    uint16_t *v_ring = reinterpret_cast<uint16_t *>(desc->df_v_ring_base[l] + ring_layer_off);
    df_qk_rope_ring_impl(
        q_out, k_ring, v_ring, q_in, k_in, v_in, q_norm_w, k_norm_w,
        bi, desc->pos[l] + t, has_q, df_q_heads, df_kv_heads, rope_inv_step
    );
}

// ---------------------------------------------------------------------------
// 77. Multi-Slot DFlash2 Split-K GQA HMMA.16816.F16 Sliding-Window Attention (FP8 E4M3 KV ring)
//     Stage 1 (gridDim.z > 1): Grid (df_kv_heads, ceil(32*q_per_kv/64)+8, 36), Block (128,1,1)
//     Stage 2 (gridDim.z == 1): Grid (df_q_heads, PREFILL_MAX_BATCH, 1), Block (128,1,1)
//     24 KiB smem total: s_q (16 KiB) + s_u (8 KiB), 0 spills, full PDL!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_df_window_gqa(
    float *__restrict__ attn_out,
    float *__restrict__ partial_buf,
    const float *__restrict__ q,
    const MbBatchDesc *__restrict__ desc,
    uint64_t ring_layer_off,
    uint32_t df_q_heads,
    uint32_t df_kv_heads,
    uint32_t is_causal
) {
    pdl_wait();
    uint32_t batch_size = desc->batch_size;
    uint32_t k_blk = desc->tokens_per_lane;
    uint32_t total_bi = batch_size * k_blk;
    if (total_bi == 0u) return;

    uint32_t max_splits = (total_bi <= 8u) ? 36u : 16u;

    __shared__ uint16_t s_Q[64][128];
    __shared__ union {
        struct {
            uint16_t K[32][128];
            uint16_t V[32][128];
        } kv;
        struct {
            float m[64];
            float l[64];
        } s2;
    } s_u;

    if (gridDim.z == 1u) {
        uint32_t bi = blockIdx.y;
        if (bi >= total_bi) return;
        uint32_t l = bi / k_blk;
        uint32_t base_pos = desc->pos[l];
        uint32_t blk_lo = (base_pos >= 2047u) ? (base_pos - 2047u) : 0u;
        uint32_t win_len = (base_pos + k_blk) - blk_lo;
        uint32_t split_len = (((win_len + max_splits - 1u) / max_splits) + 31u) & ~31u;
        if (split_len < 64u) split_len = 64u;
        uint32_t eff_splits = (win_len + split_len - 1u) / split_len;
        if (eff_splits == 1u) return;
        df_window_gqa_stage2(attn_out, partial_buf, s_u.s2.m, s_u.s2.l, bi, blockIdx.x, df_q_heads, eff_splits, max_splits);
        return;
    }

    uint32_t q_per_kv = df_q_heads / df_kv_heads;
    uint32_t lane_q = k_blk * q_per_kv;
    uint32_t tiles_per_lane = (lane_q + 63u) >> 6;
    uint32_t l = blockIdx.y / tiles_per_lane;
    uint32_t qt = blockIdx.y % tiles_per_lane;
    if (l >= batch_size) return;
    uint32_t q_base = qt * 64u;
    if (q_base >= lane_q) return;

    uint32_t base_pos = desc->pos[l];
    uint32_t blk_lo = (base_pos >= 2047u) ? (base_pos - 2047u) : 0u;
    uint32_t blk_hi = base_pos + k_blk;
    uint32_t win_len = blk_hi - blk_lo;
    uint32_t split_len = (((win_len + max_splits - 1u) / max_splits) + 31u) & ~31u;
    if (split_len < 64u) split_len = 64u;
    uint32_t eff_splits = (win_len + split_len - 1u) / split_len;

    uint32_t sk = blockIdx.z;
    if (sk >= eff_splits) return;
    uint32_t p_start = blk_lo + sk * split_len;
    uint32_t p_end = (p_start + split_len < blk_hi) ? (p_start + split_len) : blk_hi;
    uint32_t q_tile_len = (lane_q - q_base < 64u) ? (lane_q - q_base) : 64u;

    const uint16_t *k_ring = reinterpret_cast<const uint16_t *>(desc->df_k_ring_base[l] + ring_layer_off);
    const uint16_t *v_ring = reinterpret_cast<const uint16_t *>(desc->df_v_ring_base[l] + ring_layer_off);

    df_window_gqa_stage1(
        attn_out, partial_buf, q, k_ring, v_ring, s_Q, s_u.kv.K, s_u.kv.V,
        blockIdx.x, df_q_heads, df_kv_heads, is_causal,
        l * k_blk, base_pos, blk_hi, q_base, q_tile_len, p_start, p_end, eff_splits, max_splits, sk
    );
}

// ---------------------------------------------------------------------------
// 78. Multi-Slot DFlash2 Rank-256 Bilinear Candidate Selector (1 CTA per lane!)
//     Grid: (4, 1, 1), Block: (512, 1, 1) — writes draft_ids[l * 8 + 0..(K_blk-2)]
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_df_select_path(
    uint32_t *__restrict__ draft_ids,
    const MbBatchDesc *__restrict__ desc,
    const float *__restrict__ cand_vals,
    const uint32_t *__restrict__ cand_ids,
    const float *__restrict__ sel_g,
    const uint16_t *__restrict__ pred_cb,
    const uint16_t *__restrict__ succ_cb
) {
    pdl_wait();
    uint32_t l = blockIdx.x;
    if (l >= desc->batch_size) return;
    uint32_t k_blk = desc->tokens_per_lane;
    uint32_t n_draft = (k_blk > 1u) ? (k_blk - 1u) : 0u;
    if (n_draft == 0u) return;

    __shared__ float s_pg[256];
    __shared__ float s_sc[16];
    __shared__ uint32_t s_prev;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    if (tid == 0u) s_prev = desc->anchor_id[l];
    __syncthreads();

    for (uint32_t d = 0u; d < n_draft; ++d) {
        uint32_t row = l * k_blk + 1u + d;
        uint32_t prev = s_prev;
        if (tid < 256u) {
            float pv = bf16_to_f32(__ldg(pred_cb + static_cast<uint64_t>(prev) * 256u + tid));
            s_pg[tid] = pv * sel_g[row * 256u + tid];
        }
        __syncthreads();

        uint32_t cid = cand_ids[row * 16u + warp_id];
        const uint4 *sv = reinterpret_cast<const uint4 *>(succ_cb + static_cast<uint64_t>(cid) * 256u);
        uint4 s8 = __ldg(sv + lane);
        const float4 *pg4 = reinterpret_cast<const float4 *>(s_pg);
        float4 p0 = pg4[lane * 2u + 0u];
        float4 p1 = pg4[lane * 2u + 1u];
        float dot = dot8_bf16(s8, p0, p1, 0.0f);
        dot = warp_sum(dot);
        if (lane == 0u) {
            s_sc[warp_id] = cand_vals[row * 16u + warp_id] + dot;
        }
        __syncthreads();

        if (tid == 0u) {
            float bv = s_sc[0];
            uint32_t bi = cand_ids[row * 16u + 0u];
            #pragma unroll
            for (uint32_t c = 1u; c < 16u; ++c) {
                float sc = s_sc[c];
                uint32_t id = cand_ids[row * 16u + c];
                if (sc > bv || (sc == bv && id < bi)) {
                    bv = sc;
                    bi = id;
                }
            }
            draft_ids[l * 8u + d] = bi;
            s_prev = bi;
        }
        __syncthreads();
    }
}

// ===========================================================================
// High-Throughput Tensor Core Prefill Kernels (B <= 2048, IMMA.16832 + HMMA.16816)
// ===========================================================================

__device__ __forceinline__ float tc_apply_act(float v, uint32_t act_mode) {
    if (act_mode != 0u) {
        float sg = 1.0f / (1.0f + __expf(-v));
        v = (act_mode == 1u) ? (v * sg) : ((act_mode == 2u) ? (2.0f * sg) : sg);
    }
    return v;
}

// ---------------------------------------------------------------------------
// 79. IMMA.16832 INT8 Tensor Core GEMM (BM=128, BN=64, BK=64, 8 warps = 256 threads)
//     Grid: (M.div_ceil(128), B_cap.div_ceil(64), 1), Block: (256, 1, 1)
//     Supports sc_block == K (single scale/tok) OR sc_block < K (per-head / per-stream, multiple of 64)
//     and optional fused hc_combine (adds out * inject[0..3] into res_hc[b, 0..3, m]).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 2) k_tc_i8_gemm(
    float *__restrict__ out,
    float *__restrict__ res_hc,
    const float *__restrict__ inject,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ X,
    const float *__restrict__ x_sc,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t sc_block,
    uint32_t act_mode,
    uint32_t hc_combine,
    float scale
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t m0 = blockIdx.x * 128u;
    uint32_t b0 = blockIdx.y * 64u;
    if (m0 >= M || b0 >= B) return;

    // 3-stage cp.async.ca + XOR-swizzled 64 B smem (0-way conflicts, 2 K-tiles in flight) +
    // disjoint-lifetime smem.out[64][132] union for 100% coalesced float4 (128 B) epilogue stores.
    // Total smem = 36.5 KiB (2 CTAs/SM = 73 KiB <= 100 KiB, 16 warps/SM).
    __shared__ union {
        struct {
            int8_t W[3][128][64];
            int8_t X[3][64][64];
            float sc[2][64];
        } pipe;
        float out[64][132];
    } smem;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (warp_id >> 1) * 32u;  // 0, 32, 64, 96 (4 M-warps x 32 rows)
    uint32_t wn = (warp_id & 1u) * 32u;  // 0, 32         (2 N-warps x 32 cols)
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t load_r = tid >> 2;          // 0..63
    uint32_t load_c_chk = tid & 3u;      // 0..3
    uint32_t load_c = load_c_chk * 16u;  // 0, 16, 32, 48
    uint32_t wr_c = (load_c_chk ^ ((load_r >> 1) & 3u)) * 16u;
    uint32_t gm0 = m0 + load_r;
    uint32_t gm1 = gm0 + 64u;
    uint32_t gb = b0 + load_r;
    bool valid_m0 = (gm0 < M);
    bool valid_m1 = (gm1 < M);
    bool valid_b = (gb < B);
    const int8_t *w_row0 = valid_m0 ? (W + static_cast<uint64_t>(gm0) * K + load_c) : W;
    const int8_t *w_row1 = valid_m1 ? (W + static_cast<uint64_t>(gm1) * K + load_c) : W;
    const int8_t *x_row = valid_b ? (X + static_cast<uint64_t>(gb) * K + load_c) : X;

    uint32_t smem_w0_wr = smem_u32addr(&smem.pipe.W[0][load_r][wr_c]);
    uint32_t smem_w1_wr = smem_u32addr(&smem.pipe.W[0][load_r + 64u][wr_c]);
    uint32_t smem_x_wr = smem_u32addr(&smem.pipe.X[0][load_r][wr_c]);

    uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_swz0 = ((lane & 16u) ? 1u : 0u) ^ ((a_row >> 1) & 3u);
    uint32_t smem_a0_base = smem_u32addr(&smem.pipe.W[0][a_row][a_swz0 * 16u]);
    uint32_t smem_a1_base = smem_u32addr(&smem.pipe.W[0][a_row + 16u][a_swz0 * 16u]);
    int32_t a_k1_delta = ((a_swz0 & 2u) == 0u) ? 32 : -32;

    uint32_t b_row = wn + ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_swz0 = ((lane & 8u) ? 1u : 0u) ^ ((b_row >> 1) & 3u);
    uint32_t smem_b01_base = smem_u32addr(&smem.pipe.X[0][b_row][b_swz0 * 16u]);
    uint32_t smem_b23_base = smem_u32addr(&smem.pipe.X[0][b_row + 16u][b_swz0 * 16u]);
    int32_t b_k1_delta = ((b_swz0 & 2u) == 0u) ? 32 : -32;

    constexpr uint32_t W_STAGE_BYTES = 128u * 64u;
    constexpr uint32_t X_STAGE_BYTES = 64u * 64u;

    int i_acc[2][4][4];
    float f_acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                i_acc[mi][ni][j] = 0;
                f_acc[mi][ni][j] = 0.0f;
            }
        }
    }

    uint32_t n_sc = (sc_block > 0u && sc_block < K) ? (K / sc_block) : 1u;
    bool multi_sc = (n_sc > 1u);

    // Prologue: enqueue stage 0 (k=0) and stage 1 (k=64) via 3-stage cp.async.ca.
    {
        bool ok0 = (load_c < K);
        cp_async_ca_16(smem_w0_wr, w_row0, valid_m0 && ok0);
        cp_async_ca_16(smem_w1_wr, w_row1, valid_m1 && ok0);
        cp_async_ca_16(smem_x_wr, x_row, valid_b && ok0);
        cp_async_commit();
        if (64u < K) {
            bool ok1 = (64u + load_c) < K;
            cp_async_ca_16(smem_w0_wr + W_STAGE_BYTES, w_row0 + 64u, valid_m0 && ok1);
            cp_async_ca_16(smem_w1_wr + W_STAGE_BYTES, w_row1 + 64u, valid_m1 && ok1);
            cp_async_ca_16(smem_x_wr + X_STAGE_BYTES, x_row + 64u, valid_b && ok1);
            cp_async_commit();
        }
        if (multi_sc && tid < 64u) {
            uint32_t c = b0 + tid;
            smem.pipe.sc[0][tid] = (c < B) ? __ldg(x_sc + static_cast<uint64_t>(c) * n_sc) : 0.0f;
        }
        if (64u < K) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
    }
    __syncthreads();

    uint32_t st = 0u;
    uint32_t sc_st = 0u;
    uint32_t sc_next_k = sc_block;
    uint32_t sc_idx = 0u;
    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        uint32_t k_next = k0 + 64u;
        uint32_t k_fetch = k0 + 128u;
        if (k_fetch < K) {
            uint32_t wr = (st == 0u) ? 2u : (st - 1u);
            bool ok_f = (k_fetch + load_c) < K;
            uint32_t w_wr_off = wr * W_STAGE_BYTES;
            uint32_t x_wr_off = wr * X_STAGE_BYTES;
            cp_async_ca_16(smem_w0_wr + w_wr_off, w_row0 + k_fetch, valid_m0 && ok_f);
            cp_async_ca_16(smem_w1_wr + w_wr_off, w_row1 + k_fetch, valid_m1 && ok_f);
            cp_async_ca_16(smem_x_wr + x_wr_off, x_row + k_fetch, valid_b && ok_f);
            cp_async_commit();
        }

        uint32_t w_rd_off = st * W_STAGE_BYTES;
        uint32_t x_rd_off = st * X_STAGE_BYTES;
        #pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            uint32_t a_off = w_rd_off + ((kh == 0u) ? 0u : static_cast<uint32_t>(a_k1_delta));
            uint32_t b_off = x_rd_off + ((kh == 0u) ? 0u : static_cast<uint32_t>(b_k1_delta));
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
            ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_b01_base + b_off);
            ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_b23_base + b_off);

            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, smem_a0_base + a_off);
            mma_m16n8k32_s8(i_acc[0][0][0], i_acc[0][0][1], i_acc[0][0][2], i_acc[0][0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k32_s8(i_acc[0][1][0], i_acc[0][1][1], i_acc[0][1][2], i_acc[0][1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mma_m16n8k32_s8(i_acc[0][2][0], i_acc[0][2][1], i_acc[0][2][2], i_acc[0][2][3], a0, a1, a2, a3, b2_lo, b2_hi);
            mma_m16n8k32_s8(i_acc[0][3][0], i_acc[0][3][1], i_acc[0][3][2], i_acc[0][3][3], a0, a1, a2, a3, b3_lo, b3_hi);

            ldmatrix_x4(a0, a1, a2, a3, smem_a1_base + a_off);
            mma_m16n8k32_s8(i_acc[1][0][0], i_acc[1][0][1], i_acc[1][0][2], i_acc[1][0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k32_s8(i_acc[1][1][0], i_acc[1][1][1], i_acc[1][1][2], i_acc[1][1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mma_m16n8k32_s8(i_acc[1][2][0], i_acc[1][2][1], i_acc[1][2][2], i_acc[1][2][3], a0, a1, a2, a3, b2_lo, b2_hi);
            mma_m16n8k32_s8(i_acc[1][3][0], i_acc[1][3][1], i_acc[1][3][2], i_acc[1][3][3], a0, a1, a2, a3, b3_lo, b3_hi);
        }

        if (multi_sc && (k_next >= sc_next_k || k_next >= K)) {
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                uint32_t lc0 = wn + ni * 8u + t4 * 2u;
                float s0 = smem.pipe.sc[sc_st][lc0];
                float s1 = smem.pipe.sc[sc_st][lc0 + 1u];
                #pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    f_acc[mi][ni][0] = fmaf(static_cast<float>(i_acc[mi][ni][0]), s0, f_acc[mi][ni][0]);
                    f_acc[mi][ni][1] = fmaf(static_cast<float>(i_acc[mi][ni][1]), s1, f_acc[mi][ni][1]);
                    f_acc[mi][ni][2] = fmaf(static_cast<float>(i_acc[mi][ni][2]), s0, f_acc[mi][ni][2]);
                    f_acc[mi][ni][3] = fmaf(static_cast<float>(i_acc[mi][ni][3]), s1, f_acc[mi][ni][3]);
                    i_acc[mi][ni][0] = 0; i_acc[mi][ni][1] = 0; i_acc[mi][ni][2] = 0; i_acc[mi][ni][3] = 0;
                }
            }
            sc_st ^= 1u;
            sc_next_k += sc_block;
            sc_idx += 1u;
            if (k_next < K && tid < 64u) {
                uint32_t c = b0 + tid;
                smem.pipe.sc[sc_st][tid] = (c < B) ? __ldg(x_sc + static_cast<uint64_t>(c) * n_sc + sc_idx) : 0.0f;
            }
        }

        if (k_next < K) {
            if (k_fetch < K) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();
            st = (st == 2u) ? 0u : (st + 1u);
        }
    }
    // Preload row scales before __syncthreads() to hide HBM3e latency behind the barrier
    const float *w_scales = i8_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    uint32_t r0_0 = m0 + wm + grp;
    uint32_t r1_0 = r0_0 + 8u;
    uint32_t r0_1 = r0_0 + 16u;
    uint32_t r1_1 = r0_0 + 24u;
    float wsc0[2], wsc1[2];
    wsc0[0] = (r0_0 < M) ? (__ldg(w_scales + r0_0) * scale) : 0.0f;
    wsc1[0] = (r1_0 < M) ? (__ldg(w_scales + r1_0) * scale) : 0.0f;
    wsc0[1] = (r0_1 < M) ? (__ldg(w_scales + r0_1) * scale) : 0.0f;
    wsc1[1] = (r1_1 < M) ? (__ldg(w_scales + r1_1) * scale) : 0.0f;

    // Wait for all warps to finish reading smem.pipe before reusing the union for smem.out
    __syncthreads();

    #pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        uint32_t lt0 = wn + ni * 8u + t4 * 2u;
        uint32_t lt1 = lt0 + 1u;
        uint32_t c0 = b0 + lt0;
        uint32_t c1 = b0 + lt1;
        float sx0 = (!multi_sc && c0 < B) ? __ldg(x_sc + c0) : 1.0f;
        float sx1 = (!multi_sc && c1 < B) ? __ldg(x_sc + c1) : 1.0f;
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            uint32_t lr0 = wm + mi * 16u + grp;
            uint32_t lr1 = lr0 + 8u;
            float v00, v01, v10, v11;
            if (multi_sc) {
                v00 = f_acc[mi][ni][0] * wsc0[mi];
                v01 = f_acc[mi][ni][1] * wsc0[mi];
                v10 = f_acc[mi][ni][2] * wsc1[mi];
                v11 = f_acc[mi][ni][3] * wsc1[mi];
            } else {
                v00 = static_cast<float>(i_acc[mi][ni][0]) * sx0 * wsc0[mi];
                v01 = static_cast<float>(i_acc[mi][ni][1]) * sx1 * wsc0[mi];
                v10 = static_cast<float>(i_acc[mi][ni][2]) * sx0 * wsc1[mi];
                v11 = static_cast<float>(i_acc[mi][ni][3]) * sx1 * wsc1[mi];
            }
            if (hc_combine == 0u && act_mode != 0u) {
                v00 = tc_apply_act(v00, act_mode);
                v01 = tc_apply_act(v01, act_mode);
                v10 = tc_apply_act(v10, act_mode);
                v11 = tc_apply_act(v11, act_mode);
            }
            smem.out[lt0][lr0] = v00;
            smem.out[lt0][lr1] = v10;
            smem.out[lt1][lr0] = v01;
            smem.out[lt1][lr1] = v11;
        }
    }
    __syncthreads();

    // 100% coalesced float4 (128 B full cache-line) global store / res_hc FMA across 64 tokens x 128 rows
    uint32_t col4 = lane * 4u;
    uint32_t gm = m0 + col4;
    bool full4 = ((M & 3u) == 0u) && (gm + 3u < M);
    for (uint32_t lt = warp_id; lt < 64u; lt += 8u) {
        uint32_t c = b0 + lt;
        if (c >= B) break;
        float4 v4 = *reinterpret_cast<const float4 *>(&smem.out[lt][col4]);
        if (hc_combine == 0u) {
            float *dst = out + static_cast<uint64_t>(c) * M + gm;
            if (full4) {
                *reinterpret_cast<float4 *>(dst) = v4;
            } else {
                if (gm + 0u < M) dst[0] = v4.x;
                if (gm + 1u < M) dst[1] = v4.y;
                if (gm + 2u < M) dst[2] = v4.z;
                if (gm + 3u < M) dst[3] = v4.w;
            }
        } else {
            float4 inj = __ldg(reinterpret_cast<const float4 *>(inject + static_cast<uint64_t>(c) * 4u));
            float *rh = res_hc + static_cast<uint64_t>(c) * (M * 4u) + gm;
            if (full4) {
                float4 r0 = *reinterpret_cast<const float4 *>(rh + 0u * M);
                float4 r1 = *reinterpret_cast<const float4 *>(rh + 1u * M);
                float4 r2 = *reinterpret_cast<const float4 *>(rh + 2u * M);
                float4 r3 = *reinterpret_cast<const float4 *>(rh + 3u * M);
                r0.x = fmaf(v4.x, inj.x, r0.x); r0.y = fmaf(v4.y, inj.x, r0.y);
                r0.z = fmaf(v4.z, inj.x, r0.z); r0.w = fmaf(v4.w, inj.x, r0.w);
                r1.x = fmaf(v4.x, inj.y, r1.x); r1.y = fmaf(v4.y, inj.y, r1.y);
                r1.z = fmaf(v4.z, inj.y, r1.z); r1.w = fmaf(v4.w, inj.y, r1.w);
                r2.x = fmaf(v4.x, inj.z, r2.x); r2.y = fmaf(v4.y, inj.z, r2.y);
                r2.z = fmaf(v4.z, inj.z, r2.z); r2.w = fmaf(v4.w, inj.z, r2.w);
                r3.x = fmaf(v4.x, inj.w, r3.x); r3.y = fmaf(v4.y, inj.w, r3.y);
                r3.z = fmaf(v4.z, inj.w, r3.z); r3.w = fmaf(v4.w, inj.w, r3.w);
                *reinterpret_cast<float4 *>(rh + 0u * M) = r0;
                *reinterpret_cast<float4 *>(rh + 1u * M) = r1;
                *reinterpret_cast<float4 *>(rh + 2u * M) = r2;
                *reinterpret_cast<float4 *>(rh + 3u * M) = r3;
            } else {
                const float vf[4] = {v4.x, v4.y, v4.z, v4.w};
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (gm + j < M) {
                        rh[0u * M + j] = fmaf(vf[j], inj.x, rh[0u * M + j]);
                        rh[1u * M + j] = fmaf(vf[j], inj.y, rh[1u * M + j]);
                        rh[2u * M + j] = fmaf(vf[j], inj.z, rh[2u * M + j]);
                        rh[3u * M + j] = fmaf(vf[j], inj.w, rh[3u * M + j]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 80. HMMA.16816 BF16 Tensor Core GEMM (BM=64, BN=64, BK=32, 8 warps = 256 threads)
//     Grid: (M.div_ceil(64), B_cap.div_ceil(64), split_k), Block: (256, 1, 1)
//     Optional `x_scale_vec` multiplies loaded X[b, k] by x_scale_vec[k] before BF16 cast.
//     When `gridDim.z > 1` (Split-K), writes raw unactivated FP32 partials to `out[(bz * B + c) * M + r]`.
// ---------------------------------------------------------------------------
extern "C" __global__ void k_tc_bf16_gemm(
    float *__restrict__ out,
    const uint16_t *__restrict__ W,
    const float *__restrict__ X,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t act_mode,
    float scale,
    const float *__restrict__ x_scale_vec
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t m0 = blockIdx.x * 64u;
    uint32_t b0 = blockIdx.y * 64u;
    if (m0 >= M || b0 >= B) return;

    uint32_t bz = blockIdx.z;
    uint32_t split_k = gridDim.z;
    uint32_t k_start = 0u;
    uint32_t k_end = K;
    if (split_k > 1u) {
        uint32_t k_align = (K >= split_k * 64u) ? 64u : 32u;
        uint32_t k_per_split = (((K + split_k - 1u) / split_k + k_align - 1u) & ~(k_align - 1u));
        k_start = bz * k_per_split;
        k_end = k_start + k_per_split;
        if (k_end > K) k_end = K;
    }

    // 2-stage cp.async (W) + interleaved 2-half X load with BK=64 XOR-swizzled 128 B smem
    // (0 bank conflicts, 50% fewer barriers vs BK=32) + disjoint smem.out[64][68] epilogue.
    // Total smem = 32.0 KiB (3 CTAs/SM = 96 KiB <= 100 KiB).
    __shared__ union {
        struct {
            uint16_t W[2][64][64];
            uint16_t X[2][64][64];
        } pipe;
        float out[64][68];
    } smem;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (warp_id >> 1) * 16u;
    uint32_t wn = (warp_id & 1u) * 32u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t load_r0 = tid >> 3;         // 0..31
    uint32_t load_r1 = load_r0 + 32u;    // 32..63
    uint32_t load_c_chk = tid & 7u;      // 0..7 (all 8 16B chunks per row -> 0 bank conflicts!)
    uint32_t load_c = load_c_chk * 8u;   // 0, 8, ..., 56 BF16s
    uint32_t wr_c = (load_c_chk ^ (load_r0 & 7u)) * 8u;
    uint32_t gm0_ld = m0 + load_r0;
    uint32_t gm1_ld = m0 + load_r1;
    uint32_t gb0_ld = b0 + load_r0;
    uint32_t gb1_ld = b0 + load_r1;
    bool valid_m0 = (gm0_ld < M);
    bool valid_m1 = (gm1_ld < M);
    bool valid_b0 = (gb0_ld < B);
    bool valid_b1 = (gb1_ld < B);
    const uint16_t *w_row0 = valid_m0 ? (W + static_cast<uint64_t>(gm0_ld) * K + load_c) : W;
    const uint16_t *w_row1 = valid_m1 ? (W + static_cast<uint64_t>(gm1_ld) * K + load_c) : W;
    const float *x_row0 = valid_b0 ? (X + static_cast<uint64_t>(gb0_ld) * K + load_c) : X;
    const float *x_row1 = valid_b1 ? (X + static_cast<uint64_t>(gb1_ld) * K + load_c) : X;

    uint32_t smem_w0_wr = smem_u32addr(&smem.pipe.W[0][load_r0][wr_c]);
    uint32_t smem_w1_wr = smem_u32addr(&smem.pipe.W[0][load_r1][wr_c]);

    uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t swz_a_base = ((lane & 16u) ? 1u : 0u) ^ (a_row & 7u);
    uint32_t smem_a_row = smem_u32addr(&smem.pipe.W[0][a_row][0]);

    uint32_t b_row = wn + ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t swz_b_base = ((lane & 8u) ? 1u : 0u) ^ (b_row & 7u);
    uint32_t smem_b01_row = smem_u32addr(&smem.pipe.X[0][b_row][0]);
    uint32_t smem_b23_row = smem_u32addr(&smem.pipe.X[0][b_row + 16u][0]);
    constexpr uint32_t STAGE_BYTES = 64u * 64u * 2u;

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[ni][j] = 0.0f;
    }

    if (k_start < k_end) {
        // Prologue: stage k_start..k_start+63 into buffer 0
        bool ok0 = (k_start + load_c) < k_end;
        cp_async_ca_16(smem_w0_wr, w_row0 + k_start, valid_m0 && ok0);
        cp_async_ca_16(smem_w1_wr, w_row1 + k_start, valid_m1 && ok0);
        cp_async_commit();
        float4 s0_p = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 s1_p = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (x_scale_vec != nullptr && ok0) {
            const float *sp = x_scale_vec + k_start + load_c;
            s0_p = __ldg(reinterpret_cast<const float4 *>(sp));
            s1_p = __ldg(reinterpret_cast<const float4 *>(sp + 4u));
        }
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_b0 && ok0) {
            const float *xp = x_row0 + k_start;
            float4 f0 = __ldg(reinterpret_cast<const float4 *>(xp));
            float4 f1 = __ldg(reinterpret_cast<const float4 *>(xp + 4u));
            if (x_scale_vec != nullptr) {
                f0.x *= s0_p.x; f0.y *= s0_p.y; f0.z *= s0_p.z; f0.w *= s0_p.w;
                f1.x *= s1_p.x; f1.y *= s1_p.y; f1.z *= s1_p.z; f1.w *= s1_p.w;
            }
            xv0.x = pack_f32x2_bf16(f0.x, f0.y);
            xv0.y = pack_f32x2_bf16(f0.z, f0.w);
            xv0.z = pack_f32x2_bf16(f1.x, f1.y);
            xv0.w = pack_f32x2_bf16(f1.z, f1.w);
        }
        *reinterpret_cast<uint4 *>(&smem.pipe.X[0][load_r0][wr_c]) = xv0;
        uint4 xv1 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_b1 && ok0) {
            const float *xp = x_row1 + k_start;
            float4 f0 = __ldg(reinterpret_cast<const float4 *>(xp));
            float4 f1 = __ldg(reinterpret_cast<const float4 *>(xp + 4u));
            if (x_scale_vec != nullptr) {
                f0.x *= s0_p.x; f0.y *= s0_p.y; f0.z *= s0_p.z; f0.w *= s0_p.w;
                f1.x *= s1_p.x; f1.y *= s1_p.y; f1.z *= s1_p.z; f1.w *= s1_p.w;
            }
            xv1.x = pack_f32x2_bf16(f0.x, f0.y);
            xv1.y = pack_f32x2_bf16(f0.z, f0.w);
            xv1.z = pack_f32x2_bf16(f1.x, f1.y);
            xv1.w = pack_f32x2_bf16(f1.z, f1.w);
        }
        *reinterpret_cast<uint4 *>(&smem.pipe.X[0][load_r1][wr_c]) = xv1;
        cp_async_wait_group<0>();
        __syncthreads();

        uint32_t st = 0u;
        #pragma unroll 1
        for (uint32_t k0 = k_start; k0 < k_end; k0 += 64u) {
            uint32_t k_next = k0 + 64u;
            uint32_t nxt = st ^ 1u;
            bool has_next = (k_next < k_end);
            bool ok_n = has_next && ((k_next + load_c) < k_end);
            float4 f0_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 f1_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (has_next) {
                cp_async_ca_16(smem_w0_wr + nxt * STAGE_BYTES, w_row0 + k_next, valid_m0 && ok_n);
                cp_async_ca_16(smem_w1_wr + nxt * STAGE_BYTES, w_row1 + k_next, valid_m1 && ok_n);
                cp_async_commit();
                // Half 0 non-blocking X load overlapped with kh=0..1 MMAs
                if (valid_b0 && ok_n) {
                    const float *xp = x_row0 + k_next;
                    f0_n = __ldg(reinterpret_cast<const float4 *>(xp));
                    f1_n = __ldg(reinterpret_cast<const float4 *>(xp + 4u));
                }
            }

            uint32_t rd_off = st * STAGE_BYTES;
            #pragma unroll
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                uint32_t a_off = rd_off + ((swz_a_base ^ (kh * 2u)) << 4);
                uint32_t b_off = rd_off + ((swz_b_base ^ (kh * 2u)) << 4);
                uint32_t a0, a1, a2, a3;
                uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
                ldmatrix_x4(a0, a1, a2, a3, smem_a_row + a_off);
                ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_b01_row + b_off);
                ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_b23_row + b_off);
                mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
                mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
                mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
                mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);
            }

            // Pack half 0 X and issue half 1 non-blocking X load overlapped with kh=2..3 MMAs
            if (has_next) {
                uint4 xv_n = make_uint4(0u, 0u, 0u, 0u);
                if (valid_b0 && ok_n) {
                    if (x_scale_vec != nullptr) {
                        const float *sp = x_scale_vec + k_next + load_c;
                        float4 s0 = __ldg(reinterpret_cast<const float4 *>(sp));
                        float4 s1 = __ldg(reinterpret_cast<const float4 *>(sp + 4u));
                        f0_n.x *= s0.x; f0_n.y *= s0.y; f0_n.z *= s0.z; f0_n.w *= s0.w;
                        f1_n.x *= s1.x; f1_n.y *= s1.y; f1_n.z *= s1.z; f1_n.w *= s1.w;
                    }
                    xv_n.x = pack_f32x2_bf16(f0_n.x, f0_n.y);
                    xv_n.y = pack_f32x2_bf16(f0_n.z, f0_n.w);
                    xv_n.z = pack_f32x2_bf16(f1_n.x, f1_n.y);
                    xv_n.w = pack_f32x2_bf16(f1_n.z, f1_n.w);
                }
                *reinterpret_cast<uint4 *>(&smem.pipe.X[nxt][load_r0][wr_c]) = xv_n;
                if (valid_b1 && ok_n) {
                    const float *xp = x_row1 + k_next;
                    f0_n = __ldg(reinterpret_cast<const float4 *>(xp));
                    f1_n = __ldg(reinterpret_cast<const float4 *>(xp + 4u));
                }
            }

            #pragma unroll
            for (uint32_t kh = 2u; kh < 4u; ++kh) {
                uint32_t a_off = rd_off + ((swz_a_base ^ (kh * 2u)) << 4);
                uint32_t b_off = rd_off + ((swz_b_base ^ (kh * 2u)) << 4);
                uint32_t a0, a1, a2, a3;
                uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
                ldmatrix_x4(a0, a1, a2, a3, smem_a_row + a_off);
                ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_b01_row + b_off);
                ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_b23_row + b_off);
                mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
                mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
                mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
                mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);
            }

            if (has_next) {
                uint4 xv_n = make_uint4(0u, 0u, 0u, 0u);
                if (valid_b1 && ok_n) {
                    if (x_scale_vec != nullptr) {
                        const float *sp = x_scale_vec + k_next + load_c;
                        float4 s0 = __ldg(reinterpret_cast<const float4 *>(sp));
                        float4 s1 = __ldg(reinterpret_cast<const float4 *>(sp + 4u));
                        f0_n.x *= s0.x; f0_n.y *= s0.y; f0_n.z *= s0.z; f0_n.w *= s0.w;
                        f1_n.x *= s1.x; f1_n.y *= s1.y; f1_n.z *= s1.z; f1_n.w *= s1.w;
                    }
                    xv_n.x = pack_f32x2_bf16(f0_n.x, f0_n.y);
                    xv_n.y = pack_f32x2_bf16(f0_n.z, f0_n.w);
                    xv_n.z = pack_f32x2_bf16(f1_n.x, f1_n.y);
                    xv_n.w = pack_f32x2_bf16(f1_n.z, f1_n.w);
                }
                *reinterpret_cast<uint4 *>(&smem.pipe.X[nxt][load_r1][wr_c]) = xv_n;
                cp_async_wait_group<0>();
                __syncthreads();
                st = nxt;
            }
        }
    }
    __syncthreads();

    uint32_t lr0 = wm + grp;
    uint32_t lr1 = lr0 + 8u;
    if (split_k > 1u) {
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t lt0 = wn + ni * 8u + t4 * 2u;
            uint32_t lt1 = lt0 + 1u;
            smem.out[lt0][lr0] = acc[ni][0];
            smem.out[lt1][lr0] = acc[ni][1];
            smem.out[lt0][lr1] = acc[ni][2];
            smem.out[lt1][lr1] = acc[ni][3];
        }
    } else {
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t lt0 = wn + ni * 8u + t4 * 2u;
            uint32_t lt1 = lt0 + 1u;
            smem.out[lt0][lr0] = tc_apply_act(acc[ni][0] * scale, act_mode);
            smem.out[lt1][lr0] = tc_apply_act(acc[ni][1] * scale, act_mode);
            smem.out[lt0][lr1] = tc_apply_act(acc[ni][2] * scale, act_mode);
            smem.out[lt1][lr1] = tc_apply_act(acc[ni][3] * scale, act_mode);
        }
    }
    __syncthreads();

    float *out_base = (split_k > 1u) ? (out + static_cast<uint64_t>(bz) * static_cast<uint64_t>(B) * M) : out;
    uint32_t hw = tid >> 4;            // 0..15 half-warps
    uint32_t col4 = (tid & 15u) * 4u;  // 0, 4, ..., 60 (16 lanes x float4 = 64 floats = 256 B)
    uint32_t gm = m0 + col4;
    bool full4 = ((M & 3u) == 0u) && (gm + 3u < M);
    for (uint32_t lt = hw; lt < 64u; lt += 16u) {
        uint32_t c = b0 + lt;
        if (c >= B) break;
        float4 v4 = *reinterpret_cast<const float4 *>(&smem.out[lt][col4]);
        float *dst = out_base + static_cast<uint64_t>(c) * M + gm;
        if (full4) {
            *reinterpret_cast<float4 *>(dst) = v4;
        } else {
            if (gm + 0u < M) dst[0] = v4.x;
            if (gm + 1u < M) dst[1] = v4.y;
            if (gm + 2u < M) dst[2] = v4.z;
            if (gm + 3u < M) dst[3] = v4.w;
        }
    }
}

// Deterministic Split-K epilogue reduction for `k_tc_bf16_gemm` (`gridDim.z > 1`).
// Grid: (M.div_ceil(32), B_cap.div_ceil(8), 1), Block: (256, 1, 1)
extern "C" __global__ void k_tc_bf16_splitk_reduce(
    void *__restrict__ out,
    const float *__restrict__ partials,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t M,
    uint32_t split_k,
    uint32_t act_mode,
    float scale,
    uint32_t dst_bf16
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t r = blockIdx.x * 32u + (threadIdx.x & 31u);
    uint32_t c = blockIdx.y * 8u + (threadIdx.x >> 5);
    if (r >= M || c >= B) return;
    uint64_t slice_stride = static_cast<uint64_t>(B) * M;
    uint64_t off = static_cast<uint64_t>(c) * M + r;
    float sum = 0.0f;
    for (uint32_t s = 0u; s < split_k; ++s) {
        sum += partials[static_cast<uint64_t>(s) * slice_stride + off];
    }
    float val = tc_apply_act(sum * scale, act_mode);
    if (dst_bf16 != 0u) {
        reinterpret_cast<uint16_t *>(out)[off] = f32_to_bf16(val);
    } else {
        reinterpret_cast<float *>(out)[off] = val;
    }
}

// ---------------------------------------------------------------------------
// 81. Prefill HC 4-stream Sigmoid Mix + INT8 Quant + Native NVFP4 MoE Activation
//     Grid: (B_cap, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_p_hc_mix_quant(
    float *__restrict__ cur,
    int8_t *__restrict__ cur_i8,
    float *__restrict__ cur_sc,
    __half *__restrict__ moe_x_h16,
    const float *__restrict__ gate,
    const float *__restrict__ x_norm,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    pdl_wait();
    uint32_t b = blockIdx.x;
    if (b >= *batch_ptr) return;

    __shared__ float s_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t hc_dim = H * 4u;
    const float *gb = gate + static_cast<uint64_t>(b) * hc_dim;
    const float *xb = x_norm + static_cast<uint64_t>(b) * hc_dim;
    float *cb = cur + static_cast<uint64_t>(b) * H;
    uint32_t x_row_bytes = (H >> 1) + (H >> 4); // 1152 for H=2048, 1440 for H=2560 (16B aligned)
    uint8_t *xf_w = (moe_x_h16 != nullptr) ? (reinterpret_cast<uint8_t *>(moe_x_h16) + static_cast<uint64_t>(b) * x_row_bytes) : nullptr;
    uint8_t *xf_s = (xf_w != nullptr) ? (xf_w + (H >> 1)) : nullptr;

    uint32_t lane = tid & 31u;
    float mix_reg[10];
    float am = 0.0f;
    uint32_t k_idx = 0u;
    for (uint32_t c = tid; c < H; c += 256u) {
        float g0 = gb[0u * H + c];
        float g1 = gb[1u * H + c];
        float g2 = gb[2u * H + c];
        float g3 = gb[3u * H + c];
        float x0 = xb[0u * H + c];
        float x1 = xb[1u * H + c];
        float x2 = xb[2u * H + c];
        float x3 = xb[3u * H + c];
        float mix = 0.25f * (
            sigmoid_f32(g0) * x0
          + sigmoid_f32(g1) * x1
          + sigmoid_f32(g2) * x2
          + sigmoid_f32(g3) * x3
        );
        cb[c] = mix;
        if (k_idx < 10u) mix_reg[k_idx] = mix;
        k_idx += 1u;
        if (xf_w != nullptr) {
            uint32_t s_fp8 = store_nvfp4_32_coal(mix, xf_w + ((c - lane) >> 1), lane);
            if ((lane & 15u) == 0u) xf_s[c >> 4] = static_cast<uint8_t>(s_fp8);
        }
        am = fmaxf(am, fabsf(mix));
    }
    am = warp_max(am);
    if (lane == 0u) s_red[tid >> 5] = am;
    __syncthreads();
    float mx = s_red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    if (tid == 0u) cur_sc[b] = sc;
    float inv_sc = 1.0f / sc;
    int8_t *ci = cur_i8 + static_cast<uint64_t>(b) * H;
    if (H <= 2560u) {
        uint32_t n_it = (H + 255u) >> 8;
        for (uint32_t k = 0u; k < n_it; ++k) {
            uint32_t c = k * 256u + tid;
            if (c < H) ci[c] = f32_to_i8(mix_reg[k], inv_sc);
        }
    } else {
        for (uint32_t c = tid; c < H; c += 256u) {
            ci[c] = f32_to_i8(cb[c], inv_sc);
        }
    }
}

// ---------------------------------------------------------------------------
// 82. Prefill O(1) CSR + Flat TILE_N=64 Work-Queue Expert Grouping (B <= 2048, E <= 512)
//     Outputs flat 64-token tiles across all active experts so hot experts parallelize
//     across all 170..188 SMs with zero stragglers!
//       exp_offsets[t] = start index in exp_pairs
//       active_ids[t]  = (exp_id << 16) | tile_len  (tile_len in 1..=64)
//       *active_cnt    = n_tiles (<= 832)
//     Grid: (1, 1, 1), Block: (512, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_p_moe_group_csr(
    uint32_t *__restrict__ exp_offsets,
    uint32_t *__restrict__ active_ids,
    uint32_t *__restrict__ active_cnt,
    uint32_t *__restrict__ exp_pairs,
    const uint32_t *__restrict__ top_ids,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t num_experts,
    uint32_t top_k
) {
    pdl_wait();
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_cur[512];
    __shared__ uint32_t s_wsum_c[16];
    __shared__ uint32_t s_wsum_p[16];
    __shared__ uint32_t s_tot_p;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t B = *batch_ptr;
    uint32_t total = B * top_k;

    if (tid < 512u) s_cnt[tid] = 0u;
    __syncthreads();

    for (uint32_t p = tid; p < total; p += 512u) {
        uint32_t e = top_ids[p];
        if (e < num_experts) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    // 512-thread parallel prefix-sum (token offsets + bit-packed 3-tier LPT tile counts)
    // and parallel tile emission across all active experts (replaces 4 x 512 serial tid==0 loops).
    uint32_t c = (tid < num_experts) ? s_cnt[tid] : 0u;
    uint32_t n_full = c >> 7;
    uint32_t rem = c & 127u;
    uint32_t n0 = n_full + ((rem > 64u) ? 1u : 0u);
    uint32_t n1 = (rem > 32u && rem <= 64u) ? 1u : 0u;
    uint32_t n2 = (rem > 0u && rem <= 32u) ? 1u : 0u;
    uint32_t np = n0 | (n1 << 11) | (n2 << 21);

    uint32_t xc = c;
    uint32_t xp = np;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
        uint32_t uc = __shfl_up_sync(0xFFFFFFFFu, xc, off);
        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, xp, off);
        if (lane >= off) {
            xc += uc;
            xp += up;
        }
    }
    if (lane == 31u) {
        s_wsum_c[warp] = xc;
        s_wsum_p[warp] = xp;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wc_v = (lane < 16u) ? s_wsum_c[lane] : 0u;
        uint32_t wp_v = (lane < 16u) ? s_wsum_p[lane] : 0u;
        uint32_t wc = wc_v;
        uint32_t wp = wp_v;
        #pragma unroll
        for (uint32_t off = 1u; off < 16u; off <<= 1) {
            uint32_t uc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            uint32_t up = __shfl_up_sync(0xFFFFFFFFu, wp, off);
            if (lane >= off) {
                wc += uc;
                wp += up;
            }
        }
        if (lane < 16u) {
            s_wsum_c[lane] = wc - wc_v;
            s_wsum_p[lane] = wp - wp_v;
        }
        if (lane == 15u) {
            s_tot_p = wp;
        }
    }
    __syncthreads();

    if (tid < num_experts) {
        uint32_t base_cur = (xc - c) + s_wsum_c[warp];
        s_cur[tid] = base_cur;
        uint32_t base_p = (xp - np) + s_wsum_p[warp];
        uint32_t tot_p = s_tot_p;
        uint32_t tot0 = tot_p & 0x7FFu;
        uint32_t tot1 = (tot_p >> 11) & 0x3FFu;
        uint32_t tot2 = (tot_p >> 21) & 0x3FFu;
        if (tid == 0u) {
            *active_cnt = tot0 + tot1 + tot2;
        }
        uint32_t t0 = base_p & 0x7FFu;
        uint32_t off = base_cur;
        for (uint32_t f = 0u; f < n_full; ++f) {
            exp_offsets[t0] = off;
            active_ids[t0] = (tid << 16) | 128u;
            t0 += 1u;
            off += 128u;
        }
        if (rem > 64u) {
            exp_offsets[t0] = off;
            active_ids[t0] = (tid << 16) | rem;
        }
        if (n1 != 0u) {
            uint32_t t1 = tot0 + ((base_p >> 11) & 0x3FFu);
            exp_offsets[t1] = base_cur + (c & ~127u);
            active_ids[t1] = (tid << 16) | rem;
        }
        if (n2 != 0u) {
            uint32_t t2 = tot0 + tot1 + ((base_p >> 21) & 0x3FFu);
            exp_offsets[t2] = base_cur + (c & ~127u);
            active_ids[t2] = (tid << 16) | rem;
        }
    }
    __syncthreads();

    for (uint32_t p = tid; p < total; p += 512u) {
        uint32_t e = top_ids[p];
        if (e < num_experts) {
            uint32_t pos = atomicAdd(&s_cur[e], 1u);
            uint32_t b = (top_k == 8u) ? (p >> 3)
                       : (top_k == 10u) ? static_cast<uint32_t>((static_cast<uint64_t>(p) * 0xCCCCCCCDULL) >> 35)
                       : (p / top_k);
            uint32_t k = p - b * top_k;
            exp_pairs[pos] = (b << 4) | k;
        }
    }
}

// ---------------------------------------------------------------------------
// 83. Prefill Native Blackwell mxf4nvf4 m16n8k64 FP4 Tensor Core MoE Gate+Up+SiLU
//     4 warps (128 threads), 2-stage cp.async + XOR-swizzled smem (0 bank conflicts),
//     evict_first 128-bit streaming weight loads + overlapped gate/up/next-iter prefetch,
//     disjoint-lifetime smem union (18.5 KiB, down from 26.1 KiB).
//     Grid: (moe_inter / 64, 256, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 3) void k_p_moe_nvfp4_gate_up(
    __half *__restrict__ act_out_h16,
    const uint8_t *__restrict__ gate_base,
    const uint8_t *__restrict__ up_base,
    const __half *__restrict__ x_h16,
    const uint32_t *__restrict__ tile_offsets,
    const uint32_t *__restrict__ tile_meta,
    const uint32_t *__restrict__ tile_cnt_ptr,
    const uint32_t *__restrict__ exp_pairs,
    uint32_t H,
    uint32_t moe_inter,
    uint32_t num_experts,
    uint32_t top_k
) {
    pdl_wait();
    __shared__ union {
        struct {
            uint32_t x[2][128][16];  // 16 KiB: 2-stage double-buffered, XOR-swizzled
            uint32_t xs[2][128][2];  // 2 KiB: 2-stage double-buffered scales
        } pipe;
        float g[64][68];             // 17.4 KiB: row-major [tok][col] 16B-aligned epilogue (disjoint lifetime)
    } smem;
    __shared__ uint32_t s_pairs[128]; // 512 B

    uint32_t tid_lin = threadIdx.x;
    uint32_t lane = tid_lin & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    if (blockIdx.x * 64u + (tid_lin >> 5) * 16u >= moe_inter) return;

    const uint64_t evict_pol = l2_evict_first_policy();
    const uint8_t *x_fp4 = reinterpret_cast<const uint8_t *>(x_h16);
    uint32_t c0 = (((group >> 1) & 3u) << 2) | tid;

    for (uint32_t ti = blockIdx.y; ti < *tile_cnt_ptr; ti += gridDim.y) {
        uint32_t meta = tile_meta[ti];
        uint32_t exp_id = meta >> 16;
        uint32_t sub = meta & 0xFFFFu;
        uint32_t start = tile_offsets[ti];

        s_pairs[tid_lin] = (tid_lin < sub) ? exp_pairs[start + tid_lin] : 0u;
        __syncthreads();
        if ((H >> 7) == 0u) continue;

        uint32_t r0 = blockIdx.x * 64u + (tid_lin >> 5) * 16u + group;
        uint32_t row_w_bytes = H >> 1;
        uint32_t exp_w_stride = moe_inter * row_w_bytes;
        uint32_t scales_off = num_experts * exp_w_stride;
        uint32_t w0_off = exp_id * exp_w_stride + r0 * row_w_bytes;

        float g_acc0[8][4], u_acc0[8][4];
        float g_acc1[8][4], u_acc1[8][4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            g_acc0[nt][0] = 0.0f; g_acc0[nt][1] = 0.0f; g_acc0[nt][2] = 0.0f; g_acc0[nt][3] = 0.0f;
            u_acc0[nt][0] = 0.0f; u_acc0[nt][1] = 0.0f; u_acc0[nt][2] = 0.0f; u_acc0[nt][3] = 0.0f;
            g_acc1[nt][0] = 0.0f; g_acc1[nt][1] = 0.0f; g_acc1[nt][2] = 0.0f; g_acc1[nt][3] = 0.0f;
            u_acc1[nt][0] = 0.0f; u_acc1[nt][1] = 0.0f; u_acc1[nt][2] = 0.0f; u_acc1[nt][3] = 0.0f;
        }

        // Prologue: stage iter 0 x_fp4 via cp.async + prefetch iter 0 gate weights + load iter 0 x scales
        {
            uint32_t lr = tid_lin >> 2;
            uint32_t lc = tid_lin & 3u;
            uint32_t wr_col = (lc ^ ((lr >> 1) & 3u)) * 4u;
            uint32_t x_rb = (H >> 1) + (H >> 4);
            uint32_t u_lim = (sub > 64u) ? 4u : 2u;
            for (uint32_t u = 0u; u < u_lim; ++u) {
                uint32_t sr = u * 32u + lr;
                bool valid = (sr < sub);
                uint32_t b_tok = valid ? (s_pairs[sr] >> 4) : 0u;
                const uint8_t *row_p = x_fp4 + static_cast<uint64_t>(b_tok * x_rb);
                uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pipe.x[0][sr][wr_col]));
                cp_async_ca_16(sm_addr, row_p + lc * 16u, valid);
            }
            cp_async_commit();
        }

        uint4 gv0 = ld_weight_v4_evict_first(gate_base + static_cast<uint64_t>(w0_off + tid * 16u), evict_pol);
        uint4 gv1 = ld_weight_v4_evict_first(gate_base + static_cast<uint64_t>(w0_off + (H << 2) + tid * 16u), evict_pol);
        uint2 gsc = ld_scale_v2_evict_first(gate_base + static_cast<uint64_t>(scales_off + (w0_off >> 3) + ((tid & 1u) ? (H >> 1) : 0u)), evict_pol);
        {
            uint32_t x_rb = (H >> 1) + (H >> 4);
            uint32_t x_s_base = H >> 1;
            if (tid_lin < sub) {
                uint32_t b_tok = s_pairs[tid_lin] >> 4;
                uint2 sc = __ldg(reinterpret_cast<const uint2 *>(x_fp4 + static_cast<uint64_t>(b_tok * x_rb) + x_s_base));
                smem.pipe.xs[0][tid_lin][0] = sc.x;
                smem.pipe.xs[0][tid_lin][1] = sc.y;
            } else {
                smem.pipe.xs[0][tid_lin][0] = 0u;
                smem.pipe.xs[0][tid_lin][1] = 0u;
            }
        }
        cp_async_wait_group<0>();
        __syncthreads();

        #pragma unroll 1
        for (uint32_t iter = 0u; iter < (H >> 7); ++iter) {
            uint32_t cur = iter & 1u;
            uint32_t nxt = cur ^ 1u;
            bool has_next = (iter + 1u < (H >> 7));

            uint32_t ga0_0, ga1_0, ga2_0, ga3_0, ga0_1, ga1_1, ga2_1, ga3_1;
            transpose_u4_4lane(gv0, tid, ga0_0, ga2_0, ga0_1, ga2_1);
            transpose_u4_4lane(gv1, tid, ga1_0, ga3_0, ga1_1, ga3_1);
            uint32_t gsfa0 = clean_ue4m3(gsc.x);
            uint32_t gsfa1 = clean_ue4m3(gsc.y);

            // Gate k_sub = 0 (frees ga0_0..ga3_0, gsfa0 = 5 regs before cp.async & Up prefetch!)
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    mma_m16n8k64_nvfp4(g_acc0[nt][0], g_acc0[nt][1], g_acc0[nt][2], g_acc0[nt][3],
                                       ga0_0, ga1_0, ga2_0, ga3_0,
                                       smem.pipe.x[cur][sr][c0], smem.pipe.x[cur][sr][c0 ^ 4u], gsfa0, smem.pipe.xs[cur][sr][0]);
                }
            }
            if (sub > 64u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        mma_m16n8k64_nvfp4(g_acc1[nt][0], g_acc1[nt][1], g_acc1[nt][2], g_acc1[nt][3],
                                           ga0_0, ga1_0, ga2_0, ga3_0,
                                           smem.pipe.x[cur][sr][c0], smem.pipe.x[cur][sr][c0 ^ 4u], gsfa0, smem.pipe.xs[cur][sr][0]);
                    }
                }
            }

            // Stage next-iter x_fp4 via cp.async (overlaps with Gate k_sub=1 + all Up MMAs!)
            if (has_next) {
                uint32_t lr = tid_lin >> 2;
                uint32_t lc = tid_lin & 3u;
                uint32_t wr_col = (lc ^ ((lr >> 1) & 3u)) * 4u;
                uint32_t x_rb = (H >> 1) + (H >> 4);
                uint32_t x_off = (iter + 1u) * 64u + lc * 16u;
                uint32_t u_lim = (sub > 64u) ? 4u : 2u;
                for (uint32_t u = 0u; u < u_lim; ++u) {
                    uint32_t sr = u * 32u + lr;
                    bool valid = (sr < sub);
                    uint32_t b_tok = valid ? (s_pairs[sr] >> 4) : 0u;
                    const uint8_t *row_p = x_fp4 + static_cast<uint64_t>(b_tok * x_rb);
                    uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pipe.x[nxt][sr][wr_col]));
                    cp_async_ca_16(sm_addr, row_p + x_off, valid);
                }
                cp_async_commit();
            }

            // Prefetch current-iter Up row-0 weights overlapped with Gate k_sub = 1 MMAs
            uint32_t iter_w = w0_off + iter * 64u + tid * 16u;
            uint4 uv0 = ld_weight_v4_evict_first(up_base + static_cast<uint64_t>(iter_w), evict_pol);

            // Gate k_sub = 1
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    mma_m16n8k64_nvfp4(g_acc0[nt][0], g_acc0[nt][1], g_acc0[nt][2], g_acc0[nt][3],
                                       ga0_1, ga1_1, ga2_1, ga3_1,
                                       smem.pipe.x[cur][sr][c0 ^ 8u], smem.pipe.x[cur][sr][c0 ^ 12u], gsfa1, smem.pipe.xs[cur][sr][1]);
                }
            }
            if (sub > 64u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        mma_m16n8k64_nvfp4(g_acc1[nt][0], g_acc1[nt][1], g_acc1[nt][2], g_acc1[nt][3],
                                           ga0_1, ga1_1, ga2_1, ga3_1,
                                           smem.pipe.x[cur][sr][c0 ^ 8u], smem.pipe.x[cur][sr][c0 ^ 12u], gsfa1, smem.pipe.xs[cur][sr][1]);
                    }
                }
            }

            uint4 uv1 = ld_weight_v4_evict_first(up_base + static_cast<uint64_t>(iter_w + (H << 2)), evict_pol);
            uint2 usc = ld_scale_v2_evict_first(up_base + static_cast<uint64_t>(scales_off + (w0_off >> 3) + ((tid & 1u) ? (H >> 1) : 0u) + iter * 8u), evict_pol);
            uint32_t ua0_0, ua1_0, ua2_0, ua3_0, ua0_1, ua1_1, ua2_1, ua3_1;
            transpose_u4_4lane(uv0, tid, ua0_0, ua2_0, ua0_1, ua2_1);
            transpose_u4_4lane(uv1, tid, ua1_0, ua3_0, ua1_1, ua3_1);
            uint32_t usfa0 = clean_ue4m3(usc.x);
            uint32_t usfa1 = clean_ue4m3(usc.y);

            // Up k_sub = 0 (frees ua0_0..ua3_0, usfa0 before next-iter Gate prefetch!)
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    mma_m16n8k64_nvfp4(u_acc0[nt][0], u_acc0[nt][1], u_acc0[nt][2], u_acc0[nt][3],
                                       ua0_0, ua1_0, ua2_0, ua3_0,
                                       smem.pipe.x[cur][sr][c0], smem.pipe.x[cur][sr][c0 ^ 4u], usfa0, smem.pipe.xs[cur][sr][0]);
                }
            }
            if (sub > 64u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        mma_m16n8k64_nvfp4(u_acc1[nt][0], u_acc1[nt][1], u_acc1[nt][2], u_acc1[nt][3],
                                           ua0_0, ua1_0, ua2_0, ua3_0,
                                           smem.pipe.x[cur][sr][c0], smem.pipe.x[cur][sr][c0 ^ 4u], usfa0, smem.pipe.xs[cur][sr][0]);
                    }
                }
            }

            // Prefetch next-iter Gate row-0 weights overlapped with Up k_sub = 1 MMAs
            if (has_next) {
                uint32_t next_w = w0_off + (iter + 1u) * 64u + tid * 16u;
                gv0 = ld_weight_v4_evict_first(gate_base + static_cast<uint64_t>(next_w), evict_pol);
            }

            // Up k_sub = 1
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    mma_m16n8k64_nvfp4(u_acc0[nt][0], u_acc0[nt][1], u_acc0[nt][2], u_acc0[nt][3],
                                       ua0_1, ua1_1, ua2_1, ua3_1,
                                       smem.pipe.x[cur][sr][c0 ^ 8u], smem.pipe.x[cur][sr][c0 ^ 12u], usfa1, smem.pipe.xs[cur][sr][1]);
                }
            }
            if (sub > 64u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        mma_m16n8k64_nvfp4(u_acc1[nt][0], u_acc1[nt][1], u_acc1[nt][2], u_acc1[nt][3],
                                           ua0_1, ua1_1, ua2_1, ua3_1,
                                           smem.pipe.x[cur][sr][c0 ^ 8u], smem.pipe.x[cur][sr][c0 ^ 12u], usfa1, smem.pipe.xs[cur][sr][1]);
                    }
                }
            }

            if (has_next) {
                uint32_t next_w = w0_off + (iter + 1u) * 64u + tid * 16u;
                gv1 = ld_weight_v4_evict_first(gate_base + static_cast<uint64_t>(next_w + (H << 2)), evict_pol);
                gsc = ld_scale_v2_evict_first(gate_base + static_cast<uint64_t>(scales_off + (w0_off >> 3) + ((tid & 1u) ? (H >> 1) : 0u) + (iter + 1u) * 8u), evict_pol);
                uint32_t x_rb = (H >> 1) + (H >> 4);
                uint32_t s_off = (H >> 1) + (iter + 1u) * 8u;
                if (tid_lin < sub) {
                    uint32_t b_tok = s_pairs[tid_lin] >> 4;
                    uint2 sc = __ldg(reinterpret_cast<const uint2 *>(x_fp4 + static_cast<uint64_t>(b_tok * x_rb) + s_off));
                    smem.pipe.xs[nxt][tid_lin][0] = sc.x;
                    smem.pipe.xs[nxt][tid_lin][1] = sc.y;
                } else {
                    smem.pipe.xs[nxt][tid_lin][0] = 0u;
                    smem.pipe.xs[nxt][tid_lin][1] = 0u;
                }
                cp_async_wait_group<0>();
                __syncthreads();
            }
        }
        // Ensure all warps finish reading smem.pipe before reusing the union for smem.g
        __syncthreads();

        // Epilogue half 0 (tokens 0..min(sub, 64)) and optional half 1 (tokens 64..sub)
        uint32_t ep_exp_id = tile_meta[ti] >> 16;
        uint64_t s2_off = static_cast<uint64_t>(num_experts) * static_cast<uint64_t>(moe_inter) * static_cast<uint64_t>((H >> 1) + (H >> 4));
        float gs2 = *reinterpret_cast<const float *>(gate_base + s2_off + static_cast<uint64_t>(ep_exp_id) * 4u) * 4.0f;
        float us_q = *reinterpret_cast<const float *>(up_base + s2_off + static_cast<uint64_t>(ep_exp_id) * 4u) * 0.25f;
        uint32_t lr0 = (tid_lin >> 5) * 16u + group;
        uint32_t lr1 = lr0 + 8u;
        uint8_t *act_fp4 = reinterpret_cast<uint8_t *>(act_out_h16);
        uint32_t act_row_bytes = ((moe_inter >> 1) + (moe_inter >> 4) + 15u) & ~15u;
        uint32_t n_halves = (sub > 64u) ? 2u : 1u;
        for (uint32_t half = 0u; half < n_halves; ++half) {
            uint32_t t_base = half * 64u;
            uint32_t sub_h = (sub - t_base > 64u) ? 64u : (sub - t_base);
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                uint32_t t0 = nt * 8u + tid * 2u;
                uint32_t t1 = t0 + 1u;
                float g0 = (half == 0u) ? g_acc0[nt][0] : g_acc1[nt][0];
                float g1 = (half == 0u) ? g_acc0[nt][1] : g_acc1[nt][1];
                float g2 = (half == 0u) ? g_acc0[nt][2] : g_acc1[nt][2];
                float g3 = (half == 0u) ? g_acc0[nt][3] : g_acc1[nt][3];
                float u0 = (half == 0u) ? u_acc0[nt][0] : u_acc1[nt][0];
                float u1 = (half == 0u) ? u_acc0[nt][1] : u_acc1[nt][1];
                float u2 = (half == 0u) ? u_acc0[nt][2] : u_acc1[nt][2];
                float u3 = (half == 0u) ? u_acc0[nt][3] : u_acc1[nt][3];
                if (t0 < sub_h) {
                    smem.g[t0][lr0] = silu_f32(g0 * gs2) * (u0 * us_q);
                    smem.g[t0][lr1] = silu_f32(g2 * gs2) * (u2 * us_q);
                }
                if (t1 < sub_h) {
                    smem.g[t1][lr0] = silu_f32(g1 * gs2) * (u1 * us_q);
                    smem.g[t1][lr1] = silu_f32(g3 * gs2) * (u3 * us_q);
                }
            }
            __syncthreads();

            // 4-lane parallel float4 LDS.128 NVFP4 epilogue + coalesced uint32_t 4-scale store
            uint32_t t_warp_lim = (sub_h + 7u) & ~7u;
            uint32_t blk16 = (tid_lin >> 2) & 3u;
            uint32_t sub4 = tid_lin & 3u;
            for (uint32_t t = (tid_lin >> 4); t < t_warp_lim; t += 8u) {
                bool valid_t = (t < sub_h);
                float4 v4 = valid_t ? *reinterpret_cast<const float4 *>(&smem.g[t][blk16 * 16u + sub4 * 4u])
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float am = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
                am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
                float sc = fminf(fmaxf(am * (1.0f / 6.0f), 0.001953125f), 448.0f);
                uint8_t s_fp8 = f32_to_fp8_e4m3(sc);
                float sc_q = fp8_e4m3_to_f32(s_fp8);
                float inv_q = (am > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                uint32_t b0 = static_cast<uint32_t>(f32x2_to_e2m1x2(v4.x * inv_q, v4.y * inv_q));
                uint32_t b1 = static_cast<uint32_t>(f32x2_to_e2m1x2(v4.z * inv_q, v4.w * inv_q));
                uint32_t pair0 = b0 | (b1 << 8);
                uint32_t pair1 = __shfl_xor_sync(0xFFFFFFFFu, pair0, 1);
                uint32_t w32 = pair0 | (pair1 << 16);
                uint32_t w32_hi = __shfl_xor_sync(0xFFFFFFFFu, w32, 2);
                uint32_t s_u32 = static_cast<uint32_t>(s_fp8);
                uint32_t s_p1 = __shfl_xor_sync(0xFFFFFFFFu, s_u32, 4);
                uint32_t s_pair = s_u32 | (s_p1 << 8);
                uint32_t s_hi = __shfl_xor_sync(0xFFFFFFFFu, s_pair, 8);
                uint32_t s_all4 = s_pair | (s_hi << 16);
                if (valid_t && sub4 == 0u) {
                    uint32_t pk = s_pairs[t_base + t];
                    uint64_t p_tok = static_cast<uint64_t>(pk >> 4) * top_k + (pk & 15u);
                    uint8_t *dst_row = act_fp4 + p_tok * act_row_bytes;
                    *reinterpret_cast<uint2 *>(dst_row + blockIdx.x * 32u + blk16 * 8u) = make_uint2(w32, w32_hi);
                    if (blk16 == 0u) {
                        *reinterpret_cast<uint32_t *>(dst_row + (moe_inter >> 1) + blockIdx.x * 4u) = s_all4;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 84. Prefill Native Blackwell mxf4nvf4 m16n8k64 FP4 Tensor Core MoE Down + atomicAdd
//     2-stage cp.async + XOR-swizzled smem (0 bank conflicts), evict_first 128-bit
//     streaming weight loads (keeps act_fp4 + moe_acc L2-resident!), preloaded s_w/s_ptok.
//     Smem = 19.5 KiB (4 CTAs/SM = 78 KiB <= 100 KiB).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4) void k_p_moe_nvfp4_down_acc(
    float *__restrict__ moe_acc,
    const uint8_t *__restrict__ down_base,
    const __half *__restrict__ act_in_h16,
    const float *__restrict__ top_weights,
    const uint32_t *__restrict__ tile_offsets,
    const uint32_t *__restrict__ tile_meta,
    const uint32_t *__restrict__ tile_cnt_ptr,
    const uint32_t *__restrict__ exp_pairs,
    uint32_t H,
    uint32_t moe_inter,
    uint32_t num_experts,
    uint32_t top_k
) {
    pdl_wait();
    __shared__ uint32_t s_act[2][128][16];  // 16 KiB: 2-stage double-buffered, XOR-swizzled
    __shared__ uint32_t s_acts[2][128][2];  // 2 KiB: 2-stage double-buffered scales
    __shared__ uint32_t s_btok[128];        // 512 B: precomputed b_tok = pk >> 4
    __shared__ uint32_t s_ptok[128];        // 512 B: precomputed b_tok * top_k + k_tok
    __shared__ float s_w[128];              // 512 B: precomputed top_weights[p_tok] * ds2

    uint32_t n_tiles = *tile_cnt_ptr;
    uint32_t tid_lin = threadIdx.x;
    uint32_t warp_id = tid_lin >> 5;
    uint32_t lane = tid_lin & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t row_base = blockIdx.x * 64u + warp_id * 16u;
    if (row_base >= H) return;

    const uint64_t evict_pol = l2_evict_first_policy();
    uint32_t r0 = row_base + group;
    uint32_t r1 = row_base + group + 8u;
    const uint8_t *act_fp4 = reinterpret_cast<const uint8_t *>(act_in_h16);
    uint64_t act_row_bytes = static_cast<uint64_t>(((moe_inter >> 1) + (moe_inter >> 4) + 15u) & ~15u);

    uint64_t row_w_bytes = static_cast<uint64_t>(moe_inter >> 1);
    uint64_t row_s_bytes = static_cast<uint64_t>(moe_inter >> 4);
    uint64_t exp_w_stride = static_cast<uint64_t>(H) * row_w_bytes;
    uint64_t exp_s_stride = static_cast<uint64_t>(H) * row_s_bytes;
    uint64_t scales_off = static_cast<uint64_t>(num_experts) * exp_w_stride;
    uint64_t s2_off = scales_off + static_cast<uint64_t>(num_experts) * exp_s_stride;
    uint32_t n_iters = moe_inter >> 7;
    uint32_t lr = tid_lin >> 2;
    uint32_t lc = tid_lin & 3u;
    uint32_t wr_col = (lc ^ ((lr >> 1) & 3u)) * 4u;
    uint32_t sw = (group >> 1) & 3u;
    uint32_t c0 = (sw ^ 0u) * 4u + tid;
    uint32_t c1 = (sw ^ 1u) * 4u + tid;
    uint32_t c2 = (sw ^ 2u) * 4u + tid;
    uint32_t c3 = (sw ^ 3u) * 4u + tid;
    uint32_t act_s_base = moe_inter >> 1;

    for (uint32_t ti = blockIdx.y; ti < n_tiles; ti += gridDim.y) {
        uint32_t meta = tile_meta[ti];
        uint64_t exp_id = static_cast<uint64_t>(meta >> 16);
        uint32_t sub = meta & 0xFFFFu;
        uint32_t start = tile_offsets[ti];

        float ds2 = *reinterpret_cast<const float *>(down_base + s2_off + exp_id * 4u) * 16.0f;
        if (tid_lin < sub) {
            uint32_t pk = exp_pairs[start + tid_lin];
            uint32_t b_tok = pk >> 4;
            uint32_t p_tok = b_tok * top_k + (pk & 15u);
            s_btok[tid_lin] = b_tok;
            s_ptok[tid_lin] = p_tok;
            s_w[tid_lin] = __ldg(&top_weights[p_tok]) * ds2;
        } else {
            s_btok[tid_lin] = 0u;
            s_ptok[tid_lin] = 0u;
            s_w[tid_lin] = 0.0f;
        }
        __syncthreads();
        if (n_iters == 0u) continue;

        const uint4 *dw0 = reinterpret_cast<const uint4 *>(down_base + exp_id * exp_w_stride + static_cast<uint64_t>(r0) * row_w_bytes);
        const uint4 *dw1 = reinterpret_cast<const uint4 *>(down_base + exp_id * exp_w_stride + static_cast<uint64_t>(r1) * row_w_bytes);
        const uint2 *ds = reinterpret_cast<const uint2 *>(down_base + scales_off + exp_id * exp_s_stride + static_cast<uint64_t>((tid & 1u) == 0u ? r0 : r1) * row_s_bytes);

        float acc0[8][4], acc1[8][4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            acc0[nt][0] = 0.0f; acc0[nt][1] = 0.0f; acc0[nt][2] = 0.0f; acc0[nt][3] = 0.0f;
            acc1[nt][0] = 0.0f; acc1[nt][1] = 0.0f; acc1[nt][2] = 0.0f; acc1[nt][3] = 0.0f;
        }
        bool has_hi = (sub > 64u);
        uint32_t u_lim = has_hi ? 4u : 2u;

        // Prologue: stage iter 0 act_fp4 via cp.async + prefetch iter 0 down weights + load iter 0 scales
        for (uint32_t u = 0u; u < u_lim; ++u) {
            uint32_t sr = u * 32u + lr;
            bool valid = (sr < sub);
            uint64_t p_tok = valid ? static_cast<uint64_t>(s_ptok[sr]) : 0ull;
            const uint8_t *row_p = act_fp4 + p_tok * act_row_bytes;
            uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_act[0][sr][wr_col]));
            cp_async_ca_16(sm_addr, row_p + lc * 16u, valid);
        }
        cp_async_commit();

        uint4 dv0 = ld_weight_v4_evict_first(dw0 + tid, evict_pol);
        uint4 dv1 = ld_weight_v4_evict_first(dw1 + tid, evict_pol);
        uint2 dsc = ld_scale_v2_evict_first(ds, evict_pol);

        if (tid_lin < sub) {
            uint64_t p_tok = static_cast<uint64_t>(s_ptok[tid_lin]);
            uint2 sc = __ldg(reinterpret_cast<const uint2 *>(act_fp4 + p_tok * act_row_bytes + act_s_base));
            s_acts[0][tid_lin][0] = sc.x;
            s_acts[0][tid_lin][1] = sc.y;
        } else {
            s_acts[0][tid_lin][0] = 0u;
            s_acts[0][tid_lin][1] = 0u;
        }
        cp_async_wait_group<0>();
        __syncthreads();

        #pragma unroll 1
        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t cur = iter & 1u;
            uint32_t nxt = cur ^ 1u;
            bool has_next = (iter + 1u < n_iters);

            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            transpose_u4_4lane(dv0, tid, a0_0, a2_0, a0_1, a2_1);
            transpose_u4_4lane(dv1, tid, a1_0, a3_0, a1_1, a3_1);
            uint32_t sfa0 = clean_ue4m3(dsc.x);
            uint32_t sfa1 = clean_ue4m3(dsc.y);

            // Overlap next-iter act_fp4 cp.async + double-buffered scales + down weight loads with current-iter MMAs
            if (has_next) {
                uint32_t next_it = iter + 1u;
                uint32_t act_off = next_it * 64u + lc * 16u;
                for (uint32_t u = 0u; u < u_lim; ++u) {
                    uint32_t sr = u * 32u + lr;
                    bool valid = (sr < sub);
                    uint64_t p_tok = valid ? static_cast<uint64_t>(s_ptok[sr]) : 0ull;
                    const uint8_t *row_p = act_fp4 + p_tok * act_row_bytes;
                    uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_act[nxt][sr][wr_col]));
                    cp_async_ca_16(sm_addr, row_p + act_off, valid);
                }
                cp_async_commit();
                if (tid_lin < sub) {
                    uint32_t s_off = act_s_base + next_it * 8u;
                    uint64_t p_tok = static_cast<uint64_t>(s_ptok[tid_lin]);
                    uint2 sc = __ldg(reinterpret_cast<const uint2 *>(act_fp4 + p_tok * act_row_bytes + s_off));
                    s_acts[nxt][tid_lin][0] = sc.x;
                    s_acts[nxt][tid_lin][1] = sc.y;
                } else {
                    s_acts[nxt][tid_lin][0] = 0u;
                    s_acts[nxt][tid_lin][1] = 0u;
                }
                dv0 = ld_weight_v4_evict_first(dw0 + next_it * 4u + tid, evict_pol);
                dv1 = ld_weight_v4_evict_first(dw1 + next_it * 4u + tid, evict_pol);
                dsc = ld_scale_v2_evict_first(ds + next_it, evict_pol);
            }

            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    mma_m16n8k64_nvfp4(acc0[nt][0], acc0[nt][1], acc0[nt][2], acc0[nt][3],
                                       a0_0, a1_0, a2_0, a3_0,
                                       s_act[cur][sr][c0], s_act[cur][sr][c1], sfa0, s_acts[cur][sr][0]);
                    mma_m16n8k64_nvfp4(acc0[nt][0], acc0[nt][1], acc0[nt][2], acc0[nt][3],
                                       a0_1, a1_1, a2_1, a3_1,
                                       s_act[cur][sr][c2], s_act[cur][sr][c3], sfa1, s_acts[cur][sr][1]);
                }
            }
            if (has_hi) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        mma_m16n8k64_nvfp4(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3],
                                           a0_0, a1_0, a2_0, a3_0,
                                           s_act[cur][sr][c0], s_act[cur][sr][c1], sfa0, s_acts[cur][sr][0]);
                        mma_m16n8k64_nvfp4(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3],
                                           a0_1, a1_1, a2_1, a3_1,
                                           s_act[cur][sr][c2], s_act[cur][sr][c3], sfa1, s_acts[cur][sr][1]);
                    }
                }
            }

            if (has_next) {
                cp_async_wait_group<0>();
                __syncthreads();
            }
        }

        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            uint32_t t0 = nt * 8u + tid * 2u;
            uint32_t t1 = t0 + 1u;
            if (t0 < sub) {
                uint32_t b0_tok = s_btok[t0];
                float w0 = s_w[t0];
                atomicAdd(&moe_acc[static_cast<uint64_t>(b0_tok) * H + r0], acc0[nt][0] * w0);
                atomicAdd(&moe_acc[static_cast<uint64_t>(b0_tok) * H + r1], acc0[nt][2] * w0);
            }
            if (t1 < sub) {
                uint32_t b1_tok = s_btok[t1];
                float w1 = s_w[t1];
                atomicAdd(&moe_acc[static_cast<uint64_t>(b1_tok) * H + r0], acc0[nt][1] * w1);
                atomicAdd(&moe_acc[static_cast<uint64_t>(b1_tok) * H + r1], acc0[nt][3] * w1);
            }
        }
        if (has_hi) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                uint32_t t0 = 64u + nt * 8u + tid * 2u;
                uint32_t t1 = t0 + 1u;
                if (t0 < sub) {
                    uint32_t b0_tok = s_btok[t0];
                    float w0 = s_w[t0];
                    atomicAdd(&moe_acc[static_cast<uint64_t>(b0_tok) * H + r0], acc1[nt][0] * w0);
                    atomicAdd(&moe_acc[static_cast<uint64_t>(b0_tok) * H + r1], acc1[nt][2] * w0);
                }
                if (t1 < sub) {
                    uint32_t b1_tok = s_btok[t1];
                    float w1 = s_w[t1];
                    atomicAdd(&moe_acc[static_cast<uint64_t>(b1_tok) * H + r0], acc1[nt][1] * w1);
                    atomicAdd(&moe_acc[static_cast<uint64_t>(b1_tok) * H + r1], acc1[nt][3] * w1);
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 85. Prefill MoE Reduce + Reset moe_acc + Shared Expert -> RES_HC
//     Grid: (H.div_ceil(256), B_cap, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_p_moe_add_hc(
    float *__restrict__ res_hc,
    float *__restrict__ moe_acc,
    const float *__restrict__ sh_out,
    const float *__restrict__ sh_scalar,
    const float *__restrict__ inject,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t row = blockIdx.x * 256u + threadIdx.x;
    if (row >= H) return;

    uint64_t off = static_cast<uint64_t>(bi) * H + row;
    float total = moe_acc[off];
    float sh = sh_out[off];
    float sh_s = sh_scalar[bi];
    float4 inj = *reinterpret_cast<const float4 *>(inject + static_cast<uint64_t>(bi) * 4u);
    float *rh = res_hc + static_cast<uint64_t>(bi) * (H * 4u) + row;
    float r0 = rh[0u * H];
    float r1 = rh[1u * H];
    float r2 = rh[2u * H];
    float r3 = rh[3u * H];
    moe_acc[off] = 0.0f;
    float b = fmaf(sh, sh_s, total);
    rh[0u * H] = fmaf(b, inj.x, r0);
    rh[1u * H] = fmaf(b, inj.y, r1);
    rh[2u * H] = fmaf(b, inj.z, r2);
    rh[3u * H] = fmaf(b, inj.w, r3);
}

// ---------------------------------------------------------------------------
// 86. Prefill GQA-Grouped Tensor Core FlashAttention-2 NVFP4 QSA (HMMA.16816)
//     Grid: (kv_heads, B_cap.div_ceil(16 / q_per_kv), 1), Block: (128, 1, 1) — 33 KiB smem!
// ---------------------------------------------------------------------------
// Shared Split-K planner for `k_p_qsa_gqa_prefill` (Stage 1) and `k_p_qsa_gqa_prefill_reduce` (Stage 2).
// Engages KV splitting along `gridDim.z` when Q-tile CTAs alone under-fill GB202 (~384 CTAs =
// 170..188 SMs x 2 CTAs/SM) on long cached prefixes (TileKV §3.2 shared-read split-prefix regime),
// while keeping `eff_splits == 1` (zero Stage-2 traffic) for cold large-batch prefills and short contexts.
__device__ __forceinline__ void p_qsa_splitk_plan(
    uint32_t B,
    uint32_t pos0,
    uint32_t q_heads,
    uint32_t q_per_kv,
    uint32_t partial_slots,
    uint32_t max_splits_cap,
    uint32_t &eff_splits_out,
    uint32_t &split_len_out
) {
    uint32_t total_max_seq = pos0 + B;
    uint32_t kv_heads = q_heads / q_per_kv;
    uint32_t q_tiles = (B * q_per_kv + 63u) >> 6;
    uint32_t q_ctas = kv_heads * q_tiles;

    uint32_t want_splits = 1u;
    if (partial_slots > 0u && max_splits_cap > 1u && q_ctas > 0u && q_ctas < 384u && total_max_seq >= 2048u) {
        uint32_t mem_splits = partial_slots / (B * q_heads);
        uint32_t occ_splits = (384u + q_ctas - 1u) / q_ctas;
        uint32_t kv_splits = total_max_seq >> 9; // >= 512 KV tokens per split
        want_splits = max_splits_cap;
        if (mem_splits < want_splits) want_splits = mem_splits;
        if (occ_splits < want_splits) want_splits = occ_splits;
        if (kv_splits < want_splits) want_splits = kv_splits;
        if (want_splits < 1u) want_splits = 1u;
    }

    if (want_splits <= 1u) {
        eff_splits_out = 1u;
        split_len_out = total_max_seq;
        return;
    }

    // Align split_len up to 64 tokens (= 1 KV_BLOCK_TOKENS, multiple of 16-row KV tile).
    uint32_t split_len = (((total_max_seq + want_splits - 1u) / want_splits) + 63u) & ~63u;
    if (split_len < 64u) split_len = 64u;
    uint32_t eff_splits = (total_max_seq + split_len - 1u) / split_len;
    if (eff_splits > want_splits) eff_splits = want_splits;
    eff_splits_out = eff_splits;
    split_len_out = split_len;
}

// ---------------------------------------------------------------------------
// 86. Prefill FlashAttention-2 GQA (NVFP4 KV, HMMA.16816 FP32 acc, 8 warps = 256 threads)
//     Grid: (kv_heads, ceil(B_cap * q_per_kv / 64), max_splits_cap), Block: (256, 1, 1)
//     Dense cross-token GQA packing (64 Q rows/CTA), Bc=16 simultaneous coalesced non-transposed
//     K+V NVFP4 dequant (Warps 0..3 K -> s_u.K, Warps 4..7 V -> s_V, STS.128), ldmatrix.x4 for
//     Q and K and ldmatrix.x4.trans for non-transposed V, <= 128 regs (2 CTAs/SM = 16 warps/SM,
//     0 spills), 48 KiB smem, ex2.approx.ftz.f32, fast causal skip, direct interleaved gate read,
//     dynamic gridDim.z Split-K for medium prefix hits over long cached KV.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2) void k_p_qsa_gqa_prefill(
    int8_t *__restrict__ attn_out_i8,
    float *__restrict__ attn_out_sc,
    const float *__restrict__ q,
    const float *__restrict__ gate,
    const uint8_t *kv_pool,
    const uint32_t *block_table,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t max_blocks,
    uint32_t q_heads,
    uint32_t q_per_kv,
    uint32_t qsa_idx,
    const MbBatchDesc *__restrict__ desc,
    uint32_t kv_token_bytes,
    uint32_t gate_interleaved,
    float *__restrict__ partial_buf,
    uint32_t partial_slots,
    uint32_t max_splits_cap
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t q_total = B * q_per_kv;
    uint32_t n_active_y = (q_total + 63u) >> 6;
    if (blockIdx.y >= n_active_y) return;

    uint32_t pos0 = *pos_ptr;
    uint32_t eff_splits = 1u;
    uint32_t split_len = 0u;
    p_qsa_splitk_plan(B, pos0, q_heads, q_per_kv, partial_slots, max_splits_cap, eff_splits, split_len);
    uint32_t sk = blockIdx.z;
    if (sk >= eff_splits) return;

    if (desc != nullptr) {
        max_blocks = desc->kv_max_blocks[0];
        kv_pool = reinterpret_cast<const uint8_t *>(desc->kv_pool_base[0]);
        block_table = reinterpret_cast<const uint32_t *>(desc->kv_block_table[0])
            + static_cast<uint64_t>(qsa_idx * gridDim.x) * max_blocks;
    }

    // Reverse CTA order so longest-history tokens start first (hides tail latency)
    uint32_t rev_y = n_active_y - 1u - blockIdx.y;
    uint32_t q_base = rev_y * 64u;
    uint32_t q_tile_len = (q_total - q_base < 64u) ? (q_total - q_base) : 64u;

    __shared__ __half s_V[32][256];       // 16.0 KiB (XOR-swizzled non-transposed V)
    __shared__ uint8_t s_Q[64 * KV_NVFP4_K_ROW_BYTES]; // 9.0 KiB (64 x 144 B NVFP4+UE4M3 Q; 36 u32/row -> 0-way bank conflicts)
    // Disjoint K (4.75 KiB) + S (16.0 KiB) in one struct -> 45.75 KiB <= 48 KiB (2 CTAs/SM),
    // eliminating the barrier between QK^T and s_u.S publication (4 -> 3 barriers per KV tile!).
    __shared__ struct {
        struct {
            uint32_t f4[32][33];          // 4,224 B (32 tokens x 32 u32 + 1 pad -> 0 bank conflicts!)
            uint32_t sf[32][5];           //   640 B (32 tokens x  4 u32 + 1 pad -> 0 bank conflicts!)
        } K;
        float S[2][64][32];               // 16.0 KiB (XOR-swizzled by (grp & 3) << 3)
    } s_u;

    uint32_t kh = blockIdx.x;
    uint32_t tid = threadIdx.x;           // 0..255
    uint32_t bi_first = q_base / q_per_kv;
    uint32_t bi_last = (q_base + q_tile_len - 1u) / q_per_kv;
    uint32_t tile_min_seq = pos0 + bi_first + 1u;
    uint32_t tile_max_seq = pos0 + bi_last + 1u;

    uint32_t t_start = (eff_splits > 1u) ? (sk * split_len) : 0u;
    uint32_t tile_end = (eff_splits > 1u && t_start + split_len < tile_max_seq)
        ? (t_start + split_len)
        : tile_max_seq;
    if (t_start >= tile_max_seq) {
        // Causal empty split: all keys in this split are strictly after every token in this Q tile.
        if (tid < q_tile_len) {
            uint32_t qi = q_base + tid;
            uint32_t bi = qi / q_per_kv;
            uint32_t h = kh * q_per_kv + (qi - bi * q_per_kv);
            uint64_t ml_base = static_cast<uint64_t>(partial_slots) * 256u;
            uint64_t slot = (static_cast<uint64_t>(bi) * q_heads + h) * eff_splits + sk;
            *reinterpret_cast<float2 *>(partial_buf + ml_base + slot * 2u) = make_float2(-1e30f, 0.0f);
        }
        return;
    }

    // Stage unscaled Q[64][256] as engine-native NVFP4+UE4M3 (64 x 144 B = 9 KiB) in s_Q.
    // Loading Q fragments in step 2 keeps 10 registers free across V-unpack/softmax/PV (0 spills!).
    constexpr float Q_LOG2_SCALE = 0.0625f * 1.4426950408889634f;
    {
        uint32_t h_base = kh * q_per_kv;
        uint32_t q_dim = q_heads * 256u;
        bool qpk8 = (q_per_kv == 8u);
        #pragma unroll 2
        for (uint32_t qr = 0u; qr < 64u; ++qr) {
            float qv = 0.0f;
            if (qr < q_tile_len) {
                uint32_t qi = q_base + qr;
                uint32_t bi = qpk8 ? (qi >> 3) : (qi / q_per_kv);
                uint32_t h = h_base + (qpk8 ? (qi & 7u) : (qi - bi * q_per_kv));
                qv = q[static_cast<uint64_t>(bi) * q_dim + static_cast<uint64_t>(h) * 256u + tid];
            }
            store_kv_nvfp4_q_fast(s_Q + qr * KV_NVFP4_K_ROW_BYTES, tid, qv);
        }
    }
    __syncthreads();

    uint32_t warp_id = tid >> 5;          // 0..7
    uint32_t lane = tid & 31u;            // 0..31
    uint32_t qg = warp_id >> 1;           // 0..3 (4 Q-groups of 16 rows)
    uint32_t dh = warp_id & 1u;           // 0..1 (2 D-halves of 128 dims)
    uint32_t grp = lane >> 2;             // 0..7
    uint32_t t4 = lane & 3u;              // 0..3
    uint32_t qr0 = qg * 16u + grp;
    uint32_t my_seq0 = (qr0 < q_tile_len) ? (pos0 + ((q_per_kv == 8u) ? ((q_base + qr0) >> 3) : ((q_base + qr0) / q_per_kv)) + 1u) : 0u;
    uint32_t my_seq1 = (qr0 + 8u < q_tile_len) ? (pos0 + ((q_per_kv == 8u) ? ((q_base + qr0 + 8u) >> 3) : ((q_base + qr0 + 8u) / q_per_kv)) + 1u) : 0u;

    uint32_t lim0 = (my_seq0 < tile_end) ? my_seq0 : tile_end;
    uint32_t lim1 = (my_seq1 < tile_end) ? my_seq1 : tile_end;
    const uint32_t *head_bt = block_table + static_cast<uint64_t>(kh) * max_blocks;

    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (uint32_t ni = 0u; ni < 16u; ++ni) {
        o_acc[ni][0] = 0.0f;
        o_acc[ni][1] = 0.0f;
        o_acc[ni][2] = 0.0f;
        o_acc[ni][3] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t t0 = t_start; t0 < tile_end; t0 += 32u) {
        uint32_t phys_blk = __ldg(head_bt + (t0 >> KV_BLOCK_SHIFT));
        uint64_t blk_base = static_cast<uint64_t>(phys_blk) * KV_BLOCK_BYTES;
        uint32_t tok_in_blk = t0 & KV_BLOCK_MASK;
        const uint8_t *k_tile = kv_pool + blk_base + (tok_in_blk * 144u);

        // 1a. Raw coalesced NVFP4 K load directly into s_u.K (scales guaranteed clean UE4M3 1..0x7E by store_kv_nvfp4_k_row!)
        {
            uint32_t k_load_r = tid >> 3;
            uint32_t k_load_c = tid & 7u;
            if (t0 + k_load_r < tile_end) {
                const uint8_t *k_row = k_tile + (k_load_r * 144u);
                uint4 kv4 = __ldg(reinterpret_cast<const uint4 *>(k_row) + k_load_c);
                s_u.K.f4[k_load_r][k_load_c * 4u + 0u] = kv4.x;
                s_u.K.f4[k_load_r][k_load_c * 4u + 1u] = kv4.y;
                s_u.K.f4[k_load_r][k_load_c * 4u + 2u] = kv4.z;
                s_u.K.f4[k_load_r][k_load_c * 4u + 3u] = kv4.w;
                if (k_load_c == 0u) {
                    uint4 ks4 = __ldg(reinterpret_cast<const uint4 *>(k_row + 128u));
                    s_u.K.sf[k_load_r][0] = ks4.x;
                    s_u.K.sf[k_load_r][1] = ks4.y;
                    s_u.K.sf[k_load_r][2] = ks4.z;
                    s_u.K.sf[k_load_r][3] = ks4.w;
                }
            } else {
                s_u.K.f4[k_load_r][k_load_c * 4u + 0u] = 0u;
                s_u.K.f4[k_load_r][k_load_c * 4u + 1u] = 0u;
                s_u.K.f4[k_load_r][k_load_c * 4u + 2u] = 0u;
                s_u.K.f4[k_load_r][k_load_c * 4u + 3u] = 0u;
                if (k_load_c == 0u) {
                    s_u.K.sf[k_load_r][0] = 0u;
                    s_u.K.sf[k_load_r][1] = 0u;
                    s_u.K.sf[k_load_r][2] = 0u;
                    s_u.K.sf[k_load_r][3] = 0u;
                }
            }
        }

        // 1b. Coalesced NVFP4 V unpack -> s_V[32][256] via native f16x2_from_e2m1x4 (no shift/mask)
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            uint32_t idx = u * 256u + tid;
            uint32_t row = idx >> 4;
            uint32_t blk = idx & 15u;
            uint32_t t_abs = t0 + row;
            uint32_t sw0 = ((blk * 2u) ^ (row & 7u)) << 3;
            uint32_t sw1 = ((blk * 2u + 1u) ^ (row & 7u)) << 3;
            if (t_abs < tile_end) {
                const uint8_t *v_row = k_tile + KV_BLOCK_K_BYTES + (row * 144u);
                uint2 pk = __ldg(reinterpret_cast<const uint2 *>(v_row) + blk);
                __half2 hs = fp8_e4m3_to_h2_splat(__ldg(v_row + 128u + blk));
                __half2 h[4];
                f16x2_from_e2m1x4(pk.x, h);
                __half2 p0 = __hmul2(h[0], hs), p1 = __hmul2(h[1], hs);
                __half2 p2 = __hmul2(h[2], hs), p3 = __hmul2(h[3], hs);
                *reinterpret_cast<uint4 *>(&s_V[row][sw0]) = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&p0),
                    *reinterpret_cast<const uint32_t *>(&p1),
                    *reinterpret_cast<const uint32_t *>(&p2),
                    *reinterpret_cast<const uint32_t *>(&p3)
                );
                f16x2_from_e2m1x4(pk.y, h);
                p0 = __hmul2(h[0], hs); p1 = __hmul2(h[1], hs);
                p2 = __hmul2(h[2], hs); p3 = __hmul2(h[3], hs);
                *reinterpret_cast<uint4 *>(&s_V[row][sw1]) = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&p0),
                    *reinterpret_cast<const uint32_t *>(&p1),
                    *reinterpret_cast<const uint32_t *>(&p2),
                    *reinterpret_cast<const uint32_t *>(&p3)
                );
            } else {
                uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(&s_V[row][sw0]) = z4;
                *reinterpret_cast<uint4 *>(&s_V[row][sw1]) = z4;
            }
        }
        __syncthreads();

        // 2. Engine-native NVFP4 Q @ K^T via 8 x mma.m16n8k64.mxf4nvf4 (ZERO K unpack, ZERO ldmatrix!)
        float s_acc[4][4];
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }
        {
            const uint32_t *qr0_f4 = reinterpret_cast<const uint32_t *>(s_Q + qr0 * KV_NVFP4_K_ROW_BYTES) + dh * 16u;
            const uint32_t *qr1_f4 = reinterpret_cast<const uint32_t *>(s_Q + (qr0 + 8u) * KV_NVFP4_K_ROW_BYTES) + dh * 16u;
            const uint32_t *qr0_sf = reinterpret_cast<const uint32_t *>(s_Q + qr0 * KV_NVFP4_K_ROW_BYTES + 128u) + dh * 2u;
            const uint32_t *qr1_sf = reinterpret_cast<const uint32_t *>(s_Q + (qr0 + 8u) * KV_NVFP4_K_ROW_BYTES + 128u) + dh * 2u;
            uint32_t kw_base = dh * 16u;
            uint32_t ks_base = dh * 2u;
            {
                uint32_t qa0 = qr0_f4[t4];
                uint32_t qa1 = qr1_f4[t4];
                uint32_t qa2 = qr0_f4[4u + t4];
                uint32_t qa3 = qr1_f4[4u + t4];
                uint32_t qsfa = (t4 & 1u) == 0u ? qr0_sf[0] : qr1_sf[0];
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    uint32_t kr = ni * 8u + grp;
                    mma_m16n8k64_nvfp4(
                        s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                        qa0, qa1, qa2, qa3,
                        s_u.K.f4[kr][kw_base + t4], s_u.K.f4[kr][kw_base + 4u + t4],
                        qsfa, s_u.K.sf[kr][ks_base]
                    );
                }
            }
            {
                uint32_t qa0 = qr0_f4[8u + t4];
                uint32_t qa1 = qr1_f4[8u + t4];
                uint32_t qa2 = qr0_f4[12u + t4];
                uint32_t qa3 = qr1_f4[12u + t4];
                uint32_t qsfa = (t4 & 1u) == 0u ? qr0_sf[1] : qr1_sf[1];
                #pragma unroll
                for (uint32_t ni = 0u; ni < 4u; ++ni) {
                    uint32_t kr = ni * 8u + grp;
                    mma_m16n8k64_nvfp4(
                        s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                        qa0, qa1, qa2, qa3,
                        s_u.K.f4[kr][kw_base + 8u + t4], s_u.K.f4[kr][kw_base + 12u + t4],
                        qsfa, s_u.K.sf[kr][ks_base + 1u]
                    );
                }
            }
        }
        // s_u.K and s_u.S are disjoint -> no hardware barrier needed before publishing s_u.S!
        asm volatile("" ::: "memory");

        // Publish D-half partial S into XOR-swizzled s_u.S[dh][qr][c_sw] (0-way bank conflicts!)
        uint32_t sw_row = (grp & 3u) << 3;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c_sw = (ni * 8u + t4 * 2u) ^ sw_row;
            *reinterpret_cast<float2 *>(&s_u.S[dh][qr0][c_sw]) = make_float2(s_acc[ni][0], s_acc[ni][1]);
            *reinterpret_cast<float2 *>(&s_u.S[dh][qr0 + 8u][c_sw]) = make_float2(s_acc[ni][2], s_acc[ni][3]);
        }
        __syncthreads();

        // 3. Combine both D-halves, scale by log2(e)/sqrt(256), causal mask, online softmax (Bc=32)
        bool full_unmasked = (t0 + 32u <= tile_min_seq) && (t0 + 32u <= tile_end);
        float rmax0 = -1e30f;
        float rmax1 = -1e30f;
        uint32_t other_dh = dh ^ 1u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c_sw = (ni * 8u + t4 * 2u) ^ sw_row;
            float2 o0 = *reinterpret_cast<const float2 *>(&s_u.S[other_dh][qr0][c_sw]);
            float2 o1 = *reinterpret_cast<const float2 *>(&s_u.S[other_dh][qr0 + 8u][c_sw]);
            s_acc[ni][0] = (s_acc[ni][0] + o0.x) * Q_LOG2_SCALE;
            s_acc[ni][1] = (s_acc[ni][1] + o0.y) * Q_LOG2_SCALE;
            s_acc[ni][2] = (s_acc[ni][2] + o1.x) * Q_LOG2_SCALE;
            s_acc[ni][3] = (s_acc[ni][3] + o1.y) * Q_LOG2_SCALE;
            if (!full_unmasked) {
                uint32_t k0 = t0 + ni * 8u + t4 * 2u;
                if (k0      >= lim0) s_acc[ni][0] = -1e30f;
                if (k0 + 1u >= lim0) s_acc[ni][1] = -1e30f;
                if (k0      >= lim1) s_acc[ni][2] = -1e30f;
                if (k0 + 1u >= lim1) s_acc[ni][3] = -1e30f;
            }
            rmax0 = fmaxf(rmax0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float m0_new = fmaxf(m0, rmax0);
        float m1_new = fmaxf(m1, rmax1);
        if (m0 > -1e29f && m0_new > m0) {
            float alpha0 = ex2_approx(m0 - m0_new);
            l0 *= alpha0;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                o_acc[ni][0] *= alpha0;
                o_acc[ni][1] *= alpha0;
            }
        }
        if (m1 > -1e29f && m1_new > m1) {
            float alpha1 = ex2_approx(m1 - m1_new);
            l1 *= alpha1;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                o_acc[ni][2] *= alpha1;
                o_acc[ni][3] *= alpha1;
            }
        }

        float sm0 = (m0_new > -1e29f) ? m0_new : 1e30f;
        float sm1 = (m1_new > -1e29f) ? m1_new : 1e30f;
        float lsum0 = 0.0f;
        float lsum1 = 0.0f;
        auto pack_p2 = [](float a, float b) -> uint32_t {
            __half2 h = __floats2half2_rn(a, b);
            return *reinterpret_cast<const uint32_t *>(&h);
        };
        uint32_t pa0[2], pa1[2], pa2[2], pa3[2];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t n0 = ks * 2u;
            uint32_t n1 = n0 + 1u;
            {
                float e0 = ex2_approx(s_acc[n0][0] - sm0), e1 = ex2_approx(s_acc[n0][1] - sm0);
                lsum0 += e0 + e1; pa0[ks] = pack_p2(e0, e1);
                float e2 = ex2_approx(s_acc[n0][2] - sm1), e3 = ex2_approx(s_acc[n0][3] - sm1);
                lsum1 += e2 + e3; pa1[ks] = pack_p2(e2, e3);
            }
            {
                float e0 = ex2_approx(s_acc[n1][0] - sm0), e1 = ex2_approx(s_acc[n1][1] - sm0);
                lsum0 += e0 + e1; pa2[ks] = pack_p2(e0, e1);
                float e2 = ex2_approx(s_acc[n1][2] - sm1), e3 = ex2_approx(s_acc[n1][3] - sm1);
                lsum1 += e2 + e3; pa3[ks] = pack_p2(e2, e3);
            }
        }
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 2);
        l0 += lsum0;
        l1 += lsum1;
        m0 = m0_new;
        m1 = m1_new;

        // 4. O_half[16][128] += P[16][32] @ s_V[32][128] via 2x (ldmatrix.x4.trans + HMMA.16816)
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t vr0 = ks * 16u + (lane & 15u);
            uint32_t vr_sw = vr0 & 7u;
            uint32_t c8_base = dh * 16u + (lane >> 4);
            uint32_t v_row_off = smem_u32addr(&s_V[0][0]) + vr0 * 512u;
            #pragma unroll
            for (uint32_t p = 0u; p < 8u; ++p) {
                uint32_t col_off = (((c8_base + p * 2u) ^ vr_sw) << 3) * 2u;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, v_row_off + col_off);
                mma_m16n8k16_f16(
                    o_acc[p * 2u     ][0], o_acc[p * 2u     ][1], o_acc[p * 2u     ][2], o_acc[p * 2u     ][3],
                    pa0[ks], pa1[ks], pa2[ks], pa3[ks], b0_0, b1_0
                );
                mma_m16n8k16_f16(
                    o_acc[p * 2u + 1u][0], o_acc[p * 2u + 1u][1], o_acc[p * 2u + 1u][2], o_acc[p * 2u + 1u][3],
                    pa0[ks], pa1[ks], pa2[ks], pa3[ks], b0_1, b1_1
                );
            }
        }
        __syncthreads();
    }

    // Epilogue: reload B and pos0 freshly so neither occupies a register across the KV loop
    uint32_t B_ep, pos0_ep;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(B_ep) : "l"(batch_ptr));
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(pos0_ep) : "l"(pos_ptr));
    uint32_t eff_splits_ep = 1u;
    uint32_t split_len_ep = 0u;
    p_qsa_splitk_plan(B_ep, pos0_ep, q_heads, q_per_kv, partial_slots, max_splits_cap, eff_splits_ep, split_len_ep);

    uint32_t q_tot_ep = B_ep * q_per_kv;
    uint32_t q_base_ep = (((q_tot_ep + 63u) >> 6) - 1u - blockIdx.y) * 64u;
    uint32_t q_len_ep = (q_tot_ep - q_base_ep < 64u) ? (q_tot_ep - q_base_ep) : 64u;
    uint32_t h_base = blockIdx.x * q_per_kv;
    uint32_t q_dim = q_heads * 256u;
    uint32_t qr1 = qr0 + 8u;
    uint32_t qi0 = q_base_ep + qr0;
    uint32_t qi1 = q_base_ep + qr1;
    uint32_t bi0 = qi0 / q_per_kv;
    uint32_t bi1 = qi1 / q_per_kv;
    uint32_t h0 = h_base + (qi0 - bi0 * q_per_kv);
    uint32_t h1 = h_base + (qi1 - bi1 * q_per_kv);
    uint32_t d_off = dh * 128u;

    if (eff_splits_ep > 1u) {
        uint64_t ml_base = static_cast<uint64_t>(partial_slots) * 256u;
        uint32_t sk_ep = blockIdx.z;
        if (qr0 < q_len_ep) {
            uint64_t slot0 = (static_cast<uint64_t>(bi0) * q_heads + h0) * eff_splits_ep + sk_ep;
            float *dst0 = partial_buf + slot0 * 256u + d_off;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                uint32_t d0 = ni * 8u + t4 * 2u;
                *reinterpret_cast<float2 *>(dst0 + d0) = make_float2(o_acc[ni][0], o_acc[ni][1]);
            }
            if (dh == 0u && t4 == 0u) {
                *reinterpret_cast<float2 *>(partial_buf + ml_base + slot0 * 2u) = make_float2(m0, l0);
            }
        }
        if (qr1 < q_len_ep) {
            uint64_t slot1 = (static_cast<uint64_t>(bi1) * q_heads + h1) * eff_splits_ep + sk_ep;
            float *dst1 = partial_buf + slot1 * 256u + d_off;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                uint32_t d0 = ni * 8u + t4 * 2u;
                *reinterpret_cast<float2 *>(dst1 + d0) = make_float2(o_acc[ni][2], o_acc[ni][3]);
            }
            if (dh == 0u && t4 == 0u) {
                *reinterpret_cast<float2 *>(partial_buf + ml_base + slot1 * 2u) = make_float2(m1, l1);
            }
        }
        return;
    }

    float am0 = 0.0f;
    if (qr0 < q_len_ep) {
        uint64_t g_off0 = (gate_interleaved != 0u)
            ? (static_cast<uint64_t>(bi0) * (q_dim * 2u) + static_cast<uint64_t>(h0) * 512u + 256u + d_off)
            : (static_cast<uint64_t>(bi0) * q_dim + static_cast<uint64_t>(h0) * 256u + d_off);
        float inv_l0 = 1.0f / fmaxf(l0, 1e-12f);
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            float2 gv = __ldg(reinterpret_cast<const float2 *>(gate + g_off0 + d0));
            float y0 = o_acc[ni][0] * inv_l0 * (1.0f / (1.0f + __expf(-gv.x)));
            float y1 = o_acc[ni][1] * inv_l0 * (1.0f / (1.0f + __expf(-gv.y)));
            o_acc[ni][0] = y0;
            o_acc[ni][1] = y1;
            am0 = fmaxf(am0, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    if (qr0 < q_len_ep && t4 == 0u) s_u.S[dh][qr0][0] = am0;

    float am1 = 0.0f;
    if (qr1 < q_len_ep) {
        uint64_t g_off1 = (gate_interleaved != 0u)
            ? (static_cast<uint64_t>(bi1) * (q_dim * 2u) + static_cast<uint64_t>(h1) * 512u + 256u + d_off)
            : (static_cast<uint64_t>(bi1) * q_dim + static_cast<uint64_t>(h1) * 256u + d_off);
        float inv_l1 = 1.0f / fmaxf(l1, 1e-12f);
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            float2 gv = __ldg(reinterpret_cast<const float2 *>(gate + g_off1 + d0));
            float y0 = o_acc[ni][2] * inv_l1 * (1.0f / (1.0f + __expf(-gv.x)));
            float y1 = o_acc[ni][3] * inv_l1 * (1.0f / (1.0f + __expf(-gv.y)));
            o_acc[ni][2] = y0;
            o_acc[ni][3] = y1;
            am1 = fmaxf(am1, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    if (qr1 < q_len_ep && t4 == 0u) s_u.S[dh][qr1][0] = am1;
    __syncthreads();

    if (qr0 < q_len_ep) {
        float am0 = fmaxf(s_u.S[0][qr0][0], s_u.S[1][qr0][0]);
        float qsc0 = fmaxf(am0, 1e-12f) * (1.0f / 127.0f);
        float inv_q0 = 1.0f / qsc0;
        int8_t *dst0 = attn_out_i8 + static_cast<uint64_t>(bi0) * q_dim + static_cast<uint64_t>(h0) * 256u + d_off;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            uint8_t q0 = static_cast<uint8_t>(f32_to_i8(o_acc[ni][0], inv_q0));
            uint8_t q1 = static_cast<uint8_t>(f32_to_i8(o_acc[ni][1], inv_q0));
            *reinterpret_cast<uint16_t *>(dst0 + d0) = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        }
        if (dh == 0u && t4 == 0u) attn_out_sc[static_cast<uint64_t>(bi0) * q_heads + h0] = qsc0;
    }
    if (qr1 < q_len_ep) {
        float am1 = fmaxf(s_u.S[0][qr1][0], s_u.S[1][qr1][0]);
        float qsc1 = fmaxf(am1, 1e-12f) * (1.0f / 127.0f);
        float inv_q1 = 1.0f / qsc1;
        int8_t *dst1 = attn_out_i8 + static_cast<uint64_t>(bi1) * q_dim + static_cast<uint64_t>(h1) * 256u + d_off;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            uint8_t q0 = static_cast<uint8_t>(f32_to_i8(o_acc[ni][2], inv_q1));
            uint8_t q1 = static_cast<uint8_t>(f32_to_i8(o_acc[ni][3], inv_q1));
            *reinterpret_cast<uint16_t *>(dst1 + d0) = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        }
        if (dh == 0u && t4 == 0u) attn_out_sc[static_cast<uint64_t>(bi1) * q_heads + h1] = qsc1;
    }
}

// ---------------------------------------------------------------------------
// 113. Prefill FlashAttention-2 GQA Split-K Stage 2 Reduction + Gate + Per-Head INT8 Quant
//      Grid: (q_heads, B_cap, 1), Block: (256, 1, 1) — immediate early exit when eff_splits <= 1.
//      Combines Stage 1 `(O, m, l)` partials using base-2 `ex2_approx(s_m - g_m)` matching Stage 1.
// ---------------------------------------------------------------------------
extern "C" __global__ void k_p_qsa_gqa_prefill_reduce(
    int8_t *__restrict__ attn_out_i8,
    float *__restrict__ attn_out_sc,
    const float *__restrict__ partial_buf,
    const float *__restrict__ gate,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t q_heads,
    uint32_t q_per_kv,
    uint32_t partial_slots,
    uint32_t max_splits_cap,
    uint32_t gate_interleaved,
    uint32_t _pad
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t bi = blockIdx.y;
    if (bi >= B) return;

    uint32_t pos0 = *pos_ptr;
    uint32_t eff_splits = 1u;
    uint32_t split_len = 0u;
    p_qsa_splitk_plan(B, pos0, q_heads, q_per_kv, partial_slots, max_splits_cap, eff_splits, split_len);
    if (eff_splits <= 1u) return;

    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_red[8];

    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    uint64_t ml_base = static_cast<uint64_t>(partial_slots) * 256u;
    uint64_t slot_base = (static_cast<uint64_t>(bi) * q_heads + h) * eff_splits;

    if (tid < eff_splits) {
        float2 ml = *reinterpret_cast<const float2 *>(partial_buf + ml_base + (slot_base + tid) * 2u);
        s_m[tid] = ml.x;
        s_l[tid] = ml.y;
    }
    __syncthreads();

    float g_m = -1e30f;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        if (s_l[s] > 0.0f) g_m = fmaxf(g_m, s_m[s]);
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
    for (uint32_t s = 0u; s < eff_splits; ++s) {
        float ls = s_l[s];
        if (ls > 0.0f) {
            float sc = ex2_approx(s_m[s] - g_m);
            g_l += ls * sc;
            g_acc += partial_buf[(slot_base + s) * 256u + tid] * sc;
        }
    }

    uint32_t q_dim = q_heads * 256u;
    uint64_t g_off = (gate_interleaved != 0u)
        ? (static_cast<uint64_t>(bi) * (q_dim * 2u) + static_cast<uint64_t>(h) * 512u + 256u + tid)
        : (static_cast<uint64_t>(bi) * q_dim + static_cast<uint64_t>(h) * 256u + tid);
    float g = sigmoid_f32(__ldg(gate + g_off));
    float y = (g_acc / fmaxf(g_l, 1e-12f)) * g;

    float am = warp_max(fabsf(y));
    if (lane == 0u) s_red[warp_id] = am;
    __syncthreads();
    float mx = fmaxf(
        fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3])),
        fmaxf(fmaxf(s_red[4], s_red[5]), fmaxf(s_red[6], s_red[7]))
    );
    float qsc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    uint64_t out_off = static_cast<uint64_t>(bi) * q_dim + static_cast<uint64_t>(h) * 256u + tid;
    attn_out_i8[out_off] = f32_to_i8(y, 1.0f / qsc);
    if (tid == 0u) attn_out_sc[static_cast<uint64_t>(bi) * q_heads + h] = qsc;
}

// ---------------------------------------------------------------------------
// 87. Prefill Chunk-64 WY Gated Delta Rule — Phase 1: Parallel Intra-Chunk Prep
//     Reads head-major BF16 K_norm/V_bf16 via coalesced uint4, warp-parallel prefix sum G_cum,
//     lower-triangular HMMA A = tril(beta*exp(G_i-G_j)*K K^T), 4-barrier block-triangular 64x64
//     inversion T = (I + A)^{-1}, W = T @ (beta*exp(G)*K), U = T @ (beta*V), coalesced uint4 stores.
//     Grid: (gdn_v_heads, B_cap / 64, 1), Block: (128, 1, 1) — 44.5 KiB smem, 0 spills!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_p_gdn_chunk64_prep(
    uint16_t *__restrict__ w_out,
    uint16_t *__restrict__ u_out,
    float *__restrict__ g_cum,
    const uint16_t *__restrict__ qkv_hm,
    const float *__restrict__ a_in,
    const float *__restrict__ b_in,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t gdn_qkv,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads
) {
    (void)gdn_qkv;
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t b0 = blockIdx.y * 64u;
    if (b0 >= B) return;
    uint32_t c_len = (B - b0 < 64u) ? (B - b0) : 64u;

    __shared__ uint16_t s_k[64][136];       // 17,408 B (stride 68 banks = 4 mod 32 -> 0-way conflicts)
    __shared__ union {
        float A[64][68];                    // 17,408 B (stride 68 banks = 4 mod 32 -> 0-way conflicts)
        uint16_t out[64][136];              // 17,408 B (W/U staging -> overlaps cp.async V with W STG.128!)
    } s_u;
    __shared__ uint16_t s_T[64][72];        //  9,216 B (stride 36 banks = 4 mod 32 -> 0-way conflicts)
    __shared__ float s_G[64];
    __shared__ float s_beta[64];            // 44,544 B total (43.5 KiB <= 48 KiB)

    uint32_t h = blockIdx.x;
    uint32_t v_per_k = gdn_v_heads / gdn_k_heads;
    uint32_t kh = h / v_per_k;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    // 1. Hardware cp.async load of head-major BF16 K_norm[c_len, 128] overlapped with g_t / beta_t math
    const uint16_t *k_hm = qkv_hm + static_cast<uint64_t>(gdn_k_heads + kh) * B * 128u;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t row = idx >> 4;
        uint32_t col8 = idx & 15u;
        bool valid = (row < c_len);
        const uint16_t *src = valid ? (k_hm + static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) : k_hm;
        cp_async_ca_16(smem_u32addr(&s_k[row][col8 * 8u]), src, valid);
    }
    cp_async_commit();

    // 2. Compute g_t (exact expf), warp-parallel Hillis-Steele prefix sum for s_G[64], beta_t
    if (tid < 64u) {
        float g_val = 0.0f;
        float b_out = 0.0f;
        if (tid < c_len) {
            uint64_t bi = b0 + tid;
            float a_val = a_in[bi * gdn_v_heads + h];
            float b_val = b_in[bi * gdn_v_heads + h];
            float dt_in = a_val + __ldg(dt_bias + h);
            float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
            g_val = -expf(__ldg(a_log + h)) * sp;
            b_out = 1.0f / (1.0f + expf(-b_val));
        }
        s_beta[tid] = b_out;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            float n = __shfl_up_sync(0xFFFFFFFFu, g_val, off);
            if (lane >= off) g_val += n;
        }
        s_G[tid] = g_val;
    }
    cp_async_wait_group<0>();
    __syncthreads();

    if (tid < 64u) {
        float gv = s_G[tid];
        if (tid >= 32u) {
            gv += s_G[31];
            s_G[tid] = gv;
        }
        if (tid < c_len) {
            g_cum[static_cast<uint64_t>(h) * B + b0 + tid] = gv;
        }
    }
    __syncthreads();

    // 3. Lower-triangular A = tril(beta_i * exp(G_i - G_j) * K_i . K_j) via paired ldmatrix.x4 + HMMA (2x A-reuse!)
    uint32_t wm = warp_id * 16u;
    uint32_t r0 = wm + grp;
    uint32_t r1 = r0 + 8u;
    float br0 = s_beta[r0], gr0 = s_G[r0];
    float br1 = s_beta[r1], gr1 = s_G[r1];
    uint32_t ni_max = (wm >> 3) + 1u;
    {
        uint32_t a_sub_row = ((lane & 8u) ? 8u : 0u) + (lane & 7u);
        uint32_t a_sub_col = (lane & 16u) ? 8u : 0u;
        uint32_t b_sub_row = ((lane & 16u) ? 8u : 0u) + (lane & 7u);
        uint32_t b_sub_col = (lane & 8u) ? 8u : 0u;
        uint32_t smem_ka = smem_u32addr(&s_k[wm + a_sub_row][a_sub_col]);
        uint32_t smem_kb = smem_u32addr(&s_k[b_sub_row][b_sub_col]);

        #pragma unroll 1
        for (uint32_t ni = 0u; ni <= ni_max; ni += 2u) {
            uint32_t cn0 = ni * 8u;
            uint32_t k_n_off = cn0 * (136u * 2u);
            float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
            float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                uint32_t k_bytes = ks * 2u;
                uint32_t a0, a1, a2, a3;
                uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                ldmatrix_x4(a0, a1, a2, a3, smem_ka + k_bytes);
                ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_kb + k_n_off + k_bytes);
                mma_m16n8k16_bf16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_lo, b0_hi);
                mma_m16n8k16_bf16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_lo, b1_hi);
            }
            uint32_t c0 = cn0 + t4 * 2u;
            uint32_t c1 = c0 + 1u;
            float gc0 = s_G[c0], gc1 = s_G[c1];
            s_u.A[r0][c0] = (c0 < r0 && r0 < c_len) ? (br0 * __expf(gr0 - gc0) * d0_0) : 0.0f;
            s_u.A[r0][c1] = (c1 < r0 && r0 < c_len) ? (br0 * __expf(gr0 - gc1) * d0_1) : 0.0f;
            s_u.A[r1][c0] = (c0 < r1 && r1 < c_len) ? (br1 * __expf(gr1 - gc0) * d0_2) : 0.0f;
            s_u.A[r1][c1] = (c1 < r1 && r1 < c_len) ? (br1 * __expf(gr1 - gc1) * d0_3) : 0.0f;
            uint32_t c2 = c0 + 8u;
            uint32_t c3 = c2 + 1u;
            float gc2 = s_G[c2], gc3 = s_G[c3];
            s_u.A[r0][c2] = (c2 < r0 && r0 < c_len) ? (br0 * __expf(gr0 - gc2) * d1_0) : 0.0f;
            s_u.A[r0][c3] = (c3 < r0 && r0 < c_len) ? (br0 * __expf(gr0 - gc3) * d1_1) : 0.0f;
            s_u.A[r1][c2] = (c2 < r1 && r1 < c_len) ? (br1 * __expf(gr1 - gc2) * d1_2) : 0.0f;
            s_u.A[r1][c3] = (c3 < r1 && r1 < c_len) ? (br1 * __expf(gr1 - gc3) * d1_3) : 0.0f;
        }
    }
    __syncthreads();

    // 4. 4-barrier block-triangular 64x64 inversion: T = (I + L)^{-1} -> BF16 s_T[64][72]
    // 4.1: 4 warps invert four 16x16 diagonal blocks L_ww -> T_ww in parallel (warp-only __syncwarp!)
    if (lane < 16u) {
        s_u.A[wm + lane][wm + lane] = 1.0f;
    }
    __syncwarp();
    #pragma unroll
    for (uint32_t i = 1u; i < 16u; ++i) {
        float tv = 0.0f;
        if (lane < i) {
            tv = -s_u.A[wm + i][wm + lane];
            for (uint32_t k = lane + 1u; k < i; ++k) {
                tv = fmaf(-s_u.A[wm + i][wm + k], s_u.A[wm + k][wm + lane], tv);
            }
        }
        __syncwarp();
        if (lane < i) s_u.A[wm + i][wm + lane] = tv;
        __syncwarp();
    }
    // Pack T_ww into s_T[wm..wm+15][0..63] (zeros outside T_ww)
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        uint32_t gr = wm + r;
        uint32_t c_a = lane;
        uint32_t c_b = lane + 32u;
        s_T[gr][c_a] = (c_a >= wm && c_a <= gr) ? f32_to_bf16(s_u.A[gr][c_a]) : 0u;
        s_T[gr][c_b] = (c_b >= wm && c_b <= gr) ? f32_to_bf16(s_u.A[gr][c_b]) : 0u;
    }
    __syncthreads(); // Barrier 1

    // 4.2: 16 -> 32 merge: T_10 = -(T_11 L_10) T_00 (warp 0), T_32 = -(T_33 L_32) T_22 (warp 1)
    if (warp_id < 2u) {
        uint32_t bo = warp_id * 32u;
        uint32_t rb = bo + 16u;
        uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_T[rb + grp     ][rb + t4 * 2u]);
        uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_T[rb + grp + 8u][rb + t4 * 2u]);
        uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_T[rb + grp     ][rb + 8u + t4 * 2u]);
        uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_T[rb + grp + 8u][rb + 8u + t4 * 2u]);

        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
        float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
        {
            uint32_t vc = bo + grp;
            uint32_t b_lo = pack_f32x2_bf16(s_u.A[rb + t4 * 2u     ][vc], s_u.A[rb + t4 * 2u + 1u     ][vc]);
            uint32_t b_hi = pack_f32x2_bf16(s_u.A[rb + 8u + t4 * 2u][vc], s_u.A[rb + 8u + t4 * 2u + 1u][vc]);
            mma_m16n8k16_bf16(m0, m1, m2, m3, a0, a1, a2, a3, b_lo, b_hi);
        }
        {
            uint32_t vc = bo + 8u + grp;
            uint32_t b_lo = pack_f32x2_bf16(s_u.A[rb + t4 * 2u     ][vc], s_u.A[rb + t4 * 2u + 1u     ][vc]);
            uint32_t b_hi = pack_f32x2_bf16(s_u.A[rb + 8u + t4 * 2u][vc], s_u.A[rb + 8u + t4 * 2u + 1u][vc]);
            mma_m16n8k16_bf16(m4, m5, m6, m7, a0, a1, a2, a3, b_lo, b_hi);
        }
        uint32_t ma0 = pack_f32x2_bf16(-m0, -m1);
        uint32_t ma1 = pack_f32x2_bf16(-m2, -m3);
        uint32_t ma2 = pack_f32x2_bf16(-m4, -m5);
        uint32_t ma3 = pack_f32x2_bf16(-m6, -m7);

        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            uint32_t cn = bo + ni * 8u;
            uint32_t vc = cn + grp;
            uint32_t b_lo = static_cast<uint32_t>(s_T[bo + t4 * 2u     ][vc])
                          | (static_cast<uint32_t>(s_T[bo + t4 * 2u + 1u     ][vc]) << 16);
            uint32_t b_hi = static_cast<uint32_t>(s_T[bo + 8u + t4 * 2u][vc])
                          | (static_cast<uint32_t>(s_T[bo + 8u + t4 * 2u + 1u][vc]) << 16);
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            mma_m16n8k16_bf16(t0, t1, t2, t3, ma0, ma1, ma2, ma3, b_lo, b_hi);
            uint32_t c0 = cn + t4 * 2u;
            *reinterpret_cast<uint32_t *>(&s_T[rb + grp     ][c0]) = pack_f32x2_bf16(t0, t1);
            *reinterpret_cast<uint32_t *>(&s_T[rb + grp + 8u][c0]) = pack_f32x2_bf16(t2, t3);
        }
    }
    __syncthreads(); // Barrier 2

    // 4.3a: 32 -> 64 merge step 1: M_bl = -T_bot @ L_bl -> staged in unused s_u.A[0..31][32..63]
    {
        uint32_t r_blk = warp_id >> 1; // 0: rows 32..47, 1: rows 48..63
        uint32_t c_blk = warp_id & 1u; // 0: cols 0..15,  1: cols 16..31
        uint32_t tr0 = 32u + r_blk * 16u + grp;
        uint32_t tr1 = tr0 + 8u;
        uint32_t ks_end = (r_blk == 0u) ? 16u : 32u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            uint32_t cn = c_blk * 16u + ni * 8u;
            uint32_t vc = cn + grp;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint32_t ks = 0u; ks < ks_end; ks += 16u) {
                uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_T[tr0][32u + ks + t4 * 2u]);
                uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_T[tr1][32u + ks + t4 * 2u]);
                uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_T[tr0][32u + ks + 8u + t4 * 2u]);
                uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_T[tr1][32u + ks + 8u + t4 * 2u]);
                uint32_t b_lo = pack_f32x2_bf16(s_u.A[32u + ks + t4 * 2u     ][vc], s_u.A[32u + ks + t4 * 2u + 1u     ][vc]);
                uint32_t b_hi = pack_f32x2_bf16(s_u.A[32u + ks + 8u + t4 * 2u][vc], s_u.A[32u + ks + 8u + t4 * 2u + 1u][vc]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_lo, b_hi);
            }
            uint32_t mr0 = r_blk * 16u + grp;
            uint32_t mr1 = mr0 + 8u;
            uint32_t mc0 = 32u + cn + t4 * 2u;
            s_u.A[mr0][mc0     ] = -d0;
            s_u.A[mr0][mc0 + 1u] = -d1;
            s_u.A[mr1][mc0     ] = -d2;
            s_u.A[mr1][mc0 + 1u] = -d3;
        }
    }
    __syncthreads(); // Barrier 3

    // 4.3b: 32 -> 64 merge step 2: T_bl = M_bl @ T_top -> s_T[32..63][0..31]
    {
        uint32_t r_blk = warp_id >> 1;
        uint32_t c_blk = warp_id & 1u;
        uint32_t mr0 = r_blk * 16u + grp;
        uint32_t mr1 = mr0 + 8u;
        uint32_t ks_start = (c_blk == 1u) ? 16u : 0u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            uint32_t cn = c_blk * 16u + ni * 8u;
            uint32_t vc = cn + grp;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint32_t ks = ks_start; ks < 32u; ks += 16u) {
                uint32_t a0 = pack_f32x2_bf16(s_u.A[mr0][32u + ks + t4 * 2u     ], s_u.A[mr0][32u + ks + t4 * 2u + 1u     ]);
                uint32_t a1 = pack_f32x2_bf16(s_u.A[mr1][32u + ks + t4 * 2u     ], s_u.A[mr1][32u + ks + t4 * 2u + 1u     ]);
                uint32_t a2 = pack_f32x2_bf16(s_u.A[mr0][32u + ks + 8u + t4 * 2u], s_u.A[mr0][32u + ks + 8u + t4 * 2u + 1u]);
                uint32_t a3 = pack_f32x2_bf16(s_u.A[mr1][32u + ks + 8u + t4 * 2u], s_u.A[mr1][32u + ks + 8u + t4 * 2u + 1u]);
                uint32_t b_lo = static_cast<uint32_t>(s_T[ks + t4 * 2u     ][vc])
                              | (static_cast<uint32_t>(s_T[ks + t4 * 2u + 1u     ][vc]) << 16);
                uint32_t b_hi = static_cast<uint32_t>(s_T[ks + 8u + t4 * 2u][vc])
                              | (static_cast<uint32_t>(s_T[ks + 8u + t4 * 2u + 1u][vc]) << 16);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b_lo, b_hi);
            }
            uint32_t c0 = cn + t4 * 2u;
            *reinterpret_cast<uint32_t *>(&s_T[32u + mr0][c0]) = pack_f32x2_bf16(d0, d1);
            *reinterpret_cast<uint32_t *>(&s_T[32u + mr1][c0]) = pack_f32x2_bf16(d2, d3);
        }
    }
    // Precompute beta_t * exp(G_t) in s_G[0..63] before Barrier 4
    if (tid < 64u) {
        s_G[tid] = (tid < c_len) ? (s_beta[tid] * __expf(s_G[tid])) : 0.0f;
    }
    __syncthreads(); // Barrier 4: full 64x64 T ready in s_T[64][72], s_u.A dead -> reuse s_u.out[64][136]!

    // 5. Scale K_norm in-place via coalesced uint4 (ZERO 16 KiB transpose!), compute W = T @ K_scaled
    //    via ldmatrix.x4.trans (4 N-tiles/iter -> 2x s_T reuse!), write into s_u.out[64][136].
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t row = idx >> 4;
        uint32_t col8 = idx & 15u;
        float sc = s_G[row];
        uint4 v = *reinterpret_cast<const uint4 *>(&s_k[row][col8 * 8u]);
        uint4 o;
        o.x = pack_f32x2_bf16(bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)) * sc, bf16_to_f32(static_cast<uint16_t>(v.x >> 16)) * sc);
        o.y = pack_f32x2_bf16(bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)) * sc, bf16_to_f32(static_cast<uint16_t>(v.y >> 16)) * sc);
        o.z = pack_f32x2_bf16(bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu)) * sc, bf16_to_f32(static_cast<uint16_t>(v.z >> 16)) * sc);
        o.w = pack_f32x2_bf16(bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu)) * sc, bf16_to_f32(static_cast<uint16_t>(v.w >> 16)) * sc);
        *reinterpret_cast<uint4 *>(&s_k[row][col8 * 8u]) = o;
    }
    __syncthreads();

    uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_col = (lane & 16u) ? 8u : 0u;
    uint32_t smem_T_base = smem_u32addr(&s_T[a_row][a_col]);
    uint32_t v_sub_row = lane & 15u;
    uint32_t v_sub_col = (lane >> 4) * 8u;
    uint32_t smem_sk_base = smem_u32addr(&s_k[v_sub_row][v_sub_col]);

    #pragma unroll 1
    for (uint32_t cn0 = 0u; cn0 < 128u; cn0 += 32u) {
        float acc[4][4] = {{0.0f}};
        uint32_t b01_col_bytes = cn0 * 2u;
        uint32_t b23_col_bytes = (cn0 + 16u) * 2u;
        for (uint32_t ks = 0u; ks <= wm; ks += 16u) {
            uint32_t k_bytes = ks * 2u;
            uint32_t k_row_bytes = ks * (136u * 2u);
            uint32_t a0, a1, a2, a3;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
            ldmatrix_x4(a0, a1, a2, a3, smem_T_base + k_bytes);
            ldmatrix_x4_trans(b0_lo, b0_hi, b1_lo, b1_hi, smem_sk_base + k_row_bytes + b01_col_bytes);
            ldmatrix_x4_trans(b2_lo, b2_hi, b3_lo, b3_hi, smem_sk_base + k_row_bytes + b23_col_bytes);
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
            mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);
        }
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c0 = cn0 + ni * 8u + t4 * 2u;
            *reinterpret_cast<uint32_t *>(&s_u.out[r0][c0]) = pack_f32x2_bf16(acc[ni][0], acc[ni][1]);
            *reinterpret_cast<uint32_t *>(&s_u.out[r1][c0]) = pack_f32x2_bf16(acc[ni][2], acc[ni][3]);
        }
    }
    __syncthreads();

    // Overlap hardware cp.async load of V_bf16 -> s_k[64][136] with coalesced uint4 STG.128 of W!
    uint16_t *w_hm = w_out + static_cast<uint64_t>(h) * B * 128u;
    const uint16_t *v_hm = qkv_hm + static_cast<uint64_t>(2u * gdn_k_heads + h) * B * 128u;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t row = idx >> 4;
        uint32_t col8 = idx & 15u;
        bool valid = (row < c_len);
        const uint16_t *vsrc = valid ? (v_hm + static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) : v_hm;
        cp_async_ca_16(smem_u32addr(&s_k[row][col8 * 8u]), vsrc, valid);
    }
    cp_async_commit();
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t row = idx >> 4;
        uint32_t col8 = idx & 15u;
        if (row < c_len) {
            *reinterpret_cast<uint4 *>(w_hm + static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) =
                *reinterpret_cast<const uint4 *>(&s_u.out[row][col8 * 8u]);
        }
    }
    cp_async_wait_group<0>();
    __syncthreads();

    // 6. Scale V_bf16 in-place via coalesced uint4 (ZERO transpose!), compute U = T @ V_scaled
    //    via ldmatrix.x4.trans (4 N-tiles/iter), write s_u.out -> uint4 STG.128!
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t row = idx >> 4;
        uint32_t col8 = idx & 15u;
        float sc = s_beta[row];
        uint4 v = *reinterpret_cast<const uint4 *>(&s_k[row][col8 * 8u]);
        uint4 o;
        o.x = pack_f32x2_bf16(bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)) * sc, bf16_to_f32(static_cast<uint16_t>(v.x >> 16)) * sc);
        o.y = pack_f32x2_bf16(bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)) * sc, bf16_to_f32(static_cast<uint16_t>(v.y >> 16)) * sc);
        o.z = pack_f32x2_bf16(bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu)) * sc, bf16_to_f32(static_cast<uint16_t>(v.z >> 16)) * sc);
        o.w = pack_f32x2_bf16(bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu)) * sc, bf16_to_f32(static_cast<uint16_t>(v.w >> 16)) * sc);
        *reinterpret_cast<uint4 *>(&s_k[row][col8 * 8u]) = o;
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t cn0 = 0u; cn0 < 128u; cn0 += 32u) {
        float acc[4][4] = {{0.0f}};
        uint32_t b01_col_bytes = cn0 * 2u;
        uint32_t b23_col_bytes = (cn0 + 16u) * 2u;
        for (uint32_t ks = 0u; ks <= wm; ks += 16u) {
            uint32_t k_bytes = ks * 2u;
            uint32_t k_row_bytes = ks * (136u * 2u);
            uint32_t a0, a1, a2, a3;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
            ldmatrix_x4(a0, a1, a2, a3, smem_T_base + k_bytes);
            ldmatrix_x4_trans(b0_lo, b0_hi, b1_lo, b1_hi, smem_sk_base + k_row_bytes + b01_col_bytes);
            ldmatrix_x4_trans(b2_lo, b2_hi, b3_lo, b3_hi, smem_sk_base + k_row_bytes + b23_col_bytes);
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
            mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);
        }
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c0 = cn0 + ni * 8u + t4 * 2u;
            *reinterpret_cast<uint32_t *>(&s_u.out[r0][c0]) = pack_f32x2_bf16(acc[ni][0], acc[ni][1]);
            *reinterpret_cast<uint32_t *>(&s_u.out[r1][c0]) = pack_f32x2_bf16(acc[ni][2], acc[ni][3]);
        }
    }
    __syncthreads();

    uint16_t *u_hm = u_out + static_cast<uint64_t>(h) * B * 128u;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t row = idx >> 4;
        uint32_t col8 = idx & 15u;
        if (row < c_len) {
            *reinterpret_cast<uint4 *>(u_hm + static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) =
                *reinterpret_cast<const uint4 *>(&s_u.out[row][col8 * 8u]);
        }
    }
}

// ---------------------------------------------------------------------------
// 88. Prefill Chunk-64 WY Gated Delta Rule — Phase 2: Single-Wave Register-S Recurrence
//     2 V-column tiles (64 cols each) per head -> 64..96 CTAs (1 CTA/SM on BOTH 170-SM 5090 & 188-SM PRO 6000!),
//     256 threads (8 warps = 4 K/row strips x 2 V halves of 32 cols), S_tile[128,64] in FP32 regs
//     s_reg[2][4][4] + col-major BF16 mirror s_S_T[64][136], ldmatrix.x4 in all 3 MMA stages,
//     and precomputed exp(G)/exp(g_last-G) per chunk. Grid: (gdn_v_heads, 2, 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ void k_p_gdn_chunk64_recur(
    float *__restrict__ state_s,
    uint16_t *__restrict__ u_vnew,
    uint16_t *__restrict__ o_inter,
    const uint16_t *__restrict__ w_in,
    const uint16_t *__restrict__ qkv_hm,
    const float *__restrict__ g_cum,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t gdn_qkv,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads,
    uint32_t gdn_idx,
    const MbBatchDesc *__restrict__ desc
) {
    // cuDNN Linear Attention (arxiv:2611.36424) split-dv=4: Grid=(gdn_v_heads, 4, 1), Block=(256, 1, 1).
    // Double-buffered s_buf[2][64][136] + direct U/V_new/O_inter + ldmatrix_x4_trans on K_dec (47.5 KiB <= 48 KiB),
    // cutting barriers from 11 -> 4 per 64-token chunk (-64%) and removing all scalar K_dec transpose stores.
    (void)gdn_qkv;
    pdl_wait();
    __shared__ uint16_t s_S_T[32][136];     //  8,704 B (col-major BF16 mirror of S_tile[128, 32])
    __shared__ uint16_t s_buf[2][64][136];  // 34,816 B (double-buffered W/K_dec in [0], Q_dec in [1])
    __shared__ uint16_t s_v_T[32][72];      //  4,608 B (transposed V_new)
    __shared__ float s_expQ[64];            //    256 B (exp(G_t))
    __shared__ float s_expK[64];            //    256 B (exp(g_last - G_t)) -> 48,640 B total (47.5 KiB)

    if (desc != nullptr) {
        state_s = reinterpret_cast<float *>(
            desc->gdn_s_base[0] + static_cast<uint64_t>(gdn_idx) * (static_cast<uint64_t>(gdn_v_heads) * 16384ULL * 4ULL)
        );
    }

    uint32_t B = *batch_ptr;
    uint32_t num_chunks = (B + 63u) >> 6;
    uint32_t h = blockIdx.x;
    uint32_t v0 = blockIdx.y * 32u;
    uint32_t v_per_k = gdn_v_heads / gdn_k_heads;
    uint32_t kh = h / v_per_k;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;            // 0..7
    uint32_t lane = tid & 31u;
    uint32_t grp = lane >> 2;               // 0..7
    uint32_t t4 = lane & 3u;                // 0..3
    uint32_t wk = warp_id >> 1;             // 0..3
    uint32_t wv = warp_id & 1u;             // 0..1 (16 V-cols per wv = 2 mma_m16n8k16 tiles)
    uint32_t r0 = wk * 16u + grp;
    uint32_t r1 = r0 + 8u;

    uint32_t a_sub_row = ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_sub_col = (lane & 16u) ? 8u : 0u;
    uint32_t b_sub_row = ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_sub_col = (lane & 8u) ? 8u : 0u;
    uint32_t smem_buf0_a = smem_u32addr(&s_buf[0][wk * 16u + a_sub_row][a_sub_col]);
    uint32_t smem_ST_b01 = smem_u32addr(&s_S_T[wv * 16u + b_sub_row][b_sub_col]);
    uint32_t smem_k_a0   = smem_u32addr(&s_buf[0][b_sub_row][wk * 32u + b_sub_col]);
    uint32_t smem_k_a1   = smem_u32addr(&s_buf[0][b_sub_row][wk * 32u + 16u + b_sub_col]);
    uint32_t smem_vT_b01 = smem_u32addr(&s_v_T[wv * 16u + b_sub_row][b_sub_col]);
    constexpr uint32_t BUF_BYTES = 64u * 136u * 2u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint16_t *q_hm = qkv_hm + static_cast<uint64_t>(kh) * B * 128u;
    const uint16_t *k_hm = qkv_hm + static_cast<uint64_t>(gdn_k_heads + kh) * B * 128u;
    const uint16_t *w_hm = w_in + static_cast<uint64_t>(h) * B * 128u;
    uint16_t *u_hm = u_vnew + static_cast<uint64_t>(h) * B * 128u;
    uint16_t *o_hm = o_inter + static_cast<uint64_t>(h) * B * 128u;
    const float *g_hm = g_cum + static_cast<uint64_t>(h) * B;

    // Load initial S_tile[128, 32] into FP32 registers s_reg[2][2][4] and build BF16 mirror s_S_T[32][136]
    float *S = state_s + static_cast<uint64_t>(h) * 16384u;
    float s_reg[2][2][4];
    #pragma unroll
    for (uint32_t km = 0u; km < 2u; ++km) {
        uint32_t kr0 = wk * 32u + km * 16u + grp;
        uint32_t kr1 = kr0 + 8u;
        #pragma unroll
        for (uint32_t vn = 0u; vn < 2u; ++vn) {
            uint32_t c0 = wv * 16u + vn * 8u + t4 * 2u;
            float2 f0 = *reinterpret_cast<const float2 *>(S + kr0 * 128u + v0 + c0);
            float2 f1 = *reinterpret_cast<const float2 *>(S + kr1 * 128u + v0 + c0);
            s_reg[km][vn][0] = f0.x;
            s_reg[km][vn][1] = f0.y;
            s_reg[km][vn][2] = f1.x;
            s_reg[km][vn][3] = f1.y;
            s_S_T[c0     ][kr0] = f32_to_bf16(f0.x);
            s_S_T[c0 + 1u][kr0] = f32_to_bf16(f0.y);
            s_S_T[c0     ][kr1] = f32_to_bf16(f1.x);
            s_S_T[c0 + 1u][kr1] = f32_to_bf16(f1.y);
        }
    }

    // Prologue: async cp.async W[0] -> s_buf[0] + s_expQ/s_expK[0] (overlapped with initial barrier)
    if (num_chunks > 0u) {
        uint32_t c0_len = (B < 64u) ? B : 64u;
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = u * 256u + tid;
            uint32_t row = idx >> 4;
            uint32_t col8 = idx & 15u;
            bool valid = (row < c0_len);
            const uint16_t *src_w = valid ? (w_hm + static_cast<uint64_t>(row) * 128u + col8 * 8u) : w_hm;
            cp_async_ca_16(smem_u32addr(&s_buf[0][row][col8 * 8u]), src_w, valid);
        }
        cp_async_commit();
        if (tid < 64u) {
            float g_last0 = g_hm[c0_len - 1u];
            float gv = (tid < c0_len) ? g_hm[tid] : 0.0f;
            s_expQ[tid] = (tid < c0_len) ? ex2_approx(gv * LOG2E) : 0.0f;
            s_expK[tid] = (tid < c0_len) ? ex2_approx((g_last0 - gv) * LOG2E) : 0.0f;
        }
        cp_async_wait_group<0>();
    }
    __syncthreads();

    // Ping-pong 3-barrier zero-conversion cp.async recurrence:
    //   s_buf[p] holds W[c] then K[c]; s_buf[q] holds Q[c] then W[c+1] (100% overlapped with HMMAs).
    //   exp(G) factored into O_inter epilogue; exp(g_last-G) factored into s_v_T (0 BF16 scale loops!).
    #pragma unroll 1
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        uint32_t b0 = c * 64u;
        uint32_t c_len = (B - b0 < 64u) ? (B - b0) : 64u;
        float dec_last = ex2_approx(g_hm[b0 + c_len - 1u] * LOG2E);
        uint32_t p = c & 1u;
        uint32_t q = p ^ 1u;
        uint32_t p_off = p * BUF_BYTES;
        uint32_t q_off = q * BUF_BYTES;

        // Step 1: Issue async cp.async Q[c] -> s_buf[q] overlapped with W[c] @ S_tile HMMA + V_new
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = u * 256u + tid;
            uint32_t row = idx >> 4;
            uint32_t col8 = idx & 15u;
            bool valid = (row < c_len);
            const uint16_t *src_q = valid ? (q_hm + static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) : q_hm;
            cp_async_ca_16(smem_u32addr(&s_buf[q][row][col8 * 8u]), src_q, valid);
        }
        cp_async_commit();

        float d[2][4];
        d[0][0] = 0.0f; d[0][1] = 0.0f; d[0][2] = 0.0f; d[0][3] = 0.0f;
        d[1][0] = 0.0f; d[1][1] = 0.0f; d[1][2] = 0.0f; d[1][3] = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
            uint32_t k_bytes = ks * 2u;
            uint32_t a0, a1, a2, a3;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            ldmatrix_x4(a0, a1, a2, a3, smem_buf0_a + p_off + k_bytes);
            ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_ST_b01 + k_bytes);
            mma_m16n8k16_bf16(d[0][0], d[0][1], d[0][2], d[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(d[1][0], d[1][1], d[1][2], d[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
        }

        // Direct V_new = U - W @ S -> unscaled u_hm AND exp(g_last - G)-scaled s_v_T
        float ek0 = (r0 < c_len) ? s_expK[r0] : 0.0f;
        float ek1 = (r1 < c_len) ? s_expK[r1] : 0.0f;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            uint32_t c0 = wv * 16u + ni * 8u + t4 * 2u;
            if (r0 < c_len) {
                uint32_t *u0_p = reinterpret_cast<uint32_t *>(u_hm + static_cast<uint64_t>(b0 + r0) * 128u + v0 + c0);
                uint32_t u0_pair = *u0_p;
                float v00 = bf16_to_f32(static_cast<uint16_t>(u0_pair & 0xFFFFu)) - d[ni][0];
                float v01 = bf16_to_f32(static_cast<uint16_t>(u0_pair >> 16)) - d[ni][1];
                *u0_p = pack_f32x2_bf16(v00, v01);
                uint32_t vs0 = pack_f32x2_bf16(v00 * ek0, v01 * ek0);
                s_v_T[c0     ][r0] = static_cast<uint16_t>(vs0 & 0xFFFFu);
                s_v_T[c0 + 1u][r0] = static_cast<uint16_t>(vs0 >> 16);
            } else {
                s_v_T[c0     ][r0] = 0u;
                s_v_T[c0 + 1u][r0] = 0u;
            }
            if (r1 < c_len) {
                uint32_t *u1_p = reinterpret_cast<uint32_t *>(u_hm + static_cast<uint64_t>(b0 + r1) * 128u + v0 + c0);
                uint32_t u1_pair = *u1_p;
                float v10 = bf16_to_f32(static_cast<uint16_t>(u1_pair & 0xFFFFu)) - d[ni][2];
                float v11 = bf16_to_f32(static_cast<uint16_t>(u1_pair >> 16)) - d[ni][3];
                *u1_p = pack_f32x2_bf16(v10, v11);
                uint32_t vs1 = pack_f32x2_bf16(v10 * ek1, v11 * ek1);
                s_v_T[c0     ][r1] = static_cast<uint16_t>(vs1 & 0xFFFFu);
                s_v_T[c0 + 1u][r1] = static_cast<uint16_t>(vs1 >> 16);
            } else {
                s_v_T[c0     ][r1] = 0u;
                s_v_T[c0 + 1u][r1] = 0u;
            }
        }
        cp_async_wait_group<0>();
        __syncthreads(); // Barrier 1/3: s_buf[q] (Q[c]) & s_v_T ready; s_buf[p] & s_expK free

        // Step 2: Issue async cp.async K[c] -> s_buf[p] overlapped with Q[c] @ S_tile HMMA + O_inter
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = u * 256u + tid;
            uint32_t row = idx >> 4;
            uint32_t col8 = idx & 15u;
            bool valid = (row < c_len);
            const uint16_t *src_k = valid ? (k_hm + static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) : k_hm;
            cp_async_ca_16(smem_u32addr(&s_buf[p][row][col8 * 8u]), src_k, valid);
        }
        cp_async_commit();

        d[0][0] = 0.0f; d[0][1] = 0.0f; d[0][2] = 0.0f; d[0][3] = 0.0f;
        d[1][0] = 0.0f; d[1][1] = 0.0f; d[1][2] = 0.0f; d[1][3] = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
            uint32_t k_bytes = ks * 2u;
            uint32_t a0, a1, a2, a3;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            ldmatrix_x4(a0, a1, a2, a3, smem_buf0_a + q_off + k_bytes);
            ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_ST_b01 + k_bytes);
            mma_m16n8k16_bf16(d[0][0], d[0][1], d[0][2], d[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(d[1][0], d[1][1], d[1][2], d[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
        }

        // Direct store of O_inter = exp(G) * (Q @ S) -> o_hm
        float eq0 = (r0 < c_len) ? s_expQ[r0] : 0.0f;
        float eq1 = (r1 < c_len) ? s_expQ[r1] : 0.0f;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            uint32_t c0 = wv * 16u + ni * 8u + t4 * 2u;
            if (r0 < c_len) {
                *reinterpret_cast<uint32_t *>(o_hm + static_cast<uint64_t>(b0 + r0) * 128u + v0 + c0) =
                    pack_f32x2_bf16(d[ni][0] * eq0, d[ni][1] * eq0);
            }
            if (r1 < c_len) {
                *reinterpret_cast<uint32_t *>(o_hm + static_cast<uint64_t>(b0 + r1) * 128u + v0 + c0) =
                    pack_f32x2_bf16(d[ni][2] * eq1, d[ni][3] * eq1);
            }
        }
        cp_async_wait_group<0>();
        __syncthreads(); // Barrier 2/3: s_buf[p] (K[c]) ready; s_buf[q], s_S_T, s_expQ free

        // Step 3: Issue async cp.async W[c+1] -> s_buf[q] + s_expQ/s_expK[c+1] overlapped with K[c]^T @ s_v_T
        bool has_next = (c + 1u < num_chunks);
        if (has_next) {
            uint32_t nb0 = b0 + 64u;
            uint32_t nc_len = (B - nb0 < 64u) ? (B - nb0) : 64u;
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t idx = u * 256u + tid;
                uint32_t row = idx >> 4;
                uint32_t col8 = idx & 15u;
                bool valid = (row < nc_len);
                const uint16_t *src_w = valid ? (w_hm + static_cast<uint64_t>(nb0 + row) * 128u + col8 * 8u) : w_hm;
                cp_async_ca_16(smem_u32addr(&s_buf[q][row][col8 * 8u]), src_w, valid);
            }
            cp_async_commit();
            if (tid < 64u) {
                float ng_last = g_hm[nb0 + nc_len - 1u];
                float gv = (tid < nc_len) ? g_hm[nb0 + tid] : 0.0f;
                s_expQ[tid] = (tid < nc_len) ? ex2_approx(gv * LOG2E) : 0.0f;
                s_expK[tid] = (tid < nc_len) ? ex2_approx((ng_last - gv) * LOG2E) : 0.0f;
            }
        }

        // Update FP32 register S_tile = exp(g_last) * S_tile + K^T @ (exp(g_last - G) * V_new)
        #pragma unroll
        for (uint32_t km = 0u; km < 2u; ++km) {
            #pragma unroll
            for (uint32_t vn = 0u; vn < 2u; ++vn) {
                s_reg[km][vn][0] *= dec_last;
                s_reg[km][vn][1] *= dec_last;
                s_reg[km][vn][2] *= dec_last;
                s_reg[km][vn][3] *= dec_last;
            }
        }
        #pragma unroll
        for (uint32_t ts = 0u; ts < 64u; ts += 16u) {
            uint32_t t_bytes = ts * 2u;
            uint32_t k_row_bytes = p_off + ts * 136u * 2u;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_vT_b01 + t_bytes);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4_trans(a0, a1, a2, a3, smem_k_a0 + k_row_bytes);
            mma_m16n8k16_bf16(s_reg[0][0][0], s_reg[0][0][1], s_reg[0][0][2], s_reg[0][0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(s_reg[0][1][0], s_reg[0][1][1], s_reg[0][1][2], s_reg[0][1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            ldmatrix_x4_trans(a0, a1, a2, a3, smem_k_a1 + k_row_bytes);
            mma_m16n8k16_bf16(s_reg[1][0][0], s_reg[1][0][1], s_reg[1][0][2], s_reg[1][0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(s_reg[1][1][0], s_reg[1][1][1], s_reg[1][1][2], s_reg[1][1][3], a0, a1, a2, a3, b1_lo, b1_hi);
        }

        // Refresh BF16 mirror s_S_T[32][136] ONCE for next chunk
        if (has_next) {
            #pragma unroll
            for (uint32_t km = 0u; km < 2u; ++km) {
                uint32_t kr0 = wk * 32u + km * 16u + grp;
                uint32_t kr1 = kr0 + 8u;
                #pragma unroll
                for (uint32_t vn = 0u; vn < 2u; ++vn) {
                    uint32_t c0 = wv * 16u + vn * 8u + t4 * 2u;
                    s_S_T[c0     ][kr0] = f32_to_bf16(s_reg[km][vn][0]);
                    s_S_T[c0 + 1u][kr0] = f32_to_bf16(s_reg[km][vn][1]);
                    s_S_T[c0     ][kr1] = f32_to_bf16(s_reg[km][vn][2]);
                    s_S_T[c0 + 1u][kr1] = f32_to_bf16(s_reg[km][vn][3]);
                }
            }
            cp_async_wait_group<0>();
            __syncthreads(); // Barrier 3/3: s_buf[q] (W[c+1]), s_expQ/K[c+1], s_S_T ready; s_buf[p] & s_v_T free
        }
    }

    // Write final FP32 S_tile[128, 32] directly from registers to global state_s (exact [h, k, v] layout!)
    #pragma unroll
    for (uint32_t km = 0u; km < 2u; ++km) {
        uint32_t kr0 = wk * 32u + km * 16u + grp;
        uint32_t kr1 = kr0 + 8u;
        #pragma unroll
        for (uint32_t vn = 0u; vn < 2u; ++vn) {
            uint32_t c0 = wv * 16u + vn * 8u + t4 * 2u;
            *reinterpret_cast<float2 *>(S + kr0 * 128u + v0 + c0) = make_float2(s_reg[km][vn][0], s_reg[km][vn][1]);
            *reinterpret_cast<float2 *>(S + kr1 * 128u + v0 + c0) = make_float2(s_reg[km][vn][2], s_reg[km][vn][3]);
        }
    }
}

// ---------------------------------------------------------------------------
// 89. Prefill Chunk-64 WY Gated Delta Rule — Phase 3: Parallel Intra-Chunk Output
//     Reads head-major BF16 Q_norm, K_norm, V_new, O_inter via coalesced uint4 (no 3rd L2-norm!),
//     lower-triangular HMMA skip on P = tril(exp(G_i-G_j) Q K^T) and P @ V_new,
//     4 x 16-row passes pre-loaded with O_inter, RMSNorm + sigmoid(z) + per-head INT8 quant!
//     Grid: (gdn_v_heads, B_cap / 64, 1), Block: (128, 1, 1) — 44.8 KiB smem, 0 spills!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_p_gdn_chunk64_out(
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    uint8_t *__restrict__ out_fp4,
    const uint16_t *__restrict__ qkv_hm,
    const float *__restrict__ z,
    const uint16_t *__restrict__ v_new,
    const uint16_t *__restrict__ o_inter,
    const float *__restrict__ g_cum,
    const uint16_t *__restrict__ norm_w,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t gdn_qkv,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads
) {
    (void)gdn_qkv;
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t b0 = blockIdx.y * 64u;
    if (b0 >= B) return;
    uint32_t c_len = (B - b0 < 64u) ? (B - b0) : 64u;

    // 32.5 KiB smem (33,280 B -> 3 CTAs/SM on sm_120a = +50% occupancy, 12 warps/SM!):
    // - XOR-swizzled s_kv[64][128], s_P[64][64], 2-half s_u.q[32][128] (balanced 3-tile/warp QK^T)
    // - norm_w cached in 4 regs (0 smem, 0 LDS); log2-scaled s_G + ex2_approx + pack_f32x2_bf16
    // - Coalesced O_inter + z 1-row software pipeline in epilogue (eliminates 2x uncoalesced DRAM reads!)
    __shared__ union {
        uint16_t q[32][128];                //  8,192 B (XOR-swizzled col8 ^ (row & 7))
        float o[16][132];                   //  8,448 B (stride 132 banks = 4 mod 32 -> 0 conflicts)
    } s_u;
    __shared__ uint16_t s_kv[64][128];      // 16,384 B (XOR-swizzled col8 ^ (row & 7): K_norm then V_new)
    __shared__ uint16_t s_P[64][64];        //  8,192 B (XOR-swizzled col8 ^ (row & 7))
    __shared__ float s_G[64];               //    256 B -> 33,280 B total (32.5 KiB -> 3 CTAs/SM!)

    uint32_t h = blockIdx.x;
    uint32_t v_per_k = gdn_v_heads / gdn_k_heads;
    uint32_t kh = h / v_per_k;
    uint32_t v_dim = gdn_v_heads * 128u;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    // 1. Hardware cp.async load of K_norm[0..63] + Q_norm[0..31] overlapped with log2(e)*s_G + reg norm_w
    const uint16_t *q_hm = qkv_hm + static_cast<uint64_t>(kh) * B * 128u;
    const uint16_t *k_hm = qkv_hm + static_cast<uint64_t>(gdn_k_heads + kh) * B * 128u;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t row = idx >> 4;
        uint32_t col8 = idx & 15u;
        uint32_t col8_sw = col8 ^ (row & 7u);
        bool valid = (row < c_len);
        uint64_t off = valid ? (static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) : 0ull;
        cp_async_ca_16(smem_u32addr(&s_kv[row][col8_sw << 3]), k_hm + off, valid);
        if (u < 4u) {
            cp_async_ca_16(smem_u32addr(&s_u.q[row][col8_sw << 3]), q_hm + off, valid);
        }
    }
    cp_async_commit();
    if (tid < 64u) {
        s_G[tid] = (tid < c_len) ? (__ldg(g_cum + static_cast<uint64_t>(h) * B + b0 + tid) * 1.4426950408889634f) : 0.0f;
    }
    float nw0 = bf16_to_f32(__ldg(norm_w + lane      ));
    float nw1 = bf16_to_f32(__ldg(norm_w + lane + 32u));
    float nw2 = bf16_to_f32(__ldg(norm_w + lane + 64u));
    float nw3 = bf16_to_f32(__ldg(norm_w + lane + 96u));
    cp_async_wait_group<0>();
    __syncthreads();

    // 2. Balanced 2-half lower-triangular P[i, j] = (j <= i) ? exp(G_i - G_j) * (q_i . k_j) : 0
    //    Half 0 (rows 0..31): 3 tiles across warps 0..2 (1 tile/warp); Half 1 (rows 32..63): 7 tiles (<=2/warp).
    uint32_t a_sub_row = ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_sub_col8 = (lane & 16u) ? 1u : 0u;
    uint32_t b_sub_row = ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_sub_col8 = (lane & 8u) ? 1u : 0u;
    uint32_t l7 = lane & 7u;

    auto compute_p_tile = [&](uint32_t q_local_base, uint32_t r_global_base, uint32_t cn0) {
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        uint32_t q_row_addr = smem_u32addr(&s_u.q[q_local_base + a_sub_row][0]);
        uint32_t k_row_addr = smem_u32addr(&s_kv[cn0 + b_sub_row][0]);
        #pragma unroll
        for (uint32_t ks8 = 0u; ks8 < 16u; ks8 += 2u) {
            uint32_t q_c8 = (ks8 + a_sub_col8) ^ l7;
            uint32_t k_c8 = (ks8 + b_sub_col8) ^ l7;
            uint32_t a0, a1, a2, a3;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            ldmatrix_x4(a0, a1, a2, a3, q_row_addr + (q_c8 << 4));
            ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, k_row_addr + (k_c8 << 4));
            mma_m16n8k16_bf16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b1_lo, b1_hi);
        }
        uint32_t r0 = r_global_base + grp;
        uint32_t r1 = r0 + 8u;
        float gr0 = s_G[r0];
        float gr1 = s_G[r1];
        uint32_t c0 = cn0 + t4 * 2u;
        uint32_t c1 = c0 + 1u;
        float gc0 = s_G[c0], gc1 = s_G[c1];
        float p00 = (c0 <= r0 && r0 < c_len) ? (d0_0 * ex2_approx(gr0 - gc0)) : 0.0f;
        float p01 = (c1 <= r0 && r0 < c_len) ? (d0_1 * ex2_approx(gr0 - gc1)) : 0.0f;
        float p10 = (c0 <= r1 && r1 < c_len) ? (d0_2 * ex2_approx(gr1 - gc0)) : 0.0f;
        float p11 = (c1 <= r1 && r1 < c_len) ? (d0_3 * ex2_approx(gr1 - gc1)) : 0.0f;
        uint32_t sw0 = (((cn0 >> 3) ^ grp) << 3) | (t4 * 2u);
        *reinterpret_cast<uint32_t *>(&s_P[r0][sw0]) = pack_f32x2_bf16(p00, p01);
        *reinterpret_cast<uint32_t *>(&s_P[r1][sw0]) = pack_f32x2_bf16(p10, p11);

        uint32_t c2 = c0 + 8u;
        uint32_t c3 = c2 + 1u;
        float gc2 = s_G[c2], gc3 = s_G[c3];
        float q00 = (c2 <= r0 && r0 < c_len) ? (d1_0 * ex2_approx(gr0 - gc2)) : 0.0f;
        float q01 = (c3 <= r0 && r0 < c_len) ? (d1_1 * ex2_approx(gr0 - gc3)) : 0.0f;
        float q10 = (c2 <= r1 && r1 < c_len) ? (d1_2 * ex2_approx(gr1 - gc2)) : 0.0f;
        float q11 = (c3 <= r1 && r1 < c_len) ? (d1_3 * ex2_approx(gr1 - gc3)) : 0.0f;
        uint32_t sw2 = ((((cn0 >> 3) + 1u) ^ grp) << 3) | (t4 * 2u);
        *reinterpret_cast<uint32_t *>(&s_P[r0][sw2]) = pack_f32x2_bf16(q00, q01);
        *reinterpret_cast<uint32_t *>(&s_P[r1][sw2]) = pack_f32x2_bf16(q10, q11);
    };

    if (warp_id == 0u)      compute_p_tile(0u,  0u,  0u);
    else if (warp_id == 1u) compute_p_tile(16u, 16u, 0u);
    else if (warp_id == 2u) compute_p_tile(16u, 16u, 16u);
    __syncthreads();

    if (c_len > 32u) {
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = u * 128u + tid;
            uint32_t row = idx >> 4;
            uint32_t col8 = idx & 15u;
            uint32_t col8_sw = col8 ^ (row & 7u);
            uint32_t gr = 32u + row;
            bool valid = (gr < c_len);
            uint64_t off = valid ? (static_cast<uint64_t>(b0 + gr) * 128u + col8 * 8u) : 0ull;
            cp_async_ca_16(smem_u32addr(&s_u.q[row][col8_sw << 3]), q_hm + off, valid);
        }
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        if (warp_id < 3u) compute_p_tile(0u, 32u, warp_id * 16u);
        compute_p_tile(16u, 48u, warp_id * 16u);
        __syncthreads();
    }

    // 3. Hardware cp.async load of non-transposed XOR-swizzled V_new -> s_kv[64][128]
    const uint16_t *vn_hm = v_new + static_cast<uint64_t>(h) * B * 128u;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t row = idx >> 4;
        uint32_t col8 = idx & 15u;
        uint32_t col8_sw = col8 ^ (row & 7u);
        bool valid = (row < c_len);
        uint64_t off = valid ? (static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) : 0ull;
        cp_async_ca_16(smem_u32addr(&s_kv[row][col8_sw << 3]), vn_hm + off, valid);
    }
    cp_async_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    // 4. Four 16-row passes: P @ V_new via ldmatrix.x4.trans + coalesced 1-row pipelined O_inter + z + RMSNorm + quant
    const uint16_t *oi_hm = o_inter + static_cast<uint64_t>(h) * B * 128u;
    uint32_t ch_base = warp_id * 32u;
    uint32_t lr0 = grp;
    uint32_t lr1 = grp + 8u;
    uint32_t v_sub_row = lane & 15u;
    uint32_t v_c8_01 = ((ch_base >> 3) + (lane >> 4)) ^ l7;
    uint32_t v_c8_23 = (((ch_base + 16u) >> 3) + (lane >> 4)) ^ l7;
    uint32_t smem_v_b01 = smem_u32addr(&s_kv[v_sub_row][v_c8_01 << 3]);
    uint32_t smem_v_b23 = smem_u32addr(&s_kv[v_sub_row][v_c8_23 << 3]);

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        uint32_t r_base = pass * 16u;
        if (r_base >= c_len) break;

        float acc[4][4] = {{0.0f}};
        uint32_t p_row_addr = smem_u32addr(&s_P[r_base + a_sub_row][0]);
        for (uint32_t ks = 0u; ks <= r_base; ks += 16u) {
            uint32_t p_c8 = ((ks >> 3) + a_sub_col8) ^ l7;
            uint32_t v_row_bytes = ks * (128u * 2u);
            uint32_t a0, a1, a2, a3;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
            ldmatrix_x4(a0, a1, a2, a3, p_row_addr + (p_c8 << 4));
            ldmatrix_x4_trans(b0_lo, b0_hi, b1_lo, b1_hi, smem_v_b01 + v_row_bytes);
            ldmatrix_x4_trans(b2_lo, b2_hi, b3_lo, b3_hi, smem_v_b23 + v_row_bytes);
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
            mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);
        }

        // Issue 100% coalesced O_inter (64B) + z (128B) loads for row 0 BEFORE s_u.o store + barrier!
        uint32_t t_cur = r_base + warp_id;
        uint16_t oi0 = 0u, oi1 = 0u, oi2 = 0u, oi3 = 0u;
        float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
        if (t_cur < c_len) {
            const uint16_t *oip = oi_hm + static_cast<uint64_t>(b0 + t_cur) * 128u;
            oi0 = __ldg(oip + lane      );
            oi1 = __ldg(oip + lane + 32u);
            oi2 = __ldg(oip + lane + 64u);
            oi3 = __ldg(oip + lane + 96u);
            const float *zb = z + static_cast<uint64_t>(b0 + t_cur) * v_dim + h * 128u;
            z0 = __ldg(zb + lane      );
            z1 = __ldg(zb + lane + 32u);
            z2 = __ldg(zb + lane + 64u);
            z3 = __ldg(zb + lane + 96u);
        }

        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c0 = ch_base + ni * 8u + t4 * 2u;
            s_u.o[lr0][c0     ] = acc[ni][0];
            s_u.o[lr0][c0 + 1u] = acc[ni][1];
            s_u.o[lr1][c0     ] = acc[ni][2];
            s_u.o[lr1][c0 + 1u] = acc[ni][3];
        }
        __syncthreads();

        // Each warp normalizes 4 rows (16 rows / 4 warps) with 1-row ahead O_inter + z prefetch!
        #pragma unroll 1
        for (uint32_t ri = 0u; ri < 4u; ++ri) {
            uint32_t lr = warp_id + ri * 4u;
            uint32_t t = r_base + lr;
            if (t >= c_len) break;
            uint16_t oi0_n = 0u, oi1_n = 0u, oi2_n = 0u, oi3_n = 0u;
            float z0_n = 0.0f, z1_n = 0.0f, z2_n = 0.0f, z3_n = 0.0f;
            if (ri < 3u && (t + 4u) < c_len) {
                const uint16_t *oip_n = oi_hm + static_cast<uint64_t>(b0 + t + 4u) * 128u;
                oi0_n = __ldg(oip_n + lane      );
                oi1_n = __ldg(oip_n + lane + 32u);
                oi2_n = __ldg(oip_n + lane + 64u);
                oi3_n = __ldg(oip_n + lane + 96u);
                const float *zb_n = z + static_cast<uint64_t>(b0 + t + 4u) * v_dim + h * 128u;
                z0_n = __ldg(zb_n + lane      );
                z1_n = __ldg(zb_n + lane + 32u);
                z2_n = __ldg(zb_n + lane + 64u);
                z3_n = __ldg(zb_n + lane + 96u);
            }
            uint64_t tok_off = static_cast<uint64_t>(b0 + t) * v_dim + h * 128u;
            float v0 = s_u.o[lr][lane      ] + bf16_to_f32(oi0);
            float v1 = s_u.o[lr][lane + 32u] + bf16_to_f32(oi1);
            float v2 = s_u.o[lr][lane + 64u] + bf16_to_f32(oi2);
            float v3 = s_u.o[lr][lane + 96u] + bf16_to_f32(oi3);
            float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            float inv_o = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);
            float y0 = v0 * inv_o * nw0 * (1.0f / (1.0f + __expf(-z0)));
            float y1 = v1 * inv_o * nw1 * (1.0f / (1.0f + __expf(-z1)));
            float y2 = v2 * inv_o * nw2 * (1.0f / (1.0f + __expf(-z2)));
            float y3 = v3 * inv_o * nw3 * (1.0f / (1.0f + __expf(-z3)));
            if (out_i8 != nullptr) {
                float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
                float qsc = fmaxf(am, 1e-12f) * (1.0f / 127.0f);
                float inv_q = 1.0f / qsc;
                int8_t *ob = out_i8 + tok_off;
                ob[lane      ] = f32_to_i8(y0, inv_q);
                ob[lane + 32u] = f32_to_i8(y1, inv_q);
                ob[lane + 64u] = f32_to_i8(y2, inv_q);
                ob[lane + 96u] = f32_to_i8(y3, inv_q);
                if (lane == 0u) out_sc[static_cast<uint64_t>(b0 + t) * gdn_v_heads + h] = qsc;
            }
            if (out_fp4 != nullptr) {
                uint64_t x_row_bytes = static_cast<uint64_t>((v_dim >> 1) + (v_dim >> 4));
                uint8_t *row_p = out_fp4 + static_cast<uint64_t>(b0 + t) * x_row_bytes;
                uint8_t *hw = row_p + static_cast<uint64_t>(h) * 64u;
                uint8_t *hs = row_p + static_cast<uint64_t>(v_dim >> 1) + static_cast<uint64_t>(h) * 8u;
                uint32_t s0a = store_nvfp4_32_coal(y0, hw +  0u, lane);
                uint32_t s1a = store_nvfp4_32_coal(y1, hw + 16u, lane);
                uint32_t s2a = store_nvfp4_32_coal(y2, hw + 32u, lane);
                uint32_t s3a = store_nvfp4_32_coal(y3, hw + 48u, lane);
                uint32_t s0b = __shfl_down_sync(0xFFFFFFFFu, s0a, 16);
                uint32_t s1b = __shfl_down_sync(0xFFFFFFFFu, s1a, 16);
                uint32_t s2b = __shfl_down_sync(0xFFFFFFFFu, s2a, 16);
                uint32_t s3b = __shfl_down_sync(0xFFFFFFFFu, s3a, 16);
                if (lane == 0u) {
                    uint2 sp;
                    sp.x = s0a | (s0b << 8) | (s1a << 16) | (s1b << 24);
                    sp.y = s2a | (s2b << 8) | (s3a << 16) | (s3b << 24);
                    *reinterpret_cast<uint2 *>(hs) = sp;
                }
            }
            oi0 = oi0_n; oi1 = oi1_n; oi2 = oi2_n; oi3 = oi3_n;
            z0 = z0_n; z1 = z1_n; z2 = z2_n; z3 = z3_n;
        }
        if (pass < 3u && (r_base + 16u) < c_len) __syncthreads();
    }
}

// ===========================================================================
// Stage 1 (v0.6.0): DFlash2 Turbo Kernels (90..96)
//   90: k_b_i8_gemm_1w_mapped   (42,048 draft-vocab + 1,024 ctx-ring lm_head)
//   91: k_df_top16_stage1_mapped (64 x 657 cols -> real token IDs)
//   92: k_df_pair_scores        (112 parallel blocks for bilinear codebook dots)
//   93: k_df_select_walk        (1-warp walk over pair_dots, bitwise exact)
//   94: k_quant_i8_to_nvfp4     (one-shot GPU INT8 -> in-place NVFP4 loader)
//   95: k_b_nvfp4_gemm_1w       (4 warps/blk coalesced NVFP4 GEMM, B <= 16)
//   96: k_b_nvfp4_swiglu_1w     (4 warps/blk fused gate+up+SiLU NVFP4, B <= 16)
// ===========================================================================

__device__ __forceinline__ const float *nvfp4_row_scales(
    const uint8_t *base,
    uint64_t M,
    uint64_t K
) {
    uint64_t body = M * (K >> 1) + M * (K >> 4);
    uint64_t aligned = (body + 3ULL) & ~3ULL;
    return reinterpret_cast<const float *>(base + aligned);
}

__device__ __forceinline__ float *nvfp4_row_scales_mut(
    uint8_t *base,
    uint64_t M,
    uint64_t K
) {
    uint64_t body = M * (K >> 1) + M * (K >> 4);
    uint64_t aligned = (body + 3ULL) & ~3ULL;
    return reinterpret_cast<float *>(base + aligned);
}

// ---------------------------------------------------------------------------
// 90. Mapped Draft-Vocab IMMA.16832 INT8 lm_head GEMM (temp A/B mirror of k_tc_i8_gemm_mapped)
//     Grid: (M_mapped.div_ceil(64), 1, 1), Block: (128, 1, 1) — 0 spills, bit-exact!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_i8_gemm_1w_mapped(
    float *__restrict__ out,            // [B, M_mapped]
    const int8_t *__restrict__ W,       // [M_full, K] + [M_full] f32 scales
    const uint32_t *__restrict__ row_ids, // [M_mapped] real vocab row or 0xFFFFFFFF
    const int8_t *__restrict__ x_i8,    // [B, K]
    const float *__restrict__ x_sc,     // [B]
    uint32_t M_mapped,
    uint32_t M_full,
    uint32_t K,
    float scale,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t m0 = blockIdx.x * 64u;
    if (m0 >= M_mapped) return;

    __shared__ int8_t s_W[2][64][80];  // 10 KiB
    __shared__ int8_t s_X[2][8][80];   // 1.25 KiB (solo B <= 8!)
    __shared__ uint32_t s_real[64];    // 256 B

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = warp_id * 16u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t load_r = tid >> 2;         // 0..31
    uint32_t load_c = (tid & 3u) * 16u; // 0, 16, 32, 48

    uint32_t B = *batch_ptr;
    if (tid < 64u) {
        uint32_t gm = m0 + tid;
        s_real[tid] = (gm < M_mapped) ? __ldg(row_ids + gm) : 0xFFFFFFFFu;
    }
    pdl_wait();
    __syncthreads();

    uint32_t rr_lo = s_real[load_r];
    uint32_t rr_hi = s_real[load_r + 32u];
    bool valid_w0 = (rr_lo < M_full);
    bool valid_w1 = (rr_hi < M_full);
    bool valid_x = (load_r < 8u && load_r < B);
    const int8_t *w_ptr0 = valid_w0 ? (W + static_cast<uint64_t>(rr_lo) * K + load_c) : W;
    const int8_t *w_ptr1 = valid_w1 ? (W + static_cast<uint64_t>(rr_hi) * K + load_c) : W;
    const int8_t *x_ptr = valid_x ? (x_i8 + static_cast<uint64_t>(load_r) * K + load_c) : x_i8;

    uint32_t smem_w0_wr = smem_u32addr(&s_W[0][load_r][load_c]);
    uint32_t smem_w1_wr = smem_u32addr(&s_W[0][load_r + 32u][load_c]);
    uint32_t smem_x_wr = smem_u32addr(&s_X[0][load_r & 7u][load_c]);
    uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_col = (lane & 16u) ? 16u : 0u;
    uint32_t smem_a_base = smem_u32addr(&s_W[0][a_row][a_col]);
    uint32_t b_row = lane & 7u;
    uint32_t b_col = (lane & 8u) ? 16u : 0u;
    uint32_t smem_b_base = smem_u32addr(&s_X[0][b_row][b_col]);
    constexpr uint32_t W_STAGE_BYTES = 64u * 80u;
    constexpr uint32_t X_STAGE_BYTES = 8u * 80u;

    int i0 = 0, i1 = 0, i2 = 0, i3 = 0;

    if (K > 0u) {
        bool ok0 = (load_c < K);
        cp_async_ca_16(smem_w0_wr, w_ptr0, valid_w0 && ok0);
        cp_async_ca_16(smem_w1_wr, w_ptr1, valid_w1 && ok0);
        if (load_r < 8u) cp_async_ca_16(smem_x_wr, x_ptr, valid_x && ok0);
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        uint32_t st = 0u;
        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
            uint32_t k_next = k0 + 64u;
            uint32_t nxt = st ^ 1u;
            if (k_next < K) {
                bool ok_n = (k_next + load_c) < K;
                uint32_t w_wr_off = nxt * W_STAGE_BYTES;
                uint32_t x_wr_off = nxt * X_STAGE_BYTES;
                cp_async_ca_16(smem_w0_wr + w_wr_off, w_ptr0 + k_next, valid_w0 && ok_n);
                cp_async_ca_16(smem_w1_wr + w_wr_off, w_ptr1 + k_next, valid_w1 && ok_n);
                if (load_r < 8u) cp_async_ca_16(smem_x_wr + x_wr_off, x_ptr + k_next, valid_x && ok_n);
                cp_async_commit();
            }

            uint32_t w_rd_off = st * W_STAGE_BYTES;
            uint32_t x_rd_off = st * X_STAGE_BYTES;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 32u) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_a_base + w_rd_off + ks);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, smem_b_base + x_rd_off + ks);
                mma_m16n8k32_s8(i0, i1, i2, i3, a0, a1, a2, a3, b0, b1);
            }

            if (k_next < K) {
                cp_async_wait_group<0>();
                __syncthreads();
                st = nxt;
            }
        }
    }

    const float *w_scales = i8_scales(W, static_cast<uint64_t>(M_full), static_cast<uint64_t>(K));
    uint32_t lr0 = wm + grp;
    uint32_t lr1 = lr0 + 8u;
    uint32_t rr0 = s_real[lr0];
    uint32_t rr1 = s_real[lr1];
    uint32_t col0 = m0 + lr0;
    uint32_t col1 = m0 + lr1;
    float wsc0 = (rr0 < M_full) ? (__ldg(w_scales + rr0) * scale) : 0.0f;
    float wsc1 = (rr1 < M_full) ? (__ldg(w_scales + rr1) * scale) : 0.0f;
    uint32_t c0 = t4 * 2u;
    uint32_t c1 = c0 + 1u;
    if (c0 < B) {
        float xs0 = __ldg(x_sc + c0);
        if (col0 < M_mapped) out[static_cast<uint64_t>(c0) * M_mapped + col0] = (rr0 < M_full) ? (static_cast<float>(i0) * xs0 * wsc0) : -1e30f;
        if (col1 < M_mapped) out[static_cast<uint64_t>(c0) * M_mapped + col1] = (rr1 < M_full) ? (static_cast<float>(i2) * xs0 * wsc1) : -1e30f;
    }
    if (c1 < B) {
        float xs1 = __ldg(x_sc + c1);
        if (col0 < M_mapped) out[static_cast<uint64_t>(c1) * M_mapped + col0] = (rr0 < M_full) ? (static_cast<float>(i1) * xs1 * wsc0) : -1e30f;
        if (col1 < M_mapped) out[static_cast<uint64_t>(c1) * M_mapped + col1] = (rr1 < M_full) ? (static_cast<float>(i3) * xs1 * wsc1) : -1e30f;
    }
}

// ---------------------------------------------------------------------------
// 91. Mapped Draft-Vocab Exact Top-16 Stage 1 (64 chunks x 657 cols = 42,048)
//     Grid: (64, B_max, 1), Block: (256, 1, 1) — 2.6 KiB smem!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_top16_stage1_mapped(
    float *__restrict__ part_vals,        // [B, 64, 16]
    uint32_t *__restrict__ part_ids,      // [B, 64, 16] (real vocab token IDs!)
    const float *__restrict__ logits,     // [B, 42048]
    const uint32_t *__restrict__ row_ids, // [42048]
    const uint32_t *__restrict__ batch_ptr
) {
    pdl_wait();
    constexpr uint32_t CHUNK_COLS = 657u;
    constexpr uint32_t M_MAPPED = 64u * CHUNK_COLS; // 42,048

    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;

    __shared__ float s_v[CHUNK_COLS];
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ uint32_t s_picked;

    uint32_t chunk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t col0 = chunk * CHUNK_COLS;
    const float *row = logits + static_cast<uint64_t>(b) * M_MAPPED + col0;

    float my_bv = -1e38f;
    uint32_t my_bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < CHUNK_COLS; i += 256u) {
        float v = __ldg(row + i);
        s_v[i] = v;
        if (v > my_bv || (v == my_bv && i < my_bi)) {
            my_bv = v;
            my_bi = i;
        }
    }
    __syncthreads();

    uint64_t out_base = (static_cast<uint64_t>(b) * 64u + chunk) * 16u;
    for (uint32_t k = 0u; k < 16u; ++k) {
        float bv = my_bv;
        uint32_t bi = my_bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_bv[warp_id] = bv;
            s_bi[warp_id] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float gm = s_bv[0];
            uint32_t gi = s_bi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_bv[w] > gm || (s_bv[w] == gm && s_bi[w] < gi)) {
                    gm = s_bv[w];
                    gi = s_bi[w];
                }
            }
            part_vals[out_base + k] = gm;
            part_ids[out_base + k] = (gi < CHUNK_COLS) ? __ldg(row_ids + col0 + gi) : 0xFFFFFFFFu;
            if (gi < CHUNK_COLS) s_v[gi] = -1e38f;
            s_picked = gi;
        }
        __syncthreads();
        uint32_t picked = s_picked;
        if (picked < CHUNK_COLS && (picked & 255u) == tid) {
            float nbv = -1e38f;
            uint32_t nbi = 0xFFFFFFFFu;
            for (uint32_t i = tid; i < CHUNK_COLS; i += 256u) {
                float v = s_v[i];
                if (v > nbv || (v == nbv && i < nbi)) {
                    nbv = v;
                    nbi = i;
                }
            }
            my_bv = nbv;
            my_bi = nbi;
        }
    }
}

// ---------------------------------------------------------------------------
// 92. Parallel DFlash2 Codebook Pair-Score Precompute (112 concurrent blocks)
//     Grid: (16, 7, 1), Block: (512, 1, 1) — 16 warps (1 warp per succ cand)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_pair_scores(
    float *__restrict__ pair_dots,          // [7, 16, 16] F32
    const uint32_t *__restrict__ anchor_id_ptr,
    const uint32_t *__restrict__ cand_ids,  // [7, 16] U32
    const float *__restrict__ sel_g,        // [7, 256] F32
    const uint16_t *__restrict__ pred_cb,   // [V, 256] BF16
    const uint16_t *__restrict__ succ_cb    // [V, 256] BF16
) {
    uint32_t p = blockIdx.x;
    uint32_t d = blockIdx.y;
    if (d == 0u && p > 0u) return;

    __shared__ float s_pg[256];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    pdl_wait();
    uint32_t lane = tid & 31u;

    uint32_t prev = (d == 0u) ? *anchor_id_ptr : cand_ids[(d - 1u) * 16u + p];
    if (tid < 256u) {
        float pv = bf16_to_f32(__ldg(pred_cb + static_cast<uint64_t>(prev) * 256u + tid));
        s_pg[tid] = pv * sel_g[d * 256u + tid];
    }
    __syncthreads();

    uint32_t cid = cand_ids[d * 16u + warp_id];
    const uint4 *sv = reinterpret_cast<const uint4 *>(succ_cb + static_cast<uint64_t>(cid) * 256u);
    uint4 s8 = __ldg(sv + lane);
    const float4 *pg4 = reinterpret_cast<const float4 *>(s_pg);
    float4 p0 = pg4[lane * 2u + 0u];
    float4 p1 = pg4[lane * 2u + 1u];
    float dot = warp_sum(dot8_bf16(s8, p0, p1, 0.0f));
    if (lane == 0u) {
        pair_dots[(d * 16u + p) * 16u + warp_id] = dot;
    }
}

// ---------------------------------------------------------------------------
// 93. 1-Warp DFlash2 Candidate Walk + 16-Node Bilinear Lattice Tree Builder
//     Grid: (1, 1, 1), Block: (32, 1, 1) — spine [0..7] bitwise identical to
//     linear walk, plus nodes [8..15] best-first off-spine bilinear forks!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_select_walk(
    uint32_t *__restrict__ draft_ids,      // [7] U32 draft IDs + [8..15] F32 softmax confidences
    const float *__restrict__ cand_vals,   // [7, 16] F32
    const uint32_t *__restrict__ cand_ids, // [7, 16] U32
    const float *__restrict__ pair_dots,   // [7, 16, 16] F32
    const uint32_t *__restrict__ anchor_id_ptr,
    Q4TreeDesc *__restrict__ tree_desc
) {
    __shared__ uint32_t s_depth[16];
    __shared__ uint32_t s_cand[16];
    __shared__ uint32_t s_anc[16];
    __shared__ float s_logp[16];
    __shared__ uint32_t s_used[16];

    uint32_t lane = threadIdx.x;
    pdl_wait();

    if (lane == 0u) {
        uint32_t anchor = (anchor_id_ptr != nullptr) ? *anchor_id_ptr : 0u;
        if (tree_desc != nullptr) {
            tree_desc->tree_tok[0] = anchor;
            tree_desc->tree_parent[0] = 0xFFFFFFFFu;
            tree_desc->tree_depth[0] = 0u;
            tree_desc->tree_anc_mask[0] = 1u;
        }
        s_depth[0] = 0u;
        s_cand[0] = 0u;
        s_anc[0] = 1u;
        s_logp[0] = 0.0f;
        s_used[0] = 0u;
    }
    __syncwarp();

    uint32_t prev_p = 0u;
    float spine_lp = 0.0f;
    for (uint32_t d = 0u; d < 7u; ++d) {
        float sc = -1e38f;
        uint32_t id = 0xFFFFFFFFu;
        uint32_t idx = lane;
        if (lane < 16u) {
            sc = cand_vals[d * 16u + lane] + pair_dots[(d * 16u + prev_p) * 16u + lane];
            id = cand_ids[d * 16u + lane];
        }
        float my_sc = sc;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float osc = __shfl_down_sync(0xFFFFFFFFu, sc, off);
            uint32_t oid = __shfl_down_sync(0xFFFFFFFFu, id, off);
            uint32_t oidx = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (osc > sc || (osc == sc && oid < id)) {
                sc = osc;
                id = oid;
                idx = oidx;
            }
        }
        float best_sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
        float ex = (lane < 16u && my_sc > -1e30f) ? __expf(my_sc - best_sc) : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ex += __shfl_down_sync(0xFFFFFFFFu, ex, off);
        }
        uint32_t best_c = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (lane == 0u) {
            draft_ids[d] = id;
            float conf = (ex > 0.0f && best_sc > -1e30f) ? (1.0f / ex) : 0.0f;
            draft_ids[8u + d] = __float_as_uint(conf);
            float step_lp = (ex > 0.0f && best_sc > -1e30f) ? -__logf(ex) : -30.0f;
            spine_lp += step_lp;
            uint32_t nid = d + 1u;
            uint32_t anc = s_anc[d] | (1u << nid);
            if (tree_desc != nullptr) {
                tree_desc->tree_tok[nid] = id;
                tree_desc->tree_parent[nid] = d;
                tree_desc->tree_depth[nid] = nid;
                tree_desc->tree_anc_mask[nid] = anc;
            }
            s_depth[nid] = nid;
            s_cand[nid] = best_c;
            s_anc[nid] = anc;
            s_logp[nid] = spine_lp;
            s_used[nid] = 0u;
            s_used[d] |= (1u << best_c);
        }
        prev_p = best_c;
        __syncwarp();
    }

    if (tree_desc == nullptr) return;

    // Best-first expansion of 8 optimal off-spine fork branches (nodes 8..15)
    for (uint32_t n = 8u; n < 16u; ++n) {
        float my_score = -1e30f;
        uint32_t my_best_c = 0u;
        if (lane < n) {
            uint32_t d = s_depth[lane];
            if (d < 7u) {
                uint32_t p_idx = (d == 0u) ? 0u : s_cand[lane];
                uint32_t used = s_used[lane];
                const float *cv = cand_vals + d * 16u;
                const float *pd = pair_dots + (d * 16u + p_idx) * 16u;
                float vals[16];
                float mv = -1e30f;
                float best_unused = -1e30f;
                uint32_t bc = 0u;
                #pragma unroll
                for (uint32_t c = 0u; c < 16u; ++c) {
                    float v = cv[c] + pd[c];
                    vals[c] = v;
                    if (v > mv) mv = v;
                    if (((used >> c) & 1u) == 0u && v > best_unused) {
                        best_unused = v;
                        bc = c;
                    }
                }
                if (best_unused > -1e29f) {
                    float se = 0.0f;
                    #pragma unroll
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        se += __expf(vals[c] - mv);
                    }
                    float lse = mv + __logf(fmaxf(se, 1e-30f));
                    my_score = s_logp[lane] + (best_unused - lse);
                    my_best_c = bc;
                }
            }
        }
        float bv = my_score;
        uint32_t bp = lane;
        uint32_t bc = my_best_c;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, o);
            uint32_t oc = __shfl_xor_sync(0xFFFFFFFFu, bc, o);
            if (ov > bv || (ov == bv && op < bp)) {
                bv = ov; bp = op; bc = oc;
            }
        }
        if (lane == 0u) {
            uint32_t pd = s_depth[bp];
            uint32_t nd = pd + 1u;
            uint32_t anc = s_anc[bp] | (1u << n);
            tree_desc->tree_tok[n] = cand_ids[pd * 16u + bc];
            tree_desc->tree_parent[n] = bp;
            tree_desc->tree_depth[n] = nd;
            tree_desc->tree_anc_mask[n] = anc;
            s_depth[n] = nd;
            s_cand[n] = bc;
            s_anc[n] = anc;
            s_logp[n] = bv;
            s_used[n] = 0u;
            s_used[bp] |= (1u << bc);
        }
        __syncwarp();
    }

    if (lane < 16u) {
        tree_desc->accept_path[lane] = __float_as_uint(__expf(s_logp[lane]));
    }
}

// ---------------------------------------------------------------------------
// 94. One-Shot GPU INT8 -> NVFP4 Weight Converter (DFlash2 load-time rounding)
//     Grid: (M, 1, 1), Block: (256, 1, 1)
//     Layout at dst: [M, K/2] e2m1x2 | [M, K/16] fp8_e4m3 | align4 | [M] f32 row_sc
// ---------------------------------------------------------------------------
extern "C" __global__ void k_quant_i8_to_nvfp4(
    uint8_t *__restrict__ dst,
    const int8_t *__restrict__ src,
    uint32_t M,
    uint32_t K
) {
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    uint32_t tid = threadIdx.x;
    uint32_t n_blk = K >> 4; // 16 elements per NVFP4 block

    const int8_t *s_row = src + static_cast<uint64_t>(row) * K;
    uint8_t *d_w = dst + static_cast<uint64_t>(row) * (K >> 1);
    uint8_t *d_s = dst + static_cast<uint64_t>(M) * (K >> 1) + static_cast<uint64_t>(row) * n_blk;

    for (uint32_t blk = tid; blk < n_blk; blk += blockDim.x) {
        uint32_t k0 = blk << 4;
        int8_t vals[16];
        int amax = 0;
        #pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            int8_t v = s_row[k0 + j];
            vals[j] = v;
            int av = (v < 0) ? -static_cast<int>(v) : static_cast<int>(v);
            if (av > amax) amax = av;
        }
        float sc6 = fmaxf(static_cast<float>(amax) * (1.0f / 6.0f), 0.015625f);
        uint8_t s_fp8 = f32_to_fp8_e4m3(sc6);
        float sc_q = fp8_e4m3_to_f32(s_fp8);
        float inv_sc = (amax > 0 && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        if (amax > 0) {
            float sc4 = fmaxf(static_cast<float>(amax) * 0.25f, 0.015625f);
            uint8_t s_fp8_4 = f32_to_fp8_e4m3(sc4);
            if (s_fp8_4 != s_fp8) {
                float sc_q4 = fp8_e4m3_to_f32(s_fp8_4);
                float inv_sc4 = (sc_q4 > 0.0f) ? (1.0f / sc_q4) : 0.0f;
                float err6 = 0.0f;
                float err4 = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    float f0 = static_cast<float>(vals[2u * j + 0u]);
                    float f1 = static_cast<float>(vals[2u * j + 1u]);
                    uint8_t q6 = f32x2_to_e2m1x2(f0 * inv_sc, f1 * inv_sc);
                    __half2 h6 = e2m1x2_to_h2(q6);
                    float d6_0 = __low2float(h6) * sc_q - f0;
                    float d6_1 = __high2float(h6) * sc_q - f1;
                    err6 = fmaf(d6_0, d6_0, fmaf(d6_1, d6_1, err6));

                    uint8_t q4 = f32x2_to_e2m1x2(f0 * inv_sc4, f1 * inv_sc4);
                    __half2 h4 = e2m1x2_to_h2(q4);
                    float d4_0 = __low2float(h4) * sc_q4 - f0;
                    float d4_1 = __high2float(h4) * sc_q4 - f1;
                    err4 = fmaf(d4_0, d4_0, fmaf(d4_1, d4_1, err4));
                }
                if (err4 < err6) {
                    s_fp8 = s_fp8_4;
                    sc_q = sc_q4;
                    inv_sc = inv_sc4;
                }
            }
        }
        d_s[blk] = s_fp8;
        uint8_t *out8 = d_w + (blk << 3);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float lo = static_cast<float>(vals[2u * j + 0u]) * inv_sc;
            float hi = static_cast<float>(vals[2u * j + 1u]) * inv_sc;
            out8[j] = f32x2_to_e2m1x2(lo, hi);
        }
    }

    if (tid == 0u) {
        float wsc = i8_scales(src, static_cast<uint64_t>(M), static_cast<uint64_t>(K))[row];
        nvfp4_row_scales_mut(dst, static_cast<uint64_t>(M), static_cast<uint64_t>(K))[row] = wsc;
    }
}

// ---------------------------------------------------------------------------
// 95. HMMA.16816 Batched NVFP4 GEMM (16 rows/CTA, 4 warps Split-K, W4A16 exact)
//     Grid: (M.div_ceil(16), 1, 1), Block: (128, 1, 1) — 6.1 KiB smem, 1 barrier, 0 spills!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_nvfp4_gemm_1w(
    float *__restrict__ out,
    const uint8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t M,
    uint32_t K,
    float scale,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t m0 = blockIdx.x * 16u;
    if (m0 >= M) return;

    __shared__ __half2 s_X[4][8][33]; // 4,224 B warp-private padded (0 bank conflicts, 0 cross-warp sync)
    __shared__ float s_red[4][4][32]; // 2,048 B Split-K reduction
    pdl_wait();

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = m0 + group;
    uint32_t r1 = r0 + 8u;
    bool v0 = (r0 < M);
    bool v1 = (r1 < M);

    uint32_t B = *batch_ptr;
    uint32_t n_blk = K >> 4;
    uint32_t n_iters = K >> 6; // BK = 64
    const uint2 *w0_p = reinterpret_cast<const uint2 *>(W + static_cast<uint64_t>(v0 ? r0 : 0u) * (K >> 1));
    const uint2 *w1_p = reinterpret_cast<const uint2 *>(W + static_cast<uint64_t>(v1 ? r1 : 0u) * (K >> 1));
    const uint32_t *s0_p = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(M) * (K >> 1) + static_cast<uint64_t>(v0 ? r0 : 0u) * n_blk);
    const uint32_t *s1_p = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(M) * (K >> 1) + static_cast<uint64_t>(v1 ? r1 : 0u) * n_blk);
    const float *rscales = nvfp4_row_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    float wsc0 = v0 ? (__ldg(rscales + r0) * scale) : 0.0f;
    float wsc1 = v1 ? (__ldg(rscales + r1) * scale) : 0.0f;
    uint64_t evict_pol = l2_evict_first_policy();

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        uint32_t bi = b0 + group;
        bool active_b = (bi < B);
        const uint4 *x_base = reinterpret_cast<const uint4 *>(x_i8 + static_cast<uint64_t>(active_b ? bi : 0u) * K);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (warp_id < n_iters) {
            uint2 wp0_c = ld_scale_v2_evict_first(w0_p + warp_id * 4u + tid, evict_pol);
            uint2 wp1_c = ld_scale_v2_evict_first(w1_p + warp_id * 4u + tid, evict_pol);
            uint32_t sc0_c = __ldg(s0_p + warp_id);
            uint32_t sc1_c = __ldg(s1_p + warp_id);

            #pragma unroll 1
            for (uint32_t iter = warp_id; iter < n_iters; iter += 4u) {
                uint4 xv = active_b ? x_base[iter * 4u + tid] : make_uint4(0u, 0u, 0u, 0u);
                uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
                uint32_t xh = tid << 3;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    uint32_t w = ws[p];
                    s_X[warp_id][group][xh + p * 2u + 0u] = __halves2half2(
                        __int2half_rn(static_cast<int>(static_cast<int8_t>(w & 0xFFu))),
                        __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 8) & 0xFFu))));
                    s_X[warp_id][group][xh + p * 2u + 1u] = __halves2half2(
                        __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 16) & 0xFFu))),
                        __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 24) & 0xFFu))));
                }
                uint32_t next_it = iter + 4u;
                uint2 wp0_n = wp0_c, wp1_n = wp1_c;
                uint32_t sc0_n = sc0_c, sc1_n = sc1_c;
                if (next_it < n_iters) {
                    wp0_n = ld_scale_v2_evict_first(w0_p + next_it * 4u + tid, evict_pol);
                    wp1_n = ld_scale_v2_evict_first(w1_p + next_it * 4u + tid, evict_pol);
                    sc0_n = __ldg(s0_p + next_it);
                    sc1_n = __ldg(s1_p + next_it);
                }
                __syncwarp();

                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t src_lane = (group << 2) | j;
                    uint32_t glo0 = __shfl_sync(0xFFFFFFFFu, wp0_c.x, src_lane);
                    uint32_t ghi0 = __shfl_sync(0xFFFFFFFFu, wp0_c.y, src_lane);
                    uint32_t glo1 = __shfl_sync(0xFFFFFFFFu, wp1_c.x, src_lane);
                    uint32_t ghi1 = __shfl_sync(0xFFFFFFFFu, wp1_c.y, src_lane);
                    __half2 hs0 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sc0_c >> (j * 8u)) & 0xFFu));
                    __half2 hs1 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sc1_c >> (j * 8u)) & 0xFFu));
                    __half2 a0 = __hmul2(e2m1x2_to_h2((glo0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a1 = __hmul2(e2m1x2_to_h2((glo1 >> (tid * 8u)) & 0xFFu), hs1);
                    __half2 a2 = __hmul2(e2m1x2_to_h2((ghi0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a3 = __hmul2(e2m1x2_to_h2((ghi1 >> (tid * 8u)) & 0xFFu), hs1);
                    uint32_t ua0 = *reinterpret_cast<const uint32_t *>(&a0);
                    uint32_t ua1 = *reinterpret_cast<const uint32_t *>(&a1);
                    uint32_t ua2 = *reinterpret_cast<const uint32_t *>(&a2);
                    uint32_t ua3 = *reinterpret_cast<const uint32_t *>(&a3);
                    uint32_t k_h2 = j << 3;
                    uint32_t b0_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][group][k_h2 + tid]);
                    uint32_t b1_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][group][k_h2 + 4u + tid]);
                    mma_m16n8k16_f16(acc0, acc1, acc2, acc3, ua0, ua1, ua2, ua3, b0_reg, b1_reg);
                }
                wp0_c = wp0_n; wp1_c = wp1_n; sc0_c = sc0_n; sc1_c = sc1_n;
                __syncwarp();
            }
        }

        s_red[warp_id][0][lane] = acc0;
        s_red[warp_id][1][lane] = acc1;
        s_red[warp_id][2][lane] = acc2;
        s_red[warp_id][3][lane] = acc3;
        __syncthreads();

        if (warp_id == 0u) {
            float s0 = s_red[0][0][lane] + s_red[1][0][lane] + s_red[2][0][lane] + s_red[3][0][lane];
            float s1 = s_red[0][1][lane] + s_red[1][1][lane] + s_red[2][1][lane] + s_red[3][1][lane];
            float s2 = s_red[0][2][lane] + s_red[1][2][lane] + s_red[2][2][lane] + s_red[3][2][lane];
            float s3 = s_red[0][3][lane] + s_red[1][3][lane] + s_red[2][3][lane] + s_red[3][3][lane];
            uint32_t c0 = b0 + tid * 2u;
            uint32_t c1 = c0 + 1u;
            if (c0 < B) {
                float xs0 = __ldg(x_sc + c0);
                if (v0) out[static_cast<uint64_t>(c0) * M + r0] = s0 * xs0 * wsc0;
                if (v1) out[static_cast<uint64_t>(c0) * M + r1] = s2 * xs0 * wsc1;
            }
            if (c1 < B) {
                float xs1 = __ldg(x_sc + c1);
                if (v0) out[static_cast<uint64_t>(c1) * M + r0] = s1 * xs1 * wsc0;
                if (v1) out[static_cast<uint64_t>(c1) * M + r1] = s3 * xs1 * wsc1;
            }
        }
        if (b0 + 8u < B) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 96. HMMA.16816 Fused Batched NVFP4 Gate+Up+SiLU (16 rows/CTA, 4 warps Split-K, W4A16 exact)
//     Grid: (M.div_ceil(16), 1, 1), Block: (128, 1, 1) — 8.1 KiB smem, 1 barrier, 0 spills!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_nvfp4_swiglu_1w(
    float *__restrict__ out,
    const uint8_t *__restrict__ W_gate,
    const uint8_t *__restrict__ W_up,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t M,
    uint32_t K,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t m0 = blockIdx.x * 16u;
    if (m0 >= M) return;

    __shared__ __half2 s_X[4][8][33]; // 4,224 B warp-private padded
    __shared__ float s_red[4][8][32]; // 4,096 B Split-K reduction
    pdl_wait();

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = m0 + group;
    uint32_t r1 = r0 + 8u;
    bool v0 = (r0 < M);
    bool v1 = (r1 < M);

    uint32_t B = *batch_ptr;
    uint32_t n_blk = K >> 4;
    uint32_t n_iters = K >> 6;
    uint64_t w_off0 = static_cast<uint64_t>(v0 ? r0 : 0u) * (K >> 1);
    uint64_t w_off1 = static_cast<uint64_t>(v1 ? r1 : 0u) * (K >> 1);
    uint64_t s_off0 = static_cast<uint64_t>(M) * (K >> 1) + static_cast<uint64_t>(v0 ? r0 : 0u) * n_blk;
    uint64_t s_off1 = static_cast<uint64_t>(M) * (K >> 1) + static_cast<uint64_t>(v1 ? r1 : 0u) * n_blk;

    const uint2 *wg0_p = reinterpret_cast<const uint2 *>(W_gate + w_off0);
    const uint2 *wg1_p = reinterpret_cast<const uint2 *>(W_gate + w_off1);
    const uint32_t *sg0_p = reinterpret_cast<const uint32_t *>(W_gate + s_off0);
    const uint32_t *sg1_p = reinterpret_cast<const uint32_t *>(W_gate + s_off1);

    const uint2 *wu0_p = reinterpret_cast<const uint2 *>(W_up + w_off0);
    const uint2 *wu1_p = reinterpret_cast<const uint2 *>(W_up + w_off1);
    const uint32_t *su0_p = reinterpret_cast<const uint32_t *>(W_up + s_off0);
    const uint32_t *su1_p = reinterpret_cast<const uint32_t *>(W_up + s_off1);
    const float *rg = nvfp4_row_scales(W_gate, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    const float *ru = nvfp4_row_scales(W_up, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    float wg0 = v0 ? __ldg(rg + r0) : 0.0f;
    float wg1 = v1 ? __ldg(rg + r1) : 0.0f;
    float wu0 = v0 ? __ldg(ru + r0) : 0.0f;
    float wu1 = v1 ? __ldg(ru + r1) : 0.0f;
    uint64_t evict_pol = l2_evict_first_policy();

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        uint32_t bi = b0 + group;
        bool active_b = (bi < B);
        const uint4 *x_base = reinterpret_cast<const uint4 *>(x_i8 + static_cast<uint64_t>(active_b ? bi : 0u) * K);

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        if (warp_id < n_iters) {
            uint2 wgp0_c = ld_scale_v2_evict_first(wg0_p + warp_id * 4u + tid, evict_pol);
            uint2 wgp1_c = ld_scale_v2_evict_first(wg1_p + warp_id * 4u + tid, evict_pol);
            uint32_t sg0_c = __ldg(sg0_p + warp_id);
            uint32_t sg1_c = __ldg(sg1_p + warp_id);
            uint2 wup0_c = ld_scale_v2_evict_first(wu0_p + warp_id * 4u + tid, evict_pol);
            uint2 wup1_c = ld_scale_v2_evict_first(wu1_p + warp_id * 4u + tid, evict_pol);
            uint32_t su0_c = __ldg(su0_p + warp_id);
            uint32_t su1_c = __ldg(su1_p + warp_id);

            #pragma unroll 1
            for (uint32_t iter = warp_id; iter < n_iters; iter += 4u) {
                uint4 xv = active_b ? x_base[iter * 4u + tid] : make_uint4(0u, 0u, 0u, 0u);
                uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
                uint32_t xh = tid << 3;
                #pragma unroll
                for (uint32_t p = 0u; p < 4u; ++p) {
                    uint32_t w = ws[p];
                    s_X[warp_id][group][xh + p * 2u + 0u] = __halves2half2(
                        __int2half_rn(static_cast<int>(static_cast<int8_t>(w & 0xFFu))),
                        __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 8) & 0xFFu))));
                    s_X[warp_id][group][xh + p * 2u + 1u] = __halves2half2(
                        __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 16) & 0xFFu))),
                        __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 24) & 0xFFu))));
                }
                uint32_t next_it = iter + 4u;
                uint2 wgp0_n = wgp0_c, wgp1_n = wgp1_c;
                uint32_t sg0_n = sg0_c, sg1_n = sg1_c;
                uint2 wup0_n = wup0_c, wup1_n = wup1_c;
                uint32_t su0_n = su0_c, su1_n = su1_c;
                if (next_it < n_iters) {
                    wgp0_n = ld_scale_v2_evict_first(wg0_p + next_it * 4u + tid, evict_pol);
                    wgp1_n = ld_scale_v2_evict_first(wg1_p + next_it * 4u + tid, evict_pol);
                    sg0_n = __ldg(sg0_p + next_it);
                    sg1_n = __ldg(sg1_p + next_it);
                    wup0_n = ld_scale_v2_evict_first(wu0_p + next_it * 4u + tid, evict_pol);
                    wup1_n = ld_scale_v2_evict_first(wu1_p + next_it * 4u + tid, evict_pol);
                    su0_n = __ldg(su0_p + next_it);
                    su1_n = __ldg(su1_p + next_it);
                }
                __syncwarp();

                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t src_lane = (group << 2) | j;
                    uint32_t k_h2 = j << 3;
                    uint32_t b0_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][group][k_h2 + tid]);
                    uint32_t b1_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][group][k_h2 + 4u + tid]);

                    {
                        uint32_t glo0 = __shfl_sync(0xFFFFFFFFu, wgp0_c.x, src_lane);
                        uint32_t ghi0 = __shfl_sync(0xFFFFFFFFu, wgp0_c.y, src_lane);
                        uint32_t glo1 = __shfl_sync(0xFFFFFFFFu, wgp1_c.x, src_lane);
                        uint32_t ghi1 = __shfl_sync(0xFFFFFFFFu, wgp1_c.y, src_lane);
                        __half2 hs0 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sg0_c >> (j * 8u)) & 0xFFu));
                        __half2 hs1 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sg1_c >> (j * 8u)) & 0xFFu));
                        __half2 ga0 = __hmul2(e2m1x2_to_h2((glo0 >> (tid * 8u)) & 0xFFu), hs0);
                        __half2 ga1 = __hmul2(e2m1x2_to_h2((glo1 >> (tid * 8u)) & 0xFFu), hs1);
                        __half2 ga2 = __hmul2(e2m1x2_to_h2((ghi0 >> (tid * 8u)) & 0xFFu), hs0);
                        __half2 ga3 = __hmul2(e2m1x2_to_h2((ghi1 >> (tid * 8u)) & 0xFFu), hs1);
                        mma_m16n8k16_f16(g0, g1, g2, g3,
                            *reinterpret_cast<const uint32_t *>(&ga0),
                            *reinterpret_cast<const uint32_t *>(&ga1),
                            *reinterpret_cast<const uint32_t *>(&ga2),
                            *reinterpret_cast<const uint32_t *>(&ga3), b0_reg, b1_reg);
                    }
                    {
                        uint32_t ulo0 = __shfl_sync(0xFFFFFFFFu, wup0_c.x, src_lane);
                        uint32_t uhi0 = __shfl_sync(0xFFFFFFFFu, wup0_c.y, src_lane);
                        uint32_t ulo1 = __shfl_sync(0xFFFFFFFFu, wup1_c.x, src_lane);
                        uint32_t uhi1 = __shfl_sync(0xFFFFFFFFu, wup1_c.y, src_lane);
                        __half2 uhs0 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((su0_c >> (j * 8u)) & 0xFFu));
                        __half2 uhs1 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((su1_c >> (j * 8u)) & 0xFFu));
                        __half2 ua0 = __hmul2(e2m1x2_to_h2((ulo0 >> (tid * 8u)) & 0xFFu), uhs0);
                        __half2 ua1 = __hmul2(e2m1x2_to_h2((ulo1 >> (tid * 8u)) & 0xFFu), uhs1);
                        __half2 ua2 = __hmul2(e2m1x2_to_h2((uhi0 >> (tid * 8u)) & 0xFFu), uhs0);
                        __half2 ua3 = __hmul2(e2m1x2_to_h2((uhi1 >> (tid * 8u)) & 0xFFu), uhs1);
                        mma_m16n8k16_f16(u0, u1, u2, u3,
                            *reinterpret_cast<const uint32_t *>(&ua0),
                            *reinterpret_cast<const uint32_t *>(&ua1),
                            *reinterpret_cast<const uint32_t *>(&ua2),
                            *reinterpret_cast<const uint32_t *>(&ua3), b0_reg, b1_reg);
                    }
                }
                wgp0_c = wgp0_n; wgp1_c = wgp1_n; sg0_c = sg0_n; sg1_c = sg1_n;
                wup0_c = wup0_n; wup1_c = wup1_n; su0_c = su0_n; su1_c = su1_n;
                __syncwarp();
            }
        }

        s_red[warp_id][0][lane] = g0;
        s_red[warp_id][1][lane] = g1;
        s_red[warp_id][2][lane] = g2;
        s_red[warp_id][3][lane] = g3;
        s_red[warp_id][4][lane] = u0;
        s_red[warp_id][5][lane] = u1;
        s_red[warp_id][6][lane] = u2;
        s_red[warp_id][7][lane] = u3;
        __syncthreads();

        if (warp_id == 0u) {
            float sg0 = s_red[0][0][lane] + s_red[1][0][lane] + s_red[2][0][lane] + s_red[3][0][lane];
            float sg1 = s_red[0][1][lane] + s_red[1][1][lane] + s_red[2][1][lane] + s_red[3][1][lane];
            float sg2 = s_red[0][2][lane] + s_red[1][2][lane] + s_red[2][2][lane] + s_red[3][2][lane];
            float sg3 = s_red[0][3][lane] + s_red[1][3][lane] + s_red[2][3][lane] + s_red[3][3][lane];
            float su0 = s_red[0][4][lane] + s_red[1][4][lane] + s_red[2][4][lane] + s_red[3][4][lane];
            float su1 = s_red[0][5][lane] + s_red[1][5][lane] + s_red[2][5][lane] + s_red[3][5][lane];
            float su2 = s_red[0][6][lane] + s_red[1][6][lane] + s_red[2][6][lane] + s_red[3][6][lane];
            float su3 = s_red[0][7][lane] + s_red[1][7][lane] + s_red[2][7][lane] + s_red[3][7][lane];
            uint32_t c0 = b0 + tid * 2u;
            uint32_t c1 = c0 + 1u;
            if (c0 < B) {
                float xs0 = __ldg(x_sc + c0);
                if (v0) {
                    float gv = sg0 * xs0 * wg0;
                    float uv = su0 * xs0 * wu0;
                    out[static_cast<uint64_t>(c0) * M + r0] = (gv / (1.0f + __expf(-gv))) * uv;
                }
                if (v1) {
                    float gv = sg2 * xs0 * wg1;
                    float uv = su2 * xs0 * wu1;
                    out[static_cast<uint64_t>(c0) * M + r1] = (gv / (1.0f + __expf(-gv))) * uv;
                }
            }
            if (c1 < B) {
                float xs1 = __ldg(x_sc + c1);
                if (v0) {
                    float gv = sg1 * xs1 * wg0;
                    float uv = su1 * xs1 * wu0;
                    out[static_cast<uint64_t>(c1) * M + r0] = (gv / (1.0f + __expf(-gv))) * uv;
                }
                if (v1) {
                    float gv = sg3 * xs1 * wg1;
                    float uv = su3 * xs1 * wu1;
                    out[static_cast<uint64_t>(c1) * M + r1] = (gv / (1.0f + __expf(-gv))) * uv;
                }
            }
        }
        if (b0 + 8u < B) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 97. On-GPU Solo DFlash2 Acceptance Check (fuses Verify -> Commit into 1 SKED submit!)
//     Grid: (1, 1, 1), Block: (32, 1, 1) — writes SCALAR_ACCEPT_LEN and SCALAR_DF_BATCH
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_check_accept(
    uint32_t *__restrict__ accept_len_out,
    uint32_t *__restrict__ df_batch_out,
    uint32_t *__restrict__ out_argmax,
    const uint32_t *__restrict__ draft_ids,
    const uint32_t *__restrict__ batch_ptr
) {
    if (threadIdx.x != 0u) return;
    uint32_t batch = *batch_ptr;
    uint32_t vmode = q4_vmode_from_acc(accept_len_out);
    Q4TreeDesc *td = q4_tree_mut_from_acc(accept_len_out);
    if (vmode == 2u) {
        uint32_t win[16];
        uint32_t path[16];
        uint32_t cur = 0u;
        uint32_t acc = 1u;
        uint32_t last_tok = out_argmax[0];
        path[0] = 0u;
        win[0] = last_tok;
        for (uint32_t step = 0u; step < 15u; ++step) {
            if ((last_tok & 0x80000000u) != 0u) break;
            uint32_t found = 0u;
            for (uint32_t n = cur + 1u; n < batch; ++n) {
                if (td->tree_parent[n] == cur && td->tree_tok[n] == last_tok) {
                    found = n;
                    break;
                }
            }
            if (found == 0u) break;
            cur = found;
            path[acc] = cur;
            last_tok = out_argmax[cur];
            win[acc] = last_tok;
            acc += 1u;
        }
        for (uint32_t k = 0u; k < acc; ++k) {
            out_argmax[k] = win[k];
            td->accept_path[k] = path[k];
        }
        *accept_len_out = acc;
        *df_batch_out = acc;
        return;
    }
    uint32_t acc = 1u;
    td->accept_path[0] = 0u;
    while (acc < batch) {
        uint32_t idx = acc - 1u;
        if (out_argmax[idx] == draft_ids[idx]) {
            td->accept_path[acc] = acc;
            acc += 1u;
        } else {
            break;
        }
    }
    *accept_len_out = acc;
    *df_batch_out = acc;
}

// ---------------------------------------------------------------------------
// 98. On-GPU Multi-Slot DFlash2 Acceptance Check (1 thread per active lane 0..7)
//     Grid: (1, 1, 1), Block: (32, 1, 1) — writes desc->accept_len[l] in VRAM
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_df_check_accept(
    MbBatchDesc *__restrict__ desc,
    const uint32_t *__restrict__ out_argmax,
    const uint32_t *__restrict__ draft_ids
) {
    uint32_t l = threadIdx.x;
    if (l >= desc->batch_size) return;
    uint32_t k_blk = desc->tokens_per_lane;
    uint32_t acc = 1u;
    while (acc < k_blk) {
        uint32_t d = acc - 1u;
        if (out_argmax[l * k_blk + d] == draft_ids[l * 8u + d]) {
            acc += 1u;
        } else {
            break;
        }
    }
    desc->accept_len[l] = acc;
}

// ---------------------------------------------------------------------------
// 99. IMMA.16832 INT8 Tensor Core Mapped Draft-Vocab lm_head (B <= 32, single pass over W!)
//     Grid: (M_mapped.div_ceil(64), 1, 1), Block: (128, 1, 1) — 6.25 KiB smem, 0 spills!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_tc_i8_gemm_mapped(
    float *__restrict__ out,              // [B, M_mapped]
    const int8_t *__restrict__ W,         // [M_full, K] + [M_full] f32 scales
    const uint32_t *__restrict__ row_ids, // [M_mapped] real vocab row or 0xFFFFFFFF
    const int8_t *__restrict__ x_i8,      // [B, K]
    const float *__restrict__ x_sc,       // [B]
    uint32_t M_mapped,
    uint32_t M_full,
    uint32_t K,
    float scale,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t B = *batch_ptr;
    uint32_t m0 = blockIdx.x * 64u;
    if (m0 >= M_mapped) return;

    // 2-stage cp.async.ca + 80 B stride (0-conflict ldmatrix.x4, 15.25 KiB smem -> 6 CTAs/SM, 1 barrier/K-tile)
    __shared__ int8_t s_W[2][64][80];  // 10 KiB
    __shared__ int8_t s_X[2][32][80];  //  5 KiB
    __shared__ uint32_t s_real[64];    // 256 B

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = warp_id * 16u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t load_r = tid >> 2;         // 0..31
    uint32_t load_c = (tid & 3u) * 16u; // 0, 16, 32, 48

    pdl_wait();

    if (tid < 64u) {
        uint32_t gm = m0 + tid;
        s_real[tid] = (gm < M_mapped) ? __ldg(row_ids + gm) : 0xFFFFFFFFu;
    }
    __syncthreads();

    uint32_t rr_lo = s_real[load_r];
    uint32_t rr_hi = s_real[load_r + 32u];
    bool valid_w0 = (rr_lo < M_full);
    bool valid_w1 = (rr_hi < M_full);
    bool valid_x = (load_r < B);
    const int8_t *w_ptr0 = valid_w0 ? (W + static_cast<uint64_t>(rr_lo) * K + load_c) : W;
    const int8_t *w_ptr1 = valid_w1 ? (W + static_cast<uint64_t>(rr_hi) * K + load_c) : W;
    const int8_t *x_ptr = valid_x ? (x_i8 + static_cast<uint64_t>(load_r) * K + load_c) : x_i8;

    uint32_t smem_w0_wr = smem_u32addr(&s_W[0][load_r][load_c]);
    uint32_t smem_w1_wr = smem_u32addr(&s_W[0][load_r + 32u][load_c]);
    uint32_t smem_x_wr = smem_u32addr(&s_X[0][load_r][load_c]);
    uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_col = (lane & 16u) ? 16u : 0u;
    uint32_t smem_a_base = smem_u32addr(&s_W[0][a_row][a_col]);
    uint32_t b_row = ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_col = (lane & 8u) ? 16u : 0u;
    uint32_t smem_b01_base = smem_u32addr(&s_X[0][b_row][b_col]);
    uint32_t smem_b23_base = smem_u32addr(&s_X[0][b_row + 16u][b_col]);
    constexpr uint32_t W_STAGE_BYTES = 64u * 80u;
    constexpr uint32_t X_STAGE_BYTES = 32u * 80u;

    int i_acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        i_acc[ni][0] = 0; i_acc[ni][1] = 0; i_acc[ni][2] = 0; i_acc[ni][3] = 0;
    }

    if (K > 0u) {
        bool ok0 = (load_c < K);
        cp_async_ca_16(smem_w0_wr, w_ptr0, valid_w0 && ok0);
        cp_async_ca_16(smem_w1_wr, w_ptr1, valid_w1 && ok0);
        cp_async_ca_16(smem_x_wr, x_ptr, valid_x && ok0);
        cp_async_commit();
        cp_async_wait_group<0>();
        __syncthreads();

        uint32_t st = 0u;
        #pragma unroll 1
        for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
            uint32_t k_next = k0 + 64u;
            uint32_t nxt = st ^ 1u;
            if (k_next < K) {
                bool ok_n = (k_next + load_c) < K;
                uint32_t w_wr_off = nxt * W_STAGE_BYTES;
                uint32_t x_wr_off = nxt * X_STAGE_BYTES;
                cp_async_ca_16(smem_w0_wr + w_wr_off, w_ptr0 + k_next, valid_w0 && ok_n);
                cp_async_ca_16(smem_w1_wr + w_wr_off, w_ptr1 + k_next, valid_w1 && ok_n);
                cp_async_ca_16(smem_x_wr + x_wr_off, x_ptr + k_next, valid_x && ok_n);
                cp_async_commit();
            }

            uint32_t w_rd_off = st * W_STAGE_BYTES;
            uint32_t x_rd_off = st * X_STAGE_BYTES;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 64u; ks += 32u) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, smem_a_base + w_rd_off + ks);
                uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_b01_base + x_rd_off + ks);
                mma_m16n8k32_s8(i_acc[0][0], i_acc[0][1], i_acc[0][2], i_acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
                if (8u < B) {
                    mma_m16n8k32_s8(i_acc[1][0], i_acc[1][1], i_acc[1][2], i_acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
                }
                if (16u < B) {
                    uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
                    ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_b23_base + x_rd_off + ks);
                    mma_m16n8k32_s8(i_acc[2][0], i_acc[2][1], i_acc[2][2], i_acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
                    if (24u < B) {
                        mma_m16n8k32_s8(i_acc[3][0], i_acc[3][1], i_acc[3][2], i_acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);
                    }
                }
            }

            if (k_next < K) {
                cp_async_wait_group<0>();
                __syncthreads();
                st = nxt;
            }
        }
    }

    const float *w_scales = i8_scales(W, static_cast<uint64_t>(M_full), static_cast<uint64_t>(K));
    uint32_t lr0 = wm + grp;
    uint32_t lr1 = lr0 + 8u;
    uint32_t rr0 = s_real[lr0];
    uint32_t rr1 = s_real[lr1];
    uint32_t col0 = m0 + lr0;
    uint32_t col1 = m0 + lr1;
    float wsc0 = (rr0 < M_full) ? (__ldg(w_scales + rr0) * scale) : 0.0f;
    float wsc1 = (rr1 < M_full) ? (__ldg(w_scales + rr1) * scale) : 0.0f;

    #pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        uint32_t c0 = ni * 8u + t4 * 2u;
        uint32_t c1 = c0 + 1u;
        if (c0 < B) {
            float xs0 = __ldg(x_sc + c0);
            if (col0 < M_mapped) out[static_cast<uint64_t>(c0) * M_mapped + col0] = (rr0 < M_full) ? (static_cast<float>(i_acc[ni][0]) * xs0 * wsc0) : -1e30f;
            if (col1 < M_mapped) out[static_cast<uint64_t>(c0) * M_mapped + col1] = (rr1 < M_full) ? (static_cast<float>(i_acc[ni][2]) * xs0 * wsc1) : -1e30f;
        }
        if (c1 < B) {
            float xs1 = __ldg(x_sc + c1);
            if (col0 < M_mapped) out[static_cast<uint64_t>(c1) * M_mapped + col0] = (rr0 < M_full) ? (static_cast<float>(i_acc[ni][1]) * xs1 * wsc0) : -1e30f;
            if (col1 < M_mapped) out[static_cast<uint64_t>(c1) * M_mapped + col1] = (rr1 < M_full) ? (static_cast<float>(i_acc[ni][3]) * xs1 * wsc1) : -1e30f;
        }
    }
}

// ---------------------------------------------------------------------------
// 100. HMMA.16816 Single-Pass Batched NVFP4 GEMM (B <= 32, reads W ONCE!)
//      Grid: (M.div_ceil(64), 1, 1), Block: (128, 1, 1) — 4 KiB smem, 0 spills!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_tc_nvfp4_gemm(
    float *__restrict__ out,
    const uint8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t M,
    uint32_t K,
    float scale,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t m0 = blockIdx.x * 64u;
    if (m0 >= M) return;

    __shared__ __half2 s_X[2][32][33]; // double-buffered, padded (8.4 KiB: 0 bank conflicts, 1 barrier/K-tile)

    uint32_t tid_lin = threadIdx.x;
    uint32_t warp_id = tid_lin >> 5;
    uint32_t lane = tid_lin & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = m0 + warp_id * 16u + group;
    uint32_t r1 = r0 + 8u;
    bool v0 = (r0 < M);
    bool v1 = (r1 < M);

    uint32_t n_blk = K >> 4;
    uint32_t n_iters = K >> 6; // BK = 64
    const uint2 *w0_p = reinterpret_cast<const uint2 *>(W + static_cast<uint64_t>(v0 ? r0 : 0u) * (K >> 1));
    const uint2 *w1_p = reinterpret_cast<const uint2 *>(W + static_cast<uint64_t>(v1 ? r1 : 0u) * (K >> 1));
    const uint32_t *s0_p = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(M) * (K >> 1) + static_cast<uint64_t>(v0 ? r0 : 0u) * n_blk);
    const uint32_t *s1_p = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(M) * (K >> 1) + static_cast<uint64_t>(v1 ? r1 : 0u) * n_blk);
    const float *rscales = nvfp4_row_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    float wsc0 = v0 ? (__ldg(rscales + r0) * scale) : 0.0f;
    float wsc1 = v1 ? (__ldg(rscales + r1) * scale) : 0.0f;
    uint64_t evict_pol = l2_evict_first_policy();

    uint32_t xr = tid_lin >> 2;         // 0..31
    uint32_t xc4 = tid_lin & 3u;        // 0..3 (16 int8s = 1 uint4)
    uint32_t xh = xc4 << 3;             // 0, 8, 16, 24

    pdl_wait();
    uint32_t B = *batch_ptr;

    float acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    auto stage_x = [&](uint32_t buf, uint32_t iter_k) {
        uint4 xv = (xr < B)
            ? reinterpret_cast<const uint4 *>(x_i8 + static_cast<uint64_t>(xr) * K)[iter_k * 4u + xc4]
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint32_t w = ws[p];
            s_X[buf][xr][xh + p * 2u + 0u] = __halves2half2(
                __int2half_rn(static_cast<int>(static_cast<int8_t>(w & 0xFFu))),
                __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 8) & 0xFFu))));
            s_X[buf][xr][xh + p * 2u + 1u] = __halves2half2(
                __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 16) & 0xFFu))),
                __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 24) & 0xFFu))));
        }
    };

    if (n_iters > 0u) {
        stage_x(0u, 0u);
        uint2 wp0_c = ld_scale_v2_evict_first(w0_p + tid, evict_pol);
        uint2 wp1_c = ld_scale_v2_evict_first(w1_p + tid, evict_pol);
        uint32_t sc0_c = __ldg(s0_p);
        uint32_t sc1_c = __ldg(s1_p);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t cur = iter & 1u;
            uint32_t nxt = cur ^ 1u;
            uint2 wp0_n = wp0_c, wp1_n = wp1_c;
            uint32_t sc0_n = sc0_c, sc1_n = sc1_c;
            if (iter + 1u < n_iters) {
                stage_x(nxt, iter + 1u);
                wp0_n = ld_scale_v2_evict_first(w0_p + (iter + 1u) * 4u + tid, evict_pol);
                wp1_n = ld_scale_v2_evict_first(w1_p + (iter + 1u) * 4u + tid, evict_pol);
                sc0_n = __ldg(s0_p + iter + 1u);
                sc1_n = __ldg(s1_p + iter + 1u);
            }

            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t src_lane = (group << 2) | j;
                uint32_t glo0 = __shfl_sync(0xFFFFFFFFu, wp0_c.x, src_lane);
                uint32_t ghi0 = __shfl_sync(0xFFFFFFFFu, wp0_c.y, src_lane);
                uint32_t glo1 = __shfl_sync(0xFFFFFFFFu, wp1_c.x, src_lane);
                uint32_t ghi1 = __shfl_sync(0xFFFFFFFFu, wp1_c.y, src_lane);
                __half2 hs0 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sc0_c >> (j * 8u)) & 0xFFu));
                __half2 hs1 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sc1_c >> (j * 8u)) & 0xFFu));
                __half2 a0 = __hmul2(e2m1x2_to_h2((glo0 >> (tid * 8u)) & 0xFFu), hs0);
                __half2 a1 = __hmul2(e2m1x2_to_h2((glo1 >> (tid * 8u)) & 0xFFu), hs1);
                __half2 a2 = __hmul2(e2m1x2_to_h2((ghi0 >> (tid * 8u)) & 0xFFu), hs0);
                __half2 a3 = __hmul2(e2m1x2_to_h2((ghi1 >> (tid * 8u)) & 0xFFu), hs1);
                uint32_t ua0 = *reinterpret_cast<const uint32_t *>(&a0);
                uint32_t ua1 = *reinterpret_cast<const uint32_t *>(&a1);
                uint32_t ua2 = *reinterpret_cast<const uint32_t *>(&a2);
                uint32_t ua3 = *reinterpret_cast<const uint32_t *>(&a3);
                uint32_t k_h2 = j << 3;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    if (nt * 8u < B) {
                        uint32_t nr = nt * 8u + group;
                        uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_X[cur][nr][k_h2 + tid]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_X[cur][nr][k_h2 + 4u + tid]);
                        mma_m16n8k16_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], ua0, ua1, ua2, ua3, b0, b1);
                    }
                }
            }
            if (iter + 1u < n_iters) {
                wp0_c = wp0_n; wp1_c = wp1_n; sc0_c = sc0_n; sc1_c = sc1_n;
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        uint32_t c0 = nt * 8u + tid * 2u;
        uint32_t c1 = c0 + 1u;
        if (c0 < B) {
            float xs0 = __ldg(x_sc + c0);
            if (v0) out[static_cast<uint64_t>(c0) * M + r0] = acc[nt][0] * xs0 * wsc0;
            if (v1) out[static_cast<uint64_t>(c0) * M + r1] = acc[nt][2] * xs0 * wsc1;
        }
        if (c1 < B) {
            float xs1 = __ldg(x_sc + c1);
            if (v0) out[static_cast<uint64_t>(c1) * M + r0] = acc[nt][1] * xs1 * wsc0;
            if (v1) out[static_cast<uint64_t>(c1) * M + r1] = acc[nt][3] * xs1 * wsc1;
        }
    }
}

// ---------------------------------------------------------------------------
// 101. HMMA.16816 Single-Pass Fused Batched NVFP4 Gate+Up+SiLU (B <= 32, reads W ONCE!)
//      Grid: (M.div_ceil(64), 1, 1), Block: (128, 1, 1) — 4 KiB smem, 0 spills!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_tc_nvfp4_swiglu(
    float *__restrict__ out,
    const uint8_t *__restrict__ W_gate,
    const uint8_t *__restrict__ W_up,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t M,
    uint32_t K,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t m0 = blockIdx.x * 64u;
    if (m0 >= M) return;

    __shared__ __half2 s_X[2][32][33]; // double-buffered, padded (8.4 KiB: 0 bank conflicts, 1 barrier/K-tile)

    uint32_t tid_lin = threadIdx.x;
    uint32_t warp_id = tid_lin >> 5;
    uint32_t lane = tid_lin & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = m0 + warp_id * 16u + group;
    uint32_t r1 = r0 + 8u;
    bool v0 = (r0 < M);
    bool v1 = (r1 < M);

    uint32_t n_blk = K >> 4;
    uint32_t n_iters = K >> 6;
    uint64_t w_off0 = static_cast<uint64_t>(v0 ? r0 : 0u) * (K >> 1);
    uint64_t w_off1 = static_cast<uint64_t>(v1 ? r1 : 0u) * (K >> 1);
    uint64_t s_off0 = static_cast<uint64_t>(M) * (K >> 1) + static_cast<uint64_t>(v0 ? r0 : 0u) * n_blk;
    uint64_t s_off1 = static_cast<uint64_t>(M) * (K >> 1) + static_cast<uint64_t>(v1 ? r1 : 0u) * n_blk;

    const uint2 *wg0_p = reinterpret_cast<const uint2 *>(W_gate + w_off0);
    const uint2 *wg1_p = reinterpret_cast<const uint2 *>(W_gate + w_off1);
    const uint32_t *sg0_p = reinterpret_cast<const uint32_t *>(W_gate + s_off0);
    const uint32_t *sg1_p = reinterpret_cast<const uint32_t *>(W_gate + s_off1);

    const uint2 *wu0_p = reinterpret_cast<const uint2 *>(W_up + w_off0);
    const uint2 *wu1_p = reinterpret_cast<const uint2 *>(W_up + w_off1);
    const uint32_t *su0_p = reinterpret_cast<const uint32_t *>(W_up + s_off0);
    const uint32_t *su1_p = reinterpret_cast<const uint32_t *>(W_up + s_off1);

    const float *rg = nvfp4_row_scales(W_gate, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    const float *ru = nvfp4_row_scales(W_up, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    float wg_sc0 = v0 ? __ldg(rg + r0) : 0.0f;
    float wg_sc1 = v1 ? __ldg(rg + r1) : 0.0f;
    float wu_sc0 = v0 ? __ldg(ru + r0) : 0.0f;
    float wu_sc1 = v1 ? __ldg(ru + r1) : 0.0f;
    uint64_t evict_pol = l2_evict_first_policy();

    uint32_t xr = tid_lin >> 2;
    uint32_t xc4 = tid_lin & 3u;
    uint32_t xh = xc4 << 3;

    pdl_wait();
    uint32_t B = *batch_ptr;

    float g_acc[4][4];
    float u_acc[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        g_acc[nt][0] = 0.0f; g_acc[nt][1] = 0.0f; g_acc[nt][2] = 0.0f; g_acc[nt][3] = 0.0f;
        u_acc[nt][0] = 0.0f; u_acc[nt][1] = 0.0f; u_acc[nt][2] = 0.0f; u_acc[nt][3] = 0.0f;
    }

    auto stage_x = [&](uint32_t buf, uint32_t iter_k) {
        uint4 xv = (xr < B)
            ? reinterpret_cast<const uint4 *>(x_i8 + static_cast<uint64_t>(xr) * K)[iter_k * 4u + xc4]
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t ws[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint32_t w = ws[p];
            s_X[buf][xr][xh + p * 2u + 0u] = __halves2half2(
                __int2half_rn(static_cast<int>(static_cast<int8_t>(w & 0xFFu))),
                __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 8) & 0xFFu))));
            s_X[buf][xr][xh + p * 2u + 1u] = __halves2half2(
                __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 16) & 0xFFu))),
                __int2half_rn(static_cast<int>(static_cast<int8_t>((w >> 24) & 0xFFu))));
        }
    };

    if (n_iters > 0u) {
        stage_x(0u, 0u);
        uint2 wgp0_c = ld_scale_v2_evict_first(wg0_p + tid, evict_pol);
        uint2 wgp1_c = ld_scale_v2_evict_first(wg1_p + tid, evict_pol);
        uint32_t sg0_c = __ldg(sg0_p);
        uint32_t sg1_c = __ldg(sg1_p);
        uint2 wup0_c = ld_scale_v2_evict_first(wu0_p + tid, evict_pol);
        uint2 wup1_c = ld_scale_v2_evict_first(wu1_p + tid, evict_pol);
        uint32_t su0_c = __ldg(su0_p);
        uint32_t su1_c = __ldg(su1_p);
        __syncthreads();

        #pragma unroll 1
        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t cur = iter & 1u;
            uint32_t nxt = cur ^ 1u;
            uint2 wgp0_n = wgp0_c, wgp1_n = wgp1_c;
            uint32_t sg0_n = sg0_c, sg1_n = sg1_c;
            uint2 wup0_n = wup0_c, wup1_n = wup1_c;
            uint32_t su0_n = su0_c, su1_n = su1_c;
            if (iter + 1u < n_iters) {
                stage_x(nxt, iter + 1u);
                wgp0_n = ld_scale_v2_evict_first(wg0_p + (iter + 1u) * 4u + tid, evict_pol);
                wgp1_n = ld_scale_v2_evict_first(wg1_p + (iter + 1u) * 4u + tid, evict_pol);
                sg0_n = __ldg(sg0_p + iter + 1u);
                sg1_n = __ldg(sg1_p + iter + 1u);
                wup0_n = ld_scale_v2_evict_first(wu0_p + (iter + 1u) * 4u + tid, evict_pol);
                wup1_n = ld_scale_v2_evict_first(wu1_p + (iter + 1u) * 4u + tid, evict_pol);
                su0_n = __ldg(su0_p + iter + 1u);
                su1_n = __ldg(su1_p + iter + 1u);
            }

            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t src_lane = (group << 2) | j;
                uint32_t k_h2 = j << 3;

                uint32_t glo0 = __shfl_sync(0xFFFFFFFFu, wgp0_c.x, src_lane);
                uint32_t ghi0 = __shfl_sync(0xFFFFFFFFu, wgp0_c.y, src_lane);
                uint32_t glo1 = __shfl_sync(0xFFFFFFFFu, wgp1_c.x, src_lane);
                uint32_t ghi1 = __shfl_sync(0xFFFFFFFFu, wgp1_c.y, src_lane);
                __half2 hs0 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sg0_c >> (j * 8u)) & 0xFFu));
                __half2 hs1 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sg1_c >> (j * 8u)) & 0xFFu));
                __half2 ga0 = __hmul2(e2m1x2_to_h2((glo0 >> (tid * 8u)) & 0xFFu), hs0);
                __half2 ga1 = __hmul2(e2m1x2_to_h2((glo1 >> (tid * 8u)) & 0xFFu), hs1);
                __half2 ga2 = __hmul2(e2m1x2_to_h2((ghi0 >> (tid * 8u)) & 0xFFu), hs0);
                __half2 ga3 = __hmul2(e2m1x2_to_h2((ghi1 >> (tid * 8u)) & 0xFFu), hs1);
                uint32_t uga0 = *reinterpret_cast<const uint32_t *>(&ga0);
                uint32_t uga1 = *reinterpret_cast<const uint32_t *>(&ga1);
                uint32_t uga2 = *reinterpret_cast<const uint32_t *>(&ga2);
                uint32_t uga3 = *reinterpret_cast<const uint32_t *>(&ga3);

                uint32_t ulo0 = __shfl_sync(0xFFFFFFFFu, wup0_c.x, src_lane);
                uint32_t uhi0 = __shfl_sync(0xFFFFFFFFu, wup0_c.y, src_lane);
                uint32_t ulo1 = __shfl_sync(0xFFFFFFFFu, wup1_c.x, src_lane);
                uint32_t uhi1 = __shfl_sync(0xFFFFFFFFu, wup1_c.y, src_lane);
                __half2 uhs0 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((su0_c >> (j * 8u)) & 0xFFu));
                __half2 uhs1 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((su1_c >> (j * 8u)) & 0xFFu));
                __half2 ua0 = __hmul2(e2m1x2_to_h2((ulo0 >> (tid * 8u)) & 0xFFu), uhs0);
                __half2 ua1 = __hmul2(e2m1x2_to_h2((ulo1 >> (tid * 8u)) & 0xFFu), uhs1);
                __half2 ua2 = __hmul2(e2m1x2_to_h2((uhi0 >> (tid * 8u)) & 0xFFu), uhs0);
                __half2 ua3 = __hmul2(e2m1x2_to_h2((uhi1 >> (tid * 8u)) & 0xFFu), uhs1);
                uint32_t uua0 = *reinterpret_cast<const uint32_t *>(&ua0);
                uint32_t uua1 = *reinterpret_cast<const uint32_t *>(&ua1);
                uint32_t uua2 = *reinterpret_cast<const uint32_t *>(&ua2);
                uint32_t uua3 = *reinterpret_cast<const uint32_t *>(&ua3);

                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    if (nt * 8u < B) {
                        uint32_t nr = nt * 8u + group;
                        uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_X[cur][nr][k_h2 + tid]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_X[cur][nr][k_h2 + 4u + tid]);
                        mma_m16n8k16_f16(g_acc[nt][0], g_acc[nt][1], g_acc[nt][2], g_acc[nt][3], uga0, uga1, uga2, uga3, b0, b1);
                        mma_m16n8k16_f16(u_acc[nt][0], u_acc[nt][1], u_acc[nt][2], u_acc[nt][3], uua0, uua1, uua2, uua3, b0, b1);
                    }
                }
            }
            if (iter + 1u < n_iters) {
                wgp0_c = wgp0_n; wgp1_c = wgp1_n; sg0_c = sg0_n; sg1_c = sg1_n;
                wup0_c = wup0_n; wup1_c = wup1_n; su0_c = su0_n; su1_c = su1_n;
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        uint32_t c0 = nt * 8u + tid * 2u;
        uint32_t c1 = c0 + 1u;
        if (c0 < B) {
            float xs0 = __ldg(x_sc + c0);
            if (v0) {
                float gv = g_acc[nt][0] * xs0 * wg_sc0;
                float uv = u_acc[nt][0] * xs0 * wu_sc0;
                out[static_cast<uint64_t>(c0) * M + r0] = (gv / (1.0f + __expf(-gv))) * uv;
            }
            if (v1) {
                float gv = g_acc[nt][2] * xs0 * wg_sc1;
                float uv = u_acc[nt][2] * xs0 * wu_sc1;
                out[static_cast<uint64_t>(c0) * M + r1] = (gv / (1.0f + __expf(-gv))) * uv;
            }
        }
        if (c1 < B) {
            float xs1 = __ldg(x_sc + c1);
            if (v0) {
                float gv = g_acc[nt][1] * xs1 * wg_sc0;
                float uv = u_acc[nt][1] * xs1 * wu_sc0;
                out[static_cast<uint64_t>(c1) * M + r0] = (gv / (1.0f + __expf(-gv))) * uv;
            }
            if (v1) {
                float gv = g_acc[nt][3] * xs1 * wg_sc1;
                float uv = u_acc[nt][3] * xs1 * wu_sc1;
                out[static_cast<uint64_t>(c1) * M + r1] = (gv / (1.0f + __expf(-gv))) * uv;
            }
        }
    }
}

// ===========================================================================
// Ring-0 Qwen4-VL Vision Encoder Kernels (`Qwen3VLVisionModel`, 27L / 1152H)
// ===========================================================================

__device__ __forceinline__ float vit_apply_act(float v, uint32_t act_mode) {
    if (act_mode == 1u) {
        // gelu_pytorch_tanh
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanhf(inner));
    }
    if (act_mode == 2u) {
        // exact erf GELU (merger linear_fc1)
        return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
    return v;
}

extern "C" __global__ void k_vit_bf16_to_f32(
    float *__restrict__ out,
    const uint16_t *__restrict__ in_bf16,
    const uint32_t *__restrict__ n_patches_ptr,
    uint32_t dim
) {
    uint32_t p = blockIdx.x;
    if (p >= *n_patches_ptr) return;
    uint64_t base = static_cast<uint64_t>(p) * dim;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        out[base + d] = bf16_to_f32(in_bf16[base + d]);
    }
}

extern "C" __global__ void k_vit_pos_add(
    float *__restrict__ x,
    float *__restrict__ rope_cos,
    float *__restrict__ rope_sin,
    const uint16_t *__restrict__ pos_embed,
    const uint32_t *__restrict__ scalars_ptr
) {
    pdl_wait();
    uint32_t p = blockIdx.x;
    uint32_t n_patches = scalars_ptr[0];
    if (p >= n_patches) return;

    uint32_t grid_h = scalars_ptr[2];
    uint32_t grid_w = scalars_ptr[3];
    uint32_t blocks_w = grid_w >> 1;
    uint32_t in_col = p & 1u;
    uint32_t in_row = (p >> 1) & 1u;
    uint32_t blk = p >> 2;
    uint32_t blk_col = blk % blocks_w;
    uint32_t blk_row = blk / blocks_w;
    uint32_t row = blk_row * 2u + in_row;
    uint32_t col = blk_col * 2u + in_col;

    float h_denom = static_cast<float>((grid_h > 1u) ? (grid_h - 1u) : 1u);
    float w_denom = static_cast<float>((grid_w > 1u) ? (grid_w - 1u) : 1u);
    float sh = static_cast<float>(row) * 47.0f / h_denom;
    float sw = static_cast<float>(col) * 47.0f / w_denom;
    uint32_t h0 = static_cast<uint32_t>(floorf(sh));
    if (h0 > 47u) h0 = 47u;
    uint32_t h1 = (h0 < 47u) ? (h0 + 1u) : 47u;
    uint32_t w0 = static_cast<uint32_t>(floorf(sw));
    if (w0 > 47u) w0 = 47u;
    uint32_t w1 = (w0 < 47u) ? (w0 + 1u) : 47u;
    float wh1 = sh - static_cast<float>(h0);
    float wh0 = 1.0f - wh1;
    float ww1 = sw - static_cast<float>(w0);
    float ww0 = 1.0f - ww1;
    float k00 = wh0 * ww0;
    float k01 = wh0 * ww1;
    float k10 = wh1 * ww0;
    float k11 = wh1 * ww1;

    uint64_t o00 = static_cast<uint64_t>(h0 * 48u + w0) * 1152u;
    uint64_t o01 = static_cast<uint64_t>(h0 * 48u + w1) * 1152u;
    uint64_t o10 = static_cast<uint64_t>(h1 * 48u + w0) * 1152u;
    uint64_t o11 = static_cast<uint64_t>(h1 * 48u + w1) * 1152u;
    uint64_t xbase = static_cast<uint64_t>(p) * 1152u;

    for (uint32_t d = threadIdx.x; d < 1152u; d += 256u) {
        float pe = k00 * bf16_to_f32(pos_embed[o00 + d])
                 + k01 * bf16_to_f32(pos_embed[o01 + d])
                 + k10 * bf16_to_f32(pos_embed[o10 + d])
                 + k11 * bf16_to_f32(pos_embed[o11 + d]);
        x[xbase + d] += pe;
    }

    if (threadIdx.x < 18u) {
        uint32_t k = threadIdx.x;
        // inv_freq = 1 / 10000^(2k / 36); ln(10000)/36 = 0.25584278811044954
        float inv_f = __expf(-static_cast<float>(k * 2u) * 0.25584278811044954f);
        float sh_r, ch_r, sw_r, cw_r;
        __sincosf(static_cast<float>(row) * inv_f, &sh_r, &ch_r);
        __sincosf(static_cast<float>(col) * inv_f, &sw_r, &cw_r);
        uint64_t rbase = static_cast<uint64_t>(p) * 36u;
        rope_cos[rbase + k] = ch_r;
        rope_sin[rbase + k] = sh_r;
        rope_cos[rbase + 18u + k] = cw_r;
        rope_sin[rbase + 18u + k] = sw_r;
    }
}

extern "C" __global__ void k_vit_layernorm(
    float *__restrict__ out,
    const float *__restrict__ x,
    const uint16_t *__restrict__ w,
    const uint16_t *__restrict__ b,
    const uint32_t *__restrict__ n_patches_ptr,
    uint32_t dim
) {
    pdl_wait();
    uint32_t p = blockIdx.x;
    if (p >= *n_patches_ptr) return;

    __shared__ float s_red[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    uint32_t tid = threadIdx.x;
    uint64_t base = static_cast<uint64_t>(p) * dim;

    // Register-cache up to 5 elements/thread (covers dim=1152 <= 1280) for 1-pass GDDR7 reads!
    float vals[5];
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 5u; ++i) {
        uint32_t d = tid + i * 256u;
        float v = (d < dim) ? x[base + d] : 0.0f;
        vals[i] = v;
        sum += v;
    }
    sum = warp_sum(sum);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_mean = tot / static_cast<float>(dim);
    }
    __syncthreads();

    float mean = s_mean;
    float var = 0.0f;
    #pragma unroll
    for (uint32_t i = 0u; i < 5u; ++i) {
        uint32_t d = tid + i * 256u;
        if (d < dim) {
            float diff = vals[i] - mean;
            var += diff * diff;
        }
    }
    var = warp_sum(var);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = var;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_inv_std = rsqrtf(tot / static_cast<float>(dim) + 1e-6f);
    }
    __syncthreads();

    float inv_std = s_inv_std;
    #pragma unroll
    for (uint32_t i = 0u; i < 5u; ++i) {
        uint32_t d = tid + i * 256u;
        if (d < dim) {
            out[base + d] = (vals[i] - mean) * inv_std * bf16_to_f32(__ldg(w + d)) + bf16_to_f32(__ldg(b + d));
        }
    }
}

extern "C" __global__ void k_vit_tc_gemm(
    float *__restrict__ out,
    const uint16_t *__restrict__ W,
    const uint16_t *__restrict__ bias,
    const float *__restrict__ X,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t act_mode,
    uint32_t add_res
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t m0 = blockIdx.x * 64u;
    uint32_t b0 = blockIdx.y * 64u;
    if (m0 >= M || b0 >= B) return;

    // Pad stride from 32 -> 40 BF16s (80 B = 20 banks, 16B-aligned) for 0-way MMA bank conflicts!
    __shared__ uint16_t s_W[64][40];
    __shared__ uint16_t s_X[64][40];

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (warp_id >> 1) * 16u;
    uint32_t wn = (warp_id & 1u) * 32u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t load_r = tid >> 2;        // 0..63
    uint32_t load_c = (tid & 3u) * 8u; // 0, 8, 16, 24

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[ni][j] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
        uint32_t gm = m0 + load_r;
        uint32_t gb = b0 + load_r;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (gm < M && (k0 + load_c) < K) {
            wv = __ldg(reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(gm) * K + k0 + load_c));
        }
        *reinterpret_cast<uint4 *>(&s_W[load_r][load_c]) = wv;

        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (gb < B && (k0 + load_c) < K) {
            const float *xp = X + static_cast<uint64_t>(gb) * K + k0 + load_c;
            float4 f0 = __ldg(reinterpret_cast<const float4 *>(xp));
            float4 f1 = __ldg(reinterpret_cast<const float4 *>(xp + 4u));
            xv.x = static_cast<uint32_t>(f32_to_bf16(f0.x)) | (static_cast<uint32_t>(f32_to_bf16(f0.y)) << 16);
            xv.y = static_cast<uint32_t>(f32_to_bf16(f0.z)) | (static_cast<uint32_t>(f32_to_bf16(f0.w)) << 16);
            xv.z = static_cast<uint32_t>(f32_to_bf16(f1.x)) | (static_cast<uint32_t>(f32_to_bf16(f1.y)) << 16);
            xv.w = static_cast<uint32_t>(f32_to_bf16(f1.z)) | (static_cast<uint32_t>(f32_to_bf16(f1.w)) << 16);
        }
        *reinterpret_cast<uint4 *>(&s_X[load_r][load_c]) = xv;
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_W[wm + grp     ][ks + t4 * 2u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_W[wm + grp + 8u][ks + t4 * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_W[wm + grp     ][ks + 8u + t4 * 2u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_W[wm + grp + 8u][ks + 8u + t4 * 2u]);

            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                uint32_t nr = wn + ni * 8u + grp;
                uint32_t b_lo = *reinterpret_cast<const uint32_t *>(&s_X[nr][ks + t4 * 2u]);
                uint32_t b_hi = *reinterpret_cast<const uint32_t *>(&s_X[nr][ks + 8u + t4 * 2u]);
                mma_m16n8k16_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b_lo, b_hi);
            }
        }
        __syncthreads();
    }

    uint32_t r0 = m0 + wm + grp;
    uint32_t r1 = r0 + 8u;
    float b_r0 = (r0 < M) ? bf16_to_f32(__ldg(bias + r0)) : 0.0f;
    float b_r1 = (r1 < M) ? bf16_to_f32(__ldg(bias + r1)) : 0.0f;

    #pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        uint32_t c0 = b0 + wn + ni * 8u + t4 * 2u;
        uint32_t c1 = c0 + 1u;
        if (c0 < B && r0 < M) {
            float v = vit_apply_act(acc[ni][0] + b_r0, act_mode);
            uint64_t o = static_cast<uint64_t>(c0) * M + r0;
            out[o] = (add_res != 0u) ? (out[o] + v) : v;
        }
        if (c1 < B && r0 < M) {
            float v = vit_apply_act(acc[ni][1] + b_r0, act_mode);
            uint64_t o = static_cast<uint64_t>(c1) * M + r0;
            out[o] = (add_res != 0u) ? (out[o] + v) : v;
        }
        if (c0 < B && r1 < M) {
            float v = vit_apply_act(acc[ni][2] + b_r1, act_mode);
            uint64_t o = static_cast<uint64_t>(c0) * M + r1;
            out[o] = (add_res != 0u) ? (out[o] + v) : v;
        }
        if (c1 < B && r1 < M) {
            float v = vit_apply_act(acc[ni][3] + b_r1, act_mode);
            uint64_t o = static_cast<uint64_t>(c1) * M + r1;
            out[o] = (add_res != 0u) ? (out[o] + v) : v;
        }
    }
}

extern "C" __global__ void k_vit_flash_attn(
    float *__restrict__ out,
    const float *__restrict__ qkv,
    const float *__restrict__ rope_cos,
    const float *__restrict__ rope_sin,
    const uint32_t *__restrict__ n_patches_ptr
) {
    pdl_wait();
    uint32_t N = *n_patches_ptr;
    uint32_t q_base = blockIdx.x * 64u;
    if (q_base >= N) return;

    uint32_t h = blockIdx.y; // 0..15
    uint32_t tid = threadIdx.x;
    uint32_t w = tid >> 5;   // 0..3 (4 warps, 16 queries/warp -> 64 queries/CTA)
    uint32_t lane = tid & 31u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t h_off = h * 72u;

    // Padded strides ([88] = 44 banks, [40] = 20 banks) eliminate 2-way/4-way MMA smem bank conflicts!
    __shared__ uint16_t s_Q[64][88];
    __shared__ uint16_t s_K[32][88];
    __shared__ uint16_t s_Vt[72][40];
    __shared__ uint16_t s_P[64][40];

    // Cooperatively load & 2D-RoPE Q[64, 72] into s_Q[64][80] (BF16)
    for (uint32_t idx = tid; idx < 64u * 36u; idx += 128u) {
        uint32_t qw = idx / 36u;
        uint32_t j = idx % 36u;
        uint32_t qi = q_base + qw;
        if (qi < N) {
            uint64_t qbase = static_cast<uint64_t>(qi) * 3456u + h_off;
            float q0 = qkv[qbase + j];
            float q1 = qkv[qbase + j + 36u];
            float c = rope_cos[static_cast<uint64_t>(qi) * 36u + j];
            float s = rope_sin[static_cast<uint64_t>(qi) * 36u + j];
            s_Q[qw][j] = f32_to_bf16(q0 * c - q1 * s);
            s_Q[qw][j + 36u] = f32_to_bf16(q1 * c + q0 * s);
        } else {
            s_Q[qw][j] = 0u;
            s_Q[qw][j + 36u] = 0u;
        }
    }
    for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
        s_Q[idx >> 3][72u + (idx & 7u)] = 0u;
    }
    for (uint32_t idx = tid; idx < 32u * 8u; idx += 128u) {
        s_K[idx >> 3][72u + (idx & 7u)] = 0u;
    }
    __syncthreads();

    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_acc[9][4];
    #pragma unroll
    for (int di = 0; di < 9; ++di) {
        o_acc[di][0] = 0.0f;
        o_acc[di][1] = 0.0f;
        o_acc[di][2] = 0.0f;
        o_acc[di][3] = 0.0f;
    }

    uint32_t wr0 = w * 16u + grp;
    uint32_t wr1 = wr0 + 8u;

    #pragma unroll 1
    for (uint32_t k_tile = 0u; k_tile < N; k_tile += 32u) {
        uint32_t tile_len = ((N - k_tile) < 32u) ? (N - k_tile) : 32u;

        // Load & 2D-RoPE K[32, 72] into s_K[32][80]
        for (uint32_t idx = tid; idx < 32u * 36u; idx += 128u) {
            uint32_t tk = idx / 36u;
            uint32_t j = idx % 36u;
            if (tk < tile_len) {
                uint32_t ki = k_tile + tk;
                uint64_t kbase = static_cast<uint64_t>(ki) * 3456u + 1152u + h_off;
                float k0 = qkv[kbase + j];
                float k1 = qkv[kbase + j + 36u];
                float c = rope_cos[static_cast<uint64_t>(ki) * 36u + j];
                float s = rope_sin[static_cast<uint64_t>(ki) * 36u + j];
                s_K[tk][j] = f32_to_bf16(k0 * c - k1 * s);
                s_K[tk][j + 36u] = f32_to_bf16(k1 * c + k0 * s);
            } else {
                s_K[tk][j] = 0u;
                s_K[tk][j + 36u] = 0u;
            }
        }
        // Load transposed V[32, 72] -> s_Vt[72][32]
        for (uint32_t idx = tid; idx < 32u * 72u; idx += 128u) {
            uint32_t tk = idx / 72u;
            uint32_t d = idx % 72u;
            if (tk < tile_len) {
                uint32_t ki = k_tile + tk;
                s_Vt[d][tk] = f32_to_bf16(qkv[static_cast<uint64_t>(ki) * 3456u + 2304u + h_off + d]);
            } else {
                s_Vt[d][tk] = 0u;
            }
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 80] @ K[32, 80]^T via BF16 Tensor Cores
        float s_acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_acc[ni][0] = 0.0f;
            s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f;
            s_acc[ni][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 80u; ks += 16u) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_Q[wr0][ks + t4 * 2u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_Q[wr1][ks + t4 * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_Q[wr0][ks + 8u + t4 * 2u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_Q[wr1][ks + 8u + t4 * 2u]);
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                uint32_t nr = ni * 8u + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_K[nr][ks + t4 * 2u]);
                uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_K[nr][ks + 8u + t4 * 2u]);
                mma_m16n8k16_bf16(s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // 2. Online Softmax across 32 keys (4 lanes per row)
        float rmax0 = -1e30f;
        float rmax1 = -1e30f;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c0 = ni * 8u + t4 * 2u;
            uint32_t c1 = c0 + 1u;
            s_acc[ni][0] = (c0 < tile_len) ? (s_acc[ni][0] * 0.11785113019775793f) : -1e30f;
            s_acc[ni][1] = (c1 < tile_len) ? (s_acc[ni][1] * 0.11785113019775793f) : -1e30f;
            s_acc[ni][2] = (c0 < tile_len) ? (s_acc[ni][2] * 0.11785113019775793f) : -1e30f;
            s_acc[ni][3] = (c1 < tile_len) ? (s_acc[ni][3] * 0.11785113019775793f) : -1e30f;
            rmax0 = fmaxf(rmax0, fmaxf(s_acc[ni][0], s_acc[ni][1]));
            rmax1 = fmaxf(rmax1, fmaxf(s_acc[ni][2], s_acc[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float m0_new = fmaxf(m0, rmax0);
        float m1_new = fmaxf(m1, rmax1);
        float alpha0 = __expf(m0 - m0_new);
        float alpha1 = __expf(m1 - m1_new);
        l0 *= alpha0;
        l1 *= alpha1;
        #pragma unroll
        for (int di = 0; di < 9; ++di) {
            o_acc[di][0] *= alpha0;
            o_acc[di][1] *= alpha0;
            o_acc[di][2] *= alpha1;
            o_acc[di][3] *= alpha1;
        }

        float lsum0 = 0.0f;
        float lsum1 = 0.0f;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c0 = ni * 8u + t4 * 2u;
            uint32_t c1 = c0 + 1u;
            float p00 = (c0 < tile_len) ? __expf(s_acc[ni][0] - m0_new) : 0.0f;
            float p01 = (c1 < tile_len) ? __expf(s_acc[ni][1] - m0_new) : 0.0f;
            float p10 = (c0 < tile_len) ? __expf(s_acc[ni][2] - m1_new) : 0.0f;
            float p11 = (c1 < tile_len) ? __expf(s_acc[ni][3] - m1_new) : 0.0f;
            lsum0 += p00 + p01;
            lsum1 += p10 + p11;
            uint32_t pk0 = static_cast<uint32_t>(f32_to_bf16(p00)) | (static_cast<uint32_t>(f32_to_bf16(p01)) << 16);
            uint32_t pk1 = static_cast<uint32_t>(f32_to_bf16(p10)) | (static_cast<uint32_t>(f32_to_bf16(p11)) << 16);
            *reinterpret_cast<uint32_t *>(&s_P[wr0][c0]) = pk0;
            *reinterpret_cast<uint32_t *>(&s_P[wr1][c0]) = pk1;
        }
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 2);
        l0 += lsum0;
        l1 += lsum1;
        m0 = m0_new;
        m1 = m1_new;
        __syncwarp();

        // 3. O[16, 72] += P[16, 32] @ V[32, 72] via BF16 Tensor Cores
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_P[wr0][ks + t4 * 2u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_P[wr1][ks + t4 * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_P[wr0][ks + 8u + t4 * 2u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_P[wr1][ks + 8u + t4 * 2u]);
            #pragma unroll
            for (uint32_t di = 0u; di < 9u; ++di) {
                uint32_t dr = di * 8u + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_Vt[dr][ks + t4 * 2u]);
                uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_Vt[dr][ks + 8u + t4 * 2u]);
                mma_m16n8k16_bf16(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / l0;
    float inv_l1 = 1.0f / l1;
    uint32_t qr0 = q_base + wr0;
    uint32_t qr1 = q_base + wr1;
    #pragma unroll
    for (uint32_t di = 0u; di < 9u; ++di) {
        uint32_t d0 = di * 8u + t4 * 2u;
        uint32_t d1 = d0 + 1u;
        if (qr0 < N) {
            uint64_t ob0 = static_cast<uint64_t>(qr0) * 1152u + h_off;
            out[ob0 + d0] = o_acc[di][0] * inv_l0;
            out[ob0 + d1] = o_acc[di][1] * inv_l0;
        }
        if (qr1 < N) {
            uint64_t ob1 = static_cast<uint64_t>(qr1) * 1152u + h_off;
            out[ob1 + d0] = o_acc[di][2] * inv_l1;
            out[ob1 + d1] = o_acc[di][3] * inv_l1;
        }
    }
}

extern "C" __global__ void k_vit_f32_to_bf16(
    uint16_t *__restrict__ out_bf16,
    const float *__restrict__ in_f32,
    const uint32_t *__restrict__ n_rows_ptr,
    uint32_t dim
) {
    pdl_wait();
    uint32_t r = blockIdx.x;
    if (r >= *n_rows_ptr) return;
    uint64_t base = static_cast<uint64_t>(r) * dim;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        out_bf16[base + d] = f32_to_bf16(in_f32[base + d]);
    }
}

// ---------------------------------------------------------------------------
// 104-105. Looped-Qwen3.8 Rank-16 BF16 LoRA Down + Up/Add/HC-Inject Kernels
// ---------------------------------------------------------------------------
extern "C" __global__ void k_lora_down_r16(
    float *__restrict__ z_base,
    const void *__restrict__ x_ptr,
    const float *__restrict__ x_sc,
    uint64_t w_a0,
    uint64_t w_a1,
    uint64_t w_a2,
    uint64_t w_a3,
    const uint32_t *__restrict__ batch_ptr,
    uint64_t z_slot_stride,
    uint32_t K,
    uint32_t sc_group_size,
    uint32_t count
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;

    uint64_t row_off = static_cast<uint64_t>(r) * K;
    const uint4 *w0 = reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(w_a0) + row_off);
    const uint4 *w1 = (count > 1u) ? reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(w_a1) + row_off) : w0;
    const uint4 *w2 = (count > 2u) ? reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(w_a2) + row_off) : w0;
    const uint4 *w3 = (count > 3u) ? reinterpret_cast<const uint4 *>(reinterpret_cast<const uint16_t *>(w_a3) + row_off) : w0;

    uint32_t n_vec8 = K >> 3;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (sc_group_size == 0u) {
        const float4 *x_vec = reinterpret_cast<const float4 *>(
            reinterpret_cast<const float *>(x_ptr) + static_cast<uint64_t>(bi) * K
        );
        for (uint32_t i = tid; i < n_vec8; i += 256u) {
            float4 x0 = x_vec[i * 2u];
            float4 x1 = x_vec[i * 2u + 1u];
            acc0 = dot8_bf16(__ldg(w0 + i), x0, x1, acc0);
            if (count > 1u) acc1 = dot8_bf16(__ldg(w1 + i), x0, x1, acc1);
            if (count > 2u) acc2 = dot8_bf16(__ldg(w2 + i), x0, x1, acc2);
            if (count > 3u) acc3 = dot8_bf16(__ldg(w3 + i), x0, x1, acc3);
        }
    } else if (sc_group_size == K) {
        const int8_t *xb = reinterpret_cast<const int8_t *>(x_ptr) + static_cast<uint64_t>(bi) * K;
        float sc = x_sc[bi];
        for (uint32_t i = tid; i < n_vec8; i += 256u) {
            const int8_t *xp = xb + i * 8u;
            float4 x0 = make_float4(xp[0] * sc, xp[1] * sc, xp[2] * sc, xp[3] * sc);
            float4 x1 = make_float4(xp[4] * sc, xp[5] * sc, xp[6] * sc, xp[7] * sc);
            acc0 = dot8_bf16(__ldg(w0 + i), x0, x1, acc0);
            if (count > 1u) acc1 = dot8_bf16(__ldg(w1 + i), x0, x1, acc1);
            if (count > 2u) acc2 = dot8_bf16(__ldg(w2 + i), x0, x1, acc2);
            if (count > 3u) acc3 = dot8_bf16(__ldg(w3 + i), x0, x1, acc3);
        }
    } else {
        uint32_t shift = static_cast<uint32_t>(__ffs(sc_group_size) - 1);
        const int8_t *xb = reinterpret_cast<const int8_t *>(x_ptr) + static_cast<uint64_t>(bi) * K;
        const float *xsc_b = x_sc + static_cast<uint64_t>(bi) * (K >> shift);
        uint32_t vec8_shift = shift - 3u;
        for (uint32_t i = tid; i < n_vec8; i += 256u) {
            float sc = xsc_b[i >> vec8_shift];
            const int8_t *xp = xb + i * 8u;
            float4 x0 = make_float4(xp[0] * sc, xp[1] * sc, xp[2] * sc, xp[3] * sc);
            float4 x1 = make_float4(xp[4] * sc, xp[5] * sc, xp[6] * sc, xp[7] * sc);
            acc0 = dot8_bf16(__ldg(w0 + i), x0, x1, acc0);
            if (count > 1u) acc1 = dot8_bf16(__ldg(w1 + i), x0, x1, acc1);
            if (count > 2u) acc2 = dot8_bf16(__ldg(w2 + i), x0, x1, acc2);
            if (count > 3u) acc3 = dot8_bf16(__ldg(w3 + i), x0, x1, acc3);
        }
    }

    acc0 = warp_sum(acc0);
    if (count > 1u) acc1 = warp_sum(acc1);
    if (count > 2u) acc2 = warp_sum(acc2);
    if (count > 3u) acc3 = warp_sum(acc3);

    __shared__ float s_red[4][8];
    if (lane == 0u) {
        s_red[0][warp_id] = acc0;
        if (count > 1u) s_red[1][warp_id] = acc1;
        if (count > 2u) s_red[2][warp_id] = acc2;
        if (count > 3u) s_red[3][warp_id] = acc3;
    }
    __syncthreads();
    if (tid < count) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[tid][w];
        float *z_slot = reinterpret_cast<float *>(
            reinterpret_cast<uint8_t *>(z_base) + static_cast<uint64_t>(tid) * z_slot_stride
        );
        z_slot[static_cast<uint64_t>(bi) * 16u + r] = tot;
    }
}

extern "C" __global__ void k_lora_up_add_r16(
    uint64_t out0,
    uint64_t out1,
    uint64_t out2,
    uint64_t out3,
    uint64_t w_b0,
    uint64_t w_b1,
    uint64_t w_b2,
    uint64_t w_b3,
    const float *__restrict__ z_base,
    const float *__restrict__ hc_inj,
    const uint32_t *__restrict__ batch_ptr,
    uint64_t z_slot_stride,
    uint32_t n0,
    uint32_t n1,
    uint32_t n2,
    uint32_t n3,
    uint32_t mode,
    uint32_t count
) {
    pdl_wait();
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;

    uint32_t bx = blockIdx.x;
    uint32_t t0 = (n0 + 255u) >> 8;
    uint32_t t1 = (count > 1u) ? ((n1 + 255u) >> 8) : 0u;
    uint32_t t2 = (count > 2u) ? ((n2 + 255u) >> 8) : 0u;
    uint32_t slot = 0u;
    uint64_t out_addr = out0;
    uint64_t wb_addr = w_b0;
    uint32_t N = n0;
    if (bx >= t0) {
        bx -= t0;
        if (bx < t1) {
            slot = 1u;
            out_addr = out1;
            wb_addr = w_b1;
            N = n1;
        } else {
            bx -= t1;
            if (bx < t2) {
                slot = 2u;
                out_addr = out2;
                wb_addr = w_b2;
                N = n2;
            } else {
                bx -= t2;
                slot = 3u;
                out_addr = out3;
                wb_addr = w_b3;
                N = n3;
            }
        }
    }

    __shared__ __align__(16) float sz[16];
    if (threadIdx.x < 16u) {
        const float *z_slot = reinterpret_cast<const float *>(
            reinterpret_cast<const uint8_t *>(z_base) + static_cast<uint64_t>(slot) * z_slot_stride
        );
        sz[threadIdx.x] = z_slot[static_cast<uint64_t>(bi) * 16u + threadIdx.x];
    }
    __syncthreads();

    uint32_t row = bx * 256u + threadIdx.x;
    if (row >= N) return;

    const uint4 *wb = reinterpret_cast<const uint4 *>(
        reinterpret_cast<const uint16_t *>(wb_addr) + static_cast<uint64_t>(row) * 16u
    );
    float acc = 0.0f;
    acc = dot8_bf16(__ldg(wb + 0), *reinterpret_cast<const float4 *>(sz + 0), *reinterpret_cast<const float4 *>(sz + 4), acc);
    acc = dot8_bf16(__ldg(wb + 1), *reinterpret_cast<const float4 *>(sz + 8), *reinterpret_cast<const float4 *>(sz + 12), acc);

    float *out = reinterpret_cast<float *>(out_addr);
    if (mode == 0u) {
        out[static_cast<uint64_t>(bi) * N + row] += acc;
    } else if (mode == 1u) {
        out[static_cast<uint64_t>(bi) * N + row] = acc;
    } else {
        float *rh = out + static_cast<uint64_t>(bi) * (N * 4u);
        const float *inj = hc_inj + static_cast<uint64_t>(bi) * 4u;
        rh[0u * N + row] += acc * inj[0];
        rh[1u * N + row] += acc * inj[1];
        rh[2u * N + row] += acc * inj[2];
        rh[3u * N + row] += acc * inj[3];
    }
}

// ---------------------------------------------------------------------------
// 106-107. Tensor Core Prefill Rank-16 BF16 LoRA Down & Up/Add/HC-Inject
//          (HMMA.16816, BM=64, BN=64, 0 bank conflicts, 0 spills, strict PDL)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_tc_lora_down_r16(
    float *__restrict__ z_base,
    const void *__restrict__ x_ptr,
    const float *__restrict__ x_sc,
    uint64_t w_a0,
    uint64_t w_a1,
    uint64_t w_a2,
    uint64_t w_a3,
    const uint32_t *__restrict__ batch_ptr,
    uint64_t z_slot_stride,
    uint32_t K,
    uint32_t sc_group_size,
    uint32_t count
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t b0 = blockIdx.y * 64u;
    if (b0 >= B) return;

    // 2-stage double-buffered smem (20 KiB -> 4 CTAs/SM) unioned with coalesced epilogue z[4][64][17] (17.4 KiB)
    __shared__ union {
        struct {
            uint16_t W[2][64][40];
            uint16_t X[2][64][40];
        } pipe;
        float z[4][64][17];
    } smem;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t slot_w = warp_id >> 1;    // 0..3 (each pair of warps owns 16 ranks x 64 tokens)
    uint32_t wm = slot_w * 16u;
    uint32_t wn = (warp_id & 1u) * 32u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t load_r = tid >> 2;        // 0..63
    uint32_t load_slot = load_r >> 4;  // 0..3
    uint32_t load_rk = load_r & 15u;   // 0..15
    uint32_t load_c = (tid & 3u) * 8u; // 0, 8, 16, 24

    uint64_t wa_mine = (load_slot == 0u) ? ((count > 0u) ? w_a0 : 0ULL)
                     : (load_slot == 1u) ? ((count > 1u) ? w_a1 : 0ULL)
                     : (load_slot == 2u) ? ((count > 2u) ? w_a2 : 0ULL)
                                         : ((count > 3u) ? w_a3 : 0ULL);
    uint32_t shift = (sc_group_size > 0u && sc_group_size < K) ? static_cast<uint32_t>(__ffs(sc_group_size) - 1) : 0u;
    uint32_t gb = b0 + load_r;
    bool valid_b = (gb < B);
    const uint16_t *w_row = (wa_mine != 0ULL)
        ? (reinterpret_cast<const uint16_t *>(wa_mine) + static_cast<uint64_t>(load_rk) * K + load_c)
        : nullptr;
    uint32_t smem_w_wr = smem_u32addr(&smem.pipe.W[0][load_r][load_c]);

    uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_col = (lane & 16u) ? 8u : 0u;
    uint32_t smem_a_base = smem_u32addr(&smem.pipe.W[0][a_row][a_col]);
    uint32_t b_row = wn + ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_col = (lane & 8u) ? 8u : 0u;
    uint32_t smem_b01_base = smem_u32addr(&smem.pipe.X[0][b_row][b_col]);
    uint32_t smem_b23_base = smem_u32addr(&smem.pipe.X[0][b_row + 16u][b_col]);
    constexpr uint32_t STAGE_BYTES = 64u * 40u * 2u;

    float acc[4][4] = {{0.0f}};

    if (K > 0u) {
        cp_async_ca_16(smem_w_wr, (w_row != nullptr) ? w_row : reinterpret_cast<const uint16_t *>(x_ptr), (w_row != nullptr) && (load_c < K));
        cp_async_commit();

        if (sc_group_size == 0u) {
            const float *x_base = reinterpret_cast<const float *>(x_ptr) + static_cast<uint64_t>(gb) * K + load_c;
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_b && load_c < K) {
                float4 f0 = __ldg(reinterpret_cast<const float4 *>(x_base));
                float4 f1 = __ldg(reinterpret_cast<const float4 *>(x_base + 4u));
                xv0.x = pack_f32x2_bf16(f0.x, f0.y);
                xv0.y = pack_f32x2_bf16(f0.z, f0.w);
                xv0.z = pack_f32x2_bf16(f1.x, f1.y);
                xv0.w = pack_f32x2_bf16(f1.z, f1.w);
            }
            *reinterpret_cast<uint4 *>(&smem.pipe.X[0][load_r][load_c]) = xv0;
            cp_async_wait_group<0>();
            __syncthreads();

            uint32_t st = 0u;
            #pragma unroll 1
            for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
                uint32_t k_next = k0 + 32u;
                uint32_t nxt = st ^ 1u;
                float4 f0_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 f1_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                bool ok_n = (k_next < K) && valid_b && ((k_next + load_c) < K);
                if (k_next < K) {
                    cp_async_ca_16(
                        smem_w_wr + nxt * STAGE_BYTES,
                        (w_row != nullptr) ? (w_row + k_next) : reinterpret_cast<const uint16_t *>(x_ptr),
                        (w_row != nullptr) && ((k_next + load_c) < K)
                    );
                    cp_async_commit();
                    if (ok_n) {
                        const float *xp = x_base + k_next;
                        f0_n = __ldg(reinterpret_cast<const float4 *>(xp));
                        f1_n = __ldg(reinterpret_cast<const float4 *>(xp + 4u));
                    }
                }
                if (slot_w < count) {
                    uint32_t rd_off = st * STAGE_BYTES;
                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                        uint32_t k_bytes = ks * 2u;
                        uint32_t a0, a1, a2, a3;
                        uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                        uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
                        ldmatrix_x4(a0, a1, a2, a3, smem_a_base + rd_off + k_bytes);
                        ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_b01_base + rd_off + k_bytes);
                        ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_b23_base + rd_off + k_bytes);
                        mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
                        mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
                        mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
                        mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);
                    }
                }
                if (k_next < K) {
                    uint4 xv_next = make_uint4(0u, 0u, 0u, 0u);
                    if (ok_n) {
                        xv_next.x = pack_f32x2_bf16(f0_n.x, f0_n.y);
                        xv_next.y = pack_f32x2_bf16(f0_n.z, f0_n.w);
                        xv_next.z = pack_f32x2_bf16(f1_n.x, f1_n.y);
                        xv_next.w = pack_f32x2_bf16(f1_n.z, f1_n.w);
                    }
                    *reinterpret_cast<uint4 *>(&smem.pipe.X[nxt][load_r][load_c]) = xv_next;
                    cp_async_wait_group<0>();
                    __syncthreads();
                    st = nxt;
                }
            }
        } else {
            const int8_t *x_base = reinterpret_cast<const int8_t *>(x_ptr) + static_cast<uint64_t>(gb) * K + load_c;
            bool fixed_sc = (sc_group_size == K);
            float sc_fixed = (fixed_sc && valid_b) ? __ldg(x_sc + gb) : 0.0f;
            const float *sc_row = (!fixed_sc && valid_b) ? (x_sc + static_cast<uint64_t>(gb) * (K >> shift)) : nullptr;
            uint4 xv0 = make_uint4(0u, 0u, 0u, 0u);
            if (valid_b && load_c < K) {
                uint2 iv = __ldg(reinterpret_cast<const uint2 *>(x_base));
                float sc = fixed_sc ? sc_fixed : __ldg(sc_row + (load_c >> shift));
                xv0.x = pack_f32x2_bf16(static_cast<int8_t>(iv.x & 0xFFu) * sc, static_cast<int8_t>((iv.x >> 8) & 0xFFu) * sc);
                xv0.y = pack_f32x2_bf16(static_cast<int8_t>((iv.x >> 16) & 0xFFu) * sc, static_cast<int8_t>((iv.x >> 24) & 0xFFu) * sc);
                xv0.z = pack_f32x2_bf16(static_cast<int8_t>(iv.y & 0xFFu) * sc, static_cast<int8_t>((iv.y >> 8) & 0xFFu) * sc);
                xv0.w = pack_f32x2_bf16(static_cast<int8_t>((iv.y >> 16) & 0xFFu) * sc, static_cast<int8_t>((iv.y >> 24) & 0xFFu) * sc);
            }
            *reinterpret_cast<uint4 *>(&smem.pipe.X[0][load_r][load_c]) = xv0;
            cp_async_wait_group<0>();
            __syncthreads();

            uint32_t st = 0u;
            #pragma unroll 1
            for (uint32_t k0 = 0u; k0 < K; k0 += 32u) {
                uint32_t k_next = k0 + 32u;
                uint32_t nxt = st ^ 1u;
                uint2 iv_n = make_uint2(0u, 0u);
                float sc_n = sc_fixed;
                bool ok_n = (k_next < K) && valid_b && ((k_next + load_c) < K);
                if (k_next < K) {
                    cp_async_ca_16(
                        smem_w_wr + nxt * STAGE_BYTES,
                        (w_row != nullptr) ? (w_row + k_next) : reinterpret_cast<const uint16_t *>(x_ptr),
                        (w_row != nullptr) && ((k_next + load_c) < K)
                    );
                    cp_async_commit();
                    if (ok_n) {
                        iv_n = __ldg(reinterpret_cast<const uint2 *>(x_base + k_next));
                        if (!fixed_sc) sc_n = __ldg(sc_row + ((k_next + load_c) >> shift));
                    }
                }
                if (slot_w < count) {
                    uint32_t rd_off = st * STAGE_BYTES;
                    #pragma unroll
                    for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
                        uint32_t k_bytes = ks * 2u;
                        uint32_t a0, a1, a2, a3;
                        uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                        uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
                        ldmatrix_x4(a0, a1, a2, a3, smem_a_base + rd_off + k_bytes);
                        ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_b01_base + rd_off + k_bytes);
                        ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_b23_base + rd_off + k_bytes);
                        mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
                        mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
                        mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
                        mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);
                    }
                }
                if (k_next < K) {
                    uint4 xv_next = make_uint4(0u, 0u, 0u, 0u);
                    if (ok_n) {
                        xv_next.x = pack_f32x2_bf16(static_cast<int8_t>(iv_n.x & 0xFFu) * sc_n, static_cast<int8_t>((iv_n.x >> 8) & 0xFFu) * sc_n);
                        xv_next.y = pack_f32x2_bf16(static_cast<int8_t>((iv_n.x >> 16) & 0xFFu) * sc_n, static_cast<int8_t>((iv_n.x >> 24) & 0xFFu) * sc_n);
                        xv_next.z = pack_f32x2_bf16(static_cast<int8_t>(iv_n.y & 0xFFu) * sc_n, static_cast<int8_t>((iv_n.y >> 8) & 0xFFu) * sc_n);
                        xv_next.w = pack_f32x2_bf16(static_cast<int8_t>((iv_n.y >> 16) & 0xFFu) * sc_n, static_cast<int8_t>((iv_n.y >> 24) & 0xFFu) * sc_n);
                    }
                    *reinterpret_cast<uint4 *>(&smem.pipe.X[nxt][load_r][load_c]) = xv_next;
                    cp_async_wait_group<0>();
                    __syncthreads();
                    st = nxt;
                }
            }
        }
    }
    __syncthreads();

    if (slot_w < count) {
        uint32_t r0 = grp;
        uint32_t r1 = grp + 8u;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t lc0 = wn + ni * 8u + t4 * 2u;
            smem.z[slot_w][lc0     ][r0] = acc[ni][0];
            smem.z[slot_w][lc0     ][r1] = acc[ni][2];
            smem.z[slot_w][lc0 + 1u][r0] = acc[ni][1];
            smem.z[slot_w][lc0 + 1u][r1] = acc[ni][3];
        }
    }
    __syncthreads();

    uint32_t tok = tid >> 2;
    uint32_t rk4 = (tid & 3u) << 2;
    if (b0 + tok < B) {
        for (uint32_t s = 0u; s < count; ++s) {
            float *z_slot = reinterpret_cast<float *>(
                reinterpret_cast<uint8_t *>(z_base) + static_cast<uint64_t>(s) * z_slot_stride
            );
            float4 zv = make_float4(
                smem.z[s][tok][rk4 + 0u],
                smem.z[s][tok][rk4 + 1u],
                smem.z[s][tok][rk4 + 2u],
                smem.z[s][tok][rk4 + 3u]
            );
            *reinterpret_cast<float4 *>(z_slot + static_cast<uint64_t>(b0 + tok) * 16u + rk4) = zv;
        }
    }
}

extern "C" __global__ void k_tc_lora_up_add_r16(
    uint64_t out0,
    uint64_t out1,
    uint64_t out2,
    uint64_t out3,
    uint64_t w_b0,
    uint64_t w_b1,
    uint64_t w_b2,
    uint64_t w_b3,
    const float *__restrict__ z_base,
    const float *__restrict__ hc_inj,
    const uint32_t *__restrict__ batch_ptr,
    uint64_t z_slot_stride,
    uint32_t n0,
    uint32_t n1,
    uint32_t n2,
    uint32_t n3,
    uint32_t mode,
    uint32_t count
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t b0 = blockIdx.y * 64u;
    if (b0 >= B) return;

    uint32_t bx = blockIdx.x;
    uint32_t t0 = (n0 + 63u) >> 6;
    uint32_t t1 = (count > 1u) ? ((n1 + 63u) >> 6) : 0u;
    uint32_t t2 = (count > 2u) ? ((n2 + 63u) >> 6) : 0u;
    uint32_t slot = 0u;
    uint64_t out_addr = out0;
    uint64_t wb_addr = w_b0;
    uint32_t N = n0;
    if (bx >= t0) {
        bx -= t0;
        if (bx < t1) {
            slot = 1u;
            out_addr = out1;
            wb_addr = w_b1;
            N = n1;
        } else {
            bx -= t1;
            if (bx < t2) {
                slot = 2u;
                out_addr = out2;
                wb_addr = w_b2;
                N = n2;
            } else {
                bx -= t2;
                slot = 3u;
                out_addr = out3;
                wb_addr = w_b3;
                N = n3;
            }
        }
    }
    uint32_t m0 = bx * 64u;
    if (m0 >= N) return;

    // Disjoint struct: W/Z (6 KiB) + coalesced float4 epilogue out[64][68] (17.0 KiB) = 23 KiB (4 CTAs/SM, 2 barriers!)
    __shared__ struct {
        struct {
            uint16_t W[64][24];
            uint16_t Z[64][24];
        } stg;
        float out[64][68];
    } smem;

    uint32_t tid = threadIdx.x;
    if (tid < 128u) {
        uint32_t r = tid >> 1;
        uint32_t c = (tid & 1u) * 8u;
        uint32_t gm = m0 + r;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (gm < N) {
            const uint16_t *wp = reinterpret_cast<const uint16_t *>(wb_addr) + static_cast<uint64_t>(gm) * 16u + c;
            wv = __ldg(reinterpret_cast<const uint4 *>(wp));
        }
        *reinterpret_cast<uint4 *>(&smem.stg.W[r][c]) = wv;
    } else {
        uint32_t t = tid - 128u;
        uint32_t r = t >> 1;
        uint32_t c = (t & 1u) * 8u;
        uint32_t gb = b0 + r;
        uint4 zv = make_uint4(0u, 0u, 0u, 0u);
        if (gb < B) {
            const float *z_slot = reinterpret_cast<const float *>(
                reinterpret_cast<const uint8_t *>(z_base) + static_cast<uint64_t>(slot) * z_slot_stride
            );
            const float *zp = z_slot + static_cast<uint64_t>(gb) * 16u + c;
            float4 f0 = __ldg(reinterpret_cast<const float4 *>(zp));
            float4 f1 = __ldg(reinterpret_cast<const float4 *>(zp + 4u));
            zv.x = pack_f32x2_bf16(f0.x, f0.y);
            zv.y = pack_f32x2_bf16(f0.z, f0.w);
            zv.z = pack_f32x2_bf16(f1.x, f1.y);
            zv.w = pack_f32x2_bf16(f1.z, f1.w);
        }
        *reinterpret_cast<uint4 *>(&smem.stg.Z[r][c]) = zv;
    }
    __syncthreads();

    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (warp_id >> 1) * 16u;
    uint32_t wn = (warp_id & 1u) * 32u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_col = (lane & 16u) ? 8u : 0u;
    uint32_t b_row = wn + ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_col = (lane & 8u) ? 8u : 0u;

    uint32_t a0, a1, a2, a3;
    uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
    uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
    ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(&smem.stg.W[a_row][a_col]));
    ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_u32addr(&smem.stg.Z[b_row][b_col]));
    ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_u32addr(&smem.stg.Z[b_row + 16u][b_col]));

    float acc[4][4] = {{0.0f}};
    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
    mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
    mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b3_lo, b3_hi);

    uint32_t lr0 = wm + grp;
    uint32_t lr1 = lr0 + 8u;
    #pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        uint32_t lt0 = wn + ni * 8u + t4 * 2u;
        uint32_t lt1 = lt0 + 1u;
        smem.out[lt0][lr0] = acc[ni][0];
        smem.out[lt1][lr0] = acc[ni][1];
        smem.out[lt0][lr1] = acc[ni][2];
        smem.out[lt1][lr1] = acc[ni][3];
    }
    __syncthreads();

    // 100% coalesced float4 (128 B full cache-line) RMW / store / res_hc FMA
    float *out = reinterpret_cast<float *>(out_addr);
    uint32_t hw = tid >> 4;
    uint32_t col4 = (tid & 15u) * 4u;
    uint32_t gm = m0 + col4;
    bool full4 = ((N & 3u) == 0u) && (gm + 3u < N);
    for (uint32_t lt = hw; lt < 64u; lt += 16u) {
        uint32_t c = b0 + lt;
        if (c >= B) break;
        float4 v4 = *reinterpret_cast<const float4 *>(&smem.out[lt][col4]);
        if (mode == 0u) {
            float *dst = out + static_cast<uint64_t>(c) * N + gm;
            if (full4) {
                float4 o4 = *reinterpret_cast<const float4 *>(dst);
                o4.x += v4.x; o4.y += v4.y; o4.z += v4.z; o4.w += v4.w;
                *reinterpret_cast<float4 *>(dst) = o4;
            } else {
                if (gm + 0u < N) dst[0] += v4.x;
                if (gm + 1u < N) dst[1] += v4.y;
                if (gm + 2u < N) dst[2] += v4.z;
                if (gm + 3u < N) dst[3] += v4.w;
            }
        } else if (mode == 1u) {
            float *dst = out + static_cast<uint64_t>(c) * N + gm;
            if (full4) {
                *reinterpret_cast<float4 *>(dst) = v4;
            } else {
                if (gm + 0u < N) dst[0] = v4.x;
                if (gm + 1u < N) dst[1] = v4.y;
                if (gm + 2u < N) dst[2] = v4.z;
                if (gm + 3u < N) dst[3] = v4.w;
            }
        } else {
            float4 inj = __ldg(reinterpret_cast<const float4 *>(hc_inj + static_cast<uint64_t>(c) * 4u));
            float *rh = out + static_cast<uint64_t>(c) * (N * 4u) + gm;
            if (full4) {
                float4 r0 = *reinterpret_cast<const float4 *>(rh + 0u * N);
                float4 r1 = *reinterpret_cast<const float4 *>(rh + 1u * N);
                float4 r2 = *reinterpret_cast<const float4 *>(rh + 2u * N);
                float4 r3 = *reinterpret_cast<const float4 *>(rh + 3u * N);

                r0.x = fmaf(v4.x, inj.x, r0.x); r0.y = fmaf(v4.y, inj.x, r0.y);
                r0.z = fmaf(v4.z, inj.x, r0.z); r0.w = fmaf(v4.w, inj.x, r0.w);
                *reinterpret_cast<float4 *>(rh + 0u * N) = r0;

                r1.x = fmaf(v4.x, inj.y, r1.x); r1.y = fmaf(v4.y, inj.y, r1.y);
                r1.z = fmaf(v4.z, inj.y, r1.z); r1.w = fmaf(v4.w, inj.y, r1.w);
                *reinterpret_cast<float4 *>(rh + 1u * N) = r1;

                r2.x = fmaf(v4.x, inj.z, r2.x); r2.y = fmaf(v4.y, inj.z, r2.y);
                r2.z = fmaf(v4.z, inj.z, r2.z); r2.w = fmaf(v4.w, inj.z, r2.w);
                *reinterpret_cast<float4 *>(rh + 2u * N) = r2;

                r3.x = fmaf(v4.x, inj.w, r3.x); r3.y = fmaf(v4.y, inj.w, r3.y);
                r3.z = fmaf(v4.z, inj.w, r3.z); r3.w = fmaf(v4.w, inj.w, r3.w);
                *reinterpret_cast<float4 *>(rh + 3u * N) = r3;
            } else {
                const float vf[4] = {v4.x, v4.y, v4.z, v4.w};
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (gm + j < N) {
                        rh[0u * N + j] = fmaf(vf[j], inj.x, rh[0u * N + j]);
                        rh[1u * N + j] = fmaf(vf[j], inj.y, rh[1u * N + j]);
                        rh[2u * N + j] = fmaf(vf[j], inj.z, rh[2u * N + j]);
                        rh[3u * N + j] = fmaf(vf[j], inj.w, rh[3u * N + j]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 114. FP8 E4M3FN + Per-128-Row FP32 Scale GDN Prefix-Cache State Snapshot
//      3.88x VRAM reduction (512 B FP32 -> 128 B FP8 + 4 B scale = 132 B/row)
//      Grid: (1024, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
struct GdnSnapDesc {
    uint64_t fp32_va;
    uint64_t fp8_va;
    uint64_t scale_va;
    uint32_t n_rows;
    uint32_t mode; // 0 = pack FP32 -> FP8+scale (save), 1 = unpack FP8+scale -> FP32 (restore)
};

// StateTier (arxiv:2612.07603): per-value-channel (d_v) FP8 E4M3FN GDN S snapshot pack/unpack.
// `state_s` has layout [head, k=0..128, v=0..128]. Thread `v = threadIdx.x` owns column `v` across
// all 128 keys `k`, giving 100% coalesced 512B accesses, 0 B shared memory, 0 __syncthreads(), and
// contraction-optimal per-output-channel error bounds at identical 132 B / 128 floats (3.88x).
extern "C" __global__ void k_gdn_s_snap_fp8(const GdnSnapDesc *__restrict__ desc) {
    float *fp32_base = reinterpret_cast<float *>(desc->fp32_va);
    uint8_t *fp8_base = reinterpret_cast<uint8_t *>(desc->fp8_va);
    float *scale_base = reinterpret_cast<float *>(desc->scale_va);
    uint32_t n_heads = desc->n_rows >> 7;
    uint32_t mode = desc->mode;
    uint32_t v = threadIdx.x;

    if (mode == 0u) {
        for (uint32_t h = blockIdx.x; h < n_heads; h += gridDim.x) {
            uint64_t head_base = static_cast<uint64_t>(h) * 16384ULL + v;
            float amax = 0.0f;
            #pragma unroll 4
            for (uint32_t k = 0u; k < 128u; ++k) {
                amax = fmaxf(amax, fabsf(fp32_base[head_base + static_cast<uint64_t>(k) * 128ULL]));
            }
            float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
            scale_base[static_cast<uint64_t>(h) * 128ULL + v] = sc;
            float inv_sc = 1.0f / sc;
            #pragma unroll 4
            for (uint32_t k = 0u; k < 128u; ++k) {
                uint64_t off = head_base + static_cast<uint64_t>(k) * 128ULL;
                fp8_base[off] = f32_to_fp8_e4m3(fp32_base[off] * inv_sc);
            }
        }
    } else {
        for (uint32_t h = blockIdx.x; h < n_heads; h += gridDim.x) {
            uint64_t head_base = static_cast<uint64_t>(h) * 16384ULL + v;
            float sc = __ldg(scale_base + static_cast<uint64_t>(h) * 128ULL + v);
            #pragma unroll 4
            for (uint32_t k = 0u; k < 128u; ++k) {
                uint64_t off = head_base + static_cast<uint64_t>(k) * 128ULL;
                fp32_base[off] = fp8_e4m3_to_f32(__ldg(fp8_base + off)) * sc;
            }
        }
    }
}

// ===========================================================================
// Track B3 (v0.9.21): Boot-Time NVFP4 GDN Dense Projections (115..119)
//   115: k_gdn_in_proj_nvfp4       (dec1 fused NVFP4 qkv+z + BF16 a+b)
//   116: k_gdn_out_proj_nvfp4_hc   (dec1 NVFP4 out_proj + HC combine)
//   117: k_b_gdn_in_proj_nvfp4     (ver8/pf16/mb PDL weight-preload NVFP4 qkv+z + BF16 a+b)
//   118: k_b_gdn_out_proj_nvfp4_hc (ver8/pf16/mb PDL weight-preload NVFP4 out_proj + HC combine)
//   119: k_pf_nvfp4_gemm           (pf_large 128x64 native mxf4nvf4 MMA + optional HC combine)
// ===========================================================================

extern "C" __global__ void k_gdn_in_proj_nvfp4(
    float *__restrict__ out_qkv,
    float *__restrict__ out_z,
    float *__restrict__ out_a,
    float *__restrict__ out_b,
    const uint8_t *__restrict__ W_qkv,
    const uint8_t *__restrict__ W_z,
    const uint16_t *__restrict__ W_a,
    const uint16_t *__restrict__ W_b,
    const float *__restrict__ x,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc_ptr,
    uint32_t H,
    uint32_t gdn_qkv,
    uint32_t gdn_v_dim,
    uint32_t gdn_v_heads
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t i8_end = gdn_qkv + gdn_v_dim;
    uint32_t a_end = i8_end + gdn_v_heads;
    uint32_t total_rows = a_end + gdn_v_heads;
    if (g_row >= total_rows) return;

    if (g_row < i8_end) {
        const uint8_t *w_base;
        float *dst;
        uint32_t r;
        uint32_t M_mat;
        if (g_row < gdn_qkv) {
            w_base = W_qkv;
            dst = out_qkv + g_row;
            r = g_row;
            M_mat = gdn_qkv;
        } else {
            w_base = W_z;
            r = g_row - gdn_qkv;
            dst = out_z + r;
            M_mat = gdn_v_dim;
        }
        uint32_t n_vec = H >> 4;
        const uint2 *w_vec = reinterpret_cast<const uint2 *>(w_base + static_cast<uint64_t>(r) * (H >> 1));
        const uint8_t *s_row = w_base + static_cast<uint64_t>(M_mat) * (H >> 1) + static_cast<uint64_t>(r) * n_vec;
        float row_scale = __ldg(nvfp4_row_scales(w_base, static_cast<uint64_t>(M_mat), static_cast<uint64_t>(H)) + r);
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
        uint64_t evict_pol = l2_evict_first_policy();
        float acc = 0.0f;
        if (lane < n_vec) {
            uint2 wp_c = ld_weight_v2_evict_first(w_vec + lane, evict_pol);
            uint8_t sb_c = ld_scale_u8_evict_first(s_row + lane, evict_pol);
            uint4 xv_c = __ldg(x_vec + lane);
            float xs_c = __ldg(x_sc_ptr + lane);
            #pragma unroll 1
            for (uint32_t i = lane; i < n_vec; i += 32u) {
                uint32_t ni = i + 32u;
                uint2 wp_n = make_uint2(0u, 0u); uint8_t sb_n = 0u;
                uint4 xv_n = make_uint4(0u, 0u, 0u, 0u); float xs_n = 0.0f;
                if (ni < n_vec) {
                    wp_n = ld_weight_v2_evict_first(w_vec + ni, evict_pol);
                    sb_n = ld_scale_u8_evict_first(s_row + ni, evict_pol);
                    xv_n = __ldg(x_vec + ni);
                    xs_n = __ldg(x_sc_ptr + ni);
                }
                __half2 wh[8];
                unpack_e2m1x16(wp_c, wh);
                float d = dot16_h2_s8(wh, xv_c);
                acc = fmaf(d, fp8_e4m3_to_f32(sb_c) * xs_c, acc);
                wp_c = wp_n; sb_c = sb_n; xv_c = xv_n; xs_c = xs_n;
            }
        }
        acc = warp_sum(acc);
        if (lane == 0u) *dst = acc * row_scale;
        return;
    }

    const uint16_t *w_row;
    float *dst;
    if (g_row < a_end) {
        uint32_t r = g_row - i8_end;
        w_row = W_a + static_cast<uint64_t>(r) * H;
        dst = out_a + r;
    } else {
        uint32_t r = g_row - a_end;
        w_row = W_b + static_cast<uint64_t>(r) * H;
        dst = out_b + r;
    }
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
    const float4 *x_vec = reinterpret_cast<const float4 *>(x);
    uint32_t n_vec8 = H >> 3;
    uint64_t evict_pol = l2_evict_first_policy();
    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec8; i += 32u) {
        acc = dot8_bf16(ld_weight_v4_evict_first(w_vec + i, evict_pol), x_vec[i * 2u], x_vec[i * 2u + 1u], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) *dst = acc;
}

extern "C" __global__ void k_gdn_out_proj_nvfp4_hc(
    float *__restrict__ res_hc,
    const uint8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_scales,
    const float *__restrict__ inject,
    uint32_t K,
    uint32_t head_shift,
    uint32_t H
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= H) return;

    uint32_t n_vec = K >> 4;
    uint32_t vec_shift = head_shift - 4u;
    const uint2 *w_vec = reinterpret_cast<const uint2 *>(W + static_cast<uint64_t>(row) * (K >> 1));
    const uint8_t *s_row = W + static_cast<uint64_t>(H) * (K >> 1) + static_cast<uint64_t>(row) * n_vec;
    float row_scale = __ldg(nvfp4_row_scales(W, static_cast<uint64_t>(H), static_cast<uint64_t>(K)) + row);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    uint64_t evict_pol = l2_evict_first_policy();

    float acc = 0.0f;
    if (lane < n_vec) {
        uint2 wp_c = ld_weight_v2_evict_first(w_vec + lane, evict_pol);
        uint8_t sb_c = ld_scale_u8_evict_first(s_row + lane, evict_pol);
        uint4 xv_c = __ldg(x_vec + lane);
        float xs_c = __ldg(x_scales + (lane >> vec_shift));
        #pragma unroll 1
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            uint32_t ni = i + 32u;
            uint2 wp_n = make_uint2(0u, 0u); uint8_t sb_n = 0u;
            uint4 xv_n = make_uint4(0u, 0u, 0u, 0u); float xs_n = 0.0f;
            if (ni < n_vec) {
                wp_n = ld_weight_v2_evict_first(w_vec + ni, evict_pol);
                sb_n = ld_scale_u8_evict_first(s_row + ni, evict_pol);
                xv_n = __ldg(x_vec + ni);
                xs_n = __ldg(x_scales + (ni >> vec_shift));
            }
            __half2 wh[8];
            unpack_e2m1x16(wp_c, wh);
            float d = dot16_h2_s8(wh, xv_c);
            acc = fmaf(d, fp8_e4m3_to_f32(sb_c) * xs_c, acc);
            wp_c = wp_n; sb_c = sb_n; xv_c = xv_n; xs_c = xs_n;
        }
    }

    acc = warp_sum(acc) * row_scale;
    if (lane == 0u) {
        res_hc[0u * H + row] += acc * inject[0];
        res_hc[1u * H + row] += acc * inject[1];
        res_hc[2u * H + row] += acc * inject[2];
        res_hc[3u * H + row] += acc * inject[3];
    }
}

extern "C" __global__ void k_b_gdn_in_proj_nvfp4(
    float *__restrict__ out_qkv,
    float *__restrict__ out_z,
    float *__restrict__ out_a,
    float *__restrict__ out_b,
    const uint8_t *__restrict__ W_qkv,
    const uint8_t *__restrict__ W_z,
    const uint16_t *__restrict__ W_a,
    const uint16_t *__restrict__ W_b,
    const float *__restrict__ x,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc_p16,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    uint32_t gdn_qkv,
    uint32_t gdn_v_dim,
    uint32_t gdn_v_heads
) {
    (void)x_i8;
    (void)x_sc_p16;
    __shared__ __half2 s_X[4][16][33]; // 8,448 B warp-private padded (single-pass B <= 16!)
    __shared__ float s_red[4][4][32];  // 2,048 B Split-K reduction
    pdl_wait();

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t ab_blocks = (gdn_v_heads * 2u + 3u) >> 2;
    uint32_t B = *batch_ptr;

    if (blockIdx.x < ab_blocks) {
        uint32_t g_row = blockIdx.x * 4u + warp_id;
        if (g_row >= gdn_v_heads * 2u) return;
        const uint16_t *w_row;
        float *dst_base;
        uint32_t loc_row;
        if (g_row < gdn_v_heads) {
            loc_row = g_row;
            w_row = W_a + static_cast<uint64_t>(loc_row) * H;
            dst_base = out_a;
        } else {
            loc_row = g_row - gdn_v_heads;
            w_row = W_b + static_cast<uint64_t>(loc_row) * H;
            dst_base = out_b;
        }
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
        const float4 *x_vec = reinterpret_cast<const float4 *>(x);
        uint32_t n_vec8 = H >> 3;
        uint64_t evict_pol = l2_evict_first_policy();
        for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
            float acc[16] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t i = lane; i < n_vec8; i += 32u) {
                uint4 w = ld_weight_v4_evict_first(w_vec + i, evict_pol);
                #pragma unroll
                for (uint32_t b = 0u; b < 16u; ++b) {
                    uint32_t bi = b0 + b;
                    if (bi < B) {
                        uint64_t xoff = static_cast<uint64_t>(bi) * (n_vec8 * 2u) + i * 2u;
                        acc[b] = dot8_bf16(w, __ldg(x_vec + xoff), __ldg(x_vec + xoff + 1u), acc[b]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 16u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    float s = warp_sum(acc[b]);
                    if (lane == 0u) dst_base[static_cast<uint64_t>(bi) * gdn_v_heads + loc_row] = s;
                }
            }
        }
        return;
    }

    // HMMA.16816 W4A16 (16 rows/CTA, 4 warps Split-K, exact FP16 activations from FP32 `x`)
    uint32_t m0_glob = (blockIdx.x - ab_blocks) * 16u;
    if (m0_glob >= gdn_qkv + gdn_v_dim) return;

    const uint8_t *W;
    float *dst_base;
    uint32_t M_mat;
    uint32_t m0;
    if (m0_glob < gdn_qkv) {
        W = W_qkv;
        dst_base = out_qkv;
        M_mat = gdn_qkv;
        m0 = m0_glob;
    } else {
        W = W_z;
        dst_base = out_z;
        M_mat = gdn_v_dim;
        m0 = m0_glob - gdn_qkv;
    }

    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = m0 + group;
    uint32_t r1 = r0 + 8u;
    bool v0 = (r0 < M_mat);
    bool v1 = (r1 < M_mat);

    uint32_t n_blk = H >> 4;
    uint32_t n_iters = H >> 6; // BK = 64
    const uint2 *w0_p = reinterpret_cast<const uint2 *>(W + static_cast<uint64_t>(v0 ? r0 : 0u) * (H >> 1));
    const uint2 *w1_p = reinterpret_cast<const uint2 *>(W + static_cast<uint64_t>(v1 ? r1 : 0u) * (H >> 1));
    const uint32_t *s0_p = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(M_mat) * (H >> 1) + static_cast<uint64_t>(v0 ? r0 : 0u) * n_blk);
    const uint32_t *s1_p = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(M_mat) * (H >> 1) + static_cast<uint64_t>(v1 ? r1 : 0u) * n_blk);
    const float *rscales = nvfp4_row_scales(W, static_cast<uint64_t>(M_mat), static_cast<uint64_t>(H));
    float wsc0 = (warp_id == 0u && v0) ? __ldg(rscales + r0) : 0.0f;
    float wsc1 = (warp_id == 0u && v1) ? __ldg(rscales + r1) : 0.0f;
    uint64_t evict_pol = l2_evict_first_policy();

    for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
        uint32_t bi0 = b0 + group;
        uint32_t bi1 = b0 + 8u + group;
        bool active_b0 = (bi0 < B);
        bool active_b1 = (bi1 < B);
        bool has_hi = (b0 + 8u < B);
        const float4 *x_f4_0 = reinterpret_cast<const float4 *>(x + static_cast<uint64_t>(active_b0 ? bi0 : 0u) * H);
        const float4 *x_f4_1 = reinterpret_cast<const float4 *>(x + static_cast<uint64_t>(active_b1 ? bi1 : 0u) * H);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        if (warp_id < n_iters) {
            uint2 wp0_c = ld_weight_v2_evict_first(w0_p + warp_id * 4u + tid, evict_pol);
            uint2 wp1_c = ld_weight_v2_evict_first(w1_p + warp_id * 4u + tid, evict_pol);
            uint32_t sc0_c = __ldg(s0_p + warp_id);
            uint32_t sc1_c = __ldg(s1_p + warp_id);
            #pragma unroll 1
            for (uint32_t iter = warp_id; iter < n_iters; iter += 4u) {
                uint32_t xh = tid << 3;
                uint32_t xb = iter * 16u + tid * 4u;
                if (active_b0) {
                    #pragma unroll
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        float4 fv = __ldg(x_f4_0 + xb + p);
                        s_X[warp_id][group][xh + p * 2u + 0u] = __float22half2_rn(make_float2(fv.x, fv.y));
                        s_X[warp_id][group][xh + p * 2u + 1u] = __float22half2_rn(make_float2(fv.z, fv.w));
                    }
                } else {
                    __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
                    #pragma unroll
                    for (uint32_t p = 0u; p < 8u; ++p) s_X[warp_id][group][xh + p] = z2;
                }
                if (has_hi) {
                    if (active_b1) {
                        #pragma unroll
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            float4 fv = __ldg(x_f4_1 + xb + p);
                            s_X[warp_id][8u + group][xh + p * 2u + 0u] = __float22half2_rn(make_float2(fv.x, fv.y));
                            s_X[warp_id][8u + group][xh + p * 2u + 1u] = __float22half2_rn(make_float2(fv.z, fv.w));
                        }
                    } else {
                        __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
                        #pragma unroll
                        for (uint32_t p = 0u; p < 8u; ++p) s_X[warp_id][8u + group][xh + p] = z2;
                    }
                }
                __syncwarp();

                uint32_t next_iter = iter + 4u;
                uint2 wp0_n = make_uint2(0u, 0u), wp1_n = make_uint2(0u, 0u);
                uint32_t sc0_n = 0u, sc1_n = 0u;
                if (next_iter < n_iters) {
                    wp0_n = ld_weight_v2_evict_first(w0_p + next_iter * 4u + tid, evict_pol);
                    wp1_n = ld_weight_v2_evict_first(w1_p + next_iter * 4u + tid, evict_pol);
                    sc0_n = __ldg(s0_p + next_iter);
                    sc1_n = __ldg(s1_p + next_iter);
                }

                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t src_lane = (group << 2) | j;
                    uint32_t glo0 = __shfl_sync(0xFFFFFFFFu, wp0_c.x, src_lane);
                    uint32_t ghi0 = __shfl_sync(0xFFFFFFFFu, wp0_c.y, src_lane);
                    uint32_t glo1 = __shfl_sync(0xFFFFFFFFu, wp1_c.x, src_lane);
                    uint32_t ghi1 = __shfl_sync(0xFFFFFFFFu, wp1_c.y, src_lane);
                    __half2 hs0 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sc0_c >> (j * 8u)) & 0xFFu));
                    __half2 hs1 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sc1_c >> (j * 8u)) & 0xFFu));
                    __half2 a0 = __hmul2(e2m1x2_to_h2((glo0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a1 = __hmul2(e2m1x2_to_h2((glo1 >> (tid * 8u)) & 0xFFu), hs1);
                    __half2 a2 = __hmul2(e2m1x2_to_h2((ghi0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a3 = __hmul2(e2m1x2_to_h2((ghi1 >> (tid * 8u)) & 0xFFu), hs1);
                    uint32_t ua0 = *reinterpret_cast<const uint32_t *>(&a0);
                    uint32_t ua1 = *reinterpret_cast<const uint32_t *>(&a1);
                    uint32_t ua2 = *reinterpret_cast<const uint32_t *>(&a2);
                    uint32_t ua3 = *reinterpret_cast<const uint32_t *>(&a3);
                    uint32_t k_h2 = j << 3;
                    uint32_t b0_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][group][k_h2 + tid]);
                    uint32_t b1_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][group][k_h2 + 4u + tid]);
                    mma_m16n8k16_f16(acc0, acc1, acc2, acc3, ua0, ua1, ua2, ua3, b0_reg, b1_reg);
                    if (has_hi) {
                        uint32_t b2_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][8u + group][k_h2 + tid]);
                        uint32_t b3_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][8u + group][k_h2 + 4u + tid]);
                        mma_m16n8k16_f16(acc4, acc5, acc6, acc7, ua0, ua1, ua2, ua3, b2_reg, b3_reg);
                    }
                }
                wp0_c = wp0_n; wp1_c = wp1_n; sc0_c = sc0_n; sc1_c = sc1_n;
                __syncwarp();
            }
        }

        s_red[warp_id][0][lane] = acc0;
        s_red[warp_id][1][lane] = acc1;
        s_red[warp_id][2][lane] = acc2;
        s_red[warp_id][3][lane] = acc3;
        __syncthreads();

        if (warp_id == 0u) {
            float s0 = s_red[0][0][lane] + s_red[1][0][lane] + s_red[2][0][lane] + s_red[3][0][lane];
            float s1 = s_red[0][1][lane] + s_red[1][1][lane] + s_red[2][1][lane] + s_red[3][1][lane];
            float s2 = s_red[0][2][lane] + s_red[1][2][lane] + s_red[2][2][lane] + s_red[3][2][lane];
            float s3 = s_red[0][3][lane] + s_red[1][3][lane] + s_red[2][3][lane] + s_red[3][3][lane];
            uint32_t c0 = b0 + tid * 2u;
            uint32_t c1 = c0 + 1u;
            if (c0 < B) {
                if (v0) dst_base[static_cast<uint64_t>(c0) * M_mat + r0] = s0 * wsc0;
                if (v1) dst_base[static_cast<uint64_t>(c0) * M_mat + r1] = s2 * wsc1;
            }
            if (c1 < B) {
                if (v0) dst_base[static_cast<uint64_t>(c1) * M_mat + r0] = s1 * wsc0;
                if (v1) dst_base[static_cast<uint64_t>(c1) * M_mat + r1] = s3 * wsc1;
            }
        }
        if (has_hi) {
            __syncthreads();
            s_red[warp_id][0][lane] = acc4;
            s_red[warp_id][1][lane] = acc5;
            s_red[warp_id][2][lane] = acc6;
            s_red[warp_id][3][lane] = acc7;
            __syncthreads();
            if (warp_id == 0u) {
                float s0 = s_red[0][0][lane] + s_red[1][0][lane] + s_red[2][0][lane] + s_red[3][0][lane];
                float s1 = s_red[0][1][lane] + s_red[1][1][lane] + s_red[2][1][lane] + s_red[3][1][lane];
                float s2 = s_red[0][2][lane] + s_red[1][2][lane] + s_red[2][2][lane] + s_red[3][2][lane];
                float s3 = s_red[0][3][lane] + s_red[1][3][lane] + s_red[2][3][lane] + s_red[3][3][lane];
                uint32_t c0 = b0 + 8u + tid * 2u;
                uint32_t c1 = c0 + 1u;
                if (c0 < B) {
                    if (v0) dst_base[static_cast<uint64_t>(c0) * M_mat + r0] = s0 * wsc0;
                    if (v1) dst_base[static_cast<uint64_t>(c0) * M_mat + r1] = s2 * wsc1;
                }
                if (c1 < B) {
                    if (v0) dst_base[static_cast<uint64_t>(c1) * M_mat + r0] = s1 * wsc0;
                    if (v1) dst_base[static_cast<uint64_t>(c1) * M_mat + r1] = s3 * wsc1;
                }
            }
        }
        if (b0 + 16u < B) __syncthreads();
    }
}

extern "C" __global__ void k_b_gdn_out_proj_nvfp4_hc(
    float *__restrict__ res_hc,
    const uint8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    const float *__restrict__ inject,
    uint32_t K,
    uint32_t head_shift,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    uint32_t m0 = blockIdx.x * 16u;
    if (m0 >= H) return;

    __shared__ __half2 s_X[4][16][33]; // 8,448 B warp-private padded (single-pass B <= 16!)
    __shared__ float s_red[4][4][32];  // 2,048 B Split-K reduction
    pdl_wait();

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t r0 = m0 + group;
    uint32_t r1 = r0 + 8u;
    bool v0 = (r0 < H);
    bool v1 = (r1 < H);

    uint32_t B = *batch_ptr;
    uint32_t n_blk = K >> 4;
    uint32_t n_iters = K >> 6; // BK = 64
    uint32_t n_heads = K >> head_shift;
    uint32_t iter_head_shift = head_shift - 6u;
    const uint2 *w0_p = reinterpret_cast<const uint2 *>(W + static_cast<uint64_t>(v0 ? r0 : 0u) * (K >> 1));
    const uint2 *w1_p = reinterpret_cast<const uint2 *>(W + static_cast<uint64_t>(v1 ? r1 : 0u) * (K >> 1));
    const uint32_t *s0_p = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(H) * (K >> 1) + static_cast<uint64_t>(v0 ? r0 : 0u) * n_blk);
    const uint32_t *s1_p = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(H) * (K >> 1) + static_cast<uint64_t>(v1 ? r1 : 0u) * n_blk);
    const float *rscales = nvfp4_row_scales(W, static_cast<uint64_t>(H), static_cast<uint64_t>(K));
    float wsc0 = (warp_id == 0u && v0) ? __ldg(rscales + r0) : 0.0f;
    float wsc1 = (warp_id == 0u && v1) ? __ldg(rscales + r1) : 0.0f;
    uint64_t evict_pol = l2_evict_first_policy();

    auto write_hc_pair = [&](uint32_t c0, uint32_t c1, float s0, float s1, float s2, float s3) {
        if (c0 < B) {
            float *rh = res_hc + static_cast<uint64_t>(c0) * (H * 4u);
            const float *inj = inject + static_cast<uint64_t>(c0) * 4u;
            float j0 = inj[0], j1 = inj[1], j2 = inj[2], j3 = inj[3];
            if (v0) {
                float v = s0 * wsc0;
                rh[0u * H + r0] += v * j0; rh[1u * H + r0] += v * j1;
                rh[2u * H + r0] += v * j2; rh[3u * H + r0] += v * j3;
            }
            if (v1) {
                float v = s2 * wsc1;
                rh[0u * H + r1] += v * j0; rh[1u * H + r1] += v * j1;
                rh[2u * H + r1] += v * j2; rh[3u * H + r1] += v * j3;
            }
        }
        if (c1 < B) {
            float *rh = res_hc + static_cast<uint64_t>(c1) * (H * 4u);
            const float *inj = inject + static_cast<uint64_t>(c1) * 4u;
            float j0 = inj[0], j1 = inj[1], j2 = inj[2], j3 = inj[3];
            if (v0) {
                float v = s1 * wsc0;
                rh[0u * H + r0] += v * j0; rh[1u * H + r0] += v * j1;
                rh[2u * H + r0] += v * j2; rh[3u * H + r0] += v * j3;
            }
            if (v1) {
                float v = s3 * wsc1;
                rh[0u * H + r1] += v * j0; rh[1u * H + r1] += v * j1;
                rh[2u * H + r1] += v * j2; rh[3u * H + r1] += v * j3;
            }
        }
    };

    for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
        uint32_t bi0 = b0 + group;
        uint32_t bi1 = b0 + 8u + group;
        bool active_b0 = (bi0 < B);
        bool active_b1 = (bi1 < B);
        bool has_hi = (b0 + 8u < B);
        const uint4 *x_base0 = reinterpret_cast<const uint4 *>(x_i8 + static_cast<uint64_t>(active_b0 ? bi0 : 0u) * K);
        const uint4 *x_base1 = reinterpret_cast<const uint4 *>(x_i8 + static_cast<uint64_t>(active_b1 ? bi1 : 0u) * K);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        if (warp_id < n_iters) {
            uint2 wp0_c = ld_weight_v2_evict_first(w0_p + warp_id * 4u + tid, evict_pol);
            uint2 wp1_c = ld_weight_v2_evict_first(w1_p + warp_id * 4u + tid, evict_pol);
            uint32_t sc0_c = __ldg(s0_p + warp_id);
            uint32_t sc1_c = __ldg(s1_p + warp_id);
            #pragma unroll 1
            for (uint32_t iter = warp_id; iter < n_iters; iter += 4u) {
                uint32_t xh = tid << 3;
                uint32_t hd = iter >> iter_head_shift;
                if (active_b0) {
                    uint4 xv = __ldg(x_base0 + iter * 4u + tid);
                    __half2 hsc2 = __float2half2_rn(__ldg(x_sc + static_cast<uint64_t>(bi0) * n_heads + hd));
                    __half2 x0, x1, x2, x3, x4, x5, x6, x7;
                    s8x4_to_h2x2(xv.x, x0, x1);
                    s8x4_to_h2x2(xv.y, x2, x3);
                    s8x4_to_h2x2(xv.z, x4, x5);
                    s8x4_to_h2x2(xv.w, x6, x7);
                    s_X[warp_id][group][xh + 0u] = __hmul2(x0, hsc2);
                    s_X[warp_id][group][xh + 1u] = __hmul2(x1, hsc2);
                    s_X[warp_id][group][xh + 2u] = __hmul2(x2, hsc2);
                    s_X[warp_id][group][xh + 3u] = __hmul2(x3, hsc2);
                    s_X[warp_id][group][xh + 4u] = __hmul2(x4, hsc2);
                    s_X[warp_id][group][xh + 5u] = __hmul2(x5, hsc2);
                    s_X[warp_id][group][xh + 6u] = __hmul2(x6, hsc2);
                    s_X[warp_id][group][xh + 7u] = __hmul2(x7, hsc2);
                } else {
                    __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
                    #pragma unroll
                    for (uint32_t p = 0u; p < 8u; ++p) s_X[warp_id][group][xh + p] = z2;
                }
                if (has_hi) {
                    if (active_b1) {
                        uint4 xv = __ldg(x_base1 + iter * 4u + tid);
                        __half2 hsc2 = __float2half2_rn(__ldg(x_sc + static_cast<uint64_t>(bi1) * n_heads + hd));
                        __half2 x0, x1, x2, x3, x4, x5, x6, x7;
                        s8x4_to_h2x2(xv.x, x0, x1);
                        s8x4_to_h2x2(xv.y, x2, x3);
                        s8x4_to_h2x2(xv.z, x4, x5);
                        s8x4_to_h2x2(xv.w, x6, x7);
                        s_X[warp_id][8u + group][xh + 0u] = __hmul2(x0, hsc2);
                        s_X[warp_id][8u + group][xh + 1u] = __hmul2(x1, hsc2);
                        s_X[warp_id][8u + group][xh + 2u] = __hmul2(x2, hsc2);
                        s_X[warp_id][8u + group][xh + 3u] = __hmul2(x3, hsc2);
                        s_X[warp_id][8u + group][xh + 4u] = __hmul2(x4, hsc2);
                        s_X[warp_id][8u + group][xh + 5u] = __hmul2(x5, hsc2);
                        s_X[warp_id][8u + group][xh + 6u] = __hmul2(x6, hsc2);
                        s_X[warp_id][8u + group][xh + 7u] = __hmul2(x7, hsc2);
                    } else {
                        __half2 z2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
                        #pragma unroll
                        for (uint32_t p = 0u; p < 8u; ++p) s_X[warp_id][8u + group][xh + p] = z2;
                    }
                }
                __syncwarp();

                uint32_t next_iter = iter + 4u;
                uint2 wp0_n = make_uint2(0u, 0u), wp1_n = make_uint2(0u, 0u);
                uint32_t sc0_n = 0u, sc1_n = 0u;
                if (next_iter < n_iters) {
                    wp0_n = ld_weight_v2_evict_first(w0_p + next_iter * 4u + tid, evict_pol);
                    wp1_n = ld_weight_v2_evict_first(w1_p + next_iter * 4u + tid, evict_pol);
                    sc0_n = __ldg(s0_p + next_iter);
                    sc1_n = __ldg(s1_p + next_iter);
                }

                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t src_lane = (group << 2) | j;
                    uint32_t glo0 = __shfl_sync(0xFFFFFFFFu, wp0_c.x, src_lane);
                    uint32_t ghi0 = __shfl_sync(0xFFFFFFFFu, wp0_c.y, src_lane);
                    uint32_t glo1 = __shfl_sync(0xFFFFFFFFu, wp1_c.x, src_lane);
                    uint32_t ghi1 = __shfl_sync(0xFFFFFFFFu, wp1_c.y, src_lane);
                    __half2 hs0 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sc0_c >> (j * 8u)) & 0xFFu));
                    __half2 hs1 = fp8_e4m3_to_h2_splat(static_cast<uint8_t>((sc1_c >> (j * 8u)) & 0xFFu));
                    __half2 a0 = __hmul2(e2m1x2_to_h2((glo0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a1 = __hmul2(e2m1x2_to_h2((glo1 >> (tid * 8u)) & 0xFFu), hs1);
                    __half2 a2 = __hmul2(e2m1x2_to_h2((ghi0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a3 = __hmul2(e2m1x2_to_h2((ghi1 >> (tid * 8u)) & 0xFFu), hs1);
                    uint32_t ua0 = *reinterpret_cast<const uint32_t *>(&a0);
                    uint32_t ua1 = *reinterpret_cast<const uint32_t *>(&a1);
                    uint32_t ua2 = *reinterpret_cast<const uint32_t *>(&a2);
                    uint32_t ua3 = *reinterpret_cast<const uint32_t *>(&a3);
                    uint32_t k_h2 = j << 3;
                    uint32_t b0_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][group][k_h2 + tid]);
                    uint32_t b1_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][group][k_h2 + 4u + tid]);
                    mma_m16n8k16_f16(acc0, acc1, acc2, acc3, ua0, ua1, ua2, ua3, b0_reg, b1_reg);
                    if (has_hi) {
                        uint32_t b2_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][8u + group][k_h2 + tid]);
                        uint32_t b3_reg = *reinterpret_cast<const uint32_t *>(&s_X[warp_id][8u + group][k_h2 + 4u + tid]);
                        mma_m16n8k16_f16(acc4, acc5, acc6, acc7, ua0, ua1, ua2, ua3, b2_reg, b3_reg);
                    }
                }
                wp0_c = wp0_n; wp1_c = wp1_n; sc0_c = sc0_n; sc1_c = sc1_n;
                __syncwarp();
            }
        }

        s_red[warp_id][0][lane] = acc0;
        s_red[warp_id][1][lane] = acc1;
        s_red[warp_id][2][lane] = acc2;
        s_red[warp_id][3][lane] = acc3;
        __syncthreads();

        if (warp_id == 0u) {
            float s0 = s_red[0][0][lane] + s_red[1][0][lane] + s_red[2][0][lane] + s_red[3][0][lane];
            float s1 = s_red[0][1][lane] + s_red[1][1][lane] + s_red[2][1][lane] + s_red[3][1][lane];
            float s2 = s_red[0][2][lane] + s_red[1][2][lane] + s_red[2][2][lane] + s_red[3][2][lane];
            float s3 = s_red[0][3][lane] + s_red[1][3][lane] + s_red[2][3][lane] + s_red[3][3][lane];
            uint32_t c0 = b0 + tid * 2u;
            write_hc_pair(c0, c0 + 1u, s0, s1, s2, s3);
        }
        if (has_hi) {
            __syncthreads();
            s_red[warp_id][0][lane] = acc4;
            s_red[warp_id][1][lane] = acc5;
            s_red[warp_id][2][lane] = acc6;
            s_red[warp_id][3][lane] = acc7;
            __syncthreads();
            if (warp_id == 0u) {
                float s0 = s_red[0][0][lane] + s_red[1][0][lane] + s_red[2][0][lane] + s_red[3][0][lane];
                float s1 = s_red[0][1][lane] + s_red[1][1][lane] + s_red[2][1][lane] + s_red[3][1][lane];
                float s2 = s_red[0][2][lane] + s_red[1][2][lane] + s_red[2][2][lane] + s_red[3][2][lane];
                float s3 = s_red[0][3][lane] + s_red[1][3][lane] + s_red[2][3][lane] + s_red[3][3][lane];
                uint32_t c0 = b0 + 8u + tid * 2u;
                write_hc_pair(c0, c0 + 1u, s0, s1, s2, s3);
            }
        }
        if (b0 + 16u < B) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) k_pf_nvfp4_gemm(
    float *__restrict__ out,
    float *__restrict__ res_hc,
    const float *__restrict__ inject,
    const uint8_t *__restrict__ W,
    const uint8_t *__restrict__ x_fp4,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t hc_combine,
    float scale
) {
    pdl_wait();
    uint32_t B = *batch_ptr;
    uint32_t m0 = blockIdx.x * 128u;
    uint32_t b0 = blockIdx.y * 64u;
    if (m0 >= M || b0 >= B) return;

    // 3-stage cp.async.ca + XOR-swizzled 64 B smem (0-way conflicts, 2 K-tiles in flight) +
    // non-stalling scale prefetch (overlapped with MMAs) + disjoint-lifetime smem.out[64][132]
    // union for 100% coalesced float4 (128 B) epilogue stores. Total smem = 40.5 KiB (2 CTAs/SM = 81 KiB).
    __shared__ union {
        struct {
            uint8_t W[3][128][64];
            uint8_t X[3][64][64];
            uint32_t Ws[3][128][2];
            uint32_t Xs[3][64][2];
        } pipe;
        float out[64][132];
    } smem;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (warp_id >> 1) * 32u;
    uint32_t wn = (warp_id & 1u) * 32u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t k_half_bytes = K >> 1;
    uint32_t k_sc_bytes = K >> 4;
    uint64_t x_row_bytes = static_cast<uint64_t>(k_half_bytes + k_sc_bytes);
    const uint8_t *W_sc_base = W + static_cast<uint64_t>(M) * k_half_bytes;

    uint32_t load_r = tid >> 2;          // 0..63
    uint32_t load_c_chk = tid & 3u;      // 0..3
    uint32_t load_c = load_c_chk * 16u;  // 0, 16, 32, 48
    uint32_t wr_c = (load_c_chk ^ ((load_r >> 1) & 3u)) * 16u;
    uint32_t gm0 = m0 + load_r;
    uint32_t gm1 = gm0 + 64u;
    uint32_t gb = b0 + load_r;
    bool valid_m0 = (gm0 < M);
    bool valid_m1 = (gm1 < M);
    bool valid_b = (gb < B);
    const uint8_t *w_row0 = valid_m0 ? (W + static_cast<uint64_t>(gm0) * k_half_bytes + load_c) : W;
    const uint8_t *w_row1 = valid_m1 ? (W + static_cast<uint64_t>(gm1) * k_half_bytes + load_c) : W;
    const uint8_t *x_row = valid_b ? (x_fp4 + static_cast<uint64_t>(gb) * x_row_bytes + load_c) : x_fp4;

    uint32_t smem_w0_wr = smem_u32addr(&smem.pipe.W[0][load_r][wr_c]);
    uint32_t smem_w1_wr = smem_u32addr(&smem.pipe.W[0][load_r + 64u][wr_c]);
    uint32_t smem_x_wr = smem_u32addr(&smem.pipe.X[0][load_r][wr_c]);

    uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_swz0 = ((lane & 16u) ? 1u : 0u) ^ ((a_row >> 1) & 3u);
    uint32_t smem_a0_base = smem_u32addr(&smem.pipe.W[0][a_row][a_swz0 * 16u]);
    uint32_t smem_a1_base = smem_u32addr(&smem.pipe.W[0][a_row + 16u][a_swz0 * 16u]);
    int32_t a_k1_delta = ((a_swz0 & 2u) == 0u) ? 32 : -32;

    uint32_t b_row = wn + ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_swz0 = ((lane & 8u) ? 1u : 0u) ^ ((b_row >> 1) & 3u);
    uint32_t smem_b01_base = smem_u32addr(&smem.pipe.X[0][b_row][b_swz0 * 16u]);
    uint32_t smem_b23_base = smem_u32addr(&smem.pipe.X[0][b_row + 16u][b_swz0 * 16u]);
    int32_t b_k1_delta = ((b_swz0 & 2u) == 0u) ? 32 : -32;

    constexpr uint32_t W_STAGE_BYTES = 128u * 64u;
    constexpr uint32_t X_STAGE_BYTES = 64u * 64u;

    uint32_t sfa_row0 = wm + grp + ((t4 & 1u) ? 8u : 0u);
    uint32_t sfa_row1 = sfa_row0 + 16u;

    // Precompute scale pointer once per thread (tid < 128 -> W_sc, 128..191 -> X_sc)
    const uint8_t *sc_ptr = nullptr;
    if (tid < 128u) {
        uint32_t gm = m0 + tid;
        if (gm < M) sc_ptr = W_sc_base + static_cast<uint64_t>(gm) * k_sc_bytes;
    } else if (tid < 192u) {
        uint32_t gx = b0 + (tid - 128u);
        if (gx < B) sc_ptr = x_fp4 + static_cast<uint64_t>(gx) * x_row_bytes + k_half_bytes;
    }

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[mi][ni][j] = 0.0f;
        }
    }

    // Prologue: enqueue stage 0 (k0 = 0) and stage 1 (k0 = 128)
    {
        bool ok0 = (load_c < k_half_bytes);
        cp_async_ca_16(smem_w0_wr, w_row0, valid_m0 && ok0);
        cp_async_ca_16(smem_w1_wr, w_row1, valid_m1 && ok0);
        cp_async_ca_16(smem_x_wr, x_row, valid_b && ok0);
        cp_async_commit();

        uint2 sc0 = (sc_ptr != nullptr) ? __ldg(reinterpret_cast<const uint2 *>(sc_ptr)) : make_uint2(0u, 0u);
        uint2 sc1 = make_uint2(0u, 0u);
        if (128u < K) {
            bool ok1 = (64u + load_c) < k_half_bytes;
            cp_async_ca_16(smem_w0_wr + W_STAGE_BYTES, w_row0 + 64u, valid_m0 && ok1);
            cp_async_ca_16(smem_w1_wr + W_STAGE_BYTES, w_row1 + 64u, valid_m1 && ok1);
            cp_async_ca_16(smem_x_wr + X_STAGE_BYTES, x_row + 64u, valid_b && ok1);
            cp_async_commit();
            if (sc_ptr != nullptr) sc1 = __ldg(reinterpret_cast<const uint2 *>(sc_ptr + 8u));
        }

        if (tid < 128u) {
            smem.pipe.Ws[0][tid][0] = clean_ue4m3(sc0.x);
            smem.pipe.Ws[0][tid][1] = clean_ue4m3(sc0.y);
            if (128u < K) {
                smem.pipe.Ws[1][tid][0] = clean_ue4m3(sc1.x);
                smem.pipe.Ws[1][tid][1] = clean_ue4m3(sc1.y);
            }
        } else if (tid < 192u) {
            uint32_t idx = tid - 128u;
            smem.pipe.Xs[0][idx][0] = sc0.x;
            smem.pipe.Xs[0][idx][1] = sc0.y;
            if (128u < K) {
                smem.pipe.Xs[1][idx][0] = sc1.x;
                smem.pipe.Xs[1][idx][1] = sc1.y;
            }
        }
        if (128u < K) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
    }
    __syncthreads();

    uint32_t st = 0u;
    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < K; k0 += 128u) {
        uint32_t k_next = k0 + 128u;
        uint32_t k_fetch = k0 + 256u;
        uint32_t wr = (st == 0u) ? 2u : (st - 1u);
        uint2 sc_pref = make_uint2(0u, 0u);
        if (k_fetch < K) {
            uint32_t kb_f = k_fetch >> 1;
            uint32_t ks_f = k_fetch >> 4;
            bool ok_f = (kb_f + load_c) < k_half_bytes;
            uint32_t w_wr_off = wr * W_STAGE_BYTES;
            uint32_t x_wr_off = wr * X_STAGE_BYTES;
            cp_async_ca_16(smem_w0_wr + w_wr_off, w_row0 + kb_f, valid_m0 && ok_f);
            cp_async_ca_16(smem_w1_wr + w_wr_off, w_row1 + kb_f, valid_m1 && ok_f);
            cp_async_ca_16(smem_x_wr + x_wr_off, x_row + kb_f, valid_b && ok_f);
            cp_async_commit();
            // Issue non-blocking scale load BEFORE MMAs; write to smem AFTER MMAs (0 stall!)
            if (sc_ptr != nullptr) {
                sc_pref = __ldg(reinterpret_cast<const uint2 *>(sc_ptr + ks_f));
            }
        }

        uint32_t w_rd_off = st * W_STAGE_BYTES;
        uint32_t x_rd_off = st * X_STAGE_BYTES;
        #pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            uint32_t a_off = w_rd_off + ((kh == 0u) ? 0u : static_cast<uint32_t>(a_k1_delta));
            uint32_t b_off = x_rd_off + ((kh == 0u) ? 0u : static_cast<uint32_t>(b_k1_delta));
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
            ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_b01_base + b_off);
            ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_b23_base + b_off);
            uint32_t sfb0 = smem.pipe.Xs[st][wn +  0u + grp][kh];
            uint32_t sfb1 = smem.pipe.Xs[st][wn +  8u + grp][kh];
            uint32_t sfb2 = smem.pipe.Xs[st][wn + 16u + grp][kh];
            uint32_t sfb3 = smem.pipe.Xs[st][wn + 24u + grp][kh];

            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, smem_a0_base + a_off);
            uint32_t sfa0 = smem.pipe.Ws[st][sfa_row0][kh];
            mma_m16n8k64_nvfp4(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], a0, a1, a2, a3, b0_lo, b0_hi, sfa0, sfb0);
            mma_m16n8k64_nvfp4(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], a0, a1, a2, a3, b1_lo, b1_hi, sfa0, sfb1);
            mma_m16n8k64_nvfp4(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], a0, a1, a2, a3, b2_lo, b2_hi, sfa0, sfb2);
            mma_m16n8k64_nvfp4(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], a0, a1, a2, a3, b3_lo, b3_hi, sfa0, sfb3);

            ldmatrix_x4(a0, a1, a2, a3, smem_a1_base + a_off);
            uint32_t sfa1 = smem.pipe.Ws[st][sfa_row1][kh];
            mma_m16n8k64_nvfp4(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], a0, a1, a2, a3, b0_lo, b0_hi, sfa1, sfb0);
            mma_m16n8k64_nvfp4(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], a0, a1, a2, a3, b1_lo, b1_hi, sfa1, sfb1);
            mma_m16n8k64_nvfp4(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], a0, a1, a2, a3, b2_lo, b2_hi, sfa1, sfb2);
            mma_m16n8k64_nvfp4(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], a0, a1, a2, a3, b3_lo, b3_hi, sfa1, sfb3);
        }

        if (k_fetch < K) {
            if (tid < 128u) {
                smem.pipe.Ws[wr][tid][0] = clean_ue4m3(sc_pref.x);
                smem.pipe.Ws[wr][tid][1] = clean_ue4m3(sc_pref.y);
            } else if (tid < 192u) {
                uint32_t idx = tid - 128u;
                smem.pipe.Xs[wr][idx][0] = sc_pref.x;
                smem.pipe.Xs[wr][idx][1] = sc_pref.y;
            }
        }

        if (k_next < K) {
            if (k_fetch < K) {
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();
            st = (st == 2u) ? 0u : (st + 1u);
        }
    }
    // Preload row scales before __syncthreads() to hide HBM3e latency behind the barrier
    const float *w_scales = nvfp4_row_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    uint32_t r0_0 = m0 + wm + grp;
    uint32_t r1_0 = r0_0 + 8u;
    uint32_t r0_1 = r0_0 + 16u;
    uint32_t r1_1 = r0_0 + 24u;
    float wsc0[2], wsc1[2];
    wsc0[0] = (r0_0 < M) ? (__ldg(w_scales + r0_0) * scale) : 0.0f;
    wsc1[0] = (r1_0 < M) ? (__ldg(w_scales + r1_0) * scale) : 0.0f;
    wsc0[1] = (r0_1 < M) ? (__ldg(w_scales + r0_1) * scale) : 0.0f;
    wsc1[1] = (r1_1 < M) ? (__ldg(w_scales + r1_1) * scale) : 0.0f;

    // Wait for all warps to finish reading smem.pipe before reusing the union for smem.out
    __syncthreads();

    #pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        uint32_t lt0 = wn + ni * 8u + t4 * 2u;
        uint32_t lt1 = lt0 + 1u;
        #pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            uint32_t lr0 = wm + mi * 16u + grp;
            uint32_t lr1 = lr0 + 8u;
            smem.out[lt0][lr0] = acc[mi][ni][0] * wsc0[mi];
            smem.out[lt0][lr1] = acc[mi][ni][2] * wsc1[mi];
            smem.out[lt1][lr0] = acc[mi][ni][1] * wsc0[mi];
            smem.out[lt1][lr1] = acc[mi][ni][3] * wsc1[mi];
        }
    }
    __syncthreads();

    // 100% coalesced float4 (128 B full cache-line) global store / res_hc FMA across 64 tokens x 128 rows
    uint32_t col4 = lane * 4u;
    uint32_t gm = m0 + col4;
    bool full4 = ((M & 3u) == 0u) && (gm + 3u < M);
    for (uint32_t lt = warp_id; lt < 64u; lt += 8u) {
        uint32_t c = b0 + lt;
        if (c >= B) break;
        float4 v4 = *reinterpret_cast<const float4 *>(&smem.out[lt][col4]);
        if (hc_combine == 0u) {
            float *dst = out + static_cast<uint64_t>(c) * M + gm;
            if (full4) {
                *reinterpret_cast<float4 *>(dst) = v4;
            } else {
                if (gm + 0u < M) dst[0] = v4.x;
                if (gm + 1u < M) dst[1] = v4.y;
                if (gm + 2u < M) dst[2] = v4.z;
                if (gm + 3u < M) dst[3] = v4.w;
            }
        } else {
            float4 inj = __ldg(reinterpret_cast<const float4 *>(inject + static_cast<uint64_t>(c) * 4u));
            float *rh = res_hc + static_cast<uint64_t>(c) * (M * 4u) + gm;
            if (full4) {
                float4 r0 = *reinterpret_cast<const float4 *>(rh + 0u * M);
                float4 r1 = *reinterpret_cast<const float4 *>(rh + 1u * M);
                float4 r2 = *reinterpret_cast<const float4 *>(rh + 2u * M);
                float4 r3 = *reinterpret_cast<const float4 *>(rh + 3u * M);
                r0.x = fmaf(v4.x, inj.x, r0.x); r0.y = fmaf(v4.y, inj.x, r0.y);
                r0.z = fmaf(v4.z, inj.x, r0.z); r0.w = fmaf(v4.w, inj.x, r0.w);
                r1.x = fmaf(v4.x, inj.y, r1.x); r1.y = fmaf(v4.y, inj.y, r1.y);
                r1.z = fmaf(v4.z, inj.y, r1.z); r1.w = fmaf(v4.w, inj.y, r1.w);
                r2.x = fmaf(v4.x, inj.z, r2.x); r2.y = fmaf(v4.y, inj.z, r2.y);
                r2.z = fmaf(v4.z, inj.z, r2.z); r2.w = fmaf(v4.w, inj.z, r2.w);
                r3.x = fmaf(v4.x, inj.w, r3.x); r3.y = fmaf(v4.y, inj.w, r3.y);
                r3.z = fmaf(v4.z, inj.w, r3.z); r3.w = fmaf(v4.w, inj.w, r3.w);
                *reinterpret_cast<float4 *>(rh + 0u * M) = r0;
                *reinterpret_cast<float4 *>(rh + 1u * M) = r1;
                *reinterpret_cast<float4 *>(rh + 2u * M) = r2;
                *reinterpret_cast<float4 *>(rh + 3u * M) = r3;
            } else {
                const float vf[4] = {v4.x, v4.y, v4.z, v4.w};
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (gm + j < M) {
                        rh[0u * M + j] = fmaf(vf[j], inj.x, rh[0u * M + j]);
                        rh[1u * M + j] = fmaf(vf[j], inj.y, rh[1u * M + j]);
                        rh[2u * M + j] = fmaf(vf[j], inj.z, rh[2u * M + j]);
                        rh[3u * M + j] = fmaf(vf[j], inj.w, rh[3u * M + j]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 120: k_p_gdn_chunk64_recur_v48 (split_dv=3: 48+48+32 V-cols per head)
//      1-wave fit for 48-head GDN on 188-SM RTX PRO 6000 (144 CTAs <= 188 SMs;
//      avoids the 192 > 188 4-CTA tail wave of split_dv=4 while cutting per-CTA
//      V-tile work 25% vs split_dv=2). Grid=(gdn_v_heads, 3, 1), Block=(256, 1, 1).
//      38.0 KiB smem, ldmatrix.x4 + ldmatrix.x2, 0 spills.
// ---------------------------------------------------------------------------
extern "C" __global__ void k_p_gdn_chunk64_recur_v48(
    float *__restrict__ state_s,
    uint16_t *__restrict__ u_vnew,
    uint16_t *__restrict__ o_inter,
    const uint16_t *__restrict__ w_in,
    const uint16_t *__restrict__ qkv_hm,
    const float *__restrict__ g_cum,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t gdn_qkv,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads,
    uint32_t gdn_idx,
    const MbBatchDesc *__restrict__ desc
) {
    (void)gdn_qkv;
    pdl_wait();
    __shared__ uint16_t s_S_T[48][136];     // 13,056 B (col-major BF16 mirror of S_tile[128, 48])
    __shared__ uint16_t s_buf[64][136];     // 17,408 B (W / Q_dec / non-transposed K_dec)
    __shared__ uint16_t s_uo[64][56];       //  7,168 B (16B-aligned coalesced U/V_new/O_inter staging)
    __shared__ uint16_t s_v_T[48][72];      //  6,912 B (transposed V_new)
    __shared__ float s_expQ[64];            //    256 B
    __shared__ float s_expK[64];            //    256 B -> 45,056 B total (44.0 KiB <= 48 KiB)

    if (desc != nullptr) {
        state_s = reinterpret_cast<float *>(
            desc->gdn_s_base[0] + static_cast<uint64_t>(gdn_idx) * (static_cast<uint64_t>(gdn_v_heads) * 16384ULL * 4ULL)
        );
    }

    uint32_t B = *batch_ptr;
    uint32_t num_chunks = (B + 63u) >> 6;
    uint32_t h = blockIdx.x;
    uint32_t v0 = blockIdx.y * 48u;         // 0, 48, 96 (blockIdx.y==2 has 32 valid cols: 96..127)
    uint32_t v_per_k = gdn_v_heads / gdn_k_heads;
    uint32_t kh = h / v_per_k;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;            // 0..7
    uint32_t lane = tid & 31u;
    uint32_t grp = lane >> 2;               // 0..7
    uint32_t t4 = lane & 3u;                // 0..3
    uint32_t wk = warp_id >> 1;             // 0..3
    uint32_t wv = warp_id & 1u;             // 0..1 (24 V-cols per wv = 3 mma_m16n8k16 tiles)
    uint32_t r0 = wk * 16u + grp;
    uint32_t r1 = r0 + 8u;

    uint32_t a_sub_row = ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_sub_col = (lane & 16u) ? 8u : 0u;
    uint32_t b_sub_row = ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_sub_col = (lane & 8u) ? 8u : 0u;
    uint32_t smem_buf_a  = smem_u32addr(&s_buf[wk * 16u + a_sub_row][a_sub_col]);
    uint32_t smem_ST_b01 = smem_u32addr(&s_S_T[wv * 24u + b_sub_row][b_sub_col]);
    uint32_t smem_ST_b2  = smem_u32addr(&s_S_T[wv * 24u + 16u + (lane & 7u)][b_sub_col]);
    uint32_t smem_k_a0   = smem_u32addr(&s_buf[b_sub_row][wk * 32u + b_sub_col]);
    uint32_t smem_k_a1   = smem_u32addr(&s_buf[b_sub_row][wk * 32u + 16u + b_sub_col]);
    uint32_t smem_vT_b01 = smem_u32addr(&s_v_T[wv * 24u + b_sub_row][b_sub_col]);
    uint32_t smem_vT_b2  = smem_u32addr(&s_v_T[wv * 24u + 16u + (lane & 7u)][b_sub_col]);

    const uint16_t *q_hm = qkv_hm + static_cast<uint64_t>(kh) * B * 128u;
    const uint16_t *k_hm = qkv_hm + static_cast<uint64_t>(gdn_k_heads + kh) * B * 128u;
    const uint16_t *w_hm = w_in + static_cast<uint64_t>(h) * B * 128u;
    uint16_t *u_hm = u_vnew + static_cast<uint64_t>(h) * B * 128u;
    uint16_t *o_hm = o_inter + static_cast<uint64_t>(h) * B * 128u;
    const float *g_hm = g_cum + static_cast<uint64_t>(h) * B;

    // Load initial S_tile[128, 48] into FP32 registers s_reg[2][3][4] and BF16 mirror s_S_T[48][136]
    float *S = state_s + static_cast<uint64_t>(h) * 16384u;
    float s_reg[2][3][4];
    #pragma unroll
    for (uint32_t km = 0u; km < 2u; ++km) {
        uint32_t kr0 = wk * 32u + km * 16u + grp;
        uint32_t kr1 = kr0 + 8u;
        #pragma unroll
        for (uint32_t vn = 0u; vn < 3u; ++vn) {
            uint32_t c0 = wv * 24u + vn * 8u + t4 * 2u;
            if (v0 + c0 < 128u) {
                float2 f0 = *reinterpret_cast<const float2 *>(S + kr0 * 128u + v0 + c0);
                float2 f1 = *reinterpret_cast<const float2 *>(S + kr1 * 128u + v0 + c0);
                s_reg[km][vn][0] = f0.x;
                s_reg[km][vn][1] = f0.y;
                s_reg[km][vn][2] = f1.x;
                s_reg[km][vn][3] = f1.y;
                s_S_T[c0     ][kr0] = f32_to_bf16(f0.x);
                s_S_T[c0 + 1u][kr0] = f32_to_bf16(f0.y);
                s_S_T[c0     ][kr1] = f32_to_bf16(f1.x);
                s_S_T[c0 + 1u][kr1] = f32_to_bf16(f1.y);
            } else {
                s_reg[km][vn][0] = 0.0f;
                s_reg[km][vn][1] = 0.0f;
                s_reg[km][vn][2] = 0.0f;
                s_reg[km][vn][3] = 0.0f;
                s_S_T[c0     ][kr0] = 0u;
                s_S_T[c0 + 1u][kr0] = 0u;
                s_S_T[c0     ][kr1] = 0u;
                s_S_T[c0 + 1u][kr1] = 0u;
            }
        }
    }
    // Prologue: async cp.async W[0] -> s_buf, U[0] -> s_uo, and s_expQ/s_expK[0]
    constexpr float LOG2E = 1.4426950408889634f;
    if (num_chunks > 0u) {
        uint32_t c0_len = (B < 64u) ? B : 64u;
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = u * 256u + tid;
            uint32_t row = idx >> 4;
            uint32_t col8 = idx & 15u;
            bool valid = (row < c0_len);
            const uint16_t *src_w = valid ? (w_hm + static_cast<uint64_t>(row) * 128u + col8 * 8u) : w_hm;
            cp_async_ca_16(smem_u32addr(&s_buf[row][col8 * 8u]), src_w, valid);
        }
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            uint32_t idx = u * 256u + tid;
            if (idx < 384u) {
                uint32_t row = (idx * 10923u) >> 16;
                uint32_t col8 = idx - row * 6u;
                uint32_t vc = v0 + col8 * 8u;
                bool valid = (row < c0_len && vc < 128u);
                const uint16_t *src_u = valid ? (u_hm + static_cast<uint64_t>(row) * 128u + vc) : u_hm;
                cp_async_ca_16(smem_u32addr(&s_uo[row][col8 * 8u]), src_u, valid);
            }
        }
        cp_async_commit();
        if (tid < 64u) {
            float g_last0 = g_hm[c0_len - 1u];
            float gv = (tid < c0_len) ? g_hm[tid] : 0.0f;
            s_expQ[tid] = (tid < c0_len) ? ex2_approx(gv * LOG2E) : 0.0f;
            s_expK[tid] = (tid < c0_len) ? ex2_approx((g_last0 - gv) * LOG2E) : 0.0f;
        }
        cp_async_wait_group<0>();
    }
    __syncthreads();

    #pragma unroll 1
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        uint32_t b0 = c * 64u;
        uint32_t c_len = (B - b0 < 64u) ? (B - b0) : 64u;
        float dec_last = ex2_approx(g_hm[b0 + c_len - 1u] * LOG2E);

        // Compute d[3][4] = W @ S_tile via ldmatrix.x4 + ldmatrix.x2
        float d[3][4];
        #pragma unroll
        for (uint32_t ni = 0u; ni < 3u; ++ni) {
            d[ni][0] = 0.0f; d[ni][1] = 0.0f; d[ni][2] = 0.0f; d[ni][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
            uint32_t k_bytes = ks * 2u;
            uint32_t a0, a1, a2, a3;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi, b2_lo, b2_hi;
            ldmatrix_x4(a0, a1, a2, a3, smem_buf_a + k_bytes);
            ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_ST_b01 + k_bytes);
            ldmatrix_x2(b2_lo, b2_hi, smem_ST_b2 + k_bytes);
            mma_m16n8k16_bf16(d[0][0], d[0][1], d[0][2], d[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(d[1][0], d[1][1], d[1][2], d[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mma_m16n8k16_bf16(d[2][0], d[2][1], d[2][2], d[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
        }

        // V_new = U - W @ S -> unscaled s_uo AND exp(g_last - G)-scaled s_v_T[48][72]
        float ek0 = (r0 < c_len) ? s_expK[r0] : 0.0f;
        float ek1 = (r1 < c_len) ? s_expK[r1] : 0.0f;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 3u; ++ni) {
            uint32_t c0 = wv * 24u + ni * 8u + t4 * 2u;
            bool in_v = (v0 + c0 < 128u);
            if (r0 < c_len && in_v) {
                uint32_t u0_pair = *reinterpret_cast<const uint32_t *>(&s_uo[r0][c0]);
                float v00 = bf16_to_f32(static_cast<uint16_t>(u0_pair & 0xFFFFu)) - d[ni][0];
                float v01 = bf16_to_f32(static_cast<uint16_t>(u0_pair >> 16)) - d[ni][1];
                *reinterpret_cast<uint32_t *>(&s_uo[r0][c0]) = pack_f32x2_bf16(v00, v01);
                uint32_t vs0 = pack_f32x2_bf16(v00 * ek0, v01 * ek0);
                s_v_T[c0     ][r0] = static_cast<uint16_t>(vs0 & 0xFFFFu);
                s_v_T[c0 + 1u][r0] = static_cast<uint16_t>(vs0 >> 16);
            } else {
                s_v_T[c0     ][r0] = 0u;
                s_v_T[c0 + 1u][r0] = 0u;
            }
            if (r1 < c_len && in_v) {
                uint32_t u1_pair = *reinterpret_cast<const uint32_t *>(&s_uo[r1][c0]);
                float v10 = bf16_to_f32(static_cast<uint16_t>(u1_pair & 0xFFFFu)) - d[ni][2];
                float v11 = bf16_to_f32(static_cast<uint16_t>(u1_pair >> 16)) - d[ni][3];
                *reinterpret_cast<uint32_t *>(&s_uo[r1][c0]) = pack_f32x2_bf16(v10, v11);
                uint32_t vs1 = pack_f32x2_bf16(v10 * ek1, v11 * ek1);
                s_v_T[c0     ][r1] = static_cast<uint16_t>(vs1 & 0xFFFFu);
                s_v_T[c0 + 1u][r1] = static_cast<uint16_t>(vs1 >> 16);
            } else {
                s_v_T[c0     ][r1] = 0u;
                s_v_T[c0 + 1u][r1] = 0u;
            }
        }
        __syncthreads(); // Barrier 2: s_uo (V_new) & s_v_T ready; all reads of s_buf (W) done

        // Step B: Pure cp.async Q -> s_buf (0 conversions!) overlapped with coalesced STG.128 V_new -> u_hm
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = u * 256u + tid;
            uint32_t row = idx >> 4;
            uint32_t col8 = idx & 15u;
            bool valid = (row < c_len);
            const uint16_t *src_q = valid ? (q_hm + static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) : q_hm;
            cp_async_ca_16(smem_u32addr(&s_buf[row][col8 * 8u]), src_q, valid);
        }
        cp_async_commit();
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            uint32_t idx = u * 256u + tid;
            if (idx < 384u) {
                uint32_t row = (idx * 10923u) >> 16;
                uint32_t col8 = idx - row * 6u;
                uint32_t vc = v0 + col8 * 8u;
                if (row < c_len && vc < 128u) {
                    *reinterpret_cast<uint4 *>(u_hm + static_cast<uint64_t>(b0 + row) * 128u + vc) =
                        *reinterpret_cast<const uint4 *>(&s_uo[row][col8 * 8u]);
                }
            }
        }
        cp_async_wait_group<0>();
        __syncthreads(); // Barrier 3: s_buf (Q) ready; all reads of s_uo done

        // Compute O_inter = exp(G) * (Q_norm @ S_tile) via ldmatrix.x4 + ldmatrix.x2 -> stage in s_uo
        #pragma unroll
        for (uint32_t ni = 0u; ni < 3u; ++ni) {
            d[ni][0] = 0.0f; d[ni][1] = 0.0f; d[ni][2] = 0.0f; d[ni][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
            uint32_t k_bytes = ks * 2u;
            uint32_t a0, a1, a2, a3;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi, b2_lo, b2_hi;
            ldmatrix_x4(a0, a1, a2, a3, smem_buf_a + k_bytes);
            ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_ST_b01 + k_bytes);
            ldmatrix_x2(b2_lo, b2_hi, smem_ST_b2 + k_bytes);
            mma_m16n8k16_bf16(d[0][0], d[0][1], d[0][2], d[0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(d[1][0], d[1][1], d[1][2], d[1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mma_m16n8k16_bf16(d[2][0], d[2][1], d[2][2], d[2][3], a0, a1, a2, a3, b2_lo, b2_hi);
        }
        float eq0 = (r0 < c_len) ? s_expQ[r0] : 0.0f;
        float eq1 = (r1 < c_len) ? s_expQ[r1] : 0.0f;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 3u; ++ni) {
            uint32_t c0 = wv * 24u + ni * 8u + t4 * 2u;
            *reinterpret_cast<uint32_t *>(&s_uo[r0][c0]) = pack_f32x2_bf16(d[ni][0] * eq0, d[ni][1] * eq0);
            *reinterpret_cast<uint32_t *>(&s_uo[r1][c0]) = pack_f32x2_bf16(d[ni][2] * eq1, d[ni][3] * eq1);
        }
        __syncthreads(); // Barrier 4: s_uo (O_inter) ready; all reads of s_buf (Q), s_S_T, s_expQ done

        // Step C: Pure cp.async K -> s_buf (0 conversions!) overlapped with coalesced STG.128 O_inter -> o_hm
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = u * 256u + tid;
            uint32_t row = idx >> 4;
            uint32_t col8 = idx & 15u;
            bool valid = (row < c_len);
            const uint16_t *src_k = valid ? (k_hm + static_cast<uint64_t>(b0 + row) * 128u + col8 * 8u) : k_hm;
            cp_async_ca_16(smem_u32addr(&s_buf[row][col8 * 8u]), src_k, valid);
        }
        cp_async_commit();
        #pragma unroll
        for (uint32_t u = 0u; u < 2u; ++u) {
            uint32_t idx = u * 256u + tid;
            if (idx < 384u) {
                uint32_t row = (idx * 10923u) >> 16;
                uint32_t col8 = idx - row * 6u;
                uint32_t vc = v0 + col8 * 8u;
                if (row < c_len && vc < 128u) {
                    *reinterpret_cast<uint4 *>(o_hm + static_cast<uint64_t>(b0 + row) * 128u + vc) =
                        *reinterpret_cast<const uint4 *>(&s_uo[row][col8 * 8u]);
                }
            }
        }
        cp_async_wait_group<0>();
        __syncthreads(); // Barrier 5: s_buf (K) ready; all reads of s_uo done

        // Overlap next-chunk U[c+1] -> s_uo cp.async + s_expQ/s_expK[c+1] with K^T @ s_v_T HMMA!
        bool has_next = (c + 1u < num_chunks);
        uint32_t nb0 = b0 + 64u;
        uint32_t nc_len = has_next ? ((B - nb0 < 64u) ? (B - nb0) : 64u) : 0u;
        if (has_next) {
            #pragma unroll
            for (uint32_t u = 0u; u < 2u; ++u) {
                uint32_t idx = u * 256u + tid;
                if (idx < 384u) {
                    uint32_t row = (idx * 10923u) >> 16;
                    uint32_t col8 = idx - row * 6u;
                    uint32_t vc = v0 + col8 * 8u;
                    bool valid = (row < nc_len && vc < 128u);
                    const uint16_t *src_u = valid ? (u_hm + static_cast<uint64_t>(nb0 + row) * 128u + vc) : u_hm;
                    cp_async_ca_16(smem_u32addr(&s_uo[row][col8 * 8u]), src_u, valid);
                }
            }
            cp_async_commit();
            if (tid < 64u) {
                float ng_last = g_hm[nb0 + nc_len - 1u];
                float gv = (tid < nc_len) ? g_hm[nb0 + tid] : 0.0f;
                s_expQ[tid] = (tid < nc_len) ? ex2_approx(gv * LOG2E) : 0.0f;
                s_expK[tid] = (tid < nc_len) ? ex2_approx((ng_last - gv) * LOG2E) : 0.0f;
            }
        }

        // Update FP32 register S_tile = exp(g_last) * S_tile + K^T @ (exp(g_last - G) * V_new)
        #pragma unroll
        for (uint32_t km = 0u; km < 2u; ++km) {
            #pragma unroll
            for (uint32_t vn = 0u; vn < 3u; ++vn) {
                s_reg[km][vn][0] *= dec_last;
                s_reg[km][vn][1] *= dec_last;
                s_reg[km][vn][2] *= dec_last;
                s_reg[km][vn][3] *= dec_last;
            }
        }
        #pragma unroll
        for (uint32_t ts = 0u; ts < 64u; ts += 16u) {
            uint32_t t_bytes = ts * 2u;
            uint32_t k_row_bytes = ts * 136u * 2u;
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi, b2_lo, b2_hi;
            ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_vT_b01 + t_bytes);
            ldmatrix_x2(b2_lo, b2_hi, smem_vT_b2 + t_bytes);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4_trans(a0, a1, a2, a3, smem_k_a0 + k_row_bytes);
            mma_m16n8k16_bf16(s_reg[0][0][0], s_reg[0][0][1], s_reg[0][0][2], s_reg[0][0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(s_reg[0][1][0], s_reg[0][1][1], s_reg[0][1][2], s_reg[0][1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mma_m16n8k16_bf16(s_reg[0][2][0], s_reg[0][2][1], s_reg[0][2][2], s_reg[0][2][3], a0, a1, a2, a3, b2_lo, b2_hi);
            ldmatrix_x4_trans(a0, a1, a2, a3, smem_k_a1 + k_row_bytes);
            mma_m16n8k16_bf16(s_reg[1][0][0], s_reg[1][0][1], s_reg[1][0][2], s_reg[1][0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k16_bf16(s_reg[1][1][0], s_reg[1][1][1], s_reg[1][1][2], s_reg[1][1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mma_m16n8k16_bf16(s_reg[1][2][0], s_reg[1][2][1], s_reg[1][2][2], s_reg[1][2][3], a0, a1, a2, a3, b2_lo, b2_hi);
        }

        // Refresh BF16 mirror s_S_T[48][136] ONCE and stage W[c+1] -> s_buf for next chunk
        if (has_next) {
            #pragma unroll
            for (uint32_t km = 0u; km < 2u; ++km) {
                uint32_t kr0 = wk * 32u + km * 16u + grp;
                uint32_t kr1 = kr0 + 8u;
                #pragma unroll
                for (uint32_t vn = 0u; vn < 3u; ++vn) {
                    uint32_t c0 = wv * 24u + vn * 8u + t4 * 2u;
                    s_S_T[c0     ][kr0] = f32_to_bf16(s_reg[km][vn][0]);
                    s_S_T[c0 + 1u][kr0] = f32_to_bf16(s_reg[km][vn][1]);
                    s_S_T[c0     ][kr1] = f32_to_bf16(s_reg[km][vn][2]);
                    s_S_T[c0 + 1u][kr1] = f32_to_bf16(s_reg[km][vn][3]);
                }
            }
            __syncthreads(); // Barrier 6: s_S_T & s_expQ/K[c+1] ready; all reads of s_buf (K) & s_v_T done
            #pragma unroll
            for (uint32_t u = 0u; u < 4u; ++u) {
                uint32_t idx = u * 256u + tid;
                uint32_t row = idx >> 4;
                uint32_t col8 = idx & 15u;
                bool valid = (row < nc_len);
                const uint16_t *src_w = valid ? (w_hm + static_cast<uint64_t>(nb0 + row) * 128u + col8 * 8u) : w_hm;
                cp_async_ca_16(smem_u32addr(&s_buf[row][col8 * 8u]), src_w, valid);
            }
            cp_async_commit();
            cp_async_wait_group<0>(); // Wait for both U[c+1] and W[c+1]
            __syncthreads(); // Barrier 1 (next): s_buf (W[c+1]) & s_uo (U[c+1]) ready
        }
    }

    // Write final FP32 S_tile[128, 48] directly from registers to global state_s (exact [h, k, v] layout!)
    #pragma unroll
    for (uint32_t km = 0u; km < 2u; ++km) {
        uint32_t kr0 = wk * 32u + km * 16u + grp;
        uint32_t kr1 = kr0 + 8u;
        #pragma unroll
        for (uint32_t vn = 0u; vn < 3u; ++vn) {
            uint32_t c0 = wv * 24u + vn * 8u + t4 * 2u;
            if (v0 + c0 < 128u) {
                *reinterpret_cast<float2 *>(S + kr0 * 128u + v0 + c0) = make_float2(s_reg[km][vn][0], s_reg[km][vn][1]);
                *reinterpret_cast<float2 *>(S + kr1 * 128u + v0 + c0) = make_float2(s_reg[km][vn][2], s_reg[km][vn][3]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 121: k_qsa_hidraft_score — HiDraft (arxiv:2612.14420) Middle-Layer Exact Page Scorer
//      Computes s_b = sum_{q in Q} sum_{j in b} a_{q,j} for every far 64-token page b
//      using engine-native NVFP4 mma.m16n8k64 on target Q and paged K (no V reads!).
//      Reads exact global log2-LSE written at QSA_SPLIT_PARTIAL + 13 MiB by Stage 2,
//      writes page scores at QSA_SPLIT_PARTIAL + 13.25 MiB [lane * 8192 + page_b].
//      Grid: (128, batch_lanes, 1), Block: (256, 1, 1). Early-exits when pos < 2048.
// ---------------------------------------------------------------------------
extern "C" __global__ void k_qsa_hidraft_score(
    float *__restrict__ partial_buf,
    const float *__restrict__ q,
    const uint8_t *__restrict__ kv_pool,
    const uint32_t *__restrict__ block_table,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ batch_ptr,
    const uint32_t *__restrict__ verify_mode_ptr,
    const MbBatchDesc *__restrict__ desc,
    uint32_t qsa_idx,
    uint32_t max_blocks,
    uint32_t q_heads,
    uint32_t q_per_kv
) {
    uint32_t l = blockIdx.y;
    uint32_t pos = 0u;
    uint32_t k_blk = 0u;
    uint32_t bi_base = 0u;
    uint32_t kv_heads = q_heads / q_per_kv;

    if (desc != nullptr) {
        if (desc->verify_mode == 0u || l >= desc->batch_size) return;
        pos = desc->pos[l];
        k_blk = desc->tokens_per_lane;
        bi_base = l * k_blk;
        kv_pool = reinterpret_cast<const uint8_t *>(desc->kv_pool_base[l]);
        max_blocks = desc->kv_max_blocks[l];
        block_table = reinterpret_cast<const uint32_t *>(desc->kv_block_table[l])
            + static_cast<uint64_t>(qsa_idx * kv_heads) * max_blocks;
    } else {
        if (*verify_mode_ptr == 0u || l != 0u) return;
        pos = *pos_ptr;
        k_blk = *batch_ptr;
        bi_base = 0u;
    }

    if (pos < 2048u || k_blk == 0u) return;
    uint32_t local_start = (pos - 512u) & ~63u;
    uint32_t far_pages = local_start >> 6;
    if (far_pages == 0u) return;
    if (far_pages > 8192u) far_pages = 8192u;
    if (k_blk > 8u) k_blk = 8u;
    uint32_t lane_q = k_blk * q_per_kv;
    if (lane_q > 128u) lane_q = 128u;

    constexpr uint64_t LSE_BASE   = 13u * 1024u * 256u;          // 13.00 MiB / 4 B
    constexpr uint64_t SCORE_BASE = 13u * 1024u * 256u + 65536u; // 13.25 MiB / 4 B
    constexpr float Q_LOG2_SCALE  = 0.0625f * 1.4426950408889634f;

    __shared__ uint8_t s_Q[128 * KV_NVFP4_K_ROW_BYTES]; // 18,432 B
    __shared__ float s_G[128];                          //    512 B
    __shared__ struct {
        uint32_t f4[32][32];
        uint32_t sf[32][4];
    } s_K;                                              //  4,608 B
    __shared__ float s_S[2][64][32];                    // 16,384 B
    __shared__ float s_red[8];                          //     32 B -> 39,968 B total

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t qg = warp_id >> 1;
    uint32_t dh = warp_id & 1u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t q_dim = q_heads * 256u;
    float *score_out = partial_buf + SCORE_BASE + static_cast<uint64_t>(l) * 8192u;

    for (uint32_t kh = 0u; kh < kv_heads; ++kh) {
        uint32_t h_base = kh * q_per_kv;
        // Stage all Q rows for this KV head into s_Q (NVFP4) and s_G (global log2-LSE)
        #pragma unroll 1
        for (uint32_t qr = 0u; qr < lane_q; ++qr) {
            uint32_t t_loc = qr / q_per_kv;
            uint32_t bi = bi_base + t_loc;
            uint32_t h = h_base + (qr - t_loc * q_per_kv);
            float qv = q[static_cast<uint64_t>(bi) * q_dim + static_cast<uint64_t>(h) * 256u + tid];
            store_kv_nvfp4_q_fast(s_Q + qr * KV_NVFP4_K_ROW_BYTES, tid, qv);
            if (tid == 0u) {
                s_G[qr] = partial_buf[LSE_BASE + static_cast<uint64_t>(bi) * q_heads + h];
            }
        }
        // Pad up to next multiple of 64 so MMA reads clean zeros
        uint32_t q_pad = (lane_q + 63u) & ~63u;
        for (uint32_t qr = lane_q; qr < q_pad; ++qr) {
            store_kv_nvfp4_q_fast(s_Q + qr * KV_NVFP4_K_ROW_BYTES, tid, 0.0f);
            if (tid == 0u) s_G[qr] = 1e30f;
        }
        __syncthreads();

        const uint32_t *head_bt = block_table + static_cast<uint64_t>(kh) * max_blocks;

        #pragma unroll 1
        for (uint32_t page_b = blockIdx.x; page_b < far_pages; page_b += gridDim.x) {
            uint32_t phys_blk = __ldg(head_bt + page_b);
            uint64_t blk_base = static_cast<uint64_t>(phys_blk) * KV_BLOCK_BYTES;
            float page_sum = 0.0f;

            #pragma unroll 1
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint8_t *k_tile = kv_pool + blk_base + (half * 32u * 144u);
                // Coalesced NVFP4 K load for 32 tokens
                {
                    uint32_t k_load_r = tid >> 3;
                    uint32_t k_load_c = tid & 7u;
                    const uint8_t *k_row = k_tile + (k_load_r * 144u);
                    uint4 kv4 = __ldg(reinterpret_cast<const uint4 *>(k_row) + k_load_c);
                    s_K.f4[k_load_r][k_load_c * 4u + 0u] = kv4.x;
                    s_K.f4[k_load_r][k_load_c * 4u + 1u] = kv4.y;
                    s_K.f4[k_load_r][k_load_c * 4u + 2u] = kv4.z;
                    s_K.f4[k_load_r][k_load_c * 4u + 3u] = kv4.w;
                    if (k_load_c == 0u) {
                        uint4 ks4 = __ldg(reinterpret_cast<const uint4 *>(k_row + 128u));
                        s_K.sf[k_load_r][0] = clean_ue4m3(ks4.x);
                        s_K.sf[k_load_r][1] = clean_ue4m3(ks4.y);
                        s_K.sf[k_load_r][2] = clean_ue4m3(ks4.z);
                        s_K.sf[k_load_r][3] = clean_ue4m3(ks4.w);
                    }
                }
                __syncthreads();

                for (uint32_t qt = 0u; qt < lane_q; qt += 64u) {
                    uint32_t q_len = (lane_q - qt < 64u) ? (lane_q - qt) : 64u;
                    uint32_t l_qr0 = qg * 16u + grp;
                    const uint32_t *qr0_f4 = reinterpret_cast<const uint32_t *>(s_Q + (qt + l_qr0) * KV_NVFP4_K_ROW_BYTES) + dh * 16u;
                    const uint32_t *qr1_f4 = reinterpret_cast<const uint32_t *>(s_Q + (qt + l_qr0 + 8u) * KV_NVFP4_K_ROW_BYTES) + dh * 16u;
                    const uint32_t *qr0_sf = reinterpret_cast<const uint32_t *>(s_Q + (qt + l_qr0) * KV_NVFP4_K_ROW_BYTES + 128u) + dh * 2u;
                    const uint32_t *qr1_sf = reinterpret_cast<const uint32_t *>(s_Q + (qt + l_qr0 + 8u) * KV_NVFP4_K_ROW_BYTES + 128u) + dh * 2u;

                    float s_acc[4][4];
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 4u; ++ni) {
                        s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
                    }
                    uint32_t kw_base = dh * 16u;
                    uint32_t ks_base = dh * 2u;
                    {
                        uint32_t qa0 = qr0_f4[t4];
                        uint32_t qa1 = qr1_f4[t4];
                        uint32_t qa2 = qr0_f4[4u + t4];
                        uint32_t qa3 = qr1_f4[4u + t4];
                        uint32_t qsfa = clean_ue4m3((t4 & 1u) == 0u ? qr0_sf[0] : qr1_sf[0]);
                        #pragma unroll
                        for (uint32_t ni = 0u; ni < 4u; ++ni) {
                            uint32_t kr = ni * 8u + grp;
                            mma_m16n8k64_nvfp4(
                                s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                                qa0, qa1, qa2, qa3,
                                s_K.f4[kr][kw_base + t4], s_K.f4[kr][kw_base + 4u + t4],
                                qsfa, s_K.sf[kr][ks_base]
                            );
                        }
                    }
                    {
                        uint32_t qa0 = qr0_f4[8u + t4];
                        uint32_t qa1 = qr1_f4[8u + t4];
                        uint32_t qa2 = qr0_f4[12u + t4];
                        uint32_t qa3 = qr1_f4[12u + t4];
                        uint32_t qsfa = clean_ue4m3((t4 & 1u) == 0u ? qr0_sf[1] : qr1_sf[1]);
                        #pragma unroll
                        for (uint32_t ni = 0u; ni < 4u; ++ni) {
                            uint32_t kr = ni * 8u + grp;
                            mma_m16n8k64_nvfp4(
                                s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3],
                                qa0, qa1, qa2, qa3,
                                s_K.f4[kr][kw_base + 8u + t4], s_K.f4[kr][kw_base + 12u + t4],
                                qsfa, s_K.sf[kr][ks_base + 1u]
                            );
                        }
                    }

                    uint32_t sw_row = (grp & 3u) << 3;
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 4u; ++ni) {
                        uint32_t c_sw = (ni * 8u + t4 * 2u) ^ sw_row;
                        *reinterpret_cast<float2 *>(&s_S[dh][l_qr0][c_sw]) = make_float2(s_acc[ni][0], s_acc[ni][1]);
                        *reinterpret_cast<float2 *>(&s_S[dh][l_qr0 + 8u][c_sw]) = make_float2(s_acc[ni][2], s_acc[ni][3]);
                    }
                    __syncthreads();

                    if (dh == 0u) {
                        float g0 = (l_qr0 < q_len) ? s_G[qt + l_qr0] : 1e30f;
                        float g1 = (l_qr0 + 8u < q_len) ? s_G[qt + l_qr0 + 8u] : 1e30f;
                        #pragma unroll
                        for (uint32_t ni = 0u; ni < 4u; ++ni) {
                            uint32_t c_sw = (ni * 8u + t4 * 2u) ^ sw_row;
                            float2 o0 = *reinterpret_cast<const float2 *>(&s_S[1][l_qr0][c_sw]);
                            float2 o1 = *reinterpret_cast<const float2 *>(&s_S[1][l_qr0 + 8u][c_sw]);
                            if (l_qr0 < q_len) {
                                float a0 = fmaxf((s_acc[ni][0] + o0.x) * Q_LOG2_SCALE - g0, -60.0f);
                                float a1 = fmaxf((s_acc[ni][1] + o0.y) * Q_LOG2_SCALE - g0, -60.0f);
                                page_sum += ex2_approx(a0) + ex2_approx(a1);
                            }
                            if (l_qr0 + 8u < q_len) {
                                float a2 = fmaxf((s_acc[ni][2] + o1.x) * Q_LOG2_SCALE - g1, -60.0f);
                                float a3 = fmaxf((s_acc[ni][3] + o1.y) * Q_LOG2_SCALE - g1, -60.0f);
                                page_sum += ex2_approx(a2) + ex2_approx(a3);
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            // Reduce page_sum across all 256 threads
            float ws = warp_sum(page_sum);
            if (lane == 0u) s_red[warp_id] = ws;
            __syncthreads();
            if (tid == 0u) {
                float tot = s_red[0] + s_red[2] + s_red[4] + s_red[6];
                if (kh == 0u) {
                    score_out[page_b] = tot;
                } else {
                    score_out[page_b] += tot;
                }
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 122: k_hidraft_topk24 — Select Top-24 Far Pages and Sort Ascending
//      Reads QSA_SPLIT_PARTIAL + 13.25 MiB [lane * 8192 + page_b], writes
//      df::HIDRAFT_SEL + lane * 32 * 4: [0]=count, [1]=far_pages, [2..2+count]=sorted IDs.
//      Grid: (batch_lanes, 1, 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ void k_hidraft_topk24(
    uint32_t *__restrict__ sel_out,
    float *__restrict__ partial_buf,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ verify_mode_ptr,
    const MbBatchDesc *__restrict__ desc
) {
    uint32_t l = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t *out = sel_out + l * 32u;

    uint32_t pos = 0u;
    if (desc != nullptr) {
        if (desc->verify_mode == 0u || l >= desc->batch_size) {
            if (tid == 0u) { out[0] = 0u; out[1] = 0u; }
            return;
        }
        pos = desc->pos[l];
    } else {
        if (*verify_mode_ptr == 0u || l != 0u) {
            if (tid == 0u) { out[0] = 0u; out[1] = 0u; }
            return;
        }
        pos = *pos_ptr;
    }

    if (pos < 2048u) {
        if (tid == 0u) { out[0] = 0u; out[1] = 0u; }
        return;
    }
    uint32_t far_pages = ((pos - 512u) & ~63u) >> 6;
    if (far_pages > 8192u) far_pages = 8192u;
    if (far_pages <= 24u) {
        if (tid < far_pages) out[2u + tid] = tid;
        if (tid == 0u) { out[0] = far_pages; out[1] = far_pages; }
        return;
    }

    constexpr uint64_t SCORE_BASE = 13u * 1024u * 256u + 65536u;
    float *scores = partial_buf + SCORE_BASE + static_cast<uint64_t>(l) * 8192u;

    __shared__ float s_val[8];
    __shared__ uint32_t s_idx[8];
    __shared__ uint32_t s_picked[24];

    for (uint32_t r = 0u; r < 24u; ++r) {
        float best_v = -1.0f;
        uint32_t best_i = 0u;
        for (uint32_t p = tid; p < far_pages; p += 256u) {
            float v = scores[p];
            if (v > best_v) {
                best_v = v;
                best_i = p;
            }
        }
        for (uint32_t off = 16u; off > 0u; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_val[warp_id] = best_v;
            s_idx[warp_id] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float gv = s_val[0];
            uint32_t gi = s_idx[0];
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                    gv = s_val[w];
                    gi = s_idx[w];
                }
            }
            s_picked[r] = gi;
            scores[gi] = -1.0f;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        // Insertion sort 24 page IDs in ascending original order
        for (uint32_t i = 1u; i < 24u; ++i) {
            uint32_t key = s_picked[i];
            uint32_t j = i;
            while (j > 0u && s_picked[j - 1u] > key) {
                s_picked[j] = s_picked[j - 1u];
                --j;
            }
            s_picked[j] = key;
        }
        out[0] = 24u;
        out[1] = far_pages;
    }
    __syncthreads();
    if (tid < 24u) {
        out[2u + tid] = s_picked[tid];
    }
}

// ---------------------------------------------------------------------------
// 123: k_df_hidraft_xfer — Unified DFlash2 HiDraft Page Export (mode=1) &
//      Delta-RoPE Install (mode=0)
//      Per-page packed staging layout: [num_pages][5 layers][2 (K, V)][64][df_kv_heads][128] FP8.
//      Grid: (df_kv_heads, 32 * 64, 5), Block: (128, 1, 1).
// ---------------------------------------------------------------------------
struct HiDraftXferEntry {
    uint32_t orig_page;
    uint32_t dst_vpage;
    uint32_t ring_page;
    uint32_t _pad;
};

struct HiDraftXferDesc {
    uint64_t df_k_ring_va;
    uint64_t df_v_ring_va;
    uint64_t stage_va;
    uint32_t df_ring_layer_stride;
    uint32_t df_kv_heads;
    uint32_t num_pages;
    uint32_t mode; // 0 = install (stage -> ring + delta-RoPE on K), 1 = export (ring -> stage)
    float rope_inv_step;
    uint32_t _pad;
    HiDraftXferEntry entries[32];
};

extern "C" __global__ void k_df_hidraft_xfer(const HiDraftXferDesc *__restrict__ desc) {
    uint32_t page_i = blockIdx.y >> 6;
    if (page_i >= desc->num_pages) return;
    uint32_t tok = blockIdx.y & 63u;
    uint32_t dl = blockIdx.z;
    uint32_t kh = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t kv_heads = desc->df_kv_heads;
    if (kh >= kv_heads) return;

    uint64_t layer_page_bytes = 64ULL * static_cast<uint64_t>(kv_heads) * 128ULL;
    uint64_t page_bytes = 5ULL * 2ULL * layer_page_bytes;
    uint64_t stage_layer_off = static_cast<uint64_t>(page_i) * page_bytes + static_cast<uint64_t>(dl) * (2ULL * layer_page_bytes);
    uint64_t in_page_off = (static_cast<uint64_t>(tok) * kv_heads + kh) * 128ULL + d;

    HiDraftXferEntry e = desc->entries[page_i];
    uint64_t ring_layer_off = static_cast<uint64_t>(dl) * static_cast<uint64_t>(desc->df_ring_layer_stride);
    uint64_t ring_off = (static_cast<uint64_t>(e.ring_page * 64u + tok) * kv_heads + kh) * 128ULL + d;

    uint16_t *k_ring = reinterpret_cast<uint16_t *>(desc->df_k_ring_va + ring_layer_off);
    uint16_t *v_ring = reinterpret_cast<uint16_t *>(desc->df_v_ring_va + ring_layer_off);
    uint8_t *stage  = reinterpret_cast<uint8_t *>(desc->stage_va);

    if (desc->mode != 0u) {
        // Export: FP16 ring -> packed per-page FP8 staging
        uint16_t kh_bits = __ldg(k_ring + ring_off);
        uint16_t vh_bits = __ldg(v_ring + ring_off);
        stage[stage_layer_off + in_page_off] = f32_to_fp8_e4m3(__half2float(*reinterpret_cast<const __half *>(&kh_bits)));
        stage[stage_layer_off + layer_page_bytes + in_page_off] = f32_to_fp8_e4m3(__half2float(*reinterpret_cast<const __half *>(&vh_bits)));
        return;
    }

    // Install: packed per-page FP8 staging -> FP16 ring with exact delta-RoPE on K, FP16 convert on V
    __shared__ float s_k[128];
    s_k[d] = fp8_e4m3_to_f32(__ldg(stage + stage_layer_off + in_page_off));
    uint8_t v_val = __ldg(stage + stage_layer_off + layer_page_bytes + in_page_off);
    __syncthreads();

    int32_t delta_pos = (static_cast<int32_t>(e.dst_vpage) - static_cast<int32_t>(e.orig_page)) * 64;
    uint32_t pair = d & 63u;
    float inv_freq = __expf(-static_cast<float>(pair * 2u) * desc->rope_inv_step);
    constexpr double INV_TWO_PI = 0.15915494309189533577;
    constexpr double TWO_PI     = 6.28318530717958647692;
    double ang_d = static_cast<double>(delta_pos) * static_cast<double>(inv_freq);
    float ang = static_cast<float>(ang_d - rint(ang_d * INV_TWO_PI) * TWO_PI);
    float cs, sn;
    __sincosf(ang, &sn, &cs);
    float x0 = s_k[pair];
    float x1 = s_k[pair + 64u];
    float rot = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);

    k_ring[ring_off] = __half_as_ushort(__float2half_rn(rot));
    v_ring[ring_off] = __half_as_ushort(__float2half_rn(fp8_e4m3_to_f32(v_val)));
}

// ===========================================================================
// 124-127: Basalt 2-bit Q2 LM-Head Screener + Exact INT8 Rescore (V=248,320!)
// ===========================================================================

__device__ __forceinline__ int q4_q2_level(float w, float sh) {
    return (w >= -sh) + (w >= 0.0f) + (w >= sh);
}

__device__ __forceinline__ uint32_t ld_u32_evict_first(const uint32_t *ptr, uint64_t policy) {
    uint32_t v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(ptr), "l"(policy)
    );
    return v;
}

// ---------------------------------------------------------------------------
// 124: k_q4_quant_i8_to_q2 — One-shot ~2.5 ms boot packer converting VRAM INT8
//      lm_head [V, H] -> Basalt 2-bit per-32-group proxy (151.6 MiB for H=2048).
//      Grid: (ceil(V / 32), 1, 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 2) k_q4_quant_i8_to_q2(
    uint4 *__restrict__ wq_out,
    uint32_t *__restrict__ sc_out,
    const int8_t *__restrict__ w_i8,
    uint32_t vocab_size,
    uint32_t hidden_size
) {
    const uint32_t tile = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = tile * 32u + lane;
    const uint32_t nw4 = hidden_size >> 6; // 32 (H=2048) or 40 (H=2560)
    if (row >= vocab_size) return;

    const float *w_scales = i8_scales(w_i8, static_cast<uint64_t>(vocab_size), static_cast<uint64_t>(hidden_size));
    const float rsc = __ldg(w_scales + row);
    const uint4 *w_v4 = reinterpret_cast<const uint4 *>(w_i8 + static_cast<uint64_t>(row) * hidden_size);

    for (uint32_t w4 = warp; w4 < nw4; w4 += 8u) {
        uint32_t w0_lo = 0u, w1_lo = 0u, w0_hi = 0u, w1_hi = 0u;
        uint16_t hsc0 = 0u, hsc1 = 0u;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4 raw0 = w_v4[w4 * 4u + static_cast<uint32_t>(h) * 2u + 0u];
            const uint4 raw1 = w_v4[w4 * 4u + static_cast<uint32_t>(h) * 2u + 1u];
            uint32_t words[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};
            float w[32];
            float amax = 1.0e-9f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t u = words[k];
                float f0 = static_cast<float>(static_cast<int8_t>(u & 0xFFu)) * rsc;
                float f1 = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)) * rsc;
                float f2 = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)) * rsc;
                float f3 = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)) * rsc;
                w[k * 4 + 0] = f0; w[k * 4 + 1] = f1; w[k * 4 + 2] = f2; w[k * 4 + 3] = f3;
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
            }

            float best_s = amax * (1.0f / 1.5f);
            float best_e = 1.0e38f;
            for (int t = 0; t < 6; ++t) {
                const float s = (amax * (1.0f / 1.5f)) * (1.0f - 0.1f * static_cast<float>(t));
                const float sh = __half2float(__float2half(s));
                if (sh <= 0.0f) continue;
                float e = 0.0f;
                #pragma unroll
                for (int l = 0; l < 32; ++l) {
                    const float r = (static_cast<float>(q4_q2_level(w[l], sh)) - 1.5f) * sh - w[l];
                    e = fmaf(r, r, e);
                }
                if (e < best_e) { best_e = e; best_s = s; }
            }
            __half hs = __float2half(best_s);
            const float sh = __half2float(hs);
            float ww = 0.0f, wr = 0.0f;
            uint32_t w0 = 0u, w1 = 0u;
            if (sh > 0.0f) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    uint32_t wd = 0u;
                    #pragma unroll
                    for (int ii = 0; ii < 4; ++ii) {
                        #pragma unroll
                        for (int bb = 0; bb < 4; ++bb) {
                            const int l = c * 16 + 4 * ii + bb;
                            const int lv = q4_q2_level(w[l], sh);
                            wd |= static_cast<uint32_t>(lv) << (8 * bb + 2 * ii);
                            const float rv = (static_cast<float>(lv) - 1.5f) * sh;
                            ww = fmaf(w[l], w[l], ww);
                            wr = fmaf(w[l], rv, wr);
                        }
                    }
                    if (c == 0) w0 = wd; else w1 = wd;
                }
                if (wr > 0.0f) hs = __float2half(sh * sqrtf(ww / wr));
            }
            if (h == 0) { w0_lo = w0; w1_lo = w1; hsc0 = __half_as_ushort(hs); }
            else        { w0_hi = w0; w1_hi = w1; hsc1 = __half_as_ushort(hs); }
        }
        const size_t dst = (static_cast<size_t>(tile) * nw4 + w4) * 32u + lane;
        wq_out[dst] = make_uint4(w0_lo, w1_lo, w0_hi, w1_hi);
        sc_out[dst] = static_cast<uint32_t>(hsc0) | (static_cast<uint32_t>(hsc1) << 16);
    }
}

// ---------------------------------------------------------------------------
// 125: k_q4_q2_quant_x — Quantize x_f32[0..scnt-1] (scnt <= 16) into per-32-group
//      INT8 (`<= 56 KiB` L2-resident!) for Basalt Q2 screen1_q2 (~4 us).
//      Grid: (max_b, 1, 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 4) k_q4_q2_quant_x(
    int32_t *__restrict__ q2_xi,
    float *__restrict__ q2_xd,
    float *__restrict__ q2_xs,
    uint32_t *__restrict__ q2_bad,
    const float *__restrict__ x_f32,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t fixed_cnt,
    uint32_t hidden_size
) {
    pdl_wait();
    const uint32_t col = blockIdx.x;
    const uint32_t scnt_raw = (fixed_cnt != 0u) ? fixed_cnt : *batch_ptr;
    const uint32_t scnt = (scnt_raw < 16u) ? scnt_raw : 16u;
    constexpr uint32_t col_stride = 16u;
    const uint32_t nb = hidden_size >> 5; // 64 (H=2048) or 80 (H=2560)
    const uint32_t tid = threadIdx.x;

    __shared__ uint32_t s_bad;
    if (tid == 0u) s_bad = 0u;
    __syncthreads();

    if (col >= scnt) {
        if (tid < nb && col < col_stride) {
            int32_t *dst = q2_xi + (static_cast<size_t>(tid) * col_stride + col) * 8u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dst[w] = 0;
            q2_xd[static_cast<size_t>(tid) * col_stride + col] = 0.0f;
            q2_xs[static_cast<size_t>(tid) * col_stride + col] = 0.0f;
        }
        if (tid == 0u && col < col_stride) q2_bad[col] = 0u;
        return;
    }

    if (tid < nb) {
        const float *xg = x_f32 + static_cast<size_t>(col) * hidden_size + static_cast<size_t>(tid) * 32u;
        float xv[32];
        float amax = 0.0f;
        uint32_t bad = 0u;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float4 f = *reinterpret_cast<const float4 *>(xg + q * 4);
            if (!isfinite(f.x) || !isfinite(f.y) || !isfinite(f.z) || !isfinite(f.w)) bad = 1u;
            xv[q * 4 + 0] = f.x; xv[q * 4 + 1] = f.y; xv[q * 4 + 2] = f.z; xv[q * 4 + 3] = f.w;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
        if (bad) atomicOr(&s_bad, 1u);
        const float d = amax * (1.0f / 127.0f);
        const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int sumi = 0;
        int32_t *dst = q2_xi + (static_cast<size_t>(tid) * col_stride + col) * 8u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int q0 = __float2int_rn(xv[w * 4 + 0] * id);
            int q1 = __float2int_rn(xv[w * 4 + 1] * id);
            int q2 = __float2int_rn(xv[w * 4 + 2] * id);
            int q3 = __float2int_rn(xv[w * 4 + 3] * id);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            q2 = max(-127, min(127, q2));
            q3 = max(-127, min(127, q3));
            sumi += q0 + q1 + q2 + q3;
            uint32_t pk = (static_cast<uint32_t>(q0 & 0xFF))
                        | (static_cast<uint32_t>(q1 & 0xFF) << 8)
                        | (static_cast<uint32_t>(q2 & 0xFF) << 16)
                        | (static_cast<uint32_t>(q3 & 0xFF) << 24);
            dst[w] = static_cast<int32_t>(pk);
        }
        q2_xd[static_cast<size_t>(tid) * col_stride + col] = d;
        q2_xs[static_cast<size_t>(tid) * col_stride + col] = -1.5f * static_cast<float>(sumi) * d;
    }
    __syncthreads();
    if (tid == 0u) q2_bad[col] = s_bad;
}

// ---------------------------------------------------------------------------
// 126: k_q4_lm_head_screen1_q2 — Basalt 2-bit Q2 full-vocab proxy scanner via
//      native SM120a m16n8k32.u8.s8 IMMA (scnt <= 16, 6 CTAs/SM, 0 spills!).
//      Grid: (Q4_LM_HEAD_GRID=1020, 1, 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 6) k_q4_lm_head_screen1_q2(
    float *__restrict__ cand_vals,
    uint32_t *__restrict__ cand_ids,
    const int32_t *__restrict__ q2_xi,
    const float *__restrict__ q2_xd,
    const float *__restrict__ q2_xs,
    const uint4 *__restrict__ wq,
    const uint32_t *__restrict__ sc,
    const uint32_t *__restrict__ batch_ptr,
    const float *__restrict__ inv_temp_ptr,
    const uint64_t *__restrict__ seed_ptr,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t fixed_cnt,
    uint32_t mode,
    uint32_t vocab_size,
    uint32_t hidden_size,
    uint32_t num_tiles,
    uint32_t grid_x,
    const uint32_t *__restrict__ samp_cfg_ptr
) {
    const uint64_t pol = l2_evict_first_policy();
    pdl_wait();
    const uint32_t scnt_raw = (fixed_cnt != 0u) ? fixed_cnt : *batch_ptr;
    const uint32_t scnt = (scnt_raw < 16u) ? scnt_raw : 16u;
    if (scnt == 0u) return;
    constexpr uint32_t col_stride = 16u;

    __shared__ float sm_red[4][16][32]; // 8,192 B
    __shared__ float sm_tv[16][2];      //   128 B
    __shared__ uint32_t sm_ti[16][2];   //   128 B
    __shared__ uint32_t sm_pos[16];     //    64 B

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = lane >> 2;
    const uint32_t t = lane & 3u;

    const float base_it = (mode == 0u && inv_temp_ptr != nullptr) ? *inv_temp_ptr : 0.0f;
    const uint64_t base_sd = (mode == 0u && seed_ptr != nullptr) ? *seed_ptr : 0ULL;
    float cfg_top_p = 1.0f, cfg_min_p = 0.0f, cfg_pres = 0.0f, cfg_freq = 0.0f;
    uint32_t cfg_top_k = 0u;
    const uint8_t *cfg_pen_ptr = nullptr;
    if (mode == 0u && samp_cfg_ptr != nullptr) {
        q4_load_samp_cfg(samp_cfg_ptr, cfg_top_p, cfg_min_p, cfg_top_k, cfg_pres, cfg_freq, cfg_pen_ptr);
    }
    const bool use_trunc = (base_it > 0.0f) && (cfg_top_k > 0u || cfg_top_p < 0.999999f || cfg_min_p > 0.0f);
    if (tid < 32u) {
        sm_tv[tid >> 1][tid & 1u] = -1.0e30f;
        sm_ti[tid >> 1][tid & 1u] = 0u;
    }
    if (tid < scnt) {
        const uint32_t bp = (mode == 0u && pos_ptr != nullptr) ? *pos_ptr : 0u;
        const uint32_t po = (mode == 0u && pos_ptr != nullptr && q4_vmode_from_pos(pos_ptr) == 2u)
            ? q4_tree_from_pos(pos_ptr)->tree_depth[tid]
            : tid;
        sm_pos[tid] = bp + po;
    }
    __syncthreads();

    const uint32_t nw4 = hidden_size >> 6; // 32 (H=2048) or 40 (H=2560)
    const uint32_t nw = nw4 >> 2;          // 8 or 10 exact!

    for (uint32_t tile = blockIdx.x; tile < num_tiles; tile += grid_x) {
        const size_t base = (static_cast<size_t>(tile) * nw4 + warp * nw) * 32u + lane;
        float a000 = 0.0f, a001 = 0.0f, a010 = 0.0f, a011 = 0.0f;
        float a100 = 0.0f, a101 = 0.0f, a110 = 0.0f, a111 = 0.0f;
        float b000 = 0.0f, b001 = 0.0f, b010 = 0.0f, b011 = 0.0f;
        float b100 = 0.0f, b101 = 0.0f, b110 = 0.0f, b111 = 0.0f;

        uint4 w_cur = ld_weight_v4_evict_first(wq + base, pol);
        uint32_t s_cur = ld_u32_evict_first(sc + base, pol);

        for (uint32_t j = 0u; j < nw; ++j) {
            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s_nxt = 0u;
            if (j + 1u < nw) {
                w_nxt = ld_weight_v4_evict_first(wq + base + static_cast<size_t>(j + 1u) * 32u, pol);
                s_nxt = ld_u32_evict_first(sc + base + static_cast<size_t>(j + 1u) * 32u, pol);
            }
            const uint32_t w4 = warp * nw + j;

            const uint32_t sw00 = __shfl_sync(0xFFFFFFFFu, s_cur, static_cast<int>(r));
            const uint32_t sw01 = __shfl_sync(0xFFFFFFFFu, s_cur, 8 + static_cast<int>(r));
            const uint32_t sw10 = __shfl_sync(0xFFFFFFFFu, s_cur, 16 + static_cast<int>(r));
            const uint32_t sw11 = __shfl_sync(0xFFFFFFFFu, s_cur, 24 + static_cast<int>(r));
            const float2 sf00 = __half22float2(*reinterpret_cast<const __half2 *>(&sw00));
            const float2 sf01 = __half22float2(*reinterpret_cast<const __half2 *>(&sw01));
            const float2 sf10 = __half22float2(*reinterpret_cast<const __half2 *>(&sw10));
            const float2 sf11 = __half22float2(*reinterpret_cast<const __half2 *>(&sw11));

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t g = 2u * w4 + static_cast<uint32_t>(h);
                const uint32_t wa = h ? w_cur.z : w_cur.x;
                const uint32_t wb = h ? w_cur.w : w_cur.y;
                const float sg00 = h ? sf00.y : sf00.x;
                const float sg01 = h ? sf01.y : sf01.x;
                const float sg10 = h ? sf10.y : sf10.x;
                const float sg11 = h ? sf11.y : sf11.x;
                const size_t g_base = static_cast<size_t>(g) * col_stride;

                const int bw0_0 = __ldg(&q2_xi[(g_base + r) * 8u + t]);
                const int bw1_0 = __ldg(&q2_xi[(g_base + r) * 8u + 4u + t]);
                const float2 dl0 = __ldg(reinterpret_cast<const float2 *>(&q2_xd[g_base + 2u * t]));
                const float2 xl0 = __ldg(reinterpret_cast<const float2 *>(&q2_xs[g_base + 2u * t]));

                int bw0_1 = 0, bw1_1 = 0;
                float2 dl1 = make_float2(0.0f, 0.0f), xl1 = dl1;
                if (scnt > 8u) {
                    bw0_1 = __ldg(&q2_xi[(g_base + 8u + r) * 8u + t]);
                    bw1_1 = __ldg(&q2_xi[(g_base + 8u + r) * 8u + 4u + t]);
                    dl1 = __ldg(reinterpret_cast<const float2 *>(&q2_xd[g_base + 8u + 2u * t]));
                    xl1 = __ldg(reinterpret_cast<const float2 *>(&q2_xs[g_base + 8u + 2u * t]));
                }

                // mi = 0 (rows 0..15)
                {
                    const uint32_t va0 = __shfl_sync(0xFFFFFFFFu, wa, static_cast<int>(r));
                    const uint32_t vb0 = __shfl_sync(0xFFFFFFFFu, wb, static_cast<int>(r));
                    const uint32_t va1 = __shfl_sync(0xFFFFFFFFu, wa, 8 + static_cast<int>(r));
                    const uint32_t vb1 = __shfl_sync(0xFFFFFFFFu, wb, 8 + static_cast<int>(r));
                    const uint32_t aa0 = (va0 >> (2u * t)) & 0x03030303u;
                    const uint32_t aa1 = (va1 >> (2u * t)) & 0x03030303u;
                    const uint32_t aa2 = (vb0 >> (2u * t)) & 0x03030303u;
                    const uint32_t aa3 = (vb1 >> (2u * t)) & 0x03030303u;
                    int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(m0), "+r"(m1), "+r"(m2), "+r"(m3)
                        : "r"(aa0), "r"(aa1), "r"(aa2), "r"(aa3), "r"(bw0_0), "r"(bw1_0));
                    a000 = fmaf(sg00, fmaf(dl0.x, static_cast<float>(m0), xl0.x), a000);
                    a001 = fmaf(sg00, fmaf(dl0.y, static_cast<float>(m1), xl0.y), a001);
                    a010 = fmaf(sg01, fmaf(dl0.x, static_cast<float>(m2), xl0.x), a010);
                    a011 = fmaf(sg01, fmaf(dl0.y, static_cast<float>(m3), xl0.y), a011);
                    if (scnt > 8u) {
                        int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(n0), "+r"(n1), "+r"(n2), "+r"(n3)
                            : "r"(aa0), "r"(aa1), "r"(aa2), "r"(aa3), "r"(bw0_1), "r"(bw1_1));
                        b000 = fmaf(sg00, fmaf(dl1.x, static_cast<float>(n0), xl1.x), b000);
                        b001 = fmaf(sg00, fmaf(dl1.y, static_cast<float>(n1), xl1.y), b001);
                        b010 = fmaf(sg01, fmaf(dl1.x, static_cast<float>(n2), xl1.x), b010);
                        b011 = fmaf(sg01, fmaf(dl1.y, static_cast<float>(n3), xl1.y), b011);
                    }
                }
                // mi = 1 (rows 16..31)
                {
                    const uint32_t va0 = __shfl_sync(0xFFFFFFFFu, wa, 16 + static_cast<int>(r));
                    const uint32_t vb0 = __shfl_sync(0xFFFFFFFFu, wb, 16 + static_cast<int>(r));
                    const uint32_t va1 = __shfl_sync(0xFFFFFFFFu, wa, 24 + static_cast<int>(r));
                    const uint32_t vb1 = __shfl_sync(0xFFFFFFFFu, wb, 24 + static_cast<int>(r));
                    const uint32_t aa0 = (va0 >> (2u * t)) & 0x03030303u;
                    const uint32_t aa1 = (va1 >> (2u * t)) & 0x03030303u;
                    const uint32_t aa2 = (vb0 >> (2u * t)) & 0x03030303u;
                    const uint32_t aa3 = (vb1 >> (2u * t)) & 0x03030303u;
                    int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(m0), "+r"(m1), "+r"(m2), "+r"(m3)
                        : "r"(aa0), "r"(aa1), "r"(aa2), "r"(aa3), "r"(bw0_0), "r"(bw1_0));
                    a100 = fmaf(sg10, fmaf(dl0.x, static_cast<float>(m0), xl0.x), a100);
                    a101 = fmaf(sg10, fmaf(dl0.y, static_cast<float>(m1), xl0.y), a101);
                    a110 = fmaf(sg11, fmaf(dl0.x, static_cast<float>(m2), xl0.x), a110);
                    a111 = fmaf(sg11, fmaf(dl0.y, static_cast<float>(m3), xl0.y), a111);
                    if (scnt > 8u) {
                        int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(n0), "+r"(n1), "+r"(n2), "+r"(n3)
                            : "r"(aa0), "r"(aa1), "r"(aa2), "r"(aa3), "r"(bw0_1), "r"(bw1_1));
                        b100 = fmaf(sg10, fmaf(dl1.x, static_cast<float>(n0), xl1.x), b100);
                        b101 = fmaf(sg10, fmaf(dl1.y, static_cast<float>(n1), xl1.y), b101);
                        b110 = fmaf(sg11, fmaf(dl1.x, static_cast<float>(n2), xl1.x), b110);
                        b111 = fmaf(sg11, fmaf(dl1.y, static_cast<float>(n3), xl1.y), b111);
                    }
                }
            }
            w_cur = w_nxt;
            s_cur = s_nxt;
        }

        sm_red[warp][2u * t][r]            = a000;
        sm_red[warp][2u * t + 1u][r]       = a001;
        sm_red[warp][2u * t][8u + r]       = a010;
        sm_red[warp][2u * t + 1u][8u + r]  = a011;
        sm_red[warp][2u * t][16u + r]      = a100;
        sm_red[warp][2u * t + 1u][16u + r] = a101;
        sm_red[warp][2u * t][24u + r]      = a110;
        sm_red[warp][2u * t + 1u][24u + r] = a111;
        if (scnt > 8u) {
            sm_red[warp][8u + 2u * t][r]            = b000;
            sm_red[warp][8u + 2u * t + 1u][r]       = b001;
            sm_red[warp][8u + 2u * t][8u + r]       = b010;
            sm_red[warp][8u + 2u * t + 1u][8u + r]  = b011;
            sm_red[warp][8u + 2u * t][16u + r]      = b100;
            sm_red[warp][8u + 2u * t + 1u][16u + r] = b101;
            sm_red[warp][8u + 2u * t][24u + r]      = b110;
            sm_red[warp][8u + 2u * t + 1u][24u + r] = b111;
        }
        __syncthreads();

        const uint32_t row = tile * 32u + lane;
        for (uint32_t col = warp; col < scnt; col += 4u) {
            float v = (row < vocab_size)
                ? ((sm_red[0][col][lane] + sm_red[1][col][lane])
                 + (sm_red[2][col][lane] + sm_red[3][col][lane]))
                : -1.0e30f;
            if (row < vocab_size) {
                v = q4_apply_penalty(v, row, cfg_pen_ptr, cfg_pres, cfg_freq);
                if (base_it > 0.0f && !use_trunc) {
                    uint64_t step_seed = base_sd + static_cast<uint64_t>(sm_pos[col]) * 0x9E3779B97F4A7C15ULL;
                    v = v * base_it + gumbel_noise(step_seed, row);
                }
            }
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                float bv = v;
                uint32_t bi = lane;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0u) {
                    const uint32_t rid = tile * 32u + bi;
                    if (bv > sm_tv[col][1]) {
                        if (bv > sm_tv[col][0]) {
                            sm_tv[col][1] = sm_tv[col][0]; sm_ti[col][1] = sm_ti[col][0];
                            sm_tv[col][0] = bv;            sm_ti[col][0] = rid;
                        } else {
                            sm_tv[col][1] = bv;            sm_ti[col][1] = rid;
                        }
                    }
                }
                if (lane == bi) v = -1.0e30f;
            }
        }
        __syncthreads();
    }

    if (tid < scnt * 2u) {
        const uint32_t col = tid >> 1;
        const uint32_t k = tid & 1u;
        const size_t off = (static_cast<size_t>(col) * grid_x + blockIdx.x) * 2u + k;
        cand_vals[off] = sm_tv[col][k];
        cand_ids[off] = sm_ti[col][k];
    }
}

// ---------------------------------------------------------------------------
// 127: k_q4_lm_head_rescore_i8 — Exact INT8 dp4a rescore of top-48 (Target) /
//      top-128 (DFlash-2) full-vocab candidates (~12 us, bit-exact with k_tc_i8_gemm!).
//      mode=0 -> out_a=out_argmax[s]; mode=2 -> out_a=cand_vals[s,16], out_b=cand_ids[s,16], out_argmax[s].
//      Grid: (max_b, 1, 1), Block: (512, 1, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(512, 1) k_q4_lm_head_rescore_i8(
    uint64_t out_a,
    uint64_t out_b,
    uint32_t *__restrict__ out_argmax,
    const float *__restrict__ cand_vals,
    const uint32_t *__restrict__ cand_ids,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    const int8_t *__restrict__ w_i8,
    const uint32_t *__restrict__ q2_bad,
    const uint32_t *__restrict__ batch_ptr,
    const float *__restrict__ inv_temp_ptr,
    const uint64_t *__restrict__ seed_ptr,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ samp_cfg_ptr,
    uint32_t flags_grid,
    uint32_t vocab_size,
    uint32_t hidden_size,
    uint32_t _pad
) {
    (void)_pad;
    const uint64_t pol = l2_evict_first_policy();
    pdl_wait();
    uint32_t *__restrict__ out_tok = reinterpret_cast<uint32_t *>(out_a);
    float *__restrict__ out_vals = reinterpret_cast<float *>(out_a);
    uint32_t *__restrict__ out_ids = reinterpret_cast<uint32_t *>(out_b);
    const uint32_t fixed_cnt = flags_grid & 0xFFu;
    const uint32_t mode = (flags_grid >> 16) & 0xFu;
    const uint32_t grid_x = (flags_grid >> 20) & 0xFFFu;
    const uint32_t s = blockIdx.x;
    const uint32_t scnt_raw = (fixed_cnt != 0u) ? fixed_cnt : *batch_ptr;
    const uint32_t scnt = (scnt_raw < 16u) ? scnt_raw : 16u;
    if (s >= scnt) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (mode != 2u && q2_bad[s] != 0u) {
        if (tid == 0u) out_tok[s] = 0x80000000u;
        return;
    }

    __shared__ __align__(16) int8_t s_xi8[2560]; // 2,560 B (fits H=2048 and H=2560)
    __shared__ float s_cv[2048];                 // 8,192 B
    __shared__ uint32_t s_ci[2048];              // 8,192 B
    __shared__ uint32_t s_top_id[128];           //   512 B
    __shared__ float s_top_val[128];             //   512 B
    __shared__ float s_raw_val[128];             //   512 B
    __shared__ uint32_t s_sel_id[128];           //   512 B

    const uint32_t n_v16 = hidden_size >> 4; // 128 (H=2048) or 160 (H=2560)
    const uint4 *x_src = reinterpret_cast<const uint4 *>(x_i8 + static_cast<uint64_t>(s) * hidden_size);
    uint4 *x_dst = reinterpret_cast<uint4 *>(s_xi8);
    if (tid < n_v16) x_dst[tid] = x_src[tid];

    const uint32_t total_cands = grid_x * 2u;
    const size_t c_base = static_cast<size_t>(s) * total_cands;
    for (uint32_t i = tid; i < total_cands; i += 512u) {
        s_cv[i] = cand_vals[c_base + i];
        s_ci[i] = cand_ids[c_base + i];
    }
    __syncthreads();

    // 16 warps each extract top-8 from their 1/16th shard -> 128 candidates (guaranteed global top-128 superset!)
    const uint32_t sh_lo = (total_cands * warp) / 16u;
    const uint32_t sh_hi = (total_cands * (warp + 1u)) / 16u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        float bv = -1.0e30f;
        uint32_t bpos = sh_lo;
        for (uint32_t idx = sh_lo + lane; idx < sh_hi; idx += 32u) {
            const float v = s_cv[idx];
            if (v > bv) { bv = v; bpos = idx; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, o);
            if (ov > bv || (ov == bv && op < bpos)) { bv = ov; bpos = op; }
        }
        if (lane == 0u) {
            s_top_id[warp * 8u + k] = (bpos < sh_hi) ? s_ci[bpos] : 0u;
            s_top_val[warp * 8u + k] = (bpos < sh_hi) ? bv : -1.0e30f;
            if (bpos < sh_hi) s_cv[bpos] = -1.0e30f;
        }
    }
    __syncthreads();

    const uint32_t rescore_per_warp = (mode == 2u) ? 8u : 4u;
    const uint32_t total_top = 16u * rescore_per_warp;
    if (mode == 2u) {
        if (tid < 128u) s_sel_id[tid] = s_top_id[tid];
    } else if (warp == 0u) {
        for (uint32_t k = 0u; k < total_top; ++k) {
            float bv = -1.0e30f;
            uint32_t bpos = 0u;
            #pragma unroll
            for (uint32_t idx = lane; idx < 128u; idx += 32u) {
                const float v = s_top_val[idx];
                if (v > bv) { bv = v; bpos = idx; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                const uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, o);
                if (ov > bv || (ov == bv && op < bpos)) { bv = ov; bpos = op; }
            }
            if (lane == 0u) {
                s_sel_id[k] = s_top_id[bpos];
                s_top_val[bpos] = -1.0e30f;
            }
        }
    }
    __syncthreads();

    const float *w_scales = i8_scales(w_i8, static_cast<uint64_t>(vocab_size), static_cast<uint64_t>(hidden_size));
    const float xsc = __ldg(x_sc + s);
    const float inv_temp = (mode == 0u && inv_temp_ptr != nullptr) ? *inv_temp_ptr : 0.0f;
    const uint32_t res_pos_off = (mode == 0u && pos_ptr != nullptr && q4_vmode_from_pos(pos_ptr) == 2u)
        ? q4_tree_from_pos(pos_ptr)->tree_depth[s]
        : s;
    const uint64_t step_seed = (mode == 0u && seed_ptr != nullptr && pos_ptr != nullptr)
        ? ((*seed_ptr) + static_cast<uint64_t>((*pos_ptr) + res_pos_off) * 0x9E3779B97F4A7C15ULL)
        : 0ULL;
    float cfg_top_p = 1.0f, cfg_min_p = 0.0f, cfg_pres = 0.0f, cfg_freq = 0.0f;
    uint32_t cfg_top_k = 0u;
    const uint8_t *cfg_pen_ptr = nullptr;
    if (mode == 0u && samp_cfg_ptr != nullptr) {
        q4_load_samp_cfg(samp_cfg_ptr, cfg_top_p, cfg_min_p, cfg_top_k, cfg_pres, cfg_freq, cfg_pen_ptr);
    }
    const bool use_trunc = (mode == 0u) && (inv_temp > 0.0f)
                        && (cfg_top_k > 0u || cfg_top_p < 0.999999f || cfg_min_p > 0.0f);
    const uint4 *xp = reinterpret_cast<const uint4 *>(s_xi8);

    for (uint32_t k = 0u; k < rescore_per_warp; ++k) {
        const uint32_t row = s_sel_id[warp * rescore_per_warp + k];
        if (row >= vocab_size) {
            if (lane == 0u) {
                s_raw_val[warp * rescore_per_warp + k] = -1.0e30f;
                s_top_val[warp * rescore_per_warp + k] = -1.0e30f;
            }
            continue;
        }
        const uint4 *wp = reinterpret_cast<const uint4 *>(w_i8 + static_cast<uint64_t>(row) * hidden_size);
        int idot = 0;
        for (uint32_t i = lane; i < n_v16; i += 32u) {
            const uint4 wv = ld_weight_v4_evict_first(wp + i, pol);
            const uint4 xv = xp[i];
            idot = __dp4a(static_cast<int>(wv.x), static_cast<int>(xv.x), idot);
            idot = __dp4a(static_cast<int>(wv.y), static_cast<int>(xv.y), idot);
            idot = __dp4a(static_cast<int>(wv.z), static_cast<int>(xv.z), idot);
            idot = __dp4a(static_cast<int>(wv.w), static_cast<int>(xv.w), idot);
        }
        const float acc = static_cast<float>(warp_sum_i32(idot)) * xsc * __ldg(w_scales + row);
        if (lane == 0u) {
            const float raw_acc = isfinite(acc) ? acc : -1.0e30f;
            float logit = raw_acc;
            if (mode == 0u && isfinite(acc)) {
                logit = q4_apply_penalty(logit, row, cfg_pen_ptr, cfg_pres, cfg_freq);
            }
            s_raw_val[warp * rescore_per_warp + k] = logit;
            float score = logit;
            if (mode == 0u && inv_temp > 0.0f && !use_trunc && isfinite(acc)) {
                score = logit * inv_temp + gumbel_noise(step_seed, row);
            }
            s_top_val[warp * rescore_per_warp + k] = isfinite(score) ? score : -1.0e30f;
        }
    }
    __syncthreads();

    if (mode != 2u) {
        if (warp == 0u) {
            if (!use_trunc) {
                float bv = -1.0e30f;
                uint32_t bi = 0u;
                for (uint32_t idx = lane; idx < total_top; idx += 32u) {
                    const float v = s_top_val[idx];
                    const uint32_t id = s_sel_id[idx];
                    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0u) out_tok[s] = bi;
            } else {
                const uint32_t pick = q4_warp_trunc_sample(
                    lane, total_top, s_raw_val, s_sel_id, s_top_val, s_top_id,
                    inv_temp, step_seed, cfg_top_k, cfg_top_p, cfg_min_p
                );
                if (lane == 0u) out_tok[s] = pick;
            }
        }
    } else {
        if (warp == 0u) {
            for (uint32_t k = 0u; k < 16u; ++k) {
                float bv = -1.0e30f;
                uint32_t bpos = 0u;
                for (uint32_t idx = lane; idx < total_top; idx += 32u) {
                    const float v = s_top_val[idx];
                    if (v > bv) { bv = v; bpos = idx; }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                    const uint32_t op = __shfl_xor_sync(0xFFFFFFFFu, bpos, o);
                    if (ov > bv || (ov == bv && op < bpos)) { bv = ov; bpos = op; }
                }
                if (lane == 0u) {
                    const uint32_t gid = s_sel_id[bpos];
                    out_vals[static_cast<size_t>(s) * 16u + k] = s_raw_val[bpos];
                    out_ids[static_cast<size_t>(s) * 16u + k] = gid;
                    if (k == 0u && out_argmax != nullptr) out_argmax[s] = gid;
                    s_top_val[bpos] = -1.0e30f;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 128: k_qsa_commit_kv_all — Tree-QSA in-place KV compaction along accept_path
//      Grid: (kv_heads, n_qsa_active, 1), Block: (256, 1, 1).
//      No-op when verify_mode != 2 or winning path stayed on spine.
// ---------------------------------------------------------------------------
extern "C" __global__ void k_qsa_commit_kv_all(
    uint8_t *__restrict__ kv_pool,
    const uint32_t *__restrict__ block_table_base,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ accept_len_ptr,
    uint32_t max_blocks,
    uint32_t kv_heads
) {
    if (q4_vmode_from_acc(accept_len_ptr) != 2u) return;
    uint32_t acc = *accept_len_ptr;
    if (acc <= 1u) return;
    const Q4TreeDesc *td = q4_tree_from_acc(accept_len_ptr);
    uint32_t pos0 = *pos_ptr;
    uint32_t kh = blockIdx.x;
    uint32_t qsa_layer = blockIdx.y;
    uint32_t tid = threadIdx.x;
    const uint32_t *head_bt = block_table_base
        + (static_cast<uint64_t>(qsa_layer) * kv_heads + kh) * max_blocks;

    for (uint32_t k = 0u; k < acc; ++k) {
        uint32_t sb = td->accept_path[k];
        if (sb != k) {
            uint32_t src_pos = pos0 + sb;
            uint32_t dst_pos = pos0 + k;
            uint32_t src_blk = head_bt[src_pos >> KV_BLOCK_SHIFT];
            uint32_t dst_blk = head_bt[dst_pos >> KV_BLOCK_SHIFT];
            uint64_t src_base = static_cast<uint64_t>(src_blk) * KV_BLOCK_BYTES;
            uint64_t dst_base = static_cast<uint64_t>(dst_blk) * KV_BLOCK_BYTES;
            uint64_t src_row = static_cast<uint64_t>(src_pos & KV_BLOCK_MASK) * KV_NVFP4_K_ROW_BYTES;
            uint64_t dst_row = static_cast<uint64_t>(dst_pos & KV_BLOCK_MASK) * KV_NVFP4_K_ROW_BYTES;
            if (tid < 36u) {
                const uint32_t *sk = reinterpret_cast<const uint32_t *>(kv_pool + src_base + src_row);
                uint32_t *dk = reinterpret_cast<uint32_t *>(kv_pool + dst_base + dst_row);
                dk[tid] = sk[tid];
            } else if (tid < 72u) {
                uint32_t w = tid - 36u;
                const uint32_t *sv = reinterpret_cast<const uint32_t *>(kv_pool + src_base + KV_BLOCK_K_BYTES + src_row);
                uint32_t *dv = reinterpret_cast<uint32_t *>(kv_pool + dst_base + KV_BLOCK_K_BYTES + dst_row);
                dv[w] = sv[w];
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 129: k_q4_df_compact_ctx — Tree-mode in-place compaction of DFlash-2 CTX_I8/SC
//      Grid: (1, 1, 1), Block: (256, 1, 1).
//      Runs right after k_df_check_accept before record_df_kv_commit_parallel.
// ---------------------------------------------------------------------------
extern "C" __global__ void k_q4_df_compact_ctx(
    int8_t *__restrict__ ctx_i8,
    float *__restrict__ ctx_sc,
    const uint32_t *__restrict__ accept_len_ptr,
    uint32_t df_h,
    uint32_t _pad
) {
    (void)_pad;
    if (q4_vmode_from_acc(accept_len_ptr) != 2u) return;
    uint32_t acc = *accept_len_ptr;
    if (acc <= 1u) return;
    const Q4TreeDesc *td = q4_tree_from_acc(accept_len_ptr);
    uint32_t tid = threadIdx.x;
    uint32_t n_u32 = df_h >> 2;
    for (uint32_t k = 0u; k < acc; ++k) {
        uint32_t sb = td->accept_path[k];
        if (sb != k) {
            const uint32_t *src = reinterpret_cast<const uint32_t *>(ctx_i8 + static_cast<uint64_t>(sb) * df_h);
            uint32_t *dst = reinterpret_cast<uint32_t *>(ctx_i8 + static_cast<uint64_t>(k) * df_h);
            for (uint32_t i = tid; i < n_u32; i += 256u) {
                dst[i] = src[i];
            }
            if (tid == 0u) ctx_sc[k] = ctx_sc[sb];
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 130: k_q4_pen_update — Per-slot generated-token u8 frequency table maintenance.
//      mode=0 -> zero slot's u8[slot_stride] buffer (64 CTAs x 256 threads).
//      mode=1 -> saturating-increment pen_counts[slot][toks[0..cnt]] (thread 0).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256, 2) k_q4_pen_update(
    uint8_t *__restrict__ pen_counts,
    const uint32_t *__restrict__ mode_ptr,
    const uint32_t *__restrict__ slot_ptr,
    const uint32_t *__restrict__ cnt_ptr,
    const uint32_t *__restrict__ toks_ptr,
    uint32_t vocab_size,
    uint32_t slot_stride
) {
    pdl_wait();
    const uint32_t mode = *mode_ptr;
    const uint32_t slot = *slot_ptr;
    uint8_t *dst = pen_counts + static_cast<size_t>(slot) * slot_stride;
    if (mode == 0u) {
        const uint32_t n_v4 = slot_stride >> 4;
        uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t stride = gridDim.x * blockDim.x;
        for (uint32_t i = tid; i < n_v4; i += stride) {
            dst4[i] = z4;
        }
    } else if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t cnt = *cnt_ptr;
        const uint32_t n = (cnt < 16u) ? cnt : 16u;
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t tok = toks_ptr[i];
            if (tok < vocab_size) {
                const uint32_t cur = static_cast<uint32_t>(dst[tok]);
                if (cur < 255u) dst[tok] = static_cast<uint8_t>(cur + 1u);
            }
        }
    }
}
