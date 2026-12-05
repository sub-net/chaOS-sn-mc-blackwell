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

// ---------------------------------------------------------------------------
// Inline Blackwell (sm_120a) conversion & warp reduction helpers
// ---------------------------------------------------------------------------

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

// Cooperatively load tile x_i8[0..B, k_tile..k_tile+128] (INT8) into s_x32[16*32] (2 KiB).
__device__ __forceinline__ void load_tile_x16x128_i8(
    uint32_t *s_x32,
    const int8_t *x_i8,
    uint32_t K,
    uint32_t k_tile,
    uint32_t B,
    uint32_t tid
) {
    uint32_t k_u32 = K >> 2;
    uint32_t kt_u32 = k_tile >> 2;
    const uint32_t *x32 = reinterpret_cast<const uint32_t *>(x_i8);
    #pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        uint32_t idx = u * 128u + tid; // 0..511 -> (b = idx >> 5, col_u32 = idx & 31)
        uint32_t b = idx >> 5;
        uint32_t col = idx & 31u;
        s_x32[idx] = (b < B) ? x32[static_cast<uint64_t>(b) * k_u32 + kt_u32 + col] : 0u;
    }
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

// 16-lane sub-warp max reduction (zero shared memory, 4 warp shuffles)
__device__ __forceinline__ float block16_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

// NVFP4 KV cache row stride per (kv_head, token) for head_dim=256:
//   [0..128)   128 B packed e2m1x2 (32 x u32, 8 nibbles per warp lane)
//   [128..160)  32 B FP16 block scales (16 x __half, 1 per 16 elements)
static constexpr uint64_t KV_NVFP4_ROW_BYTES = 160u;

__device__ __forceinline__ void store_kv_nvfp4_row(
    uint8_t *__restrict__ row,
    uint32_t d,
    float val
) {
    float amax = block16_max(fabsf(val));
    float sc = fmaxf(amax * (1.0f / 6.0f), 1e-7f);
    __half sc_h = __float2half(sc);
    float inv_sc = 1.0f / __half2float(sc_h);
    float q = val * inv_sc;
    float q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    if ((d & 1u) == 0u) {
        row[d >> 1] = f32x2_to_e2m1x2(q, q_hi);
    }
    if ((d & 15u) == 0u) {
        reinterpret_cast<__half *>(row + 128u)[d >> 4] = sc_h;
    }
}

__device__ __forceinline__ float dot16_h2_u4(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3,
    __half2 w4, __half2 w5, __half2 w6, __half2 w7,
    uint4 a_lo, uint4 a_hi
) {
    __half2 acc = __hmul2(w0, *reinterpret_cast<const __half2 *>(&a_lo.x));
    acc = __hfma2(w1, *reinterpret_cast<const __half2 *>(&a_lo.y), acc);
    acc = __hfma2(w2, *reinterpret_cast<const __half2 *>(&a_lo.z), acc);
    acc = __hfma2(w3, *reinterpret_cast<const __half2 *>(&a_lo.w), acc);
    acc = __hfma2(w4, *reinterpret_cast<const __half2 *>(&a_hi.x), acc);
    acc = __hfma2(w5, *reinterpret_cast<const __half2 *>(&a_hi.y), acc);
    acc = __hfma2(w6, *reinterpret_cast<const __half2 *>(&a_hi.z), acc);
    acc = __hfma2(w7, *reinterpret_cast<const __half2 *>(&a_hi.w), acc);
    return __low2float(acc) + __high2float(acc);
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

// Cooperatively load tile x[0..B, k_tile..k_tile+64] (FP32) into s_x32[16*32] (BF16x2).
// Requires blockDim.x == 128 (4 warps; each thread loads 4 pairs = 8 floats).
__device__ __forceinline__ void load_tile_x16x64_bf16(
    uint32_t *s_x32,
    const float *x,
    uint32_t K,
    uint32_t k_tile,
    uint32_t B,
    uint32_t tid
) {
    #pragma unroll
    for (uint32_t u = 0u; u < 4u; ++u) {
        uint32_t idx = u * 128u + tid; // 0..511 -> (b = idx >> 5, col_pair = idx & 31)
        uint32_t b = idx >> 5;
        uint32_t col = (idx & 31u) * 2u;
        uint32_t packed = 0u;
        if (b < B) {
            const float2 *xp = reinterpret_cast<const float2 *>(x + static_cast<uint64_t>(b) * K + k_tile + col);
            float2 v = *xp;
            packed = pack_f32x2_bf16(v.x, v.y);
        }
        s_x32[idx] = packed;
    }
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
    const uint16_t *__restrict__ embed_bf16
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048u) {
        float v = bf16_to_f32(embed_bf16[i]);
        res_hc[0u * 2048u + i] = v;
        res_hc[1u * 2048u + i] = v;
        res_hc[2u * 2048u + i] = v;
        res_hc[3u * 2048u + i] = v;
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
extern "C" __global__ void k_hc_norm(
    float *__restrict__ x_norm,
    int8_t *__restrict__ x_norm_i8,
    float *__restrict__ x_norm_sc,
    const float *__restrict__ res_hc,
    const uint16_t *__restrict__ w_bf16
) {
    __shared__ float s_sum[16];
    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t base = stream * 2048u;

    float v0 = res_hc[base + tid];
    float v1 = res_hc[base + tid + 512u];
    float v2 = res_hc[base + tid + 1024u];
    float v3 = res_hc[base + tid + 1536u];
    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = sq;
    __syncthreads();

    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot += s_sum[w];
        s_sum[0] = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float inv = s_sum[0];
    float y0 = v0 * inv * bf16_to_f32(w_bf16[base + tid]);
    float y1 = v1 * inv * bf16_to_f32(w_bf16[base + tid + 512u]);
    float y2 = v2 * inv * bf16_to_f32(w_bf16[base + tid + 1024u]);
    float y3 = v3 * inv * bf16_to_f32(w_bf16[base + tid + 1536u]);
    x_norm[base + tid]         = y0;
    x_norm[base + tid + 512u]  = y1;
    x_norm[base + tid + 1024u] = y2;
    x_norm[base + tid + 1536u] = y3;

    float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_sum[0];
        #pragma unroll
        for (int w = 1; w < 16; ++w) mx = fmaxf(mx, s_sum[w]);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        x_norm_sc[stream] = sc;
        s_sum[0] = 1.0f / sc;
    }
    __syncthreads();

    float inv_sc = s_sum[0];
    x_norm_i8[base + tid]         = f32_to_i8(y0, inv_sc);
    x_norm_i8[base + tid + 512u]  = f32_to_i8(y1, inv_sc);
    x_norm_i8[base + tid + 1024u] = f32_to_i8(y2, inv_sc);
    x_norm_i8[base + tid + 1536u] = f32_to_i8(y3, inv_sc);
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

    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        acc = dot8_bf16(__ldg(w_vec + i), x_vec[i * 2u], x_vec[i * 2u + 1u], acc);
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
    const float *__restrict__ x_norm_sc
) {
    __shared__ float s_part[8];
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    if (b < 256u) {
        // Each warp handles 1024 elements = 64 uint4 vectors -> 2 iters per lane!
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(W_down + static_cast<uint64_t>(b) * 8192u);
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_norm_i8);
        uint32_t base_v = warp_id * 64u;
        int iacc = 0;
        iacc = dot16_i8_dp4a(__ldg(w_vec + base_v + lane),        x_vec[base_v + lane],        iacc);
        iacc = dot16_i8_dp4a(__ldg(w_vec + base_v + 32u + lane),  x_vec[base_v + 32u + lane],  iacc);
        iacc = warp_sum_i32(iacc);
        if (lane == 0u) {
            s_part[warp_id] = static_cast<float>(iacc) * x_norm_sc[warp_id >> 1];
        }
        __syncthreads();
        if (tid == 0u) {
            float tot = s_part[0] + s_part[1] + s_part[2] + s_part[3]
                      + s_part[4] + s_part[5] + s_part[6] + s_part[7];
            float v = tot * i8_scales(W_down, 256ULL, 8192ULL)[b] * 0.25f;
            lo_out[b] = silu_f32(v);
        }
        return;
    }

    // Blocks 256..259: exact BF16 W_inject[4, 8192]
    uint32_t r = b - 256u;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W_inject + static_cast<uint64_t>(r) * 8192u);
    const float4 *x_vec = reinterpret_cast<const float4 *>(x_norm);
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t iter = 0u; iter < 4u; ++iter) {
        uint32_t idx = iter * 256u + tid;
        acc = dot8_bf16(__ldg(w_vec + idx), x_vec[idx * 2u], x_vec[idx * 2u + 1u], acc);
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
    const float *__restrict__ x_norm
) {
    __shared__ int8_t s_lo_i8[256];
    __shared__ float s_red[8];
    __shared__ float s_cur[16];
    __shared__ float s_lo_sc;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    float l0 = lo[tid];
    float am = warp_max(fabsf(l0));
    if (lane == 0u) s_red[warp_id] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        s_lo_sc = sc;
        s_red[0] = 1.0f / sc;
    }
    __syncthreads();
    s_lo_i8[tid] = f32_to_i8(l0, s_red[0]);
    __syncthreads();

    const float *scales = i8_scales(W_up, 8192ULL, 256ULL);
    const uint2 *lo2 = reinterpret_cast<const uint2 *>(s_lo_i8);
    uint2 x8 = lo2[lane];
    float lo_sc = s_lo_sc;
    uint32_t base_i = blockIdx.x * 16u;

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t loc = pass * 8u + warp_id;
        uint32_t i = base_i + loc;
        float mix = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t row = c * 2048u + i;
            const uint2 *w_vec = reinterpret_cast<const uint2 *>(W_up + static_cast<uint64_t>(row) * 256u);
            int iacc = dot8_i8_dp4a(__ldg(w_vec + lane), x8, 0);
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

    // Warp 0 lanes 0..15 quantize the 16-element group -> cur_i8[16*g..+15], cur_sc[g]!
    if (tid < 32u) {
        float v = (tid < 16u) ? s_cur[tid] : 0.0f;
        float mx = warp_max(fabsf(v));
        mx = __shfl_sync(0xFFFFFFFFu, mx, 0);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        if (tid == 0u) cur_sc[blockIdx.x] = sc;
        if (tid < 16u) cur_i8[base_i + tid] = f32_to_i8(v, 1.0f / sc);
    }
}

// ---------------------------------------------------------------------------
// 6. FUSED Row-wise INT8 GEMV (IDP.4A!) + HC Residual Injection (GDN out_proj & QSA o_proj)
//    Uses per-head INT8 scales (head_shift=7 for GDN dim 128, 8 for QSA dim 256)!
//    Grid: (512, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_bf16_matvec_hc_combine(
    float *__restrict__ res_hc,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_scales,
    const float *__restrict__ inject,
    uint32_t K,
    uint32_t head_shift
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= 2048u) return;

    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    const float *w_scales = i8_scales(W, 2048ULL, static_cast<uint64_t>(K));
    uint32_t n_vec = K >> 4;

    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        int p = dot16_i8_dp4a(__ldg(w_vec + i), x_vec[i], 0);
        uint32_t h = (i << 4) >> head_shift;
        acc = fmaf(static_cast<float>(p), x_scales[h], acc);
    }

    acc = warp_sum(acc) * w_scales[row];
    if (lane == 0u) {
        res_hc[0u * 2048u + row] += acc * inject[0];
        res_hc[1u * 2048u + row] += acc * inject[1];
        res_hc[2u * 2048u + row] += acc * inject[2];
        res_hc[3u * 2048u + row] += acc * inject[3];
    }
}

// ---------------------------------------------------------------------------
// 7. Fused Layer 1 PLE (norm_key, norm_query, dot gate, norm_conv, dilated conv1d, add)
//    Grid: (4, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_ple_fused(
    float *__restrict__ res_hc,
    const float *__restrict__ ple_k_raw,
    const float *__restrict__ ple_v,
    const uint16_t *__restrict__ norm_key,
    const uint16_t *__restrict__ norm_query,
    const uint16_t *__restrict__ norm_conv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state,
    const uint32_t *__restrict__ pos_ptr
) {
    __shared__ float s_buf[8];
    __shared__ float s_inv_k;
    __shared__ float s_inv_q;
    __shared__ float s_sig_g;
    __shared__ float s_inv_gv;

    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t base = stream * 2048u;

    float sq_k = 0.0f;
    float sq_q = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float kv = ple_k_raw[base + i];
        float qv = res_hc[base + i];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    sq_k = warp_sum(sq_k);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sq_k;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_inv_k = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    sq_q = warp_sum(sq_q);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sq_q;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_inv_q = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float inv_k = s_inv_k;
    float inv_q = s_inv_q;
    float dot = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float kn = ple_k_raw[base + i] * inv_k * bf16_to_f32(norm_key[base + i]);
        float qn = res_hc[base + i]    * inv_q * bf16_to_f32(norm_query[base + i]);
        dot += kn * qn;
    }
    dot = warp_sum(dot);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        float g = tot * 0.02209708691207961f;
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float g_nl = sgn * sqrtf(fmaxf(fabsf(g), 1e-6f));
        s_sig_g = sigmoid_f32(g_nl);
    }
    __syncthreads();

    float sig_g = s_sig_g;
    float sq_gv = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float gv = sig_g * ple_v[i];
        sq_gv += gv * gv;
    }
    sq_gv = warp_sum(sq_gv);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sq_gv;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_inv_gv = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float inv_gv = s_inv_gv;
    uint32_t pos = *pos_ptr;
    uint32_t slot0 = pos % 9u;
    uint32_t slot1 = (pos + 3u) % 9u;
    uint32_t slot2 = (pos + 6u) % 9u;

    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        uint32_t ch = base + i;
        float gv = sig_g * ple_v[i];
        float gvn = gv * inv_gv * bf16_to_f32(norm_conv[ch]);

        float w0 = bf16_to_f32(conv_w[ch * 4u + 0u]);
        float w1 = bf16_to_f32(conv_w[ch * 4u + 1u]);
        float w2 = bf16_to_f32(conv_w[ch * 4u + 2u]);
        float w3 = bf16_to_f32(conv_w[ch * 4u + 3u]);

        float s0 = conv_state[slot0 * 8192u + ch];
        float s1 = conv_state[slot1 * 8192u + ch];
        float s2 = conv_state[slot2 * 8192u + ch];
        float cv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * gvn;

        conv_state[slot0 * 8192u + ch] = gvn;
        res_hc[ch] += gv + silu_f32(cv);
    }
}

// ---------------------------------------------------------------------------
// 8. FUSED Row-wise INT8 (qkv[8192]+z[4096], IDP.4A) + BF16 (a[32]+b[32]) GDN In-Proj
//    Grid: (3088, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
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
    const float *__restrict__ x_sc_ptr
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    if (g_row >= 12352u) return;

    if (g_row < 12288u) {
        const int8_t *w_row;
        float *dst;
        float row_scale;
        if (g_row < 8192u) {
            w_row = W_qkv + static_cast<uint64_t>(g_row) * 2048u;
            dst = out_qkv + g_row;
            row_scale = i8_scales(W_qkv, 8192ULL, 2048ULL)[g_row];
        } else {
            uint32_t r = g_row - 8192u;
            w_row = W_z + static_cast<uint64_t>(r) * 2048u;
            dst = out_z + r;
            row_scale = i8_scales(W_z, 4096ULL, 2048ULL)[r];
        }
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t i = lane; i < 128u; i += 32u) {
            int d = dot16_i8_dp4a(__ldg(w_vec + i), x_vec[i], 0);
            acc = fmaf(static_cast<float>(d), x_sc_ptr[i], acc);
        }
        acc = warp_sum(acc);
        if (lane == 0u) *dst = acc * row_scale;
        return;
    }

    // Tiny BF16 decay/beta gates a[32], b[32]
    const uint16_t *w_row;
    float *dst;
    if (g_row < 12320u) {
        uint32_t r = g_row - 12288u;
        w_row = W_a + static_cast<uint64_t>(r) * 2048u;
        dst = out_a + r;
    } else {
        uint32_t r = g_row - 12320u;
        w_row = W_b + static_cast<uint64_t>(r) * 2048u;
        dst = out_b + r;
    }
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
    const float4 *x_vec = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t i = lane; i < 256u; i += 32u) {
        acc = dot8_bf16(__ldg(w_vec + i), x_vec[i * 2u], x_vec[i * 2u + 1u], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) *dst = acc;
}

// ---------------------------------------------------------------------------
// 9. GDN Causal Depthwise Conv1d (k=4) + SiLU on 8192-channel qkv
//    Grid: (32, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_gdn_conv_silu(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 8192u) return;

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

// ---------------------------------------------------------------------------
// 10. Fused GDN L2-norm + Recurrent Delta Rule + Gated RMSNorm + per-head INT8 quant
//     Grid: (32, 1, 1), Block: (128, 1, 1) — writes ATTN_MID_I8 + ATTN_MID_SC[32]!
// ---------------------------------------------------------------------------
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
    float *__restrict__ state_s
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];
    __shared__ float s_inv_q;
    __shared__ float s_inv_k;
    __shared__ float s_inv_o;

    uint32_t h = blockIdx.x;
    uint32_t kh = h >> 1;
    uint32_t v = threadIdx.x;

    float qv = qkv[kh * 128u + v];
    float kv = qkv[2048u + kh * 128u + v];

    float sq_q = warp_sum(qv * qv);
    if ((v & 31u) == 0u) s_red[v >> 5] = sq_q;
    __syncthreads();
    if (v == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_inv_q = rsqrtf(tot + 1e-6f) * 0.08838834764831845f;
    }
    __syncthreads();

    float sq_k = warp_sum(kv * kv);
    if ((v & 31u) == 0u) s_red[v >> 5] = sq_k;
    __syncthreads();
    if (v == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_inv_k = rsqrtf(tot + 1e-6f);
    }
    __syncthreads();

    s_q[v] = qv * s_inv_q;
    s_k[v] = kv * s_inv_k;
    __syncthreads();

    float beta = sigmoid_f32(b_in[h]);
    float dt_in = a_in[h] + dt_bias[h];
    float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
    float decay = expf(-expf(a_log[h]) * sp);

    float v_val = qkv[4096u + h * 128u + v];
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
    if ((v & 31u) == 0u) s_red[v >> 5] = sq_o;
    __syncthreads();
    if (v == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_inv_o = rsqrtf(tot * (1.0f / 128.0f) + 1e-6f);
    }
    __syncthreads();

    float z_val = z[h * 128u + v];
    float y = o_val * s_inv_o * bf16_to_f32(norm_w[v]) * sigmoid_f32(z_val);
    float am = warp_max(fabsf(y));
    if ((v & 31u) == 0u) s_red[v >> 5] = am;
    __syncthreads();
    if (v == 0u) {
        float mx = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        out_sc[h] = sc;
        s_inv_o = 1.0f / sc;
    }
    __syncthreads();
    out_i8[h * 128u + v] = f32_to_i8(y, s_inv_o);
}

// ---------------------------------------------------------------------------
// 11. FUSED Row-wise INT8 QSA Q+K+V Projections (IDP.4A!)
//     Grid: (2304, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_qsa_qkv_proj(
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    const int8_t *__restrict__ W_q,
    const int8_t *__restrict__ W_k,
    const int8_t *__restrict__ W_v,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc_ptr
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    if (g_row >= 9216u) return;

    const int8_t *w_row;
    float *dst;
    float row_scale;
    if (g_row < 8192u) {
        w_row = W_q + static_cast<uint64_t>(g_row) * 2048u;
        dst = out_q + g_row;
        row_scale = i8_scales(W_q, 8192ULL, 2048ULL)[g_row];
    } else if (g_row < 8704u) {
        uint32_t r = g_row - 8192u;
        w_row = W_k + static_cast<uint64_t>(r) * 2048u;
        dst = out_k + r;
        row_scale = i8_scales(W_k, 512ULL, 2048ULL)[r];
    } else {
        uint32_t r = g_row - 8704u;
        w_row = W_v + static_cast<uint64_t>(r) * 2048u;
        dst = out_v + r;
        row_scale = i8_scales(W_v, 512ULL, 2048ULL)[r];
    }

    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t i = lane; i < 128u; i += 32u) {
        int d = dot16_i8_dp4a(__ldg(w_vec + i), x_vec[i], 0);
        acc = fmaf(static_cast<float>(d), x_sc_ptr[i], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) *dst = acc * row_scale;
}

// ---------------------------------------------------------------------------
// 12. QSA Q/K RMSNorm + Partial NeoX RoPE (dims 0..64, theta=1e7) + KV Cache Append
//     Grid: (18, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_qsa_qk_rope_cache(
    float *__restrict__ q_out,
    float *__restrict__ gate_out,
    uint8_t *__restrict__ k_cache,
    uint8_t *__restrict__ v_cache,
    const float *__restrict__ q_gate_raw,
    const float *__restrict__ k_raw,
    const float *__restrict__ v_raw,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t max_seq_len
) {
    __shared__ float s_x[256];
    __shared__ float s_red[8];
    __shared__ float s_inv;

    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = *pos_ptr;

    if (b < 16u) {
        uint32_t h = b;
        float qv = q_gate_raw[h * 512u + d];
        float gv = q_gate_raw[h * 512u + 256u + d];
        gate_out[h * 256u + d] = gv;

        float sq = warp_sum(qv * qv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();

        s_x[d] = qv * s_inv * bf16_to_f32(q_norm_w[d]);
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[h * 256u + d] = res;
    } else {
        uint32_t kh = b - 16u;
        float kv = k_raw[kh * 256u + d];
        float vv = v_raw[kh * 256u + d];

        float sq = warp_sum(kv * kv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();

        s_x[d] = kv * s_inv * bf16_to_f32(k_norm_w[d]);
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t row_off = (static_cast<uint64_t>(kh) * max_seq_len + pos) * KV_NVFP4_ROW_BYTES;
        store_kv_nvfp4_row(k_cache + row_off, d, res);
        store_kv_nvfp4_row(v_cache + row_off, d, vv);
    }
}

// ---------------------------------------------------------------------------
// 13. QSA 8-Warp Parallel FlashDecoding (NVFP4 KV) + Sigmoid Gate + per-head INT8 quant
//     Grid: (16, 1, 1), Block: (256, 1, 1) — writes ATTN_MID_I8 + ATTN_MID_SC[16]!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_qsa_gqa_decode(
    int8_t *__restrict__ attn_out_i8,
    float *__restrict__ attn_out_sc,
    const float *__restrict__ q,
    const float *__restrict__ gate,
    const uint8_t *__restrict__ k_cache,
    const uint8_t *__restrict__ v_cache,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t max_seq_len
) {
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * 256];

    uint32_t h = blockIdx.x;
    uint32_t kh = h >> 3;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t seq_len = (*pos_ptr) + 1u;

    const float4 *q4 = reinterpret_cast<const float4 *>(q + h * 256u);
    float4 qa = q4[lane * 2u];
    float4 qb = q4[lane * 2u + 1u];
    const float sc = 0.0625f;
    __half2 qh0 = __floats2half2_rn(qa.x * sc, qa.y * sc);
    __half2 qh1 = __floats2half2_rn(qa.z * sc, qa.w * sc);
    __half2 qh2 = __floats2half2_rn(qb.x * sc, qb.y * sc);
    __half2 qh3 = __floats2half2_rn(qb.z * sc, qb.w * sc);

    const uint8_t *k_head = k_cache + static_cast<uint64_t>(kh) * max_seq_len * KV_NVFP4_ROW_BYTES;
    const uint8_t *v_head = v_cache + static_cast<uint64_t>(kh) * max_seq_len * KV_NVFP4_ROW_BYTES;
    const uint32_t blk_idx = lane >> 1;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (uint32_t t = warp_id; t < seq_len; t += 8u) {
        const uint8_t *k_row = k_head + static_cast<uint64_t>(t) * KV_NVFP4_ROW_BYTES;
        const uint8_t *v_row = v_head + static_cast<uint64_t>(t) * KV_NVFP4_ROW_BYTES;
        uint32_t k_pk = __ldg(reinterpret_cast<const uint32_t *>(k_row) + lane);
        uint32_t v_pk = __ldg(reinterpret_cast<const uint32_t *>(v_row) + lane);
        float k_sc = __half2float(__ldg(reinterpret_cast<const __half *>(k_row + 128u) + blk_idx));
        float v_sc = __half2float(__ldg(reinterpret_cast<const __half *>(v_row + 128u) + blk_idx));

        __half2 kacc = __hmul2(e2m1x2_to_h2(k_pk & 0xFFu), qh0);
        kacc = __hfma2(e2m1x2_to_h2((k_pk >> 8) & 0xFFu), qh1, kacc);
        kacc = __hfma2(e2m1x2_to_h2((k_pk >> 16) & 0xFFu), qh2, kacc);
        kacc = __hfma2(e2m1x2_to_h2((k_pk >> 24) & 0xFFu), qh3, kacc);
        float dot = (__low2float(kacc) + __high2float(kacc)) * k_sc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        float pv = p * v_sc;
        __half2 v01 = e2m1x2_to_h2(v_pk & 0xFFu);
        __half2 v23 = e2m1x2_to_h2((v_pk >> 8) & 0xFFu);
        __half2 v45 = e2m1x2_to_h2((v_pk >> 16) & 0xFFu);
        __half2 v67 = e2m1x2_to_h2((v_pk >> 24) & 0xFFu);
        o0 = fmaf(o0, alpha, pv * __low2float(v01));
        o1 = fmaf(o1, alpha, pv * __high2float(v01));
        o2 = fmaf(o2, alpha, pv * __low2float(v23));
        o3 = fmaf(o3, alpha, pv * __high2float(v23));
        o4 = fmaf(o4, alpha, pv * __low2float(v45));
        o5 = fmaf(o5, alpha, pv * __high2float(v45));
        o6 = fmaf(o6, alpha, pv * __low2float(v67));
        o7 = fmaf(o7, alpha, pv * __high2float(v67));
        l = l * alpha + p;
        m = m_new;
    }

    if (lane == 0u) {
        s_m[warp_id] = m;
        s_l[warp_id] = l;
    }
    uint32_t wbase = warp_id * 256u + lane * 8u;
    s_acc[wbase + 0u] = o0; s_acc[wbase + 1u] = o1;
    s_acc[wbase + 2u] = o2; s_acc[wbase + 3u] = o3;
    s_acc[wbase + 4u] = o4; s_acc[wbase + 5u] = o5;
    s_acc[wbase + 6u] = o6; s_acc[wbase + 7u] = o7;
    __syncthreads();

    float g_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float lw = s_l[w];
        if (lw > 0.0f) {
            float scw = expf(s_m[w] - g_m);
            g_l += lw * scw;
            g_acc += s_acc[w * 256u + tid] * scw;
        }
    }
    float g = sigmoid_f32(gate[h * 256u + tid]);
    float y = (g_acc / g_l) * g;

    float am = warp_max(fabsf(y));
    if (lane == 0u) s_m[warp_id] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_m[w]);
        float hsc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        attn_out_sc[h] = hsc;
        s_l[0] = 1.0f / hsc;
    }
    __syncthreads();
    attn_out_i8[h * 256u + tid] = f32_to_i8(y, s_l[0]);
}

// ---------------------------------------------------------------------------
// 14. MoE Router Softmax + Top-8 Selection + Renormalization
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_moe_router_topk8(
    uint32_t *__restrict__ top_ids,
    float *__restrict__ top_weights,
    const float *__restrict__ logits
) {
    __shared__ float s_probs[256];
    __shared__ float s_red[8];
    __shared__ uint32_t s_red_idx[8];
    __shared__ float s_max;
    __shared__ float s_sum;

    uint32_t tid = threadIdx.x;
    float val = logits[tid];

    float wm = warp_max(val);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = wm;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_red[0];
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        s_max = mx;
    }
    __syncthreads();

    float ex = expf(val - s_max);
    float ws = warp_sum(ex);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_sum = 1.0f / tot;
    }
    __syncthreads();

    s_probs[tid] = ex * s_sum;
    __syncthreads();

    __shared__ uint32_t sel_id[8];
    __shared__ float sel_w[8];
    for (int k = 0; k < 8; ++k) {
        float p = s_probs[tid];
        uint32_t idx = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_down_sync(0xFFFFFFFFu, p, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (op > p || (op == p && oi < idx)) {
                p = op;
                idx = oi;
            }
        }
        if ((tid & 31u) == 0u) {
            s_red[tid >> 5] = p;
            s_red_idx[tid >> 5] = idx;
        }
        __syncthreads();
        if (tid == 0u) {
            float bp = -1.0f;
            uint32_t bi = 0u;
            for (int w = 0; w < 8; ++w) {
                if (s_red[w] > bp || (s_red[w] == bp && s_red_idx[w] < bi)) {
                    bp = s_red[w];
                    bi = s_red_idx[w];
                }
            }
            sel_id[k] = bi;
            sel_w[k] = bp;
            s_probs[bi] = -1.0f;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) wsum += sel_w[k];
        float inv_w = 1.0f / wsum;
        for (int k = 0; k < 8; ++k) {
            top_ids[k] = sel_id[k];
            top_weights[k] = sel_w[k] * inv_w;
        }
    }
}

// ---------------------------------------------------------------------------
// NVFP4 hardware-accelerated block-16 dot product using sm_120a F2FP.E2M1/E4M3 + FP32 FFMA
// ---------------------------------------------------------------------------
static constexpr uint64_t EXP_W_STRIDE = 524288ULL;
static constexpr uint64_t EXP_S_STRIDE = 65536ULL;
static constexpr uint64_t EXP_SCALES_OFF = 256ULL * EXP_W_STRIDE;
static constexpr uint64_t EXP_S2_OFF = 256ULL * (EXP_W_STRIDE + EXP_S_STRIDE);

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

// ---------------------------------------------------------------------------
// 15. Fused NVFP4 MoE Gate + Up + SiLU*Up (hardware sm_120a F2FP + FP32 FFMA)
//     Grid: (64, 8, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_moe_nvfp4_gate_up(
    float *__restrict__ act_out,
    const uint8_t *__restrict__ gate_base,
    const uint8_t *__restrict__ up_base,
    const float *__restrict__ x,
    const uint32_t *__restrict__ top_ids
) {
    uint32_t k = blockIdx.y;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 8u + warp_id;
    if (row >= 512u) return;

    uint64_t exp_id = static_cast<uint64_t>(top_ids[k]);

    const uint2 *gw = reinterpret_cast<const uint2 *>(gate_base + exp_id * EXP_W_STRIDE + row * 1024u);
    const uint8_t *gs = gate_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + row * 128u;
    float gs2 = *reinterpret_cast<const float *>(gate_base + EXP_S2_OFF + exp_id * 4u);

    const uint2 *uw = reinterpret_cast<const uint2 *>(up_base + exp_id * EXP_W_STRIDE + row * 1024u);
    const uint8_t *us = up_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + row * 128u;
    float us2 = *reinterpret_cast<const float *>(up_base + EXP_S2_OFF + exp_id * 4u);

    const float4 *x4 = reinterpret_cast<const float4 *>(x);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    #pragma unroll
    for (uint32_t iter = 0u; iter < 4u; ++iter) {
        uint32_t blk = iter * 32u + lane;
        const float4 *xb = x4 + blk * 4u;
        float4 a0 = xb[0], a1 = xb[1], a2 = xb[2], a3 = xb[3];
        __half2 h0 = __floats2half2_rn(a0.x * 0.25f, a0.y * 0.25f);
        __half2 h1 = __floats2half2_rn(a0.z * 0.25f, a0.w * 0.25f);
        __half2 h2 = __floats2half2_rn(a1.x * 0.25f, a1.y * 0.25f);
        __half2 h3 = __floats2half2_rn(a1.z * 0.25f, a1.w * 0.25f);
        __half2 h4 = __floats2half2_rn(a2.x * 0.25f, a2.y * 0.25f);
        __half2 h5 = __floats2half2_rn(a2.z * 0.25f, a2.w * 0.25f);
        __half2 h6 = __floats2half2_rn(a3.x * 0.25f, a3.y * 0.25f);
        __half2 h7 = __floats2half2_rn(a3.z * 0.25f, a3.w * 0.25f);
        g_acc += dot16_nvfp4_h2_pre(__ldg(gw + blk), __ldg(gs + blk), h0, h1, h2, h3, h4, h5, h6, h7);
        u_acc += dot16_nvfp4_h2_pre(__ldg(uw + blk), __ldg(us + blk), h0, h1, h2, h3, h4, h5, h6, h7);
    }

    g_acc = warp_sum(g_acc) * (gs2 * 4.0f);
    u_acc = warp_sum(u_acc) * (us2 * 4.0f);
    if (lane == 0u) {
        act_out[k * 512u + row] = silu_f32(g_acc) * u_acc;
    }
}

// ---------------------------------------------------------------------------
// 16. FUSED NVFP4 MoE Down + Shared Expert Add + Hyper-Connection Residual Injection
//     Grid: (512, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_moe_nvfp4_down_hc(
    float *__restrict__ res_hc,
    const uint8_t *__restrict__ down_base,
    const float *__restrict__ act_in,
    const uint32_t *__restrict__ top_ids,
    const float *__restrict__ top_weights,
    const float *__restrict__ sh_out,
    const float *__restrict__ sh_scalar,
    const float *__restrict__ inject
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= 2048u) return;

    float total = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint64_t exp_id = static_cast<uint64_t>(top_ids[k]);
        float w = top_weights[k];
        const uint2 *dw = reinterpret_cast<const uint2 *>(down_base + exp_id * EXP_W_STRIDE + row * 256u);
        const uint8_t *ds = down_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + row * 32u;
        float ds2 = *reinterpret_cast<const float *>(down_base + EXP_S2_OFF + exp_id * 4u) * 16.0f;

        const float4 *xb = reinterpret_cast<const float4 *>(act_in + k * 512u) + lane * 4u;
        float4 a0 = xb[0], a1 = xb[1], a2 = xb[2], a3 = xb[3];
        __half2 h0 = __floats2half2_rn(a0.x * 0.0625f, a0.y * 0.0625f);
        __half2 h1 = __floats2half2_rn(a0.z * 0.0625f, a0.w * 0.0625f);
        __half2 h2 = __floats2half2_rn(a1.x * 0.0625f, a1.y * 0.0625f);
        __half2 h3 = __floats2half2_rn(a1.z * 0.0625f, a1.w * 0.0625f);
        __half2 h4 = __floats2half2_rn(a2.x * 0.0625f, a2.y * 0.0625f);
        __half2 h5 = __floats2half2_rn(a2.z * 0.0625f, a2.w * 0.0625f);
        __half2 h6 = __floats2half2_rn(a3.x * 0.0625f, a3.y * 0.0625f);
        __half2 h7 = __floats2half2_rn(a3.z * 0.0625f, a3.w * 0.0625f);
        float d = dot16_nvfp4_h2_pre(__ldg(dw + lane), __ldg(ds + lane), h0, h1, h2, h3, h4, h5, h6, h7);
        d = warp_sum(d) * ds2;
        if (lane == 0u) {
            total = fmaf(w, d, total);
        }
    }
    if (lane == 0u) {
        float b = total + sh_out[row] * (*sh_scalar);
        res_hc[0u * 2048u + row] += b * inject[0];
        res_hc[1u * 2048u + row] += b * inject[1];
        res_hc[2u * 2048u + row] += b * inject[2];
        res_hc[3u * 2048u + row] += b * inject[3];
    }
}

// ---------------------------------------------------------------------------
// 17. FUSED Row-wise INT8 Shared Expert Gate+Up (IDP.4A!) + BF16 Scalar Gate
//     Grid: (257, 1, 1), Block: (64, 1, 1) — block 256 computes sigmoid(W_sh_gate . x)!
// ---------------------------------------------------------------------------
// 17. FUSED Row-wise INT8 Shared Gate+Up+SiLU+Mul + Fused Per-16 Quant -> sh_mid_i8[512], sh_mid_sc[32]
//     Grid: (33, 1, 1), Block: (256, 1, 1) — blocks 0..31 do 16 rows/blk, block 32 does sh_scalar
// ---------------------------------------------------------------------------
extern "C" __global__ void k_shared_gate_up_silu(
    int8_t *__restrict__ out_mid_i8,
    float *__restrict__ out_mid_sc,
    float *__restrict__ out_scalar,
    const int8_t *__restrict__ W_gate,
    const int8_t *__restrict__ W_up,
    const uint16_t *__restrict__ W_sh_gate,
    const float *__restrict__ x,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc
) {
    __shared__ float s_mid[16];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    if (blockIdx.x == 32u) {
        if (warp_id != 0u) return;
        const uint4 *ws = reinterpret_cast<const uint4 *>(W_sh_gate);
        const float4 *x_vec = reinterpret_cast<const float4 *>(x);
        float sa = 0.0f;
        #pragma unroll
        for (uint32_t i = lane; i < 256u; i += 32u) {
            sa = dot8_bf16(__ldg(ws + i), x_vec[i * 2u], x_vec[i * 2u + 1u], sa);
        }
        sa = warp_sum(sa);
        if (lane == 0u) *out_scalar = sigmoid_f32(sa);
        return;
    }

    uint32_t base_row = blockIdx.x * 16u;
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    const float *g_scales = i8_scales(W_gate, 512ULL, 2048ULL);
    const float *u_scales = i8_scales(W_up,   512ULL, 2048ULL);

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t loc = pass * 8u + warp_id;
        uint32_t row = base_row + loc;
        const uint4 *wg = reinterpret_cast<const uint4 *>(W_gate + static_cast<uint64_t>(row) * 2048u);
        const uint4 *wu = reinterpret_cast<const uint4 *>(W_up   + static_cast<uint64_t>(row) * 2048u);
        float ga = 0.0f;
        float ua = 0.0f;
        #pragma unroll
        for (uint32_t i = lane; i < 128u; i += 32u) {
            uint4 xv = x_vec[i];
            float xs = x_sc[i];
            ga = fmaf(static_cast<float>(dot16_i8_dp4a(__ldg(wg + i), xv, 0)), xs, ga);
            ua = fmaf(static_cast<float>(dot16_i8_dp4a(__ldg(wu + i), xv, 0)), xs, ua);
        }
        float gf = warp_sum(ga) * g_scales[row];
        float uf = warp_sum(ua) * u_scales[row];
        if (lane == 0u) s_mid[loc] = silu_f32(gf) * uf;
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

extern "C" __global__ void k_sample_stage1(
    float *__restrict__ block_vals,
    uint32_t *__restrict__ block_ids,
    const float *__restrict__ logits,
    uint32_t vocab,
    const float *__restrict__ inv_temp_ptr,
    const uint64_t *__restrict__ seed_ptr
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];

    uint32_t tid = threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    float inv_temp = *inv_temp_ptr;
    uint64_t seed = *seed_ptr;

    float best_v = -1e30f;
    uint32_t best_i = 0u;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < vocab; i += stride) {
        float v = logits[i];
        if (inv_temp > 0.0f) {
            v = v * inv_temp + gumbel_noise(seed, i);
        }
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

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
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = -1e30f;
        uint32_t bi = 0u;
        for (int w = 0; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) {
                bv = s_val[w];
                bi = s_id[w];
            }
        }
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
    }
}

extern "C" __global__ void k_sample_stage2(
    uint32_t *__restrict__ out_token,
    const float *__restrict__ block_vals,
    const uint32_t *__restrict__ block_ids
) {
    __shared__ float s_val[8];
    __shared__ uint32_t s_id[8];

    uint32_t tid = threadIdx.x;
    float best_v = block_vals[tid];
    uint32_t best_i = block_ids[tid];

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
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = -1e30f;
        uint32_t bi = 0u;
        for (int w = 0; w < 8; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) {
                bv = s_val[w];
                bi = s_id[w];
            }
        }
        out_token[0] = bi;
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
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048u) {
        const uint16_t *pair = pairs_bf16 + static_cast<uint64_t>(b) * 4096u;
        float v = bf16_to_f32(pair[i]);
        float *rh = res_hc + static_cast<uint64_t>(b) * 8192u;
        rh[0u * 2048u + i] = v;
        rh[1u * 2048u + i] = v;
        rh[2u * 2048u + i] = v;
        rh[3u * 2048u + i] = v;
        ple_emb[static_cast<uint64_t>(b) * 2048u + i] = bf16_to_f32(pair[2048u + i]);
    }
}

// ---------------------------------------------------------------------------
// 21. Batched 4-stream RMSNorm + fused per-stream INT8 quant
//     Grid: (4, 16, 1), Block: (512, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_hc_norm(
    float *__restrict__ x_norm,
    int8_t *__restrict__ x_norm_i8,
    float *__restrict__ x_norm_sc,
    const float *__restrict__ res_hc,
    const uint16_t *__restrict__ w_bf16,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;
    __shared__ float s_sum[16];
    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t wbase = stream * 2048u;
    uint64_t bbase = static_cast<uint64_t>(b) * 8192u + wbase;

    float v0 = res_hc[bbase + tid];
    float v1 = res_hc[bbase + tid + 512u];
    float v2 = res_hc[bbase + tid + 1024u];
    float v3 = res_hc[bbase + tid + 1536u];
    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = sq;
    __syncthreads();

    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot += s_sum[w];
        s_sum[0] = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float inv = s_sum[0];
    float y0 = v0 * inv * bf16_to_f32(w_bf16[wbase + tid]);
    float y1 = v1 * inv * bf16_to_f32(w_bf16[wbase + tid + 512u]);
    float y2 = v2 * inv * bf16_to_f32(w_bf16[wbase + tid + 1024u]);
    float y3 = v3 * inv * bf16_to_f32(w_bf16[wbase + tid + 1536u]);
    x_norm[bbase + tid]         = y0;
    x_norm[bbase + tid + 512u]  = y1;
    x_norm[bbase + tid + 1024u] = y2;
    x_norm[bbase + tid + 1536u] = y3;

    float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_sum[0];
        #pragma unroll
        for (int w = 1; w < 16; ++w) mx = fmaxf(mx, s_sum[w]);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        x_norm_sc[static_cast<uint64_t>(b) * 4u + stream] = sc;
        s_sum[0] = 1.0f / sc;
    }
    __syncthreads();

    float inv_sc = s_sum[0];
    x_norm_i8[bbase + tid]         = f32_to_i8(y0, inv_sc);
    x_norm_i8[bbase + tid + 512u]  = f32_to_i8(y1, inv_sc);
    x_norm_i8[bbase + tid + 1024u] = f32_to_i8(y2, inv_sc);
    x_norm_i8[bbase + tid + 1536u] = f32_to_i8(y3, inv_sc);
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

    auto apply_act = [scale, act_mode](float v) -> float {
        v *= scale;
        if (act_mode != 0u) {
            float sg = 1.0f / (1.0f + __expf(-v));
            v = (act_mode == 1u) ? (v * sg) : ((act_mode == 2u) ? (2.0f * sg) : sg);
        }
        return v;
    };

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            uint4 w8 = __ldg(w_vec + i);
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    const float4 *xb = x_f4 + static_cast<uint64_t>(bi) * x_stride_f4;
                    acc[b] = dot8_bf16(w8, __ldg(xb + i * 2u), __ldg(xb + i * 2u + 1u), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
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
    const uint32_t *__restrict__ batch_ptr
) {
    __shared__ float s_part[4][16];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t B = *batch_ptr;
    bool has_inject = (gridDim.x == 260u);

    if (has_inject && blockIdx.x < 4u) {
        // Blocks 0..3 FIRST: exact BF16 W_inject[4, 8192] (zero tail-wave stall!)
        uint32_t r = blockIdx.x;
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(
            W_inject + static_cast<uint64_t>(r) * 8192u + warp_id * 2048u
        );
        const float4 *x_f4 = reinterpret_cast<const float4 *>(x_norm) + warp_id * 512u;
        for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t i = lane; i < 256u; i += 32u) {
                uint4 w8 = __ldg(w_vec + i);
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    uint32_t bi = b0 + b;
                    if (bi < B) {
                        const float4 *xb = x_f4 + static_cast<uint64_t>(bi) * 2048u;
                        acc[b] = dot8_bf16(w8, __ldg(xb + i * 2u), __ldg(xb + i * 2u + 1u), acc[b]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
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
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(
        W_down + static_cast<uint64_t>(row) * 8192u + warp_id * 2048u
    );
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_norm_i8) + warp_id * 128u;
    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t i = lane; i < 128u; i += 32u) {
            uint4 w = __ldg(w_vec + i);
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    acc[b] = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(bi) * 512u + i), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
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
        float v = tot * i8_scales(W_down, 256ULL, 8192ULL)[row] * 0.25f;
        lo_out[static_cast<uint64_t>(tid) * 256u + row] = v / (1.0f + __expf(-v));
    }
}

// ---------------------------------------------------------------------------
// 24. Coalesced LDG.64 Batched HC Up + Mix + FUSED Per-16 INT8 Quant (16 warps/blk, 1 pass!)
//     Grid: (128, 1, 1), Block: (512, 1, 1) — 1 warp per channel, eliminates 80 BQuantI8!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_hc_up_mix(
    float *__restrict__ cur,
    int8_t *__restrict__ cur_i8,
    float *__restrict__ cur_sc_p16,
    const int8_t *__restrict__ W_up,
    const float *__restrict__ lo,
    const float *__restrict__ x_norm,
    const uint32_t *__restrict__ batch_ptr
) {
    __shared__ int8_t s_lo_i8[16 * 256];
    __shared__ float s_lo_sc[16];
    __shared__ float s_cur[8][16];
    uint32_t B = *batch_ptr;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    // 16 warps quantize ALL B <= 16 rows of lo[0..B, 256] in ONE parallel step!
    if (warp_id < B) {
        const float *lb = lo + static_cast<uint64_t>(warp_id) * 256u;
        float am = 0.0f;
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            am = fmaxf(am, fabsf(lb[u * 32u + lane]));
        }
        am = warp_max(am);
        am = __shfl_sync(0xFFFFFFFFu, am, 0);
        float sc = fmaxf(am, 1e-12f) * (1.0f / 127.0f);
        float inv_sc = 1.0f / sc;
        if (lane == 0u) s_lo_sc[warp_id] = sc;
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            s_lo_i8[warp_id * 256u + u * 32u + lane] = f32_to_i8(lb[u * 32u + lane], inv_sc);
        }
    }
    __syncthreads();

    uint32_t base_n = blockIdx.x * 16u;
    uint32_t n = base_n + warp_id;
    const uint2 *s_lo2 = reinterpret_cast<const uint2 *>(s_lo_i8);
    const float *scales = i8_scales(W_up, 8192ULL, 256ULL);

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        float mix[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t row = c * 2048u + n;
            uint2 w8 = __ldg(reinterpret_cast<const uint2 *>(W_up + static_cast<uint64_t>(row) * 256u) + lane);
            float wsc = scales[row];
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int d = warp_sum_i32(dot8_i8_dp4a(w8, s_lo2[bi * 32u + lane], 0));
                    if (lane == 0u) {
                        float v = static_cast<float>(d) * s_lo_sc[bi] * wsc;
                        mix[b] = fmaf(1.0f / (1.0f + __expf(-v)), x_norm[static_cast<uint64_t>(bi) * 8192u + row], mix[b]);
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
                    cur[static_cast<uint64_t>(bi) * 2048u + n] = val;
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
                    cur_i8[static_cast<uint64_t>(bi) * 2048u + base_n + lane] = f32_to_i8(v, inv_sc);
                }
                if (lane == 0u) {
                    cur_sc_p16[static_cast<uint64_t>(bi) * 128u + blockIdx.x] = sc;
                }
            }
        }
        if (b0 + 8u < B) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 25. Coalesced LDG.128 Batched INT8 GEMM (per-head scales!) + HC Residual Combine
//     Grid: (512, 1, 1), Block: (128, 1, 1) — 1 warp = 1 row
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_bf16_gemm_hc_combine(
    float *__restrict__ res_hc,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    const float *__restrict__ inject,
    uint32_t K,
    uint32_t head_shift,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    uint32_t B = *batch_ptr;

    uint32_t n_vec = K >> 4;
    uint32_t n_heads = K >> head_shift;
    uint32_t vec_shift = head_shift - 4u;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    float wsc = i8_scales(W, 2048ULL, static_cast<uint64_t>(K))[row];

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            uint4 w = __ldg(w_vec + i);
            uint32_t h = i >> vec_shift;
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int d = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(bi) * n_vec + i), 0);
                    acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc + static_cast<uint64_t>(bi) * n_heads + h), acc[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                float s = warp_sum(acc[b]);
                if (lane == 0u) {
                    float v = s * wsc;
                    float *rh = res_hc + static_cast<uint64_t>(bi) * 8192u;
                    const float *inj = inject + static_cast<uint64_t>(bi) * 4u;
                    rh[0u * 2048u + row] += v * inj[0];
                    rh[1u * 2048u + row] += v * inj[1];
                    rh[2u * 2048u + row] += v * inj[2];
                    rh[3u * 2048u + row] += v * inj[3];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 26. Batched Layer 1 PLE (causal loop b = 0..B-1)
//     Grid: (4, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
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
    float *__restrict__ ple_gvn_save
) {
    __shared__ float s_buf[8];
    __shared__ float s_inv_k;
    __shared__ float s_inv_q;
    __shared__ float s_sig_g;
    __shared__ float s_inv_gv;

    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t base = stream * 2048u;
    uint32_t pos0 = *pos_ptr;
    uint32_t B = *batch_ptr;
    uint32_t verify_mode = *verify_mode_ptr;

    if (verify_mode != 0u) {
        for (uint32_t slot = 0u; slot < 9u; ++slot) {
            #pragma unroll
            for (uint32_t i = tid; i < 2048u; i += 256u) {
                uint32_t ch = base + i;
                conv_backup[slot * 8192u + ch] = conv_state[slot * 8192u + ch];
            }
        }
        __syncthreads();
    }

    for (uint32_t b = 0u; b < B; ++b) {
        float *rh_b = res_hc + static_cast<uint64_t>(b) * 8192u;
        const float *pk_b = ple_k_raw + static_cast<uint64_t>(b) * 8192u;
        const float *pv_b = ple_v + static_cast<uint64_t>(b) * 2048u;

        float sq_k = 0.0f;
        float sq_q = 0.0f;
        #pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            float kv = pk_b[base + i];
            float qv = rh_b[base + i];
            sq_k += kv * kv;
            sq_q += qv * qv;
        }
        sq_k = warp_sum(sq_k);
        if ((tid & 31u) == 0u) s_buf[tid >> 5] = sq_k;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_buf[w];
            s_inv_k = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
        }
        __syncthreads();

        sq_q = warp_sum(sq_q);
        if ((tid & 31u) == 0u) s_buf[tid >> 5] = sq_q;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_buf[w];
            s_inv_q = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
        }
        __syncthreads();

        float inv_k = s_inv_k;
        float inv_q = s_inv_q;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            float kn = pk_b[base + i] * inv_k * bf16_to_f32(norm_key[base + i]);
            float qn = rh_b[base + i] * inv_q * bf16_to_f32(norm_query[base + i]);
            dot += kn * qn;
        }
        dot = warp_sum(dot);
        if ((tid & 31u) == 0u) s_buf[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_buf[w];
            float g = tot * 0.02209708691207961f;
            float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            float g_nl = sgn * sqrtf(fmaxf(fabsf(g), 1e-6f));
            s_sig_g = sigmoid_f32(g_nl);
        }
        __syncthreads();

        float sig_g = s_sig_g;
        float sq_gv = 0.0f;
        #pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            float gv = sig_g * pv_b[i];
            sq_gv += gv * gv;
        }
        sq_gv = warp_sum(sq_gv);
        if ((tid & 31u) == 0u) s_buf[tid >> 5] = sq_gv;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_buf[w];
            s_inv_gv = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
        }
        __syncthreads();

        float inv_gv = s_inv_gv;
        uint32_t pos = pos0 + b;
        uint32_t slot0 = pos % 9u;
        uint32_t slot1 = (pos + 3u) % 9u;
        uint32_t slot2 = (pos + 6u) % 9u;

        #pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            uint32_t ch = base + i;
            float gv = sig_g * pv_b[i];
            float gvn = gv * inv_gv * bf16_to_f32(norm_conv[ch]);

            float w0 = bf16_to_f32(conv_w[ch * 4u + 0u]);
            float w1 = bf16_to_f32(conv_w[ch * 4u + 1u]);
            float w2 = bf16_to_f32(conv_w[ch * 4u + 2u]);
            float w3 = bf16_to_f32(conv_w[ch * 4u + 3u]);

            float s0 = conv_state[slot0 * 8192u + ch];
            float s1 = conv_state[slot1 * 8192u + ch];
            float s2 = conv_state[slot2 * 8192u + ch];
            float cv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * gvn;

            conv_state[slot0 * 8192u + ch] = gvn;
            if (verify_mode != 0u) {
                ple_gvn_save[static_cast<uint64_t>(b) * 8192u + ch] = gvn;
            }
            rh_b[ch] += gv + silu_f32(cv);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 27. Coalesced LDG.128 Batched INT8 (per-16 sc, qkv+z) + BF16 (a+b FIRST!) GDN In-Proj
//     Grid: (3088, 1, 1), Block: (128, 1, 1) — compact L0 I-cache footprint, 0 tail stall!
// ---------------------------------------------------------------------------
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
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t B = *batch_ptr;

    if (g_row < 64u) {
        // Rows 0..31 (a[32]) and 32..63 (b[32]) FIRST: exact BF16 dot8 (0 tail stall!)
        bool is_a = (g_row < 32u);
        uint32_t loc_row = is_a ? g_row : (g_row - 32u);
        const uint16_t *w_mat = is_a ? W_a : W_b;
        float *dst_base = is_a ? out_a : out_b;
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_mat + static_cast<uint64_t>(loc_row) * 2048u);
        const float4 *x_f4 = reinterpret_cast<const float4 *>(x);
        for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t i = lane; i < 256u; i += 32u) {
                uint4 w8 = __ldg(w_vec + i);
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    uint32_t bi = b0 + b;
                    if (bi < B) {
                        const float4 *xb = x_f4 + static_cast<uint64_t>(bi) * 512u;
                        acc[b] = dot8_bf16(w8, __ldg(xb + i * 2u), __ldg(xb + i * 2u + 1u), acc[b]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    float s = warp_sum(acc[b]);
                    if (lane == 0u) dst_base[static_cast<uint64_t>(bi) * 32u + loc_row] = s;
                }
            }
        }
        return;
    }

    uint32_t i_row = g_row - 64u;
    const int8_t *w_mat;
    const float *scales;
    float *dst_base;
    uint32_t dst_stride;
    uint32_t loc_row;
    if (i_row < 8192u) {
        loc_row = i_row;
        w_mat = W_qkv;
        scales = i8_scales(W_qkv, 8192ULL, 2048ULL);
        dst_base = out_qkv;
        dst_stride = 8192u;
    } else {
        loc_row = i_row - 8192u;
        w_mat = W_z;
        scales = i8_scales(W_z, 4096ULL, 2048ULL);
        dst_base = out_z;
        dst_stride = 4096u;
    }
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_mat + static_cast<uint64_t>(loc_row) * 2048u);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    float wsc = scales[loc_row];

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < 128u; i += 32u) {
            uint4 w = __ldg(w_vec + i);
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int d = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(bi) * 128u + i), 0);
                    acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc_p16 + static_cast<uint64_t>(bi) * 128u + i), acc[b]);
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

// ---------------------------------------------------------------------------
// 28. Batched GDN Causal Depthwise Conv1d + SiLU (keeps state & weights in regs!)
//     Grid: (32, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_gdn_conv_silu(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state,
    const uint32_t *__restrict__ batch_ptr,
    const uint32_t *__restrict__ verify_mode_ptr,
    float *__restrict__ save_conv_in,
    float *__restrict__ save_qkv
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 8192u) return;

    uint32_t B = *batch_ptr;
    uint32_t verify_mode = *verify_mode_ptr;
    float *st = conv_state + ch * 3u;
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];

    float w0 = bf16_to_f32(conv_w[ch * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[ch * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[ch * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[ch * 4u + 3u]);

    for (uint32_t b = 0u; b < B; ++b) {
        uint64_t idx = static_cast<uint64_t>(b) * 8192u + ch;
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
}

// ---------------------------------------------------------------------------
// 29. Batched Register-Resident GDN Delta Rule (16x less state VRAM traffic!)
//     Grid: (32, 1, 1), Block: (512, 1, 1) — loads S[h] ONCE, runs B steps in regs!
// ---------------------------------------------------------------------------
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
    float *__restrict__ save_ab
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

    uint32_t h = blockIdx.x;
    uint32_t kh = h >> 1;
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

    float a_log_h = a_log[h];
    float dt_bias_h = dt_bias[h];
    float nw_v = (g == 0u) ? bf16_to_f32(norm_w[v]) : 0.0f;

    for (uint32_t b = 0u; b < B; ++b) {
        const float *qkv_b = qkv + static_cast<uint64_t>(b) * 8192u;
        const float *z_b   = z   + static_cast<uint64_t>(b) * 4096u;
        const float *a_b   = a_in + static_cast<uint64_t>(b) * 32u;
        const float *b_b   = b_in + static_cast<uint64_t>(b) * 32u;
        int8_t *out_b      = out_i8 + static_cast<uint64_t>(b) * 4096u;

        if (g == 0u) {
            float qv = qkv_b[kh * 128u + v];
            float kv = qkv_b[2048u + kh * 128u + v];
            s_q[v] = qv;
            s_k[v] = kv;
            s_v[v] = qkv_b[4096u + h * 128u + v];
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
                    save_ab[static_cast<uint64_t>(b) * 64u + h] = a_val;
                    save_ab[static_cast<uint64_t>(b) * 64u + 32u + h] = b_val;
                }
                s_beta = 1.0f / (1.0f + __expf(-b_val));
                float dt_in = a_val + dt_bias_h;
                float sp = (dt_in > 20.0f) ? dt_in : log1pf(__expf(dt_in));
                s_decay = __expf(-__expf(a_log_h) * sp);
            }
        }
        __syncthreads();

        float inv_q = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-6f) * 0.08838834764831845f;
        float inv_k = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);

        float kv_p = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            kv_p = fmaf(s_reg[j], s_k[k_base + j], kv_p);
        }
        s_part[g * 128u + v] = kv_p * inv_k;
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;
        float kv_mem = (s_part[v] + s_part[128u + v] + s_part[256u + v] + s_part[384u + v]) * decay;
        float delta = (s_v[v] - kv_mem) * beta * inv_k;

        float o_p = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            float sn = fmaf(s_reg[j], decay, s_k[k_base + j] * delta);
            s_reg[j] = sn;
            o_p = fmaf(sn, s_q[k_base + j], o_p);
        }
        s_part2[g * 128u + v] = o_p * inv_q;
        __syncthreads();

        float ov = 0.0f;
        if (g == 0u) {
            ov = s_part2[v] + s_part2[128u + v] + s_part2[256u + v] + s_part2[384u + v];
            float sq_o = warp_sum(ov * ov);
            if ((v & 31u) == 0u) s_red_o[v >> 5] = sq_o;
        }
        __syncthreads();
        float val = 0.0f;
        if (g == 0u) {
            float inv_o = rsqrtf((s_red_o[0] + s_red_o[1] + s_red_o[2] + s_red_o[3]) * (1.0f / 128.0f) + 1e-6f);
            float z_val = z_b[h * 128u + v];
            val = ov * inv_o * nw_v * (1.0f / (1.0f + __expf(-z_val)));
            float am = warp_max(fabsf(val));
            if ((v & 31u) == 0u) s_red_o[v >> 5] = am;
        }
        __syncthreads();
        if (g == 0u) {
            float mx = fmaxf(fmaxf(s_red_o[0], s_red_o[1]), fmaxf(s_red_o[2], s_red_o[3]));
            float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
            out_b[h * 128u + v] = f32_to_i8(val, 1.0f / sc);
            if (v == 0u) out_sc[static_cast<uint64_t>(b) * 32u + h] = sc;
        }
    }

    if (verify_mode == 0u) {
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            S[(k_base + j) * 128u + v] = s_reg[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 30. Batched Row-wise INT8 Tensor Core QSA Q+K+V Projections (IMMA.16832!)
//     Grid: (2304, 1, 1), Block: (128, 1, 1) — 4 warps/blk, 1 warp = 1 row, 0 smem!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_qsa_qkv_proj(
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    const int8_t *__restrict__ W_q,
    const int8_t *__restrict__ W_k,
    const int8_t *__restrict__ W_v,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t B = *batch_ptr;

    const int8_t *w_mat;
    const float *scales;
    float *dst_base;
    uint32_t dst_stride;
    uint32_t loc_row;
    if (g_row < 8192u) {
        loc_row = g_row;
        w_mat = W_q;
        scales = i8_scales(W_q, 8192ULL, 2048ULL);
        dst_base = out_q;
        dst_stride = 8192u;
    } else if (g_row < 8704u) {
        loc_row = g_row - 8192u;
        w_mat = W_k;
        scales = i8_scales(W_k, 512ULL, 2048ULL);
        dst_base = out_k;
        dst_stride = 512u;
    } else {
        loc_row = g_row - 8704u;
        w_mat = W_v;
        scales = i8_scales(W_v, 512ULL, 2048ULL);
        dst_base = out_v;
        dst_stride = 512u;
    }

    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_mat + static_cast<uint64_t>(loc_row) * 2048u);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    float wsc = scales[loc_row];

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < 128u; i += 32u) {
            uint4 w = __ldg(w_vec + i);
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    int d = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(bi) * 128u + i), 0);
                    acc[b] = fmaf(static_cast<float>(d), __ldg(x_sc + static_cast<uint64_t>(bi) * 128u + i), acc[b]);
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

// ---------------------------------------------------------------------------
// 31. Batched QSA Q/K RMSNorm + Partial NeoX RoPE + KV Cache Append
//     Grid: (18, 16, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_qsa_qk_rope_cache(
    float *__restrict__ q_out,
    float *__restrict__ gate_out,
    uint8_t *__restrict__ k_cache,
    uint8_t *__restrict__ v_cache,
    const float *__restrict__ q_gate_raw,
    const float *__restrict__ k_raw,
    const float *__restrict__ v_raw,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t max_seq_len,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;

    __shared__ float s_x[256];
    __shared__ float s_red[8];
    __shared__ float s_inv;

    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = (*pos_ptr) + bi;

    if (b < 16u) {
        uint32_t h = b;
        const float *qgr = q_gate_raw + static_cast<uint64_t>(bi) * 8192u;
        float qv = qgr[h * 512u + d];
        float gv = qgr[h * 512u + 256u + d];
        gate_out[static_cast<uint64_t>(bi) * 4096u + h * 256u + d] = gv;

        float sq = warp_sum(qv * qv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();

        s_x[d] = qv * s_inv * bf16_to_f32(q_norm_w[d]);
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[static_cast<uint64_t>(bi) * 4096u + h * 256u + d] = res;
    } else {
        uint32_t kh = b - 16u;
        float kv = k_raw[static_cast<uint64_t>(bi) * 512u + kh * 256u + d];
        float vv = v_raw[static_cast<uint64_t>(bi) * 512u + kh * 256u + d];

        float sq = warp_sum(kv * kv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();

        s_x[d] = kv * s_inv * bf16_to_f32(k_norm_w[d]);
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t row_off = (static_cast<uint64_t>(kh) * max_seq_len + pos) * KV_NVFP4_ROW_BYTES;
        store_kv_nvfp4_row(k_cache + row_off, d, res);
        store_kv_nvfp4_row(v_cache + row_off, d, vv);
    }
}

// ---------------------------------------------------------------------------
// 32. Batched Causal QSA FlashDecoding (NVFP4 KV, GQA 16:2, head_dim=256) + Sigmoid Gate
//     Grid: (16, 16, 1), Block: (256, 1, 1) — 256 blocks saturate all 170 SMs!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_qsa_gqa_prefill(
    int8_t *__restrict__ attn_out_i8,
    float *__restrict__ attn_out_sc,
    const float *__restrict__ q,
    const float *__restrict__ gate,
    const uint8_t *__restrict__ k_cache,
    const uint8_t *__restrict__ v_cache,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t max_seq_len,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * 256];

    uint32_t h = blockIdx.x;
    uint32_t kh = h >> 3;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t seq_len = (*pos_ptr) + bi + 1u;

    const float4 *q4 = reinterpret_cast<const float4 *>(q + static_cast<uint64_t>(bi) * 4096u + h * 256u);
    float4 qa = q4[lane * 2u];
    float4 qb = q4[lane * 2u + 1u];
    const float sc = 0.0625f;
    __half2 qh0 = __floats2half2_rn(qa.x * sc, qa.y * sc);
    __half2 qh1 = __floats2half2_rn(qa.z * sc, qa.w * sc);
    __half2 qh2 = __floats2half2_rn(qb.x * sc, qb.y * sc);
    __half2 qh3 = __floats2half2_rn(qb.z * sc, qb.w * sc);

    const uint8_t *k_head = k_cache + static_cast<uint64_t>(kh) * max_seq_len * KV_NVFP4_ROW_BYTES;
    const uint8_t *v_head = v_cache + static_cast<uint64_t>(kh) * max_seq_len * KV_NVFP4_ROW_BYTES;
    const uint32_t blk_idx = lane >> 1;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (uint32_t t = warp_id; t < seq_len; t += 8u) {
        const uint8_t *k_row = k_head + static_cast<uint64_t>(t) * KV_NVFP4_ROW_BYTES;
        const uint8_t *v_row = v_head + static_cast<uint64_t>(t) * KV_NVFP4_ROW_BYTES;
        uint32_t k_pk = __ldg(reinterpret_cast<const uint32_t *>(k_row) + lane);
        uint32_t v_pk = __ldg(reinterpret_cast<const uint32_t *>(v_row) + lane);
        float k_sc = __half2float(__ldg(reinterpret_cast<const __half *>(k_row + 128u) + blk_idx));
        float v_sc = __half2float(__ldg(reinterpret_cast<const __half *>(v_row + 128u) + blk_idx));

        __half2 kacc = __hmul2(e2m1x2_to_h2(k_pk & 0xFFu), qh0);
        kacc = __hfma2(e2m1x2_to_h2((k_pk >> 8) & 0xFFu), qh1, kacc);
        kacc = __hfma2(e2m1x2_to_h2((k_pk >> 16) & 0xFFu), qh2, kacc);
        kacc = __hfma2(e2m1x2_to_h2((k_pk >> 24) & 0xFFu), qh3, kacc);
        float dot = (__low2float(kacc) + __high2float(kacc)) * k_sc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        float pv = p * v_sc;
        __half2 v01 = e2m1x2_to_h2(v_pk & 0xFFu);
        __half2 v23 = e2m1x2_to_h2((v_pk >> 8) & 0xFFu);
        __half2 v45 = e2m1x2_to_h2((v_pk >> 16) & 0xFFu);
        __half2 v67 = e2m1x2_to_h2((v_pk >> 24) & 0xFFu);
        o0 = fmaf(o0, alpha, pv * __low2float(v01));
        o1 = fmaf(o1, alpha, pv * __high2float(v01));
        o2 = fmaf(o2, alpha, pv * __low2float(v23));
        o3 = fmaf(o3, alpha, pv * __high2float(v23));
        o4 = fmaf(o4, alpha, pv * __low2float(v45));
        o5 = fmaf(o5, alpha, pv * __high2float(v45));
        o6 = fmaf(o6, alpha, pv * __low2float(v67));
        o7 = fmaf(o7, alpha, pv * __high2float(v67));
        l = l * alpha + p;
        m = m_new;
    }

    if (lane == 0u) {
        s_m[warp_id] = m;
        s_l[warp_id] = l;
    }
    uint32_t wbase = warp_id * 256u + lane * 8u;
    s_acc[wbase + 0u] = o0; s_acc[wbase + 1u] = o1;
    s_acc[wbase + 2u] = o2; s_acc[wbase + 3u] = o3;
    s_acc[wbase + 4u] = o4; s_acc[wbase + 5u] = o5;
    s_acc[wbase + 6u] = o6; s_acc[wbase + 7u] = o7;
    __syncthreads();

    float g_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float lw = s_l[w];
        if (lw > 0.0f) {
            float scw = expf(s_m[w] - g_m);
            g_l += lw * scw;
            g_acc += s_acc[w * 256u + tid] * scw;
        }
    }
    uint64_t off = static_cast<uint64_t>(bi) * 4096u + h * 256u + tid;
    float g = sigmoid_f32(gate[off]);
    float val = (g_acc / g_l) * g;
    float am = warp_max(fabsf(val));
    if (lane == 0u) s_m[warp_id] = am;
    __syncthreads();
    float mx = fmaxf(
        fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3])),
        fmaxf(fmaxf(s_m[4], s_m[5]), fmaxf(s_m[6], s_m[7]))
    );
    float qsc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    attn_out_i8[off] = f32_to_i8(val, 1.0f / qsc);
    if (tid == 0u) attn_out_sc[static_cast<uint64_t>(bi) * 16u + h] = qsc;
}

// ---------------------------------------------------------------------------
// 33. Parallel Batched MoE Router Softmax + Top-8 Selection (all B tokens in parallel!)
//     Grid: (16, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_moe_router_topk8(
    uint32_t *__restrict__ top_ids,
    float *__restrict__ top_weights,
    const float *__restrict__ logits,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.x;
    if (bi >= *batch_ptr) return;

    __shared__ float s_probs[256];
    __shared__ float s_red[8];
    __shared__ uint32_t s_red_idx[8];
    __shared__ uint32_t sel_id[8];
    __shared__ float sel_w[8];

    uint32_t tid = threadIdx.x;
    float val = logits[static_cast<uint64_t>(bi) * 256u + tid];

    float wm = warp_max(val);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = wm;
    __syncthreads();
    float mx = s_red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);

    float ex = __expf(val - mx);
    float ws = warp_sum(ex);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = ws;
    __syncthreads();
    float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
    s_probs[tid] = ex / tot;
    __syncthreads();

    for (int k = 0; k < 8; ++k) {
        float p = s_probs[tid];
        uint32_t idx = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_down_sync(0xFFFFFFFFu, p, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, idx, off);
            if (op > p || (op == p && oi < idx)) {
                p = op;
                idx = oi;
            }
        }
        if ((tid & 31u) == 0u) {
            s_red[tid >> 5] = p;
            s_red_idx[tid >> 5] = idx;
        }
        __syncthreads();
        if (tid == 0u) {
            float bp = -1.0f;
            uint32_t bi_id = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_red[w] > bp || (s_red[w] == bp && s_red_idx[w] < bi_id)) {
                    bp = s_red[w];
                    bi_id = s_red_idx[w];
                }
            }
            sel_id[k] = bi_id;
            sel_w[k] = bp;
            s_probs[bi_id] = -1.0f;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float wsum = sel_w[0] + sel_w[1] + sel_w[2] + sel_w[3] + sel_w[4] + sel_w[5] + sel_w[6] + sel_w[7];
        float inv_w = 1.0f / wsum;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            top_ids[static_cast<uint64_t>(bi) * 8u + k] = sel_id[k];
            top_weights[static_cast<uint64_t>(bi) * 8u + k] = sel_w[k] * inv_w;
        }
    }
}

// ---------------------------------------------------------------------------
// 34. Expert-Grouped Blackwell sm_120a Tensor Core (HMMA.16816.F32) NVFP4 MoE Gate + Up
//     Grid: (16, 32, 1), Block: (64, 1, 1) — 2 warps/blk (32 rows/blk), 0 smem, 8 tok/pass!
//     Coalesced LDG.128 (64 B = 8 NVFP4 blocks per load), 0 warp_sum reductions!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_moe_nvfp4_gate_up(
    __half *__restrict__ act_out_h16,
    const uint8_t *__restrict__ gate_base,
    const uint8_t *__restrict__ up_base,
    const __half *__restrict__ x_h16,
    const uint32_t *__restrict__ exp_ids,
    const uint32_t *__restrict__ exp_counts,
    const uint32_t *__restrict__ exp_pairs,
    const uint32_t *__restrict__ active_cnt
) {
    uint32_t n_active = *active_cnt;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group = lane >> 2; // 0..7
    uint32_t tid = lane & 3u;   // 0..3
    uint32_t row_base = blockIdx.x * 32u + warp_id * 16u;
    if (row_base >= 512u) return;

    uint32_t r0 = row_base + group;
    uint32_t r1 = row_base + group + 8u;
    const uint32_t *x_u32 = reinterpret_cast<const uint32_t *>(x_h16);

    for (uint32_t slot = blockIdx.y; slot < n_active; slot += gridDim.y) {
        uint64_t exp_id = static_cast<uint64_t>(exp_ids[slot]);
        uint32_t cnt = exp_counts[slot];
        const uint32_t *pairs = exp_pairs + slot * 16u;

        const uint4 *gw0 = reinterpret_cast<const uint4 *>(gate_base + exp_id * EXP_W_STRIDE + static_cast<uint64_t>(r0) * 1024u);
        const uint4 *gw1 = reinterpret_cast<const uint4 *>(gate_base + exp_id * EXP_W_STRIDE + static_cast<uint64_t>(r1) * 1024u);
        const uint2 *gs0 = reinterpret_cast<const uint2 *>(gate_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + static_cast<uint64_t>(r0) * 128u);
        const uint2 *gs1 = reinterpret_cast<const uint2 *>(gate_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + static_cast<uint64_t>(r1) * 128u);
        float gs2 = *reinterpret_cast<const float *>(gate_base + EXP_S2_OFF + exp_id * 4u) * 4.0f;

        const uint4 *uw0 = reinterpret_cast<const uint4 *>(up_base + exp_id * EXP_W_STRIDE + static_cast<uint64_t>(r0) * 1024u);
        const uint4 *uw1 = reinterpret_cast<const uint4 *>(up_base + exp_id * EXP_W_STRIDE + static_cast<uint64_t>(r1) * 1024u);
        const uint2 *us0 = reinterpret_cast<const uint2 *>(up_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + static_cast<uint64_t>(r0) * 128u);
        const uint2 *us1 = reinterpret_cast<const uint2 *>(up_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + static_cast<uint64_t>(r1) * 128u);
        float us2 = *reinterpret_cast<const float *>(up_base + EXP_S2_OFF + exp_id * 4u) * 4.0f;

        for (uint32_t base = 0u; base < cnt; base += 8u) {
            uint32_t sub = cnt - base;
            if (sub > 8u) sub = 8u;
            uint32_t b_tok = (group < sub) ? (pairs[base + group] >> 3) : 0u;
            const uint32_t *xb = x_u32 + static_cast<uint64_t>(b_tok) * 1024u;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            #pragma unroll 1
            for (uint32_t iter = 0u; iter < 16u; ++iter) {
                uint4 gp0 = __ldg(gw0 + iter * 4u + tid);
                uint4 gp1 = __ldg(gw1 + iter * 4u + tid);
                uint2 gsc0 = __ldg(gs0 + iter);
                uint2 gsc1 = __ldg(gs1 + iter);

                uint4 up0 = __ldg(uw0 + iter * 4u + tid);
                uint4 up1 = __ldg(uw1 + iter * 4u + tid);
                uint2 usc0 = __ldg(us0 + iter);
                uint2 usc1 = __ldg(us1 + iter);

                uint32_t blk0 = iter * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t blk = blk0 + j;
                    uint32_t src_lane = (group << 2) | (j >> 1);
                    uint32_t b0 = 0u, b1 = 0u;
                    if (group < sub) {
                        b0 = __ldg(xb + blk * 8u + tid);
                        b1 = __ldg(xb + blk * 8u + tid + 4u);
                    }

                    uint32_t glo0 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? gp0.z : gp0.x, src_lane);
                    uint32_t ghi0 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? gp0.w : gp0.y, src_lane);
                    uint32_t glo1 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? gp1.z : gp1.x, src_lane);
                    uint32_t ghi1 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? gp1.w : gp1.y, src_lane);
                    uint8_t sb0 = static_cast<uint8_t>(((j < 4u) ? (gsc0.x >> (j * 8u)) : (gsc0.y >> ((j - 4u) * 8u))) & 0xFFu);
                    uint8_t sb1 = static_cast<uint8_t>(((j < 4u) ? (gsc1.x >> (j * 8u)) : (gsc1.y >> ((j - 4u) * 8u))) & 0xFFu);
                    __half2 hs0 = fp8_e4m3_to_h2_splat(sb0);
                    __half2 hs1 = fp8_e4m3_to_h2_splat(sb1);
                    __half2 a0 = __hmul2(e2m1x2_to_h2((glo0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a1 = __hmul2(e2m1x2_to_h2((glo1 >> (tid * 8u)) & 0xFFu), hs1);
                    __half2 a2 = __hmul2(e2m1x2_to_h2((ghi0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a3 = __hmul2(e2m1x2_to_h2((ghi1 >> (tid * 8u)) & 0xFFu), hs1);
                    mma_m16n8k16_f16(
                        g0, g1, g2, g3,
                        *reinterpret_cast<const uint32_t *>(&a0),
                        *reinterpret_cast<const uint32_t *>(&a1),
                        *reinterpret_cast<const uint32_t *>(&a2),
                        *reinterpret_cast<const uint32_t *>(&a3),
                        b0, b1
                    );

                    uint32_t ulo0 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? up0.z : up0.x, src_lane);
                    uint32_t uhi0 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? up0.w : up0.y, src_lane);
                    uint32_t ulo1 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? up1.z : up1.x, src_lane);
                    uint32_t uhi1 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? up1.w : up1.y, src_lane);
                    uint8_t usb0 = static_cast<uint8_t>(((j < 4u) ? (usc0.x >> (j * 8u)) : (usc0.y >> ((j - 4u) * 8u))) & 0xFFu);
                    uint8_t usb1 = static_cast<uint8_t>(((j < 4u) ? (usc1.x >> (j * 8u)) : (usc1.y >> ((j - 4u) * 8u))) & 0xFFu);
                    hs0 = fp8_e4m3_to_h2_splat(usb0);
                    hs1 = fp8_e4m3_to_h2_splat(usb1);
                    a0 = __hmul2(e2m1x2_to_h2((ulo0 >> (tid * 8u)) & 0xFFu), hs0);
                    a1 = __hmul2(e2m1x2_to_h2((ulo1 >> (tid * 8u)) & 0xFFu), hs1);
                    a2 = __hmul2(e2m1x2_to_h2((uhi0 >> (tid * 8u)) & 0xFFu), hs0);
                    a3 = __hmul2(e2m1x2_to_h2((uhi1 >> (tid * 8u)) & 0xFFu), hs1);
                    mma_m16n8k16_f16(
                        u0, u1, u2, u3,
                        *reinterpret_cast<const uint32_t *>(&a0),
                        *reinterpret_cast<const uint32_t *>(&a1),
                        *reinterpret_cast<const uint32_t *>(&a2),
                        *reinterpret_cast<const uint32_t *>(&a3),
                        b0, b1
                    );
                }
            }

            uint32_t t0 = tid * 2u;
            uint32_t t1 = t0 + 1u;
            if (t0 < sub) {
                uint64_t p0 = static_cast<uint64_t>(pairs[base + t0]);
                float gv0 = g0 * gs2, uv0 = u0 * us2;
                float gv2 = g2 * gs2, uv2 = u2 * us2;
                act_out_h16[p0 * 512u + r0] = __float2half_rn((gv0 / (1.0f + __expf(-gv0))) * uv0 * 0.0625f);
                act_out_h16[p0 * 512u + r1] = __float2half_rn((gv2 / (1.0f + __expf(-gv2))) * uv2 * 0.0625f);
            }
            if (t1 < sub) {
                uint64_t p1 = static_cast<uint64_t>(pairs[base + t1]);
                float gv1 = g1 * gs2, uv1 = u1 * us2;
                float gv3 = g3 * gs2, uv3 = u3 * us2;
                act_out_h16[p1 * 512u + r0] = __float2half_rn((gv1 / (1.0f + __expf(-gv1))) * uv1 * 0.0625f);
                act_out_h16[p1 * 512u + r1] = __float2half_rn((gv3 / (1.0f + __expf(-gv3))) * uv3 * 0.0625f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 35. Expert-Grouped Blackwell sm_120a Tensor Core (HMMA.16816.F32) NVFP4 MoE Down
//     Grid: (32, 16, 1), Block: (128, 1, 1) — 4 warps/blk (64 rows/blk), 0 smem, 8 tok/pass!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_moe_nvfp4_down_hc(
    float *__restrict__ partial_out,
    const uint8_t *__restrict__ down_base,
    const __half *__restrict__ act_in_h16,
    const uint32_t *__restrict__ exp_ids,
    const uint32_t *__restrict__ exp_counts,
    const uint32_t *__restrict__ exp_pairs,
    const uint32_t *__restrict__ active_cnt
) {
    uint32_t n_active = *active_cnt;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t row_base = blockIdx.x * 64u + warp_id * 16u;
    if (row_base >= 2048u) return;

    uint32_t r0 = row_base + group;
    uint32_t r1 = row_base + group + 8u;
    const uint32_t *act_u32 = reinterpret_cast<const uint32_t *>(act_in_h16);

    for (uint32_t slot = blockIdx.y; slot < n_active; slot += gridDim.y) {
        uint64_t exp_id = static_cast<uint64_t>(exp_ids[slot]);
        uint32_t cnt = exp_counts[slot];
        const uint32_t *pairs = exp_pairs + slot * 16u;

        const uint4 *dw0 = reinterpret_cast<const uint4 *>(down_base + exp_id * EXP_W_STRIDE + static_cast<uint64_t>(r0) * 256u);
        const uint4 *dw1 = reinterpret_cast<const uint4 *>(down_base + exp_id * EXP_W_STRIDE + static_cast<uint64_t>(r1) * 256u);
        const uint2 *ds0 = reinterpret_cast<const uint2 *>(down_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + static_cast<uint64_t>(r0) * 32u);
        const uint2 *ds1 = reinterpret_cast<const uint2 *>(down_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + static_cast<uint64_t>(r1) * 32u);
        float ds2 = *reinterpret_cast<const float *>(down_base + EXP_S2_OFF + exp_id * 4u) * 16.0f;

        for (uint32_t base = 0u; base < cnt; base += 8u) {
            uint32_t sub = cnt - base;
            if (sub > 8u) sub = 8u;
            uint32_t p_tok = (group < sub) ? pairs[base + group] : 0u;
            const uint32_t *ab = act_u32 + static_cast<uint64_t>(p_tok) * 256u;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

            #pragma unroll 1
            for (uint32_t iter = 0u; iter < 4u; ++iter) {
                uint4 dp0 = __ldg(dw0 + iter * 4u + tid);
                uint4 dp1 = __ldg(dw1 + iter * 4u + tid);
                uint2 dsc0 = __ldg(ds0 + iter);
                uint2 dsc1 = __ldg(ds1 + iter);

                uint32_t blk0 = iter * 8u;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    uint32_t blk = blk0 + j;
                    uint32_t src_lane = (group << 2) | (j >> 1);
                    uint32_t b0 = 0u, b1 = 0u;
                    if (group < sub) {
                        b0 = __ldg(ab + blk * 8u + tid);
                        b1 = __ldg(ab + blk * 8u + tid + 4u);
                    }

                    uint32_t dlo0 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? dp0.z : dp0.x, src_lane);
                    uint32_t dhi0 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? dp0.w : dp0.y, src_lane);
                    uint32_t dlo1 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? dp1.z : dp1.x, src_lane);
                    uint32_t dhi1 = __shfl_sync(0xFFFFFFFFu, (j & 1u) ? dp1.w : dp1.y, src_lane);
                    uint8_t sb0 = static_cast<uint8_t>(((j < 4u) ? (dsc0.x >> (j * 8u)) : (dsc0.y >> ((j - 4u) * 8u))) & 0xFFu);
                    uint8_t sb1 = static_cast<uint8_t>(((j < 4u) ? (dsc1.x >> (j * 8u)) : (dsc1.y >> ((j - 4u) * 8u))) & 0xFFu);
                    __half2 hs0 = fp8_e4m3_to_h2_splat(sb0);
                    __half2 hs1 = fp8_e4m3_to_h2_splat(sb1);
                    __half2 a0 = __hmul2(e2m1x2_to_h2((dlo0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a1 = __hmul2(e2m1x2_to_h2((dlo1 >> (tid * 8u)) & 0xFFu), hs1);
                    __half2 a2 = __hmul2(e2m1x2_to_h2((dhi0 >> (tid * 8u)) & 0xFFu), hs0);
                    __half2 a3 = __hmul2(e2m1x2_to_h2((dhi1 >> (tid * 8u)) & 0xFFu), hs1);
                    mma_m16n8k16_f16(
                        d0, d1, d2, d3,
                        *reinterpret_cast<const uint32_t *>(&a0),
                        *reinterpret_cast<const uint32_t *>(&a1),
                        *reinterpret_cast<const uint32_t *>(&a2),
                        *reinterpret_cast<const uint32_t *>(&a3),
                        b0, b1
                    );
                }
            }

            uint32_t t0 = tid * 2u;
            uint32_t t1 = t0 + 1u;
            if (t0 < sub) {
                uint64_t p0 = static_cast<uint64_t>(pairs[base + t0]);
                partial_out[p0 * 2048u + r0] = d0 * ds2;
                partial_out[p0 * 2048u + r1] = d2 * ds2;
            }
            if (t1 < sub) {
                uint64_t p1 = static_cast<uint64_t>(pairs[base + t1]);
                partial_out[p1 * 2048u + r0] = d1 * ds2;
                partial_out[p1 * 2048u + r1] = d3 * ds2;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 36. Coalesced LDG.128 Batched INT8 Shared Expert Gate+Up (per-16 sc) + BF16 Scalar FIRST!
//     Grid: (513, 1, 1), Block: (32, 1, 1) — compact L0 I-cache, 0 tail-wave stall!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_shared_gate_up_silu(
    float *__restrict__ out_mid,
    float *__restrict__ out_scalar,
    const int8_t *__restrict__ W_gate,
    const int8_t *__restrict__ W_up,
    const uint16_t *__restrict__ W_sh_gate,
    const float *__restrict__ x,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc_p16,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t lane = threadIdx.x;
    uint32_t B = *batch_ptr;

    if (blockIdx.x == 0u) {
        const uint4 *ws = reinterpret_cast<const uint4 *>(W_sh_gate);
        for (uint32_t b = 0u; b < B; ++b) {
            const float4 *xb = reinterpret_cast<const float4 *>(x + static_cast<uint64_t>(b) * 2048u);
            float sa = 0.0f;
            #pragma unroll
            for (uint32_t i = lane; i < 256u; i += 32u) {
                sa = dot8_bf16(__ldg(ws + i), xb[i * 2u], xb[i * 2u + 1u], sa);
            }
            sa = warp_sum(sa);
            if (lane == 0u) out_scalar[b] = 1.0f / (1.0f + __expf(-sa));
        }
        return;
    }

    uint32_t row = blockIdx.x - 1u;
    const uint4 *wg_vec = reinterpret_cast<const uint4 *>(W_gate + static_cast<uint64_t>(row) * 2048u);
    const uint4 *wu_vec = reinterpret_cast<const uint4 *>(W_up   + static_cast<uint64_t>(row) * 2048u);
    const uint4 *x_vec  = reinterpret_cast<const uint4 *>(x_i8);
    float gsc = i8_scales(W_gate, 512ULL, 2048ULL)[row];
    float usc = i8_scales(W_up,   512ULL, 2048ULL)[row];

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        float ga[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float ua[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = lane; i < 128u; i += 32u) {
            uint4 wg = __ldg(wg_vec + i);
            uint4 wu = __ldg(wu_vec + i);
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                uint32_t bi = b0 + b;
                if (bi < B) {
                    uint4 xv = __ldg(x_vec + static_cast<uint64_t>(bi) * 128u + i);
                    float xsc = __ldg(x_sc_p16 + static_cast<uint64_t>(bi) * 128u + i);
                    ga[b] = fmaf(static_cast<float>(dot16_i8_dp4a(wg, xv, 0)), xsc, ga[b]);
                    ua[b] = fmaf(static_cast<float>(dot16_i8_dp4a(wu, xv, 0)), xsc, ua[b]);
                }
            }
        }
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint32_t bi = b0 + b;
            if (bi < B) {
                float sg = warp_sum(ga[b]) * gsc;
                float su = warp_sum(ua[b]) * usc;
                if (lane == 0u) {
                    out_mid[static_cast<uint64_t>(bi) * 512u + row] = (sg / (1.0f + __expf(-sg))) * su;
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

    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        int d = dot16_i8_dp4a(__ldg(w_vec + i), x_vec[i], 0);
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
// 38. Batched Row-wise INT8 Tensor Core GEMM (IMMA.16832!)
//     Grid: (M.div_ceil(32), 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_i8_gemm(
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
    __shared__ uint32_t s_x32[512];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tig = lane & 3u;
    uint32_t B = *batch_ptr;

    uint32_t row_base = blockIdx.x * 32u + warp_id * 8u;
    uint32_t row_n = row_base + group_id;
    const uint32_t *w32 = (row_n < M)
        ? reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(row_n) * K)
        : nullptr;

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;

    for (uint32_t kt = 0u; kt < K; kt += 128u) {
        load_tile_x16x128_i8(s_x32, x_i8, K, kt, B, tid);
        __syncthreads();

        const uint32_t *wt = (w32 != nullptr) ? (w32 + (kt >> 2)) : nullptr;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a0 = s_x32[group_id * 32u + ks * 8u + tig];
            uint32_t a1 = s_x32[(group_id + 8u) * 32u + ks * 8u + tig];
            uint32_t a2 = s_x32[group_id * 32u + ks * 8u + 4u + tig];
            uint32_t a3 = s_x32[(group_id + 8u) * 32u + ks * 8u + 4u + tig];
            uint32_t b0 = (wt != nullptr) ? __ldg(wt + ks * 8u + tig) : 0u;
            uint32_t b1 = (wt != nullptr) ? __ldg(wt + ks * 8u + 4u + tig) : 0u;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    if (row_base >= M) return;
    uint32_t m0 = group_id;
    uint32_t m1 = group_id + 8u;
    uint32_t n0 = row_base + tig * 2u;
    uint32_t n1 = n0 + 1u;
    const float *scales = i8_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    float sc0 = (n0 < M) ? scales[n0] * scale : 0.0f;
    float sc1 = (n1 < M) ? scales[n1] * scale : 0.0f;

    auto apply_act = [act_mode](float v) -> float {
        if (act_mode != 0u) {
            float sg = 1.0f / (1.0f + __expf(-v));
            v = (act_mode == 1u) ? (v * sg) : ((act_mode == 2u) ? (2.0f * sg) : sg);
        }
        return v;
    };

    if (m0 < B) {
        float xsc = x_sc[m0];
        if (n0 < M) out[static_cast<uint64_t>(m0) * M + n0] = apply_act(static_cast<float>(d0) * xsc * sc0);
        if (n1 < M) out[static_cast<uint64_t>(m0) * M + n1] = apply_act(static_cast<float>(d1) * xsc * sc1);
    }
    if (m1 < B) {
        float xsc = x_sc[m1];
        if (n0 < M) out[static_cast<uint64_t>(m1) * M + n0] = apply_act(static_cast<float>(d2) * xsc * sc0);
        if (n1 < M) out[static_cast<uint64_t>(m1) * M + n1] = apply_act(static_cast<float>(d3) * xsc * sc1);
    }
}

// ---------------------------------------------------------------------------
// 39. Fast single-token FP32 -> INT8 dynamic quantizer (~1.0 us, 1 block x 256)
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_quant_i8(
    int8_t *__restrict__ dst_i8,
    float *__restrict__ dst_sc,
    const float *__restrict__ src,
    uint32_t N
) {
    __shared__ float s_red[8];
    uint32_t tid = threadIdx.x;
    float am = 0.0f;
    for (uint32_t i = tid; i < N; i += 256u) {
        am = fmaxf(am, fabsf(src[i]));
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        dst_sc[0] = sc;
        s_red[0] = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_red[0];
    for (uint32_t i = tid; i < N; i += 256u) {
        dst_i8[i] = f32_to_i8(src[i], inv_sc);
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
    const float *__restrict__ cur,
    uint32_t slot,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= 2048u) return;
    df_taps[static_cast<uint64_t>(b) * 10240u + static_cast<uint64_t>(slot) * 2048u + c] =
        cur[static_cast<uint64_t>(b) * 2048u + c];
}

// ---------------------------------------------------------------------------
// 42. Commit accept_len tokens to ALL 30 GDN conv states in ONE kernel launch!
//     Grid: (32, 30, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_gdn_commit_conv_all(
    float *__restrict__ gdn_conv_base,
    const float *__restrict__ save_conv_in_base,
    const uint32_t *__restrict__ accept_len_ptr
) {
    uint32_t layer = blockIdx.y;
    uint32_t ch = blockIdx.x * 256u + threadIdx.x;
    if (ch >= 8192u) return;
    uint32_t n = *accept_len_ptr;
    if (n == 0u) return;

    float *st = gdn_conv_base + static_cast<uint64_t>(layer) * (8192ULL * 3ULL) + ch * 3u;
    const float *src = save_conv_in_base + static_cast<uint64_t>(layer) * (8ULL * 8192ULL);
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];
    for (uint32_t b = 0u; b < n; ++b) {
        s0 = s1;
        s1 = s2;
        s2 = src[static_cast<uint64_t>(b) * 8192u + ch];
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// ---------------------------------------------------------------------------
// 43. Commit accept_len tokens to ALL 30 GDN recurrent S states in ONE launch!
//     Grid: (32, 30, 1), Block: (512, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_gdn_commit_s_all(
    float *__restrict__ gdn_s_base,
    const float *__restrict__ save_qkv_base,
    const float *__restrict__ save_ab_base,
    const uint64_t *__restrict__ gdn_param_ptrs, // [30 * 2]: (a_log_va, dt_bias_va)
    const uint32_t *__restrict__ accept_len_ptr
) {
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_part[512];
    __shared__ float s_red_k[4];
    __shared__ float s_inv_k;
    __shared__ float s_decay;
    __shared__ float s_beta;

    uint32_t n = *accept_len_ptr;
    if (n == 0u) return;

    uint32_t h = blockIdx.x;
    uint32_t layer = blockIdx.y;
    uint32_t kh = h >> 1;
    uint32_t tid = threadIdx.x;
    uint32_t g = tid >> 7;
    uint32_t v = tid & 127u;
    uint32_t k_base = g * 32u;

    float *S = gdn_s_base
        + static_cast<uint64_t>(layer) * (32ULL * 16384ULL)
        + static_cast<uint64_t>(h) * 16384ULL;
    const float *qkv_layer = save_qkv_base + static_cast<uint64_t>(layer) * (8ULL * 8192ULL);
    const float *ab_layer  = save_ab_base  + static_cast<uint64_t>(layer) * (8ULL * 64ULL);
    const float *a_log     = reinterpret_cast<const float *>(gdn_param_ptrs[layer * 2u + 0u]);
    const float *dt_bias   = reinterpret_cast<const float *>(gdn_param_ptrs[layer * 2u + 1u]);

    float s_reg[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        s_reg[j] = S[(k_base + j) * 128u + v];
    }

    float a_log_h = a_log[h];
    float dt_bias_h = dt_bias[h];

    for (uint32_t b = 0u; b < n; ++b) {
        const float *qkv_b = qkv_layer + static_cast<uint64_t>(b) * 8192u;
        const float *ab_b  = ab_layer  + static_cast<uint64_t>(b) * 64u;
        if (g == 0u) {
            float kv = qkv_b[2048u + kh * 128u + v];
            s_k[v] = kv;
            s_v[v] = qkv_b[4096u + h * 128u + v];
            float sq_k = warp_sum(kv * kv);
            if ((v & 31u) == 0u) s_red_k[v >> 5] = sq_k;
            if (v == 0u) {
                float a_val = ab_b[h];
                float b_val = ab_b[32u + h];
                s_beta = sigmoid_f32(b_val);
                float dt_in = a_val + dt_bias_h;
                float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
                s_decay = expf(-expf(a_log_h) * sp);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            float tk = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
            s_inv_k = rsqrtf(tk + 1e-6f);
        }
        __syncthreads();
        if (g == 0u) s_k[v] *= s_inv_k;
        __syncthreads();

        float kv_p = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            kv_p = fmaf(s_reg[j], s_k[k_base + j], kv_p);
        }
        s_part[g * 128u + v] = kv_p;
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;
        float kv_mem = (s_part[v] + s_part[128u + v] + s_part[256u + v] + s_part[384u + v]) * decay;
        float delta = (s_v[v] - kv_mem) * beta;

        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            s_reg[j] = fmaf(s_reg[j], decay, s_k[k_base + j] * delta);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        S[(k_base + j) * 128u + v] = s_reg[j];
    }
}

// ---------------------------------------------------------------------------
// 44. Restore PLE conv_state from backup and replay accept_len writes
//     Grid: (4, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_ple_commit_conv(
    float *__restrict__ conv_state,
    const float *__restrict__ conv_backup,
    const float *__restrict__ ple_gvn_save,
    const uint32_t *__restrict__ pos_ptr,
    const uint32_t *__restrict__ accept_len_ptr
) {
    uint32_t base = blockIdx.x * 2048u;
    uint32_t tid = threadIdx.x;
    uint32_t pos0 = *pos_ptr;
    uint32_t n = *accept_len_ptr;

    for (uint32_t slot = 0u; slot < 9u; ++slot) {
        #pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            uint32_t ch = base + i;
            conv_state[slot * 8192u + ch] = conv_backup[slot * 8192u + ch];
        }
    }
    __syncthreads();
    for (uint32_t b = 0u; b < n; ++b) {
        uint32_t slot0 = (pos0 + b) % 9u;
        #pragma unroll
        for (uint32_t i = tid; i < 2048u; i += 256u) {
            uint32_t ch = base + i;
            conv_state[slot0 * 8192u + ch] = ple_gvn_save[static_cast<uint64_t>(b) * 8192u + ch];
        }
    }
}

// ---------------------------------------------------------------------------
// 45. DFlash2 Init Block: row 0 = anchor_bf16, rows 1..7 = mask_bf16 -> FP32
//     Grid: (8, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_init_block(
    float *__restrict__ x_out,
    const uint16_t *__restrict__ anchor_bf16,
    const uint16_t *__restrict__ mask_bf16
) {
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const uint16_t *src = (r == 0u) ? anchor_bf16 : mask_bf16;
    float *dst = x_out + static_cast<uint64_t>(r) * 2048u;
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

// ---------------------------------------------------------------------------
// 46. DFlash2 Standard Qwen3 RMSNorm (w * x / rms) + Fused Per-Row INT8 Quant
//     Reads `B` rows starting at `src + row_offset * 2048`.
//     Writes FP32 `y_f32` (if non-null) + INT8 `y_i8` + `y_sc`.
//     Grid: (16, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_rms_norm_quant(
    float *__restrict__ y_f32,
    int8_t *__restrict__ y_i8,
    float *__restrict__ y_sc,
    const float *__restrict__ src,
    const uint16_t *__restrict__ w_bf16,
    uint32_t row_offset,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t b = blockIdx.x;
    if (b >= *batch_ptr) return;
    __shared__ float s_red[8];
    __shared__ float s_inv;
    uint32_t tid = threadIdx.x;
    const float *x = src + static_cast<uint64_t>(row_offset + b) * 2048u;

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        float val = x[u * 256u + tid];
        v[u] = val;
        sq += val * val;
    }
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_inv = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float inv = s_inv;
    float am = 0.0f;
    float *yf = (y_f32 != nullptr) ? (y_f32 + static_cast<uint64_t>(b) * 2048u) : nullptr;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t c = u * 256u + tid;
        float yn = v[u] * inv * bf16_to_f32(w_bf16[c]);
        v[u] = yn;
        if (yf != nullptr) yf[c] = yn;
        am = fmaxf(am, fabsf(yn));
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        y_sc[b] = sc;
        s_inv = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_inv;
    int8_t *yi = y_i8 + static_cast<uint64_t>(b) * 2048u;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        yi[u * 256u + tid] = f32_to_i8(v[u], inv_sc);
    }
}

// ---------------------------------------------------------------------------
// 47. DFlash2 Pre-Sublayer Dynamic 2-Tap Group-16 Causal Conv + Fused INT8 Quant
//     Grid: (8, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_conv2_pre_quant(
    int8_t *__restrict__ y_i8,
    float *__restrict__ y_sc,
    const float *__restrict__ z,
    const float *__restrict__ dyn,       // [8, 512] F32 (4 * 128 groups)
    const uint16_t *__restrict__ base_k  // [4, 2048] BF16
) {
    __shared__ float s_red[8];
    __shared__ float s_inv_sc;
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const float *zr = z + static_cast<uint64_t>(t) * 2048u;
    const float *zp = (t > 0u) ? (zr - 2048u) : nullptr;
    const float *dr = dyn + static_cast<uint64_t>(t) * 512u;

    float v[8];
    float am = 0.0f;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t c = u * 256u + tid;
        uint32_t g = c >> 4;
        float acc = (bf16_to_f32(base_k[c]) + dr[g]) * zr[c];
        if (t > 0u) {
            acc = fmaf(bf16_to_f32(base_k[2048u + c]) + dr[128u + g], zp[c], acc);
        }
        v[u] = acc;
        am = fmaxf(am, fabsf(acc));
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        y_sc[t] = sc;
        s_inv_sc = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_inv_sc;
    int8_t *yi = y_i8 + static_cast<uint64_t>(t) * 2048u;
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        yi[u * 256u + tid] = f32_to_i8(v[u], inv_sc);
    }
}

// ---------------------------------------------------------------------------
// 48. DFlash2 Post-Sublayer Dynamic 2-Tap Group-16 Causal Conv + Residual Add
//     Grid: (8, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_conv2_post_add(
    float *__restrict__ x,
    const float *__restrict__ z,
    const float *__restrict__ dyn,       // [8, 512] F32 (uses offsets 256, 384)
    const uint16_t *__restrict__ base_k  // [4, 2048] BF16 (uses offsets 4096, 6144)
) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    float *xr = x + static_cast<uint64_t>(t) * 2048u;
    const float *zr = z + static_cast<uint64_t>(t) * 2048u;
    const float *zp = (t > 0u) ? (zr - 2048u) : nullptr;
    const float *dr = dyn + static_cast<uint64_t>(t) * 512u + 256u;
    const uint16_t *bk = base_k + 4096u;

    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t c = u * 256u + tid;
        uint32_t g = c >> 4;
        float acc = (bf16_to_f32(bk[c]) + dr[g]) * zr[c];
        if (t > 0u) {
            acc = fmaf(bf16_to_f32(bk[2048u + c]) + dr[128u + g], zp[c], acc);
        }
        xr[c] += acc;
    }
}

// ---------------------------------------------------------------------------
// 49. DFlash2 Q/K Qwen3 RMSNorm + Full-128 NeoX RoPE (theta=1e7) + Ring Commit
//     has_q == 0 (context commit): Grid (2, 16, 1), Block (128, 1, 1)
//     has_q == 1 (draft block):    Grid (18, 8, 1), Block (128, 1, 1)
// ---------------------------------------------------------------------------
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
    uint32_t has_q
) {
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;

    __shared__ float s_x[128];
    __shared__ float s_red[4];
    __shared__ float s_inv;

    uint32_t h = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = *pos_ptr + b;

    bool is_q = (has_q != 0u) && (h < 16u);
    float val;
    const uint16_t *nw;
    if (is_q) {
        val = q_in[static_cast<uint64_t>(b) * 2048u + h * 128u + d];
        nw = q_norm_w;
    } else {
        uint32_t kh = (has_q != 0u) ? (h - 16u) : h;
        val = k_in[static_cast<uint64_t>(b) * 256u + kh * 128u + d];
        nw = k_norm_w;
    }

    float sq = warp_sum(val * val);
    if ((d & 31u) == 0u) s_red[d >> 5] = sq;
    __syncthreads();
    if (d == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_inv = rsqrtf(tot * (1.0f / 128.0f) + 1e-6f);
    }
    __syncthreads();

    s_x[d] = val * s_inv * bf16_to_f32(nw[d]);
    __syncthreads();

    uint32_t pair = d & 63u;
    float inv_freq = powf(10000000.0f, -static_cast<float>(pair * 2u) * (1.0f / 128.0f));
    float ang = static_cast<float>(pos) * inv_freq;
    float cs = cosf(ang);
    float sn = sinf(ang);
    float x0 = s_x[pair];
    float x1 = s_x[pair + 64u];
    float rot = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);

    if (is_q) {
        q_out[static_cast<uint64_t>(b) * 2048u + h * 128u + d] = rot;
    } else {
        uint32_t kh = (has_q != 0u) ? (h - 16u) : h;
        uint32_t slot = pos % 2112u;
        uint64_t ring_idx = (static_cast<uint64_t>(slot) * 2u + kh) * 128u + d;
        k_ring[ring_idx] = f32_to_bf16(rot);
        v_ring[ring_idx] = f32_to_bf16(v_in[static_cast<uint64_t>(b) * 256u + kh * 128u + d]);
    }
}

// ---------------------------------------------------------------------------
// 50. DFlash2 Causal Sliding-Window (2048) GQA (16 Q, 2 KV, d=128)
//     Grid: (16, 8, 1), Block: (128, 1, 1) — 4 warps split time, warp-reduce!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_window_gqa(
    float *__restrict__ attn_out,
    const float *__restrict__ q,
    const uint16_t *__restrict__ k_ring,
    const uint16_t *__restrict__ v_ring,
    const uint32_t *__restrict__ pos_ptr
) {
    __shared__ float s_q[128];
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][128];

    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t kh = h >> 3; // 16 Q heads / 2 KV heads = 8
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t q_pos = *pos_ptr + t;
    uint32_t lo_pos = (q_pos >= 2047u) ? (q_pos - 2047u) : 0u;

    s_q[tid] = q[static_cast<uint64_t>(t) * 2048u + h * 128u + tid];
    __syncthreads();

    float q0 = s_q[lane * 4u + 0u];
    float q1 = s_q[lane * 4u + 1u];
    float q2 = s_q[lane * 4u + 2u];
    float q3 = s_q[lane * 4u + 3u];

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint32_t p = lo_pos + warp_id; p <= q_pos; p += 4u) {
        uint32_t slot = p % 2112u;
        uint64_t kv_base = (static_cast<uint64_t>(slot) * 2u + kh) * 128u + lane * 4u;
        const uint2 *kp = reinterpret_cast<const uint2 *>(k_ring + kv_base);
        uint2 k4 = __ldg(kp);
        float k0 = bf16_to_f32(static_cast<uint16_t>(k4.x & 0xFFFFu));
        float k1 = bf16_to_f32(static_cast<uint16_t>(k4.x >> 16));
        float k2 = bf16_to_f32(static_cast<uint16_t>(k4.y & 0xFFFFu));
        float k3 = bf16_to_f32(static_cast<uint16_t>(k4.y >> 16));

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        dot = warp_sum(dot);
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * 0.08838834764831845f; // 1/sqrt(128)

        float m_new = fmaxf(m_w, score);
        float alpha = expf(m_w - m_new);
        float w = expf(score - m_new);
        l_w = l_w * alpha + w;

        const uint2 *vp = reinterpret_cast<const uint2 *>(v_ring + kv_base);
        uint2 v4 = __ldg(vp);
        o0 = fmaf(w, bf16_to_f32(static_cast<uint16_t>(v4.x & 0xFFFFu)), o0 * alpha);
        o1 = fmaf(w, bf16_to_f32(static_cast<uint16_t>(v4.x >> 16)),     o1 * alpha);
        o2 = fmaf(w, bf16_to_f32(static_cast<uint16_t>(v4.y & 0xFFFFu)), o2 * alpha);
        o3 = fmaf(w, bf16_to_f32(static_cast<uint16_t>(v4.y >> 16)),     o3 * alpha);
        m_w = m_new;
    }

    if (lane == 0u) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_acc[warp_id][lane * 4u + 0u] = o0;
    s_acc[warp_id][lane * 4u + 1u] = o1;
    s_acc[warp_id][lane * 4u + 2u] = o2;
    s_acc[warp_id][lane * 4u + 3u] = o3;
    __syncthreads();

    float g_m = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            float sc = expf(s_m[w] - g_m);
            g_l += s_l[w] * sc;
            g_o += s_acc[w][tid] * sc;
        }
    }
    attn_out[static_cast<uint64_t>(t) * 2048u + h * 128u + tid] = g_o / fmaxf(g_l, 1e-12f);
}

// ---------------------------------------------------------------------------
// 51. DFlash2 SwiGLU (6144 dims) + Fused Per-Row INT8 Quant
//     Grid: (8, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_swiglu_quant(
    int8_t *__restrict__ h_i8,
    float *__restrict__ h_sc,
    const float *__restrict__ gate,
    const float *__restrict__ up
) {
    __shared__ float s_red[8];
    __shared__ float s_inv_sc;
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const float *gr = gate + static_cast<uint64_t>(t) * 6144u;
    const float *ur = up   + static_cast<uint64_t>(t) * 6144u;

    float am = 0.0f;
    for (uint32_t i = tid; i < 6144u; i += 256u) {
        float g = gr[i];
        float val = (g / (1.0f + __expf(-g))) * ur[i];
        am = fmaxf(am, fabsf(val));
    }
    am = warp_max(am);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_red[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        h_sc[t] = sc;
        s_inv_sc = 1.0f / sc;
    }
    __syncthreads();
    float inv_sc = s_inv_sc;
    int8_t *hi = h_i8 + static_cast<uint64_t>(t) * 6144u;
    for (uint32_t i = tid; i < 6144u; i += 256u) {
        float g = gr[i];
        float val = (g / (1.0f + __expf(-g))) * ur[i];
        hi[i] = f32_to_i8(val, inv_sc);
    }
}

// ---------------------------------------------------------------------------
// 52. Exact Top-16 Stage 1 (64 chunks x 3880 cols = 248320 vocab per row)
//     Grid: (64, 8, 1), Block: (256, 1, 1) — 15.5 KiB smem, 16 argmax passes!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_top16_stage1(
    float *__restrict__ part_vals,     // [8, 64, 16]
    uint32_t *__restrict__ part_ids,   // [8, 64, 16]
    const float *__restrict__ logits,  // [B, 248320]
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;

    __shared__ float s_v[3880];
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];
    __shared__ uint32_t s_picked;

    uint32_t chunk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t col0 = chunk * 3880u;
    const float *row = logits + static_cast<uint64_t>(b) * 248320u + col0;

    float my_bv = -1e38f;
    uint32_t my_bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < 3880u; i += 256u) {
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
            part_ids[out_base + k] = col0 + gi;
            if (gi < 3880u) s_v[gi] = -1e38f;
            s_picked = gi;
        }
        __syncthreads();
        uint32_t picked = s_picked;
        if (picked < 3880u && (picked & 255u) == tid) {
            float nbv = -1e38f;
            uint32_t nbi = 0xFFFFFFFFu;
            for (uint32_t i = tid; i < 3880u; i += 256u) {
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
// 54. DFlash2 Rank-256 Bilinear Candidate Selector (7 sequential draft steps)
//     Grid: (1, 1, 1), Block: (512, 1, 1) — 16 warps (1 warp per candidate!)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_df_select_path(
    uint32_t *__restrict__ draft_ids,     // [7] U32
    const uint32_t *__restrict__ anchor_id_ptr,
    const float *__restrict__ cand_vals,  // [7, 16] F32
    const uint32_t *__restrict__ cand_ids,// [7, 16] U32
    const float *__restrict__ sel_g,      // [7, 256] F32
    const uint16_t *__restrict__ pred_cb, // [248320, 256] BF16
    const uint16_t *__restrict__ succ_cb  // [248320, 256] BF16
) {
    __shared__ float s_pg[256];
    __shared__ float s_sc[16];
    __shared__ uint32_t s_prev;

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    if (tid == 0u) s_prev = *anchor_id_ptr;
    __syncthreads();

    for (uint32_t d = 0u; d < 7u; ++d) {
        uint32_t prev = s_prev;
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
        float dot = dot8_bf16(s8, p0, p1, 0.0f);
        dot = warp_sum(dot);
        if (lane == 0u) {
            s_sc[warp_id] = cand_vals[d * 16u + warp_id] + dot;
        }
        __syncthreads();

        if (tid == 0u) {
            float bv = s_sc[0];
            uint32_t bi = cand_ids[d * 16u + 0u];
            #pragma unroll
            for (uint32_t c = 1u; c < 16u; ++c) {
                float sc = s_sc[c];
                uint32_t id = cand_ids[d * 16u + c];
                if (sc > bv || (sc == bv && id < bi)) {
                    bv = sc;
                    bi = id;
                }
            }
            draft_ids[d] = bi;
            s_prev = bi;
        }
        __syncthreads();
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
    float wsc = i8_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K))[row] * scale;

    auto apply_act = [act_mode](float v) -> float {
        if (act_mode != 0u) {
            float sg = 1.0f / (1.0f + __expf(-v));
            v = (act_mode == 1u) ? (v * sg) : ((act_mode == 2u) ? (2.0f * sg) : sg);
        }
        return v;
    };

    for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
        int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t i = lane; i < n_vec; i += 32u) {
            uint4 w = __ldg(w_vec + i);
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

    int acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        uint4 w = __ldg(w_vec + i);
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (b < B) {
                acc[b] = dot16_i8_dp4a(w, __ldg(x_vec + static_cast<uint64_t>(b) * n_vec + i), acc[b]);
            }
        }
    }
    #pragma unroll
    for (uint32_t b = 0u; b < 8u; ++b) {
        if (b < B) {
            int s = warp_sum_i32(acc[b]);
            if (lane == 0u) out[static_cast<uint64_t>(b) * M + row] = static_cast<float>(s) * x_sc[b] * wsc;
        }
    }
}

// ---------------------------------------------------------------------------
// 57-58. Fast 1-pass Batched Greedy / Exact Gumbel-Max Sampler (verify_head!)
//        Stage 1: Grid (64, 8, 1), Block (256, 1, 1) -> 0 large smem, ~12 us!
//        When inv_temp > 0: exact bit-for-bit Gumbel-max target sampling (lossless DFlash2!)
//        Stage 2: Grid (8, 1, 1),  Block (64, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_argmax_s1(
    float *__restrict__ part_vals,    // [8, 64]
    uint32_t *__restrict__ part_ids,  // [8, 64]
    const float *__restrict__ logits, // [B, 248320]
    const uint32_t *__restrict__ batch_ptr,
    const float *__restrict__ inv_temp_ptr,
    const uint64_t *__restrict__ seed_ptr,
    const uint32_t *__restrict__ pos_ptr
) {
    uint32_t b = blockIdx.y;
    if (b >= *batch_ptr) return;
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];

    uint32_t chunk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t col0 = chunk * 3880u;
    const float *row = logits + static_cast<uint64_t>(b) * 248320u + col0;
    float inv_temp = *inv_temp_ptr;
    uint64_t step_seed = (*seed_ptr) + static_cast<uint64_t>((*pos_ptr) + b) * 0x9E3779B97F4A7C15ULL;

    float bv = -1e38f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < 3880u; i += 256u) {
        float v = __ldg(row + i);
        if (inv_temp > 0.0f) {
            v = v * inv_temp + gumbel_noise(step_seed, col0 + i);
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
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
        part_vals[b * 64u + chunk] = gm;
        part_ids[b * 64u + chunk] = col0 + gi;
    }
}

extern "C" __global__ void k_b_argmax_s2(
    uint32_t *__restrict__ out_argmax, // [8]
    const float *__restrict__ part_vals,
    const uint32_t *__restrict__ part_ids,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t b = blockIdx.x;
    if (b >= *batch_ptr) return;
    __shared__ float s_bv[2];
    __shared__ uint32_t s_bi[2];

    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    float bv = part_vals[b * 64u + tid];
    uint32_t bi = part_ids[b * 64u + tid];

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
        out_argmax[b] = (s_bv[1] > s_bv[0] || (s_bv[1] == s_bv[0] && s_bi[1] < s_bi[0])) ? s_bi[1] : s_bi[0];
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
    const uint32_t *__restrict__ batch_ptr
) {
    __shared__ uint32_t s_top[128];
    __shared__ uint32_t s_cnt;
    uint32_t tid = threadIdx.x;
    uint32_t B = *batch_ptr;
    uint32_t total_pairs = B * 8u;

    if (tid < total_pairs) s_top[tid] = top_ids[tid];
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    uint32_t cnt = 0u;
    for (uint32_t p = 0u; p < total_pairs; ++p) {
        if (s_top[p] == tid) ++cnt;
    }
    if (cnt > 0u) {
        uint32_t slot = atomicAdd(&s_cnt, 1u);
        exp_ids[slot] = tid;
        exp_counts[slot] = cnt;
        uint32_t j = 0u;
        for (uint32_t p = 0u; p < total_pairs; ++p) {
            if (s_top[p] == tid) {
                exp_pairs[slot * 16u + j] = p;
                ++j;
            }
        }
    }

    uint32_t n_f4 = (B * 2048u) >> 2;
    const float4 *src4 = reinterpret_cast<const float4 *>(x_f32);
    uint2 *dst2 = reinterpret_cast<uint2 *>(x_h16);
    for (uint32_t i = tid; i < n_f4; i += 256u) {
        float4 v = src4[i];
        __half2 h0 = __floats2half2_rn(v.x * 0.25f, v.y * 0.25f);
        __half2 h1 = __floats2half2_rn(v.z * 0.25f, v.w * 0.25f);
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t *>(&h0);
        pk.y = *reinterpret_cast<const uint32_t *>(&h1);
        dst2[i] = pk;
    }

    __syncthreads();
    if (tid == 0u) *active_cnt = s_cnt;
}

// ---------------------------------------------------------------------------
// 60. Deterministic Batched MoE Weighted Sum (k=0..7) + Shared Add + HC Combine
//     Grid: (8, 16, 1), Block: (256, 1, 1) — 0 atomics, exact k=0..7 order!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_moe_reduce_hc(
    float *__restrict__ res_hc,
    const float *__restrict__ partial_in,
    const float *__restrict__ top_weights,
    const float *__restrict__ sh_out,
    const float *__restrict__ sh_scalar,
    const float *__restrict__ inject,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t row = blockIdx.x * 256u + threadIdx.x;
    if (row >= 2048u) return;

    const float *ws = top_weights + static_cast<uint64_t>(bi) * 8u;
    uint64_t p_base = static_cast<uint64_t>(bi) * 8u;
    float total = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        total = fmaf(ws[k], partial_in[(p_base + k) * 2048u + row], total);
    }

    float b = total + sh_out[static_cast<uint64_t>(bi) * 2048u + row] * sh_scalar[bi];
    float *rh = res_hc + static_cast<uint64_t>(bi) * 8192u;
    const float *inj = inject + static_cast<uint64_t>(bi) * 4u;
    rh[0u * 2048u + row] += b * inj[0];
    rh[1u * 2048u + row] += b * inj[1];
    rh[2u * 2048u + row] += b * inj[2];
    rh[3u * 2048u + row] += b * inj[3];
}

// ---------------------------------------------------------------------------
// 61. Looped-Qwen4 Residual HC Copy (anchor / s_prev save)
//     Grid: (8, max_B, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_loop_copy_hc(
    float *__restrict__ dst,
    const float *__restrict__ src,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= 2048u) return;
    const float4 *s4 = reinterpret_cast<const float4 *>(src + static_cast<uint64_t>(bi) * 8192u);
    float4 *d4 = reinterpret_cast<float4 *>(dst + static_cast<uint64_t>(bi) * 8192u);
    d4[idx] = s4[idx];
}

// ---------------------------------------------------------------------------
// 62. Looped-Qwen4 Workspace Entry Prep (per-stream RMSNorm + rms_match(ns, anchor))
//     Grid: (4, max_B, 1), Block: (256, 1, 1) — 1 block = 1 stream h in [0..3], 8 elems/thread
//     Writes:
//       cat_out[bi, 0..8192)    = ns (rms_norm_1p(s_prev, norm_s_1p))
//       cat_out[bi, 8192..16384)= na (rms_norm_1p(anchor, norm_a_1p))
//       s_hat_out[bi, h, :]     = rms_match(ns[h], anchor[h])
//       anchor_rms_out[bi, h]   = sqrt(mean(anchor[h]^2) + 1e-6)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_loop_entry_prep(
    float *__restrict__ cat_out,
    float *__restrict__ s_hat_out,
    float *__restrict__ anchor_rms_out,
    const float *__restrict__ anchor,
    const float *__restrict__ s_prev,
    const float *__restrict__ norm_a_1p,
    const float *__restrict__ norm_s_1p,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;

    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    __shared__ float s_a_rms;
    __shared__ float s_inv_s;
    __shared__ float s_shat_sc;

    uint64_t hc_off = static_cast<uint64_t>(bi) * 8192u + static_cast<uint64_t>(h) * 2048u;
    uint64_t w_off = static_cast<uint64_t>(h) * 2048u;
    const float *a_ptr = anchor + hc_off;
    const float *s_ptr = s_prev + hc_off;

    float a_reg[8];
    float s_reg[8];
    float sq_a = 0.0f;
    float sq_s = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t d = tid + k * 256u;
        float av = a_ptr[d];
        float sv = s_ptr[d];
        a_reg[k] = av;
        s_reg[k] = sv;
        sq_a = fmaf(av, av, sq_a);
        sq_s = fmaf(sv, sv, sq_s);
    }

    sq_a = warp_sum(sq_a);
    sq_s = warp_sum(sq_s);
    if (lane == 0u) {
        s_red0[warp_id] = sq_a;
        s_red1[warp_id] = sq_s;
    }
    __syncthreads();
    if (tid == 0u) {
        float ta = 0.0f;
        float ts = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ta += s_red0[w];
            ts += s_red1[w];
        }
        float a_rms = sqrtf(ta * (1.0f / 2048.0f) + 1e-6f);
        s_a_rms = a_rms;
        s_inv_s = rsqrtf(ts * (1.0f / 2048.0f) + 1e-6f);
        anchor_rms_out[static_cast<uint64_t>(bi) * 4u + h] = a_rms;
    }
    __syncthreads();

    float a_rms = s_a_rms;
    float inv_a = 1.0f / a_rms;
    float inv_s = s_inv_s;
    float *cat_ns = cat_out + static_cast<uint64_t>(bi) * 16384u + static_cast<uint64_t>(h) * 2048u;
    float *cat_na = cat_ns + 8192u;
    const float *wa = norm_a_1p + w_off;
    const float *ws = norm_s_1p + w_off;

    float ns_reg[8];
    float sq_ns = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t d = tid + k * 256u;
        float nsv = s_reg[k] * inv_s * ws[d];
        float nav = a_reg[k] * inv_a * wa[d];
        ns_reg[k] = nsv;
        cat_ns[d] = nsv;
        cat_na[d] = nav;
        sq_ns = fmaf(nsv, nsv, sq_ns);
    }

    sq_ns = warp_sum(sq_ns);
    if (lane == 0u) s_red0[warp_id] = sq_ns;
    __syncthreads();
    if (tid == 0u) {
        float tns = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tns += s_red0[w];
        s_shat_sc = a_rms * rsqrtf(tns * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float shat_sc = s_shat_sc;
    float *sh_out = s_hat_out + hc_off;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t d = tid + k * 256u;
        sh_out[d] = ns_reg[k] * shat_sc;
    }
}

// ---------------------------------------------------------------------------
// 63. Looped-Qwen4 Workspace Entry Finish (delta rms_match + gated residual blend)
//     Grid: (4, max_B, 1), Block: (256, 1, 1)
//     res_hc = anchor + gs_tanh * (s_hat - anchor) + gm_tanh * rms_match(delta, anchor)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_loop_entry_finish(
    float *__restrict__ res_hc,
    const float *__restrict__ anchor,
    const float *__restrict__ s_hat,
    const float *__restrict__ delta,
    const float *__restrict__ anchor_rms,
    const float *__restrict__ gs_tanh,
    const float *__restrict__ gm_tanh,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;

    __shared__ float s_red[8];
    __shared__ float s_dsc;

    uint64_t hc_off = static_cast<uint64_t>(bi) * 8192u + static_cast<uint64_t>(h) * 2048u;
    uint64_t w_off = static_cast<uint64_t>(h) * 2048u;
    const float *d_ptr = delta + hc_off;

    float d_reg[8];
    float sq_d = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t d = tid + k * 256u;
        float dv = d_ptr[d];
        d_reg[k] = dv;
        sq_d = fmaf(dv, dv, sq_d);
    }

    sq_d = warp_sum(sq_d);
    if (lane == 0u) s_red[warp_id] = sq_d;
    __syncthreads();
    if (tid == 0u) {
        float td = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) td += s_red[w];
        float a_rms = anchor_rms[static_cast<uint64_t>(bi) * 4u + h];
        s_dsc = a_rms * rsqrtf(td * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float dsc = s_dsc;
    const float *a_ptr = anchor + hc_off;
    const float *sh_ptr = s_hat + hc_off;
    const float *gs_ptr = gs_tanh + w_off;
    const float *gm_ptr = gm_tanh + w_off;
    float *out_ptr = res_hc + hc_off;

    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t d = tid + k * 256u;
        float a = a_ptr[d];
        float sh = sh_ptr[d];
        float v = fmaf(gs_ptr[d], sh - a, a);
        out_ptr[d] = fmaf(gm_ptr[d], d_reg[k] * dsc, v);
    }
}

// ---------------------------------------------------------------------------
// 64. Looped-Qwen4 Cross-Pass Mixer Prep (per-stream RMSNorm of s_prev)
//     Grid: (4, max_B, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_loop_mixer_prep(
    float *__restrict__ u_out,
    const float *__restrict__ s_prev,
    const float *__restrict__ mix_norm_1p,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;

    __shared__ float s_red[8];
    __shared__ float s_inv;

    uint64_t hc_off = static_cast<uint64_t>(bi) * 8192u + static_cast<uint64_t>(h) * 2048u;
    uint64_t w_off = static_cast<uint64_t>(h) * 2048u;
    const float *s_ptr = s_prev + hc_off;

    float s_reg[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t d = tid + k * 256u;
        float sv = s_ptr[d];
        s_reg[k] = sv;
        sq = fmaf(sv, sv, sq);
    }

    sq = warp_sum(sq);
    if (lane == 0u) s_red[warp_id] = sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_inv = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float inv = s_inv;
    const float *w_ptr = mix_norm_1p + w_off;
    float *out_ptr = u_out + hc_off;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t d = tid + k * 256u;
        out_ptr[d] = s_reg[k] * inv * w_ptr[d];
    }
}

// ---------------------------------------------------------------------------
// 65. Looped-Qwen4 Cross-Pass Mixer Finish (delta rms_match to res_hc + gated update)
//     Grid: (4, max_B, 1), Block: (256, 1, 1)
//     res_hc = one_plus_dkappa_tanh * res_hc + gamma_tanh * rms_match(delta, res_hc)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_loop_mixer_finish(
    float *__restrict__ res_hc,
    const float *__restrict__ delta,
    const float *__restrict__ gamma_tanh,
    const float *__restrict__ one_plus_dkappa_tanh,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;

    __shared__ float s_red0[8];
    __shared__ float s_red1[8];
    __shared__ float s_dsc;

    uint64_t hc_off = static_cast<uint64_t>(bi) * 8192u + static_cast<uint64_t>(h) * 2048u;
    uint64_t w_off = static_cast<uint64_t>(h) * 2048u;
    float *x_ptr = res_hc + hc_off;
    const float *d_ptr = delta + hc_off;

    float x_reg[8];
    float d_reg[8];
    float sq_x = 0.0f;
    float sq_d = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t d = tid + k * 256u;
        float xv = x_ptr[d];
        float dv = d_ptr[d];
        x_reg[k] = xv;
        d_reg[k] = dv;
        sq_x = fmaf(xv, xv, sq_x);
        sq_d = fmaf(dv, dv, sq_d);
    }

    sq_x = warp_sum(sq_x);
    sq_d = warp_sum(sq_d);
    if (lane == 0u) {
        s_red0[warp_id] = sq_x;
        s_red1[warp_id] = sq_d;
    }
    __syncthreads();
    if (tid == 0u) {
        float tx = 0.0f;
        float td = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tx += s_red0[w];
            td += s_red1[w];
        }
        s_dsc = sqrtf(tx * (1.0f / 2048.0f) + 1e-6f) * rsqrtf(td * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float dsc = s_dsc;
    const float *g_ptr = gamma_tanh + w_off;
    const float *k_ptr = one_plus_dkappa_tanh + w_off;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t d = tid + k * 256u;
        x_ptr[d] = fmaf(g_ptr[d], d_reg[k] * dsc, k_ptr[d] * x_reg[k]);
    }
}

// ===========================================================================
// Multi-Slot Continuous Batching Kernels (B = 1..4 concurrent independent sequences)
// ===========================================================================

struct MbBatchDesc {
    uint32_t batch_size;
    uint32_t _pad0;
    uint32_t pos[4];
    uint32_t kv_max_seq[4];
    float    inv_temp[4];
    uint64_t seed[4];
    uint64_t gdn_s_base[4];
    uint64_t gdn_conv_base[4];
    uint64_t ple_conv_base[4];
    uint64_t k_cache_base[4];
    uint64_t v_cache_base[4];
};
static_assert(sizeof(MbBatchDesc) == 248, "MbBatchDesc ABI mismatch");

// ---------------------------------------------------------------------------
// 66. Multi-Slot Layer 1 PLE Fused Gate + RMSNorm + Dilated Conv1d
//     Grid: (4, 4, 1), Block: (256, 1, 1) — each blockIdx.y = independent sequence!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_ple_fused(
    float *__restrict__ res_hc,
    const float *__restrict__ ple_k_raw,
    const float *__restrict__ ple_v,
    const uint16_t *__restrict__ norm_key,
    const uint16_t *__restrict__ norm_query,
    const uint16_t *__restrict__ norm_conv,
    const uint16_t *__restrict__ conv_w,
    const MbBatchDesc *__restrict__ desc
) {
    uint32_t bi = blockIdx.y;
    if (bi >= desc->batch_size) return;

    __shared__ float s_buf[8];
    __shared__ float s_inv_k;
    __shared__ float s_inv_q;
    __shared__ float s_sig_g;
    __shared__ float s_inv_gv;

    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t base = stream * 2048u;
    uint32_t pos = desc->pos[bi];
    float *conv_state = reinterpret_cast<float *>(desc->ple_conv_base[bi]);
    float *rh_b = res_hc + static_cast<uint64_t>(bi) * 8192u;
    const float *pk_b = ple_k_raw + static_cast<uint64_t>(bi) * 8192u;
    const float *pv_b = ple_v + static_cast<uint64_t>(bi) * 2048u;

    float sq_k = 0.0f;
    float sq_q = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float kv = pk_b[base + i];
        float qv = rh_b[base + i];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    sq_k = warp_sum(sq_k);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sq_k;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_inv_k = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    sq_q = warp_sum(sq_q);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sq_q;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_inv_q = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float inv_k = s_inv_k;
    float inv_q = s_inv_q;
    float dot = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float kn = pk_b[base + i] * inv_k * bf16_to_f32(norm_key[base + i]);
        float qn = rh_b[base + i] * inv_q * bf16_to_f32(norm_query[base + i]);
        dot += kn * qn;
    }
    dot = warp_sum(dot);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        float g = tot * 0.02209708691207961f;
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float g_nl = sgn * sqrtf(fmaxf(fabsf(g), 1e-6f));
        s_sig_g = sigmoid_f32(g_nl);
    }
    __syncthreads();

    float sig_g = s_sig_g;
    float sq_gv = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float gv = sig_g * pv_b[i];
        sq_gv += gv * gv;
    }
    sq_gv = warp_sum(sq_gv);
    if ((tid & 31u) == 0u) s_buf[tid >> 5] = sq_gv;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_buf[w];
        s_inv_gv = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float inv_gv = s_inv_gv;
    uint32_t slot0 = pos % 9u;
    uint32_t slot1 = (pos + 3u) % 9u;
    uint32_t slot2 = (pos + 6u) % 9u;

    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        uint32_t ch = base + i;
        float gv = sig_g * pv_b[i];
        float gvn = gv * inv_gv * bf16_to_f32(norm_conv[ch]);

        float w0 = bf16_to_f32(conv_w[ch * 4u + 0u]);
        float w1 = bf16_to_f32(conv_w[ch * 4u + 1u]);
        float w2 = bf16_to_f32(conv_w[ch * 4u + 2u]);
        float w3 = bf16_to_f32(conv_w[ch * 4u + 3u]);

        float s0 = conv_state[slot0 * 8192u + ch];
        float s1 = conv_state[slot1 * 8192u + ch];
        float s2 = conv_state[slot2 * 8192u + ch];
        float cv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * gvn;

        conv_state[slot0 * 8192u + ch] = gvn;
        rh_b[ch] += gv + silu_f32(cv);
    }
}

// ---------------------------------------------------------------------------
// 67. Multi-Slot GDN Depthwise Conv1d + SiLU (independent sequence per blockIdx.y)
//     Grid: (32, 4, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_gdn_conv_silu(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ conv_w,
    const MbBatchDesc *__restrict__ desc,
    uint32_t gdn_idx
) {
    uint32_t bi = blockIdx.y;
    if (bi >= desc->batch_size) return;

    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 8192u) return;

    float *conv_state = reinterpret_cast<float *>(
        desc->gdn_conv_base[bi] + static_cast<uint64_t>(gdn_idx) * (8192ULL * 3ULL * 4ULL)
    );
    float *st = conv_state + ch * 3u;
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];

    uint64_t idx = static_cast<uint64_t>(bi) * 8192u + ch;
    float x = qkv[idx];
    float w0 = bf16_to_f32(conv_w[ch * 4u + 0u]);
    float w1 = bf16_to_f32(conv_w[ch * 4u + 1u]);
    float w2 = bf16_to_f32(conv_w[ch * 4u + 2u]);
    float w3 = bf16_to_f32(conv_w[ch * 4u + 3u]);

    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    st[0] = s1;
    st[1] = s2;
    st[2] = x;
    qkv[idx] = silu_f32(y);
}

// ---------------------------------------------------------------------------
// 68. Multi-Slot GDN Delta Rule (32 * B parallel head blocks, fused per-head INT8)
//     Grid: (32, 4, 1), Block: (512, 1, 1)
// ---------------------------------------------------------------------------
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
    uint32_t gdn_idx
) {
    uint32_t bi = blockIdx.y;
    if (bi >= desc->batch_size) return;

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
    uint32_t kh = h >> 1;
    uint32_t tid = threadIdx.x;
    uint32_t g = tid >> 7;
    uint32_t v = tid & 127u;
    uint32_t k_base = g * 32u;

    float *state_s = reinterpret_cast<float *>(
        desc->gdn_s_base[bi] + static_cast<uint64_t>(gdn_idx) * (32ULL * 128ULL * 128ULL * 4ULL)
    );
    float *S = state_s + static_cast<uint64_t>(h) * 16384u;
    float s_reg[32];
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        s_reg[j] = S[(k_base + j) * 128u + v];
    }

    const float *qkv_b = qkv + static_cast<uint64_t>(bi) * 8192u;
    const float *z_b   = z   + static_cast<uint64_t>(bi) * 4096u;
    const float *a_b   = a_in + static_cast<uint64_t>(bi) * 32u;
    const float *b_b   = b_in + static_cast<uint64_t>(bi) * 32u;
    int8_t *out_b      = out_i8 + static_cast<uint64_t>(bi) * 4096u;
    float nw_v = (g == 0u) ? bf16_to_f32(norm_w[v]) : 0.0f;

    if (g == 0u) {
        float qv = qkv_b[kh * 128u + v];
        float kv = qkv_b[2048u + kh * 128u + v];
        s_q[v] = qv;
        s_k[v] = kv;
        s_v[v] = qkv_b[4096u + h * 128u + v];
        float sq_q = warp_sum(qv * qv);
        float sq_k = warp_sum(kv * kv);
        if ((v & 31u) == 0u) {
            s_red_q[v >> 5] = sq_q;
            s_red_k[v >> 5] = sq_k;
        }
        if (v == 0u) {
            float a_val = a_b[h];
            float b_val = b_b[h];
            s_beta = 1.0f / (1.0f + __expf(-b_val));
            float dt_in = a_val + dt_bias[h];
            float sp = (dt_in > 20.0f) ? dt_in : log1pf(__expf(dt_in));
            s_decay = __expf(-__expf(a_log[h]) * sp);
        }
    }
    __syncthreads();

    float inv_q = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-6f) * 0.08838834764831845f;
    float inv_k = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);

    float kv_p = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        kv_p = fmaf(s_reg[j], s_k[k_base + j], kv_p);
    }
    s_part[g * 128u + v] = kv_p * inv_k;
    __syncthreads();

    float decay = s_decay;
    float beta = s_beta;
    float kv_mem = (s_part[v] + s_part[128u + v] + s_part[256u + v] + s_part[384u + v]) * decay;
    float delta = (s_v[v] - kv_mem) * beta * inv_k;

    float o_p = 0.0f;
    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        float sn = fmaf(s_reg[j], decay, s_k[k_base + j] * delta);
        S[(k_base + j) * 128u + v] = sn;
        o_p = fmaf(sn, s_q[k_base + j], o_p);
    }
    s_part2[g * 128u + v] = o_p * inv_q;
    __syncthreads();

    float ov = 0.0f;
    if (g == 0u) {
        ov = s_part2[v] + s_part2[128u + v] + s_part2[256u + v] + s_part2[384u + v];
        float sq_o = warp_sum(ov * ov);
        if ((v & 31u) == 0u) s_red_o[v >> 5] = sq_o;
    }
    __syncthreads();
    float val = 0.0f;
    if (g == 0u) {
        float inv_o = rsqrtf((s_red_o[0] + s_red_o[1] + s_red_o[2] + s_red_o[3]) * (1.0f / 128.0f) + 1e-6f);
        float z_val = z_b[h * 128u + v];
        val = ov * inv_o * nw_v * (1.0f / (1.0f + __expf(-z_val)));
        float am = warp_max(fabsf(val));
        if ((v & 31u) == 0u) s_red_o[v >> 5] = am;
    }
    __syncthreads();
    if (g == 0u) {
        float mx = fmaxf(fmaxf(s_red_o[0], s_red_o[1]), fmaxf(s_red_o[2], s_red_o[3]));
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        out_b[h * 128u + v] = f32_to_i8(val, 1.0f / sc);
        if (v == 0u) out_sc[static_cast<uint64_t>(bi) * 32u + h] = sc;
    }
}

// ---------------------------------------------------------------------------
// 69. Multi-Slot QSA QK-Norm + Partial RoPE + NVFP4 KV Store (independent slots!)
//     Grid: (18, 4, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_qsa_qk_rope_cache(
    float *__restrict__ q_out,
    float *__restrict__ gate_out,
    const float *__restrict__ q_gate_raw,
    const float *__restrict__ k_raw,
    const float *__restrict__ v_raw,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const MbBatchDesc *__restrict__ desc,
    uint32_t qsa_idx
) {
    uint32_t bi = blockIdx.y;
    if (bi >= desc->batch_size) return;

    __shared__ float s_x[256];
    __shared__ float s_red[8];
    __shared__ float s_inv;

    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = desc->pos[bi];

    if (b < 16u) {
        uint32_t h = b;
        const float *qgr = q_gate_raw + static_cast<uint64_t>(bi) * 8192u;
        float qv = qgr[h * 512u + d];
        float gv = qgr[h * 512u + 256u + d];
        gate_out[static_cast<uint64_t>(bi) * 4096u + h * 256u + d] = gv;

        float sq = warp_sum(qv * qv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();

        s_x[d] = qv * s_inv * bf16_to_f32(q_norm_w[d]);
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[static_cast<uint64_t>(bi) * 4096u + h * 256u + d] = res;
    } else {
        uint32_t kh = b - 16u;
        float kv = k_raw[static_cast<uint64_t>(bi) * 512u + kh * 256u + d];
        float vv = v_raw[static_cast<uint64_t>(bi) * 512u + kh * 256u + d];

        float sq = warp_sum(kv * kv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        if (d == 0u) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        }
        __syncthreads();

        s_x[d] = kv * s_inv * bf16_to_f32(k_norm_w[d]);
        __syncthreads();

        float res = s_x[d];
        if (d < 64u) {
            uint32_t pair = d & 31u;
            float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c, s;
            __sincosf(ang, &s, &c);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint32_t max_seq_len = desc->kv_max_seq[bi];
        uint64_t layer_stride = 2ULL * static_cast<uint64_t>(max_seq_len) * KV_NVFP4_ROW_BYTES;
        uint64_t row_off = static_cast<uint64_t>(qsa_idx) * layer_stride
            + (static_cast<uint64_t>(kh) * max_seq_len + pos) * KV_NVFP4_ROW_BYTES;
        store_kv_nvfp4_row(reinterpret_cast<uint8_t *>(desc->k_cache_base[bi]) + row_off, d, res);
        store_kv_nvfp4_row(reinterpret_cast<uint8_t *>(desc->v_cache_base[bi]) + row_off, d, vv);
    }
}

// ---------------------------------------------------------------------------
// 70. Multi-Slot QSA FlashDecoding (NVFP4 KV, independent slots!) + Fused INT8
//     Grid: (16, 4, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_qsa_gqa_decode(
    int8_t *__restrict__ attn_out_i8,
    float *__restrict__ attn_out_sc,
    const float *__restrict__ q,
    const float *__restrict__ gate,
    const MbBatchDesc *__restrict__ desc,
    uint32_t qsa_idx
) {
    uint32_t bi = blockIdx.y;
    if (bi >= desc->batch_size) return;

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * 256];

    uint32_t h = blockIdx.x;
    uint32_t kh = h >> 3;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t seq_len = desc->pos[bi] + 1u;
    uint32_t max_seq_len = desc->kv_max_seq[bi];

    const float4 *q4 = reinterpret_cast<const float4 *>(q + static_cast<uint64_t>(bi) * 4096u + h * 256u);
    float4 qa = q4[lane * 2u];
    float4 qb = q4[lane * 2u + 1u];
    const float sc = 0.0625f;
    __half2 qh0 = __floats2half2_rn(qa.x * sc, qa.y * sc);
    __half2 qh1 = __floats2half2_rn(qa.z * sc, qa.w * sc);
    __half2 qh2 = __floats2half2_rn(qb.x * sc, qb.y * sc);
    __half2 qh3 = __floats2half2_rn(qb.z * sc, qb.w * sc);

    uint64_t layer_stride = 2ULL * static_cast<uint64_t>(max_seq_len) * KV_NVFP4_ROW_BYTES;
    uint64_t head_off = static_cast<uint64_t>(qsa_idx) * layer_stride
        + static_cast<uint64_t>(kh) * max_seq_len * KV_NVFP4_ROW_BYTES;
    const uint8_t *k_head = reinterpret_cast<const uint8_t *>(desc->k_cache_base[bi]) + head_off;
    const uint8_t *v_head = reinterpret_cast<const uint8_t *>(desc->v_cache_base[bi]) + head_off;
    const uint32_t blk_idx = lane >> 1;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (uint32_t t = warp_id; t < seq_len; t += 8u) {
        const uint8_t *k_row = k_head + static_cast<uint64_t>(t) * KV_NVFP4_ROW_BYTES;
        const uint8_t *v_row = v_head + static_cast<uint64_t>(t) * KV_NVFP4_ROW_BYTES;
        uint32_t k_pk = __ldg(reinterpret_cast<const uint32_t *>(k_row) + lane);
        uint32_t v_pk = __ldg(reinterpret_cast<const uint32_t *>(v_row) + lane);
        float k_sc = __half2float(__ldg(reinterpret_cast<const __half *>(k_row + 128u) + blk_idx));
        float v_sc = __half2float(__ldg(reinterpret_cast<const __half *>(v_row + 128u) + blk_idx));

        __half2 kacc = __hmul2(e2m1x2_to_h2(k_pk & 0xFFu), qh0);
        kacc = __hfma2(e2m1x2_to_h2((k_pk >> 8) & 0xFFu), qh1, kacc);
        kacc = __hfma2(e2m1x2_to_h2((k_pk >> 16) & 0xFFu), qh2, kacc);
        kacc = __hfma2(e2m1x2_to_h2((k_pk >> 24) & 0xFFu), qh3, kacc);
        float dot = (__low2float(kacc) + __high2float(kacc)) * k_sc;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        float pv = p * v_sc;
        __half2 v01 = e2m1x2_to_h2(v_pk & 0xFFu);
        __half2 v23 = e2m1x2_to_h2((v_pk >> 8) & 0xFFu);
        __half2 v45 = e2m1x2_to_h2((v_pk >> 16) & 0xFFu);
        __half2 v67 = e2m1x2_to_h2((v_pk >> 24) & 0xFFu);
        o0 = fmaf(o0, alpha, pv * __low2float(v01));
        o1 = fmaf(o1, alpha, pv * __high2float(v01));
        o2 = fmaf(o2, alpha, pv * __low2float(v23));
        o3 = fmaf(o3, alpha, pv * __high2float(v23));
        o4 = fmaf(o4, alpha, pv * __low2float(v45));
        o5 = fmaf(o5, alpha, pv * __high2float(v45));
        o6 = fmaf(o6, alpha, pv * __low2float(v67));
        o7 = fmaf(o7, alpha, pv * __high2float(v67));
        l = l * alpha + p;
        m = m_new;
    }

    if (lane == 0u) {
        s_m[warp_id] = m;
        s_l[warp_id] = l;
    }
    uint32_t wbase = warp_id * 256u + lane * 8u;
    s_acc[wbase + 0u] = o0; s_acc[wbase + 1u] = o1;
    s_acc[wbase + 2u] = o2; s_acc[wbase + 3u] = o3;
    s_acc[wbase + 4u] = o4; s_acc[wbase + 5u] = o5;
    s_acc[wbase + 6u] = o6; s_acc[wbase + 7u] = o7;
    __syncthreads();

    float g_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float lw = s_l[w];
        if (lw > 0.0f) {
            float scw = expf(s_m[w] - g_m);
            g_l += lw * scw;
            g_acc += s_acc[w * 256u + tid] * scw;
        }
    }
    float g = sigmoid_f32(gate[static_cast<uint64_t>(bi) * 4096u + h * 256u + tid]);
    float y = (g_acc / g_l) * g;

    float am = warp_max(fabsf(y));
    if (lane == 0u) s_m[warp_id] = am;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_m[w]);
        float hsc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        attn_out_sc[static_cast<uint64_t>(bi) * 16u + h] = hsc;
        s_l[0] = 1.0f / hsc;
    }
    __syncthreads();
    attn_out_i8[static_cast<uint64_t>(bi) * 4096u + h * 256u + tid] = f32_to_i8(y, s_l[0]);
}

// ---------------------------------------------------------------------------
// 71. Multi-Slot Per-Lane Exact Gumbel-Max / Argmax Stage 1 (independent temp/seed/pos)
//     Grid: (64, 4, 1), Block: (256, 1, 1) — feeds existing k_b_argmax_s2!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_mb_argmax_s1(
    float *__restrict__ part_vals,
    uint32_t *__restrict__ part_ids,
    const float *__restrict__ logits,
    const MbBatchDesc *__restrict__ desc
) {
    uint32_t b = blockIdx.y;
    if (b >= desc->batch_size) return;
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];

    uint32_t chunk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t col0 = chunk * 3880u;
    const float *row = logits + static_cast<uint64_t>(b) * 248320u + col0;
    float inv_temp = desc->inv_temp[b];
    uint64_t step_seed = desc->seed[b] + static_cast<uint64_t>(desc->pos[b]) * 0x9E3779B97F4A7C15ULL;

    float bv = -1e38f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < 3880u; i += 256u) {
        float v = __ldg(row + i);
        if (inv_temp > 0.0f) {
            v = v * inv_temp + gumbel_noise(step_seed, col0 + i);
        }
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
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
        part_vals[b * 64u + chunk] = gm;
        part_ids[b * 64u + chunk] = col0 + gi;
    }
}
