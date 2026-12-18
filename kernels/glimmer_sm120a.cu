// Clean-room sm_120a (NVIDIA Blackwell GB202) Ring-0 CUDA kernels for
// Meta Muse Glimmer 1.5 30B NVFP4 + DFlash-2 (`CHGL4NV4` v1 / `CHGLKERN` v1).
//
// Constraints enforced by `tools/build_kernels.py --target glimmer`:
// - Zero external CALL.ABS, zero gmem relocations, zero non-zero constant banks, 0 B stack frame.
// - Static shared memory <= 49,152 B per kernel.
// - Parameter structs match `crates/inference/src/glimmer.rs` (`PGl*`) verbatim.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr int GL_Q_HEADS = 32;
static constexpr int GL_HD = 128;
static constexpr int GL_Q_DIM = 4096;
static constexpr int GL_KV_DIM = 256;
static constexpr int GL_QKVG_DIM = 8704; // Q[4096] | K[256] | V[256] | Gate[4096]
static constexpr int GL_KV_ROW_BF16 = 512; // K[256] + V[256] BF16 (1024 B)

static constexpr int DF_Q_HEADS = 32;
static constexpr int DF_KV_HEADS = 8;
static constexpr int DF_Q_DIM = 4096;
static constexpr int DF_KV_DIM = 1024;
static constexpr int DF_SWA_WINDOW = 2048;
static constexpr int DF_KV_ROW_BYTES = 2112; // K[1024] FP8 + V[1024] FP8 + K_sc[8] f32 + V_sc[8] f32
static constexpr int DF_CONV_GROUPS = 416;   // 6656 / 16
static constexpr int DF_CONV_PROJ_DIM = 1664; // 2 * 2 * 416

// ---------------------------------------------------------------------------
// Device primitives (inlined, sm_120a native PTX)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void gl_pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ float gl_ld_f32_coh(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t gl_ld_u32_coh(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint64_t gl_ld_u64_coh(const void* p) {
    uint64_t v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float gl_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float gl_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint64_t gl_l2_evict_first_policy() {
    unsigned long long p = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return (uint64_t)p;
}

__device__ __forceinline__ uint4 gl_ld_v4_evict(const void* p, uint64_t pol) {
    uint4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t gl_ld_u32_evict(const void* p, uint64_t pol) {
    uint32_t r;
    asm volatile(
        "ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(r)
        : "l"(p), "l"(pol));
    return r;
}

__device__ __forceinline__ uint32_t gl_smem_u32addr(const void* ptr) {
    uint32_t addr;
    asm("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
        : "=r"(addr) : "l"(ptr));
    return addr;
}

__device__ __forceinline__ void gl_ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

__device__ __forceinline__ void gl_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

__device__ __forceinline__ void gl_cp_async_ca_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void gl_cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    uint32_t src_bytes = pred ? 16u : 0u;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void gl_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void gl_cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ float gl_warp_sum(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

__device__ __forceinline__ float gl_warp_max(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
    return x;
}

__device__ __forceinline__ float gl_block16_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float gl_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ uint16_t gl_f32_to_bf16_rn(float f) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ void gl_e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(w));
}

__device__ __forceinline__ uint8_t gl_f32x2_to_e2m1x2(float lo, float hi) {
    uint32_t out;
    asm("{ .reg .b8 r; cvt.rn.satfinite.e2m1x2.f32 r, %2, %1; cvt.u32.u8 %0, r; }"
        : "=r"(out)
        : "f"(lo), "f"(hi));
    return (uint8_t)out;
}

__device__ __forceinline__ uint8_t gl_f32_to_ue4m3(float v) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
    uint32_t u = (uint32_t)(r & 0x7Fu);
    return (u == 0x7Fu) ? (uint8_t)0x7Eu : (uint8_t)u;
}

__device__ __forceinline__ uint32_t gl_clean_ue4m3(uint32_t v) {
    v &= 0x7F7F7F7Fu;
    return v & ~__vcmpeq4(v, 0x7F7F7F7Fu);
}

__device__ __forceinline__ __half2 gl_ue4m3x2_h2(uint16_t u8_pair) {
    uint32_t h2_bits;
    asm("{ .reg .b16 b; mov.b16 b, %1; cvt.rn.f16x2.e4m3x2 %0, b; }"
        : "=r"(h2_bits) : "h"(u8_pair));
    return *reinterpret_cast<const __half2*>(&h2_bits);
}

__device__ __forceinline__ uint32_t gl_f32x4_to_e4m3x4(float4 v) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(v.x), "f"(v.y));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(v.z), "f"(v.w));
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}

__device__ __forceinline__ float4 gl_e4m3x4_f32(uint32_t packed) {
    uint32_t lo, hi;
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2;\n"
        " cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(packed));
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&lo));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void gl_mma_m16n8k64_nvfp4(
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

__device__ __forceinline__ void gl_hmma_m16n8k16_f16(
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

__device__ __forceinline__ float gl_gumbel_noise(uint64_t seed, uint32_t idx) {
    uint64_t z = seed + (uint64_t)idx * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    float u = fmaxf((float)(z >> 40) * (1.0f / 16777216.0f), 1e-7f);
    u = fminf(u, 1.0f - 1e-7f);
    return -__logf(-__logf(u));
}

__device__ __forceinline__ float gl_softcap_logit(float raw, float out_mult, float softcap) {
    float x = raw * out_mult;
    if (softcap > 0.0f) {
        x = softcap * tanhf(x / softcap);
    }
    return x;
}

// ===========================================================================
// [0] k_gl_embed_lookup_nvfp4: Direct GPU W4A16 NVFP4 embed_tokens lookup.
//     apply_norm=1 applies scaleless RMSNorm(eps=1e-5) for target model;
//     apply_norm=0 outputs raw un-normed embeddings for DFlash-2.
//     grid=(max_b, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_embed_lookup_nvfp4(
    float* __restrict__ out_f32,
    const uint32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    const uint32_t* __restrict__ batch_ptr,
    float w_s2,
    uint32_t apply_norm,
    uint32_t hidden_size,
    uint32_t vocab_size
) {
    const uint32_t r = blockIdx.x;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t tok = gl_ld_u32_coh(tok_ids + r);
    if (tok >= vocab_size) tok = 0u;

    const uint32_t k_half = hidden_size >> 1;
    const uint32_t k_sc = hidden_size >> 4;
    const uint8_t* row_d = w_data + (size_t)tok * k_half;
    const uint8_t* row_s = w_scales + (size_t)tok * k_sc;
    float* dst = out_f32 + (size_t)r * hidden_size;

    __shared__ float s_wsum[8];
    float sum_sq = 0.0f;

    // Each thread decodes 16 elements per iteration (8 bytes E2M1 + 1 byte FP8 scale)
    const uint32_t n_blk16 = hidden_size >> 4;
    for (uint32_t blk = tid; blk < n_blk16; blk += 256u) {
        const uint2 w8 = *reinterpret_cast<const uint2*>(row_d + blk * 8u);
        const uint8_t s_u8 = __ldg(row_s + blk);
        const float sc = __half2float(__low2half(gl_ue4m3x2_h2((uint16_t)s_u8))) * w_s2;

        uint32_t p0[4], p1[4];
        gl_e2m1x8_f16x2(w8.x, p0);
        gl_e2m1x8_f16x2(w8.y, p1);

        float vals[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&p0[j]));
            vals[2 * j + 0] = f.x * sc;
            vals[2 * j + 1] = f.y * sc;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&p1[j]));
            vals[8 + 2 * j + 0] = f.x * sc;
            vals[8 + 2 * j + 1] = f.y * sc;
        }
        float* dptr = dst + blk * 16u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 v4 = make_float4(vals[4 * j + 0], vals[4 * j + 1], vals[4 * j + 2], vals[4 * j + 3]);
            *reinterpret_cast<float4*>(dptr + 4 * j) = v4;
            sum_sq += v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
        }
    }

    if (apply_norm) {
        sum_sq = gl_warp_sum(sum_sq);
        if (lane == 0u) s_wsum[warp] = sum_sq;
        __syncthreads();
        if (warp == 0u) {
            float s = (lane < 8u) ? s_wsum[lane] : 0.0f;
            s = gl_warp_sum(s);
            if (lane == 0u) s_wsum[0] = rsqrtf(s / (float)hidden_size + 1e-5f);
        }
        __syncthreads();
        const float inv = s_wsum[0];
        for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
            float4 v = *reinterpret_cast<float4*>(dst + i);
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            *reinterpret_cast<float4*>(dst + i) = v;
        }
    }
}

// ===========================================================================
// [1] k_gl_bf16_to_f32_norm: Host BF16 embeddings -> FP32 (+ optional scaleless RMSNorm).
//     grid=(max_b, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_bf16_to_f32_norm(
    float* __restrict__ out_f32,
    const uint16_t* __restrict__ in_bf16,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t apply_norm,
    uint32_t hidden_size
) {
    const uint32_t r = blockIdx.x;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint16_t* src = in_bf16 + (size_t)r * hidden_size;
    float* dst = out_f32 + (size_t)r * hidden_size;

    __shared__ float s_wsum[8];
    float sum_sq = 0.0f;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const uint2 b4 = *reinterpret_cast<const uint2*>(src + i);
        float4 v = make_float4(
            gl_bf16_to_f32((uint16_t)(b4.x & 0xFFFFu)),
            gl_bf16_to_f32((uint16_t)(b4.x >> 16)),
            gl_bf16_to_f32((uint16_t)(b4.y & 0xFFFFu)),
            gl_bf16_to_f32((uint16_t)(b4.y >> 16))
        );
        *reinterpret_cast<float4*>(dst + i) = v;
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    if (apply_norm) {
        sum_sq = gl_warp_sum(sum_sq);
        if (lane == 0u) s_wsum[warp] = sum_sq;
        __syncthreads();
        if (warp == 0u) {
            float s = (lane < 8u) ? s_wsum[lane] : 0.0f;
            s = gl_warp_sum(s);
            if (lane == 0u) s_wsum[0] = rsqrtf(s / (float)hidden_size + 1e-5f);
        }
        __syncthreads();
        const float inv = s_wsum[0];
        for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
            float4 v = *reinterpret_cast<float4*>(dst + i);
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            *reinterpret_cast<float4*>(dst + i) = v;
        }
    }
}

// ===========================================================================
// [2] k_gl_rms_norm: Standard RMSNorm(x, w_f32, eps).
//     grid=(max_b, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_rms_norm(
    float* __restrict__ out_f32,
    const float* __restrict__ x_f32,
    const float* __restrict__ w_f32,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t hidden_size,
    float eps
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.x;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xr = x_f32 + (size_t)r * hidden_size;
    float* yr = out_f32 + (size_t)r * hidden_size;

    __shared__ float s_wsum[8];
    float sum_sq = 0.0f;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sum_sq = gl_warp_sum(sum_sq);
    if (lane == 0u) s_wsum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0u) {
        float s = (lane < 8u) ? s_wsum[lane] : 0.0f;
        s = gl_warp_sum(s);
        if (lane == 0u) s_wsum[0] = rsqrtf(s / (float)hidden_size + eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const float4 w = *reinterpret_cast<const float4*>(w_f32 + i);
        *reinterpret_cast<float4*>(yr + i) = make_float4(
            v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w
        );
    }
}

// ===========================================================================
// [3] k_gl_post_norm_add_pre_norm: Fused
//     1) res = res + RMSNorm(delta, w_post, eps_post)
//     2) if write_h_out: h_out = RMSNorm(res, w_pre, eps_pre)
//     grid=(max_b, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_post_norm_add_pre_norm(
    float* __restrict__ res_inout,
    float* __restrict__ h_out,
    const float* __restrict__ delta_in,
    const float* __restrict__ w_post,
    const float* __restrict__ w_pre,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t hidden_size,
    float eps_post,
    float eps_pre,
    uint32_t write_h_out
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.x;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    float* res = res_inout + (size_t)r * hidden_size;
    const float* delta = delta_in + (size_t)r * hidden_size;

    __shared__ float s_wsum[8];
    float sum_d = 0.0f;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 d = *reinterpret_cast<const float4*>(delta + i);
        sum_d += d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
    }
    sum_d = gl_warp_sum(sum_d);
    if (lane == 0u) s_wsum[warp] = sum_d;
    __syncthreads();
    if (warp == 0u) {
        float s = (lane < 8u) ? s_wsum[lane] : 0.0f;
        s = gl_warp_sum(s);
        if (lane == 0u) s_wsum[0] = rsqrtf(s / (float)hidden_size + eps_post);
    }
    __syncthreads();
    const float inv_post = s_wsum[0];

    float sum_r = 0.0f;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 rv = *reinterpret_cast<const float4*>(res + i);
        const float4 dv = *reinterpret_cast<const float4*>(delta + i);
        const float4 wp = *reinterpret_cast<const float4*>(w_post + i);
        const float4 nr = make_float4(
            rv.x + dv.x * inv_post * wp.x,
            rv.y + dv.y * inv_post * wp.y,
            rv.z + dv.z * inv_post * wp.z,
            rv.w + dv.w * inv_post * wp.w
        );
        *reinterpret_cast<float4*>(res + i) = nr;
        sum_r += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
    }

    if (write_h_out) {
        sum_r = gl_warp_sum(sum_r);
        if (lane == 0u) s_wsum[warp] = sum_r;
        __syncthreads();
        if (warp == 0u) {
            float s = (lane < 8u) ? s_wsum[lane] : 0.0f;
            s = gl_warp_sum(s);
            if (lane == 0u) s_wsum[0] = rsqrtf(s / (float)hidden_size + eps_pre);
        }
        __syncthreads();
        const float inv_pre = s_wsum[0];
        float* ho = h_out + (size_t)r * hidden_size;
        for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
            const float4 nr = *reinterpret_cast<const float4*>(res + i);
            const float4 wp = *reinterpret_cast<const float4*>(w_pre + i);
            *reinterpret_cast<float4*>(ho + i) = make_float4(
                nr.x * inv_pre * wp.x,
                nr.y * inv_pre * wp.y,
                nr.z * inv_pre * wp.z,
                nr.w * inv_pre * wp.w
            );
        }
    }
}

// ===========================================================================
// [4] k_gl_tap_copy: Copy res[r, 0..H] -> taps[r, slot_idx*H .. (slot_idx+1)*H].
//     grid=(max_b, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_tap_copy(
    float* __restrict__ taps_out,
    const float* __restrict__ res_in,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t slot_idx,
    uint32_t hidden_size
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.x;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const float* src = res_in + (size_t)r * hidden_size;
    float* dst = taps_out + (size_t)r * (5u * hidden_size) + (size_t)slot_idx * hidden_size;
    for (uint32_t i = threadIdx.x * 4u; i < hidden_size; i += 1024u) {
        *reinterpret_cast<float4*>(dst + i) = *reinterpret_cast<const float4*>(src + i);
    }
}

// ===========================================================================
// [5] k_gl_quant_nvfp4: Dynamic per-token FP32 -> NVFP4 (exact QAT recipe:
//     x_s2[r] = row_amax / 2688.0f, block-16 FP8 E4M3FN scales + E2M1 nibbles).
//     grid=(max_b, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_quant_nvfp4(
    uint8_t* __restrict__ out_data,
    uint8_t* __restrict__ out_scales,
    float* __restrict__ out_s2,
    const float* __restrict__ x_f32,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t k_in,
    uint32_t x_stride
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.x;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t stride = (x_stride != 0u) ? x_stride : k_in;
    const float* xr = x_f32 + (size_t)r * stride;

    __shared__ float s_wmax[8];
    float lmax = 0.0f;
    for (uint32_t i = tid * 4u; i < k_in; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lmax = gl_warp_max(lmax);
    if (lane == 0u) s_wmax[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < 8u) ? s_wmax[lane] : 0.0f;
        m = gl_warp_max(m);
        if (lane == 0u) {
            float m_clamped = fmaxf(m, 1e-12f);
            s_wmax[0] = 2688.0f / m_clamped; // inv_s2
            out_s2[r] = m_clamped * (1.0f / 2688.0f);
        }
    }
    __syncthreads();

    const float inv_s2 = s_wmax[0];
    uint8_t* dst_d = out_data + (size_t)r * (k_in >> 1);
    uint16_t* dst_s16 = reinterpret_cast<uint16_t*>(out_scales + (size_t)r * (k_in >> 4));
    const uint32_t n_blk32 = k_in >> 5;

    for (uint32_t blk = warp; blk < n_blk32; blk += 8u) {
        const float v = xr[blk * 32u + lane] * inv_s2;
        const float amax = gl_block16_max(fabsf(v));
        const uint8_t s_u8 = (amax > 0.0f) ? gl_f32_to_ue4m3(amax * (1.0f / 6.0f)) : 0u;
        const float sc_q = __half2float(__low2half(gl_ue4m3x2_h2((uint16_t)s_u8)));
        const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        const float qv = v * inv_sc;
        const float q_hi = __shfl_down_sync(0xffffffffu, qv, 1);
        const uint32_t b0 = (uint32_t)gl_f32x2_to_e2m1x2(qv, q_hi);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 2);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 4);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 6);
        const uint32_t w0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 8);
        const uint32_t w2 = __shfl_down_sync(0xffffffffu, w0, 16);
        const uint32_t w3 = __shfl_down_sync(0xffffffffu, w0, 24);
        const uint32_t s_hi = __shfl_down_sync(0xffffffffu, (uint32_t)s_u8, 16);
        if (lane == 0u) {
            *reinterpret_cast<uint4*>(dst_d + blk * 16u) = make_uint4(w0, w1, w2, w3);
            dst_s16[blk] = (uint16_t)(((uint32_t)s_u8) | (s_hi << 8));
        }
    }
}

// ===========================================================================
// [6] k_gl_nvfp4_matvec: Exact W4A16 NVFP4 matvec (B=1..4, K <= 19,968).
//     Max-normalized half2 smem (39,936 B) + 2x UE4M3 unpack + native __hfma2.
//     grid=(min(ceil(n_out/8), 680), max_b, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 2) k_gl_nvfp4_matvec(
    float* __restrict__ out_f32,
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t n_out,
    uint32_t k_in,
    float w_s2,
    uint32_t out_stride
) {
    const uint64_t pol = gl_l2_evict_first_policy();
    gl_pdl_wait();
    const uint32_t r = blockIdx.y;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    __shared__ __align__(16) uint32_t s_xh2[9984]; // 39,936 B (exact fit for K <= 19,968!)
    __shared__ float s_wmax[8];
    __shared__ float s_xsc;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xr = x_f32 + (size_t)r * k_in;
    const uint32_t stride = (out_stride != 0u) ? out_stride : n_out;
    float* out_r = out_f32 + (size_t)r * stride;

    float lmax = 0.0f;
    for (uint32_t i = tid * 4u; i < k_in; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lmax = gl_warp_max(lmax);
    if (lane == 0u) s_wmax[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < 8u) ? s_wmax[lane] : 0.0f;
        m = gl_warp_max(m);
        if (lane == 0u) s_xsc = (m > 0.0f) ? m : 1.0f;
    }
    __syncthreads();
    const float xsc = s_xsc;
    const float inv_xsc = 1.0f / xsc;
    for (uint32_t i = tid * 4u; i < k_in; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const __half2 h0 = __floats2half2_rn(v.x * inv_xsc, v.y * inv_xsc);
        const __half2 h1 = __floats2half2_rn(v.z * inv_xsc, v.w * inv_xsc);
        s_xh2[i >> 1] = *reinterpret_cast<const uint32_t*>(&h0);
        s_xh2[(i >> 1) + 1u] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();

    const uint32_t n_blk32 = k_in >> 5;
    const uint32_t row_stride = gridDim.x * 8u;
    const float out_scale = xsc * w_s2;

    for (uint32_t row = blockIdx.x * 8u + warp; row < n_out; row += row_stride) {
        const uint4* wp = reinterpret_cast<const uint4*>(w_data + (size_t)row * (k_in >> 1));
        const uint16_t* sp16 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)row * (k_in >> 4));
        float acc = 0.0f;
        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
            const uint4 w16 = gl_ld_v4_evict(wp + blk, pol);
            const uint16_t s2 = __ldg(sp16 + blk);
            const float2 sf = __half22float2(gl_ue4m3x2_h2(s2));
            const uint4* xh4 = reinterpret_cast<const uint4*>(s_xh2 + blk * 16u);
            uint32_t p[4];

            __half2 d_lo = __float2half2_rn(0.0f);
            gl_e2m1x8_f16x2(w16.x, p);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[0].x), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[0].y), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[0].z), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[0].w), d_lo);
            gl_e2m1x8_f16x2(w16.y, p);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[1].x), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[1].y), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[1].z), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[1].w), d_lo);
            float2 fl = __half22float2(d_lo);

            __half2 d_hi = __float2half2_rn(0.0f);
            gl_e2m1x8_f16x2(w16.z, p);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[2].x), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[2].y), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[2].z), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[2].w), d_hi);
            gl_e2m1x8_f16x2(w16.w, p);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[3].x), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[3].y), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[3].z), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[3].w), d_hi);
            float2 fh = __half22float2(d_hi);

            acc = fmaf(sf.x, fl.x + fl.y, fmaf(sf.y, fh.x + fh.y, acc));
        }
        acc = gl_warp_sum(acc) * out_scale;
        if (lane == 0u) out_r[row] = acc;
    }
}

// ===========================================================================
// [7] k_gl_nvfp4_gemm_n32: Native sm_120a `OMMA.SF.16864.UE4M3` low-batch GEMM
//     Tile: BM=16, BN=32, BK=128 (B <= 16: DFlash-2 verify/draft, Multi-Batch).
//     Exact QAT W4A4 scaling: out[r, c] = acc * x_s2[r] * w_s2.
//     grid=(ceil(n_out/32), 1, 1), block=128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 6) k_gl_nvfp4_gemm_n32(
    float* __restrict__ out_f32,
    const uint8_t* __restrict__ x_data,
    const uint8_t* __restrict__ x_scales,
    const float* __restrict__ x_s2,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t n_out,
    uint32_t k_in,
    float w_s2,
    uint32_t out_stride
) {
    const uint64_t evict_pol = gl_l2_evict_first_policy();
    gl_pdl_wait();
    const uint32_t B = gl_ld_u32_coh(batch_ptr);
    const uint32_t n0 = blockIdx.x * 32u;
    if (B == 0u || n0 >= n_out) return;
    const uint32_t m_cnt = (B < 16u) ? B : 16u;
    const uint32_t k_half = k_in >> 1;
    const uint32_t k_sc = k_in >> 4;
    const uint32_t n_iters = k_in >> 7;
    if (n_iters == 0u) return;

    __shared__ __align__(16) uint8_t sm_a[2][16][64]; // 2,048 B
    __shared__ __align__(16) uint8_t sm_b[2][32][64]; // 4,096 B
    __shared__ uint32_t sm_sa[2][16][2];              // 256 B
    __shared__ uint32_t sm_sb[2][32][2];              // 512 B

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t group = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t wn = warp * 8u;

    const uint32_t a_row = ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    const uint32_t a_c16_hi = (lane & 16u) ? 1u : 0u;
    const uint32_t a_sw = (a_row >> 1) & 3u;
    const uint32_t b_row = wn + (lane & 7u);
    const uint32_t b_c16_hi = (lane & 8u) ? 1u : 0u;
    const uint32_t b_sw = (b_row >> 1) & 3u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    auto issue_stage = [&](uint32_t stg, uint32_t k0) {
        if (tid < 64u) {
            const uint32_t r = tid >> 2;
            const uint32_t c16 = tid & 3u;
            const bool pred = (r < m_cnt);
            const uint8_t* gptr = x_data + (size_t)(pred ? r : 0u) * k_half + (k0 >> 1) + (c16 << 4);
            gl_cp_async_ca_16(gl_smem_u32addr(&sm_a[stg][r][(c16 ^ ((r >> 1) & 3u)) << 4]), gptr, pred);
        }
        {
            const uint32_t r = tid >> 2;
            const uint32_t c16 = tid & 3u;
            const uint32_t gn = n0 + r;
            const bool pred = (gn < n_out);
            const uint8_t* gptr = w_data + (size_t)(pred ? gn : 0u) * k_half + (k0 >> 1) + (c16 << 4);
            gl_cp_async_cg_16(gl_smem_u32addr(&sm_b[stg][r][(c16 ^ ((r >> 1) & 3u)) << 4]), gptr, pred);
        }
        gl_cp_async_commit();
    };

    auto load_scales = [&](uint32_t stg, uint32_t k0) {
        if (tid < 64u) {
            const uint32_t r = tid >> 1;
            const uint32_t h = tid & 1u;
            const uint32_t gn = n0 + r;
            sm_sb[stg][r][h] = (gn < n_out)
                ? gl_clean_ue4m3(gl_ld_u32_evict(w_scales + (size_t)gn * k_sc + (k0 >> 4) + h * 4u, evict_pol))
                : 0u;
        } else if (tid < 96u) {
            const uint32_t idx = tid - 64u;
            const uint32_t r = idx >> 1;
            const uint32_t h = idx & 1u;
            sm_sa[stg][r][h] = (r < m_cnt)
                ? gl_clean_ue4m3(gl_ld_u32_coh(x_scales + (size_t)r * k_sc + (k0 >> 4) + h * 4u))
                : 0u;
        }
    };

    issue_stage(0u, 0u);
    load_scales(0u, 0u);
    gl_cp_async_wait_group<0>();
    __syncthreads();

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t cur = it & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (it + 1u) < n_iters;
        if (has_next) issue_stage(nxt, (it + 1u) << 7);

        const uint32_t sfa0 = ((t4 & 1u) == 0u) ? sm_sa[cur][group][0] : sm_sa[cur][group + 8u][0];
        const uint32_t sfb0 = sm_sb[cur][wn + group][0];
        {
            uint32_t a0, a1, a2, a3, b0, b1;
            gl_ldmatrix_x4(a0, a1, a2, a3, gl_smem_u32addr(&sm_a[cur][a_row][(a_c16_hi ^ a_sw) << 4]));
            gl_ldmatrix_x2(b0, b1, gl_smem_u32addr(&sm_b[cur][b_row][(b_c16_hi ^ b_sw) << 4]));
            gl_mma_m16n8k64_nvfp4(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sfa0, sfb0);
        }
        const uint32_t sfa1 = ((t4 & 1u) == 0u) ? sm_sa[cur][group][1] : sm_sa[cur][group + 8u][1];
        const uint32_t sfb1 = sm_sb[cur][wn + group][1];
        {
            uint32_t a0, a1, a2, a3, b0, b1;
            gl_ldmatrix_x4(a0, a1, a2, a3, gl_smem_u32addr(&sm_a[cur][a_row][((2u + a_c16_hi) ^ a_sw) << 4]));
            gl_ldmatrix_x2(b0, b1, gl_smem_u32addr(&sm_b[cur][b_row][((2u + b_c16_hi) ^ b_sw) << 4]));
            gl_mma_m16n8k64_nvfp4(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sfa1, sfb1);
        }

        if (has_next) {
            load_scales(nxt, (it + 1u) << 7);
            gl_cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    const uint32_t stride = (out_stride != 0u) ? out_stride : n_out;
    const uint32_t r0 = group;
    const uint32_t r1 = group + 8u;
    const uint32_t c0 = n0 + wn + t4 * 2u;
    if (r0 < m_cnt) {
        const float sc0 = gl_ld_f32_coh(x_s2 + r0) * w_s2;
        if (c0 < n_out) out_f32[(size_t)r0 * stride + c0] = acc0 * sc0;
        if (c0 + 1u < n_out) out_f32[(size_t)r0 * stride + c0 + 1u] = acc1 * sc0;
    }
    if (r1 < m_cnt) {
        const float sc1 = gl_ld_f32_coh(x_s2 + r1) * w_s2;
        if (c0 < n_out) out_f32[(size_t)r1 * stride + c0] = acc2 * sc1;
        if (c0 + 1u < n_out) out_f32[(size_t)r1 * stride + c0 + 1u] = acc3 * sc1;
    }
}

// ===========================================================================
// [8] k_gl_nvfp4_gemm_pf: L2-swizzled Prefill `OMMA.SF.16864.UE4M3` GEMM
//     Tile: BM=64, BN=128, BK=128, GROUP_M=8, block=256 (27 KiB smem, 2 CTAs/SM).
//     grid=(ceil(n_out/128), ceil(max_b/64), 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 2) k_gl_nvfp4_gemm_pf(
    float* __restrict__ out_f32,
    const uint8_t* __restrict__ x_data,
    const uint8_t* __restrict__ x_scales,
    const float* __restrict__ x_s2,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t n_out,
    uint32_t k_in,
    float w_s2,
    uint32_t out_stride
) {
    gl_pdl_wait();
    const uint32_t B = gl_ld_u32_coh(batch_ptr);
    const uint32_t num_m = (B + 63u) >> 6;
    const uint32_t num_n = (n_out + 127u) >> 7;
    const uint32_t flat = blockIdx.y * gridDim.x + blockIdx.x;
    if (B == 0u || flat >= num_m * num_n) return;

    const uint32_t grp_m = 8u;
    const uint32_t tiles_per_grp = grp_m * num_n;
    const uint32_t grp_id = flat / tiles_per_grp;
    const uint32_t m_start = grp_id * grp_m;
    const uint32_t m_in_grp = (num_m - m_start < grp_m) ? (num_m - m_start) : grp_m;
    const uint32_t rem = flat - grp_id * tiles_per_grp;
    const uint32_t tile_n = rem / m_in_grp;
    const uint32_t tile_m = m_start + (rem - tile_n * m_in_grp);
    const uint32_t m0 = tile_m * 64u;
    const uint32_t n0 = tile_n * 128u;

    const uint32_t k_half = k_in >> 1;
    const uint32_t k_sc = k_in >> 4;
    const uint32_t n_iters = k_in >> 7;
    if (n_iters == 0u) return;

    __shared__ __align__(16) uint8_t sm_a[2][64][64];   //  8,192 B
    __shared__ __align__(16) uint8_t sm_b[2][128][64];  // 16,384 B
    __shared__ uint32_t sm_sa[2][64][2];                //  1,024 B
    __shared__ uint32_t sm_sb[2][128][2];               //  2,048 B

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t group = lane >> 2;
    const uint32_t t4 = lane & 3u;
    const uint32_t wm = (warp >> 1) * 16u;
    const uint32_t wn = (warp & 1u) * 64u;

    const uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    const uint32_t a_c16_hi = (lane & 16u) ? 1u : 0u;
    const uint32_t a_sw = (a_row >> 1) & 3u;
    const uint32_t b_row_base = wn + ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    const uint32_t b_c16_hi = (lane & 8u) ? 1u : 0u;
    const uint32_t b_sw = (b_row_base >> 1) & 3u;
    const uint32_t ar0 = wm + group;
    const uint32_t ar1 = ar0 + 8u;

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int f = 0; f < 4; ++f) acc[nt][f] = 0.0f;
    }

    auto issue_stage = [&](uint32_t stg, uint32_t k0) {
        {
            const uint32_t r = tid >> 2;
            const uint32_t c16 = tid & 3u;
            const uint32_t gm = m0 + r;
            const bool pred = (gm < B);
            const uint8_t* gptr = x_data + (size_t)(pred ? gm : 0u) * k_half + (k0 >> 1) + (c16 << 4);
            gl_cp_async_ca_16(gl_smem_u32addr(&sm_a[stg][r][(c16 ^ ((r >> 1) & 3u)) << 4]), gptr, pred);
        }
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t idx = pass * 256u + tid;
            const uint32_t r = idx >> 2;
            const uint32_t c16 = idx & 3u;
            const uint32_t gn = n0 + r;
            const bool pred = (gn < n_out);
            const uint8_t* gptr = w_data + (size_t)(pred ? gn : 0u) * k_half + (k0 >> 1) + (c16 << 4);
            gl_cp_async_ca_16(gl_smem_u32addr(&sm_b[stg][r][(c16 ^ ((r >> 1) & 3u)) << 4]), gptr, pred);
        }
        gl_cp_async_commit();
    };

    auto load_scales = [&](uint32_t stg, uint32_t k0) {
        {
            const uint32_t r = tid >> 1;
            const uint32_t h = tid & 1u;
            const uint32_t gn = n0 + r;
            sm_sb[stg][r][h] = (gn < n_out)
                ? gl_clean_ue4m3(gl_ld_u32_coh(w_scales + (size_t)gn * k_sc + (k0 >> 4) + h * 4u))
                : 0u;
        }
        if (tid < 128u) {
            const uint32_t r = tid >> 1;
            const uint32_t h = tid & 1u;
            const uint32_t gm = m0 + r;
            sm_sa[stg][r][h] = (gm < B)
                ? gl_clean_ue4m3(gl_ld_u32_coh(x_scales + (size_t)gm * k_sc + (k0 >> 4) + h * 4u))
                : 0u;
        }
    };

    issue_stage(0u, 0u);
    load_scales(0u, 0u);
    gl_cp_async_wait_group<0>();
    __syncthreads();

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t cur = it & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (it + 1u) < n_iters;
        if (has_next) issue_stage(nxt, (it + 1u) << 7);

        const uint32_t sfa0 = ((t4 & 1u) == 0u) ? sm_sa[cur][ar0][0] : sm_sa[cur][ar1][0];
        uint32_t a0, a1, a2, a3;
        gl_ldmatrix_x4(a0, a1, a2, a3, gl_smem_u32addr(&sm_a[cur][a_row][(a_c16_hi ^ a_sw) << 4]));
#pragma unroll
        for (uint32_t np = 0u; np < 4u; ++np) {
            uint32_t b0, b1, b2, b3;
            gl_ldmatrix_x4(b0, b1, b2, b3, gl_smem_u32addr(&sm_b[cur][b_row_base + np * 16u][(b_c16_hi ^ b_sw) << 4]));
            const uint32_t sfb0 = sm_sb[cur][wn + np * 16u + group][0];
            const uint32_t sfb1 = sm_sb[cur][wn + np * 16u + 8u + group][0];
            gl_mma_m16n8k64_nvfp4(acc[2u * np + 0u][0], acc[2u * np + 0u][1], acc[2u * np + 0u][2], acc[2u * np + 0u][3], a0, a1, a2, a3, b0, b1, sfa0, sfb0);
            gl_mma_m16n8k64_nvfp4(acc[2u * np + 1u][0], acc[2u * np + 1u][1], acc[2u * np + 1u][2], acc[2u * np + 1u][3], a0, a1, a2, a3, b2, b3, sfa0, sfb1);
        }

        const uint32_t sfa1 = ((t4 & 1u) == 0u) ? sm_sa[cur][ar0][1] : sm_sa[cur][ar1][1];
        gl_ldmatrix_x4(a0, a1, a2, a3, gl_smem_u32addr(&sm_a[cur][a_row][((2u + a_c16_hi) ^ a_sw) << 4]));
#pragma unroll
        for (uint32_t np = 0u; np < 4u; ++np) {
            uint32_t b0, b1, b2, b3;
            gl_ldmatrix_x4(b0, b1, b2, b3, gl_smem_u32addr(&sm_b[cur][b_row_base + np * 16u][((2u + b_c16_hi) ^ b_sw) << 4]));
            const uint32_t sfb0 = sm_sb[cur][wn + np * 16u + group][1];
            const uint32_t sfb1 = sm_sb[cur][wn + np * 16u + 8u + group][1];
            gl_mma_m16n8k64_nvfp4(acc[2u * np + 0u][0], acc[2u * np + 0u][1], acc[2u * np + 0u][2], acc[2u * np + 0u][3], a0, a1, a2, a3, b0, b1, sfa1, sfb0);
            gl_mma_m16n8k64_nvfp4(acc[2u * np + 1u][0], acc[2u * np + 1u][1], acc[2u * np + 1u][2], acc[2u * np + 1u][3], a0, a1, a2, a3, b2, b3, sfa1, sfb1);
        }

        if (has_next) {
            load_scales(nxt, (it + 1u) << 7);
            gl_cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    const uint32_t stride = (out_stride != 0u) ? out_stride : n_out;
    const uint32_t gm0 = m0 + ar0;
    const uint32_t gm1 = m0 + ar1;
    const float sc0 = (gm0 < B) ? (gl_ld_f32_coh(x_s2 + gm0) * w_s2) : 0.0f;
    const float sc1 = (gm1 < B) ? (gl_ld_f32_coh(x_s2 + gm1) * w_s2) : 0.0f;
#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        const uint32_t gc0 = n0 + wn + nt * 8u + t4 * 2u;
        if (gm0 < B) {
            if (gc0 < n_out) out_f32[(size_t)gm0 * stride + gc0] = acc[nt][0] * sc0;
            if (gc0 + 1u < n_out) out_f32[(size_t)gm0 * stride + gc0 + 1u] = acc[nt][1] * sc0;
        }
        if (gm1 < B) {
            if (gc0 < n_out) out_f32[(size_t)gm1 * stride + gc0] = acc[nt][2] * sc1;
            if (gc0 + 1u < n_out) out_f32[(size_t)gm1 * stride + gc0 + 1u] = acc[nt][3] * sc1;
        }
    }
}

// ===========================================================================
// [9] k_gl_swiglu_quant_nvfp4: Fused SwiGLU(Gate|Up) -> out_f32 (+ optional NVFP4).
//     Input: gate_up_f32 [B, 2 * inter_size].
//     grid=(max_b, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_swiglu_quant_nvfp4(
    float* __restrict__ out_f32,
    uint8_t* __restrict__ out_data,
    uint8_t* __restrict__ out_scales,
    float* __restrict__ out_s2,
    const float* __restrict__ gate_up_f32,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t inter_size,
    uint32_t write_nvfp4
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.x;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* g_ptr = gate_up_f32 + (size_t)r * (2u * inter_size);
    const float* u_ptr = g_ptr + inter_size;
    float* y_ptr = out_f32 + (size_t)r * inter_size;

    __shared__ float s_wmax[8];
    float lmax = 0.0f;
    for (uint32_t i = tid * 4u; i < inter_size; i += 1024u) {
        const float4 g = *reinterpret_cast<const float4*>(g_ptr + i);
        const float4 u = *reinterpret_cast<const float4*>(u_ptr + i);
        const float4 y = make_float4(
            gl_silu(g.x) * u.x, gl_silu(g.y) * u.y, gl_silu(g.z) * u.z, gl_silu(g.w) * u.w
        );
        *reinterpret_cast<float4*>(y_ptr + i) = y;
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
    }

    if (!write_nvfp4) return;

    lmax = gl_warp_max(lmax);
    if (lane == 0u) s_wmax[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < 8u) ? s_wmax[lane] : 0.0f;
        m = gl_warp_max(m);
        if (lane == 0u) {
            float m_clamped = fmaxf(m, 1e-12f);
            s_wmax[0] = 2688.0f / m_clamped;
            out_s2[r] = m_clamped * (1.0f / 2688.0f);
        }
    }
    __syncthreads();

    const float inv_s2 = s_wmax[0];
    uint8_t* dst_d = out_data + (size_t)r * (inter_size >> 1);
    uint16_t* dst_s16 = reinterpret_cast<uint16_t*>(out_scales + (size_t)r * (inter_size >> 4));
    const uint32_t n_blk32 = inter_size >> 5;

    for (uint32_t blk = warp; blk < n_blk32; blk += 8u) {
        const float v = y_ptr[blk * 32u + lane] * inv_s2;
        const float amax = gl_block16_max(fabsf(v));
        const uint8_t s_u8 = (amax > 0.0f) ? gl_f32_to_ue4m3(amax * (1.0f / 6.0f)) : 0u;
        const float sc_q = __half2float(__low2half(gl_ue4m3x2_h2((uint16_t)s_u8)));
        const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        const float qv = v * inv_sc;
        const float q_hi = __shfl_down_sync(0xffffffffu, qv, 1);
        const uint32_t b0 = (uint32_t)gl_f32x2_to_e2m1x2(qv, q_hi);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 2);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 4);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 6);
        const uint32_t w0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 8);
        const uint32_t w2 = __shfl_down_sync(0xffffffffu, w0, 16);
        const uint32_t w3 = __shfl_down_sync(0xffffffffu, w0, 24);
        const uint32_t s_hi = __shfl_down_sync(0xffffffffu, (uint32_t)s_u8, 16);
        if (lane == 0u) {
            *reinterpret_cast<uint4*>(dst_d + blk * 16u) = make_uint4(w0, w1, w2, w3);
            dst_s16[blk] = (uint16_t)(((uint32_t)s_u8) | (s_hi << 8));
        }
    }
}

// ===========================================================================
// [10] k_gl_nvfp4_w4a16_gemm_b16: Exact W4A16 NVFP4 x FP16 HMMA.16816 GEMM (B <= 16).
//      Zero activation FP4 quantization — matches Meta's W4A16_NVFP4 recipe for
//      attention projections (q,k,v,gate,o) and all 5 DFlash-2 layers (including fc K=33280!).
//      Tile: BM=16, BN=16, BK=64, 4 warps Split-K (4 warps/CTA, 16 rows/CTA).
//      grid=(ceil(n_out/16), 1, 1), block=128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 6) k_gl_nvfp4_w4a16_gemm_b16(
    float* __restrict__ out_f32,
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t n_out,
    uint32_t k_in,
    float w_s2,
    uint32_t out_stride
) {
    const uint64_t pol = gl_l2_evict_first_policy();
    gl_pdl_wait();
    const uint32_t B = gl_ld_u32_coh(batch_ptr);
    const uint32_t m0 = blockIdx.x * 16u;
    if (B == 0u || m0 >= n_out) return;
    const uint32_t m_cnt = (B < 16u) ? B : 16u;

    __shared__ __half2 s_X[4][16][9];  // 4 warps x 16 rows x 16 halfs (padded stride 9 half2 = 36 B -> 2,304 B)
    __shared__ float s_red[4][16][16]; // 4,096 B Split-K reduction
    __shared__ float s_xsc[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t group = lane >> 2;
    const uint32_t t4 = lane & 3u;

    // Compute per-row max scale across k_in (avoid FP16 overflow on arbitrary activations)
    // Fast parallel pass: 16 rows mapped to tid & 15, stride 8 threads/row
    if (tid < 16u) s_xsc[tid] = 0.0f;
    __syncthreads();
    for (uint32_t r = warp; r < m_cnt; r += 4u) {
        const float* xr = x_f32 + (size_t)r * k_in;
        float mx = 0.0f;
        for (uint32_t c = lane * 4u; c < k_in; c += 128u) {
            float4 v = *reinterpret_cast<const float4*>(xr + c);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        mx = gl_warp_max(mx);
        if (lane == 0u) s_xsc[r] = (mx > 0.0f) ? mx : 1.0f;
    }
    __syncthreads();

    // Each warp handles 16-elem K-blocks strided by 4 warps (64 elems/iter across CTA).
    // Within each warp: A = W[16 rows, 16 cols] (m16k16), B = X[B <= 16 rows, 16 cols]^T (n16k16 -> two n8 tiles!).
    const uint32_t n_blk16 = k_in >> 4;
    const uint32_t k_half = k_in >> 1;
    const uint32_t k_sc = k_in >> 4;
    const uint32_t r0 = m0 + group;
    const uint32_t r1 = m0 + group + 8u;
    const bool v0 = (r0 < n_out);
    const bool v1 = (r1 < n_out);

    // HMMA m16n8k16: two N-tiles cover B=0..7 and B=8..15
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f; // rows (r0,r1), cols 0..7
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f; // rows (r0,r1), cols 8..15

    for (uint32_t blk = warp; blk < n_blk16; blk += 4u) {
        const uint32_t k0 = blk << 4;
        // Load X[0..m_cnt-1, k0..k0+15] into s_X[warp] normalized by s_xsc[r]
        // 32 lanes: 2 lanes per row (each loads 8 floats = 4 half2)
        const uint32_t xr_idx = lane >> 1;
        const uint32_t xhalf = (lane & 1u) * 8u;
        if (xr_idx < m_cnt) {
            const float inv = 1.0f / s_xsc[xr_idx];
            const float* xp = x_f32 + (size_t)xr_idx * k_in + k0 + xhalf;
            float4 va = *reinterpret_cast<const float4*>(xp);
            float4 vb = *reinterpret_cast<const float4*>(xp + 4u);
            const uint32_t h2_off = (lane & 1u) * 4u;
            s_X[warp][xr_idx][h2_off + 0u] = __floats2half2_rn(va.x * inv, va.y * inv);
            s_X[warp][xr_idx][h2_off + 1u] = __floats2half2_rn(va.z * inv, va.w * inv);
            s_X[warp][xr_idx][h2_off + 2u] = __floats2half2_rn(vb.x * inv, vb.y * inv);
            s_X[warp][xr_idx][h2_off + 3u] = __floats2half2_rn(vb.z * inv, vb.w * inv);
        } else {
            const uint32_t h2_off = (lane & 1u) * 4u;
            const __half2 z = __float2half2_rn(0.0f);
            s_X[warp][xr_idx][h2_off + 0u] = z;
            s_X[warp][xr_idx][h2_off + 1u] = z;
            s_X[warp][xr_idx][h2_off + 2u] = z;
            s_X[warp][xr_idx][h2_off + 3u] = z;
        }
        __syncwarp();

        // Dequantize W fragment for HMMA m16n8k16:
        // lane holds: a0 = W[r0, t4*2..t4*2+1], a1 = W[r1, t4*2..t4*2+1],
        //             a2 = W[r0, 8+t4*2..9+t4*2], a3 = W[r1, 8+t4*2..9+t4*2]
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (v0) {
            const uint2 w8 = *reinterpret_cast<const uint2*>(w_data + (size_t)r0 * k_half + (k0 >> 1));
            const uint8_t su = __ldg(w_scales + (size_t)r0 * k_sc + blk);
            const __half2 sh = __half2half2(__low2half(gl_ue4m3x2_h2((uint16_t)su)));
            uint32_t p_lo[4], p_hi[4];
            gl_e2m1x8_f16x2(w8.x, p_lo);
            gl_e2m1x8_f16x2(w8.y, p_hi);
            __half2 h_lo = __hmul2(*reinterpret_cast<const __half2*>(&p_lo[t4]), sh);
            __half2 h_hi = __hmul2(*reinterpret_cast<const __half2*>(&p_hi[t4]), sh);
            a0 = *reinterpret_cast<const uint32_t*>(&h_lo);
            a2 = *reinterpret_cast<const uint32_t*>(&h_hi);
        }
        if (v1) {
            const uint2 w8 = *reinterpret_cast<const uint2*>(w_data + (size_t)r1 * k_half + (k0 >> 1));
            const uint8_t su = __ldg(w_scales + (size_t)r1 * k_sc + blk);
            const __half2 sh = __half2half2(__low2half(gl_ue4m3x2_h2((uint16_t)su)));
            uint32_t p_lo[4], p_hi[4];
            gl_e2m1x8_f16x2(w8.x, p_lo);
            gl_e2m1x8_f16x2(w8.y, p_hi);
            __half2 h_lo = __hmul2(*reinterpret_cast<const __half2*>(&p_lo[t4]), sh);
            __half2 h_hi = __hmul2(*reinterpret_cast<const __half2*>(&p_hi[t4]), sh);
            a1 = *reinterpret_cast<const uint32_t*>(&h_lo);
            a3 = *reinterpret_cast<const uint32_t*>(&h_hi);
        }

        // B0 tile (batch rows 0..7): b0 = X[group, t4*2..t4*2+1], b1 = X[group, 8+t4*2..9+t4*2]
        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_X[warp][group][t4]);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_X[warp][group][4u + t4]);
        gl_hmma_m16n8k16_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);

        if (m_cnt > 8u) {
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_X[warp][group + 8u][t4]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_X[warp][group + 8u][4u + t4]);
            gl_hmma_m16n8k16_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
        }
    }

    // Store each warp's partial [16 rows x 16 batch cols] into s_red[warp][row][col]
    s_red[warp][group][t4 * 2u + 0u] = c00;
    s_red[warp][group][t4 * 2u + 1u] = c01;
    s_red[warp][group + 8u][t4 * 2u + 0u] = c02;
    s_red[warp][group + 8u][t4 * 2u + 1u] = c03;
    s_red[warp][group][8u + t4 * 2u + 0u] = c10;
    s_red[warp][group][8u + t4 * 2u + 1u] = c11;
    s_red[warp][group + 8u][8u + t4 * 2u + 0u] = c12;
    s_red[warp][group + 8u][8u + t4 * 2u + 1u] = c13;
    __syncthreads();

    // Reduce across 4 warps and write out_f32[col, m0 + row]
    const uint32_t stride = (out_stride != 0u) ? out_stride : n_out;
    for (uint32_t idx = tid; idx < 256u; idx += 128u) {
        const uint32_t row_l = idx >> 4; // 0..15
        const uint32_t col_b = idx & 15u; // 0..15
        const uint32_t gr = m0 + row_l;
        if (gr < n_out && col_b < m_cnt) {
            float sum = s_red[0][row_l][col_b] + s_red[1][row_l][col_b]
                      + s_red[2][row_l][col_b] + s_red[3][row_l][col_b];
            out_f32[(size_t)col_b * stride + gr] = sum * s_xsc[col_b] * w_s2;
        }
    }
    (void)pol;
}

// ===========================================================================
// [11] k_gl_qk_norm_rope_cache: Scaleless QK RMSNorm(eps=1e-5) + optional
//      NeoX RoPE (SWA layers only; NoPE on global layers) + BF16 KV store.
//      grid=(34, max_b, 1), block=128 (blocks 0..31 = Q heads, 32..33 = KV heads).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 8) k_gl_qk_norm_rope_cache(
    float* __restrict__ q_rot_out,
    uint16_t* __restrict__ kv_cache_layer,
    const float* __restrict__ qkvg_in,
    const uint32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ batch_ptr,
    const uint32_t* __restrict__ active_slot_ptr,
    uint64_t slot_kv_stride,
    uint32_t is_swa,
    uint32_t swa_window,
    float rope_inv_step,
    float eps
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.y;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t pos = gl_ld_u32_coh(pos_ptr) + r;
    const uint32_t slot = gl_ld_u32_coh(active_slot_ptr);
    const uint32_t h = blockIdx.x;
    const uint32_t d = threadIdx.x; // 0..127
    const float* row_in = qkvg_in + (size_t)r * GL_QKVG_DIM;

    __shared__ float s_vec[128];
    __shared__ float s_wsum[4];

    const uint32_t warp = d >> 5;
    const uint32_t lane = d & 31u;

    if (h < (uint32_t)GL_Q_HEADS) {
        const float val = row_in[h * GL_HD + d];
        s_vec[d] = val;
        float sq = gl_warp_sum(val * val);
        if (lane == 0u) s_wsum[warp] = sq;
        __syncthreads();
        const float tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
        const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
        const float qn = val * inv;
        s_vec[d] = qn;
        __syncthreads();

        float q_out = qn;
        if (is_swa) {
            const uint32_t half = d & 63u;
            const float inv_freq = __expf(-(float)(2u * half) * rope_inv_step);
            float sn, cs;
            __sincosf((float)pos * inv_freq, &sn, &cs);
            const float x0 = s_vec[half];
            const float x1 = s_vec[half + 64u];
            q_out = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }
        q_rot_out[(size_t)r * GL_Q_DIM + h * GL_HD + d] = q_out;
    } else {
        const uint32_t kvh = h - (uint32_t)GL_Q_HEADS; // 0..1
        const float kval = row_in[GL_Q_DIM + kvh * GL_HD + d];
        const float vval = row_in[GL_Q_DIM + GL_KV_DIM + kvh * GL_HD + d];
        s_vec[d] = kval;
        float sq = gl_warp_sum(kval * kval);
        if (lane == 0u) s_wsum[warp] = sq;
        __syncthreads();
        const float tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
        const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
        const float kn = kval * inv;
        s_vec[d] = kn;
        __syncthreads();

        float k_out = kn;
        if (is_swa) {
            const uint32_t half = d & 63u;
            const float inv_freq = __expf(-(float)(2u * half) * rope_inv_step);
            float sn, cs;
            __sincosf((float)pos * inv_freq, &sn, &cs);
            const float x0 = s_vec[half];
            const float x1 = s_vec[half + 64u];
            k_out = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }
        const uint32_t cache_pos = is_swa ? (pos % swa_window) : pos;
        uint16_t* kv_dst = reinterpret_cast<uint16_t*>(
            reinterpret_cast<uint8_t*>(kv_cache_layer) + (uint64_t)slot * slot_kv_stride
        ) + (size_t)cache_pos * GL_KV_ROW_BF16;
        kv_dst[kvh * GL_HD + d] = gl_f32_to_bf16_rn(k_out);
        kv_dst[GL_KV_DIM + kvh * GL_HD + d] = gl_f32_to_bf16_rn(vval);
    }
}

// ===========================================================================
// [12] k_gl_gqa_decode_splitk: Split-K GQA decode/verify (B <= 16, Q=32, KV=2, hd=128).
//      Handles both SWA-2048 ring and Global causal KV cache.
//      grid=(32, num_splits, max_b), block=128 (4 warps per head-split).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 6) k_gl_gqa_decode_splitk(
    float* __restrict__ partial_out,
    const float* __restrict__ q_rot,
    const uint16_t* __restrict__ kv_cache_layer,
    const uint32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ batch_ptr,
    const uint32_t* __restrict__ active_slot_ptr,
    uint64_t slot_kv_stride,
    uint32_t is_swa,
    uint32_t swa_window,
    uint32_t num_splits,
    float attn_scale
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.z;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t qh = blockIdx.x;
    const uint32_t sp = blockIdx.y;
    const uint32_t kvh = qh >> 4; // 32 Q / 2 KV = 16 Q per KV head
    const uint32_t q_pos = gl_ld_u32_coh(pos_ptr) + r;
    const uint32_t slot = gl_ld_u32_coh(active_slot_ptr);

    const uint32_t start_t = (is_swa && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
    const uint32_t end_t = q_pos + 1u;
    const uint32_t total_t = end_t - start_t;

    const uint32_t chunk = (total_t + num_splits - 1u) / num_splits;
    const uint32_t t0 = start_t + sp * chunk;
    const uint32_t t1 = (t0 + chunk < end_t) ? (t0 + chunk) : end_t;

    float* p_dst = partial_out + (((size_t)r * GL_Q_HEADS + qh) * num_splits + sp) * 130u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    if (t0 >= t1) {
        if (tid < 128u) p_dst[tid] = 0.0f;
        if (tid == 0u) { p_dst[128] = -1e30f; p_dst[129] = 0.0f; }
        return;
    }

    const uint16_t* kv_base = reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const uint8_t*>(kv_cache_layer) + (uint64_t)slot * slot_kv_stride
    );
    const float* qp = q_rot + (size_t)r * GL_Q_DIM + qh * GL_HD;

    // Each warp holds 4 dims per lane (32 * 4 = 128 dims!)
    float q4[4];
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) q4[j] = qp[lane * 4u + j] * attn_scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint32_t t = t0 + warp; t < t1; t += 4u) {
        const uint32_t cpos = is_swa ? (t % swa_window) : t;
        const uint16_t* k_row = kv_base + (size_t)cpos * GL_KV_ROW_BF16 + kvh * GL_HD;
        const uint16_t* v_row = kv_base + (size_t)cpos * GL_KV_ROW_BF16 + GL_KV_DIM + kvh * GL_HD;

        const uint2 kb = *reinterpret_cast<const uint2*>(k_row + lane * 4u);
        float dot = q4[0] * gl_bf16_to_f32((uint16_t)(kb.x & 0xFFFFu))
                  + q4[1] * gl_bf16_to_f32((uint16_t)(kb.x >> 16))
                  + q4[2] * gl_bf16_to_f32((uint16_t)(kb.y & 0xFFFFu))
                  + q4[3] * gl_bf16_to_f32((uint16_t)(kb.y >> 16));
        dot = gl_warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const uint2 vb = *reinterpret_cast<const uint2*>(v_row + lane * 4u);
        o4[0] = o4[0] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.x & 0xFFFFu));
        o4[1] = o4[1] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.x >> 16));
        o4[2] = o4[2] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.y & 0xFFFFu));
        o4[3] = o4[3] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.y >> 16));
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    if (lane == 0u) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    s_o[warp][lane * 4u + 0u] = o4[0];
    s_o[warp][lane * 4u + 1u] = o4[1];
    s_o[warp][lane * 4u + 2u] = o4[2];
    s_o[warp][lane * 4u + 3u] = o4[3];
    __syncthreads();

    float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - mg) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - mg) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - mg) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - mg) : 0.0f;
    float lg = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;

    p_dst[tid] = s_o[0][tid] * w0 + s_o[1][tid] * w1 + s_o[2][tid] * w2 + s_o[3][tid] * w3;
    if (tid == 0u) {
        p_dst[128] = mg;
        p_dst[129] = lg;
    }
}

// ===========================================================================
// [13] k_gl_gqa_reduce_gate: Reduce Split-K partials + fused sigmoid(Gate) multiply!
//      grid=(32, max_b, 1), block=128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 8) k_gl_gqa_reduce_gate(
    float* __restrict__ attn_out,
    const float* __restrict__ partial_in,
    const float* __restrict__ qkvg_in,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t num_splits,
    uint32_t _pad
) {
    (void)_pad;
    gl_pdl_wait();
    const uint32_t r = blockIdx.y;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t qh = blockIdx.x;
    const uint32_t d = threadIdx.x;
    const float* p_base = partial_in + ((size_t)r * GL_Q_HEADS + qh) * num_splits * 130u;

    float mg = -1e30f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        mg = fmaxf(mg, p_base[s * 130u + 128u]);
    }
    float acc = 0.0f;
    float lg = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        const float ls = p_base[s * 130u + 129u];
        if (ls > 0.0f) {
            const float w = __expf(p_base[s * 130u + 128u] - mg);
            acc += p_base[s * 130u + d] * w;
            lg += ls * w;
        }
    }
    const float out_v = (lg > 0.0f) ? (acc / lg) : 0.0f;
    const float gate = qkvg_in[(size_t)r * GL_QKVG_DIM + GL_Q_DIM + 2 * GL_KV_DIM + qh * GL_HD + d];
    attn_out[(size_t)r * GL_Q_DIM + qh * GL_HD + d] = out_v * gl_sigmoid(gate);
}

// ===========================================================================
// [14] k_gl_gqa_prefill: Prefill causal/SWA GQA + fused sigmoid(Gate).
//      grid=(32, max_b, 1), block=128 (1 CTA per (head, query_row)).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 6) k_gl_gqa_prefill(
    float* __restrict__ attn_out,
    const float* __restrict__ q_rot,
    const uint16_t* __restrict__ kv_cache_layer,
    const float* __restrict__ qkvg_in,
    const uint32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ batch_ptr,
    const uint32_t* __restrict__ active_slot_ptr,
    uint64_t slot_kv_stride,
    uint32_t is_swa,
    uint32_t swa_window,
    float attn_scale,
    uint32_t _pad
) {
    (void)_pad;
    gl_pdl_wait();
    const uint32_t r = blockIdx.y;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t qh = blockIdx.x;
    const uint32_t kvh = qh >> 4;
    const uint32_t q_pos = gl_ld_u32_coh(pos_ptr) + r;
    const uint32_t slot = gl_ld_u32_coh(active_slot_ptr);

    const uint32_t start_t = (is_swa && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
    const uint32_t end_t = q_pos + 1u;

    const uint16_t* kv_base = reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const uint8_t*>(kv_cache_layer) + (uint64_t)slot * slot_kv_stride
    );
    const float* qp = q_rot + (size_t)r * GL_Q_DIM + qh * GL_HD;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float q4[4];
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) q4[j] = qp[lane * 4u + j] * attn_scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint32_t t = start_t + warp; t < end_t; t += 4u) {
        const uint32_t cpos = is_swa ? (t % swa_window) : t;
        const uint16_t* k_row = kv_base + (size_t)cpos * GL_KV_ROW_BF16 + kvh * GL_HD;
        const uint16_t* v_row = kv_base + (size_t)cpos * GL_KV_ROW_BF16 + GL_KV_DIM + kvh * GL_HD;

        const uint2 kb = *reinterpret_cast<const uint2*>(k_row + lane * 4u);
        float dot = q4[0] * gl_bf16_to_f32((uint16_t)(kb.x & 0xFFFFu))
                  + q4[1] * gl_bf16_to_f32((uint16_t)(kb.x >> 16))
                  + q4[2] * gl_bf16_to_f32((uint16_t)(kb.y & 0xFFFFu))
                  + q4[3] * gl_bf16_to_f32((uint16_t)(kb.y >> 16));
        dot = gl_warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const uint2 vb = *reinterpret_cast<const uint2*>(v_row + lane * 4u);
        o4[0] = o4[0] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.x & 0xFFFFu));
        o4[1] = o4[1] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.x >> 16));
        o4[2] = o4[2] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.y & 0xFFFFu));
        o4[3] = o4[3] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.y >> 16));
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    if (lane == 0u) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    s_o[warp][lane * 4u + 0u] = o4[0];
    s_o[warp][lane * 4u + 1u] = o4[1];
    s_o[warp][lane * 4u + 2u] = o4[2];
    s_o[warp][lane * 4u + 3u] = o4[3];
    __syncthreads();

    float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - mg) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - mg) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - mg) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - mg) : 0.0f;
    float lg = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float out_v = (lg > 0.0f) ? ((s_o[0][tid] * w0 + s_o[1][tid] * w1 + s_o[2][tid] * w2 + s_o[3][tid] * w3) / lg) : 0.0f;
    const float gate = qkvg_in[(size_t)r * GL_QKVG_DIM + GL_Q_DIM + 2 * GL_KV_DIM + qh * GL_HD + tid];
    attn_out[(size_t)r * GL_Q_DIM + qh * GL_HD + tid] = out_v * gl_sigmoid(gate);
}

// ===========================================================================
// [15] k_gl_mb_qk_norm_rope_cache: Multi-batch QK-norm + RoPE + per-slot KV store.
//      grid=(34, 8, 1), block=128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 8) k_gl_mb_qk_norm_rope_cache(
    float* __restrict__ q_rot_out,
    uint16_t* __restrict__ kv_cache_layer,
    const float* __restrict__ qkvg_in,
    const uint32_t* __restrict__ slot_ids_ptr,
    const uint32_t* __restrict__ slot_pos_ptr,
    const uint32_t* __restrict__ batch_ptr,
    uint64_t slot_kv_stride,
    uint32_t is_swa,
    uint32_t swa_window,
    float rope_inv_step,
    float eps
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.y;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t slot = gl_ld_u32_coh(slot_ids_ptr + r);
    const uint32_t pos = gl_ld_u32_coh(slot_pos_ptr + r);
    const uint32_t h = blockIdx.x;
    const uint32_t d = threadIdx.x;
    const float* row_in = qkvg_in + (size_t)r * GL_QKVG_DIM;

    __shared__ float s_vec[128];
    __shared__ float s_wsum[4];
    const uint32_t warp = d >> 5;
    const uint32_t lane = d & 31u;

    if (h < (uint32_t)GL_Q_HEADS) {
        const float val = row_in[h * GL_HD + d];
        float sq = gl_warp_sum(val * val);
        if (lane == 0u) s_wsum[warp] = sq;
        __syncthreads();
        const float inv = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) * (1.0f / 128.0f) + eps);
        const float qn = val * inv;
        s_vec[d] = qn;
        __syncthreads();
        float q_out = qn;
        if (is_swa) {
            const uint32_t half = d & 63u;
            const float inv_freq = __expf(-(float)(2u * half) * rope_inv_step);
            float sn, cs;
            __sincosf((float)pos * inv_freq, &sn, &cs);
            const float x0 = s_vec[half], x1 = s_vec[half + 64u];
            q_out = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }
        q_rot_out[(size_t)r * GL_Q_DIM + h * GL_HD + d] = q_out;
    } else {
        const uint32_t kvh = h - (uint32_t)GL_Q_HEADS;
        const float kval = row_in[GL_Q_DIM + kvh * GL_HD + d];
        const float vval = row_in[GL_Q_DIM + GL_KV_DIM + kvh * GL_HD + d];
        float sq = gl_warp_sum(kval * kval);
        if (lane == 0u) s_wsum[warp] = sq;
        __syncthreads();
        const float inv = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) * (1.0f / 128.0f) + eps);
        const float kn = kval * inv;
        s_vec[d] = kn;
        __syncthreads();
        float k_out = kn;
        if (is_swa) {
            const uint32_t half = d & 63u;
            const float inv_freq = __expf(-(float)(2u * half) * rope_inv_step);
            float sn, cs;
            __sincosf((float)pos * inv_freq, &sn, &cs);
            const float x0 = s_vec[half], x1 = s_vec[half + 64u];
            k_out = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }
        const uint32_t cache_pos = is_swa ? (pos % swa_window) : pos;
        uint16_t* kv_dst = reinterpret_cast<uint16_t*>(
            reinterpret_cast<uint8_t*>(kv_cache_layer) + (uint64_t)slot * slot_kv_stride
        ) + (size_t)cache_pos * GL_KV_ROW_BF16;
        kv_dst[kvh * GL_HD + d] = gl_f32_to_bf16_rn(k_out);
        kv_dst[GL_KV_DIM + kvh * GL_HD + d] = gl_f32_to_bf16_rn(vval);
    }
}

// ===========================================================================
// [16] k_gl_mb_gqa_decode: Multi-batch per-slot GQA + fused sigmoid(Gate).
//      grid=(32, 8, 1), block=128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 6) k_gl_mb_gqa_decode(
    float* __restrict__ attn_out,
    const float* __restrict__ q_rot,
    const uint16_t* __restrict__ kv_cache_layer,
    const float* __restrict__ qkvg_in,
    const uint32_t* __restrict__ slot_ids_ptr,
    const uint32_t* __restrict__ slot_pos_ptr,
    const uint32_t* __restrict__ batch_ptr,
    uint64_t slot_kv_stride,
    uint32_t is_swa,
    uint32_t swa_window,
    float attn_scale,
    uint32_t _pad
) {
    (void)_pad;
    gl_pdl_wait();
    const uint32_t r = blockIdx.y;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t slot = gl_ld_u32_coh(slot_ids_ptr + r);
    const uint32_t q_pos = gl_ld_u32_coh(slot_pos_ptr + r);
    const uint32_t qh = blockIdx.x;
    const uint32_t kvh = qh >> 4;
    const uint32_t start_t = (is_swa && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
    const uint32_t end_t = q_pos + 1u;

    const uint16_t* kv_base = reinterpret_cast<const uint16_t*>(
        reinterpret_cast<const uint8_t*>(kv_cache_layer) + (uint64_t)slot * slot_kv_stride
    );
    const float* qp = q_rot + (size_t)r * GL_Q_DIM + qh * GL_HD;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float q4[4];
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) q4[j] = qp[lane * 4u + j] * attn_scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (uint32_t t = start_t + warp; t < end_t; t += 4u) {
        const uint32_t cpos = is_swa ? (t % swa_window) : t;
        const uint16_t* k_row = kv_base + (size_t)cpos * GL_KV_ROW_BF16 + kvh * GL_HD;
        const uint16_t* v_row = kv_base + (size_t)cpos * GL_KV_ROW_BF16 + GL_KV_DIM + kvh * GL_HD;

        const uint2 kb = *reinterpret_cast<const uint2*>(k_row + lane * 4u);
        float dot = q4[0] * gl_bf16_to_f32((uint16_t)(kb.x & 0xFFFFu))
                  + q4[1] * gl_bf16_to_f32((uint16_t)(kb.x >> 16))
                  + q4[2] * gl_bf16_to_f32((uint16_t)(kb.y & 0xFFFFu))
                  + q4[3] * gl_bf16_to_f32((uint16_t)(kb.y >> 16));
        dot = gl_warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const uint2 vb = *reinterpret_cast<const uint2*>(v_row + lane * 4u);
        o4[0] = o4[0] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.x & 0xFFFFu));
        o4[1] = o4[1] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.x >> 16));
        o4[2] = o4[2] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.y & 0xFFFFu));
        o4[3] = o4[3] * alpha + p * gl_bf16_to_f32((uint16_t)(vb.y >> 16));
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    if (lane == 0u) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    s_o[warp][lane * 4u + 0u] = o4[0];
    s_o[warp][lane * 4u + 1u] = o4[1];
    s_o[warp][lane * 4u + 2u] = o4[2];
    s_o[warp][lane * 4u + 3u] = o4[3];
    __syncthreads();

    float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - mg) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - mg) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - mg) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - mg) : 0.0f;
    float lg = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float out_v = (lg > 0.0f) ? ((s_o[0][tid] * w0 + s_o[1][tid] * w1 + s_o[2][tid] * w2 + s_o[3][tid] * w3) / lg) : 0.0f;
    const float gate = qkvg_in[(size_t)r * GL_QKVG_DIM + GL_Q_DIM + 2 * GL_KV_DIM + qh * GL_HD + tid];
    attn_out[(size_t)r * GL_Q_DIM + qh * GL_HD + tid] = out_v * gl_sigmoid(gate);
}

// ===========================================================================
// [17] k_gl_lm_head_sample1_nvfp4: Exact W4A16 NVFP4 lm_head Stage-1 (B=1..16).
//      Samples the last `sample_cnt` rows of `x_f32[batch - sample_cnt .. batch]`
//      with output_multiplier + tanh softcap(20.0) + optional Gumbel-max sampling.
//      grid=(grid_x, max_sample_cnt, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 3) k_gl_lm_head_sample1_nvfp4(
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_ids,
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    const uint32_t* __restrict__ batch_ptr,
    const uint32_t* __restrict__ sample_cnt_ptr,
    const float* __restrict__ inv_temp_ptr,
    const uint64_t* __restrict__ seed_ptr,
    float w_s2,
    float out_mult,
    float softcap,
    uint32_t vocab_size,
    uint32_t hidden_size,
    uint32_t grid_x
) {
    const uint64_t pol = gl_l2_evict_first_policy();
    gl_pdl_wait();
    const uint32_t s_idx = blockIdx.y;
    const uint32_t scnt = gl_ld_u32_coh(sample_cnt_ptr);
    if (s_idx >= scnt) return;
    const uint32_t B = gl_ld_u32_coh(batch_ptr);
    const uint32_t row_in = (B >= scnt) ? (B - scnt + s_idx) : s_idx;

    __shared__ __align__(16) uint32_t s_xh2[3328]; // 13,312 B (exact for H=6656!)
    __shared__ float s_wmax[8];
    __shared__ float s_xsc;
    __shared__ float s_best_v[8];
    __shared__ uint32_t s_best_i[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xr = x_f32 + (size_t)row_in * hidden_size;

    float lmax = 0.0f;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lmax = gl_warp_max(lmax);
    if (lane == 0u) s_wmax[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < 8u) ? s_wmax[lane] : 0.0f;
        m = gl_warp_max(m);
        if (lane == 0u) s_xsc = (m > 0.0f) ? m : 1.0f;
    }
    __syncthreads();
    const float xsc = s_xsc;
    const float inv_xsc = 1.0f / xsc;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const __half2 h0 = __floats2half2_rn(v.x * inv_xsc, v.y * inv_xsc);
        const __half2 h1 = __floats2half2_rn(v.z * inv_xsc, v.w * inv_xsc);
        s_xh2[i >> 1] = *reinterpret_cast<const uint32_t*>(&h0);
        s_xh2[(i >> 1) + 1u] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();

    const float inv_temp = gl_ld_f32_coh(inv_temp_ptr);
    const uint64_t seed = gl_ld_u64_coh(seed_ptr) ^ ((uint64_t)s_idx * 0x517CC1B727220A95ULL);
    const uint32_t n_blk32 = hidden_size >> 5;
    const uint32_t row_stride = grid_x * 8u;
    const float out_scale = xsc * w_s2;

    float best_v = -1e30f;
    uint32_t best_i = 0u;
    bool has_nan = false;

    for (uint32_t row = blockIdx.x * 8u + warp; row < vocab_size; row += row_stride) {
        const uint4* wp = reinterpret_cast<const uint4*>(w_data + (size_t)row * (hidden_size >> 1));
        const uint16_t* sp16 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)row * (hidden_size >> 4));
        float acc = 0.0f;
        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
            const uint4 w16 = gl_ld_v4_evict(wp + blk, pol);
            const uint16_t s2 = __ldg(sp16 + blk);
            const float2 sf = __half22float2(gl_ue4m3x2_h2(s2));
            const uint4* xh4 = reinterpret_cast<const uint4*>(s_xh2 + blk * 16u);
            uint32_t p[4];

            __half2 d_lo = __float2half2_rn(0.0f);
            gl_e2m1x8_f16x2(w16.x, p);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[0].x), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[0].y), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[0].z), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[0].w), d_lo);
            gl_e2m1x8_f16x2(w16.y, p);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[1].x), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[1].y), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[1].z), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[1].w), d_lo);
            float2 fl = __half22float2(d_lo);

            __half2 d_hi = __float2half2_rn(0.0f);
            gl_e2m1x8_f16x2(w16.z, p);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[2].x), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[2].y), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[2].z), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[2].w), d_hi);
            gl_e2m1x8_f16x2(w16.w, p);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[3].x), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[3].y), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[3].z), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[3].w), d_hi);
            float2 fh = __half22float2(d_hi);

            acc = fmaf(sf.x, fl.x + fl.y, fmaf(sf.y, fh.x + fh.y, acc));
        }
        acc = gl_warp_sum(acc) * out_scale;
        if (lane == 0u) {
            if (!isfinite(acc)) {
                has_nan = true;
            } else {
                float logit = gl_softcap_logit(acc, out_mult, softcap);
                if (inv_temp > 0.0f) logit = logit * inv_temp + gl_gumbel_noise(seed, row);
                if (logit > best_v) { best_v = logit; best_i = row; }
            }
        }
    }

    if (lane == 0u) {
        s_best_v[warp] = has_nan ? 1e38f : best_v;
        s_best_i[warp] = has_nan ? 0x80000000u : best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = s_best_v[0];
        uint32_t bi = s_best_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_best_i[w] == 0x80000000u) { bv = 1e38f; bi = 0x80000000u; break; }
            if (s_best_v[w] > bv) { bv = s_best_v[w]; bi = s_best_i[w]; }
        }
        out_vals[(size_t)s_idx * grid_x + blockIdx.x] = bv;
        out_ids[(size_t)s_idx * grid_x + blockIdx.x] = bi;
    }
}

// ===========================================================================
// [18] k_gl_lm_head_sample2: Stage-2 reduction across grid_x CTAs.
//      grid=(max_sample_cnt, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_lm_head_sample2(
    uint32_t* __restrict__ out_tok,
    const float* __restrict__ in_vals,
    const uint32_t* __restrict__ in_ids,
    const uint32_t* __restrict__ sample_cnt_ptr,
    uint32_t grid_x,
    uint32_t _pad
) {
    (void)_pad;
    gl_pdl_wait();
    const uint32_t s_idx = blockIdx.x;
    if (s_idx >= gl_ld_u32_coh(sample_cnt_ptr)) return;

    const float* vp = in_vals + (size_t)s_idx * grid_x;
    const uint32_t* ip = in_ids + (size_t)s_idx * grid_x;

    float bv = -1e30f;
    uint32_t bi = 0u;
    for (uint32_t i = threadIdx.x; i < grid_x; i += 256u) {
        const float v = vp[i];
        const uint32_t id = ip[i];
        if (id == 0x80000000u) { bv = 1e38f; bi = 0x80000000u; break; }
        if (v > bv) { bv = v; bi = id; }
    }

    __shared__ float s_v[256];
    __shared__ uint32_t s_i[256];
    s_v[threadIdx.x] = bv;
    s_i[threadIdx.x] = bi;
    __syncthreads();

    for (uint32_t step = 128u; step > 0u; step >>= 1) {
        if (threadIdx.x < step) {
            if (s_i[threadIdx.x + step] == 0x80000000u) {
                s_v[threadIdx.x] = 1e38f;
                s_i[threadIdx.x] = 0x80000000u;
            } else if (s_i[threadIdx.x] != 0x80000000u && s_v[threadIdx.x + step] > s_v[threadIdx.x]) {
                s_v[threadIdx.x] = s_v[threadIdx.x + step];
                s_i[threadIdx.x] = s_i[threadIdx.x + step];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) out_tok[s_idx] = s_i[0];
}

// ===========================================================================
// [19] k_gl_mb_lm_head_sample1_nvfp4: Multi-batch per-slot W4A16 lm_head Stage-1.
//      grid=(grid_x, 8, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 3) k_gl_mb_lm_head_sample1_nvfp4(
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_ids,
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    const uint32_t* __restrict__ batch_ptr,
    const float* __restrict__ inv_temp_arr,
    const uint64_t* __restrict__ seed_arr,
    float w_s2,
    float out_mult,
    float softcap,
    uint32_t vocab_size,
    uint32_t hidden_size,
    uint32_t grid_x
) {
    const uint64_t pol = gl_l2_evict_first_policy();
    gl_pdl_wait();
    const uint32_t r = blockIdx.y;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    __shared__ __align__(16) uint32_t s_xh2[3328];
    __shared__ float s_wmax[8];
    __shared__ float s_xsc;
    __shared__ float s_best_v[8];
    __shared__ uint32_t s_best_i[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xr = x_f32 + (size_t)r * hidden_size;

    float lmax = 0.0f;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lmax = gl_warp_max(lmax);
    if (lane == 0u) s_wmax[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < 8u) ? s_wmax[lane] : 0.0f;
        m = gl_warp_max(m);
        if (lane == 0u) s_xsc = (m > 0.0f) ? m : 1.0f;
    }
    __syncthreads();
    const float xsc = s_xsc;
    const float inv_xsc = 1.0f / xsc;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const __half2 h0 = __floats2half2_rn(v.x * inv_xsc, v.y * inv_xsc);
        const __half2 h1 = __floats2half2_rn(v.z * inv_xsc, v.w * inv_xsc);
        s_xh2[i >> 1] = *reinterpret_cast<const uint32_t*>(&h0);
        s_xh2[(i >> 1) + 1u] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();

    const float inv_temp = gl_ld_f32_coh(inv_temp_arr + r);
    const uint64_t seed = gl_ld_u64_coh(seed_arr + r);
    const uint32_t n_blk32 = hidden_size >> 5;
    const uint32_t row_stride = grid_x * 8u;
    const float out_scale = xsc * w_s2;

    float best_v = -1e30f;
    uint32_t best_i = 0u;
    bool has_nan = false;

    for (uint32_t row = blockIdx.x * 8u + warp; row < vocab_size; row += row_stride) {
        const uint4* wp = reinterpret_cast<const uint4*>(w_data + (size_t)row * (hidden_size >> 1));
        const uint16_t* sp16 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)row * (hidden_size >> 4));
        float acc = 0.0f;
        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
            const uint4 w16 = gl_ld_v4_evict(wp + blk, pol);
            const uint16_t s2 = __ldg(sp16 + blk);
            const float2 sf = __half22float2(gl_ue4m3x2_h2(s2));
            const uint4* xh4 = reinterpret_cast<const uint4*>(s_xh2 + blk * 16u);
            uint32_t p[4];

            __half2 d_lo = __float2half2_rn(0.0f);
            gl_e2m1x8_f16x2(w16.x, p);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[0].x), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[0].y), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[0].z), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[0].w), d_lo);
            gl_e2m1x8_f16x2(w16.y, p);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[1].x), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[1].y), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[1].z), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[1].w), d_lo);
            float2 fl = __half22float2(d_lo);

            __half2 d_hi = __float2half2_rn(0.0f);
            gl_e2m1x8_f16x2(w16.z, p);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[2].x), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[2].y), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[2].z), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[2].w), d_hi);
            gl_e2m1x8_f16x2(w16.w, p);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[3].x), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[3].y), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[3].z), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[3].w), d_hi);
            float2 fh = __half22float2(d_hi);

            acc = fmaf(sf.x, fl.x + fl.y, fmaf(sf.y, fh.x + fh.y, acc));
        }
        acc = gl_warp_sum(acc) * out_scale;
        if (lane == 0u) {
            if (!isfinite(acc)) {
                has_nan = true;
            } else {
                float logit = gl_softcap_logit(acc, out_mult, softcap);
                if (inv_temp > 0.0f) logit = logit * inv_temp + gl_gumbel_noise(seed, row);
                if (logit > best_v) { best_v = logit; best_i = row; }
            }
        }
    }

    if (lane == 0u) {
        s_best_v[warp] = has_nan ? 1e38f : best_v;
        s_best_i[warp] = has_nan ? 0x80000000u : best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = s_best_v[0];
        uint32_t bi = s_best_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_best_i[w] == 0x80000000u) { bv = 1e38f; bi = 0x80000000u; break; }
            if (s_best_v[w] > bv) { bv = s_best_v[w]; bi = s_best_i[w]; }
        }
        out_vals[(size_t)r * grid_x + blockIdx.x] = bv;
        out_ids[(size_t)r * grid_x + blockIdx.x] = bi;
    }
}

// ===========================================================================
// [20] k_gl_df_init_block: Populate DF_X[0..15] from RAW un-normed NVFP4 embed_tokens
//      (row 0 = *anchor_ptr, rows 1..15 = mask_token_id 201818).
//      grid=(16, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_df_init_block(
    float* __restrict__ x_out,
    const uint32_t* __restrict__ anchor_ptr,
    const uint8_t* __restrict__ embed_data,
    const uint8_t* __restrict__ embed_scales,
    float embed_s2,
    uint32_t mask_token_id,
    uint32_t hidden_size,
    uint32_t block_size
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.x;
    if (r >= block_size) return;

    const uint32_t tok = (r == 0u) ? gl_ld_u32_coh(anchor_ptr) : mask_token_id;
    const uint32_t tid = threadIdx.x;
    const uint8_t* row_d = embed_data + (size_t)tok * (hidden_size >> 1);
    const uint8_t* row_s = embed_scales + (size_t)tok * (hidden_size >> 4);
    float* dst = x_out + (size_t)r * hidden_size;
    const uint32_t n_blk16 = hidden_size >> 4;

    for (uint32_t blk = tid; blk < n_blk16; blk += 256u) {
        const uint2 w8 = *reinterpret_cast<const uint2*>(row_d + blk * 8u);
        const uint8_t s_u8 = __ldg(row_s + blk);
        const float sc = __half2float(__low2half(gl_ue4m3x2_h2((uint16_t)s_u8))) * embed_s2;

        uint32_t p0[4], p1[4];
        gl_e2m1x8_f16x2(w8.x, p0);
        gl_e2m1x8_f16x2(w8.y, p1);
        float* dptr = dst + blk * 16u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&p0[j]));
            dptr[2 * j + 0] = f.x * sc;
            dptr[2 * j + 1] = f.y * sc;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(*reinterpret_cast<const __half2*>(&p1[j]));
            dptr[8 + 2 * j + 0] = f.x * sc;
            dptr[8 + 2 * j + 1] = f.y * sc;
        }
    }
}

// ===========================================================================
// [21] k_gl_df_conv2_proj_pre: Dynamic 2-tap group-16 DFlash-2 pre-conv.
//      Computes coeff[r, 0..1663] = proj_bf16[1664, 6656] * x_in[r] and applies
//      side-0 causal 2-tap conv across block positions r=0..15:
//      conv_out[r, c] = (base[0,0,c] + coeff[r,0,0,g]) * x[r,c]
//                     + (r > 0 ? (base[0,1,c] + coeff[r,0,1,g]) * x[r-1,c] : 0).
//      grid=(416, 1, 1), block=256 (1 CTA per channel group of 16 channels; 4 warps compute 4 coeffs x 16 rows).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_df_conv2_proj_pre(
    float* __restrict__ conv_out,
    float* __restrict__ coeff_out,
    const float* __restrict__ x_in,
    const uint16_t* __restrict__ proj_bf16,
    const uint16_t* __restrict__ base_bf16,
    uint32_t hidden_size,
    uint32_t block_size
) {
    gl_pdl_wait();
    const uint32_t g = blockIdx.x; // 0..415 (group of 16 channels)
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // 4 coeff rows for group g: side in {0,1}, tap in {0,1} -> row = (side*2 + tap) * 416 + g
    // 8 warps process 2 (side,tap) rows x 4 batch-rows each -> all 16 rows x 4 coeffs!
    __shared__ float s_coeff[16][4]; // [r][side*2 + tap]

    for (uint32_t idx = warp; idx < block_size * 4u; idx += 8u) {
        const uint32_t r = idx >> 2;
        const uint32_t st = idx & 3u;
        const uint32_t proj_row = st * (uint32_t)DF_CONV_GROUPS + g;
        const uint16_t* wp = proj_bf16 + (size_t)proj_row * hidden_size;
        const float* xr = x_in + (size_t)r * hidden_size;

        float acc = 0.0f;
        for (uint32_t k = lane * 4u; k < hidden_size; k += 128u) {
            const float4 xv = *reinterpret_cast<const float4*>(xr + k);
            const uint2 wb = *reinterpret_cast<const uint2*>(wp + k);
            acc += xv.x * gl_bf16_to_f32((uint16_t)(wb.x & 0xFFFFu))
                 + xv.y * gl_bf16_to_f32((uint16_t)(wb.x >> 16))
                 + xv.z * gl_bf16_to_f32((uint16_t)(wb.y & 0xFFFFu))
                 + xv.w * gl_bf16_to_f32((uint16_t)(wb.y >> 16));
        }
        acc = gl_warp_sum(acc);
        if (lane == 0u) {
            s_coeff[r][st] = acc;
            coeff_out[(size_t)r * DF_CONV_PROJ_DIM + proj_row] = acc;
        }
    }
    __syncthreads();

    // Apply side=0 2-tap conv for all 16 rows x 16 channels in group g (256 threads = 16x16 exact!)
    const uint32_t r = tid >> 4;
    const uint32_t ch_l = tid & 15u;
    if (r < block_size) {
        const uint32_t c = g * 16u + ch_l;
        const float b0 = gl_bf16_to_f32(__ldg(base_bf16 + c));
        const float b1 = gl_bf16_to_f32(__ldg(base_bf16 + hidden_size + c));
        const float w0 = b0 + s_coeff[r][0];
        const float w1 = b1 + s_coeff[r][1];
        float out = w0 * x_in[(size_t)r * hidden_size + c];
        if (r > 0u) out += w1 * x_in[(size_t)(r - 1u) * hidden_size + c];
        conv_out[(size_t)r * hidden_size + c] = out;
    }
}

// ===========================================================================
// [22] k_gl_df_conv2_post_add_norm: Side-1 2-tap group-16 post-conv + residual add + RMSNorm.
//      grid=(16, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_df_conv2_post_add_norm(
    float* __restrict__ res_inout,
    float* __restrict__ h_out,
    const float* __restrict__ sub_in,
    const float* __restrict__ coeff_in,
    const uint16_t* __restrict__ base_bf16,
    const float* __restrict__ norm_w,
    uint32_t hidden_size,
    uint32_t block_size,
    float eps,
    uint32_t write_h_out
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.x;
    if (r >= block_size) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    float* res = res_inout + (size_t)r * hidden_size;
    const float* s_cur = sub_in + (size_t)r * hidden_size;
    const float* s_prev = (r > 0u) ? (sub_in + (size_t)(r - 1u) * hidden_size) : s_cur;
    const float* c_t0 = coeff_in + (size_t)r * DF_CONV_PROJ_DIM + 2u * DF_CONV_GROUPS;
    const float* c_t1 = coeff_in + (size_t)r * DF_CONV_PROJ_DIM + 3u * DF_CONV_GROUPS;
    const uint16_t* b_t0 = base_bf16 + 2u * hidden_size;
    const uint16_t* b_t1 = base_bf16 + 3u * hidden_size;

    __shared__ float s_wsum[8];
    float sum_sq = 0.0f;
    for (uint32_t c = tid; c < hidden_size; c += 256u) {
        const uint32_t g = c >> 4;
        const float w0 = gl_bf16_to_f32(__ldg(b_t0 + c)) + c_t0[g];
        float conv_v = w0 * s_cur[c];
        if (r > 0u) {
            const float w1 = gl_bf16_to_f32(__ldg(b_t1 + c)) + c_t1[g];
            conv_v += w1 * s_prev[c];
        }
        const float nr = res[c] + conv_v;
        res[c] = nr;
        sum_sq += nr * nr;
    }

    if (!write_h_out) return;

    sum_sq = gl_warp_sum(sum_sq);
    if (lane == 0u) s_wsum[warp] = sum_sq;
    __syncthreads();
    if (warp == 0u) {
        float s = (lane < 8u) ? s_wsum[lane] : 0.0f;
        s = gl_warp_sum(s);
        if (lane == 0u) s_wsum[0] = rsqrtf(s / (float)hidden_size + eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];
    float* ho = h_out + (size_t)r * hidden_size;
    for (uint32_t c = tid; c < hidden_size; c += 256u) {
        ho[c] = res[c] * inv * norm_w[c];
    }
}

// ===========================================================================
// [23] k_gl_df_qk_rope_ring: DFlash-2 QK RMSNorm (with learned q_norm/k_norm) + NeoX RoPE.
//      commit_only=1: commits K,V from context projection (DF_QKV[4096..6144] or stride) to FP8 ring.
//      commit_only=0: computes Q_ROT, K_BLK, V_BLK for the 16-token draft block (does NOT overwrite ring).
//      grid=(40, max_b, 1), block=128 (0..31=Q, 32..39=KV).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 8) k_gl_df_qk_rope_ring(
    float* __restrict__ q_rot_out,
    float* __restrict__ k_blk_out,
    float* __restrict__ v_blk_out,
    uint8_t* __restrict__ ring_layer,
    const float* __restrict__ qkv_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const uint32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t commit_only,
    uint32_t qkv_stride,
    float rope_inv_step,
    float eps
) {
    gl_pdl_wait();
    const uint32_t r = blockIdx.y;
    if (r >= gl_ld_u32_coh(batch_ptr)) return;

    const uint32_t h = blockIdx.x;
    if (commit_only && h < (uint32_t)DF_Q_HEADS) return;

    const uint32_t pos = gl_ld_u32_coh(pos_ptr) + r;
    const uint32_t d = threadIdx.x;
    const uint32_t warp = d >> 5;
    const uint32_t lane = d & 31u;
    const float* row = qkv_in + (size_t)r * qkv_stride;

    __shared__ float s_vec[128];
    __shared__ float s_wsum[4];
    __shared__ float s_v[128];

    const uint32_t half = d & 63u;
    const float inv_freq = __expf(-(float)(2u * half) * rope_inv_step);
    float sn, cs;
    __sincosf((float)pos * inv_freq, &sn, &cs);

    if (h < (uint32_t)DF_Q_HEADS) {
        const float val = row[h * GL_HD + d];
        float sq = gl_warp_sum(val * val);
        if (lane == 0u) s_wsum[warp] = sq;
        __syncthreads();
        const float inv = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) * (1.0f / 128.0f) + eps);
        const float qn = val * inv * q_norm_w[d];
        s_vec[d] = qn;
        __syncthreads();
        const float x0 = s_vec[half], x1 = s_vec[half + 64u];
        q_rot_out[(size_t)r * DF_Q_DIM + h * GL_HD + d] = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    } else {
        const uint32_t kvh = h - (uint32_t)DF_Q_HEADS; // 0..7
        const uint32_t k_off = commit_only ? (kvh * GL_HD) : (DF_Q_DIM + kvh * GL_HD);
        const uint32_t v_off = commit_only ? (DF_KV_DIM + kvh * GL_HD) : (DF_Q_DIM + DF_KV_DIM + kvh * GL_HD);
        const float kval = row[k_off + d];
        const float vval = row[v_off + d];
        float sq = gl_warp_sum(kval * kval);
        if (lane == 0u) s_wsum[warp] = sq;
        __syncthreads();
        const float inv = rsqrtf((s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) * (1.0f / 128.0f) + eps);
        const float kn = kval * inv * k_norm_w[d];
        s_vec[d] = kn;
        s_v[d] = vval;
        __syncthreads();
        const float x0 = s_vec[half], x1 = s_vec[half + 64u];
        const float k_rot = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);

        if (!commit_only) {
            k_blk_out[(size_t)r * DF_KV_DIM + kvh * GL_HD + d] = k_rot;
            v_blk_out[(size_t)r * DF_KV_DIM + kvh * GL_HD + d] = vval;
        } else {
            // Quantize K and V per head into FP8 E4M3FN ring row (`DF_KV_ROW_BYTES = 2112 B`)
            s_vec[d] = k_rot;
            float km = gl_warp_max(fabsf(k_rot));
            float vm = gl_warp_max(fabsf(vval));
            if (lane == 0u) { s_wsum[warp] = km; }
            __syncthreads();
            float k_amax = fmaxf(fmaxf(s_wsum[0], s_wsum[1]), fmaxf(s_wsum[2], s_wsum[3]));
            if (lane == 0u) { s_wsum[warp] = vm; }
            __syncthreads();
            float v_amax = fmaxf(fmaxf(s_wsum[0], s_wsum[1]), fmaxf(s_wsum[2], s_wsum[3]));

            const float k_sc = (k_amax > 1e-12f) ? (k_amax * (1.0f / 448.0f)) : 1.0f;
            const float v_sc = (v_amax > 1e-12f) ? (v_amax * (1.0f / 448.0f)) : 1.0f;
            const uint32_t cpos = pos % (uint32_t)DF_SWA_WINDOW;
            uint8_t* rptr = ring_layer + (size_t)cpos * DF_KV_ROW_BYTES;
            if (d < 32u) {
                const uint32_t i = d * 4u;
                float4 kv4 = make_float4(s_vec[i] / k_sc, s_vec[i + 1u] / k_sc, s_vec[i + 2u] / k_sc, s_vec[i + 3u] / k_sc);
                float4 vv4 = make_float4(s_v[i] / v_sc, s_v[i + 1u] / v_sc, s_v[i + 2u] / v_sc, s_v[i + 3u] / v_sc);
                reinterpret_cast<uint32_t*>(rptr + kvh * GL_HD)[d] = gl_f32x4_to_e4m3x4(kv4);
                reinterpret_cast<uint32_t*>(rptr + DF_KV_DIM + kvh * GL_HD)[d] = gl_f32x4_to_e4m3x4(vv4);
            }
            if (d == 0u) {
                float* sc_ptr = reinterpret_cast<float*>(rptr + 2 * DF_KV_DIM);
                sc_ptr[kvh] = k_sc;
                sc_ptr[DF_KV_HEADS + kvh] = v_sc;
            }
        }
    }
}

// ===========================================================================
// [24] k_gl_df_window_gqa: DFlash-2 bidirectional (non-causal within block)
//      window GQA (32 Q / 8 KV, hd=128, scale=1/sqrt(128)).
//      Attends to committed context ring [max(0, ctx_len - 2048) .. ctx_len) + all 16 block tokens!
//      grid=(32, 16, 1), block=128.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(128, 6) k_gl_df_window_gqa(
    float* __restrict__ attn_out,
    const float* __restrict__ q_rot,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const uint8_t* __restrict__ ring_layer,
    const uint32_t* __restrict__ ctx_len_ptr,
    uint32_t block_size,
    uint32_t _pad
) {
    (void)_pad;
    gl_pdl_wait();
    const uint32_t r = blockIdx.y;
    if (r >= block_size) return;

    const uint32_t qh = blockIdx.x;
    const uint32_t kvh = qh >> 2; // 32 Q / 8 KV = 4 Q per KV head
    const uint32_t ctx_len = gl_ld_u32_coh(ctx_len_ptr);
    const uint32_t ctx_start = (ctx_len > (uint32_t)DF_SWA_WINDOW) ? (ctx_len - (uint32_t)DF_SWA_WINDOW) : 0u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float scale = 0.088388347648f; // 1/sqrt(128)
    const float* qp = q_rot + (size_t)r * DF_Q_DIM + qh * GL_HD;

    float q4[4];
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) q4[j] = qp[lane * 4u + j] * scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    // 1. Committed context KV ring (FP8 E4M3FN)
    for (uint32_t t = ctx_start + warp; t < ctx_len; t += 4u) {
        const uint32_t cpos = t % (uint32_t)DF_SWA_WINDOW;
        const uint8_t* rptr = ring_layer + (size_t)cpos * DF_KV_ROW_BYTES;
        const float* sc_ptr = reinterpret_cast<const float*>(rptr + 2 * DF_KV_DIM);
        const float k_sc = sc_ptr[kvh];
        const float v_sc = sc_ptr[DF_KV_HEADS + kvh];

        const uint32_t kp = reinterpret_cast<const uint32_t*>(rptr + kvh * GL_HD)[lane];
        const float4 kf = gl_e4m3x4_f32(kp);
        float dot = (q4[0] * kf.x + q4[1] * kf.y + q4[2] * kf.z + q4[3] * kf.w) * k_sc;
        dot = gl_warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const uint32_t vp = reinterpret_cast<const uint32_t*>(rptr + DF_KV_DIM + kvh * GL_HD)[lane];
        const float4 vf = gl_e4m3x4_f32(vp);
        const float ps = p * v_sc;
        o4[0] = o4[0] * alpha + ps * vf.x;
        o4[1] = o4[1] * alpha + ps * vf.y;
        o4[2] = o4[2] * alpha + ps * vf.z;
        o4[3] = o4[3] * alpha + ps * vf.w;
    }

    // 2. Current draft block (all 16 tokens, bidirectional is_causal=false!)
    for (uint32_t b = warp; b < block_size; b += 4u) {
        const float* kp = k_blk + (size_t)b * DF_KV_DIM + kvh * GL_HD;
        const float* vp = v_blk + (size_t)b * DF_KV_DIM + kvh * GL_HD;
        const float4 kf = *reinterpret_cast<const float4*>(kp + lane * 4u);
        float dot = q4[0] * kf.x + q4[1] * kf.y + q4[2] * kf.z + q4[3] * kf.w;
        dot = gl_warp_sum(dot);

        const float m_new = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - m_new);
        const float p = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float4 vf = *reinterpret_cast<const float4*>(vp + lane * 4u);
        o4[0] = o4[0] * alpha + p * vf.x;
        o4[1] = o4[1] * alpha + p * vf.y;
        o4[2] = o4[2] * alpha + p * vf.z;
        o4[3] = o4[3] * alpha + p * vf.w;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    if (lane == 0u) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    s_o[warp][lane * 4u + 0u] = o4[0];
    s_o[warp][lane * 4u + 1u] = o4[1];
    s_o[warp][lane * 4u + 2u] = o4[2];
    s_o[warp][lane * 4u + 3u] = o4[3];
    __syncthreads();

    float mg = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - mg) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - mg) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - mg) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - mg) : 0.0f;
    float lg = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float out_v = (lg > 0.0f) ? ((s_o[0][tid] * w0 + s_o[1][tid] * w1 + s_o[2][tid] * w2 + s_o[3][tid] * w3) / lg) : 0.0f;
    attn_out[(size_t)r * DF_Q_DIM + qh * GL_HD + tid] = out_v;
}

// ===========================================================================
// [25] k_gl_df_top16_stage1_nvfp4: Full-vocab exact W4A16 NVFP4 lm_head top-16
//      over the 15 draft positions (`x_f32` points to `DF_XN + 1 * H`) with
//      `output_multiplier` + `softcap(20.0)`.
//      grid=(grid_x, 15, 1), block=256 (each warp maintains top-2 -> 8 warps = top-16!).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 3) k_gl_df_top16_stage1_nvfp4(
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_ids,
    const float* __restrict__ x_f32,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float w_s2,
    float out_mult,
    float softcap,
    uint32_t vocab_size,
    uint32_t hidden_size,
    uint32_t num_slots,
    uint32_t grid_x,
    uint32_t _pad
) {
    (void)_pad;
    const uint64_t pol = gl_l2_evict_first_policy();
    gl_pdl_wait();
    const uint32_t s = blockIdx.y;
    if (s >= num_slots) return;

    __shared__ __align__(16) uint32_t s_xh2[3328];
    __shared__ float s_wmax[8];
    __shared__ float s_xsc;
    __shared__ float s_tv[8][4];
    __shared__ uint32_t s_ti[8][4];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* xr = x_f32 + (size_t)s * hidden_size;

    float lmax = 0.0f;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    lmax = gl_warp_max(lmax);
    if (lane == 0u) s_wmax[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
        float m = (lane < 8u) ? s_wmax[lane] : 0.0f;
        m = gl_warp_max(m);
        if (lane == 0u) s_xsc = (m > 0.0f) ? m : 1.0f;
    }
    __syncthreads();
    const float xsc = s_xsc;
    const float inv_xsc = 1.0f / xsc;
    for (uint32_t i = tid * 4u; i < hidden_size; i += 1024u) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const __half2 h0 = __floats2half2_rn(v.x * inv_xsc, v.y * inv_xsc);
        const __half2 h1 = __floats2half2_rn(v.z * inv_xsc, v.w * inv_xsc);
        s_xh2[i >> 1] = *reinterpret_cast<const uint32_t*>(&h0);
        s_xh2[(i >> 1) + 1u] = *reinterpret_cast<const uint32_t*>(&h1);
    }
    __syncthreads();

    const uint32_t n_blk32 = hidden_size >> 5;
    const uint32_t row_stride = grid_x * 8u;
    const float out_scale = xsc * w_s2;

    // Each warp keeps its top-4 (32 candidates across CTA -> exact top-16!)
    float kv0 = -1e30f, kv1 = -1e30f, kv2 = -1e30f, kv3 = -1e30f;
    uint32_t ki0 = 0u, ki1 = 0u, ki2 = 0u, ki3 = 0u;

    for (uint32_t row = blockIdx.x * 8u + warp; row < vocab_size; row += row_stride) {
        const uint4* wp = reinterpret_cast<const uint4*>(w_data + (size_t)row * (hidden_size >> 1));
        const uint16_t* sp16 = reinterpret_cast<const uint16_t*>(w_scales + (size_t)row * (hidden_size >> 4));
        float acc = 0.0f;
        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
            const uint4 w16 = gl_ld_v4_evict(wp + blk, pol);
            const uint16_t s2 = __ldg(sp16 + blk);
            const float2 sf = __half22float2(gl_ue4m3x2_h2(s2));
            const uint4* xh4 = reinterpret_cast<const uint4*>(s_xh2 + blk * 16u);
            uint32_t p[4];

            __half2 d_lo = __float2half2_rn(0.0f);
            gl_e2m1x8_f16x2(w16.x, p);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[0].x), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[0].y), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[0].z), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[0].w), d_lo);
            gl_e2m1x8_f16x2(w16.y, p);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[1].x), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[1].y), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[1].z), d_lo);
            d_lo = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[1].w), d_lo);
            float2 fl = __half22float2(d_lo);

            __half2 d_hi = __float2half2_rn(0.0f);
            gl_e2m1x8_f16x2(w16.z, p);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[2].x), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[2].y), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[2].z), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[2].w), d_hi);
            gl_e2m1x8_f16x2(w16.w, p);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[0]), *reinterpret_cast<const __half2*>(&xh4[3].x), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[1]), *reinterpret_cast<const __half2*>(&xh4[3].y), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[2]), *reinterpret_cast<const __half2*>(&xh4[3].z), d_hi);
            d_hi = __hfma2(*reinterpret_cast<const __half2*>(&p[3]), *reinterpret_cast<const __half2*>(&xh4[3].w), d_hi);
            float2 fh = __half22float2(d_hi);

            acc = fmaf(sf.x, fl.x + fl.y, fmaf(sf.y, fh.x + fh.y, acc));
        }
        acc = gl_warp_sum(acc) * out_scale;
        if (lane == 0u) {
            float v = gl_softcap_logit(acc, out_mult, softcap);
            if (v > kv3) {
                if (v > kv0) {
                    kv3 = kv2; ki3 = ki2; kv2 = kv1; ki2 = ki1; kv1 = kv0; ki1 = ki0; kv0 = v; ki0 = row;
                } else if (v > kv1) {
                    kv3 = kv2; ki3 = ki2; kv2 = kv1; ki2 = ki1; kv1 = v; ki1 = row;
                } else if (v > kv2) {
                    kv3 = kv2; ki3 = ki2; kv2 = v; ki2 = row;
                } else {
                    kv3 = v; ki3 = row;
                }
            }
        }
    }

    if (lane == 0u) {
        s_tv[warp][0] = kv0; s_ti[warp][0] = ki0;
        s_tv[warp][1] = kv1; s_ti[warp][1] = ki1;
        s_tv[warp][2] = kv2; s_ti[warp][2] = ki2;
        s_tv[warp][3] = kv3; s_ti[warp][3] = ki3;
    }
    __syncthreads();

    // Thread 0 extracts top-16 from 32 candidates in shared memory
    if (tid == 0u) {
        float* dv = out_vals + ((size_t)s * grid_x + blockIdx.x) * 16u;
        uint32_t* di = out_ids + ((size_t)s * grid_x + blockIdx.x) * 16u;
        float* fv = &s_tv[0][0];
        uint32_t* fi = &s_ti[0][0];
        for (int k = 0; k < 16; ++k) {
            int best = k;
            float bv = fv[k];
            for (int j = k + 1; j < 32; ++j) {
                if (fv[j] > bv) { bv = fv[j]; best = j; }
            }
            dv[k] = fv[best];
            di[k] = fi[best];
            fv[best] = fv[k];
            fi[best] = fi[k];
        }
    }
}

// ===========================================================================
// [26] k_gl_df_top16_stage2: Merge grid_x x 16 candidates -> global top-16 per slot.
//      grid=(15, 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_df_top16_stage2(
    float* __restrict__ out_vals,
    uint32_t* __restrict__ out_ids,
    const float* __restrict__ in_vals,
    const uint32_t* __restrict__ in_ids,
    uint32_t num_slots,
    uint32_t grid_x
) {
    gl_pdl_wait();
    const uint32_t s = blockIdx.x;
    if (s >= num_slots) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t total = grid_x * 16u;
    const float* iv = in_vals + (size_t)s * total;
    const uint32_t* ii = in_ids + (size_t)s * total;

    __shared__ float s_v[256];
    __shared__ uint32_t s_i[256];
    __shared__ float s_out_v[16];
    __shared__ uint32_t s_out_i[16];
    __shared__ uint32_t s_picked[16];

    if (tid < 16u) s_picked[tid] = 0xFFFFFFFFu;
    __syncthreads();

    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t j = tid; j < total; j += 256u) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (s_picked[p] == j) { skip = true; break; }
            }
            if (!skip) {
                float v = iv[j];
                if (v > bv) { bv = v; bi = j; }
            }
        }
        s_v[tid] = bv;
        s_i[tid] = bi;
        __syncthreads();
        for (uint32_t st = 128u; st > 0u; st >>= 1) {
            if (tid < st && s_v[tid + st] > s_v[tid]) {
                s_v[tid] = s_v[tid + st];
                s_i[tid] = s_i[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0u) {
            const uint32_t win_j = s_i[0];
            s_picked[k] = win_j;
            s_out_v[k] = s_v[0];
            s_out_i[k] = (win_j < total) ? ii[win_j] : 0u;
        }
        __syncthreads();
    }

    if (tid < 16u) {
        out_vals[(size_t)s * 16u + tid] = s_out_v[tid];
        out_ids[(size_t)s * 16u + tid] = s_out_i[tid];
    }
}

// ===========================================================================
// [27] k_gl_df_hidden_proj_bf16: candidate_selector.hidden_projection [256, 6656] BF16
//      on draft hidden states `DF_XN[1..15]` -> `DF_SEL_H[15, 256]`.
//      grid=(32, 15, 1), block=256 (8 warps = 8 output rows per CTA -> 32 CTAs = 256 rows).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_df_hidden_proj_bf16(
    float* __restrict__ out_f32,
    const float* __restrict__ x_f32,
    const uint16_t* __restrict__ w_bf16,
    uint32_t num_slots,
    uint32_t hidden_size,
    uint32_t rank,
    uint32_t _pad
) {
    (void)_pad;
    gl_pdl_wait();
    const uint32_t s = blockIdx.y;
    if (s >= num_slots) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    if (row >= rank) return;

    const float* xr = x_f32 + (size_t)s * hidden_size;
    const uint16_t* wr = w_bf16 + (size_t)row * hidden_size;
    float acc = 0.0f;
    for (uint32_t k = lane * 4u; k < hidden_size; k += 128u) {
        const float4 xv = *reinterpret_cast<const float4*>(xr + k);
        const uint2 wb = *reinterpret_cast<const uint2*>(wr + k);
        acc += xv.x * gl_bf16_to_f32((uint16_t)(wb.x & 0xFFFFu))
             + xv.y * gl_bf16_to_f32((uint16_t)(wb.x >> 16))
             + xv.z * gl_bf16_to_f32((uint16_t)(wb.y & 0xFFFFu))
             + xv.w * gl_bf16_to_f32((uint16_t)(wb.y >> 16));
    }
    acc = gl_warp_sum(acc);
    if (lane == 0u) out_f32[(size_t)s * rank + row] = acc;
}

// ===========================================================================
// [28] k_gl_df_pair_scores: CandidateSelector bilinear transition scores:
//      score[e, p, c] = cand_vals[e, c] + <pred_cb[pred(e,p)] * sel_h[e], succ_cb[cand_ids[e,c]]>
//      where pred(0, p) = *anchor_ptr and pred(e > 0, p) = cand_ids[e - 1, p].
//      grid=(15, 16, 1), block=256 (1 CTA per (slot e, pred p); 8 warps compute 16 c's in 2 passes).
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_df_pair_scores(
    float* __restrict__ scores_out,
    const float* __restrict__ cand_vals,
    const uint32_t* __restrict__ cand_ids,
    const float* __restrict__ sel_h,
    const uint16_t* __restrict__ pred_cb_bf16,
    const uint16_t* __restrict__ succ_cb_bf16,
    const uint32_t* __restrict__ anchor_ptr,
    uint32_t num_slots,
    uint32_t rank
) {
    gl_pdl_wait();
    const uint32_t e = blockIdx.x; // 0..14
    const uint32_t p = blockIdx.y; // 0..15
    if (e >= num_slots || p >= 16u) return;
    if (e == 0u && p > 0u) return; // slot 0 only needs p=0 (anchor)

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t pred_tok = (e == 0u) ? gl_ld_u32_coh(anchor_ptr) : cand_ids[(size_t)(e - 1u) * 16u + p];
    const uint16_t* pred_row = pred_cb_bf16 + (size_t)pred_tok * rank;
    const float* h_row = sel_h + (size_t)e * rank;

    __shared__ float s_ph[256]; // pred[r] * h[r]
    if (tid < rank) {
        s_ph[tid] = gl_bf16_to_f32(__ldg(pred_row + tid)) * h_row[tid];
    }
    __syncthreads();

    // 8 warps x 2 passes = 16 candidate successors c=0..15
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t c = pass * 8u + warp;
        const uint32_t cand_tok = cand_ids[(size_t)e * 16u + c];
        const uint16_t* succ_row = succ_cb_bf16 + (size_t)cand_tok * rank;
        float dot = 0.0f;
        for (uint32_t k = lane; k < rank; k += 32u) {
            dot += s_ph[k] * gl_bf16_to_f32(__ldg(succ_row + k));
        }
        dot = gl_warp_sum(dot);
        if (lane == 0u) {
            scores_out[((size_t)e * 16u + p) * 16u + c] = cand_vals[(size_t)e * 16u + c] + dot;
        }
    }
}

// ===========================================================================
// [29] k_gl_df_select_walk: Greedy transition walk through the 15x16x16 lattice.
//      Writes draft_ids_out[0] = anchor, draft_ids_out[1..15] = selected draft tokens.
//      grid=(1, 1, 1), block=32.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(32, 1) k_gl_df_select_walk(
    uint32_t* __restrict__ draft_ids_out,
    const float* __restrict__ scores_in,
    const uint32_t* __restrict__ cand_ids,
    const uint32_t* __restrict__ anchor_ptr,
    uint32_t num_slots,
    uint32_t _pad
) {
    (void)_pad;
    gl_pdl_wait();
    const uint32_t lane = threadIdx.x;
    if (lane == 0u) {
        draft_ids_out[0] = gl_ld_u32_coh(anchor_ptr);
    }
    uint32_t cur_p = 0u;
    for (uint32_t e = 0u; e < num_slots; ++e) {
        float val = (lane < 16u) ? scores_in[((size_t)e * 16u + cur_p) * 16u + lane] : -1e30f;
        float best_v = gl_warp_max(val);
        uint32_t mask = __ballot_sync(0xffffffffu, (lane < 16u) && (val == best_v));
        uint32_t best_c = (mask != 0u) ? (uint32_t)(__ffs(mask) - 1) : 0u;
        if (lane == 0u) {
            draft_ids_out[e + 1u] = cand_ids[(size_t)e * 16u + best_c];
        }
        cur_p = best_c;
    }
}

// ===========================================================================
// [30] k_gl_df_check_accept: On-GPU speculative accept check after B=16 target verify.
//      Compares draft_ids[1..block_size-1] against target_out_tok[0..block_size-2],
//      computes accept_cnt in 1..=block_size, updates pos, sets next anchor,
//      and sets (commit_b, commit_pos, ctx_len) for DFlash-2 KV ring commit!
//      grid=(1, 1, 1), block=32.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(32, 1) k_gl_df_check_accept(
    const uint32_t* __restrict__ draft_ids,
    const uint32_t* __restrict__ target_out_tok,
    uint32_t* __restrict__ pos_ptr,
    uint32_t* __restrict__ accept_out,
    uint32_t* __restrict__ anchor_out,
    uint32_t* __restrict__ commit_b_out,
    uint32_t* __restrict__ commit_pos_out,
    uint32_t* __restrict__ ctx_len_inout,
    uint32_t block_size,
    uint32_t _pad
) {
    (void)_pad;
    gl_pdl_wait();
    if (threadIdx.x != 0u) return;

    uint32_t acc = 1u;
    for (uint32_t i = 0u; i + 1u < block_size; ++i) {
        if (target_out_tok[i] == draft_ids[i + 1u]) {
            acc += 1u;
        } else {
            break;
        }
    }
    const uint32_t old_pos = *pos_ptr;
    const uint32_t bonus_tok = target_out_tok[acc - 1u];
    *accept_out = acc;
    *anchor_out = bonus_tok;
    *commit_pos_out = old_pos;
    *commit_b_out = acc;
    *pos_ptr = old_pos + acc;
    *ctx_len_inout = old_pos + acc;
}

// ===========================================================================
// [31] k_gl_kv_copy: Fast on-GPU uint32 bulk copy for prefix cache save/restore.
//      grid=(min(ceil(num_u32/1024), 1024), 1, 1), block=256.
// ===========================================================================
extern "C" __global__ void __launch_bounds__(256, 4) k_gl_kv_copy(
    uint32_t* __restrict__ dst,
    const uint32_t* __restrict__ src,
    uint64_t num_u32
) {
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    const uint64_t num_v4 = num_u32 >> 2;
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    for (uint64_t i = tid; i < num_v4; i += stride) {
        dst4[i] = src4[i];
    }
    const uint64_t tail_start = num_v4 << 2;
    for (uint64_t i = tail_start + tid; i < num_u32; i += stride) {
        dst[i] = src[i];
    }
}
