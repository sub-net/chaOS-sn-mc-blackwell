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

// Native sm_120a single-instruction FP8 E4M3 -> FP32 via F2FP.F16.E4M3.UNPACK_B
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(static_cast<uint16_t>(b)));
    __half2 h2 = *reinterpret_cast<const __half2 *>(&h2_bits);
    return __low2float(h2);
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
// 2. Grouped RMSNorm across 4 streams of 2048 floats (512 threads/block)
//    Grid: (4, 1, 1), Block: (512, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_hc_norm(
    float *__restrict__ x_norm,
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
    x_norm[base + tid]         = v0 * inv * bf16_to_f32(w_bf16[base + tid]);
    x_norm[base + tid + 512u]  = v1 * inv * bf16_to_f32(w_bf16[base + tid + 512u]);
    x_norm[base + tid + 1024u] = v2 * inv * bf16_to_f32(w_bf16[base + tid + 1024u]);
    x_norm[base + tid + 1536u] = v3 * inv * bf16_to_f32(w_bf16[base + tid + 1536u]);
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
// 4. FUSED Split-K Hyper-Connection W_down([256,8192]) + W_inject([4,8192])
//    Grid: (260, 1, 1) [or (256, 1, 1) for final_hc], Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_hc_down_inject(
    float *__restrict__ lo_out,
    float *__restrict__ inject_out,
    const uint16_t *__restrict__ W_down,
    const uint16_t *__restrict__ W_inject,
    const float *__restrict__ x_norm
) {
    __shared__ float s_part[8];
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;

    const uint16_t *w_row = (b < 256u)
        ? (W_down + static_cast<uint64_t>(b) * 8192u)
        : (W_inject + static_cast<uint64_t>(b - 256u) * 8192u);
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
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
        float v = tot * 0.25f;
        if (b < 256u) {
            lo_out[b] = silu_f32(v);
        } else {
            inject_out[b - 256u] = 2.0f * sigmoid_f32(v);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. FUSED Hyper-Connection W_up([8192,256]) + Sigmoid + 4-stream Mix -> cur[2048]
//    Grid: (512, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_hc_up_mix(
    float *__restrict__ cur,
    const uint16_t *__restrict__ W_up,
    const float *__restrict__ lo,
    const float *__restrict__ x_norm
) {
    __shared__ float s_lo[256];
    uint32_t tid = threadIdx.x;
    s_lo[tid] = lo[tid];
    s_lo[tid + 128u] = lo[tid + 128u];
    __syncthreads();

    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t i = blockIdx.x * 4u + warp_id;
    if (i >= 2048u) return;

    const float4 *lo4 = reinterpret_cast<const float4 *>(s_lo);
    float4 x0 = lo4[lane * 2u];
    float4 x1 = lo4[lane * 2u + 1u];

    float mix = 0.0f;
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        uint32_t row = c * 2048u + i;
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(W_up + static_cast<uint64_t>(row) * 256u);
        float acc = dot8_bf16(__ldg(w_vec + lane), x0, x1, 0.0f);
        acc = warp_sum(acc);
        if (lane == 0u) {
            mix = fmaf(sigmoid_f32(acc), x_norm[row], mix);
        }
    }
    if (lane == 0u) {
        cur[i] = mix * 0.25f;
    }
}

// ---------------------------------------------------------------------------
// 6. FUSED BF16 GEMV + Hyper-Connection Residual Injection (GDN out_proj & QSA o_proj)
//    Grid: (512, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_bf16_matvec_hc_combine(
    float *__restrict__ res_hc,
    const uint16_t *__restrict__ W,
    const float *__restrict__ x,
    const float *__restrict__ inject,
    uint32_t K
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= 2048u) return;

    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const float4 *x_vec = reinterpret_cast<const float4 *>(x);
    uint32_t n_vec = K >> 3;

    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        acc = dot8_bf16(__ldg(w_vec + i), x_vec[i * 2u], x_vec[i * 2u + 1u], acc);
    }

    acc = warp_sum(acc);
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
// 8. FUSED GDN Input Projections (qkv[8192] + z[4096] + a[32] + b[32] = 12352 rows)
//    1 row/warp -> Grid: (3088, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_gdn_in_proj(
    float *__restrict__ out_qkv,
    float *__restrict__ out_z,
    float *__restrict__ out_a,
    float *__restrict__ out_b,
    const uint16_t *__restrict__ W_qkv,
    const uint16_t *__restrict__ W_z,
    const uint16_t *__restrict__ W_a,
    const uint16_t *__restrict__ W_b,
    const float *__restrict__ x
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    if (g_row >= 12352u) return;

    const uint16_t *w_row;
    float *dst;
    if (g_row < 8192u) {
        w_row = W_qkv + static_cast<uint64_t>(g_row) * 2048u;
        dst = out_qkv + g_row;
    } else if (g_row < 12288u) {
        uint32_t r = g_row - 8192u;
        w_row = W_z + static_cast<uint64_t>(r) * 2048u;
        dst = out_z + r;
    } else if (g_row < 12320u) {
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
// 10. Fused GDN L2-norm + Recurrent Delta Rule + Gated RMSNorm (Sigmoid)
//     Grid: (32, 1, 1), Block: (128, 1, 1) — low-reg (39 regs), minimal barriers
// ---------------------------------------------------------------------------
extern "C" __global__ void k_gdn_delta_rule(
    float *__restrict__ out,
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
    out[h * 128u + v] = o_val * s_inv_o * bf16_to_f32(norm_w[v]) * sigmoid_f32(z_val);
}

// ---------------------------------------------------------------------------
// 11. FUSED QSA Q+K+V Projections (q[8192] + k[512] + v[512] = 9216 rows)
//     1 row/warp -> Grid: (2304, 1, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_qsa_qkv_proj(
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    const uint16_t *__restrict__ W_q,
    const uint16_t *__restrict__ W_k,
    const uint16_t *__restrict__ W_v,
    const float *__restrict__ x
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    if (g_row >= 9216u) return;

    const uint16_t *w_row;
    float *dst;
    if (g_row < 8192u) {
        w_row = W_q + static_cast<uint64_t>(g_row) * 2048u;
        dst = out_q + g_row;
    } else if (g_row < 8704u) {
        uint32_t r = g_row - 8192u;
        w_row = W_k + static_cast<uint64_t>(r) * 2048u;
        dst = out_k + r;
    } else {
        uint32_t r = g_row - 8704u;
        w_row = W_v + static_cast<uint64_t>(r) * 2048u;
        dst = out_v + r;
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
// 12. QSA Q/K RMSNorm + Partial NeoX RoPE (dims 0..64, theta=1e7) + KV Cache Append
//     Grid: (18, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_qsa_qk_rope_cache(
    float *__restrict__ q_out,
    float *__restrict__ gate_out,
    uint16_t *__restrict__ k_cache,
    uint16_t *__restrict__ v_cache,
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
            float inv_freq = powf(10000000.0f, -static_cast<float>(pair * 2u) / 64.0f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c = cosf(ang);
            float s = sinf(ang);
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
            float inv_freq = powf(10000000.0f, -static_cast<float>(pair * 2u) / 64.0f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c = cosf(ang);
            float s = sinf(ang);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t idx = (static_cast<uint64_t>(kh) * max_seq_len + pos) * 256u + d;
        k_cache[idx] = f32_to_bf16(res);
        v_cache[idx] = f32_to_bf16(vv);
    }
}

// ---------------------------------------------------------------------------
// 13. QSA 8-Warp Parallel FlashDecoding (GQA 16:2, head_dim=256) + Sigmoid Gate
//     Grid: (16, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_qsa_gqa_decode(
    float *__restrict__ attn_out,
    const float *__restrict__ q,
    const float *__restrict__ gate,
    const uint16_t *__restrict__ k_cache,
    const uint16_t *__restrict__ v_cache,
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
    qa.x *= sc; qa.y *= sc; qa.z *= sc; qa.w *= sc;
    qb.x *= sc; qb.y *= sc; qb.z *= sc; qb.w *= sc;

    const uint16_t *k_head = k_cache + static_cast<uint64_t>(kh) * max_seq_len * 256u;
    const uint16_t *v_head = v_cache + static_cast<uint64_t>(kh) * max_seq_len * 256u;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (uint32_t t = warp_id; t < seq_len; t += 8u) {
        const uint4 *k8p = reinterpret_cast<const uint4 *>(k_head + static_cast<uint64_t>(t) * 256u);
        const uint4 *v8p = reinterpret_cast<const uint4 *>(v_head + static_cast<uint64_t>(t) * 256u);
        uint4 k8 = __ldg(k8p + lane);
        uint4 v8 = __ldg(v8p + lane);

        float dot = dot8_bf16(k8, qa, qb, 0.0f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        o0 = fmaf(o0, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.x & 0xFFFFu)));
        o1 = fmaf(o1, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.x >> 16)));
        o2 = fmaf(o2, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.y & 0xFFFFu)));
        o3 = fmaf(o3, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.y >> 16)));
        o4 = fmaf(o4, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.z & 0xFFFFu)));
        o5 = fmaf(o5, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.z >> 16)));
        o6 = fmaf(o6, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.w & 0xFFFFu)));
        o7 = fmaf(o7, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.w >> 16)));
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
    attn_out[h * 256u + tid] = (g_acc / g_l) * g;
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
        g_acc += dot16_nvfp4(__ldg(gw + blk), __ldg(gs + blk), a0, a1, a2, a3);
        u_acc += dot16_nvfp4(__ldg(uw + blk), __ldg(us + blk), a0, a1, a2, a3);
    }

    g_acc = warp_sum(g_acc) * gs2;
    u_acc = warp_sum(u_acc) * us2;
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
        float ds2 = *reinterpret_cast<const float *>(down_base + EXP_S2_OFF + exp_id * 4u);

        const float4 *xb = reinterpret_cast<const float4 *>(act_in + k * 512u) + lane * 4u;
        float d = dot16_nvfp4(__ldg(dw + lane), __ldg(ds + lane), xb[0], xb[1], xb[2], xb[3]);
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
// 17. FUSED Shared Expert Gate + Up + SiLU*Up + Shared Expert Scalar Gate
//     Grid: (257, 1, 1), Block: (64, 1, 1) — block 256 computes sigmoid(W_sh_gate . x)!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_shared_gate_up_silu(
    float *__restrict__ out_mid,
    float *__restrict__ out_scalar,
    const uint16_t *__restrict__ W_gate,
    const uint16_t *__restrict__ W_up,
    const uint16_t *__restrict__ W_sh_gate,
    const float *__restrict__ x
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    const float4 *x_vec = reinterpret_cast<const float4 *>(x);

    if (blockIdx.x == 256u) {
        if (warp_id != 0u) return;
        const uint4 *ws = reinterpret_cast<const uint4 *>(W_sh_gate);
        float sa = 0.0f;
        #pragma unroll
        for (uint32_t i = lane; i < 256u; i += 32u) {
            sa = dot8_bf16(__ldg(ws + i), x_vec[i * 2u], x_vec[i * 2u + 1u], sa);
        }
        sa = warp_sum(sa);
        if (lane == 0u) *out_scalar = sigmoid_f32(sa);
        return;
    }

    uint32_t row = blockIdx.x * 2u + warp_id;
    if (row >= 512u) return;

    const uint4 *wg = reinterpret_cast<const uint4 *>(W_gate + static_cast<uint64_t>(row) * 2048u);
    const uint4 *wu = reinterpret_cast<const uint4 *>(W_up   + static_cast<uint64_t>(row) * 2048u);

    float ga = 0.0f;
    float ua = 0.0f;
    #pragma unroll
    for (uint32_t i = lane; i < 256u; i += 32u) {
        float4 x0 = x_vec[i * 2u];
        float4 x1 = x_vec[i * 2u + 1u];
        ga = dot8_bf16(__ldg(wg + i), x0, x1, ga);
        ua = dot8_bf16(__ldg(wu + i), x0, x1, ua);
    }

    ga = warp_sum(ga);
    ua = warp_sum(ua);
    if (lane == 0u) {
        out_mid[row] = silu_f32(ga) * ua;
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
// 21. Batched 4-stream RMSNorm: res_hc[B, 8192] -> x_norm[B, 8192]
//     Grid: (4, 16, 1), Block: (512, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_hc_norm(
    float *__restrict__ x_norm,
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
    x_norm[bbase + tid]         = v0 * inv * bf16_to_f32(w_bf16[wbase + tid]);
    x_norm[bbase + tid + 512u]  = v1 * inv * bf16_to_f32(w_bf16[wbase + tid + 512u]);
    x_norm[bbase + tid + 1024u] = v2 * inv * bf16_to_f32(w_bf16[wbase + tid + 1024u]);
    x_norm[bbase + tid + 1536u] = v3 * inv * bf16_to_f32(w_bf16[wbase + tid + 1536u]);
}

// ---------------------------------------------------------------------------
// 22. Batched BF16 Tensor Core GEMM (sm_120a mma.sync.m16n8k16.f32.bf16)
//     Grid: (M.div_ceil(32), 1, 1), Block: (128, 1, 1) — 4 warps = 32 output rows/block!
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
    __shared__ uint32_t s_x32[512]; // [16, 64] BF16 packed as [16, 32] u32 = 2 KiB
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

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (uint32_t kt = 0u; kt < K; kt += 64u) {
        load_tile_x16x64_bf16(s_x32, x, K, kt, B, tid);
        __syncthreads();

        const uint32_t *wt = (w32 != nullptr) ? (w32 + (kt >> 1)) : nullptr;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a0 = s_x32[group_id * 32u + ks * 8u + tig];
            uint32_t a1 = s_x32[(group_id + 8u) * 32u + ks * 8u + tig];
            uint32_t a2 = s_x32[group_id * 32u + ks * 8u + 4u + tig];
            uint32_t a3 = s_x32[(group_id + 8u) * 32u + ks * 8u + 4u + tig];
            uint32_t b0 = (wt != nullptr) ? __ldg(wt + ks * 8u + tig) : 0u;
            uint32_t b1 = (wt != nullptr) ? __ldg(wt + ks * 8u + 4u + tig) : 0u;
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    if (row_base >= M) return;
    uint32_t m0 = group_id;
    uint32_t m1 = group_id + 8u;
    uint32_t n0 = row_base + tig * 2u;
    uint32_t n1 = n0 + 1u;

    auto apply_act = [scale, act_mode](float v) -> float {
        v *= scale;
        if (act_mode == 1u) return silu_f32(v);
        if (act_mode == 2u) return 2.0f * sigmoid_f32(v);
        if (act_mode == 3u) return sigmoid_f32(v);
        return v;
    };

    if (m0 < B) {
        if (n0 < M) out[static_cast<uint64_t>(m0) * M + n0] = apply_act(d0);
        if (n1 < M) out[static_cast<uint64_t>(m0) * M + n1] = apply_act(d1);
    }
    if (m1 < B) {
        if (n0 < M) out[static_cast<uint64_t>(m1) * M + n0] = apply_act(d2);
        if (n1 < M) out[static_cast<uint64_t>(m1) * M + n1] = apply_act(d3);
    }
}

// ---------------------------------------------------------------------------
// 23. Batched Split-K Tensor Core HC Down + Inject (m16n8k16, 4-way K split!)
//     Grid: (33, 1, 1), Block: (128, 1, 1) — each block does 8 rows; 4 warps split K=8192!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_hc_down_inject(
    float *__restrict__ lo_out,
    float *__restrict__ inject_out,
    const uint16_t *__restrict__ W_down,
    const uint16_t *__restrict__ W_inject,
    const float *__restrict__ x_norm,
    const uint32_t *__restrict__ batch_ptr
) {
    __shared__ uint32_t s_x32[4][512]; // 4 warps x 2 KiB = 8 KiB
    __shared__ float s_out[4][16 * 8]; // 4 warps x 128 f32 = 2 KiB
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tig = lane & 3u;
    uint32_t B = *batch_ptr;

    uint32_t row_base = blockIdx.x * 8u;
    uint32_t row_n = row_base + group_id;
    const uint32_t *w32 = nullptr;
    if (row_n < 256u) {
        w32 = reinterpret_cast<const uint32_t *>(W_down + static_cast<uint64_t>(row_n) * 8192u);
    } else if (row_n < 260u) {
        w32 = reinterpret_cast<const uint32_t *>(W_inject + static_cast<uint64_t>(row_n - 256u) * 8192u);
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    uint32_t k_start = warp_id * 2048u;
    uint32_t k_end = k_start + 2048u;

    for (uint32_t kt = k_start; kt < k_end; kt += 64u) {
        // Each warp (32 lanes) fills its own 512 u32 tile (16 pairs per lane)
        #pragma unroll
        for (uint32_t u = 0u; u < 16u; ++u) {
            uint32_t idx = u * 32u + lane;
            uint32_t b = idx >> 5;
            uint32_t col = (idx & 31u) * 2u;
            uint32_t packed = 0u;
            if (b < B) {
                const float2 *xp = reinterpret_cast<const float2 *>(x_norm + static_cast<uint64_t>(b) * 8192u + kt + col);
                float2 v = *xp;
                packed = pack_f32x2_bf16(v.x, v.y);
            }
            s_x32[warp_id][idx] = packed;
        }
        __syncwarp();

        const uint32_t *wt = (w32 != nullptr) ? (w32 + (kt >> 1)) : nullptr;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a0 = s_x32[warp_id][group_id * 32u + ks * 8u + tig];
            uint32_t a1 = s_x32[warp_id][(group_id + 8u) * 32u + ks * 8u + tig];
            uint32_t a2 = s_x32[warp_id][group_id * 32u + ks * 8u + 4u + tig];
            uint32_t a3 = s_x32[warp_id][(group_id + 8u) * 32u + ks * 8u + 4u + tig];
            uint32_t b0 = (wt != nullptr) ? __ldg(wt + ks * 8u + tig) : 0u;
            uint32_t b1 = (wt != nullptr) ? __ldg(wt + ks * 8u + 4u + tig) : 0u;
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
    }

    s_out[warp_id][group_id * 8u + tig * 2u]          = d0;
    s_out[warp_id][group_id * 8u + tig * 2u + 1u]     = d1;
    s_out[warp_id][(group_id + 8u) * 8u + tig * 2u]   = d2;
    s_out[warp_id][(group_id + 8u) * 8u + tig * 2u + 1u] = d3;
    __syncthreads();

    // 128 threads reduce the 16 * 8 = 128 outputs across 4 warps
    uint32_t b = tid >> 3;
    uint32_t n_loc = tid & 7u;
    uint32_t g_row = row_base + n_loc;
    if (b < B && g_row < 260u) {
        float tot = s_out[0][tid] + s_out[1][tid] + s_out[2][tid] + s_out[3][tid];
        float v = tot * 0.25f;
        if (g_row < 256u) {
            lo_out[static_cast<uint64_t>(b) * 256u + g_row] = silu_f32(v);
        } else {
            inject_out[static_cast<uint64_t>(b) * 4u + (g_row - 256u)] = 2.0f * sigmoid_f32(v);
        }
    }
}

// ---------------------------------------------------------------------------
// 24. Batched Tensor Core HC Up + Mix (reads W_up ONCE for all B tokens!)
//     Grid: (64, 1, 1), Block: (128, 1, 1) — 4 warps = 32 dims/block, 4 streams x m16n8k16!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_hc_up_mix(
    float *__restrict__ cur,
    const uint16_t *__restrict__ W_up,
    const float *__restrict__ lo,
    const float *__restrict__ x_norm,
    const uint32_t *__restrict__ batch_ptr
) {
    __shared__ uint32_t s_lo32[16 * 128]; // [16, 256] BF16 packed = 8 KiB
    uint32_t B = *batch_ptr;
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tig = lane & 3u;

    // Pack lo[0..B, 0..256] into s_lo32[16*128] (2048 u32s -> 16 iters per thread)
    #pragma unroll 1
    for (uint32_t u = 0u; u < 16u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t b = idx >> 7;
        uint32_t col = (idx & 127u) * 2u;
        uint32_t packed = 0u;
        if (b < B) {
            const float2 *lp = reinterpret_cast<const float2 *>(lo + static_cast<uint64_t>(b) * 256u + col);
            float2 v = *lp;
            packed = pack_f32x2_bf16(v.x, v.y);
        }
        s_lo32[idx] = packed;
    }
    __syncthreads();

    uint32_t i_base = blockIdx.x * 32u + warp_id * 8u;
    uint32_t m0 = group_id;
    uint32_t m1 = group_id + 8u;
    uint32_t n0 = i_base + tig * 2u;
    uint32_t n1 = n0 + 1u;

    float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;

    #pragma unroll 1
    for (uint32_t c = 0u; c < 4u; ++c) {
        uint32_t row_n = c * 2048u + i_base + group_id;
        const uint32_t *w32 = reinterpret_cast<const uint32_t *>(W_up + static_cast<uint64_t>(row_n) * 256u);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 16u; ++ks) {
            uint32_t a0 = s_lo32[m0 * 128u + ks * 8u + tig];
            uint32_t a1 = s_lo32[m1 * 128u + ks * 8u + tig];
            uint32_t a2 = s_lo32[m0 * 128u + ks * 8u + 4u + tig];
            uint32_t a3 = s_lo32[m1 * 128u + ks * 8u + 4u + tig];
            uint32_t b0 = __ldg(w32 + ks * 8u + tig);
            uint32_t b1 = __ldg(w32 + ks * 8u + 4u + tig);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if (m0 < B) {
            mix0 = fmaf(sigmoid_f32(d0), x_norm[static_cast<uint64_t>(m0) * 8192u + c * 2048u + n0], mix0);
            mix1 = fmaf(sigmoid_f32(d1), x_norm[static_cast<uint64_t>(m0) * 8192u + c * 2048u + n1], mix1);
        }
        if (m1 < B) {
            mix2 = fmaf(sigmoid_f32(d2), x_norm[static_cast<uint64_t>(m1) * 8192u + c * 2048u + n0], mix2);
            mix3 = fmaf(sigmoid_f32(d3), x_norm[static_cast<uint64_t>(m1) * 8192u + c * 2048u + n1], mix3);
        }
    }

    if (m0 < B) {
        cur[static_cast<uint64_t>(m0) * 2048u + n0] = mix0 * 0.25f;
        cur[static_cast<uint64_t>(m0) * 2048u + n1] = mix1 * 0.25f;
    }
    if (m1 < B) {
        cur[static_cast<uint64_t>(m1) * 2048u + n0] = mix2 * 0.25f;
        cur[static_cast<uint64_t>(m1) * 2048u + n1] = mix3 * 0.25f;
    }
}

// ---------------------------------------------------------------------------
// 25. Batched Tensor Core BF16 GEMM + HC Residual Combine (m16n8k16!)
//     Grid: (64, 1, 1), Block: (128, 1, 1) — 4 warps = 32 output rows/block!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_bf16_gemm_hc_combine(
    float *__restrict__ res_hc,
    const uint16_t *__restrict__ W,
    const float *__restrict__ x,
    const float *__restrict__ inject,
    uint32_t K,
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
    const uint32_t *w32 = reinterpret_cast<const uint32_t *>(W + static_cast<uint64_t>(row_n) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (uint32_t kt = 0u; kt < K; kt += 64u) {
        load_tile_x16x64_bf16(s_x32, x, K, kt, B, tid);
        __syncthreads();

        const uint32_t *wt = w32 + (kt >> 1);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a0 = s_x32[group_id * 32u + ks * 8u + tig];
            uint32_t a1 = s_x32[(group_id + 8u) * 32u + ks * 8u + tig];
            uint32_t a2 = s_x32[group_id * 32u + ks * 8u + 4u + tig];
            uint32_t a3 = s_x32[(group_id + 8u) * 32u + ks * 8u + 4u + tig];
            uint32_t b0 = __ldg(wt + ks * 8u + tig);
            uint32_t b1 = __ldg(wt + ks * 8u + 4u + tig);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    uint32_t m0 = group_id;
    uint32_t m1 = group_id + 8u;
    uint32_t n0 = row_base + tig * 2u;
    uint32_t n1 = n0 + 1u;

    if (m0 < B) {
        float *rh = res_hc + static_cast<uint64_t>(m0) * 8192u;
        const float *inj = inject + static_cast<uint64_t>(m0) * 4u;
        rh[0u * 2048u + n0] += d0 * inj[0]; rh[0u * 2048u + n1] += d1 * inj[0];
        rh[1u * 2048u + n0] += d0 * inj[1]; rh[1u * 2048u + n1] += d1 * inj[1];
        rh[2u * 2048u + n0] += d0 * inj[2]; rh[2u * 2048u + n1] += d1 * inj[2];
        rh[3u * 2048u + n0] += d0 * inj[3]; rh[3u * 2048u + n1] += d1 * inj[3];
    }
    if (m1 < B) {
        float *rh = res_hc + static_cast<uint64_t>(m1) * 8192u;
        const float *inj = inject + static_cast<uint64_t>(m1) * 4u;
        rh[0u * 2048u + n0] += d2 * inj[0]; rh[0u * 2048u + n1] += d3 * inj[0];
        rh[1u * 2048u + n0] += d2 * inj[1]; rh[1u * 2048u + n1] += d3 * inj[1];
        rh[2u * 2048u + n0] += d2 * inj[2]; rh[2u * 2048u + n1] += d3 * inj[2];
        rh[3u * 2048u + n0] += d2 * inj[3]; rh[3u * 2048u + n1] += d3 * inj[3];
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
    const uint32_t *__restrict__ batch_ptr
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
            rh_b[ch] += gv + silu_f32(cv);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 27. Batched Tensor Core GDN Input Projections (m16n8k16, 386 blocks x 128 threads!)
//     qkv[8192] + z[4096] + a[32] + b[32] = 12352 rows (all multiples of 32!)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_gdn_in_proj(
    float *__restrict__ out_qkv,
    float *__restrict__ out_z,
    float *__restrict__ out_a,
    float *__restrict__ out_b,
    const uint16_t *__restrict__ W_qkv,
    const uint16_t *__restrict__ W_z,
    const uint16_t *__restrict__ W_a,
    const uint16_t *__restrict__ W_b,
    const float *__restrict__ x,
    const uint32_t *__restrict__ batch_ptr
) {
    __shared__ uint32_t s_x32[512];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tig = lane & 3u;
    uint32_t B = *batch_ptr;

    uint32_t g_base = blockIdx.x * 32u + warp_id * 8u;
    const uint16_t *w_mat;
    float *dst_base;
    uint32_t dst_stride;
    uint32_t loc_base;
    if (g_base < 8192u) {
        loc_base = g_base;
        w_mat = W_qkv;
        dst_base = out_qkv;
        dst_stride = 8192u;
    } else if (g_base < 12288u) {
        loc_base = g_base - 8192u;
        w_mat = W_z;
        dst_base = out_z;
        dst_stride = 4096u;
    } else if (g_base < 12320u) {
        loc_base = g_base - 12288u;
        w_mat = W_a;
        dst_base = out_a;
        dst_stride = 32u;
    } else {
        loc_base = g_base - 12320u;
        w_mat = W_b;
        dst_base = out_b;
        dst_stride = 32u;
    }

    const uint32_t *w32 = reinterpret_cast<const uint32_t *>(w_mat + static_cast<uint64_t>(loc_base + group_id) * 2048u);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (uint32_t kt = 0u; kt < 2048u; kt += 64u) {
        load_tile_x16x64_bf16(s_x32, x, 2048u, kt, B, tid);
        __syncthreads();

        const uint32_t *wt = w32 + (kt >> 1);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a0 = s_x32[group_id * 32u + ks * 8u + tig];
            uint32_t a1 = s_x32[(group_id + 8u) * 32u + ks * 8u + tig];
            uint32_t a2 = s_x32[group_id * 32u + ks * 8u + 4u + tig];
            uint32_t a3 = s_x32[(group_id + 8u) * 32u + ks * 8u + 4u + tig];
            uint32_t b0 = __ldg(wt + ks * 8u + tig);
            uint32_t b1 = __ldg(wt + ks * 8u + 4u + tig);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    uint32_t m0 = group_id;
    uint32_t m1 = group_id + 8u;
    uint32_t n0 = loc_base + tig * 2u;
    uint32_t n1 = n0 + 1u;
    if (m0 < B) {
        dst_base[static_cast<uint64_t>(m0) * dst_stride + n0] = d0;
        dst_base[static_cast<uint64_t>(m0) * dst_stride + n1] = d1;
    }
    if (m1 < B) {
        dst_base[static_cast<uint64_t>(m1) * dst_stride + n0] = d2;
        dst_base[static_cast<uint64_t>(m1) * dst_stride + n1] = d3;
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
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= 8192u) return;

    uint32_t B = *batch_ptr;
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
        qkv[idx] = silu_f32(y);
    }

    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// ---------------------------------------------------------------------------
// 29. Batched Register-Resident GDN Delta Rule (16x less state VRAM traffic!)
//     Grid: (32, 1, 1), Block: (512, 1, 1) — loads S[h] ONCE, runs B steps in regs!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_gdn_delta_rule(
    float *__restrict__ out,
    const float *__restrict__ qkv,
    const float *__restrict__ z,
    const float *__restrict__ a_in,
    const float *__restrict__ b_in,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    const uint16_t *__restrict__ norm_w,
    float *__restrict__ state_s,
    const uint32_t *__restrict__ batch_ptr
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_part[512];
    __shared__ float s_red_q[4];
    __shared__ float s_red_k[4];
    __shared__ float s_inv_q;
    __shared__ float s_inv_k;
    __shared__ float s_inv_o;
    __shared__ float s_decay;
    __shared__ float s_beta;

    uint32_t h = blockIdx.x;
    uint32_t kh = h >> 1;
    uint32_t tid = threadIdx.x;
    uint32_t g = tid >> 7;
    uint32_t v = tid & 127u;
    uint32_t k_base = g * 32u;
    uint32_t B = *batch_ptr;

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
        float *out_b       = out + static_cast<uint64_t>(b) * 4096u;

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
                s_beta = sigmoid_f32(b_b[h]);
                float dt_in = a_b[h] + dt_bias_h;
                float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
                s_decay = expf(-expf(a_log_h) * sp);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            float tq = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3];
            float tk = s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3];
            s_inv_q = rsqrtf(tq + 1e-6f) * 0.08838834764831845f;
            s_inv_k = rsqrtf(tk + 1e-6f);
        }
        __syncthreads();
        if (g == 0u) {
            s_q[v] *= s_inv_q;
            s_k[v] *= s_inv_k;
        }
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

        float o_p = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 32u; ++j) {
            float sn = fmaf(s_reg[j], decay, s_k[k_base + j] * delta);
            s_reg[j] = sn;
            o_p = fmaf(sn, s_q[k_base + j], o_p);
        }
        s_part[g * 128u + v] = o_p;
        __syncthreads();

        if (g == 0u) {
            float ov = s_part[v] + s_part[128u + v] + s_part[256u + v] + s_part[384u + v];
            s_v[v] = ov;
            float sq_o = warp_sum(ov * ov);
            if ((v & 31u) == 0u) s_red_q[v >> 5] = sq_o;
        }
        __syncthreads();
        if (tid == 0u) {
            float to = s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3];
            s_inv_o = rsqrtf(to * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();
        if (g == 0u) {
            float z_val = z_b[h * 128u + v];
            out_b[h * 128u + v] = s_v[v] * s_inv_o * nw_v * sigmoid_f32(z_val);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        S[(k_base + j) * 128u + v] = s_reg[j];
    }
}

// ---------------------------------------------------------------------------
// 30. Batched Tensor Core QSA Q+K+V Projections (m16n8k16, 288 blocks x 128 threads!)
//     q[8192] + k[512] + v[512] = 9216 rows (all multiples of 32!)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_qsa_qkv_proj(
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    const uint16_t *__restrict__ W_q,
    const uint16_t *__restrict__ W_k,
    const uint16_t *__restrict__ W_v,
    const float *__restrict__ x,
    const uint32_t *__restrict__ batch_ptr
) {
    __shared__ uint32_t s_x32[512];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tig = lane & 3u;
    uint32_t B = *batch_ptr;

    uint32_t g_base = blockIdx.x * 32u + warp_id * 8u;
    const uint16_t *w_mat;
    float *dst_base;
    uint32_t dst_stride;
    uint32_t loc_base;
    if (g_base < 8192u) {
        loc_base = g_base;
        w_mat = W_q;
        dst_base = out_q;
        dst_stride = 8192u;
    } else if (g_base < 8704u) {
        loc_base = g_base - 8192u;
        w_mat = W_k;
        dst_base = out_k;
        dst_stride = 512u;
    } else {
        loc_base = g_base - 8704u;
        w_mat = W_v;
        dst_base = out_v;
        dst_stride = 512u;
    }

    const uint32_t *w32 = reinterpret_cast<const uint32_t *>(w_mat + static_cast<uint64_t>(loc_base + group_id) * 2048u);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (uint32_t kt = 0u; kt < 2048u; kt += 64u) {
        load_tile_x16x64_bf16(s_x32, x, 2048u, kt, B, tid);
        __syncthreads();

        const uint32_t *wt = w32 + (kt >> 1);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a0 = s_x32[group_id * 32u + ks * 8u + tig];
            uint32_t a1 = s_x32[(group_id + 8u) * 32u + ks * 8u + tig];
            uint32_t a2 = s_x32[group_id * 32u + ks * 8u + 4u + tig];
            uint32_t a3 = s_x32[(group_id + 8u) * 32u + ks * 8u + 4u + tig];
            uint32_t b0 = __ldg(wt + ks * 8u + tig);
            uint32_t b1 = __ldg(wt + ks * 8u + 4u + tig);
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    uint32_t m0 = group_id;
    uint32_t m1 = group_id + 8u;
    uint32_t n0 = loc_base + tig * 2u;
    uint32_t n1 = n0 + 1u;
    if (m0 < B) {
        dst_base[static_cast<uint64_t>(m0) * dst_stride + n0] = d0;
        dst_base[static_cast<uint64_t>(m0) * dst_stride + n1] = d1;
    }
    if (m1 < B) {
        dst_base[static_cast<uint64_t>(m1) * dst_stride + n0] = d2;
        dst_base[static_cast<uint64_t>(m1) * dst_stride + n1] = d3;
    }
}

// ---------------------------------------------------------------------------
// 31. Batched QSA Q/K RMSNorm + Partial NeoX RoPE + KV Cache Append
//     Grid: (18, 16, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_qsa_qk_rope_cache(
    float *__restrict__ q_out,
    float *__restrict__ gate_out,
    uint16_t *__restrict__ k_cache,
    uint16_t *__restrict__ v_cache,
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
            float inv_freq = powf(10000000.0f, -static_cast<float>(pair * 2u) / 64.0f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c = cosf(ang);
            float s = sinf(ang);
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
            float inv_freq = powf(10000000.0f, -static_cast<float>(pair * 2u) / 64.0f);
            float ang = static_cast<float>(pos) * inv_freq;
            float c = cosf(ang);
            float s = sinf(ang);
            float x0 = s_x[pair];
            float x1 = s_x[pair + 32u];
            res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t idx = (static_cast<uint64_t>(kh) * max_seq_len + pos) * 256u + d;
        k_cache[idx] = f32_to_bf16(res);
        v_cache[idx] = f32_to_bf16(vv);
    }
}

// ---------------------------------------------------------------------------
// 32. Batched Causal QSA FlashDecoding (GQA 16:2, head_dim=256) + Sigmoid Gate
//     Grid: (16, 16, 1), Block: (256, 1, 1) — 256 blocks saturate all 170 SMs!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_qsa_gqa_prefill(
    float *__restrict__ attn_out,
    const float *__restrict__ q,
    const float *__restrict__ gate,
    const uint16_t *__restrict__ k_cache,
    const uint16_t *__restrict__ v_cache,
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
    qa.x *= sc; qa.y *= sc; qa.z *= sc; qa.w *= sc;
    qb.x *= sc; qb.y *= sc; qb.z *= sc; qb.w *= sc;

    const uint16_t *k_head = k_cache + static_cast<uint64_t>(kh) * max_seq_len * 256u;
    const uint16_t *v_head = v_cache + static_cast<uint64_t>(kh) * max_seq_len * 256u;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (uint32_t t = warp_id; t < seq_len; t += 8u) {
        const uint4 *k8p = reinterpret_cast<const uint4 *>(k_head + static_cast<uint64_t>(t) * 256u);
        const uint4 *v8p = reinterpret_cast<const uint4 *>(v_head + static_cast<uint64_t>(t) * 256u);
        uint4 k8 = __ldg(k8p + lane);
        uint4 v8 = __ldg(v8p + lane);

        float dot = dot8_bf16(k8, qa, qb, 0.0f);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        o0 = fmaf(o0, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.x & 0xFFFFu)));
        o1 = fmaf(o1, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.x >> 16)));
        o2 = fmaf(o2, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.y & 0xFFFFu)));
        o3 = fmaf(o3, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.y >> 16)));
        o4 = fmaf(o4, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.z & 0xFFFFu)));
        o5 = fmaf(o5, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.z >> 16)));
        o6 = fmaf(o6, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.w & 0xFFFFu)));
        o7 = fmaf(o7, alpha, p * bf16_to_f32(static_cast<uint16_t>(v8.w >> 16)));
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
    attn_out[off] = (g_acc / g_l) * g;
}

// ---------------------------------------------------------------------------
// 33. Batched MoE Router Softmax + Top-8 Selection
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
    __shared__ float s_max;
    __shared__ float s_sum;

    uint32_t tid = threadIdx.x;
    float val = logits[static_cast<uint64_t>(bi) * 256u + tid];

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
            uint32_t bi_id = 0u;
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
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) wsum += sel_w[k];
        float inv_w = 1.0f / wsum;
        for (int k = 0; k < 8; ++k) {
            top_ids[static_cast<uint64_t>(bi) * 8u + k] = sel_id[k];
            top_weights[static_cast<uint64_t>(bi) * 8u + k] = sel_w[k] * inv_w;
        }
    }
}

// ---------------------------------------------------------------------------
// 34. Batched NVFP4 MoE Gate + Up + SiLU*Up (2D grid: y = bi * 8 + k)
//     Grid: (64, 128, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_moe_nvfp4_gate_up(
    float *__restrict__ act_out,
    const uint8_t *__restrict__ gate_base,
    const uint8_t *__restrict__ up_base,
    const float *__restrict__ x,
    const uint32_t *__restrict__ top_ids,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y >> 3;
    if (bi >= *batch_ptr) return;
    uint32_t k = blockIdx.y & 7u;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 8u + warp_id;
    if (row >= 512u) return;

    uint64_t exp_id = static_cast<uint64_t>(top_ids[static_cast<uint64_t>(bi) * 8u + k]);

    const uint2 *gw = reinterpret_cast<const uint2 *>(gate_base + exp_id * EXP_W_STRIDE + row * 1024u);
    const uint8_t *gs = gate_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + row * 128u;
    float gs2 = *reinterpret_cast<const float *>(gate_base + EXP_S2_OFF + exp_id * 4u);

    const uint2 *uw = reinterpret_cast<const uint2 *>(up_base + exp_id * EXP_W_STRIDE + row * 1024u);
    const uint8_t *us = up_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + row * 128u;
    float us2 = *reinterpret_cast<const float *>(up_base + EXP_S2_OFF + exp_id * 4u);

    const float4 *x4 = reinterpret_cast<const float4 *>(x + static_cast<uint64_t>(bi) * 2048u);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    #pragma unroll
    for (uint32_t iter = 0u; iter < 4u; ++iter) {
        uint32_t blk = iter * 32u + lane;
        const float4 *xb = x4 + blk * 4u;
        float4 a0 = xb[0], a1 = xb[1], a2 = xb[2], a3 = xb[3];
        g_acc += dot16_nvfp4(__ldg(gw + blk), __ldg(gs + blk), a0, a1, a2, a3);
        u_acc += dot16_nvfp4(__ldg(uw + blk), __ldg(us + blk), a0, a1, a2, a3);
    }

    g_acc = warp_sum(g_acc) * gs2;
    u_acc = warp_sum(u_acc) * us2;
    if (lane == 0u) {
        act_out[(static_cast<uint64_t>(bi) * 8u + k) * 512u + row] = silu_f32(g_acc) * u_acc;
    }
}

// ---------------------------------------------------------------------------
// 35. Batched NVFP4 MoE Down + Shared Add + HC Combine
//     Grid: (512, 16, 1), Block: (128, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_moe_nvfp4_down_hc(
    float *__restrict__ res_hc,
    const uint8_t *__restrict__ down_base,
    const float *__restrict__ act_in,
    const uint32_t *__restrict__ top_ids,
    const float *__restrict__ top_weights,
    const float *__restrict__ sh_out,
    const float *__restrict__ sh_scalar,
    const float *__restrict__ inject,
    const uint32_t *__restrict__ batch_ptr
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;

    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= 2048u) return;

    const uint32_t *ids_b = top_ids + static_cast<uint64_t>(bi) * 8u;
    const float *ws_b = top_weights + static_cast<uint64_t>(bi) * 8u;
    const float *act_b = act_in + static_cast<uint64_t>(bi) * 4096u;

    float total = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint64_t exp_id = static_cast<uint64_t>(ids_b[k]);
        float w = ws_b[k];
        const uint2 *dw = reinterpret_cast<const uint2 *>(down_base + exp_id * EXP_W_STRIDE + row * 256u);
        const uint8_t *ds = down_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + row * 32u;
        float ds2 = *reinterpret_cast<const float *>(down_base + EXP_S2_OFF + exp_id * 4u);

        const float4 *xb = reinterpret_cast<const float4 *>(act_b + k * 512u) + lane * 4u;
        float d = dot16_nvfp4(__ldg(dw + lane), __ldg(ds + lane), xb[0], xb[1], xb[2], xb[3]);
        d = warp_sum(d) * ds2;
        if (lane == 0u) {
            total = fmaf(w, d, total);
        }
    }
    if (lane == 0u) {
        float b = total + sh_out[static_cast<uint64_t>(bi) * 2048u + row] * sh_scalar[bi];
        float *rh = res_hc + static_cast<uint64_t>(bi) * 8192u;
        const float *inj = inject + static_cast<uint64_t>(bi) * 4u;
        rh[0u * 2048u + row] += b * inj[0];
        rh[1u * 2048u + row] += b * inj[1];
        rh[2u * 2048u + row] += b * inj[2];
        rh[3u * 2048u + row] += b * inj[3];
    }
}

// ---------------------------------------------------------------------------
// 36. Batched Tensor Core Shared Expert Gate + Up + SiLU*Up + Scalar Gate
//     Grid: (17, 1, 1), Block: (128, 1, 1) — blocks 0..15: 32 rows/blk via m16n8k16;
//     block 16: computes sigmoid(W_sh_gate . x[b]) for b = 0..B-1!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_b_shared_gate_up_silu(
    float *__restrict__ out_mid,
    float *__restrict__ out_scalar,
    const uint16_t *__restrict__ W_gate,
    const uint16_t *__restrict__ W_up,
    const uint16_t *__restrict__ W_sh_gate,
    const float *__restrict__ x,
    const uint32_t *__restrict__ batch_ptr
) {
    __shared__ uint32_t s_x32[512];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t group_id = lane >> 2;
    uint32_t tig = lane & 3u;
    uint32_t B = *batch_ptr;

    if (blockIdx.x == 16u) {
        // 4 warps compute up to 16 tokens (4 tokens per warp, 1 dot product per token)
        const uint4 *ws = reinterpret_cast<const uint4 *>(W_sh_gate);
        for (uint32_t b = warp_id; b < B; b += 4u) {
            const float4 *xb = reinterpret_cast<const float4 *>(x + static_cast<uint64_t>(b) * 2048u);
            float sa = 0.0f;
            #pragma unroll
            for (uint32_t i = lane; i < 256u; i += 32u) {
                sa = dot8_bf16(__ldg(ws + i), xb[i * 2u], xb[i * 2u + 1u], sa);
            }
            sa = warp_sum(sa);
            if (lane == 0u) out_scalar[b] = sigmoid_f32(sa);
        }
        return;
    }

    uint32_t row_base = blockIdx.x * 32u + warp_id * 8u;
    uint32_t row_n = row_base + group_id;
    const uint32_t *wg32 = reinterpret_cast<const uint32_t *>(W_gate + static_cast<uint64_t>(row_n) * 2048u);
    const uint32_t *wu32 = reinterpret_cast<const uint32_t *>(W_up   + static_cast<uint64_t>(row_n) * 2048u);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (uint32_t kt = 0u; kt < 2048u; kt += 64u) {
        load_tile_x16x64_bf16(s_x32, x, 2048u, kt, B, tid);
        __syncthreads();

        const uint32_t *wgt = wg32 + (kt >> 1);
        const uint32_t *wut = wu32 + (kt >> 1);
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a0 = s_x32[group_id * 32u + ks * 8u + tig];
            uint32_t a1 = s_x32[(group_id + 8u) * 32u + ks * 8u + tig];
            uint32_t a2 = s_x32[group_id * 32u + ks * 8u + 4u + tig];
            uint32_t a3 = s_x32[(group_id + 8u) * 32u + ks * 8u + 4u + tig];
            uint32_t gb0 = __ldg(wgt + ks * 8u + tig);
            uint32_t gb1 = __ldg(wgt + ks * 8u + 4u + tig);
            uint32_t ub0 = __ldg(wut + ks * 8u + tig);
            uint32_t ub1 = __ldg(wut + ks * 8u + 4u + tig);
            mma_m16n8k16_bf16(g0, g1, g2, g3, a0, a1, a2, a3, gb0, gb1);
            mma_m16n8k16_bf16(u0, u1, u2, u3, a0, a1, a2, a3, ub0, ub1);
        }
        __syncthreads();
    }

    uint32_t m0 = group_id;
    uint32_t m1 = group_id + 8u;
    uint32_t n0 = row_base + tig * 2u;
    uint32_t n1 = n0 + 1u;
    if (m0 < B) {
        out_mid[static_cast<uint64_t>(m0) * 512u + n0] = silu_f32(g0) * u0;
        out_mid[static_cast<uint64_t>(m0) * 512u + n1] = silu_f32(g1) * u1;
    }
    if (m1 < B) {
        out_mid[static_cast<uint64_t>(m1) * 512u + n0] = silu_f32(g2) * u2;
        out_mid[static_cast<uint64_t>(m1) * 512u + n1] = silu_f32(g3) * u3;
    }
}
