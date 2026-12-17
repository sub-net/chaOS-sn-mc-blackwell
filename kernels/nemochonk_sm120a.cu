// Clean-room sm_120a (NVIDIA Blackwell GB202) Ring-0 CUDA kernels for
// Mistral 5 NemoChonk-Nano-95B (`CHNC4MX4` / `CHNCKERN`, native MXFP4 routed experts).
//
// Constraints enforced by `tools/build_kernels.py --target nemochonk`:
// - Zero external CALL.ABS, zero gmem relocations, zero non-zero constant banks, 0 B stack frame.
// - Static shared memory <= 49,152 B per kernel.
// - Parameter structs match `crates/inference/src/nemochonk.rs` (`PNc*`) verbatim.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr int NC_WIDTH = 3072;
static constexpr int NC_VOCAB = 262144;
static constexpr int NC_EXPERTS = 512;
static constexpr int NC_TOPK = 10;
static constexpr int NC_LATENT = 768;
static constexpr int NC_INTER = 4096;
static constexpr int NC_DSA_TOPK = 2048;
static constexpr int NC_DSA_ROW_BYTES = 672; // K[256] + V[256] + IK[128] + scales[5*4] + 12B pad
static constexpr uint64_t NC_EXPERT_W1_DATA_OFF = 0ULL;
static constexpr uint64_t NC_EXPERT_W1_SCALE_OFF = 1572864ULL;
static constexpr uint64_t NC_EXPERT_W2_DATA_OFF = 1671168ULL;
static constexpr uint64_t NC_EXPERT_W2_SCALE_OFF = 3244032ULL;
static constexpr uint64_t NC_EXPERT_STRIDE = 3342336ULL;

static constexpr uint64_t NC_GDP_CONV_Q_OFF = 0ULL;
static constexpr uint64_t NC_GDP_CONV_K_OFF = 36864ULL;
static constexpr uint64_t NC_GDP_CONV_V_OFF = 147456ULL;

// ---------------------------------------------------------------------------
// Device primitives (inlined, sm_120a native PTX)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float nc_warp_sum(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, d);
    }
    return x;
}

__device__ __forceinline__ float nc_warp_max(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
    }
    return x;
}

__device__ __forceinline__ float nc_bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

__device__ __forceinline__ uint16_t nc_f32_to_bf16_rn(float f) {
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float nc_ue8m0_f32(uint32_t u) {
    uint32_t bits = u << 23;
    bits = (u == 0u) ? 0x00400000u : bits;
    bits = (u == 0xFFu) ? 0u : bits;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void nc_e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(w));
}

__device__ __forceinline__ float4 nc_e4m3x4_f32(uint32_t packed) {
    uint32_t lo, hi;
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2;\n"
        " cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi)
        : "r"(packed));
    float2 a = __half22float2(*reinterpret_cast<const __half2*>(&lo));
    float2 b = __half22float2(*reinterpret_cast<const __half2*>(&hi));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint32_t nc_f32x4_to_e4m3x4(float4 v) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(v.x), "f"(v.y));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(v.z), "f"(v.w));
    return ((uint32_t)lo) | (((uint32_t)hi) << 16);
}

__device__ __forceinline__ float nc_dot8_mxfp4(uint32_t packed, float4 x0, float4 x1) {
    uint32_t pairs[4];
    nc_e2m1x8_f16x2(packed, pairs);
    float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&pairs[0]));
    float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&pairs[1]));
    float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&pairs[2]));
    float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&pairs[3]));
    return (w0.x * x0.x + w0.y * x0.y) + (w1.x * x0.z + w1.y * x0.w)
         + (w2.x * x1.x + w2.y * x1.y) + (w3.x * x1.z + w3.y * x1.w);
}

__device__ __forceinline__ float nc_clamped_relu2_val(float v) {
    float a = 16.0f * tanhf(fmaxf(v, 0.0f) * (1.0f / 16.0f));
    return a * a;
}

__device__ __forceinline__ uint32_t nc_score_key(float f) {
    uint32_t bits = (f == 0.0f) ? 0u : __float_as_uint(f);
    return bits ^ ((bits >> 31) ? 0xFFFFFFFFu : 0x80000000u);
}

// ---------------------------------------------------------------------------
// [0] k_nc_init_wide: grid=(12, batch), block=256
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_init_wide(
    float* __restrict__ streams,
    const uint16_t* __restrict__ embed_bf16,
    const uint32_t* __restrict__ batch_ptr
) {
    const uint32_t r = blockIdx.y;
    if (r >= *batch_ptr) return;
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= (uint32_t)NC_WIDTH) return;
    const float x = nc_bf16_to_f32(embed_bf16[(size_t)r * NC_WIDTH + i]);
    float* dst = streams + (size_t)r * (3 * NC_WIDTH);
    dst[i] = x;
    dst[NC_WIDTH + i] = x;
    dst[2 * NC_WIDTH + i] = x;
}

// ---------------------------------------------------------------------------
// [1] k_nc_wide_read_norm: grid=(batch), block=256
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_wide_read_norm(
    float* __restrict__ out_x,
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    const uint32_t* __restrict__ batch_ptr
) {
    const uint32_t r = blockIdx.x;
    if (r >= *batch_ptr) return;
    __shared__ float s_sum[8];
    const uint32_t t = threadIdx.x;
    const float a = nc_sigmoid(read_logit[0]);
    const float b = nc_sigmoid(read_logit[1]);
    const float c = nc_sigmoid(read_logit[2]);
    const float* st = streams + (size_t)r * (3 * NC_WIDTH);
    float val[12];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const uint32_t j = t + (uint32_t)(k * 256);
        float v = a * st[j] + b * st[NC_WIDTH + j] + c * st[2 * NC_WIDTH + j];
        val[k] = v;
        ss = fmaf(v, v, ss);
    }
    ss = nc_warp_sum(ss);
    if ((t & 31u) == 0u) s_sum[t >> 5] = ss;
    __syncthreads();
    float tot = nc_warp_sum((t & 31u) < 8u ? s_sum[t & 31u] : 0.0f);
    const float inv = rsqrtf(tot * (1.0f / (float)NC_WIDTH) + 1.0e-5f);
    float* dst = out_x + (size_t)r * NC_WIDTH;
#pragma unroll
    for (int k = 0; k < 12; ++k) {
        const uint32_t j = t + (uint32_t)(k * 256);
        dst[j] = val[k] * inv * norm_w[j];
    }
}

// ---------------------------------------------------------------------------
// [2] k_nc_wide_write: grid=(12, batch), block=256
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_wide_write(
    float* __restrict__ streams,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    const float* __restrict__ y,
    const float* __restrict__ extra,
    const uint32_t* __restrict__ batch_ptr
) {
    const uint32_t r = blockIdx.y;
    if (r >= *batch_ptr) return;
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= (uint32_t)NC_WIDTH) return;
    const size_t base = (size_t)r * NC_WIDTH + i;
    const float x = y[base] + (extra != nullptr ? extra[base] : 0.0f);
    float* st = streams + (size_t)r * (3 * NC_WIDTH);
#pragma unroll
    for (int s = 0; s < 3; ++s) {
        const float ret = 1.0f - 0.1f * nc_sigmoid(-retention_logit[s]);
        const float sc = 2.0f * nc_sigmoid(write_logit[s]);
        st[s * NC_WIDTH + i] = fmaf(sc, x, ret * st[s * NC_WIDTH + i]);
    }
}

// ---------------------------------------------------------------------------
// [3] k_nc_bf16_matvec: grid=((n_out+3)/4), block=128 (4 warps, 1 warp/row, B=1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_bf16_matvec(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t n_out,
    uint32_t k_in
) {
    (void)batch_ptr;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp;
    if (row >= n_out) return;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + (size_t)row * k_in);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint32_t n_vec = k_in >> 3; // 8 bf16 per uint4
    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        uint4 wv = w_row[i];
        float4 a0 = x4[2u * i];
        float4 a1 = x4[2u * i + 1u];
        float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        acc = fmaf(p0.x, a0.x, acc);
        acc = fmaf(p0.y, a0.y, acc);
        acc = fmaf(p1.x, a0.z, acc);
        acc = fmaf(p1.y, a0.w, acc);
        acc = fmaf(p2.x, a1.x, acc);
        acc = fmaf(p2.y, a1.y, acc);
        acc = fmaf(p3.x, a1.z, acc);
        acc = fmaf(p3.y, a1.w, acc);
    }
    acc = nc_warp_sum(acc);
    if (lane == 0u) out[row] = acc;
}

// ---------------------------------------------------------------------------
// [4] k_nc_bf16_gemm: Batched BF16 Tensor Core GEMM (BM=32, BN=64, BK=32)
//     grid=((n_out+63)/64, (batch+31)/32), block=128 (4 warps: 2x2 of 16x32)
//     out[B, N] = x[B, K] @ w[N, K]^T
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 3) k_nc_bf16_gemm(
    float* __restrict__ out,
    const float* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t n_out,
    uint32_t k_in
) {
    const uint32_t B = *batch_ptr;
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t n0 = blockIdx.x * 64u;
    if (m0 >= B || n0 >= n_out) return;

    __shared__ __align__(16) uint16_t sm_a[32][40]; // 80 B/row: 16B-aligned + bank-conflict-free
    __shared__ __align__(16) uint16_t sm_b[64][40];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = (warp >> 1) * 16u; // 0 or 16
    const uint32_t wn = (warp & 1u) * 32u; // 0 or 32

    float acc[4][4]; // 4 n-tiles (each 8 cols) x 4 frags
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int f = 0; f < 4; ++f) acc[nt][f] = 0.0f;
    }

    for (uint32_t k0 = 0; k0 < k_in; k0 += 32u) {
        // Load A tile [32, 32] FP32 -> BF16 (128 threads x 8 elems = 1024 elems)
#pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            const uint32_t idx = pass * 128u + tid; // 0..255 (each loads 4 floats)
            const uint32_t r = idx >> 3;            // 0..31
            const uint32_t c = (idx & 7u) << 2;     // 0,4,8..28
            const uint32_t gm = m0 + r;
            if (gm < B && (k0 + c) < k_in) {
                float4 v = *reinterpret_cast<const float4*>(x + (size_t)gm * k_in + k0 + c);
                sm_a[r][c + 0] = nc_f32_to_bf16_rn(v.x);
                sm_a[r][c + 1] = nc_f32_to_bf16_rn(v.y);
                sm_a[r][c + 2] = nc_f32_to_bf16_rn(v.z);
                sm_a[r][c + 3] = nc_f32_to_bf16_rn(v.w);
            } else {
                sm_a[r][c + 0] = 0;
                sm_a[r][c + 1] = 0;
                sm_a[r][c + 2] = 0;
                sm_a[r][c + 3] = 0;
            }
        }
        // Load B tile [64, 32] BF16 (128 threads x 16 bf16 = 2048 elems, 2 passes of uint4)
#pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            const uint32_t idx = pass * 128u + tid; // 0..255 (each loads 8 bf16)
            const uint32_t r = idx >> 2;            // 0..63
            const uint32_t c = (idx & 3u) << 3;     // 0,8,16,24
            const uint32_t gn = n0 + r;
            if (gn < n_out && (k0 + c) < k_in) {
                uint4 v = *reinterpret_cast<const uint4*>(w + (size_t)gn * k_in + k0 + c);
                *reinterpret_cast<uint4*>(&sm_b[r][c]) = v;
            } else {
                *reinterpret_cast<uint4*>(&sm_b[r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2 k-steps of m16n8k16
#pragma unroll
        for (uint32_t ks = 0; ks < 2u; ++ks) {
            const uint32_t kk = ks * 16u;
            const uint32_t ar0 = wm + (lane >> 2);
            const uint32_t ar1 = ar0 + 8u;
            const uint32_t ac0 = kk + (lane & 3u) * 2u;
            const uint32_t ac1 = ac0 + 8u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[ar0][ac0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[ar1][ac0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[ar0][ac1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[ar1][ac1]);
#pragma unroll
            for (uint32_t nt = 0; nt < 4u; ++nt) {
                const uint32_t br = wn + nt * 8u + (lane >> 2);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[br][ac0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[br][ac1]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    // Store C tile [32, 64]
    const uint32_t r0 = m0 + wm + (lane >> 2);
    const uint32_t r1 = r0 + 8u;
    const uint32_t c_sub = (lane & 3u) * 2u;
#pragma unroll
    for (uint32_t nt = 0; nt < 4u; ++nt) {
        const uint32_t c0 = n0 + wn + nt * 8u + c_sub;
        if (r0 < B) {
            if (c0 < n_out) out[(size_t)r0 * n_out + c0] = acc[nt][0];
            if (c0 + 1u < n_out) out[(size_t)r0 * n_out + c0 + 1u] = acc[nt][1];
        }
        if (r1 < B) {
            if (c0 < n_out) out[(size_t)r1 * n_out + c0] = acc[nt][2];
            if (c0 + 1u < n_out) out[(size_t)r1 * n_out + c0 + 1u] = acc[nt][3];
        }
    }
}

// ---------------------------------------------------------------------------
// [5] k_nc_clamped_relu2: grid=((row_len+255)/256, batch), block=256
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_clamped_relu2(
    float* __restrict__ x,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t row_len,
    uint32_t _pad
) {
    (void)_pad;
    const uint32_t r = blockIdx.y;
    if (r >= *batch_ptr) return;
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= row_len) return;
    const size_t idx = (size_t)r * row_len + i;
    x[idx] = nc_clamped_relu2_val(x[idx]);
}

// ---------------------------------------------------------------------------
// [6] k_nc_gdp_conv_silu: grid=(42), block=128 (168 warps = 24 Q + 72 K + 72 V)
// ---------------------------------------------------------------------------
template <int N, int D>
__device__ __forceinline__ void nc_convolve_head(
    int head, int lane, float* input, float* hist_base, const float* taps
) {
    float x[D / 32];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < D / 32; ++j) {
        const int i = head * D + lane + j * 32;
        const float4 t = reinterpret_cast<const float4*>(taps)[i];
        float* h0 = hist_base;
        float* h1 = hist_base + N;
        float* h2 = hist_base + 2 * N;
        const float a = h0[i], b = h1[i], c = h2[i], d = input[i];
        h0[i] = b;
        h1[i] = c;
        h2[i] = d;
        const float f = fmaf(t.w, d, fmaf(t.z, c, fmaf(t.y, b, t.x * a)));
        x[j] = f * nc_sigmoid(f);
        ss = fmaf(x[j], x[j], ss);
    }
    const float norm = (D == 128) ? rsqrtf(nc_warp_sum(ss) + 1.0e-6f) : 1.0f;
#pragma unroll
    for (int j = 0; j < D / 32; ++j) {
        input[head * D + lane + j * 32] = x[j] * norm;
    }
}

extern "C" __global__ void k_nc_gdp_conv_silu(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    float* __restrict__ beta,
    float* __restrict__ decay,
    const float* __restrict__ conv_q_w,
    const float* __restrict__ conv_k_w,
    const float* __restrict__ conv_v_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint8_t* __restrict__ state_base,
    const uint32_t* __restrict__ batch_ptr
) {
    const int head = (int)(blockIdx.x * 4u + (threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31u);
    if (head >= 168) return;
    const uint32_t B = *batch_ptr;
    float* hist_q = reinterpret_cast<float*>(state_base + NC_GDP_CONV_Q_OFF);
    float* hist_k = reinterpret_cast<float*>(state_base + NC_GDP_CONV_K_OFF);
    float* hist_v = reinterpret_cast<float*>(state_base + NC_GDP_CONV_V_OFF);

    for (uint32_t r = 0; r < B; ++r) {
        if (head < 24) {
            nc_convolve_head<3072, 128>(head, lane, q + (size_t)r * 3072, hist_q, conv_q_w);
            if (lane == 0) {
                const size_t idx = (size_t)r * 24 + head;
                const float dt = decay[idx] + dt_bias[head];
                const float sp = (dt > 20.0f) ? dt : log1pf(__expf(dt));
                decay[idx] = __expf(-__expf(a_log[head]) * sp);
            }
        } else if (head < 96) {
            const int kh = head - 24;
            nc_convolve_head<9216, 128>(kh, lane, k + (size_t)r * 9216, hist_k, conv_k_w);
            if (lane == 0) {
                const size_t idx = (size_t)r * 72 + kh;
                beta[idx] = nc_sigmoid(beta[idx]);
            }
        } else {
            const int vh = head - 96;
            nc_convolve_head<4608, 64>(vh, lane, v + (size_t)r * 4608, hist_v, conv_v_w);
        }
    }
}

// ---------------------------------------------------------------------------
// [7] k_nc_gdp_recur: grid=(16, 24), block=128 (4 warps/block -> 64 v-channels x 24 heads)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_gdp_recur(
    float* __restrict__ y,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const float* __restrict__ decay,
    float* __restrict__ state_s,
    const uint32_t* __restrict__ batch_ptr
) {
    const int h = (int)blockIdx.y;
    const int vc = (int)(blockIdx.x * 4u + (threadIdx.x >> 5));
    const int lane = (int)(threadIdx.x & 31u);
    if (h >= 24 || vc >= 64) return;
    const uint32_t B = *batch_ptr;
    float* s_row = state_s + ((size_t)h * 64 + vc) * 128;

    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = s_row[lane + i * 32];

    for (uint32_t r = 0; r < B; ++r) {
        const size_t head = (size_t)r * 24 + h;
        const float g = decay[head];
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= g;

#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const size_t j = head * 3 + step;
            const float* kj = k + j * 128;
            float kv[4];
            float pred = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kv[i] = kj[lane + i * 32];
                pred = fmaf(s[i], kv[i], pred);
            }
            const float delta = (v[j * 64 + vc] - nc_warp_sum(pred)) * beta[j];
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] = fmaf(delta, kv[i], s[i]);
        }

        const float* qh = q + head * 128;
        float out_v = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) out_v = fmaf(s[i], qh[lane + i * 32], out_v);
        out_v = nc_warp_sum(out_v) * 0.08838834764831845f; // rsqrt(128)
        if (lane == 0) {
            const float gt = gate[head * 64 + vc];
            y[head * 64 + vc] = out_v * gt * nc_sigmoid(gt);
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) s_row[lane + i * 32] = s[i];
}

// ---------------------------------------------------------------------------
// [8] k_nc_gdp_gated_norm: grid=(24, batch), block=32 (1 warp per 64-dim head)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_gdp_gated_norm(
    float* __restrict__ y,
    const float* __restrict__ o_norm,
    const uint32_t* __restrict__ batch_ptr
) {
    const uint32_t r = blockIdx.y;
    if (r >= *batch_ptr) return;
    const uint32_t j = blockIdx.x * 64u + threadIdx.x;
    const size_t idx = (size_t)r * 1536u + j;
    const float a = y[idx];
    const float b = y[idx + 32u];
    const float inv = rsqrtf(nc_warp_sum(a * a + b * b) * (1.0f / 64.0f) + 1.0e-5f);
    y[idx] = a * inv * o_norm[j];
    y[idx + 32u] = b * inv * o_norm[j + 32u];
}

// ---------------------------------------------------------------------------
// [9] k_nc_layernorm: grid=(batch), block=128 (affine LayerNorm eps=1e-6, dim=128 or 3072)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_layernorm(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    const uint32_t* __restrict__ batch_ptr,
    uint32_t dim,
    uint32_t _pad
) {
    (void)_pad;
    const uint32_t r = blockIdx.x;
    if (r >= *batch_ptr) return;
    __shared__ float s_m[4];
    __shared__ float s_v[4];
    const uint32_t tid = threadIdx.x;
    const float* xr = x + (size_t)r * dim;
    float* yr = out + (size_t)r * dim;

    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) sum += xr[i];
    sum = nc_warp_sum(sum);
    if ((tid & 31u) == 0u) s_m[tid >> 5] = sum;
    __syncthreads();
    const float mean = (s_m[0] + s_m[1] + s_m[2] + s_m[3]) / (float)dim;

    float var = 0.0f;
    for (uint32_t i = tid; i < dim; i += 128u) {
        float d = xr[i] - mean;
        var = fmaf(d, d, var);
    }
    var = nc_warp_sum(var);
    if ((tid & 31u) == 0u) s_v[tid >> 5] = var;
    __syncthreads();
    const float inv = rsqrtf((s_v[0] + s_v[1] + s_v[2] + s_v[3]) / (float)dim + 1.0e-6f);

    for (uint32_t i = tid; i < dim; i += 128u) {
        yr[i] = fmaf((xr[i] - mean) * inv, w[i], b[i]);
    }
}

// ---------------------------------------------------------------------------
// [10] k_nc_dsa_store_fp8: grid=(batch), block=160 (5 warps: K0, K1, V0, V1, IK)
//      Row layout (672 B): K[256] @0, V[256] @256, IK[128] @512, scales[5] @640
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_dsa_store_fp8(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ ik,
    uint8_t* __restrict__ kv_layer_base,
    const uint32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ batch_ptr
) {
    const uint32_t r = blockIdx.x;
    if (r >= *batch_ptr) return;
    const uint32_t group = threadIdx.x >> 5; // 0..4
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pos = (*pos_ptr) + r;
    uint8_t* row = kv_layer_base + (size_t)pos * NC_DSA_ROW_BYTES;

    const float* src = (group < 2u) ? (k + (size_t)r * 256u + (group & 1u) * 128u)
                     : (group < 4u) ? (v + (size_t)r * 256u + (group & 1u) * 128u)
                                    : (ik + (size_t)r * 128u);
    const float4 vals = *reinterpret_cast<const float4*>(src + lane * 4u);
    const float m = nc_warp_max(fmaxf(fmaxf(fabsf(vals.x), fabsf(vals.y)), fmaxf(fabsf(vals.z), fabsf(vals.w))));
    const float scale = __uint_as_float((__float_as_uint(__fdiv_rn(m, 448.0f)) + 0x007FFFFFu) & 0x7F800000u);
    const float inv = (scale == 0.0f) ? 0.0f : __frcp_rn(scale);
    const uint32_t packed = nc_f32x4_to_e4m3x4(make_float4(vals.x * inv, vals.y * inv, vals.z * inv, vals.w * inv));

    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(row + group * 128u);
    dst_u32[lane] = packed;
    if (lane == 0u) {
        reinterpret_cast<float*>(row + 640u)[group] = scale;
    }
}

// ---------------------------------------------------------------------------
// [11] k_nc_dsa_index_score: grid=(256), block=256 (persistent stride over 0..=q_pos)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_dsa_index_score(
    uint32_t* __restrict__ scores_out,
    const float* __restrict__ iq,
    const float* __restrict__ iw,
    const uint8_t* __restrict__ kv_layer_base,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t row_idx,
    uint32_t _pad
) {
    (void)_pad;
    const uint32_t q_pos = (*pos_ptr) + row_idx;
    if (q_pos < (uint32_t)NC_DSA_TOPK) return;

    __shared__ float sm_iq[4][128];
    __shared__ float sm_iw[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    // First 4 warps FP8-quantize iq[0..4][128] and fold scale into iw[0..4]
    if (warp < 4u) {
        const float* src = iq + ((size_t)row_idx * 4u + warp) * 128u;
        const float4 v = *reinterpret_cast<const float4*>(src + lane * 4u);
        const float m = nc_warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        const float sc = __uint_as_float((__float_as_uint(__fdiv_rn(m, 448.0f)) + 0x007FFFFFu) & 0x7F800000u);
        const float inv = (sc == 0.0f) ? 0.0f : __frcp_rn(sc);
        const uint32_t q4 = nc_f32x4_to_e4m3x4(make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv));
        const float4 dq = nc_e4m3x4_f32(q4);
        *reinterpret_cast<float4*>(&sm_iq[warp][lane * 4u]) = dq;
        if (lane == 0u) sm_iw[warp] = iw[(size_t)row_idx * 4u + warp] * sc;
    }
    __syncthreads();

    const uint32_t total_warps = gridDim.x * 8u;
    const uint32_t g_warp = blockIdx.x * 8u + warp;
    const uint32_t n_keys = q_pos + 1u;

    for (uint32_t j = g_warp; j < n_keys; j += total_warps) {
        const uint8_t* row = kv_layer_base + (size_t)j * NC_DSA_ROW_BYTES;
        const uint32_t ik_p = reinterpret_cast<const uint32_t*>(row + 512u)[lane];
        const float ik_sc = reinterpret_cast<const float*>(row + 640u)[4];
        const float4 ik = nc_e4m3x4_f32(ik_p);
        float tot = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 qv = *reinterpret_cast<const float4*>(&sm_iq[h][lane * 4u]);
            float d = qv.x * ik.x + qv.y * ik.y + qv.z * ik.z + qv.w * ik.w;
            d = nc_warp_sum(d) * ik_sc;
            tot = fmaf(sm_iw[h], fmaxf(d, 0.0f), tot);
        }
        if (lane == 0u) {
            scores_out[j] = nc_score_key(tot);
        }
    }
}

// ---------------------------------------------------------------------------
// [12] k_nc_dsa_topk2048: grid=(1), block=512 (3-pass radix threshold + collect)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_dsa_topk2048(
    uint32_t* __restrict__ topk_ids_out,
    const uint32_t* __restrict__ scores_in,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t row_idx,
    uint32_t _pad
) {
    (void)_pad;
    const uint32_t q_pos = (*pos_ptr) + row_idx;
    if (q_pos < (uint32_t)NC_DSA_TOPK) return;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_need;
    __shared__ uint32_t s_write_cnt;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t n = q_pos + 1u;

    if (tid == 0u) {
        s_prefix = 0u;
        s_need = (uint32_t)NC_DSA_TOPK;
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 3; ++pass) {
        const uint32_t shift = (pass == 0) ? 21u : (pass == 1 ? 10u : 0u);
        const uint32_t bins = (pass == 2) ? 1024u : 2048u;
        for (uint32_t i = tid; i < bins; i += 512u) s_hist[i] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        for (uint32_t j = tid; j < n; j += 512u) {
            const uint32_t key = scores_in[j];
            if ((key & mask) == pref) {
                const uint32_t digit = (key >> shift) & (bins - 1u);
                const uint32_t grp = __match_any_sync(__activemask(), digit);
                if (lane == (uint32_t)(__ffs(grp) - 1)) {
                    atomicAdd(&s_hist[digit], (uint32_t)__popc(grp));
                }
            }
        }
        __syncthreads();

        // Single-thread descending scan over <= 2048 bins (< 2 us)
        if (tid == 0u) {
            uint32_t rem = s_need;
            uint32_t win = 0u;
            for (int b = (int)bins - 1; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (c >= rem) {
                    win = (uint32_t)b;
                    break;
                }
                rem -= c;
            }
            s_prefix = pref | (win << shift);
            s_need = rem;
        }
        mask |= (bins - 1u) << shift;
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    uint32_t* dst = topk_ids_out + (size_t)row_idx * NC_DSA_TOPK;

    if (tid == 0u) {
        s_write_cnt = 0u;
    }
    __syncthreads();

    // Pass A: collect all strictly greater keys
    for (uint32_t j = tid; j < n; j += 512u) {
        if (scores_in[j] > thresh) {
            uint32_t slot = atomicAdd(&s_write_cnt, 1u);
            if (slot < (uint32_t)NC_DSA_TOPK) dst[slot] = j;
        }
    }
    __syncthreads();

    // Pass B: deterministic earliest ties for keys == thresh
    if (tid == 0u) {
        uint32_t w = s_write_cnt;
        for (uint32_t j = 0; j < n && w < (uint32_t)NC_DSA_TOPK; ++j) {
            if (scores_in[j] == thresh) {
                dst[w++] = j;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// [13] k_nc_dsa_mqa_attn: grid=(16, batch), block=128 (4 warps split KV keys)
//      16 Q heads, 1 KV head, D=256, NoPE, scale = rsqrt(256) = 0.0625
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_dsa_mqa_attn(
    float* __restrict__ y_out,
    const float* __restrict__ q,
    const uint8_t* __restrict__ kv_layer_base,
    const uint32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ pos_ptr,
    const uint32_t* __restrict__ batch_ptr
) {
    const uint32_t r = blockIdx.y;
    if (r >= *batch_ptr) return;
    const uint32_t head = blockIdx.x;
    if (head >= 16u) return;

    __shared__ float sm_acc[4][256];
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];

    const uint32_t warp = threadIdx.x >> 5; // 0..3
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t q_pos = (*pos_ptr) + r;
    const bool sparse = (q_pos >= (uint32_t)NC_DSA_TOPK);
    const uint32_t n_keys = sparse ? (uint32_t)NC_DSA_TOPK : (q_pos + 1u);
    const uint32_t* row_ids = sparse ? (topk_ids + (size_t)r * NC_DSA_TOPK) : nullptr;

    const float* q_ptr = q + ((size_t)r * 16u + head) * 256u;
    const float4 q0 = *reinterpret_cast<const float4*>(q_ptr + lane * 4u);
    const float4 q1 = *reinterpret_cast<const float4*>(q_ptr + 128u + lane * 4u);

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float o0x = 0.0f, o0y = 0.0f, o0z = 0.0f, o0w = 0.0f;
    float o1x = 0.0f, o1y = 0.0f, o1z = 0.0f, o1w = 0.0f;

    for (uint32_t idx = warp; idx < n_keys; idx += 4u) {
        const uint32_t kj = sparse ? row_ids[idx] : idx;
        const uint8_t* row = kv_layer_base + (size_t)kj * NC_DSA_ROW_BYTES;
        const float* sc = reinterpret_cast<const float*>(row + 640u);
        const float4 k0 = nc_e4m3x4_f32(reinterpret_cast<const uint32_t*>(row)[lane]);
        const float4 k1 = nc_e4m3x4_f32(reinterpret_cast<const uint32_t*>(row + 128u)[lane]);
        const float d0 = (q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w) * sc[0];
        const float d1 = (q1.x * k1.x + q1.y * k1.y + q1.z * k1.z + q1.w * k1.w) * sc[1];
        const float score = nc_warp_sum(d0 + d1) * 0.0625f;

        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float p = __expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;

        const float4 v0 = nc_e4m3x4_f32(reinterpret_cast<const uint32_t*>(row + 256u)[lane]);
        const float4 v1 = nc_e4m3x4_f32(reinterpret_cast<const uint32_t*>(row + 384u)[lane]);
        const float pv0 = p * sc[2];
        const float pv1 = p * sc[3];
        o0x = fmaf(o0x, alpha, pv0 * v0.x);
        o0y = fmaf(o0y, alpha, pv0 * v0.y);
        o0z = fmaf(o0z, alpha, pv0 * v0.z);
        o0w = fmaf(o0w, alpha, pv0 * v0.w);
        o1x = fmaf(o1x, alpha, pv1 * v1.x);
        o1y = fmaf(o1y, alpha, pv1 * v1.y);
        o1z = fmaf(o1z, alpha, pv1 * v1.z);
        o1w = fmaf(o1w, alpha, pv1 * v1.w);
    }

    *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4u]) = make_float4(o0x, o0y, o0z, o0w);
    *reinterpret_cast<float4*>(&sm_acc[warp][128u + lane * 4u]) = make_float4(o1x, o1y, o1z, o1w);
    if (lane == 0u) {
        sm_m[warp] = m_i;
        sm_l[warp] = l_i;
    }
    __syncthreads();

    // Merge 4 warps across 256 output dims (128 threads x 2 dims each)
    const float gm = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    const float w0 = (sm_l[0] > 0.0f) ? __expf(sm_m[0] - gm) : 0.0f;
    const float w1 = (sm_l[1] > 0.0f) ? __expf(sm_m[1] - gm) : 0.0f;
    const float w2 = (sm_l[2] > 0.0f) ? __expf(sm_m[2] - gm) : 0.0f;
    const float w3 = (sm_l[3] > 0.0f) ? __expf(sm_m[3] - gm) : 0.0f;
    const float inv_l = __frcp_rn(w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3] + 1.0e-30f);

    float* dst = y_out + ((size_t)r * 16u + head) * 256u;
    const uint32_t d0 = threadIdx.x;
    const uint32_t d1 = threadIdx.x + 128u;
    dst[d0] = (w0 * sm_acc[0][d0] + w1 * sm_acc[1][d0] + w2 * sm_acc[2][d0] + w3 * sm_acc[3][d0]) * inv_l;
    dst[d1] = (w0 * sm_acc[0][d1] + w1 * sm_acc[1][d1] + w2 * sm_acc[2][d1] + w3 * sm_acc[3][d1]) * inv_l;
}

// ---------------------------------------------------------------------------
// [14] k_nc_moe_router_topk10: grid=(batch), block=32 (1 warp/token, 512 experts)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_moe_router_topk10(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ ids_out,
    float* __restrict__ weights_out,
    const uint32_t* __restrict__ batch_ptr,
    float routed_scale,
    uint32_t _pad
) {
    (void)_pad;
    const uint32_t r = blockIdx.x;
    if (r >= *batch_ptr) return;
    const uint32_t lane = threadIdx.x;
    const float* lr = logits + (size_t)r * NC_EXPERTS;

    __shared__ float s_score[NC_EXPERTS];
    __shared__ float s_key[NC_EXPERTS];

#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint32_t e = (uint32_t)(i * 32) + lane;
        const float sc = nc_sigmoid(lr[e]);
        s_score[e] = sc;
        s_key[e] = sc + bias[e];
    }
    __syncwarp();

    uint32_t* id_dst = ids_out + (size_t)r * NC_TOPK;
    float* w_dst = weights_out + (size_t)r * NC_TOPK;
    float sum = 0.0f;

    for (int k = 0; k < NC_TOPK; ++k) {
        uint32_t best_id = lane;
        float best_val = s_key[lane];
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            const uint32_t e = (uint32_t)(i * 32) + lane;
            const float kv = s_key[e];
            if (kv > best_val) {
                best_val = kv;
                best_id = e;
            }
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, d);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_id, d);
            if (ov > best_val || (ov == best_val && oi < best_id)) {
                best_val = ov;
                best_id = oi;
            }
        }
        const float win_score = s_score[best_id];
        if (lane == 0u) {
            id_dst[k] = best_id;
            w_dst[k] = win_score;
            s_key[best_id] = -1.0e30f;
        }
        sum += win_score;
        __syncwarp();
    }
    if (lane < (uint32_t)NC_TOPK) {
        w_dst[lane] *= routed_scale / (sum + 1.0e-20f);
    }
}

// ---------------------------------------------------------------------------
// [15] k_nc_moe_group_csr: grid=(1), block=512 (parallel CSR grouping over 512 experts)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_moe_group_csr(
    const uint32_t* __restrict__ top_ids,
    uint32_t* __restrict__ csr_offsets,
    uint32_t* __restrict__ csr_tok,
    uint32_t* __restrict__ csr_dst,
    uint32_t* __restrict__ csr_active_e,
    uint32_t* __restrict__ csr_num_active,
    const uint32_t* __restrict__ batch_ptr
) {
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_cur[512];
    __shared__ uint32_t s_warp_tot[16];
    __shared__ uint32_t s_warp_act[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_pairs = (*batch_ptr) * (uint32_t)NC_TOPK;

    s_cnt[tid] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < n_pairs; i += 512u) {
        const uint32_t e = top_ids[i];
        if (e < 512u) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    // Warp-level exclusive prefix sum on counts and active-expert flags
    const uint32_t my_cnt = s_cnt[tid];
    const uint32_t my_act = (my_cnt > 0u) ? 1u : 0u;
    uint32_t c_scan = my_cnt;
    uint32_t a_scan = my_act;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t cu = __shfl_up_sync(0xffffffffu, c_scan, d);
        uint32_t au = __shfl_up_sync(0xffffffffu, a_scan, d);
        if (lane >= (uint32_t)d) {
            c_scan += cu;
            a_scan += au;
        }
    }
    if (lane == 31u) {
        s_warp_tot[warp] = c_scan;
        s_warp_act[warp] = a_scan;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wt = (lane < 16u) ? s_warp_tot[lane] : 0u;
        uint32_t wa = (lane < 16u) ? s_warp_act[lane] : 0u;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            uint32_t wu = __shfl_up_sync(0xffffffffu, wt, d);
            uint32_t au = __shfl_up_sync(0xffffffffu, wa, d);
            if (lane >= (uint32_t)d) {
                wt += wu;
                wa += au;
            }
        }
        if (lane < 16u) {
            s_warp_tot[lane] = wt;
            s_warp_act[lane] = wa;
        }
    }
    __syncthreads();

    const uint32_t w_base_c = (warp > 0u) ? s_warp_tot[warp - 1u] : 0u;
    const uint32_t w_base_a = (warp > 0u) ? s_warp_act[warp - 1u] : 0u;
    const uint32_t off_c = w_base_c + c_scan - my_cnt;
    const uint32_t off_a = w_base_a + a_scan - my_act;

    csr_offsets[tid] = off_c;
    s_cur[tid] = off_c;
    if (my_act != 0u) csr_active_e[off_a] = tid;
    if (tid == 511u) {
        csr_offsets[512] = w_base_c + c_scan;
        *csr_num_active = w_base_a + a_scan;
    }
    __syncthreads();

    for (uint32_t i = tid; i < n_pairs; i += 512u) {
        const uint32_t e = top_ids[i];
        if (e < 512u) {
            const uint32_t pos = atomicAdd(&s_cur[e], 1u);
            csr_tok[pos] = i / (uint32_t)NC_TOPK;
            csr_dst[pos] = i;
        }
    }
}

// ---------------------------------------------------------------------------
// Native MXFP4 row dot helper (Cols = 768 or 1024, 1 warp)
// ---------------------------------------------------------------------------
template <int COLS>
__device__ __forceinline__ float nc_mxfp4_warp_dot(
    int lane, const uint8_t* w, const uint8_t* sc, const float* x
) {
    const uint32_t s_byte = (lane < COLS / 32) ? (uint32_t)sc[lane] : 0u;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(w);
    const float4* vec = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < COLS / 256; ++i) {
        const int j = i * 32 + lane;
        const float scale = nc_ue8m0_f32(__shfl_sync(0xffffffffu, s_byte, j >> 2));
        sum = fmaf(scale, nc_dot8_mxfp4(words[j], vec[2 * j], vec[2 * j + 1]), sum);
    }
    return sum;
}

// ---------------------------------------------------------------------------
// [16] k_nc_moe_mxfp4_up_decode: grid=(1024, 10), block=128 (4 warps/CTA, B=1)
//      Fuses w1[4096, 768] MXFP4 dot + clamped_relu2 -> mid[10, 4096]
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_moe_mxfp4_up_decode(
    float* __restrict__ mid_out,
    const float* __restrict__ x_latent,
    const uint8_t* __restrict__ experts_base,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ latent_norm
) {
    (void)top_weights;
    (void)latent_norm;
    const uint32_t slot = blockIdx.y;
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    if (slot >= (uint32_t)NC_TOPK || row >= (uint32_t)NC_INTER) return;

    const uint32_t eid = top_ids[slot];
    const uint8_t* eb = experts_base + (uint64_t)eid * NC_EXPERT_STRIDE;
    const uint8_t* w = eb + NC_EXPERT_W1_DATA_OFF + (size_t)row * (NC_LATENT / 2);
    const uint8_t* sc = eb + NC_EXPERT_W1_SCALE_OFF + (size_t)row * (NC_LATENT / 32);
    const float dot = nc_warp_sum(nc_mxfp4_warp_dot<NC_LATENT>(lane, w, sc, x_latent));
    if (lane == 0) {
        mid_out[(size_t)slot * NC_INTER + row] = nc_clamped_relu2_val(dot);
    }
}

// ---------------------------------------------------------------------------
// [17] k_nc_moe_mxfp4_down_mix_decode: grid=(768), block=128 (4 warps split K=4096, B=1)
//      Fuses all 10 experts w2[768, 4096] MXFP4 dot + weighted mix -> out[768]
//      NOTE: Followed by per-row RMSNorm in a second pass? Wait: 768 rows across 768 blocks
//      cannot synchronize across blocks; so store unnormalized mixture or fuse RMSNorm in
//      k_nc_moe_mix_norm_batch (grid=1, block=256)! Let's write partial[slot, row] cleanly
//      for reuse, OR write mixture[row] directly and normalize in k_nc_moe_mix_norm_batch.
//      Actually, writing mixture directly here and letting k_nc_moe_mix_norm_batch take
//      partial[10, 768] keeps both paths 100% unified! Wait: writing partial[slot*768+row]
//      with grid=(768, 10) gives 7,680 CTAs (40x SM saturation on PRO 6000!) instead of 768!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_moe_mxfp4_down_mix_decode(
    float* __restrict__ partial_out,
    const float* __restrict__ mid_in,
    const uint8_t* __restrict__ experts_base,
    const uint32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ latent_norm
) {
    (void)top_weights;
    (void)latent_norm;
    __shared__ float s_sum[4];
    const uint32_t row = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    if (row >= (uint32_t)NC_LATENT || slot >= (uint32_t)NC_TOPK) return;

    const uint32_t warp = threadIdx.x >> 5;
    const int lane = (int)(threadIdx.x & 31u);
    const uint32_t eid = top_ids[slot];
    const uint8_t* eb = experts_base + (uint64_t)eid * NC_EXPERT_STRIDE;
    const uint32_t col_start = warp * 1024u;
    const size_t elem_off = (size_t)row * NC_INTER + col_start;
    const uint8_t* w = eb + NC_EXPERT_W2_DATA_OFF + (elem_off >> 1);
    const uint8_t* sc = eb + NC_EXPERT_W2_SCALE_OFF + (elem_off >> 5);
    const float dot = nc_warp_sum(nc_mxfp4_warp_dot<1024>(lane, w, sc, mid_in + (size_t)slot * NC_INTER + col_start));
    if (lane == 0) s_sum[warp] = dot;
    __syncthreads();
    if (threadIdx.x == 0u) {
        partial_out[(size_t)slot * NC_LATENT + row] = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    }
}

// ---------------------------------------------------------------------------
// [18] k_nc_moe_mxfp4_up_batch: grid=(1024, 512), block=128
//      Register-resident PackedRow<768> reads each active expert weight ONCE across all routed tokens!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_moe_mxfp4_up_batch(
    float* __restrict__ mid_out,
    const float* __restrict__ x_latent,
    const uint8_t* __restrict__ experts_base,
    const uint32_t* __restrict__ csr_offsets,
    const uint32_t* __restrict__ csr_tok,
    const uint32_t* __restrict__ csr_dst,
    const uint32_t* __restrict__ csr_active_e,
    const uint32_t* __restrict__ csr_num_active
) {
    const uint32_t act_idx = blockIdx.y;
    if (act_idx >= *csr_num_active) return;
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (row >= (uint32_t)NC_INTER) return;
    const int lane = (int)(threadIdx.x & 31u);

    const uint32_t eid = csr_active_e[act_idx];
    const uint32_t j0 = csr_offsets[eid];
    const uint32_t j1 = csr_offsets[eid + 1u];
    if (j0 >= j1) return;

    const uint8_t* eb = experts_base + (uint64_t)eid * NC_EXPERT_STRIDE;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(eb + NC_EXPERT_W1_DATA_OFF + (size_t)row * (NC_LATENT / 2));
    const uint8_t* sc_ptr = eb + NC_EXPERT_W1_SCALE_OFF + (size_t)row * (NC_LATENT / 32);
    const uint32_t s_byte = (lane < 24) ? (uint32_t)sc_ptr[lane] : 0u;

    uint32_t w_reg[3];
    float sc_reg[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int j = i * 32 + lane;
        w_reg[i] = words[j];
        sc_reg[i] = nc_ue8m0_f32(__shfl_sync(0xffffffffu, s_byte, j >> 2));
    }

    for (uint32_t p = j0; p < j1; ++p) {
        const float4* vec = reinterpret_cast<const float4*>(x_latent + (size_t)csr_tok[p] * NC_LATENT);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int j = i * 32 + lane;
            sum = fmaf(sc_reg[i], nc_dot8_mxfp4(w_reg[i], vec[2 * j], vec[2 * j + 1]), sum);
        }
        const float v = nc_warp_sum(sum);
        if (lane == 0) {
            mid_out[(size_t)csr_dst[p] * NC_INTER + row] = nc_clamped_relu2_val(v);
        }
    }
}

// ---------------------------------------------------------------------------
// [19] k_nc_moe_mxfp4_down_batch: grid=(768, 512), block=128
//      Register-resident PackedRow<1024> per warp reads each active expert w2 ONCE across all tokens!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_moe_mxfp4_down_batch(
    float* __restrict__ partial_out,
    const float* __restrict__ mid_in,
    const uint8_t* __restrict__ experts_base,
    const uint32_t* __restrict__ csr_offsets,
    const uint32_t* __restrict__ csr_tok,
    const uint32_t* __restrict__ csr_dst,
    const uint32_t* __restrict__ csr_active_e,
    const uint32_t* __restrict__ csr_num_active
) {
    (void)csr_tok;
    const uint32_t act_idx = blockIdx.y;
    if (act_idx >= *csr_num_active) return;
    const uint32_t row = blockIdx.x;
    if (row >= (uint32_t)NC_LATENT) return;

    __shared__ float s_sum[2][4];
    const uint32_t warp = threadIdx.x >> 5;
    const int lane = (int)(threadIdx.x & 31u);

    const uint32_t eid = csr_active_e[act_idx];
    const uint32_t j0 = csr_offsets[eid];
    const uint32_t j1 = csr_offsets[eid + 1u];
    if (j0 >= j1) return;

    const uint8_t* eb = experts_base + (uint64_t)eid * NC_EXPERT_STRIDE;
    const uint32_t col_start = warp * 1024u;
    const size_t elem_off = (size_t)row * NC_INTER + col_start;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(eb + NC_EXPERT_W2_DATA_OFF + (elem_off >> 1));
    const uint8_t* sc_ptr = eb + NC_EXPERT_W2_SCALE_OFF + (elem_off >> 5);
    const uint32_t s_byte = (uint32_t)sc_ptr[lane]; // 1024 / 32 == 32 scales

    uint32_t w_reg[4];
    float sc_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = i * 32 + lane;
        w_reg[i] = words[j];
        sc_reg[i] = nc_ue8m0_f32(__shfl_sync(0xffffffffu, s_byte, j >> 2));
    }

    for (uint32_t p = j0; p < j1; ++p) {
        const uint32_t dst_slot = csr_dst[p];
        const float4* vec = reinterpret_cast<const float4*>(mid_in + (size_t)dst_slot * NC_INTER + col_start);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = i * 32 + lane;
            sum = fmaf(sc_reg[i], nc_dot8_mxfp4(w_reg[i], vec[2 * j], vec[2 * j + 1]), sum);
        }
        const float wv = nc_warp_sum(sum);
        const uint32_t ping = p & 1u;
        if (lane == 0) s_sum[ping][warp] = wv;
        __syncthreads();
        if (threadIdx.x == 0u) {
            partial_out[(size_t)dst_slot * NC_LATENT + row] =
                s_sum[ping][0] + s_sum[ping][1] + s_sum[ping][2] + s_sum[ping][3];
        }
    }
}

// ---------------------------------------------------------------------------
// [20] k_nc_moe_mix_norm_batch: grid=(batch), block=256 (weighted top-10 sum + 768 RMSNorm)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_moe_mix_norm_batch(
    float* __restrict__ out_normed,
    const float* __restrict__ partial,
    const float* __restrict__ top_weights,
    const float* __restrict__ latent_norm,
    const uint32_t* __restrict__ batch_ptr
) {
    const uint32_t r = blockIdx.x;
    if (r >= *batch_ptr) return;
    __shared__ float s_sum[8];
    const uint32_t tid = threadIdx.x;
    const float* wr = top_weights + (size_t)r * NC_TOPK;
    const float* pr = partial + (size_t)r * NC_TOPK * NC_LATENT;

    float v[3];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const uint32_t ch = tid + (uint32_t)(c * 256);
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < NC_TOPK; ++k) {
            acc = fmaf(wr[k], pr[(size_t)k * NC_LATENT + ch], acc);
        }
        v[c] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = nc_warp_sum(ss);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = ss;
    __syncthreads();
    const float tot = nc_warp_sum((tid & 31u) < 8u ? s_sum[tid & 31u] : 0.0f);
    const float inv = rsqrtf(tot * (1.0f / (float)NC_LATENT) + 1.0e-5f);

    float* dst = out_normed + (size_t)r * NC_LATENT;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const uint32_t ch = tid + (uint32_t)(c * 256);
        dst[ch] = v[c] * inv * latent_norm[ch];
    }
}

// ---------------------------------------------------------------------------
// [21] k_nc_lm_head_sample1: grid=(256), block=128 (fused BF16 LM head + Gumbel/argmax stage 1)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float nc_gumbel_noise(uint64_t seed, uint32_t pos, uint32_t vocab_id) {
    uint64_t z = seed ^ ((uint64_t)pos * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)vocab_id * 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    float u = (float)((z >> 40) + 1ULL) * (1.0f / 16777216.0f);
    u = fminf(fmaxf(u, 1.0e-7f), 1.0f - 1.0e-7f);
    return -logf(-logf(u));
}

extern "C" __global__ void k_nc_lm_head_sample1(
    float* __restrict__ vals_out,
    uint32_t* __restrict__ ids_out,
    const float* __restrict__ x_final,
    const uint16_t* __restrict__ lm_head_w,
    const uint32_t* __restrict__ batch_ptr,
    const float* __restrict__ inv_temp_ptr,
    const uint64_t* __restrict__ seed_ptr,
    const uint32_t* __restrict__ pos_ptr
) {
    __shared__ float s_x[NC_WIDTH];
    __shared__ float s_best_v[4];
    __shared__ uint32_t s_best_i[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t last_r = (*batch_ptr) > 0u ? ((*batch_ptr) - 1u) : 0u;
    const float* xr = x_final + (size_t)last_r * NC_WIDTH;

    for (uint32_t i = tid; i < (uint32_t)NC_WIDTH; i += 128u) s_x[i] = xr[i];
    __syncthreads();

    const float inv_temp = *inv_temp_ptr;
    const uint64_t seed = *seed_ptr;
    const uint32_t pos = (*pos_ptr) + last_r;

    const uint32_t rows_per_blk = (uint32_t)(NC_VOCAB / 256); // 1024
    const uint32_t v0 = blockIdx.x * rows_per_blk;
    const uint32_t v1 = v0 + rows_per_blk;
    const float4* sx4 = reinterpret_cast<const float4*>(s_x);

    float best_v = -1.0e30f;
    uint32_t best_id = v0;
    uint32_t bad_flag = 0u;

    for (uint32_t row = v0 + warp; row < v1; row += 4u) {
        const uint4* w_row = reinterpret_cast<const uint4*>(lm_head_w + (size_t)row * NC_WIDTH);
        float acc = 0.0f;
        for (uint32_t i = lane; i < (uint32_t)(NC_WIDTH / 8); i += 32u) {
            uint4 wv = w_row[i];
            float4 a0 = sx4[2u * i];
            float4 a1 = sx4[2u * i + 1u];
            float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            acc = fmaf(p0.x, a0.x, acc);
            acc = fmaf(p0.y, a0.y, acc);
            acc = fmaf(p1.x, a0.z, acc);
            acc = fmaf(p1.y, a0.w, acc);
            acc = fmaf(p2.x, a1.x, acc);
            acc = fmaf(p2.y, a1.y, acc);
            acc = fmaf(p3.x, a1.z, acc);
            acc = fmaf(p3.y, a1.w, acc);
        }
        acc = nc_warp_sum(acc);
        if (lane == 0u) {
            if (!isfinite(acc)) {
                bad_flag = 0x80000000u;
            } else {
                float sc = (inv_temp > 0.0f) ? (acc * inv_temp + nc_gumbel_noise(seed, pos, row)) : acc;
                if (sc > best_v) {
                    best_v = sc;
                    best_id = row;
                }
            }
        }
    }

    if (lane == 0u) {
        s_best_v[warp] = best_v;
        s_best_i[warp] = best_id | bad_flag;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = s_best_v[0];
        uint32_t bi = s_best_i[0] & 0x7FFFFFFFu;
        uint32_t bf = s_best_i[0] & 0x80000000u;
        for (int w = 1; w < 4; ++w) {
            bf |= (s_best_i[w] & 0x80000000u);
            if (s_best_v[w] > bv) {
                bv = s_best_v[w];
                bi = s_best_i[w] & 0x7FFFFFFFu;
            }
        }
        vals_out[blockIdx.x] = bv;
        ids_out[blockIdx.x] = bi | bf;
    }
}

// ---------------------------------------------------------------------------
// [22] k_nc_lm_head_sample2: grid=(1), block=256 (stage 2 reduction -> SCALAR_OUT_TOK)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_nc_lm_head_sample2(
    uint32_t* __restrict__ out_tok_ptr,
    const float* __restrict__ vals_in,
    const uint32_t* __restrict__ ids_in
) {
    __shared__ float s_v[8];
    __shared__ uint32_t s_i[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float v = vals_in[tid];
    uint32_t raw_id = ids_in[tid];
    uint32_t bf = raw_id & 0x80000000u;
    uint32_t id = raw_id & 0x7FFFFFFFu;

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, v, d);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, id, d);
        uint32_t ob = __shfl_xor_sync(0xffffffffu, bf, d);
        bf |= ob;
        if (ov > v || (ov == v && oi < id)) {
            v = ov;
            id = oi;
        }
    }
    if (lane == 0u) {
        s_v[warp] = v;
        s_i[warp] = id | bf;
    }
    __syncthreads();

    if (tid == 0u) {
        float bv = s_v[0];
        uint32_t bi = s_i[0] & 0x7FFFFFFFu;
        uint32_t bbf = s_i[0] & 0x80000000u;
        for (int w = 1; w < 8; ++w) {
            bbf |= (s_i[w] & 0x80000000u);
            if (s_v[w] > bv || (s_v[w] == bv && (s_i[w] & 0x7FFFFFFFu) < bi)) {
                bv = s_v[w];
                bi = s_i[w] & 0x7FFFFFFFu;
            }
        }
        *out_tok_ptr = bi | bbf;
    }
}
