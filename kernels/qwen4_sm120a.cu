// Clean-room MIT Blackwell (sm_120a) inference kernels for Qwen4-35B-A3B-NVFP4.
//
// Compiled standalone to SASS (`nvcc -arch=sm_120a -cubin -O3`) and dispatched
// directly from chaOS Ring-0 via BLACKWELL_COMPUTE_B (0xCEC0) + QMD v5.0 with
// zero Linux/CUDA host runtime dependencies.

#include <stdint.h>

// ---------------------------------------------------------------------------
// Inline scalar conversion helpers (BF16, FP8 E4M3, NVFP4 E2M1)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t bits = __float_as_uint(f);
    // Round-to-nearest-even to BF16
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    uint32_t mant = static_cast<uint32_t>(b) & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        // Subnormal E4M3: value = (-1)^s * 2^-6 * (mant / 8) = (-1)^s * mant * 2^-9
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 15u && mant == 7u) return 0.0f;
    uint32_t f32_exp = (exp + 120u) << 23;
    uint32_t f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
}

__device__ __forceinline__ float nvfp4_nibble_to_f32(uint32_t nib) {
    // Branchless IEEE E2M1 -> FP32 (zero LUT / gmem / cmem references):
    // [0..7] -> [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], bit 3 = sign.
    uint32_t sign = (nib & 8u) << 28;
    uint32_t e = (nib >> 1) & 3u;
    uint32_t m = nib & 1u;
    uint32_t bits = (e == 0u) ? (m ? 0x3F000000u : 0u)
                              : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(sign | bits);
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

// ---------------------------------------------------------------------------
// 1. Initialize 4-stream hyper-connection residual from BF16 token embedding
//    Grid: (8, 1, 1), Block: (256, 1, 1)  [2048 threads]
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
// 2. Convert BF16 vector to FP32 (used for Layer 1 PLE embedding input)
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
// 3. Grouped RMSNorm across 4 streams of 2048 floats (pre-folded 1+w weights)
//    Grid: (4, 1, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_hc_norm(
    float *__restrict__ x_norm,
    const float *__restrict__ res_hc,
    const uint16_t *__restrict__ w_bf16
) {
    __shared__ float s_sum[8];
    uint32_t stream = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t base = stream * 2048u;

    float sq = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        float v = res_hc[base + i];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if ((tid & 31u) == 0u) s_sum[tid >> 5] = sq;
    __syncthreads();

    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        s_sum[0] = rsqrtf(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();

    float inv = s_sum[0];
    #pragma unroll
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        x_norm[base + i] = res_hc[base + i] * inv * bf16_to_f32(w_bf16[base + i]);
    }
}

// ---------------------------------------------------------------------------
// 4. High-bandwidth BF16 GEMV (uint4 128-bit coalesced loads, 1 row/warp)
//    Block size is dynamic (32 for M<=512 -> M blocks saturating all 170 SMs;
//    128 for M>512 -> M/4 blocks). Uses blockDim.x >> 5 warps per block.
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
    uint32_t n_vec = K >> 3; // 8 BF16 elements per uint4

    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        uint4 a8 = __ldg(w_vec + i);
        float4 x0 = x_vec[i * 2u];
        float4 x1 = x_vec[i * 2u + 1u];

        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.x >> 16)),     x0.y, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.y >> 16)),     x0.w, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.z >> 16)),     x1.y, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.w >> 16)),     x1.w, acc);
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
// 5. FUSED Hyper-Connection W_up([8192,256]) + Sigmoid + 4-stream Mix Reduce -> cur[2048]
//    Grid: (256, 1, 1), Block: (256, 1, 1) — 8 warps/block = 1 warp per output dim i=0..2047
//    Loads lo[256] once into __shared__, computes all 4 streams' W_up dot products in 1 pass!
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
    __syncthreads();

    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t i = blockIdx.x * 8u + warp_id;
    if (i >= 2048u) return;

    // K = 256 -> 32 uint4 vectors -> EXACTLY 1 uint4 load per lane per stream!
    const float4 *lo4 = reinterpret_cast<const float4 *>(s_lo);
    float4 x0 = lo4[lane * 2u];
    float4 x1 = lo4[lane * 2u + 1u];

    float mix = 0.0f;
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        uint32_t row = c * 2048u + i;
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(W_up + static_cast<uint64_t>(row) * 256u);
        uint4 w8 = __ldg(w_vec + lane);
        float acc = 0.0f;
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w8.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w8.x >> 16)),     x0.y, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w8.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w8.y >> 16)),     x0.w, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w8.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w8.z >> 16)),     x1.y, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w8.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(w8.w >> 16)),     x1.w, acc);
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
// 6. FUSED BF16 GEMV + Hyper-Connection Residual Injection (for GDN out_proj & QSA o_proj)
//    Grid: (512, 1, 1), Block: (128, 1, 1) — 4 warps/block, 1 row/warp -> 512 blocks on 170 SMs!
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
        uint4 a8 = __ldg(w_vec + i);
        float4 x0 = x_vec[i * 2u];
        float4 x1 = x_vec[i * 2u + 1u];

        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.x >> 16)),     x0.y, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.y >> 16)),     x0.w, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.z & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.z >> 16)),     x1.y, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.w & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_to_f32(static_cast<uint16_t>(a8.w >> 16)),     x1.w, acc);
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
//    Grid: (4, 1, 1), Block: (256, 1, 1) — 1 block per HC stream c in 0..4
//    conv_state layout: [9, 8192] FP32 ring buffer (t-9 at slot t%9)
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

    // 1) RMSNorm scale for ple_k_raw[stream] and res_hc[stream]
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

    // 2) Dot product of normalized k and q -> gate scalar per stream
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
        float g = tot * 0.02209708691207961f; // 1 / sqrt(2048)
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        float g_nl = sgn * sqrtf(fmaxf(fabsf(g), 1e-6f));
        s_sig_g = sigmoid_f32(g_nl);
    }
    __syncthreads();

    // 3) RMSNorm of gated_value[stream] = sig_g * ple_v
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

    // 4) Dilated causal depthwise conv1d (k=4, dilation=3, ring len 9) + SiLU + add to res_hc
    float inv_gv = s_inv_gv;
    uint32_t pos = *pos_ptr;
    uint32_t slot0 = pos % 9u;           // t - 9
    uint32_t slot1 = (pos + 3u) % 9u;    // t - 6
    uint32_t slot2 = (pos + 6u) % 9u;    // t - 3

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
// 8. GDN Causal Depthwise Conv1d (k=4) + SiLU on 8192-channel qkv
//    Grid: (32, 1, 1), Block: (256, 1, 1)
//    conv_state layout: [8192, 3] FP32 (s0=t-3, s1=t-2, s2=t-1)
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
// 9. Fused GDN L2-norm + Recurrent Delta Rule + Gated RMSNorm (Sigmoid)
//    Grid: (32, 1, 1), Block: (128, 1, 1) — 1 block per V-head h=0..31, tid = v=0..127
//    state_s layout: [32, 128, 128] FP32 ([h, k, v] -> coalesced along v!)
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
    uint32_t kh = h >> 1; // repeat_interleave(2): 16 K/Q heads -> 32 V heads
    uint32_t v = threadIdx.x;

    float qv = qkv[kh * 128u + v];
    float kv = qkv[2048u + kh * 128u + v];

    float sq_q = warp_sum(qv * qv);
    if ((v & 31u) == 0u) s_red[v >> 5] = sq_q;
    __syncthreads();
    if (v == 0u) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_inv_q = rsqrtf(tot + 1e-6f) * 0.08838834764831845f; // * 1/sqrt(128)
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
    float *S = state_s + h * 16384u;

    // Pass 1: kv_mem[v] = decay * sum_k(S[k, v] * k[k])
    float kv_mem = 0.0f;
    for (uint32_t k = 0u; k < 128u; ++k) {
        kv_mem = fmaf(S[k * 128u + v], s_k[k], kv_mem);
    }
    kv_mem *= decay;
    float delta = (v_val - kv_mem) * beta;

    // Pass 2: S[k, v] = S[k, v] * decay + k[k] * delta; out[v] = sum_k(S[k, v] * q[k])
    float o_val = 0.0f;
    for (uint32_t k = 0u; k < 128u; ++k) {
        float s_new = fmaf(S[k * 128u + v], decay, s_k[k] * delta);
        S[k * 128u + v] = s_new;
        o_val = fmaf(s_new, s_q[k], o_val);
    }

    // Gated RMSNorm (plain norm_w, sigmoid gate)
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
// 10. QSA Q/K RMSNorm + Partial NeoX RoPE (dims 0..64, theta=1e7) + KV Cache Append
//     Grid: (18, 1, 1), Block: (256, 1, 1)
//     Blocks 0..15: Q head h (de-interleaves [16, 2, 256] -> q_out, gate_out)
//     Blocks 16..17: KV head kh (stores K, V as BF16 at [kh, pos, d])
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
// 11. QSA 8-Warp Parallel FlashDecoding (GQA 16:2, head_dim=256) + Sigmoid Gate
//     Grid: (16, 1, 1), Block: (256, 1, 1) — 8 warps/block process 8 timesteps t
//     in parallel with ZERO __syncthreads() inside the loop + 128-bit uint4 loads!
//     Each lane holds 8 elements of head_dim=256 (32 lanes x 8 = 256).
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

    // Load 8 scaled Q elements per lane once into registers (32 * 8 = 256)
    const float4 *q4 = reinterpret_cast<const float4 *>(q + h * 256u);
    float4 qa = q4[lane * 2u];
    float4 qb = q4[lane * 2u + 1u];
    const float sc = 0.0625f; // 1 / sqrt(256)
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

        float dot = 0.0f;
        dot = fmaf(qa.x, bf16_to_f32(static_cast<uint16_t>(k8.x & 0xFFFFu)), dot);
        dot = fmaf(qa.y, bf16_to_f32(static_cast<uint16_t>(k8.x >> 16)),     dot);
        dot = fmaf(qa.z, bf16_to_f32(static_cast<uint16_t>(k8.y & 0xFFFFu)), dot);
        dot = fmaf(qa.w, bf16_to_f32(static_cast<uint16_t>(k8.y >> 16)),     dot);
        dot = fmaf(qb.x, bf16_to_f32(static_cast<uint16_t>(k8.z & 0xFFFFu)), dot);
        dot = fmaf(qb.y, bf16_to_f32(static_cast<uint16_t>(k8.z >> 16)),     dot);
        dot = fmaf(qb.z, bf16_to_f32(static_cast<uint16_t>(k8.w & 0xFFFFu)), dot);
        dot = fmaf(qb.w, bf16_to_f32(static_cast<uint16_t>(k8.w >> 16)),     dot);

        // Warp-wide full sum broadcast to all 32 lanes (0 __syncthreads!)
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

    // Store per-warp partial online softmax state and merge ONCE across the 8 warps!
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

    // Thread tid = d in 0..255 merges across the 8 warps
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
// 12. MoE Router Softmax + Top-8 Selection + Renormalization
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

    // 1) Block max
    float wm = warp_max(val);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = wm;
    __syncthreads();
    if (tid == 0u) {
        float mx = s_red[0];
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
        s_max = mx;
    }
    __syncthreads();

    // 2) Softmax probs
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

    // 3) Select top-8 sequentially (only 8 iterations of 256-thread max!)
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
// NVFP4 expert layout constants (matching pack_qwen4_nvfp4.py & format.rs):
//   w_bytes = 524288  (512x2048/2 or 2048x512/2)
//   s_bytes = 65536   (512x128 or 2048x32 FP8 E4M3 block-16 scales)
//   In each expert base:
//     [0 .. 256*524288):                       weights (u8 packed nibbles)
//     [256*524288 .. 256*(524288+65536)):      FP8 E4M3 scales
//     [256*(524288+65536) .. +256*4):          FP32 weight_scale_2
// ---------------------------------------------------------------------------
static constexpr uint64_t EXP_W_STRIDE = 524288ULL;
static constexpr uint64_t EXP_S_STRIDE = 65536ULL;
static constexpr uint64_t EXP_SCALES_OFF = 256ULL * EXP_W_STRIDE;
static constexpr uint64_t EXP_S2_OFF = 256ULL * (EXP_W_STRIDE + EXP_S_STRIDE);

__device__ __forceinline__ float dot16_nvfp4(uint2 packed8, uint8_t s_fp8, const float4 *x4) {
    float4 a0 = x4[0];
    float4 a1 = x4[1];
    float4 a2 = x4[2];
    float4 a3 = x4[3];
    uint32_t w0 = packed8.x;
    uint32_t w1 = packed8.y;

    float d = 0.0f;
    d = fmaf(nvfp4_nibble_to_f32(w0 & 0xFu),         a0.x, d);
    d = fmaf(nvfp4_nibble_to_f32((w0 >> 4) & 0xFu),  a0.y, d);
    d = fmaf(nvfp4_nibble_to_f32((w0 >> 8) & 0xFu),  a0.z, d);
    d = fmaf(nvfp4_nibble_to_f32((w0 >> 12) & 0xFu), a0.w, d);
    d = fmaf(nvfp4_nibble_to_f32((w0 >> 16) & 0xFu), a1.x, d);
    d = fmaf(nvfp4_nibble_to_f32((w0 >> 20) & 0xFu), a1.y, d);
    d = fmaf(nvfp4_nibble_to_f32((w0 >> 24) & 0xFu), a1.z, d);
    d = fmaf(nvfp4_nibble_to_f32((w0 >> 28) & 0xFu), a1.w, d);

    d = fmaf(nvfp4_nibble_to_f32(w1 & 0xFu),         a2.x, d);
    d = fmaf(nvfp4_nibble_to_f32((w1 >> 4) & 0xFu),  a2.y, d);
    d = fmaf(nvfp4_nibble_to_f32((w1 >> 8) & 0xFu),  a2.z, d);
    d = fmaf(nvfp4_nibble_to_f32((w1 >> 12) & 0xFu), a2.w, d);
    d = fmaf(nvfp4_nibble_to_f32((w1 >> 16) & 0xFu), a3.x, d);
    d = fmaf(nvfp4_nibble_to_f32((w1 >> 20) & 0xFu), a3.y, d);
    d = fmaf(nvfp4_nibble_to_f32((w1 >> 24) & 0xFu), a3.z, d);
    d = fmaf(nvfp4_nibble_to_f32((w1 >> 28) & 0xFu), a3.w, d);

    return d * fp8_e4m3_to_f32(s_fp8);
}

// ---------------------------------------------------------------------------
// 13. Fused NVFP4 MoE Gate + Up + SiLU*Up for all 8 active experts
//     Grid: (64, 8, 1), Block: (256, 1, 1) — 8 warps/block -> 512 rows x 8 experts
//     Input x: [2048] FP32 -> Output act_out: [8, 512] FP32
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

    // Row byte offsets: K = 2048 -> 1024 weight bytes (128 uint2), 128 FP8 scales
    const uint2 *gw = reinterpret_cast<const uint2 *>(gate_base + exp_id * EXP_W_STRIDE + row * 1024u);
    const uint8_t *gs = gate_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + row * 128u;
    float gs2 = *reinterpret_cast<const float *>(gate_base + EXP_S2_OFF + exp_id * 4u);

    const uint2 *uw = reinterpret_cast<const uint2 *>(up_base + exp_id * EXP_W_STRIDE + row * 1024u);
    const uint8_t *us = up_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + row * 128u;
    float us2 = *reinterpret_cast<const float *>(up_base + EXP_S2_OFF + exp_id * 4u);

    const float4 *x4 = reinterpret_cast<const float4 *>(x);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    // 128 blocks of 16 across 32 lanes -> 4 iterations per lane!
    #pragma unroll
    for (uint32_t iter = 0u; iter < 4u; ++iter) {
        uint32_t blk = iter * 32u + lane;
        const float4 *xb = x4 + blk * 4u;
        g_acc += dot16_nvfp4(__ldg(gw + blk), __ldg(gs + blk), xb);
        u_acc += dot16_nvfp4(__ldg(uw + blk), __ldg(us + blk), xb);
    }

    g_acc = warp_sum(g_acc) * gs2;
    u_acc = warp_sum(u_acc) * us2;
    if (lane == 0u) {
        act_out[k * 512u + row] = silu_f32(g_acc) * u_acc;
    }
}

// ---------------------------------------------------------------------------
// 14. Fused NVFP4 MoE Down + Weighted Accumulation across all 8 active experts
//     Grid: (512, 1, 1), Block: (128, 1, 1) — 4 warps/block -> 512 blocks on 170 SMs!
//     K = 512 -> 32 blocks of 16 -> EXACTLY 1 block per lane (0 inner loop!)
// ---------------------------------------------------------------------------
extern "C" __global__ void k_moe_nvfp4_down(
    float *__restrict__ ffn_out,
    const uint8_t *__restrict__ down_base,
    const float *__restrict__ act_in,
    const uint32_t *__restrict__ top_ids,
    const float *__restrict__ top_weights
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
        // Row byte offsets: K = 512 -> 256 weight bytes (32 uint2), 32 FP8 scales
        const uint2 *dw = reinterpret_cast<const uint2 *>(down_base + exp_id * EXP_W_STRIDE + row * 256u);
        const uint8_t *ds = down_base + EXP_SCALES_OFF + exp_id * EXP_S_STRIDE + row * 32u;
        float ds2 = *reinterpret_cast<const float *>(down_base + EXP_S2_OFF + exp_id * 4u);

        const float4 *xb = reinterpret_cast<const float4 *>(act_in + k * 512u) + lane * 4u;
        float d = dot16_nvfp4(__ldg(dw + lane), __ldg(ds + lane), xb);
        d = warp_sum(d) * ds2;
        if (lane == 0u) {
            total = fmaf(w, d, total);
        }
    }
    if (lane == 0u) {
        ffn_out[row] = total;
    }
}

// ---------------------------------------------------------------------------
// 15. FUSED Shared Expert Gate + Up + SiLU*Up (reads cur[2048] once!)
//     Grid: (256, 1, 1), Block: (64, 1, 1) — 2 warps/block -> 256 blocks saturating all 170 SMs!
// ---------------------------------------------------------------------------
extern "C" __global__ void k_shared_gate_up_silu(
    float *__restrict__ out_mid,
    const uint16_t *__restrict__ W_gate,
    const uint16_t *__restrict__ W_up,
    const float *__restrict__ x
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 2u + warp_id;
    if (row >= 512u) return;

    const uint4 *wg = reinterpret_cast<const uint4 *>(W_gate + static_cast<uint64_t>(row) * 2048u);
    const uint4 *wu = reinterpret_cast<const uint4 *>(W_up   + static_cast<uint64_t>(row) * 2048u);
    const float4 *x_vec = reinterpret_cast<const float4 *>(x);

    float ga = 0.0f;
    float ua = 0.0f;
    #pragma unroll
    for (uint32_t i = lane; i < 256u; i += 32u) {
        uint4 g8 = __ldg(wg + i);
        uint4 u8 = __ldg(wu + i);
        float4 x0 = x_vec[i * 2u];
        float4 x1 = x_vec[i * 2u + 1u];

        ga = fmaf(bf16_to_f32(static_cast<uint16_t>(g8.x & 0xFFFFu)), x0.x, ga);
        ga = fmaf(bf16_to_f32(static_cast<uint16_t>(g8.x >> 16)),     x0.y, ga);
        ga = fmaf(bf16_to_f32(static_cast<uint16_t>(g8.y & 0xFFFFu)), x0.z, ga);
        ga = fmaf(bf16_to_f32(static_cast<uint16_t>(g8.y >> 16)),     x0.w, ga);
        ga = fmaf(bf16_to_f32(static_cast<uint16_t>(g8.z & 0xFFFFu)), x1.x, ga);
        ga = fmaf(bf16_to_f32(static_cast<uint16_t>(g8.z >> 16)),     x1.y, ga);
        ga = fmaf(bf16_to_f32(static_cast<uint16_t>(g8.w & 0xFFFFu)), x1.z, ga);
        ga = fmaf(bf16_to_f32(static_cast<uint16_t>(g8.w >> 16)),     x1.w, ga);

        ua = fmaf(bf16_to_f32(static_cast<uint16_t>(u8.x & 0xFFFFu)), x0.x, ua);
        ua = fmaf(bf16_to_f32(static_cast<uint16_t>(u8.x >> 16)),     x0.y, ua);
        ua = fmaf(bf16_to_f32(static_cast<uint16_t>(u8.y & 0xFFFFu)), x0.z, ua);
        ua = fmaf(bf16_to_f32(static_cast<uint16_t>(u8.y >> 16)),     x0.w, ua);
        ua = fmaf(bf16_to_f32(static_cast<uint16_t>(u8.z & 0xFFFFu)), x1.x, ua);
        ua = fmaf(bf16_to_f32(static_cast<uint16_t>(u8.z >> 16)),     x1.y, ua);
        ua = fmaf(bf16_to_f32(static_cast<uint16_t>(u8.w & 0xFFFFu)), x1.z, ua);
        ua = fmaf(bf16_to_f32(static_cast<uint16_t>(u8.w >> 16)),     x1.w, ua);
    }

    ga = warp_sum(ga);
    ua = warp_sum(ua);
    if (lane == 0u) {
        out_mid[row] = silu_f32(ga) * ua;
    }
}

// ---------------------------------------------------------------------------
// 16. FUSED Shared+Routed Sum + Hyper-Connection Residual Injection
//     Grid: (8, 1, 1), Block: (256, 1, 1) — 2048 threads
// ---------------------------------------------------------------------------
extern "C" __global__ void k_add_scaled_hc_combine(
    float *__restrict__ res_hc,
    const float *__restrict__ moe_out,
    const float *__restrict__ sh_out,
    const float *__restrict__ sh_scalar,
    const float *__restrict__ inject
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2048u) {
        float b = moe_out[i] + sh_out[i] * (*sh_scalar);
        res_hc[0u * 2048u + i] += b * inject[0];
        res_hc[1u * 2048u + i] += b * inject[1];
        res_hc[2u * 2048u + i] += b * inject[2];
        res_hc[3u * 2048u + i] += b * inject[3];
    }
}

// ---------------------------------------------------------------------------
// 16. Two-stage Argmax / Gumbel-Max Sampler over vocab (248,320 logits)
//     Stage 1: Grid (256, 1, 1), Block (256, 1, 1) -> block_vals[256], block_ids[256]
//     Stage 2: Grid (1, 1, 1), Block (256, 1, 1) -> out_token[0]
//     When inv_temp == 0.0f: exact deterministic greedy argmax.
//     When inv_temp > 0.0f: exact Gumbel-max categorical sampling from softmax(logits*inv_temp).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float gumbel_noise(uint64_t seed, uint32_t idx) {
    uint64_t z = seed + static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Map to open interval (1e-7, 1 - 1e-7)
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
