// MiniCPM-o 5.5 sm_120a decode kernels. One residual stream. GDN output gate is SiLU.
// QSA keeps the Qwen4 QK-norm, partial RoPE, and FWHT. KV is BF16 for the 1-slot path.

#include "sm120a_common.cuh"

__device__ __forceinline__ float bf16_to_f32(uint16_t h) { return sm120_bf16_to_f32(h); }

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    return sm120_f32_to_bf16_rn(f);
}

__device__ __forceinline__ const float *i8_scales(const int8_t *W, uint64_t M, uint64_t K) {
    return reinterpret_cast<const float *>(W + (((M * K) + 63ULL) & ~63ULL));
}

__device__ __forceinline__ int dp4a_s8(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ int dot16_i8(uint4 w, uint4 x) {
    int acc = 0;
    acc = dp4a_s8(w.x, x.x, acc);
    acc = dp4a_s8(w.y, x.y, acc);
    acc = dp4a_s8(w.z, x.z, acc);
    acc = dp4a_s8(w.w, x.w, acc);
    return acc;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ int8_t f32_to_i8(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    return static_cast<int8_t>(max(-127, min(127, q)));
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t h2_bits;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(static_cast<uint16_t>(b)));
    __half2 h2 = *reinterpret_cast<const __half2 *>(&h2_bits);
    return __low2float(h2);
}

// CUDA 12.9 ptxas rejects `cvt.rn.bf16x2.e2m1x2`, so decode the E2M1 nibble in software.
// Codes match the packer reconstruction: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nibble) {
    uint32_t code = nibble & 7u;
    float mag = 0.0f;
    if (code == 1u) mag = 0.5f;
    else if (code == 2u) mag = 1.0f;
    else if (code == 3u) mag = 1.5f;
    else if (code == 4u) mag = 2.0f;
    else if (code == 5u) mag = 3.0f;
    else if (code == 6u) mag = 4.0f;
    else if (code == 7u) mag = 6.0f;
    return (nibble & 8u) ? -mag : mag;
}

__device__ __forceinline__ float dot16_nvfp4(
    uint2 packed8, uint8_t s_fp8,
    const float *x16
) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b0 = (packed8.x >> (8 * i)) & 0xFFu;
        uint32_t b1 = (packed8.y >> (8 * i)) & 0xFFu;
        acc = fmaf(e2m1_nibble_to_f32(b0 & 0xFu), x16[i * 2], acc);
        acc = fmaf(e2m1_nibble_to_f32(b0 >> 4), x16[i * 2 + 1], acc);
        acc = fmaf(e2m1_nibble_to_f32(b1 & 0xFu), x16[8 + i * 2], acc);
        acc = fmaf(e2m1_nibble_to_f32(b1 >> 4), x16[8 + i * 2 + 1], acc);
    }
    return acc * fp8_e4m3_to_f32(s_fp8);
}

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

extern "C" __global__ void k_rmsnorm_i8(
    float *__restrict__ out_f32,
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    const float *__restrict__ x,
    const uint16_t *__restrict__ w_bf16,
    uint32_t n,
    float eps
) {
    __shared__ float s_red[8];
    uint32_t tid = threadIdx.x;
    float local = 0.0f;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        local = fmaf(v, v, local);
    }
    local = warp_sum(local);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = local;
    __syncthreads();
    float sum = 0.0f;
    if (tid < (blockDim.x >> 5)) sum = s_red[tid];
    sum = warp_sum(sum);
    if (tid == 0u) s_red[0] = rsqrtf(sum / static_cast<float>(n) + eps);
    __syncthreads();
    float inv = s_red[0];
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        out_f32[i] = x[i] * inv * bf16_to_f32(w_bf16[i]);
    }
    __syncthreads();
    uint32_t blocks = n >> 4;
    for (uint32_t b = tid; b < blocks; b += blockDim.x) {
        float mx = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) mx = fmaxf(mx, fabsf(out_f32[b * 16u + k]));
        float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
        out_sc[b] = sc;
        float invs = 1.0f / sc;
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) out_i8[b * 16u + k] = f32_to_i8(out_f32[b * 16u + k], invs);
    }
}

extern "C" __global__ void k_residual_add_bf16(
    float *__restrict__ res,
    const float *__restrict__ delta,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) res[i] += delta[i];
}

extern "C" __global__ void k_mc_i8_matvec(
    float *__restrict__ out,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t M,
    uint32_t K
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= M) return;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W + static_cast<uint64_t>(row) * K);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    const float *scales = i8_scales(W, M, K);
    uint32_t n_vec = K >> 4;
    float acc = 0.0f;
    for (uint32_t i = lane; i < n_vec; i += 32u) {
        acc = fmaf(static_cast<float>(dot16_i8(w_vec[i], x_vec[i])), x_sc[i], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) out[row] = acc * scales[row];
}

extern "C" __global__ void k_mc_bf16_matvec(
    float *__restrict__ out,
    const uint16_t *__restrict__ W,
    const float *__restrict__ x,
    uint32_t M,
    uint32_t K
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= M) return;
    float acc = 0.0f;
    const uint16_t *w = W + static_cast<uint64_t>(row) * K;
    for (uint32_t i = lane; i < K; i += 32u) acc = fmaf(bf16_to_f32(w[i]), x[i], acc);
    acc = warp_sum(acc);
    if (lane == 0u) out[row] = acc;
}

extern "C" __global__ void k_mc_gdn_in_proj(
    float *__restrict__ out_qkv,
    float *__restrict__ out_z,
    float *__restrict__ out_a,
    float *__restrict__ out_b,
    const int8_t *__restrict__ W_qkv,
    const int8_t *__restrict__ W_z,
    const uint16_t *__restrict__ W_a,
    const uint16_t *__restrict__ W_b,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    const float *__restrict__ x_f32,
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
    uint32_t total = a_end + gdn_v_heads;
    if (g_row >= total) return;
    if (g_row < i8_end) {
        const int8_t *w_row;
        float *dst;
        float row_scale;
        if (g_row < gdn_qkv) {
            w_row = W_qkv + static_cast<uint64_t>(g_row) * H;
            dst = out_qkv + g_row;
            row_scale = i8_scales(W_qkv, gdn_qkv, H)[g_row];
        } else {
            uint32_t r = g_row - gdn_qkv;
            w_row = W_z + static_cast<uint64_t>(r) * H;
            dst = out_z + r;
            row_scale = i8_scales(W_z, gdn_v_dim, H)[r];
        }
        const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
        const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
        float acc = 0.0f;
        for (uint32_t i = lane; i < (H >> 4); i += 32u) {
            acc = fmaf(static_cast<float>(dot16_i8(w_vec[i], x_vec[i])), x_sc[i], acc);
        }
        acc = warp_sum(acc);
        if (lane == 0u) *dst = acc * row_scale;
    } else {
        const uint16_t *W = (g_row < a_end) ? W_a : W_b;
        uint32_t r = (g_row < a_end) ? (g_row - i8_end) : (g_row - a_end);
        float *dst = (g_row < a_end) ? out_a : out_b;
        const uint16_t *w = W + static_cast<uint64_t>(r) * H;
        float acc = 0.0f;
        for (uint32_t i = lane; i < H; i += 32u) acc = fmaf(bf16_to_f32(w[i]), x_f32[i], acc);
        acc = warp_sum(acc);
        if (lane == 0u) dst[r] = acc;
    }
}

extern "C" __global__ void k_mc_gdn_conv_silu(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state,
    uint32_t channels
) {
    uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    float x = qkv[ch];
    float *st = conv_state + ch * 3u;
    float y = bf16_to_f32(conv_w[ch * 4u + 0u]) * st[0]
            + bf16_to_f32(conv_w[ch * 4u + 1u]) * st[1]
            + bf16_to_f32(conv_w[ch * 4u + 2u]) * st[2]
            + bf16_to_f32(conv_w[ch * 4u + 3u]) * x;
    st[0] = st[1];
    st[1] = st[2];
    st[2] = x;
    qkv[ch] = silu_f32(y);
}

extern "C" __global__ void k_gdn_delta_rule_silu(
    float *__restrict__ out_f32,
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
    float nw_v = bf16_to_f32(norm_w[v]);
    float sq_q = warp_sum(qv * qv);
    float sq_k = warp_sum(kv * kv);
    if ((v & 31u) == 0u) {
        s_red_q[v >> 5] = sq_q;
        s_red_k[v >> 5] = sq_k;
    }
    __syncthreads();
    float inv_q = rsqrtf(s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3] + 1e-6f) * 0.08838834764831845f;
    float inv_k = rsqrtf(s_red_k[0] + s_red_k[1] + s_red_k[2] + s_red_k[3] + 1e-6f);
    s_q[v] = qv * inv_q;
    s_k[v] = kv * inv_k;
    float beta = sigmoid_f32(b_in[h]);
    float dt_in = a_in[h] + dt_bias[h];
    float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
    float decay = expf(-expf(a_log[h]) * sp);
    __syncthreads();
    float *S = state_s + static_cast<uint64_t>(h) * 16384u;
    float kv_mem = 0.0f;
    for (uint32_t k = 0u; k < 128u; ++k) kv_mem = fmaf(S[k * 128u + v], s_k[k], kv_mem);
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
    __syncthreads();
    float inv_o = rsqrtf((s_red_q[0] + s_red_q[1] + s_red_q[2] + s_red_q[3]) * (1.0f / 128.0f) + 1e-6f);
    out_f32[h * 128u + v] = o_val * inv_o * nw_v * silu_f32(z_val);
}

extern "C" __global__ void k_mc_quant_i8(
    int8_t *__restrict__ dst_i8,
    float *__restrict__ dst_sc,
    const float *__restrict__ src,
    uint32_t n
) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t blocks = n >> 4;
    if (b >= blocks) return;
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 16u; ++k) mx = fmaxf(mx, fabsf(src[b * 16u + k]));
    float sc = fmaxf(mx, 1e-12f) * (1.0f / 127.0f);
    dst_sc[b] = sc;
    float invs = 1.0f / sc;
    #pragma unroll
    for (uint32_t k = 0; k < 16u; ++k) dst_i8[b * 16u + k] = f32_to_i8(src[b * 16u + k], invs);
}

extern "C" __global__ void k_mc_qsa_qkv(
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    const int8_t *__restrict__ W_q,
    const int8_t *__restrict__ W_k,
    const int8_t *__restrict__ W_v,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t H,
    uint32_t q_rows,
    uint32_t kv_rows
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t k_end = q_rows + kv_rows;
    if (g_row >= k_end + kv_rows) return;
    const int8_t *w_row;
    float *dst;
    float row_scale;
    if (g_row < q_rows) {
        w_row = W_q + static_cast<uint64_t>(g_row) * H;
        dst = out_q + g_row;
        row_scale = i8_scales(W_q, q_rows, H)[g_row];
    } else if (g_row < k_end) {
        uint32_t r = g_row - q_rows;
        w_row = W_k + static_cast<uint64_t>(r) * H;
        dst = out_k + r;
        row_scale = i8_scales(W_k, kv_rows, H)[r];
    } else {
        uint32_t r = g_row - k_end;
        w_row = W_v + static_cast<uint64_t>(r) * H;
        dst = out_v + r;
        row_scale = i8_scales(W_v, kv_rows, H)[r];
    }
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(w_row);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    float acc = 0.0f;
    for (uint32_t i = lane; i < (H >> 4); i += 32u) {
        acc = fmaf(static_cast<float>(dot16_i8(w_vec[i], x_vec[i])), x_sc[i], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) *dst = acc * row_scale;
}

extern "C" __global__ void k_mc_qsa_rope_cache(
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
    const int32_t *__restrict__ rope_delta_ptr,
    const uint32_t *__restrict__ mrope_ptr,
    uint32_t max_seq,
    uint32_t q_heads
) {
    __shared__ float s_x[256];
    __shared__ float s_red[8];
    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = *pos_ptr;
    uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(pos) + *rope_delta_ptr);
    if (mrope_ptr[0] | mrope_ptr[1] | mrope_ptr[2]) {
        rope_pos = mrope_ptr[(d & 31u) % 3u];
    }
    if (b < q_heads) {
        float qv = q_gate_raw[b * 512u + d];
        gate_out[b * 256u + d] = q_gate_raw[b * 512u + 256u + d];
        float sq = warp_sum(qv * qv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        s_x[d] = qv * inv * bf16_to_f32(q_norm_w[d]);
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
        q_out[b * 256u + d] = fwht256_cta(res, s_x, d);
    } else {
        uint32_t kh = b - q_heads;
        float kv = k_raw[kh * 256u + d];
        float vv = v_raw[kh * 256u + d];
        float sq = warp_sum(kv * kv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
        s_x[d] = kv * inv * bf16_to_f32(k_norm_w[d]);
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
        uint64_t base = (static_cast<uint64_t>(kh) * max_seq + pos) * 256u;
        k_cache[base + d] = f32_to_bf16(res);
        v_cache[base + d] = f32_to_bf16(vv);
    }
}

extern "C" __global__ void k_mc_qsa_gqa(
    float *__restrict__ out_f32,
    const float *__restrict__ q,
    const float *__restrict__ gate,
    const uint16_t *__restrict__ k_cache,
    const uint16_t *__restrict__ v_cache,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t max_seq,
    uint32_t q_heads
) {
    __shared__ float s_red[8];
    uint32_t h = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t kv_h = h / (q_heads / 2u);
    uint32_t pos = *pos_ptr;
    float qv = q[h * 256u + d];
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint32_t t = 0; t <= pos; ++t) {
        uint64_t base = (static_cast<uint64_t>(kv_h) * max_seq + t) * 256u;
        float partial = warp_sum(qv * bf16_to_f32(k_cache[base + d]));
        if ((d & 31u) == 0u) s_red[d >> 5] = partial;
        __syncthreads();
        float score = 0.0f;
        if (d < 8u) score = s_red[d];
        score = warp_sum(score);
        score = __shfl_sync(0xFFFFFFFFu, score, 0) * 0.0625f; // 1/sqrt(256)
        float m_new = fmaxf(m, score);
        float alpha = __expf(m - m_new);
        float p = __expf(score - m_new);
        acc = acc * alpha + p * bf16_to_f32(v_cache[base + d]);
        l = l * alpha + p;
        m = m_new;
        __syncthreads();
    }
    out_f32[h * 256u + d] = (acc / fmaxf(l, 1e-12f)) * sigmoid_f32(gate[h * 256u + d]);
}

extern "C" __global__ void k_mc_moe_router(
    uint32_t *__restrict__ top_ids,
    float *__restrict__ top_w,
    const float *__restrict__ logits,
    uint32_t num_experts,
    uint32_t top_k
) {
    // Single-block exact top-k. 256 experts fit in one thread each.
    __shared__ float s_v[256];
    uint32_t tid = threadIdx.x;
    if (tid < num_experts) {
        s_v[tid] = logits[tid];
    }
    __syncthreads();
    if (tid == 0u) {
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t best = 0;
            float bv = -1e38f;
            for (uint32_t e = 0; e < num_experts; ++e) {
                if (s_v[e] > bv) {
                    bv = s_v[e];
                    best = e;
                }
            }
            top_ids[k] = best;
            top_w[k] = bv;
            s_v[best] = -1e38f;
        }
        float mx = top_w[0];
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            top_w[k] = __expf(top_w[k] - mx);
            sum += top_w[k];
        }
        for (uint32_t k = 0; k < top_k; ++k) top_w[k] /= sum;
    }
}

extern "C" __global__ void k_mc_moe_gate_up(
    float *__restrict__ act_out,
    const uint8_t *__restrict__ gate_base,
    const uint8_t *__restrict__ up_base,
    const float *__restrict__ x,
    const uint32_t *__restrict__ top_ids,
    uint32_t H,
    uint32_t inter,
    uint32_t experts
) {
    uint32_t k = blockIdx.y;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 8u + warp_id;
    if (row >= inter) return;
    uint64_t exp_id = top_ids[k];
    uint64_t row_w = H >> 1;
    uint64_t row_s = H >> 4;
    uint64_t exp_w = static_cast<uint64_t>(inter) * row_w;
    uint64_t exp_s = static_cast<uint64_t>(inter) * row_s;
    uint64_t scales_off = static_cast<uint64_t>(experts) * exp_w;
    uint64_t s2_off = scales_off + static_cast<uint64_t>(experts) * exp_s;
    const uint8_t *gw = gate_base + exp_id * exp_w + row * row_w;
    const uint8_t *gs = gate_base + scales_off + exp_id * exp_s + row * row_s;
    float gs2 = *reinterpret_cast<const float *>(gate_base + s2_off + exp_id * 4u);
    const uint8_t *uw = up_base + exp_id * exp_w + row * row_w;
    const uint8_t *us = up_base + scales_off + exp_id * exp_s + row * row_s;
    float us2 = *reinterpret_cast<const float *>(up_base + s2_off + exp_id * 4u);
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    uint32_t n_blks = H >> 4;
    if (lane < n_blks) {
        for (uint32_t blk = lane; blk < n_blks; blk += 32u) {
            uint2 gpack = *reinterpret_cast<const uint2 *>(gw + blk * 8u);
            uint2 upack = *reinterpret_cast<const uint2 *>(uw + blk * 8u);
            g_acc += dot16_nvfp4(gpack, gs[blk], x + blk * 16u);
            u_acc += dot16_nvfp4(upack, us[blk], x + blk * 16u);
        }
    }
    g_acc = warp_sum(g_acc) * gs2;
    u_acc = warp_sum(u_acc) * us2;
    if (lane == 0u) act_out[k * inter + row] = silu_f32(g_acc) * u_acc;
}

extern "C" __global__ void k_mc_moe_down_res(
    float *__restrict__ out,
    const uint8_t *__restrict__ down_base,
    const float *__restrict__ act,
    const uint32_t *__restrict__ top_ids,
    const float *__restrict__ top_w,
    const float *__restrict__ shared,
    const float *__restrict__ shared_scalar,
    uint32_t H,
    uint32_t inter,
    uint32_t experts,
    uint32_t top_k
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= H) return;
    uint64_t row_w = inter >> 1;
    uint64_t row_s = inter >> 4;
    uint64_t exp_w = static_cast<uint64_t>(H) * row_w;
    uint64_t exp_s = static_cast<uint64_t>(H) * row_s;
    uint64_t scales_off = static_cast<uint64_t>(experts) * exp_w;
    uint64_t s2_off = scales_off + static_cast<uint64_t>(experts) * exp_s;
    float total = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
        uint64_t eid = top_ids[k];
        const uint8_t *dw = down_base + eid * exp_w + row * row_w;
        const uint8_t *ds = down_base + scales_off + eid * exp_s + row * row_s;
        float ds2 = *reinterpret_cast<const float *>(down_base + s2_off + eid * 4u);
        float d = 0.0f;
        uint32_t n_blks = inter >> 4;
        for (uint32_t blk = lane; blk < n_blks; blk += 32u) {
            uint2 pack = *reinterpret_cast<const uint2 *>(dw + blk * 8u);
            d += dot16_nvfp4(pack, ds[blk], act + k * inter + blk * 16u);
        }
        d = warp_sum(d) * ds2;
        if (lane == 0u) total = fmaf(top_w[k], d, total);
    }
    if (lane == 0u) out[row] = total + shared[row] * (*shared_scalar);
}

extern "C" __global__ void k_mc_shared_gate_up(
    float *__restrict__ out_mid,
    float *__restrict__ out_scalar,
    const int8_t *__restrict__ W_gate,
    const int8_t *__restrict__ W_up,
    const uint16_t *__restrict__ W_scalar,
    const float *__restrict__ x,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t H,
    uint32_t inter
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (blockIdx.x == (inter >> 3)) {
        if (warp_id != 0u) return;
        float sa = 0.0f;
        for (uint32_t i = lane; i < H; i += 32u) sa = fmaf(bf16_to_f32(W_scalar[i]), x[i], sa);
        sa = warp_sum(sa);
        if (lane == 0u) *out_scalar = sigmoid_f32(sa);
        return;
    }
    uint32_t row = blockIdx.x * 8u + warp_id;
    if (row >= inter) return;
    const uint4 *xg = reinterpret_cast<const uint4 *>(x_i8);
    float ga = 0.0f;
    float ua = 0.0f;
    const uint4 *wg = reinterpret_cast<const uint4 *>(W_gate + static_cast<uint64_t>(row) * H);
    const uint4 *wu = reinterpret_cast<const uint4 *>(W_up + static_cast<uint64_t>(row) * H);
    for (uint32_t i = lane; i < (H >> 4); i += 32u) {
        ga = fmaf(static_cast<float>(dot16_i8(wg[i], xg[i])), x_sc[i], ga);
        ua = fmaf(static_cast<float>(dot16_i8(wu[i], xg[i])), x_sc[i], ua);
    }
    ga = warp_sum(ga) * i8_scales(W_gate, inter, H)[row];
    ua = warp_sum(ua) * i8_scales(W_up, inter, H)[row];
    if (lane == 0u) out_mid[row] = silu_f32(ga) * ua;
}

extern "C" __global__ void k_mc_shared_down_res(
    float *__restrict__ residual,
    const int8_t *__restrict__ W_down,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    const float *__restrict__ scalar,
    uint32_t H,
    uint32_t inter
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (row >= H) return;
    const uint4 *w_vec = reinterpret_cast<const uint4 *>(W_down + static_cast<uint64_t>(row) * inter);
    const uint4 *x_vec = reinterpret_cast<const uint4 *>(x_i8);
    float acc = 0.0f;
    for (uint32_t i = lane; i < (inter >> 4); i += 32u) {
        acc = fmaf(static_cast<float>(dot16_i8(w_vec[i], x_vec[i])), x_sc[i], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) residual[row] += acc * i8_scales(W_down, H, inter)[row] * (*scalar);
}


extern "C" __global__ void k_mc_embed_lookup(
    float *__restrict__ out,
    const uint16_t *__restrict__ table,
    const uint32_t *__restrict__ tok_ptr,
    uint32_t hidden,
    uint32_t vocab
) {
    uint32_t tok = *tok_ptr;
    if (tok >= vocab) tok = 0;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) out[i] = bf16_to_f32(table[static_cast<uint64_t>(tok) * hidden + i]);
}

extern "C" __global__ void k_mc_hidden_bf16(
    uint16_t *__restrict__ out,
    const float *__restrict__ x,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(x[i]);
}

extern "C" __global__ void k_mc_argmax(
    uint32_t *__restrict__ out_tok,
    const float *__restrict__ logits,
    uint32_t vocab,
    uint32_t mask_controls,
    uint32_t listen_id,
    uint32_t speak_id
) {
    // Two-stage reduction kept in one block pair via grid-stride local best, then block 0 finalizes
    // after the host relaunches with vocab scanned. This kernel writes the best id of its slice
    // into out_tok only from block 0 after a full scan by thread 0. Vocab is 248168, acceptable
    // for the 1-slot proof path.
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint32_t best = 0;
    float bv = -1e38f;
    for (uint32_t i = 0; i < vocab; ++i) {
        float v = logits[i];
        if (mask_controls && (i == listen_id || i == speak_id)) v = -1e38f;
        if (v > bv) {
            bv = v;
            best = i;
        }
    }
    *out_tok = best;
}

extern "C" __global__ void k_mc_listen_speak(
    float *__restrict__ out_ls,
    const float *__restrict__ logits,
    uint32_t listen_id,
    uint32_t speak_id
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out_ls[0] = logits[listen_id];
        out_ls[1] = logits[speak_id];
    }
}

extern "C" __global__ void k_mc_bf16_to_f32(
    float *__restrict__ out,
    const uint16_t *__restrict__ src,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(src[i]);
}
