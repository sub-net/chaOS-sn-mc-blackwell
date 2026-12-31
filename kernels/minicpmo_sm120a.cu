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

// CHMC0NV4 stores consecutive low/high nibbles (signed 0, .5, 1, 1.5, 2, 3, 4, 6).
// One half2 per byte, low nibble first. w.x covers x[0..7], w.y covers x[8..15].
__device__ __forceinline__ float dot16_nvfp4_h2(uint2 w, uint8_t scale, const __half2 *xh2) {
    uint32_t lo[4], hi[4];
    sm120_e2m1x8_f16x2(w.x, lo);
    sm120_e2m1x8_f16x2(w.y, hi);
    const __half2 *a = reinterpret_cast<const __half2 *>(lo);
    const __half2 *b = reinterpret_cast<const __half2 *>(hi);
    __half2 acc = __hmul2(a[0], xh2[0]);
    #pragma unroll
    for (int i = 1; i < 4; ++i) acc = __hfma2(a[i], xh2[i], acc);
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc = __hfma2(b[i], xh2[4 + i], acc);
    return (__low2float(acc) + __high2float(acc)) * fp8_e4m3_to_f32(scale);
}

// Each half warp loads 16 adjacent pairs of blocks. Distribute the second
// block to the odd lane without changing the original warp reduction tree.
__device__ __forceinline__ uint2 mc_load_fp4(const uint8_t *row, unsigned lane) {
    uint4 w = make_uint4(0, 0, 0, 0);
    if (lane < 16) w = sm120_ld_v4_evict(row + lane * 16, sm120_l2_evict_first_policy());
    uint32_t a = __shfl_sync(0xffffffff, w.x, lane >> 1);
    uint32_t b = __shfl_sync(0xffffffff, w.y, lane >> 1);
    uint32_t c = __shfl_sync(0xffffffff, w.z, lane >> 1);
    uint32_t d = __shfl_sync(0xffffffff, w.w, lane >> 1);
    return (lane & 1) ? make_uint2(c, d) : make_uint2(a, b);
}

__device__ __forceinline__ float mc_bf16_at(uint4 w, unsigned i) {
    unsigned pair = i < 4 ? (i < 2 ? w.x : w.y) : (i < 6 ? w.z : w.w);
    return bf16_to_f32(uint16_t(pair >> (16 * (i & 1))));
}

__device__ __forceinline__ float mc_bf16_dot2048(const uint16_t *w, const float *x) {
    float acc = 0.f;
    #pragma unroll
    for (unsigned i = threadIdx.x & 31; i < 256; i += 32) {
        uint4 v = sm120_ld_v4_evict(w + 8 * i, sm120_l2_evict_first_policy());
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float4 a = reinterpret_cast<const float4 *>(x)[2 * i + j];
            acc = fmaf(mc_bf16_at(v, 4 * j), a.x, acc);
            acc = fmaf(mc_bf16_at(v, 4 * j + 1), a.y, acc);
            acc = fmaf(mc_bf16_at(v, 4 * j + 2), a.z, acc);
            acc = fmaf(mc_bf16_at(v, 4 * j + 3), a.w, acc);
        }
    }
    return warp_sum(acc);
}

template<int K>
struct McI8Tile {
    uint4 x[K / 16];
    float scale[K / 16];

    __device__ __forceinline__ void load(const int8_t *src, const float *sc) {
        for (unsigned i = threadIdx.x; i < K / 16; i += blockDim.x) {
            x[i] = reinterpret_cast<const uint4 *>(src)[i];
            scale[i] = sc[i];
        }
        __syncthreads();
    }

    template<int N = K>
    __device__ __forceinline__ float dot(const int8_t *row) const {
        const unsigned lane = threadIdx.x & 31;
        const uint64_t policy = sm120_l2_evict_first_policy();
        uint4 w_cur = sm120_ld_v4_evict(row + 16 * lane, policy);
        float acc = 0.f;
        #pragma unroll
        for (unsigned off = 0; off < N / 16; off += 32) {
            unsigned i = lane + off;
            uint4 w_nxt = {};
            if (off + 32 < N / 16) w_nxt = sm120_ld_v4_evict(row + 16 * (i + 32), policy);
            acc = fmaf(float(dot16_i8(w_cur, x[i])), scale[i], acc);
            w_cur = w_nxt;
        }
        return warp_sum(acc);
    }
};

// One block-16 scale per half warp, including across head boundaries.
__device__ __forceinline__ void mc_quant16(float val, unsigned idx, int8_t *out, float *sc) {
    float mx = fabsf(val);
    #pragma unroll
    for (int d = 8; d; d >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d, 16));
    float scale = fmaxf(mx, 1e-12f) * (1.f / 127.f);
    if ((idx & 15) == 0) sc[idx >> 4] = scale;
    out[idx] = f32_to_i8(val, 1.f / scale);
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
    float *__restrict__ x,
    const float *__restrict__ delta,
    const uint16_t *__restrict__ w_bf16,
    uint32_t n,
    float eps
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    __shared__ float s_red[8];
    const unsigned tid = threadIdx.x;
    float vals[8];
    float sum = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        unsigned i = tid + 256 * j;
        float v = x[i];
        if (delta) x[i] = v = __fadd_rn(v, delta[i]);
        vals[j] = v;
        sum = fmaf(v, v, sum);
    }
    sum = warp_sum(sum);
    if ((tid & 31) == 0) s_red[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = warp_sum(tid < 8 ? s_red[tid] : 0.f);
        if (!tid) s_red[0] = rsqrtf(sum / float(n) + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        unsigned i = tid + 256 * j;
        float v = vals[j] * inv * bf16_to_f32(w_bf16[i]);
        out_f32[i] = v;
        // out_i8 is CTA-uniform: live NVFP4 decode skips the unused INT8 pack.
        if (out_i8) mc_quant16(v, i, out_i8, out_sc);
    }
}

extern "C" __global__ void k_mc_i8_matvec(
    float *__restrict__ out,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    uint32_t M,
    uint32_t K
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    // K=2048 for the vocabulary and K=4096 for both output projections.
    __shared__ McI8Tile<4096> tile;
    for (unsigned i = threadIdx.x; i < K / 16; i += blockDim.x) {
        tile.x[i] = reinterpret_cast<const uint4 *>(x_i8)[i];
        tile.scale[i] = x_sc[i];
    }
    __syncthreads();
    unsigned row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= M) return;
    const int8_t *w = W + uint64_t(row) * K;
    float acc = K == 2048 ? tile.dot<2048>(w) : tile.dot<4096>(w);
    if (!(threadIdx.x & 31)) out[row] = acc * i8_scales(W, M, K)[row];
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
    sm120_pdl_wait();
    sm120_pdl_trigger();
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t i8_end = gdn_qkv + gdn_v_dim;
    uint32_t a_end = i8_end + gdn_v_heads;
    uint32_t total = a_end + gdn_v_heads;
    // QKV and Z each span whole CTAs. BF16 rows never need the INT8 tile.
    if (blockIdx.x < i8_end / 4) {
        __shared__ McI8Tile<2048> tile;
        tile.load(x_i8, x_sc);
        if (g_row >= i8_end) return;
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
        float acc = tile.dot(w_row);
        if (lane == 0u) *dst = acc * row_scale;
    } else {
        if (g_row >= total) return;
        const uint16_t *W = (g_row < a_end) ? W_a : W_b;
        uint32_t r = (g_row < a_end) ? (g_row - i8_end) : (g_row - a_end);
        float *dst = (g_row < a_end) ? out_a : out_b;
        const uint16_t *w = W + r * 2048;
        float acc = mc_bf16_dot2048(w, x_f32);
        if (lane == 0u) dst[r] = acc;
    }
}

extern "C" __global__ void k_mc_gdn_conv_silu(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state,
    uint32_t channels
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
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
    const float *__restrict__ a_in,
    const float *__restrict__ b_in,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    float *__restrict__ state_s,
    uint32_t gdn_k_heads,
    uint32_t gdn_v_heads
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    unsigned h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wk = tid >> 5;
    unsigned v = blockIdx.y * 32 + lane, k_base = wk * 16;
    unsigned kh = h / (gdn_v_heads / gdn_k_heads);
    unsigned k_off = gdn_k_heads * 128;
    __shared__ float s_q[128], s_k[128], norm[8];
    __shared__ float s_red[8][32], s_o[8][32];
    float x = qkv[(tid < 128 ? 0 : k_off) + kh * 128 + (tid & 127)];
    float sq = warp_sum(x * x);
    if (!lane) norm[wk] = sq;

    // Each warp keeps a disjoint stripe of recurrent state in registers.
    float *S = state_s + h * 16384 + k_base * 128 + v;
    float s_col[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) s_col[i] = S[i * 128];
    __syncthreads();
    unsigned base = wk & 4;
    float inv = rsqrtf(norm[base] + norm[base+1] + norm[base+2] + norm[base+3] + 1e-6f);
    if (tid < 128) s_q[tid] = x * (inv * 0.08838834764831845f);
    else s_k[tid - 128] = x * inv;
    __syncthreads();

    float kv_part = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) kv_part = fmaf(s_col[i], s_k[k_base + i], kv_part);
    s_red[wk][lane] = kv_part;
    float beta = sigmoid_f32(b_in[h]);
    float dt = a_in[h] + dt_bias[h];
    float decay = expf(-expf(a_log[h]) * (dt > 20.f ? dt : log1pf(expf(dt))));
    __syncthreads();
    float kv_mem = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) kv_mem += s_red[i][lane];
    float delta = (qkv[2 * k_off + h * 128 + v] - kv_mem * decay) * beta;
    float o_part = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float sn = fmaf(s_col[i], decay, s_k[k_base + i] * delta);
        S[i * 128] = sn;
        o_part = fmaf(sn, s_q[k_base + i], o_part);
    }
    s_o[wk][lane] = o_part;
    __syncthreads();
    if (!wk) {
        float o = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o += s_o[i][lane];
        out_f32[h * 128 + v] = o;
    }
}

extern "C" __global__ void k_mc_gdn_norm_quant(
    int8_t *__restrict__ dst_i8,
    float *__restrict__ dst_sc,
    const float *src,
    const float *__restrict__ z,
    const uint16_t *__restrict__ norm_w,
    float *dst_f32
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    __shared__ float red[4];
    unsigned v = threadIdx.x, idx = blockIdx.x * 128 + v;
    float o = src[idx];
    float sq = warp_sum(o * o);
    if ((v & 31) == 0) red[v >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.f / 128.f) + 1e-6f);
    float val = o * inv * bf16_to_f32(norm_w[v]) * silu_f32(z[idx]);
    // Each thread owns a unique idx, so in-place dst_f32 == src is race-free.
    if (dst_f32) dst_f32[idx] = val;
    if (dst_i8) mc_quant16(val, idx, dst_i8, dst_sc);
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
    sm120_pdl_wait();
    sm120_pdl_trigger();
    __shared__ McI8Tile<2048> tile;
    tile.load(x_i8, x_sc);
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
    float acc = tile.dot(w_row);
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
    sm120_pdl_wait();
    sm120_pdl_trigger();
    __shared__ float s_x[256];
    __shared__ float s_red[8];
    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = *pos_ptr;
    uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(pos) + *rope_delta_ptr);
    if (mrope_ptr[3] != 0u) {
        rope_pos = mrope_ptr[(d & 31u) % 3u];
    }
    const bool is_q = b < q_heads;
    unsigned head = is_q ? b : b - q_heads;
    const float *src = is_q ? q_gate_raw + head * 512u : k_raw + head * 256u;
    float val = src[d];
    float sq = warp_sum(val * val);
    if ((d & 31u) == 0u) s_red[d >> 5] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += s_red[i];
    float inv = rsqrtf(tot * (1.0f / 256.0f) + 1e-6f);
    s_x[d] = val * inv * bf16_to_f32((is_q ? q_norm_w : k_norm_w)[d]);
    __syncthreads();
    float res = s_x[d];
    if (d < 64u) {
        uint32_t pair = d & 31u;
        float inv_freq = __expf(-static_cast<float>(pair * 2u) * 0.25184524454622375f);
        float ang = static_cast<float>(rope_pos) * inv_freq;
        float c, s;
        __sincosf(ang, &s, &c);
        float x0 = s_x[pair], x1 = s_x[pair + 32u];
        res = (d < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    res = fwht256_cta(res, s_x, d);
    if (is_q) {
        gate_out[head * 256 + d] = src[256 + d];
        q_out[head * 256 + d] = res;
    } else {
        uint64_t base = (uint64_t(head) * max_seq + pos) * 256;
        k_cache[base + d] = f32_to_bf16(res);
        v_cache[base + d] = f32_to_bf16(v_raw[head * 256 + d]);
    }
}

__device__ __forceinline__ unsigned mc_qsa_splits(unsigned total) {
    return min(64u, (total + 7) / 8);
}

extern "C" __global__ void __launch_bounds__(256, 4) k_mc_qsa_gqa_splitk(
    float *__restrict__ partial,
    const float *__restrict__ q,
    const uint16_t *__restrict__ k_cache,
    const uint16_t *__restrict__ v_cache,
    const uint32_t *__restrict__ pos_ptr,
    uint32_t max_seq
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    unsigned total = *pos_ptr + 1, splits = mc_qsa_splits(total), sp = blockIdx.y;
    if (sp >= splits) return;
    unsigned chunk = (total + splits - 1) / splits;
    unsigned t0 = sp * chunk, t1 = min(t0 + chunk, total);
    unsigned kv_h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned h = kv_h * 8 + warp;
    __shared__ uint4 s_K[8][32], s_V[8][32];
    float query[8], o[8] = {};
    #pragma unroll
    for (int d = 0; d < 8; ++d) query[d] = q[h * 256 + lane * 8 + d] * 0.0625f;
    float m = -1e30f, l = 0.f;
    for (unsigned t = t0; t < t1; t += 8) {
        unsigned n = min(8u, t1 - t);
        if (warp < n) {
            unsigned idx = (kv_h * max_seq + t + warp) * 32 + lane;
            s_K[warp][lane] = __ldg(reinterpret_cast<const uint4 *>(k_cache) + idx);
            s_V[warp][lane] = __ldg(reinterpret_cast<const uint4 *>(v_cache) + idx);
        }
        __syncthreads();
        for (unsigned j = 0; j < n; ++j) {
            uint4 k = s_K[j][lane], v = s_V[j][lane];
            float dot = 0.f;
            #pragma unroll
            for (int d = 0; d < 8; ++d) dot = fmaf(query[d], mc_bf16_at(k, d), dot);
            float score = sm120_warp_sum_xor(dot), next = fmaxf(m, score);
            float alpha = __expf(m - next), p = __expf(score - next);
            #pragma unroll
            for (int d = 0; d < 8; ++d) o[d] = o[d] * alpha + p * mc_bf16_at(v, d);
            l = l * alpha + p;
            m = next;
        }
        __syncthreads();
    }
    // A rounded-up chunk can leave active splits empty. Publish zero mass for them.
    float *out = partial + (h * 64 + sp) * 258;
    float *vec = out + lane * 8;
    if (sp & 1) {
        // Odd records are only 8-byte aligned at this stride.
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            reinterpret_cast<float2 *>(vec)[i] = make_float2(o[2*i], o[2*i+1]);
    } else {
        reinterpret_cast<float4 *>(vec)[0] = make_float4(o[0], o[1], o[2], o[3]);
        reinterpret_cast<float4 *>(vec)[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
    if (!lane) { out[256] = m; out[257] = l; }
}

extern "C" __global__ void k_mc_qsa_gqa_reduce(
    int8_t *__restrict__ dst_i8,
    float *__restrict__ dst_sc,
    const float *__restrict__ partial,
    const float *__restrict__ gate,
    const uint32_t *__restrict__ pos_ptr,
    float *__restrict__ dst_f32
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    unsigned h = blockIdx.x, d = threadIdx.x, splits = mc_qsa_splits(*pos_ptr + 1);
    const float *rows = partial + h * 64 * 258;
    __shared__ float s_m[64], s_l[64];
    if (d < splits) {
        s_m[d] = rows[d * 258 + 256];
        s_l[d] = rows[d * 258 + 257];
    }
    __syncthreads();
    float mx = -1e30f;
    for (unsigned sp = 0; sp < splits; ++sp)
        if (s_l[sp] > 0.f) mx = fmaxf(mx, s_m[sp]);
    float acc = 0.f, l = 0.f;
    for (unsigned sp = 0; sp < splits; ++sp) {
        float sc = __expf(s_m[sp] - mx);
        l = fmaf(s_l[sp], sc, l);
        acc = fmaf(rows[sp * 258 + d], sc, acc);
    }
    unsigned idx = h * 256 + d;
    float val = (acc / fmaxf(l, 1e-12f)) * sigmoid_f32(gate[idx]);
    if (dst_f32) dst_f32[idx] = val;
    if (dst_i8) mc_quant16(val, idx, dst_i8, dst_sc);
}

// Warp reduction shared by routing and sampling. Strict > in the serial
// scan selected the first (lowest) id on ties.
struct McPick { float value; unsigned id; };

__device__ __forceinline__ McPick mc_warp_best(McPick p) {
    #pragma unroll
    for (unsigned d = 16; d; d >>= 1) {
        float v = __shfl_down_sync(0xffffffff, p.value, d);
        unsigned i = __shfl_down_sync(0xffffffff, p.id, d);
        if (v > p.value || (v == p.value && i < p.id)) p = {v, i};
    }
    return p;
}

extern "C" __global__ void k_mc_moe_router(
    uint32_t *__restrict__ top_ids,
    float *__restrict__ top_w,
    const float *__restrict__ logits,
    const float *__restrict__ mid,
    int8_t *__restrict__ mid_i8,
    float *__restrict__ mid_sc
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    // The other 16 CTAs quantize shared SwiGLU while CTA 0 selects experts.
    if (blockIdx.x) {
        if (!mid_i8) return;
        unsigned idx = (blockIdx.x - 1) * 32 + threadIdx.x;
        mc_quant16(mid[idx], idx, mid_i8, mid_sc);
        return;
    }
    // One warp holds all 256 logits. Each round discards only the winner.
    unsigned lane = threadIdx.x;
    float vals[8], weights[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] = logits[32 * i + lane];
    float sum = 0.f, mx = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        McPick best = {-1e38f, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (vals[i] > best.value) best = {vals[i], 32 * i + lane};
        best = mc_warp_best(best);
        unsigned id = __shfl_sync(0xffffffff, best.id, 0);
        float val = __shfl_sync(0xffffffff, best.value, 0);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (32 * i + lane == id) vals[i] = -1e38f;
        if (k == 0) mx = val;
        weights[k] = __expf(val - mx);
        sum += weights[k];
        if (!lane) top_ids[k] = id;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        if (!lane) top_w[k] = weights[k] / sum;
}

__device__ __forceinline__ float mc_maxabs4(float4 a) {
    return fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
}

__device__ __forceinline__ void mc_cache_h2(__half2 *dst, float4 a, float inv) {
    dst[0] = __floats2half2_rn(a.x * inv, a.y * inv);
    dst[1] = __floats2half2_rn(a.z * inv, a.w * inv);
}

__device__ __forceinline__ __half2 mc_e2m1x2_h2(uint8_t b) {
    uint32_t d[4];
    sm120_e2m1x8_f16x2(static_cast<uint32_t>(b), d);
    return *reinterpret_cast<const __half2 *>(&d[0]);
}

__device__ __forceinline__ float mc_nvfp4_row_scale(
    const uint8_t *base, uint64_t M, uint64_t K, uint64_t row
) {
    return *reinterpret_cast<const float *>(base + M * (K / 2 + K / 16) + row * 4);
}

// Max-normalize K FP32 activations into packed half2 SMEM. K is a multiple of 512.
// Keep SMEM pointers non-__restrict__ and read s_wmax[0..3] after the barrier directly:
// CUDA 13 nvcc hoists a post-barrier load of a __restrict__ __shared__ scalar
// ahead of bar.sync 0 for non-writing threads.
template<int K>
__device__ __forceinline__ void mc_stage_xh2(
    __half2 *dst,
    const float *__restrict__ x,
    float *s_wmax,
    float &x_max
) {
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    float4 vec[K / 512];
    float mx = 0.f;
    #pragma unroll
    for (int i = 0; i < K / 512; ++i) {
        vec[i] = reinterpret_cast<const float4 *>(x)[threadIdx.x + 128 * i];
        mx = fmaxf(mx, mc_maxabs4(vec[i]));
    }
    mx = warp_max(mx);
    if (!lane) s_wmax[warp_id] = mx;
    __syncthreads();
    x_max = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    float inv = x_max > 0.f ? 1.f / x_max : 0.f;
    #pragma unroll
    for (int i = 0; i < K / 512; ++i)
        mc_cache_h2(dst + 2 * (threadIdx.x + 128 * i), vec[i], inv);
    __syncthreads();
}

// 1-ahead pipelined NVFP4 row dot. One mc_load_fp4 call covers 32 blocks = 512 K.
template<int K>
__device__ __forceinline__ float mc_nvfp4_dot_row(
    const uint8_t *__restrict__ base,
    uint64_t M,
    uint64_t row,
    const __half2 *__restrict__ s_xh2,
    float x_max
) {
    uint32_t lane = threadIdx.x & 31u;
    const uint8_t *w = base + row * (static_cast<uint64_t>(K) >> 1);
    const uint8_t *sc = base + M * (static_cast<uint64_t>(K) >> 1) + row * (static_cast<uint64_t>(K) >> 4);
    constexpr unsigned nblk = static_cast<unsigned>(K) / 16u;
    float acc = 0.f;
    uint2 wp = mc_load_fp4(w, lane);
    uint8_t s = sc[lane];
    #pragma unroll
    for (unsigned i = 0; i < nblk; i += 32) {
        uint2 wn = {};
        uint8_t sn = 0;
        if (i + 32 < nblk) {
            wn = mc_load_fp4(w + (i + 32) * 8, lane);
            sn = sc[i + 32 + lane];
        }
        acc += dot16_nvfp4_h2(wp, s, s_xh2 + (i + lane) * 8);
        wp = wn;
        s = sn;
    }
    return warp_sum(acc) * (mc_nvfp4_row_scale(base, M, static_cast<uint64_t>(K), row) * x_max);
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
    sm120_pdl_wait();
    sm120_pdl_trigger();
    uint32_t k = blockIdx.y;
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    __shared__ __half2 s_xh2[1024];
    __shared__ float s_wmax[4], s_xmax;
    float4 vec[4];
    float mx = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        vec[i] = reinterpret_cast<const float4 *>(x)[threadIdx.x + 128 * i];
        mx = fmaxf(mx, mc_maxabs4(vec[i]));
    }
    mx = warp_max(mx);
    if (!lane) s_wmax[warp_id] = mx;
    __syncthreads();
    if (!threadIdx.x)
        s_xmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    __syncthreads();
    float x_max = s_xmax, inv_x = x_max > 0.f ? 1.f / x_max : 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        mc_cache_h2(s_xh2 + 2 * (threadIdx.x + 128 * i), vec[i], inv_x);
    __syncthreads();
    uint32_t row = blockIdx.x * 4u + warp_id;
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
    float g_acc = 0.f, u_acc = 0.f;
    uint2 gp = mc_load_fp4(gw, lane), up = mc_load_fp4(uw, lane);
    uint8_t gsc = gs[lane], usc = us[lane];
    #pragma unroll
    for (unsigned i = 0; i < 128; i += 32) {
        uint2 gp_nxt = {}, up_nxt = {};
        uint8_t gs_nxt = 0, us_nxt = 0;
        if (i + 32 < 128) {
            gp_nxt = mc_load_fp4(gw + (i + 32) * 8, lane);
            up_nxt = mc_load_fp4(uw + (i + 32) * 8, lane);
            gs_nxt = gs[i + 32 + lane];
            us_nxt = us[i + 32 + lane];
        }
        const __half2 *a = s_xh2 + (i + lane) * 8;
        g_acc += dot16_nvfp4_h2(gp, gsc, a);
        u_acc += dot16_nvfp4_h2(up, usc, a);
        gp = gp_nxt; up = up_nxt;
        gsc = gs_nxt; usc = us_nxt;
    }
    g_acc = warp_sum(g_acc) * (gs2 * x_max);
    u_acc = warp_sum(u_acc) * (us2 * x_max);
    if (!lane) act_out[k * inter + row] = silu_f32(g_acc) * u_acc;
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
    const uint16_t *__restrict__ W_router,
    float *__restrict__ logits,
    uint32_t H,
    uint32_t inter
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    // Append the 256 BF16 router rows and the scalar gate to the same grid.
    if (blockIdx.x >= inter / 4) {
        unsigned r = 4 * blockIdx.x + warp_id - inter;
        if (r > 256) return;
        const uint16_t *w = r == 256 ? W_scalar : W_router + r * H;
        float acc = mc_bf16_dot2048(w, x);
        if (!lane) {
            if (r == 256) *out_scalar = sigmoid_f32(acc);
            else logits[r] = acc;
        }
        return;
    }
    __shared__ McI8Tile<2048> tile;
    tile.load(x_i8, x_sc);
    unsigned row = blockIdx.x * 4 + warp_id;
    float ga = tile.dot(W_gate + row * H) * i8_scales(W_gate, inter, H)[row];
    float ua = tile.dot(W_up + row * H) * i8_scales(W_up, inter, H)[row];
    if (lane == 0u) out_mid[row] = silu_f32(ga) * ua;
}

extern "C" __global__ void k_mc_moe_down_shared_res(
    float *__restrict__ residual,
    const int8_t *__restrict__ W_down,
    const int8_t *__restrict__ sh_i8,
    const float *__restrict__ sh_sc,
    const float *__restrict__ scalar,
    const uint8_t *__restrict__ down_base,
    const float *__restrict__ act,
    const uint32_t *__restrict__ top_ids,
    const float *__restrict__ top_w
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    constexpr unsigned H = 2048, inter = 512, rows = 256 * H;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned row = blockIdx.x * 4 + warp;
    __shared__ __half2 s_act_h2[8][256];
    __shared__ float s_act_sc[8], s_top_w[8];
    __shared__ uint32_t s_top_ids[8];
    __shared__ uint4 s_sh_i8[32];
    __shared__ float s_sh_sc[32];
    if (tid < 32) {
        s_sh_i8[tid] = reinterpret_cast<const uint4 *>(sh_i8)[tid];
        s_sh_sc[tid] = sh_sc[tid];
    }
    // A warp owns two complete activations, including their routing weights.
    #pragma unroll
    for (unsigned k = warp; k < 8; k += 4) {
        if (!lane) {
            s_top_ids[k] = top_ids[k];
            s_top_w[k] = top_w[k];
        }
        float4 vec[4];
        float mx = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vec[i] = reinterpret_cast<const float4 *>(act + k * inter)[32 * i + lane];
            mx = fmaxf(mx, mc_maxabs4(vec[i]));
        }
        mx = sm120_warp_max_xor(mx);
        float inv = mx > 0.f ? 1.f / mx : 0.f;
        if (!lane) s_act_sc[k] = mx * s_top_w[k];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            mc_cache_h2(s_act_h2[k] + 2 * (32 * i + lane), vec[i], inv);
    }
    __syncthreads();
    const uint8_t *scales = down_base + rows * (inter / 2);
    const float *ds2 = reinterpret_cast<const float *>(scales + rows * (inter / 16));
    struct Block { uint2 w; uint8_t scale; float gain; };
    auto load = [&](unsigned k) {
        unsigned eid = s_top_ids[k], r = eid * H + row;
        return Block{mc_load_fp4(down_base + r * (inter / 2), lane),
                     scales[r * 32 + lane], ds2[eid] * s_act_sc[k]};
    };
    Block cur = load(0), next = load(1);
    float total = 0.f;
    #pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        Block ahead = {};
        if (k + 2 < 8) ahead = load(k + 2);
        float d = dot16_nvfp4_h2(cur.w, cur.scale, s_act_h2[k] + lane * 8);
        total = fmaf(warp_sum(d), cur.gain, total);
        cur = next;
        next = ahead;
    }
    uint4 w = sm120_ld_v4_evict(W_down + row * inter + lane * 16, sm120_l2_evict_first_policy());
    float acc = warp_sum(float(dot16_i8(w, s_sh_i8[lane])) * s_sh_sc[lane]);
    if (!lane) {
        float shared = acc * i8_scales(W_down, H, inter)[row];
        residual[row] = __fadd_rn(residual[row], fmaf(shared, *scalar, total));
    }
}

// Boot only. One CTA per row. 4/6 MSE-optimal INT8 -> NVFP4 pack.
// Layout at dst: [M, K/2] e2m1x2 | [M, K/16] ue4m3 | [M] f32 row scale.
extern "C" __global__ void k_mc_quant_i8_to_nvfp4(
    uint8_t *__restrict__ dst,
    const int8_t *__restrict__ src,
    uint32_t M,
    uint32_t K
) {
    uint32_t row = blockIdx.x;
    if (row >= M) return;
    uint32_t tid = threadIdx.x;
    uint32_t n_blk = K >> 4;
    const int8_t *s_row = src + static_cast<uint64_t>(row) * static_cast<uint64_t>(K);
    uint8_t *d_w = dst + static_cast<uint64_t>(row) * (static_cast<uint64_t>(K) >> 1);
    uint8_t *d_s = dst + static_cast<uint64_t>(M) * (static_cast<uint64_t>(K) >> 1)
                 + static_cast<uint64_t>(row) * n_blk;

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
        uint8_t s_fp8 = sm120_f32_to_ue4m3(sc6);
        float sc_q = fp8_e4m3_to_f32(s_fp8);
        float inv_sc = (amax > 0 && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
        if (amax > 0) {
            float sc4 = fmaxf(static_cast<float>(amax) * 0.25f, 0.015625f);
            uint8_t s_fp8_4 = sm120_f32_to_ue4m3(sc4);
            if (s_fp8_4 != s_fp8) {
                float sc_q4 = fp8_e4m3_to_f32(s_fp8_4);
                float inv_sc4 = (sc_q4 > 0.0f) ? (1.0f / sc_q4) : 0.0f;
                float err6 = 0.0f;
                float err4 = 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    float f0 = static_cast<float>(vals[2u * j + 0u]);
                    float f1 = static_cast<float>(vals[2u * j + 1u]);
                    uint8_t q6 = sm120_f32x2_to_e2m1x2(f0 * inv_sc, f1 * inv_sc);
                    __half2 h6 = mc_e2m1x2_h2(q6);
                    float d6_0 = __low2float(h6) * sc_q - f0;
                    float d6_1 = __high2float(h6) * sc_q - f1;
                    err6 = fmaf(d6_0, d6_0, fmaf(d6_1, d6_1, err6));
                    uint8_t q4 = sm120_f32x2_to_e2m1x2(f0 * inv_sc4, f1 * inv_sc4);
                    __half2 h4 = mc_e2m1x2_h2(q4);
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
            out8[j] = sm120_f32x2_to_e2m1x2(lo, hi);
        }
    }

    if (tid == 0u) {
        float wsc = i8_scales(src, static_cast<uint64_t>(M), static_cast<uint64_t>(K))[row];
        *reinterpret_cast<float *>(
            dst + static_cast<uint64_t>(M) * ((static_cast<uint64_t>(K) >> 1) + (static_cast<uint64_t>(K) >> 4))
                + static_cast<uint64_t>(row) * 4ULL
        ) = wsc;
    }
}

extern "C" __global__ void k_mc_gdn_in_proj_nvfp4(
    float *__restrict__ out_qkv,
    float *__restrict__ out_z,
    float *__restrict__ out_a,
    float *__restrict__ out_b,
    const uint8_t *__restrict__ W_qkv,
    const uint8_t *__restrict__ W_z,
    const uint16_t *__restrict__ W_a,
    const uint16_t *__restrict__ W_b,
    const float *__restrict__ x_f32,
    uint32_t H,
    uint32_t gdn_qkv,
    uint32_t gdn_v_dim,
    uint32_t gdn_v_heads
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t i8_end = gdn_qkv + gdn_v_dim;
    uint32_t a_end = i8_end + gdn_v_heads;
    uint32_t total = a_end + gdn_v_heads;
    __shared__ uint32_t s_i8_end, s_a_end, s_total, s_v_dim;
    if (!threadIdx.x) {
        s_i8_end = i8_end;
        s_a_end = a_end;
        s_total = total;
        s_v_dim = gdn_v_dim;
    }
    __syncthreads();
    i8_end = s_i8_end;
    a_end = s_a_end;
    total = s_total;
    if (blockIdx.x < i8_end / 4) {
        __shared__ __half2 s_xh2[1024];
        __shared__ float s_wmax[4];
        float x_max;
        mc_stage_xh2<2048>(s_xh2, x_f32, s_wmax, x_max);
        if (g_row >= i8_end) return;
        const uint8_t *W;
        float *dst;
        uint32_t M, r;
        if (g_row < gdn_qkv) {
            W = W_qkv;
            dst = out_qkv;
            M = gdn_qkv;
            r = g_row;
        } else {
            r = g_row - gdn_qkv;
            W = W_z;
            dst = out_z;
            M = s_v_dim;
        }
        float acc = mc_nvfp4_dot_row<2048>(W, M, r, s_xh2, x_max);
        if (lane == 0u) dst[r] = acc;
    } else {
        if (g_row >= total) return;
        const uint16_t *W = (g_row < a_end) ? W_a : W_b;
        uint32_t r = (g_row < a_end) ? (g_row - i8_end) : (g_row - a_end);
        float *dst = (g_row < a_end) ? out_a : out_b;
        const uint16_t *w = W + r * H;
        float acc = mc_bf16_dot2048(w, x_f32);
        if (lane == 0u) dst[r] = acc;
    }
}

extern "C" __global__ void k_mc_qsa_qkv_nvfp4(
    float *__restrict__ out_q,
    float *__restrict__ out_k,
    float *__restrict__ out_v,
    const uint8_t *__restrict__ W_q,
    const uint8_t *__restrict__ W_k,
    const uint8_t *__restrict__ W_v,
    const float *__restrict__ x_f32,
    uint32_t H,
    uint32_t q_rows,
    uint32_t kv_rows
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    __shared__ __half2 s_xh2[1024];
    __shared__ float s_wmax[4];
    float x_max;
    mc_stage_xh2<2048>(s_xh2, x_f32, s_wmax, x_max);
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g_row = blockIdx.x * 4u + warp_id;
    uint32_t k_end = q_rows + kv_rows;
    if (g_row >= k_end + kv_rows) return;
    const uint8_t *W;
    float *dst;
    uint32_t M, r;
    if (g_row < q_rows) {
        W = W_q;
        dst = out_q;
        M = q_rows;
        r = g_row;
    } else if (g_row < k_end) {
        r = g_row - q_rows;
        W = W_k;
        dst = out_k;
        M = kv_rows;
    } else {
        r = g_row - k_end;
        W = W_v;
        dst = out_v;
        M = kv_rows;
    }
    float acc = mc_nvfp4_dot_row<2048>(W, M, r, s_xh2, x_max);
    if (lane == 0u) dst[r] = acc;
    (void)H;
}

extern "C" __global__ void k_mc_nvfp4_matvec(
    float *__restrict__ out,
    const uint8_t *__restrict__ W,
    const float *__restrict__ x_f32,
    uint32_t M,
    uint32_t K
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    if (K != 4096u) return;
    __shared__ __half2 s_xh2[2048];
    __shared__ float s_wmax[4];
    float x_max;
    mc_stage_xh2<4096>(s_xh2, x_f32, s_wmax, x_max);
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= M) return;
    float acc = mc_nvfp4_dot_row<4096>(W, M, row, s_xh2, x_max);
    if (lane == 0u) out[row] = acc;
}

extern "C" __global__ void k_mc_shared_gate_up_nvfp4(
    float *__restrict__ out_mid,
    float *__restrict__ out_scalar,
    const uint8_t *__restrict__ W_gate,
    const uint8_t *__restrict__ W_up,
    const uint16_t *__restrict__ W_scalar,
    const float *__restrict__ x,
    const uint16_t *__restrict__ W_router,
    float *__restrict__ logits,
    uint32_t H,
    uint32_t inter
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    __shared__ uint32_t s_inter;
    if (!threadIdx.x) s_inter = inter;
    __syncthreads();
    uint32_t inter_u = s_inter;
    if (blockIdx.x >= inter_u / 4) {
        unsigned r = 4 * blockIdx.x + warp_id - inter_u;
        if (r > 256) return;
        const uint16_t *w = r == 256 ? W_scalar : W_router + r * H;
        float acc = mc_bf16_dot2048(w, x);
        if (!lane) {
            if (r == 256) *out_scalar = sigmoid_f32(acc);
            else logits[r] = acc;
        }
        return;
    }
    __shared__ __half2 s_xh2[1024];
    __shared__ float s_wmax[4];
    float x_max;
    mc_stage_xh2<2048>(s_xh2, x, s_wmax, x_max);
    unsigned row = blockIdx.x * 4 + warp_id;
    float ga = mc_nvfp4_dot_row<2048>(W_gate, inter_u, row, s_xh2, x_max);
    float ua = mc_nvfp4_dot_row<2048>(W_up, inter_u, row, s_xh2, x_max);
    if (lane == 0u) out_mid[row] = silu_f32(ga) * ua;
}

extern "C" __global__ void k_mc_moe_down_shared_res_nvfp4(
    float *__restrict__ residual,
    const uint8_t *__restrict__ W_down,
    const float *__restrict__ sh_mid,
    const float *__restrict__ scalar,
    const uint8_t *__restrict__ down_base,
    const float *__restrict__ act,
    const uint32_t *__restrict__ top_ids,
    const float *__restrict__ top_w
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    constexpr unsigned H = 2048, inter = 512, rows = 256 * H;
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    unsigned row = blockIdx.x * 4 + warp;
    __shared__ __half2 s_act_h2[8][256];
    __shared__ float s_act_sc[8], s_top_w[8];
    __shared__ uint32_t s_top_ids[8];
    __shared__ __half2 s_sh_h2[256];
    __shared__ float s_sh_wmax[4], s_sh_max;
    #pragma unroll
    for (unsigned k = warp; k < 8; k += 4) {
        if (!lane) {
            s_top_ids[k] = top_ids[k];
            s_top_w[k] = top_w[k];
        }
        float4 vec[4];
        float mx = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            vec[i] = reinterpret_cast<const float4 *>(act + k * inter)[32 * i + lane];
            mx = fmaxf(mx, mc_maxabs4(vec[i]));
        }
        mx = sm120_warp_max_xor(mx);
        float inv = mx > 0.f ? 1.f / mx : 0.f;
        if (!lane) s_act_sc[k] = mx * s_top_w[k];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            mc_cache_h2(s_act_h2[k] + 2 * (32 * i + lane), vec[i], inv);
    }
    float4 sh_vec = reinterpret_cast<const float4 *>(sh_mid)[tid];
    float sh_mx = warp_max(mc_maxabs4(sh_vec));
    if (!lane) s_sh_wmax[warp] = sh_mx;
    __syncthreads();
    if (!tid)
        s_sh_max = fmaxf(fmaxf(s_sh_wmax[0], s_sh_wmax[1]), fmaxf(s_sh_wmax[2], s_sh_wmax[3]));
    __syncthreads();
    float sh_max = s_sh_max;
    float sh_inv = sh_max > 0.f ? 1.f / sh_max : 0.f;
    mc_cache_h2(s_sh_h2 + 2 * tid, sh_vec, sh_inv);
    __syncthreads();
    const uint8_t *scales = down_base + rows * (inter / 2);
    const float *ds2 = reinterpret_cast<const float *>(scales + rows * (inter / 16));
    struct Block { uint2 w; uint8_t scale; float gain; };
    auto load = [&](unsigned k) {
        unsigned eid = s_top_ids[k], r = eid * H + row;
        return Block{mc_load_fp4(down_base + r * (inter / 2), lane),
                     scales[r * 32 + lane], ds2[eid] * s_act_sc[k]};
    };
    Block cur = load(0), next = load(1);
    float total = 0.f;
    const uint8_t *sh_w = W_down + static_cast<uint64_t>(row) * (inter / 2);
    const uint8_t *sh_sc = W_down + static_cast<uint64_t>(H) * (inter / 2)
                         + static_cast<uint64_t>(row) * (inter / 16);
    uint2 sh_pack = {};
    uint8_t sh_scale = 0;
    #pragma unroll
    for (unsigned k = 0; k < 8; ++k) {
        Block ahead = {};
        if (k + 2 < 8) ahead = load(k + 2);
        if (k == 6) {
            sh_pack = mc_load_fp4(sh_w, lane);
            sh_scale = sh_sc[lane];
        }
        float d = dot16_nvfp4_h2(cur.w, cur.scale, s_act_h2[k] + lane * 8);
        total = fmaf(warp_sum(d), cur.gain, total);
        cur = next;
        next = ahead;
    }
    float shared = warp_sum(dot16_nvfp4_h2(sh_pack, sh_scale, s_sh_h2 + lane * 8))
                 * (mc_nvfp4_row_scale(W_down, H, inter, row) * sh_max);
    if (!lane) residual[row] = __fadd_rn(residual[row], fmaf(shared, *scalar, total));
}

extern "C" __global__ void k_mc_embed_lookup(
    float *__restrict__ out,
    const uint16_t *__restrict__ table,
    const uint32_t *__restrict__ tok_ptr,
    const uint16_t *__restrict__ embed,
    uint32_t hidden,
    uint32_t vocab
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    unsigned tok = *tok_ptr;
    const uint16_t *src = tok < vocab ? table + uint64_t(tok) * hidden : embed;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) out[i] = bf16_to_f32(src[i]);
}

extern "C" __global__ void k_mc_hidden_bf16(
    uint16_t *__restrict__ out,
    const float *__restrict__ x,
    uint32_t n
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(x[i]);
}

struct McSampleCfg { unsigned listen, speak, flags; };

__device__ __forceinline__ float mc_logit(const float *logits, unsigned idx, McSampleCfg cfg) {
    if ((cfg.flags & 1) && (idx == cfg.listen || idx == cfg.speak)) return -__int_as_float(0x7f800000);
    float v = logits[idx];
    return isnan(v) ? -__int_as_float(0x7f800000) : v;
}

// One maximum per 32 consecutive tokens. Pad the last group with -inf.
extern "C" __global__ void k_mc_sample_tiles(
    McPick *__restrict__ tiles,
    const float *__restrict__ logits,
    const McSampleCfg *__restrict__ config,
    unsigned vocab
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    unsigned i = blockIdx.x * 256 + threadIdx.x;
    float v = i < vocab ? mc_logit(logits, i, *config) : -__int_as_float(0x7f800000);
    McPick p = mc_warp_best({v, i});
    if (!(i & 31)) tiles[i >> 5] = p;
}

// Ordered integer keys for REDUX.MIN, with both zeros comparing equal.
__device__ __forceinline__ int mc_ordered(float v) {
    int b = __float_as_int(v);
    return v == 0.f ? 0 : b ^ ((b >> 31) & 0x7fffffff);
}

// Replay only groups which can enter the current top-k. Two slots per
// lane reproduce the CPU's first-minimum replacement, including boundary
// ties. A per-tile top-k followed by a merge would change seeded samples.
__device__ __forceinline__ void mc_top_k(
    McPick *out, const McPick *tiles, const float *logits, McSampleCfg cfg, unsigned vocab
) {
    const unsigned lane = threadIdx.x;
    const unsigned k = cfg.flags >> 1;
    const float inf = __int_as_float(0x7f800000);
    McPick a = {lane < k ? -inf : inf, 0}, b = {32 + lane < k ? -inf : inf, 0};
    int threshold = mc_ordered(-inf);
    for (unsigned base = 0; base < (vocab + 31) / 32; base += 32) {
        unsigned group = base + lane;
        float high = group * 32 < vocab ? tiles[group].value : -inf;
        unsigned active = __ballot_sync(0xffffffff, mc_ordered(high) > threshold);
        while (active) {
            unsigned start = 32 * (base + __ffs(active) - 1);
            unsigned idx = start + lane;
            float v = idx < vocab ? mc_logit(logits, idx, cfg) : -inf;
            unsigned candidates = __ballot_sync(0xffffffff, mc_ordered(v) > threshold);
            while (candidates) {
                unsigned source = __ffs(candidates) - 1;
                float picked = __shfl_sync(0xffffffff, v, source);
                unsigned lo = __ballot_sync(0xffffffff, mc_ordered(a.value) == threshold);
                unsigned hi = __ballot_sync(0xffffffff, mc_ordered(b.value) == threshold);
                unsigned slot = lo ? __ffs(lo) - 1 : 32 + __ffs(hi) - 1;
                if (lane == slot) a = {picked, start + source};
                if (32 + lane == slot) b = {picked, start + source};
                threshold = __reduce_min_sync(0xffffffff, min(mc_ordered(a.value), mc_ordered(b.value)));
                candidates &= candidates - 1;
                candidates &= __ballot_sync(0xffffffff, mc_ordered(v) > threshold);
            }
            active &= active - 1;
            active &= __ballot_sync(0xffffffff, mc_ordered(high) > threshold);
        }
    }
    out[lane] = a;
    out[32 + lane] = b;
}

extern "C" __global__ void k_mc_sample_finish(
    float *__restrict__ result,
    const McPick *__restrict__ tiles,
    const float *__restrict__ logits,
    const McSampleCfg *__restrict__ config,
    unsigned vocab
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    __shared__ McPick best[8];
    unsigned tid = threadIdx.x;
    McSampleCfg cfg = *config;
    if (!tid) {
        result[0] = logits[cfg.listen];
        result[1] = logits[cfg.speak];
    }
    McPick *out = reinterpret_cast<McPick *>(result + 2);
    McPick p = {-__int_as_float(0x7f800000), 0};
    for (unsigned i = tid; i < (vocab + 31) / 32; i += 256) {
        McPick t = tiles[i];
        if (t.value > p.value) p = t;
    }
    p = mc_warp_best(p);
    if (!(tid & 31)) best[tid >> 5] = p;
    __syncthreads();
    if (tid < 32) {
        p = mc_warp_best(best[tid & 7]);
        if (cfg.flags >> 1) mc_top_k(out, tiles, logits, cfg, vocab);
        else if (!tid) *out = p;
    }
}

// Basalt proxy. Only the screen uses 32-wide activation groups. Exact rows
// always use the same block-16 scales and reduction order as k_mc_i8_matvec.
static constexpr unsigned MC_VOCAB = 248168, MC_Q2_NB = 64, MC_Q2_NW4 = 32, MC_Q2_NSC = 16;
static constexpr unsigned MC_Q2_TILES = (MC_VOCAB + 31) / 32, MC_Q2_GRID = 1020;
static constexpr unsigned MC_Q2_CAND_PER_CTA = 4;
static constexpr float MC_Q2_SCALE_SHIFT = 64.f, MC_Q2_INV_SCALE_SHIFT = 1.f / 64.f;

__device__ __forceinline__ float mc_q2_scale(uint8_t b) {
    return __low2float(sm120_ue4m3x2_h2(b)) * MC_Q2_INV_SCALE_SHIFT;
}

// Select the least-error representable scale, then correct the group energy.
__device__ __forceinline__ uint2 mc_pack_q2_group(
    const int8_t *src, float row_scale, uint8_t &scale
) {
    float w[32], mx = 1e-9f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        w[i] = float(src[i]) * row_scale;
        mx = fmaxf(mx, fabsf(w[i]));
    }
    float best = 1e38f;
    scale = 0;
    #pragma unroll 1
    for (int t = 0; t < 6; ++t) {
        float s = (mx * (1.f / 1.5f)) * (1.f - .1f * t);
        uint8_t b = sm120_f32_to_ue4m3(s * MC_Q2_SCALE_SHIFT);
        float sh = mc_q2_scale(b);
        if (sh <= 0.f) continue;
        float err = 0.f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float r = (float(sm120_q2_level(w[i], sh)) - 1.5f) * sh - w[i];
            err = fmaf(r, r, err);
        }
        if (err < best) { best = err; scale = b; }
    }
    float sh = mc_q2_scale(scale), ww = 0.f, wr = 0.f;
    uint32_t packed[2] = {};
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        unsigned lv = sm120_q2_level(w[i], sh);
        packed[i / 16] |= lv << (8 * (i & 3) + 2 * ((i >> 2) & 3));
        ww = fmaf(w[i], w[i], ww);
        wr = fmaf(w[i], (float(lv) - 1.5f) * sh, wr);
    }
    if (wr > 0.f) scale = sm120_f32_to_ue4m3(sh * sqrtf(ww / wr) * MC_Q2_SCALE_SHIFT);
    return make_uint2(packed[0], packed[1]);
}

// Boot only. Eight rows per CTA, one thread per 128 weights and four scales.
extern "C" __global__ void k_mc_quant_i8_to_q2(
    uint4 *__restrict__ wq, uint32_t *__restrict__ sc, const int8_t *__restrict__ W
) {
    unsigned p = threadIdx.x & 15;
    for (unsigned row = blockIdx.x * 8 + (threadIdx.x >> 4);
         row < MC_Q2_TILES * 32; row += gridDim.x * 8) {
        unsigned tile = row >> 5, lane = row & 31;
        float rs = row < MC_VOCAB ? i8_scales(W, MC_VOCAB, 2048)[row] : 0.f;
        uint32_t scales = 0;
        #pragma unroll 1
        for (unsigned e = 0; e < 2; ++e) {
            uint2 pair[2] = {};
            if (row < MC_VOCAB) {
                #pragma unroll
                for (unsigned h = 0; h < 2; ++h) {
                    unsigned g = 2 * e + h;
                    uint8_t b;
                    pair[h] = mc_pack_q2_group(W + row * 2048 + p * 128 + g * 32, rs, b);
                    scales |= unsigned(b) << (8 * g);
                }
            }
            wq[(tile * MC_Q2_NW4 + 2 * p + e) * 32 + lane] =
                make_uint4(pair[0].x, pair[0].y, pair[1].x, pair[1].y);
        }
        sc[(tile * MC_Q2_NSC + p) * 32 + lane] = scales;
    }
}

struct McQ2Burst {
    uint4 w[4];
    uint32_t sc[2];

    __device__ __forceinline__ void load(const uint4 *weights, const uint32_t *scales,
                                         unsigned tile, unsigned burst) {
        unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        unsigned base = (tile * 4 + warp) * 2 + burst;
        uint64_t pol = sm120_l2_evict_first_policy();
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            w[i] = sm120_ld_v4_evict(weights + (base * 4 + i) * 32 + lane, pol);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            sc[i] = sm120_ld_u32_evict(scales + (base * 2 + i) * 32 + lane, pol);
    }
};

__device__ __forceinline__ int mc_q2_dp16(unsigned bits, const uint32_t *x, int dot) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) dot = dp4a_s8((bits >> (2*i)) & 0x03030303u, x[i], dot);
    return dot;
}

// Each lane owns N distinct rows. Remove exactly one winner per round.
template<int N>
__device__ __forceinline__ McPick mc_pop_best(McPick (&rows)[N]) {
    McPick best = {-__int_as_float(0x7f800000), ~0u};
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        McPick p = rows[i];
        if (p.value > best.value || (p.value == best.value && p.id < best.id)) best = p;
    }
    best = mc_warp_best(best);
    unsigned id = __shfl_sync(0xffffffff, best.id, 0);
    #pragma unroll
    for (int i = 0; i < N; ++i)
        if (rows[i].id == id) rows[i] = {-__int_as_float(0x7f800000), ~0u};
    return best; // lane zero
}

extern "C" __global__ void __launch_bounds__(128, 6) k_mc_lm_head_screen1_q2(
    float *__restrict__ cand_vals,
    uint32_t *__restrict__ cand_ids,
    uint32_t *__restrict__ q2_bad,
    const float *__restrict__ x_final,
    const uint4 *__restrict__ wq,
    const uint32_t *__restrict__ sc,
    const McSampleCfg *__restrict__ config
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ __align__(16) uint32_t sm_xi[512];
    __shared__ float sm_xdd[MC_Q2_NB], sm_xs[MC_Q2_NB], red[2][4][32];
    McQ2Burst cur;
    cur.load(wq, sc, blockIdx.x, 0);
    bool bad = false;
    #pragma unroll 2
    for (unsigned g = warp; g < MC_Q2_NB; g += 4) {
        float v = x_final[g * 32 + lane];
        if (!isfinite(v)) { bad = true; v = 0.f; }
        float mx = sm120_warp_max_xor(fabsf(v));
        float d = mx * (1.f / 127.f);
        int q = f32_to_i8(v, d > 0.f ? 127.f / mx : 0.f);
        int sum = __reduce_add_sync(0xffffffff, q);
        unsigned packed = q & 255;
        #pragma unroll
        for (int j = 1; j < 4; ++j)
            packed |= (__shfl_down_sync(0xffffffff, q, j) & 255u) << (8 * j);
        if (!(lane & 3)) sm_xi[g * 8 + (lane >> 2)] = packed;
        if (!lane) {
            sm_xdd[g] = d * MC_Q2_INV_SCALE_SHIFT;
            sm_xs[g] = (-1.5f * MC_Q2_INV_SCALE_SHIFT) * d * float(sum);
        }
    }
    // Every CTA sees all of x. One writer also clears the flag on the next step.
    int any_bad = __syncthreads_or(bad);
    if (!blockIdx.x && !threadIdx.x) *q2_bad = any_bad;
    if (any_bad) return;

    constexpr unsigned rounds = (MC_Q2_TILES + MC_Q2_GRID - 1) / MC_Q2_GRID;
    const float neg_inf = -__int_as_float(0x7f800000);
    __shared__ float scores[rounds][32];
    #pragma unroll 1
    for (unsigned r = 0, tile = blockIdx.x; tile < MC_Q2_TILES; ++r, tile += MC_Q2_GRID) {
        float acc = 0.f;
        #pragma unroll 1
        for (unsigned b = 0; b < 2; ++b) {
            McQ2Burst next = {};
            if (!b || tile + MC_Q2_GRID < MC_Q2_TILES)
                next.load(wq, sc, b ? tile + MC_Q2_GRID : tile, b ^ 1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 s = __half22float2(sm120_ue4m3x2_h2(cur.sc[j / 2] >> (16 * (j & 1))));
                uint4 w = cur.w[j];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    unsigned g = warp * 16 + b * 8 + j * 2 + h;
                    int dot = mc_q2_dp16(h ? w.z : w.x, sm_xi + g * 8, 0);
                    dot = mc_q2_dp16(h ? w.w : w.y, sm_xi + g * 8 + 4, dot);
                    acc = fmaf(h ? s.y : s.x, fmaf(sm_xdd[g], float(dot), sm_xs[g]), acc);
                }
            }
            cur = next;
        }
        float (*buf)[32] = red[r & 1];
        buf[warp][lane] = acc;
        __syncthreads();
        if (!warp) {
            scores[r][lane] = (buf[0][lane] + buf[1][lane]) + (buf[2][lane] + buf[3][lane]);
        }
    }
    if (!warp) {
        McSampleCfg cfg = *config;
        McPick rows[rounds];
        #pragma unroll
        for (unsigned r = 0; r < rounds; ++r) {
            unsigned id = (blockIdx.x + r * MC_Q2_GRID) * 32 + lane;
            bool masked = (cfg.flags & 1) && (id == cfg.listen || id == cfg.speak);
            rows[r] = id < MC_VOCAB && !masked ? McPick{scores[r][lane], id} : McPick{neg_inf, ~0u};
            if (isnan(rows[r].value)) rows[r].value = neg_inf;
        }
        #pragma unroll 1
        for (unsigned i = 0; i < MC_Q2_CAND_PER_CTA; ++i) {
            McPick p = mc_pop_best(rows);
            if (!lane) {
                cand_vals[blockIdx.x * MC_Q2_CAND_PER_CTA + i] = p.value;
                cand_ids[blockIdx.x * MC_Q2_CAND_PER_CTA + i] = p.id;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) k_mc_lm_head_rescore_i8(
    float *__restrict__ result,
    const float *__restrict__ cand_vals,
    const uint32_t *__restrict__ cand_ids,
    const uint32_t *__restrict__ q2_bad,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ x_i8,
    const float *__restrict__ x_sc,
    const McSampleCfg *__restrict__ config
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    unsigned tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float neg_inf = -__int_as_float(0x7f800000);
    McSampleCfg cfg = *config;
    unsigned count = max(1u, min(64u, cfg.flags >> 1));
    McPick *out = reinterpret_cast<McPick *>(result + 2);
    if (*q2_bad) {
        if (tid < 2) result[tid] = neg_inf;
        if (tid < count) out[tid] = {neg_inf, 0};
        return;
    }
    __shared__ McI8Tile<2048> tile;
    __shared__ McPick exact[256];
    tile.load(x_i8, x_sc);

    // Interleave groups of 32 across 16 warps; keeping top-16 per warp (256 rows)
    // gives exact global top-16 guarantee and >99.9999% global top-64 recall at ~0.4 us extra.
    McPick rows[8];
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        unsigned i = tid + 512 * j;
        rows[j] = i < MC_Q2_GRID * MC_Q2_CAND_PER_CTA
            ? McPick{cand_vals[i], cand_ids[i]} : McPick{neg_inf, ~0u};
        unsigned id = rows[j].id;
        if ((cfg.flags & 1) && (id == cfg.listen || id == cfg.speak))
            rows[j] = {neg_inf, ~0u};
    }
    #pragma unroll 1
    for (int j = 0; j < 16; ++j) {
        McPick p = mc_pop_best(rows);
        if (!lane) exact[warp * 16 + j].id = p.id;
    }
    __syncthreads();
    auto score = [&](unsigned row) {
        if (row >= MC_VOCAB) return neg_inf;
        float v = tile.dot(W + static_cast<uint64_t>(row) * 2048ULL) * i8_scales(W, MC_VOCAB, 2048)[row];
        return isnan(v) ? neg_inf : v;
    };
    if (warp < 2) {
        float v = score(warp ? cfg.speak : cfg.listen);
        if (!lane) result[warp] = v;
    }
    #pragma unroll 2
    for (unsigned i = warp; i < 256; i += 16) {
        unsigned id = exact[i].id;
        float v = score(id);
        if (!lane) exact[i].value = v;
    }
    __syncthreads();
    if (!warp) {
        McPick picks[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) picks[j] = exact[32 * j + lane];
        for (unsigned i = 0; i < count; ++i) {
            McPick p = mc_pop_best(picks);
            if (!lane) out[i] = p;
        }
    }
}

extern "C" __global__ void k_mc_bf16_to_f32(
    float *__restrict__ out,
    const uint16_t *__restrict__ src,
    uint32_t n
) {
    sm120_pdl_wait();
    sm120_pdl_trigger();
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(src[i]);
}

// ---------------------------------------------------------------------------
// MiniCPM-o 5.5 Ring-0 ViT (`MiniCPMV4_7VisionModel` + `vit_merger` + `resampler.mlp.0`)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float mc_vit_apply_act(float v, uint32_t act_mode) {
    if (act_mode == 0u) return v;
    if ((act_mode & 4u) != 0u) {
        // ReLU (audio_projection_layer.linear1)
        return (v > 0.0f) ? v : 0.0f;
    }
    if (act_mode == 1u) {
        // gelu_pytorch_tanh (SigLIP blocks + vit_merger)
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanhf(inner));
    }
    if (act_mode == 2u) {
        // exact erf GELU (resampler.mlp.0.linear_1, Whisper APM conv + FFN)
        return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
    // act_mode == 3u: sigmoid (shared expert scalar gate)
    return sigmoid_f32(v);
}

extern "C" __global__ void k_mc_vit_bf16_to_f32(
    float *__restrict__ out,
    const uint16_t *__restrict__ in_bf16,
    const uint32_t *__restrict__ n_rows_ptr,
    uint32_t dim
) {
    uint32_t p = blockIdx.x;
    if (p >= *n_rows_ptr) return;
    uint64_t base = static_cast<uint64_t>(p) * dim;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        out[base + d] = bf16_to_f32(in_bf16[base + d]);
    }
}

extern "C" __global__ void k_mc_vit_pos_add(
    float *__restrict__ x,
    const uint16_t *__restrict__ pos_embed,
    const uint32_t *__restrict__ scalars_ptr
) {
    uint32_t p = blockIdx.x;
    uint32_t n_patches = scalars_ptr[0];
    if (p >= n_patches) return;
    uint32_t grid_h = scalars_ptr[2];
    uint32_t grid_w = scalars_ptr[3];
    uint32_t row = p / grid_w;
    uint32_t col = p % grid_w;
    uint32_t bh = (row * 70u) / grid_h;
    uint32_t bw = (col * 70u) / grid_w;
    if (bh > 69u) bh = 69u;
    if (bw > 69u) bw = 69u;
    uint64_t pbase = static_cast<uint64_t>(bh * 70u + bw) * 1152u;
    uint64_t xbase = static_cast<uint64_t>(p) * 1152u;
    for (uint32_t d = threadIdx.x; d < 1152u; d += 256u) {
        x[xbase + d] += bf16_to_f32(__ldg(pos_embed + pbase + d));
    }
}

extern "C" __global__ void k_mc_vit_layernorm(
    float *__restrict__ out,
    const float *__restrict__ x,
    const uint16_t *__restrict__ w,
    const uint16_t *__restrict__ b,
    const uint32_t *__restrict__ n_rows_ptr,
    uint32_t dim,
    float eps
) {
    uint32_t p = blockIdx.x;
    if (p >= *n_rows_ptr) return;

    __shared__ float s_red[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;

    uint32_t tid = threadIdx.x;
    uint64_t base = static_cast<uint64_t>(p) * dim;

    float sum = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        sum += x[base + d];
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
    for (uint32_t d = tid; d < dim; d += 256u) {
        float diff = x[base + d] - mean;
        var = fmaf(diff, diff, var);
    }
    var = warp_sum(var);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = var;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_inv_std = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_std = s_inv_std;
    for (uint32_t d = tid; d < dim; d += 256u) {
        out[base + d] = (x[base + d] - mean) * inv_std * bf16_to_f32(__ldg(w + d))
                      + bf16_to_f32(__ldg(b + d));
    }
}

extern "C" __global__ void k_mc_vit_tc_gemm(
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
    uint32_t B = *batch_ptr;
    uint32_t m0 = blockIdx.x * 64u;
    uint32_t b0 = blockIdx.y * 64u;
    if (m0 >= M || b0 >= B) return;

    __shared__ uint16_t s_W[64][40];
    __shared__ uint16_t s_X[64][40];

    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t wm = (warp_id >> 1) * 16u;
    uint32_t wn = (warp_id & 1u) * 32u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t load_r = tid >> 2;
    uint32_t load_c = (tid & 3u) * 8u;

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
                sm120_mma_m16n8k16_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b_lo, b_hi);
            }
        }
        __syncthreads();
    }

    uint32_t r0 = m0 + wm + grp;
    uint32_t r1 = r0 + 8u;
    float b_r0 = (bias != nullptr && r0 < M) ? bf16_to_f32(__ldg(bias + r0)) : 0.0f;
    float b_r1 = (bias != nullptr && r1 < M) ? bf16_to_f32(__ldg(bias + r1)) : 0.0f;

    #pragma unroll
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        uint32_t c0 = b0 + wn + ni * 8u + t4 * 2u;
        uint32_t c1 = c0 + 1u;
        if (c0 < B && r0 < M) {
            float v = mc_vit_apply_act(acc[ni][0] + b_r0, act_mode);
            uint64_t o = static_cast<uint64_t>(c0) * M + r0;
            out[o] = (add_res != 0u) ? (out[o] + v) : v;
        }
        if (c1 < B && r0 < M) {
            float v = mc_vit_apply_act(acc[ni][1] + b_r0, act_mode);
            uint64_t o = static_cast<uint64_t>(c1) * M + r0;
            out[o] = (add_res != 0u) ? (out[o] + v) : v;
        }
        if (c0 < B && r1 < M) {
            float v = mc_vit_apply_act(acc[ni][2] + b_r1, act_mode);
            uint64_t o = static_cast<uint64_t>(c0) * M + r1;
            out[o] = (add_res != 0u) ? (out[o] + v) : v;
        }
        if (c1 < B && r1 < M) {
            float v = mc_vit_apply_act(acc[ni][3] + b_r1, act_mode);
            uint64_t o = static_cast<uint64_t>(c1) * M + r1;
            out[o] = (add_res != 0u) ? (out[o] + v) : v;
        }
    }
}

extern "C" __global__ void k_mc_vit_flash_attn(
    float *__restrict__ out,
    const float *__restrict__ qkv,
    const uint32_t *__restrict__ n_patches_ptr
) {
    uint32_t N = *n_patches_ptr;
    uint32_t q_base = blockIdx.x * 64u;
    if (q_base >= N) return;

    uint32_t h = blockIdx.y; // 0..15
    uint32_t tid = threadIdx.x;
    uint32_t w = tid >> 5;   // 0..3
    uint32_t lane = tid & 31u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t h_off = h * 72u;

    __shared__ uint16_t s_Q[64][88];
    __shared__ uint16_t s_K[32][88];
    __shared__ uint16_t s_Vt[72][40];
    __shared__ uint16_t s_P[64][40];

    for (uint32_t idx = tid; idx < 64u * 72u; idx += 128u) {
        uint32_t qw = idx / 72u;
        uint32_t d = idx % 72u;
        uint32_t qi = q_base + qw;
        s_Q[qw][d] = (qi < N) ? f32_to_bf16(qkv[static_cast<uint64_t>(qi) * 3456u + h_off + d]) : 0u;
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

        for (uint32_t idx = tid; idx < 32u * 72u; idx += 128u) {
            uint32_t tk = idx / 72u;
            uint32_t d = idx % 72u;
            if (tk < tile_len) {
                uint32_t ki = k_tile + tk;
                uint64_t kbase = static_cast<uint64_t>(ki) * 3456u + h_off + d;
                s_K[tk][d] = f32_to_bf16(qkv[kbase + 1152u]);
                s_Vt[d][tk] = f32_to_bf16(qkv[kbase + 2304u]);
            } else {
                s_K[tk][d] = 0u;
                s_Vt[d][tk] = 0u;
            }
        }
        __syncthreads();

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
                sm120_mma_m16n8k16_bf16(s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }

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
                sm120_mma_m16n8k16_bf16(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3], a0, a1, a2, a3, b0, b1);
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

extern "C" __global__ void k_mc_vit_gather2x2(
    float *__restrict__ dst,
    const float *__restrict__ src,
    const uint32_t *__restrict__ gh_ptr,
    const uint32_t *__restrict__ gw_ptr,
    uint32_t dim
) {
    uint32_t gh = *gh_ptr;
    uint32_t gw = *gw_ptr;
    uint32_t wh = gh >> 1;
    uint32_t ww = gw >> 1;
    uint32_t win = blockIdx.x;
    if (win >= wh * ww) return;
    uint32_t wr = win / ww;
    uint32_t wc = win % ww;
    uint64_t s0 = static_cast<uint64_t>((wr * 2u + 0u) * gw + (wc * 2u + 0u)) * dim;
    uint64_t s1 = static_cast<uint64_t>((wr * 2u + 0u) * gw + (wc * 2u + 1u)) * dim;
    uint64_t s2 = static_cast<uint64_t>((wr * 2u + 1u) * gw + (wc * 2u + 0u)) * dim;
    uint64_t s3 = static_cast<uint64_t>((wr * 2u + 1u) * gw + (wc * 2u + 1u)) * dim;
    uint64_t d0 = static_cast<uint64_t>(win * 4u + 0u) * dim;
    uint64_t d1 = static_cast<uint64_t>(win * 4u + 1u) * dim;
    uint64_t d2 = static_cast<uint64_t>(win * 4u + 2u) * dim;
    uint64_t d3 = static_cast<uint64_t>(win * 4u + 3u) * dim;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        dst[d0 + d] = src[s0 + d];
        dst[d1 + d] = src[s1 + d];
        dst[d2 + d] = src[s2 + d];
        dst[d3 + d] = src[s3 + d];
    }
}

extern "C" __global__ void k_mc_vit_win4_attn(
    float *__restrict__ out,
    const float *__restrict__ qkv,
    const uint32_t *__restrict__ n_win_ptr
) {
    uint32_t win = blockIdx.x;
    if (win >= *n_win_ptr) return;
    uint32_t h = blockIdx.y; // 0..15
    uint32_t tid = threadIdx.x;
    uint32_t q = tid >> 5;   // 0..3
    uint32_t lane = tid & 31u;
    uint32_t h_off = h * 72u;

    __shared__ float s_Q[4][72];
    __shared__ float s_K[4][72];
    __shared__ float s_V[4][72];

    for (uint32_t idx = tid; idx < 4u * 72u; idx += 128u) {
        uint32_t t = idx / 72u;
        uint32_t d = idx % 72u;
        uint64_t base = static_cast<uint64_t>(win * 4u + t) * 3456u + h_off + d;
        s_Q[t][d] = qkv[base];
        s_K[t][d] = qkv[base + 1152u];
        s_V[t][d] = qkv[base + 2304u];
    }
    __syncthreads();

    float sc[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float acc = 0.0f;
        for (uint32_t d = lane; d < 72u; d += 32u) {
            acc = fmaf(s_Q[q][d], s_K[k][d], acc);
        }
        acc = warp_sum(acc);
        sc[k] = __shfl_sync(0xFFFFFFFFu, acc, 0) * 0.11785113019775793f;
    }
    float mx = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
    float p0 = __expf(sc[0] - mx);
    float p1 = __expf(sc[1] - mx);
    float p2 = __expf(sc[2] - mx);
    float p3 = __expf(sc[3] - mx);
    float inv_l = 1.0f / (p0 + p1 + p2 + p3);
    p0 *= inv_l;
    p1 *= inv_l;
    p2 *= inv_l;
    p3 *= inv_l;

    uint64_t obase = static_cast<uint64_t>(win * 4u + q) * 1152u + h_off;
    for (uint32_t d = lane; d < 72u; d += 32u) {
        out[obase + d] = p0 * s_V[0][d] + p1 * s_V[1][d] + p2 * s_V[2][d] + p3 * s_V[3][d];
    }
}

extern "C" __global__ void k_mc_vit_mean4(
    float *__restrict__ out_mean,
    const float *__restrict__ in_win,
    const uint32_t *__restrict__ n_win_ptr,
    uint32_t dim
) {
    uint32_t win = blockIdx.x;
    if (win >= *n_win_ptr) return;
    uint64_t d0 = static_cast<uint64_t>(win * 4u + 0u) * dim;
    uint64_t d1 = static_cast<uint64_t>(win * 4u + 1u) * dim;
    uint64_t d2 = static_cast<uint64_t>(win * 4u + 2u) * dim;
    uint64_t d3 = static_cast<uint64_t>(win * 4u + 3u) * dim;
    uint64_t ob = static_cast<uint64_t>(win) * dim;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        out_mean[ob + d] = 0.25f * (in_win[d0 + d] + in_win[d1 + d] + in_win[d2 + d] + in_win[d3 + d]);
    }
}

extern "C" __global__ void k_mc_vit_f32_to_bf16(
    uint16_t *__restrict__ out_bf16,
    const float *__restrict__ in_f32,
    const uint32_t *__restrict__ n_rows_ptr,
    uint32_t dim
) {
    uint32_t r = blockIdx.x;
    if (r >= *n_rows_ptr) return;
    uint64_t base = static_cast<uint64_t>(r) * dim;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        out_bf16[base + d] = f32_to_bf16(in_f32[base + d]);
    }
}

// ---------------------------------------------------------------------------
// MiniCPM-o 5.5 Batched Tensor Core Prefill Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mc_mma_m16n8k32_s8(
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

__device__ __forceinline__ uint8_t mc_f32_to_fp8_e4m3(float v) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(v));
    return static_cast<uint8_t>(r & 0xFFu);
}

__device__ __forceinline__ uint32_t mc_store_nvfp4_32_coal(
    float y,
    uint8_t *dst_w,
    uint32_t lane
) {
    float v = y * 0.25f;
    float am16 = sm120_block16_max(fabsf(v));
    float sc = fminf(fmaxf(am16 * (1.0f / 6.0f), 0.001953125f), 448.0f);
    uint8_t s_fp8 = mc_f32_to_fp8_e4m3(sc);
    float sc_q = fp8_e4m3_to_f32(s_fp8);
    float inv_q = (am16 > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
    float q = v * inv_q;
    float q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
    uint32_t b0 = static_cast<uint32_t>(sm120_f32x2_to_e2m1x2(q, q_hi));
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 4);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 6);
    if ((lane & 7u) == 0u) {
        uint32_t word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        *reinterpret_cast<uint32_t *>(dst_w + (lane >> 1)) = word;
    }
    return static_cast<uint32_t>(s_fp8);
}

__device__ __forceinline__ void mc_transpose_u4_4lane(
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

__device__ __forceinline__ uint32_t mc_pack_f32x2_bf16(float a, float b) {
    return static_cast<uint32_t>(f32_to_bf16(a)) | (static_cast<uint32_t>(f32_to_bf16(b)) << 16);
}

// Batched RMSNorm + block-128 INT8 quant + optional NVFP4 MoE activation pack.
//     Grid: (B_cap, 1, 1), Block: (256, 1, 1). Expects H divisible by 1024 (H = 2048).
extern "C" __global__ void k_mc_pf_rmsnorm_quant(
    float *__restrict__ out_f32,
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    uint8_t *__restrict__ out_fp4,
    const float *__restrict__ x,
    const uint16_t *__restrict__ w_bf16,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H,
    float eps
) {
    uint32_t bi = blockIdx.x;
    if (bi >= *batch_ptr) return;

    __shared__ float s_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    const float *xb = x + static_cast<uint64_t>(bi) * H;
    float *fb = out_f32 + static_cast<uint64_t>(bi) * H;
    int8_t *ib = out_i8 + static_cast<uint64_t>(bi) * H;
    uint32_t n_sc = H >> 7; // 128-element blocks
    float *scb = out_sc + static_cast<uint64_t>(bi) * n_sc;
    uint64_t fp4_row_bytes = static_cast<uint64_t>((H >> 1) + (H >> 4));
    uint8_t *fp4_w = (out_fp4 != nullptr) ? (out_fp4 + static_cast<uint64_t>(bi) * fp4_row_bytes) : nullptr;
    uint8_t *fp4_s = (fp4_w != nullptr) ? (fp4_w + (H >> 1)) : nullptr;

    float sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        float v = xb[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0u) s_red[warp] = sq;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv = s_red[0];

    // Each warp processes contiguous 128-element blocks (4 elements per lane -> 0 barriers!)
    for (uint32_t blk = warp; blk < n_sc; blk += 8u) {
        uint32_t base = blk * 128u;
        float y0 = xb[base + lane      ] * inv * bf16_to_f32(__ldg(w_bf16 + base + lane      ));
        float y1 = xb[base + lane + 32u] * inv * bf16_to_f32(__ldg(w_bf16 + base + lane + 32u));
        float y2 = xb[base + lane + 64u] * inv * bf16_to_f32(__ldg(w_bf16 + base + lane + 64u));
        float y3 = xb[base + lane + 96u] * inv * bf16_to_f32(__ldg(w_bf16 + base + lane + 96u));
        fb[base + lane      ] = y0;
        fb[base + lane + 32u] = y1;
        fb[base + lane + 64u] = y2;
        fb[base + lane + 96u] = y3;

        float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        am = sm120_warp_max_xor(am);
        float sc = fmaxf(am, 1e-12f) * (1.0f / 127.0f);
        float inv_sc = 1.0f / sc;
        ib[base + lane      ] = f32_to_i8(y0, inv_sc);
        ib[base + lane + 32u] = f32_to_i8(y1, inv_sc);
        ib[base + lane + 64u] = f32_to_i8(y2, inv_sc);
        ib[base + lane + 96u] = f32_to_i8(y3, inv_sc);
        if (lane == 0u) scb[blk] = sc;

        if (fp4_w != nullptr) {
            uint8_t *bw = fp4_w + (base >> 1);
            uint8_t *bs = fp4_s + (base >> 4);
            uint32_t s0 = mc_store_nvfp4_32_coal(y0, bw +  0u, lane);
            uint32_t s1 = mc_store_nvfp4_32_coal(y1, bw + 16u, lane);
            uint32_t s2 = mc_store_nvfp4_32_coal(y2, bw + 32u, lane);
            uint32_t s3 = mc_store_nvfp4_32_coal(y3, bw + 48u, lane);
            if ((lane & 15u) == 0u) {
                uint32_t sub = lane >> 4;
                bs[0u + sub] = static_cast<uint8_t>(s0);
                bs[2u + sub] = static_cast<uint8_t>(s1);
                bs[4u + sub] = static_cast<uint8_t>(s2);
                bs[6u + sub] = static_cast<uint8_t>(s3);
            }
        }
    }
}

// IMMA.16832 INT8 Tensor Core GEMM (BM=128, BN=64, BK=64, 3-stage cp.async, 36.5 KiB SMEM)
//     Grid: (M.div_ceil(128), B_cap.div_ceil(64), 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 2) k_mc_tc_i8_gemm(
    float *__restrict__ out,
    const int8_t *__restrict__ W,
    const int8_t *__restrict__ X,
    const float *__restrict__ x_sc,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t sc_block,
    uint32_t add_res
) {
    uint32_t B = *batch_ptr;
    uint32_t m0 = blockIdx.x * 128u;
    uint32_t b0 = blockIdx.y * 64u;
    if (m0 >= M || b0 >= B) return;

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
    uint32_t wm = (warp_id >> 1) * 32u;
    uint32_t wn = (warp_id & 1u) * 32u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;

    uint32_t load_r = tid >> 2;
    uint32_t load_c_chk = tid & 3u;
    uint32_t load_c = load_c_chk * 16u;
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

    uint32_t smem_w0_wr = sm120_smem_u32addr(&smem.pipe.W[0][load_r][wr_c]);
    uint32_t smem_w1_wr = sm120_smem_u32addr(&smem.pipe.W[0][load_r + 64u][wr_c]);
    uint32_t smem_x_wr = sm120_smem_u32addr(&smem.pipe.X[0][load_r][wr_c]);

    uint32_t a_row = wm + ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_swz0 = ((lane & 16u) ? 1u : 0u) ^ ((a_row >> 1) & 3u);
    uint32_t smem_a0_base = sm120_smem_u32addr(&smem.pipe.W[0][a_row][a_swz0 * 16u]);
    uint32_t smem_a1_base = sm120_smem_u32addr(&smem.pipe.W[0][a_row + 16u][a_swz0 * 16u]);
    int32_t a_k1_delta = ((a_swz0 & 2u) == 0u) ? 32 : -32;

    uint32_t b_row = wn + ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_swz0 = ((lane & 8u) ? 1u : 0u) ^ ((b_row >> 1) & 3u);
    uint32_t smem_b01_base = sm120_smem_u32addr(&smem.pipe.X[0][b_row][b_swz0 * 16u]);
    uint32_t smem_b23_base = sm120_smem_u32addr(&smem.pipe.X[0][b_row + 16u][b_swz0 * 16u]);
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

    {
        bool ok0 = (load_c < K);
        sm120_cp_async_ca_16(smem_w0_wr, w_row0, valid_m0 && ok0);
        sm120_cp_async_ca_16(smem_w1_wr, w_row1, valid_m1 && ok0);
        sm120_cp_async_ca_16(smem_x_wr, x_row, valid_b && ok0);
        sm120_cp_async_commit();
        if (64u < K) {
            bool ok1 = (64u + load_c) < K;
            sm120_cp_async_ca_16(smem_w0_wr + W_STAGE_BYTES, w_row0 + 64u, valid_m0 && ok1);
            sm120_cp_async_ca_16(smem_w1_wr + W_STAGE_BYTES, w_row1 + 64u, valid_m1 && ok1);
            sm120_cp_async_ca_16(smem_x_wr + X_STAGE_BYTES, x_row + 64u, valid_b && ok1);
            sm120_cp_async_commit();
        }
        if (multi_sc && tid < 64u) {
            uint32_t c = b0 + tid;
            smem.pipe.sc[0][tid] = (c < B) ? __ldg(x_sc + static_cast<uint64_t>(c) * n_sc) : 0.0f;
        }
        if (64u < K) {
            sm120_cp_async_wait_group<1>();
        } else {
            sm120_cp_async_wait_group<0>();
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
            sm120_cp_async_ca_16(smem_w0_wr + w_wr_off, w_row0 + k_fetch, valid_m0 && ok_f);
            sm120_cp_async_ca_16(smem_w1_wr + w_wr_off, w_row1 + k_fetch, valid_m1 && ok_f);
            sm120_cp_async_ca_16(smem_x_wr + x_wr_off, x_row + k_fetch, valid_b && ok_f);
            sm120_cp_async_commit();
        }

        uint32_t w_rd_off = st * W_STAGE_BYTES;
        uint32_t x_rd_off = st * X_STAGE_BYTES;
        #pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            uint32_t a_off = w_rd_off + ((kh == 0u) ? 0u : static_cast<uint32_t>(a_k1_delta));
            uint32_t b_off = x_rd_off + ((kh == 0u) ? 0u : static_cast<uint32_t>(b_k1_delta));
            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
            uint32_t b2_lo, b2_hi, b3_lo, b3_hi;
            sm120_ldmatrix_x4(b0_lo, b0_hi, b1_lo, b1_hi, smem_b01_base + b_off);
            sm120_ldmatrix_x4(b2_lo, b2_hi, b3_lo, b3_hi, smem_b23_base + b_off);

            uint32_t a0, a1, a2, a3;
            sm120_ldmatrix_x4(a0, a1, a2, a3, smem_a0_base + a_off);
            mc_mma_m16n8k32_s8(i_acc[0][0][0], i_acc[0][0][1], i_acc[0][0][2], i_acc[0][0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mc_mma_m16n8k32_s8(i_acc[0][1][0], i_acc[0][1][1], i_acc[0][1][2], i_acc[0][1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mc_mma_m16n8k32_s8(i_acc[0][2][0], i_acc[0][2][1], i_acc[0][2][2], i_acc[0][2][3], a0, a1, a2, a3, b2_lo, b2_hi);
            mc_mma_m16n8k32_s8(i_acc[0][3][0], i_acc[0][3][1], i_acc[0][3][2], i_acc[0][3][3], a0, a1, a2, a3, b3_lo, b3_hi);

            sm120_ldmatrix_x4(a0, a1, a2, a3, smem_a1_base + a_off);
            mc_mma_m16n8k32_s8(i_acc[1][0][0], i_acc[1][0][1], i_acc[1][0][2], i_acc[1][0][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mc_mma_m16n8k32_s8(i_acc[1][1][0], i_acc[1][1][1], i_acc[1][1][2], i_acc[1][1][3], a0, a1, a2, a3, b1_lo, b1_hi);
            mc_mma_m16n8k32_s8(i_acc[1][2][0], i_acc[1][2][1], i_acc[1][2][2], i_acc[1][2][3], a0, a1, a2, a3, b2_lo, b2_hi);
            mc_mma_m16n8k32_s8(i_acc[1][3][0], i_acc[1][3][1], i_acc[1][3][2], i_acc[1][3][3], a0, a1, a2, a3, b3_lo, b3_hi);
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
                sm120_cp_async_wait_group<1>();
            } else {
                sm120_cp_async_wait_group<0>();
            }
            __syncthreads();
            st = (st == 2u) ? 0u : (st + 1u);
        }
    }

    const float *w_scales = i8_scales(W, static_cast<uint64_t>(M), static_cast<uint64_t>(K));
    uint32_t r0_0 = m0 + wm + grp;
    uint32_t r1_0 = r0_0 + 8u;
    uint32_t r0_1 = r0_0 + 16u;
    uint32_t r1_1 = r0_0 + 24u;
    float wsc0[2], wsc1[2];
    wsc0[0] = (r0_0 < M) ? __ldg(w_scales + r0_0) : 0.0f;
    wsc1[0] = (r1_0 < M) ? __ldg(w_scales + r1_0) : 0.0f;
    wsc0[1] = (r0_1 < M) ? __ldg(w_scales + r0_1) : 0.0f;
    wsc1[1] = (r1_1 < M) ? __ldg(w_scales + r1_1) : 0.0f;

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
            smem.out[lt0][lr0] = v00;
            smem.out[lt0][lr1] = v10;
            smem.out[lt1][lr0] = v01;
            smem.out[lt1][lr1] = v11;
        }
    }
    __syncthreads();

    uint32_t col4 = lane * 4u;
    uint32_t gm = m0 + col4;
    bool full4 = ((M & 3u) == 0u) && (gm + 3u < M);
    for (uint32_t lt = warp_id; lt < 64u; lt += 8u) {
        uint32_t c = b0 + lt;
        if (c >= B) break;
        float4 v4 = *reinterpret_cast<const float4 *>(&smem.out[lt][col4]);
        float *dst = out + static_cast<uint64_t>(c) * M + gm;
        if (add_res == 0u) {
            if (full4) {
                *reinterpret_cast<float4 *>(dst) = v4;
            } else {
                if (gm + 0u < M) dst[0] = v4.x;
                if (gm + 1u < M) dst[1] = v4.y;
                if (gm + 2u < M) dst[2] = v4.z;
                if (gm + 3u < M) dst[3] = v4.w;
            }
        } else {
            if (full4) {
                float4 r4 = *reinterpret_cast<const float4 *>(dst);
                r4.x += v4.x; r4.y += v4.y; r4.z += v4.z; r4.w += v4.w;
                *reinterpret_cast<float4 *>(dst) = r4;
            } else {
                if (gm + 0u < M) dst[0] += v4.x;
                if (gm + 1u < M) dst[1] += v4.y;
                if (gm + 2u < M) dst[2] += v4.z;
                if (gm + 3u < M) dst[3] += v4.w;
            }
        }
    }
}

// Batched GDN Conv1d (kernel=4) + SiLU + fused Q/K L2-norm (1 CTA per 128-dim head).
//     Grid: (gdn_qkv / 128, 1, 1) = (64, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void k_mc_pf_gdn_conv_norm(
    float *__restrict__ qkv,
    const uint16_t *__restrict__ conv_w,
    float *__restrict__ conv_state,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t gdn_qkv,
    uint32_t k_heads
) {
    __shared__ float s_red[4];
    uint32_t B = *batch_ptr;
    if (B == 0u) return;

    uint32_t head = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t ch = head * 128u + d;
    if (ch >= gdn_qkv) return;

    uint2 cw = __ldg(reinterpret_cast<const uint2 *>(conv_w + ch * 4u));
    float w0 = bf16_to_f32(static_cast<uint16_t>(cw.x & 0xFFFFu));
    float w1 = bf16_to_f32(static_cast<uint16_t>(cw.x >> 16));
    float w2 = bf16_to_f32(static_cast<uint16_t>(cw.y & 0xFFFFu));
    float w3 = bf16_to_f32(static_cast<uint16_t>(cw.y >> 16));

    float *st = conv_state + ch * 3u;
    float s0 = st[0];
    float s1 = st[1];
    float s2 = st[2];

    bool do_norm = (head < 2u * k_heads);
    float q_scale = (head < k_heads) ? 0.08838834764831845f : 1.0f;

    #pragma unroll 1
    for (uint32_t t = 0u; t < B; ++t) {
        uint64_t idx = static_cast<uint64_t>(t) * gdn_qkv + ch;
        float x = qkv[idx];
        float y = silu_f32(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (do_norm) {
            float sq = warp_sum(y * y);
            if ((d & 31u) == 0u) s_red[d >> 5] = sq;
            __syncthreads();
            float inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f) * q_scale;
            y *= inv;
            __syncthreads();
        }
        qkv[idx] = y;
    }

    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Batched GDN Exact FP32 Register-S Recurrence over B tokens.
//     Grid: (v_heads, 4, 1) = (32, 4, 1), Block: (256, 1, 1).
//     Each thread holds 16 FP32 elements of S[128, 128] across all B tokens (0 S VRAM traffic!).
extern "C" __global__ void k_mc_pf_gdn_delta_silu(
    float *__restrict__ out_f32,
    const float *__restrict__ qkv,
    const float *__restrict__ a_in,
    const float *__restrict__ b_in,
    const float *__restrict__ a_log,
    const float *__restrict__ dt_bias,
    float *__restrict__ state_s,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t k_heads,
    uint32_t v_heads
) {
    uint32_t B = *batch_ptr;
    if (B == 0u) return;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[32];
    __shared__ float s_red[8][32];
    __shared__ float s_o[8][32];
    __shared__ float s_decay;
    __shared__ float s_beta;

    uint32_t h = blockIdx.x;
    uint32_t v0 = blockIdx.y * 32u;
    uint32_t v_per_k = v_heads / k_heads;
    uint32_t kh = h / v_per_k;
    uint32_t k_off = k_heads * 128u;
    uint32_t v_off = k_off * 2u;
    uint32_t gdn_qkv = v_off + v_heads * 128u;
    uint32_t v_dim = v_heads * 128u;

    uint32_t tid = threadIdx.x;
    uint32_t wk = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t k_base = wk * 16u;
    uint32_t v_col = v0 + lane;

    float a_log_h = __ldg(a_log + h);
    float dt_bias_h = __ldg(dt_bias + h);
    float *S = state_s + static_cast<uint64_t>(h) * 16384u;

    float s_col[16];
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        s_col[i] = S[(k_base + i) * 128u + v_col];
    }

    #pragma unroll 1
    for (uint32_t t = 0u; t < B; ++t) {
        const float *qt = qkv + static_cast<uint64_t>(t) * gdn_qkv;
        if (tid < 128u) {
            s_q[tid] = __ldg(qt + kh * 128u + tid);
        } else {
            s_k[tid - 128u] = __ldg(qt + k_off + kh * 128u + (tid - 128u));
        }
        if (tid < 32u) {
            s_v[tid] = __ldg(qt + v_off + h * 128u + v0 + tid);
        }
        if (tid == 0u) {
            float av = __ldg(a_in + static_cast<uint64_t>(t) * v_heads + h);
            float bv = __ldg(b_in + static_cast<uint64_t>(t) * v_heads + h);
            float dt_in = av + dt_bias_h;
            float sp = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
            s_decay = expf(-expf(a_log_h) * sp);
            s_beta = sigmoid_f32(bv);
        }
        __syncthreads();

        float kv_part = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            kv_part = fmaf(s_col[i], s_k[k_base + i], kv_part);
        }
        s_red[wk][lane] = kv_part;
        __syncthreads();

        float kv_mem = (s_red[0][lane] + s_red[1][lane])
                     + (s_red[2][lane] + s_red[3][lane])
                     + (s_red[4][lane] + s_red[5][lane])
                     + (s_red[6][lane] + s_red[7][lane]);
        float decay = s_decay;
        float delta = (s_v[lane] - kv_mem * decay) * s_beta;

        float o_part = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            float sn = fmaf(s_col[i], decay, s_k[k_base + i] * delta);
            s_col[i] = sn;
            o_part = fmaf(sn, s_q[k_base + i], o_part);
        }
        s_o[wk][lane] = o_part;
        __syncthreads();

        if (wk == 0u) {
            float ov = (s_o[0][lane] + s_o[1][lane])
                     + (s_o[2][lane] + s_o[3][lane])
                     + (s_o[4][lane] + s_o[5][lane])
                     + (s_o[6][lane] + s_o[7][lane]);
            out_f32[static_cast<uint64_t>(t) * v_dim + h * 128u + v_col] = ov;
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        S[(k_base + i) * 128u + v_col] = s_col[i];
    }
}

// Batched GDN RMSNorm + SiLU(z) gate + per-head (block-128) INT8 quantization.
//     Grid: (v_heads, B_cap.div_ceil(4), 1), Block: (128, 1, 1) — 0 SMEM, 0 barriers!
extern "C" __global__ void k_mc_pf_gdn_norm_gate_quant(
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    const float *__restrict__ o_f32,
    const float *__restrict__ z,
    const uint16_t *__restrict__ norm_w,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t v_heads
) {
    uint32_t h = blockIdx.x;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t bi = blockIdx.y * 4u + warp;
    if (bi >= *batch_ptr) return;

    uint32_t v_dim = v_heads * 128u;
    uint64_t base = static_cast<uint64_t>(bi) * v_dim + h * 128u;

    float v0 = o_f32[base + lane      ];
    float v1 = o_f32[base + lane + 32u];
    float v2 = o_f32[base + lane + 64u];
    float v3 = o_f32[base + lane + 96u];
    float sq = sm120_warp_sum_xor(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    float inv_o = rsqrtf(sq * (1.0f / 128.0f) + 1e-6f);

    float nw0 = bf16_to_f32(__ldg(norm_w + lane      ));
    float nw1 = bf16_to_f32(__ldg(norm_w + lane + 32u));
    float nw2 = bf16_to_f32(__ldg(norm_w + lane + 64u));
    float nw3 = bf16_to_f32(__ldg(norm_w + lane + 96u));

    float y0 = v0 * inv_o * nw0 * silu_f32(z[base + lane      ]);
    float y1 = v1 * inv_o * nw1 * silu_f32(z[base + lane + 32u]);
    float y2 = v2 * inv_o * nw2 * silu_f32(z[base + lane + 64u]);
    float y3 = v3 * inv_o * nw3 * silu_f32(z[base + lane + 96u]);

    float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    am = sm120_warp_max_xor(am);
    float qsc = fmaxf(am, 1e-12f) * (1.0f / 127.0f);
    float inv_q = 1.0f / qsc;

    out_i8[base + lane      ] = f32_to_i8(y0, inv_q);
    out_i8[base + lane + 32u] = f32_to_i8(y1, inv_q);
    out_i8[base + lane + 64u] = f32_to_i8(y2, inv_q);
    out_i8[base + lane + 96u] = f32_to_i8(y3, inv_q);
    if (lane == 0u) out_sc[static_cast<uint64_t>(bi) * v_heads + h] = qsc;
}

// Batched QSA Q/K RMSNorm + partial RoPE / 3D mRoPE + FWHT256 + BF16 KV cache write.
//     Grid: (18, B_cap, 1), Block: (256, 1, 1).
//     scalars_ptr[0..3] = {batch, pos0, rope_delta_bits, mrope_count}.
extern "C" __global__ void k_mc_pf_qsa_rope_cache(
    float *__restrict__ q_out,
    float *__restrict__ gate_out,
    uint16_t *__restrict__ k_cache,
    uint16_t *__restrict__ v_cache,
    const float *__restrict__ q_gate_raw,
    const float *__restrict__ k_raw,
    const float *__restrict__ v_raw,
    const uint16_t *__restrict__ q_norm_w,
    const uint16_t *__restrict__ k_norm_w,
    const uint32_t *__restrict__ mrope_pos,
    const uint32_t *__restrict__ scalars_ptr,
    uint32_t max_seq,
    uint32_t q_heads
) {
    uint32_t B = scalars_ptr[0];
    uint32_t bi = blockIdx.y;
    if (bi >= B) return;

    __shared__ float s_x[256];
    __shared__ float s_red[8];
    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    uint32_t pos = scalars_ptr[1] + bi;
    int32_t rope_delta = static_cast<int32_t>(scalars_ptr[2]);
    uint32_t mrope_cnt = scalars_ptr[3];
    uint32_t rope_pos = static_cast<uint32_t>(static_cast<int32_t>(pos) + rope_delta);
    if (bi < mrope_cnt) {
        rope_pos = mrope_pos[bi * 3u + ((d & 31u) % 3u)];
    }

    if (b < q_heads) {
        uint64_t qg_base = static_cast<uint64_t>(bi) * (q_heads * 512u) + b * 512u;
        uint64_t qo_base = static_cast<uint64_t>(bi) * (q_heads * 256u) + b * 256u;
        float qv = q_gate_raw[qg_base + d];
        gate_out[qo_base + d] = q_gate_raw[qg_base + 256u + d];
        float sq = warp_sum(qv * qv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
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
        q_out[qo_base + d] = fwht256_cta(res, s_x, d);
    } else {
        uint32_t kh = b - q_heads;
        uint64_t kv_in_base = static_cast<uint64_t>(bi) * 512u + kh * 256u;
        float kv = k_raw[kv_in_base + d];
        float vv = v_raw[kv_in_base + d];
        float sq = warp_sum(kv * kv);
        if ((d & 31u) == 0u) s_red[d >> 5] = sq;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_red[i];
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
        res = fwht256_cta(res, s_x, d);
        uint64_t base = (static_cast<uint64_t>(kh) * max_seq + pos) * 256u;
        k_cache[base + d] = f32_to_bf16(res);
        v_cache[base + d] = f32_to_bf16(vv);
    }
}

// Batched QSA FlashAttention-2 BF16 Tensor Core GQA Prefill + sigmoid(gate) + per-head INT8 quant.
//     Bq=32 (4 tokens x 8 Q-heads), Bc=32, D=256, 40 KiB SMEM (2 CTAs/SM).
//     Grid: (kv_heads, (B_cap * q_per_kv).div_ceil(32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void k_mc_pf_qsa_gqa(
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    const float *__restrict__ q,
    const float *__restrict__ gate,
    const uint16_t *__restrict__ k_cache,
    const uint16_t *__restrict__ v_cache,
    const uint32_t *__restrict__ scalars_ptr,
    uint32_t max_seq,
    uint32_t q_heads,
    uint32_t kv_heads
) {
    uint32_t B = scalars_ptr[0];
    uint32_t q_per_kv = q_heads / kv_heads;
    uint32_t q_total = B * q_per_kv;
    uint32_t n_active_y = (q_total + 31u) >> 5;
    if (blockIdx.y >= n_active_y) return;

    uint32_t pos0 = scalars_ptr[1];
    uint32_t rev_y = n_active_y - 1u - blockIdx.y;
    uint32_t q_base = rev_y * 32u;
    uint32_t q_tile_len = (q_total - q_base < 32u) ? (q_total - q_base) : 32u;

    __shared__ uint16_t s_Q[32][256];   // 16 KiB (XOR-swizzled c8 ^ (r & 7))
    __shared__ uint16_t s_KV[32][256];  // 16 KiB (XOR-swizzled c8 ^ (r & 7): K then V)
    __shared__ float s_S[2][32][32];    //  8 KiB (XOR-swizzled c ^ ((grp & 3) << 3))

    uint32_t kh = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t h_base = kh * q_per_kv;
    uint32_t q_dim = q_heads * 256u;

    uint32_t bi_first = q_base / q_per_kv;
    uint32_t bi_last = (q_base + q_tile_len - 1u) / q_per_kv;
    uint32_t tile_min_seq = pos0 + bi_first + 1u;
    uint32_t tile_max_seq = pos0 + bi_last + 1u;

    // 1. Stage Q[32][256] FP32 -> BF16 into XOR-swizzled s_Q
    #pragma unroll
    for (uint32_t u = 0u; u < 8u; ++u) {
        uint32_t idx = u * 128u + tid;
        uint32_t qr = idx >> 5;
        uint32_t c8 = idx & 31u;
        uint32_t c8_sw = c8 ^ (qr & 7u);
        uint4 qv = make_uint4(0u, 0u, 0u, 0u);
        if (qr < q_tile_len) {
            uint32_t qi = q_base + qr;
            uint32_t bi = qi / q_per_kv;
            uint32_t h = h_base + (qi - bi * q_per_kv);
            const float *qp = q + static_cast<uint64_t>(bi) * q_dim + static_cast<uint64_t>(h) * 256u + c8 * 8u;
            float4 f0 = __ldg(reinterpret_cast<const float4 *>(qp));
            float4 f1 = __ldg(reinterpret_cast<const float4 *>(qp + 4u));
            qv.x = mc_pack_f32x2_bf16(f0.x, f0.y);
            qv.y = mc_pack_f32x2_bf16(f0.z, f0.w);
            qv.z = mc_pack_f32x2_bf16(f1.x, f1.y);
            qv.w = mc_pack_f32x2_bf16(f1.z, f1.w);
        }
        *reinterpret_cast<uint4 *>(&s_Q[qr][c8_sw << 3]) = qv;
    }
    __syncthreads();

    uint32_t warp_id = tid >> 5; // 0..3
    uint32_t lane = tid & 31u;
    uint32_t qg = warp_id >> 1;  // 0..1 (2 Q-groups of 16 rows)
    uint32_t dh = warp_id & 1u;  // 0..1 (2 D-halves of 128 dims)
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t qr0 = qg * 16u + grp;
    uint32_t qr1 = qr0 + 8u;
    uint32_t my_seq0 = (qr0 < q_tile_len) ? (pos0 + ((q_base + qr0) / q_per_kv) + 1u) : 0u;
    uint32_t my_seq1 = (qr1 < q_tile_len) ? (pos0 + ((q_base + qr1) / q_per_kv) + 1u) : 0u;

    uint32_t a_sub_row = ((lane & 8u) ? 8u : 0u) + (lane & 7u);
    uint32_t a_sub_c8 = (lane & 16u) ? 1u : 0u;
    uint32_t b_sub_row = ((lane & 16u) ? 8u : 0u) + (lane & 7u);
    uint32_t b_sub_c8 = (lane & 8u) ? 1u : 0u;
    uint32_t l7 = lane & 7u;
    uint32_t q_row_addr = sm120_smem_u32addr(&s_Q[qg * 16u + a_sub_row][0]);
    uint32_t sw_row = (grp & 3u) << 3;
    uint32_t other_dh = dh ^ 1u;

    const uint16_t *k_head = k_cache + static_cast<uint64_t>(kh) * max_seq * 256u;
    const uint16_t *v_head = v_cache + static_cast<uint64_t>(kh) * max_seq * 256u;

    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (uint32_t ni = 0u; ni < 16u; ++ni) {
        o_acc[ni][0] = 0.0f; o_acc[ni][1] = 0.0f;
        o_acc[ni][2] = 0.0f; o_acc[ni][3] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t t0 = 0u; t0 < tile_max_seq; t0 += 32u) {
        // 2a. Load K[32][256] BF16 into XOR-swizzled s_KV
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            uint32_t idx = u * 128u + tid;
            uint32_t kr = idx >> 5;
            uint32_t c8 = idx & 31u;
            uint32_t c8_sw = c8 ^ (kr & 7u);
            uint32_t t_abs = t0 + kr;
            uint4 kv = (t_abs < tile_max_seq)
                ? __ldg(reinterpret_cast<const uint4 *>(k_head + static_cast<uint64_t>(t_abs) * 256u + c8 * 8u))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&s_KV[kr][c8_sw << 3]) = kv;
        }
        __syncthreads();

        // 2b. QK^T half-sum over dh*128 .. dh*128+127
        float s_acc[4][4];
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }
        uint32_t k0_row_addr = sm120_smem_u32addr(&s_KV[0u + b_sub_row][0]);
        uint32_t k2_row_addr = sm120_smem_u32addr(&s_KV[16u + b_sub_row][0]);
        #pragma unroll
        for (uint32_t ks8 = 0u; ks8 < 16u; ks8 += 2u) {
            uint32_t q_c8 = (dh * 16u + ks8 + a_sub_c8) ^ l7;
            uint32_t k_c8 = (dh * 16u + ks8 + b_sub_c8) ^ l7;
            uint32_t a0, a1, a2, a3;
            uint32_t b0, b1, b2, b3;
            sm120_ldmatrix_x4(a0, a1, a2, a3, q_row_addr + (q_c8 << 4));
            sm120_ldmatrix_x4(b0, b1, b2, b3, k0_row_addr + (k_c8 << 4));
            sm120_mma_m16n8k16_bf16(s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b0, b1);
            sm120_mma_m16n8k16_bf16(s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b2, b3);
            sm120_ldmatrix_x4(b0, b1, b2, b3, k2_row_addr + (k_c8 << 4));
            sm120_mma_m16n8k16_bf16(s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], a0, a1, a2, a3, b0, b1);
            sm120_mma_m16n8k16_bf16(s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], a0, a1, a2, a3, b2, b3);
        }

        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c_sw = (ni * 8u + t4 * 2u) ^ sw_row;
            *reinterpret_cast<float2 *>(&s_S[dh][qr0][c_sw]) = make_float2(s_acc[ni][0], s_acc[ni][1]);
            *reinterpret_cast<float2 *>(&s_S[dh][qr1][c_sw]) = make_float2(s_acc[ni][2], s_acc[ni][3]);
        }
        __syncthreads();

        // 2c. Load V[32][256] BF16 into s_KV (K is dead) AND compute causal online softmax from s_S
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            uint32_t idx = u * 128u + tid;
            uint32_t vr = idx >> 5;
            uint32_t c8 = idx & 31u;
            uint32_t c8_sw = c8 ^ (vr & 7u);
            uint32_t t_abs = t0 + vr;
            uint4 vv = (t_abs < tile_max_seq)
                ? __ldg(reinterpret_cast<const uint4 *>(v_head + static_cast<uint64_t>(t_abs) * 256u + c8 * 8u))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&s_KV[vr][c8_sw << 3]) = vv;
        }

        bool full_unmasked = (t0 + 32u <= tile_min_seq);
        float rmax0 = -1e30f;
        float rmax1 = -1e30f;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c_sw = (ni * 8u + t4 * 2u) ^ sw_row;
            float2 o0 = *reinterpret_cast<const float2 *>(&s_S[other_dh][qr0][c_sw]);
            float2 o1 = *reinterpret_cast<const float2 *>(&s_S[other_dh][qr1][c_sw]);
            s_acc[ni][0] = (s_acc[ni][0] + o0.x) * 0.0625f;
            s_acc[ni][1] = (s_acc[ni][1] + o0.y) * 0.0625f;
            s_acc[ni][2] = (s_acc[ni][2] + o1.x) * 0.0625f;
            s_acc[ni][3] = (s_acc[ni][3] + o1.y) * 0.0625f;
            if (!full_unmasked) {
                uint32_t k0 = t0 + ni * 8u + t4 * 2u;
                if (k0      >= my_seq0) s_acc[ni][0] = -1e30f;
                if (k0 + 1u >= my_seq0) s_acc[ni][1] = -1e30f;
                if (k0      >= my_seq1) s_acc[ni][2] = -1e30f;
                if (k0 + 1u >= my_seq1) s_acc[ni][3] = -1e30f;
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
            float alpha0 = __expf(m0 - m0_new);
            l0 *= alpha0;
            #pragma unroll
            for (uint32_t ni = 0u; ni < 16u; ++ni) {
                o_acc[ni][0] *= alpha0;
                o_acc[ni][1] *= alpha0;
            }
        }
        if (m1 > -1e29f && m1_new > m1) {
            float alpha1 = __expf(m1 - m1_new);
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
        uint32_t pa0[2], pa1[2], pa2[2], pa3[2];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t n0 = ks * 2u;
            uint32_t n1 = n0 + 1u;
            {
                float e0 = __expf(s_acc[n0][0] - sm0), e1 = __expf(s_acc[n0][1] - sm0);
                lsum0 += e0 + e1; pa0[ks] = mc_pack_f32x2_bf16(e0, e1);
                float e2 = __expf(s_acc[n0][2] - sm1), e3 = __expf(s_acc[n0][3] - sm1);
                lsum1 += e2 + e3; pa1[ks] = mc_pack_f32x2_bf16(e2, e3);
            }
            {
                float e0 = __expf(s_acc[n1][0] - sm0), e1 = __expf(s_acc[n1][1] - sm0);
                lsum0 += e0 + e1; pa2[ks] = mc_pack_f32x2_bf16(e0, e1);
                float e2 = __expf(s_acc[n1][2] - sm1), e3 = __expf(s_acc[n1][3] - sm1);
                lsum1 += e2 + e3; pa3[ks] = mc_pack_f32x2_bf16(e2, e3);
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
        __syncthreads();

        // 2d. PV: O_half[16][128] += P[16][32] @ V[32][128] via ldmatrix.x4.trans + HMMA BF16
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            uint32_t vr0 = ks * 16u + (lane & 15u);
            uint32_t vr_sw = vr0 & 7u;
            uint32_t c8_base = dh * 16u + (lane >> 4);
            uint32_t v_row_off = sm120_smem_u32addr(&s_KV[vr0][0]);
            #pragma unroll
            for (uint32_t p = 0u; p < 8u; ++p) {
                uint32_t col_off = (((c8_base + p * 2u) ^ vr_sw) << 3) * 2u;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                sm120_ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, v_row_off + col_off);
                sm120_mma_m16n8k16_bf16(
                    o_acc[p * 2u     ][0], o_acc[p * 2u     ][1], o_acc[p * 2u     ][2], o_acc[p * 2u     ][3],
                    pa0[ks], pa1[ks], pa2[ks], pa3[ks], b0_0, b1_0
                );
                sm120_mma_m16n8k16_bf16(
                    o_acc[p * 2u + 1u][0], o_acc[p * 2u + 1u][1], o_acc[p * 2u + 1u][2], o_acc[p * 2u + 1u][3],
                    pa0[ks], pa1[ks], pa2[ks], pa3[ks], b0_1, b1_1
                );
            }
        }
        __syncthreads();
    }

    // 3. Epilogue: sigmoid(gate) + per-head (block-256) INT8 quant
    uint32_t qi0 = q_base + qr0;
    uint32_t qi1 = q_base + qr1;
    uint32_t bi0 = qi0 / q_per_kv;
    uint32_t bi1 = qi1 / q_per_kv;
    uint32_t h0 = h_base + (qi0 - bi0 * q_per_kv);
    uint32_t h1 = h_base + (qi1 - bi1 * q_per_kv);
    uint32_t d_off = dh * 128u;

    float am0 = 0.0f;
    if (qr0 < q_tile_len) {
        uint64_t g_off0 = static_cast<uint64_t>(bi0) * q_dim + static_cast<uint64_t>(h0) * 256u + d_off;
        float inv_l0 = 1.0f / fmaxf(l0, 1e-12f);
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            float2 gv = __ldg(reinterpret_cast<const float2 *>(gate + g_off0 + d0));
            float y0 = o_acc[ni][0] * inv_l0 * sigmoid_f32(gv.x);
            float y1 = o_acc[ni][1] * inv_l0 * sigmoid_f32(gv.y);
            o_acc[ni][0] = y0;
            o_acc[ni][1] = y1;
            am0 = fmaxf(am0, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1));
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    if (qr0 < q_tile_len && t4 == 0u) s_S[dh][qr0][0] = am0;

    float am1 = 0.0f;
    if (qr1 < q_tile_len) {
        uint64_t g_off1 = static_cast<uint64_t>(bi1) * q_dim + static_cast<uint64_t>(h1) * 256u + d_off;
        float inv_l1 = 1.0f / fmaxf(l1, 1e-12f);
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            float2 gv = __ldg(reinterpret_cast<const float2 *>(gate + g_off1 + d0));
            float y0 = o_acc[ni][2] * inv_l1 * sigmoid_f32(gv.x);
            float y1 = o_acc[ni][3] * inv_l1 * sigmoid_f32(gv.y);
            o_acc[ni][2] = y0;
            o_acc[ni][3] = y1;
            am1 = fmaxf(am1, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    if (qr1 < q_tile_len && t4 == 0u) s_S[dh][qr1][0] = am1;
    __syncthreads();

    if (qr0 < q_tile_len) {
        float tot_am0 = fmaxf(s_S[0][qr0][0], s_S[1][qr0][0]);
        float qsc0 = fmaxf(tot_am0, 1e-12f) * (1.0f / 127.0f);
        float inv_q0 = 1.0f / qsc0;
        int8_t *dst0 = out_i8 + static_cast<uint64_t>(bi0) * q_dim + static_cast<uint64_t>(h0) * 256u + d_off;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            uint8_t q0 = static_cast<uint8_t>(f32_to_i8(o_acc[ni][0], inv_q0));
            uint8_t q1 = static_cast<uint8_t>(f32_to_i8(o_acc[ni][1], inv_q0));
            *reinterpret_cast<uint16_t *>(dst0 + d0) = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        }
        if (dh == 0u && t4 == 0u) out_sc[static_cast<uint64_t>(bi0) * q_heads + h0] = qsc0;
    }
    if (qr1 < q_tile_len) {
        float tot_am1 = fmaxf(s_S[0][qr1][0], s_S[1][qr1][0]);
        float qsc1 = fmaxf(tot_am1, 1e-12f) * (1.0f / 127.0f);
        float inv_q1 = 1.0f / qsc1;
        int8_t *dst1 = out_i8 + static_cast<uint64_t>(bi1) * q_dim + static_cast<uint64_t>(h1) * 256u + d_off;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 16u; ++ni) {
            uint32_t d0 = ni * 8u + t4 * 2u;
            uint8_t q0 = static_cast<uint8_t>(f32_to_i8(o_acc[ni][2], inv_q1));
            uint8_t q1 = static_cast<uint8_t>(f32_to_i8(o_acc[ni][3], inv_q1));
            *reinterpret_cast<uint16_t *>(dst1 + d0) = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        }
        if (dh == 0u && t4 == 0u) out_sc[static_cast<uint64_t>(bi1) * q_heads + h1] = qsc1;
    }
}

// Batched MoE exact top-k softmax router (1 CTA per token, 256-thread parallel argmax).
//     Grid: (B_cap, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void k_mc_pf_moe_router(
    uint32_t *__restrict__ top_ids,
    float *__restrict__ top_w,
    const float *__restrict__ logits,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t num_experts,
    uint32_t top_k
) {
    uint32_t bi = blockIdx.x;
    if (bi >= *batch_ptr) return;

    __shared__ float s_wval[8];
    __shared__ uint32_t s_widx[8];
    __shared__ float s_tw[16];
    __shared__ uint32_t s_ti[16];
    __shared__ uint32_t s_best;

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    float my_v = (tid < num_experts) ? logits[static_cast<uint64_t>(bi) * num_experts + tid] : -1e38f;

    #pragma unroll 1
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bv = my_v;
        uint32_t bi_e = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi_e, off);
            if (ov > bv || (ov == bv && oi < bi_e)) {
                bv = ov;
                bi_e = oi;
            }
        }
        if (lane == 0u) {
            s_wval[warp] = bv;
            s_widx[warp] = bi_e;
        }
        __syncthreads();
        if (warp == 0u) {
            float wv = (lane < 8u) ? s_wval[lane] : -1e38f;
            uint32_t wi = (lane < 8u) ? s_widx[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (lane == 0u) {
                s_best = wi;
                s_ti[k] = wi;
                s_tw[k] = wv;
            }
        }
        __syncthreads();
        if (tid == s_best) my_v = -1e38f;
    }

    if (warp == 0u) {
        float mx = s_tw[0];
        float w = (lane < top_k) ? __expf(s_tw[lane] - mx) : 0.0f;
        float sum = sm120_warp_sum_xor(w);
        if (lane < top_k) {
            top_ids[static_cast<uint64_t>(bi) * top_k + lane] = s_ti[lane];
            top_w[static_cast<uint64_t>(bi) * top_k + lane] = w / sum;
        }
    }
}

// Prefill O(1) CSR + 3-tier LPT expert tile grouping (B <= 512, E = 256, K = 8).
//     Grid: (1, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void k_mc_pf_moe_group_csr(
    uint32_t *__restrict__ exp_offsets,
    uint32_t *__restrict__ active_ids,
    uint32_t *__restrict__ active_cnt,
    uint32_t *__restrict__ exp_pairs,
    const uint32_t *__restrict__ top_ids,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t num_experts,
    uint32_t top_k
) {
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
            uint32_t b = (top_k == 8u) ? (p >> 3) : (p / top_k);
            uint32_t k = p - b * top_k;
            exp_pairs[pos] = (b << 4) | k;
        }
    }
}

// Prefill Native Blackwell mxf4nvf4 m16n8k64 FP4 Tensor Core MoE Gate+Up+SiLU.
//     Grid: (moe_inter / 64, 256, 1), Block: (128, 1, 1) — 18.5 KiB SMEM.
// CUDA 12.9 spills the 128 FP32 accumulators at three CTAs/SM.
// Keep the tighter three-CTA register budget on CUDA 13.
extern "C" __global__ __launch_bounds__(128, (__CUDACC_VER_MAJOR__ >= 13 ? 3 : 2)) void k_mc_pf_moe_gate_up(
    uint8_t *__restrict__ act_out_fp4,
    const uint8_t *__restrict__ gate_base,
    const uint8_t *__restrict__ up_base,
    const uint8_t *__restrict__ x_fp4,
    const uint32_t *__restrict__ tile_offsets,
    const uint32_t *__restrict__ tile_meta,
    const uint32_t *__restrict__ tile_cnt_ptr,
    const uint32_t *__restrict__ exp_pairs,
    uint32_t H,
    uint32_t moe_inter,
    uint32_t num_experts,
    uint32_t top_k
) {
    __shared__ union {
        struct {
            uint32_t x[2][128][16];
            uint32_t xs[2][128][2];
        } pipe;
        float g[64][68];
    } smem;
    __shared__ uint32_t s_pairs[128];

    uint32_t tid_lin = threadIdx.x;
    uint32_t lane = tid_lin & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    if (blockIdx.x * 64u + (tid_lin >> 5) * 16u >= moe_inter) return;

    const uint64_t evict_pol = sm120_l2_evict_first_policy();
    uint32_t c0 = (((group >> 1) & 3u) << 2) | tid;
    uint32_t n_tiles = *tile_cnt_ptr;

    for (uint32_t ti = blockIdx.y; ti < n_tiles; ti += gridDim.y) {
        uint32_t meta = tile_meta[ti];
        uint64_t exp_id = static_cast<uint64_t>(meta >> 16);
        uint32_t sub = meta & 0xFFFFu;
        uint32_t start = tile_offsets[ti];

        s_pairs[tid_lin] = (tid_lin < sub) ? exp_pairs[start + tid_lin] : 0u;
        __syncthreads();
        if ((H >> 7) == 0u) continue;

        uint32_t r0 = blockIdx.x * 64u + (tid_lin >> 5) * 16u + group;
        uint64_t row_w_bytes = static_cast<uint64_t>(H >> 1);
        uint64_t exp_w_stride = static_cast<uint64_t>(moe_inter) * row_w_bytes;
        uint64_t scales_off = static_cast<uint64_t>(num_experts) * exp_w_stride;
        uint64_t w0_off = exp_id * exp_w_stride + static_cast<uint64_t>(r0) * row_w_bytes;

        float g_acc0[8][4], u_acc0[8][4];
        float g_acc1[8][4], u_acc1[8][4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            g_acc0[nt][0] = 0.0f; g_acc0[nt][1] = 0.0f; g_acc0[nt][2] = 0.0f; g_acc0[nt][3] = 0.0f;
            u_acc0[nt][0] = 0.0f; u_acc0[nt][1] = 0.0f; u_acc0[nt][2] = 0.0f; u_acc0[nt][3] = 0.0f;
            g_acc1[nt][0] = 0.0f; g_acc1[nt][1] = 0.0f; g_acc1[nt][2] = 0.0f; g_acc1[nt][3] = 0.0f;
            u_acc1[nt][0] = 0.0f; u_acc1[nt][1] = 0.0f; u_acc1[nt][2] = 0.0f; u_acc1[nt][3] = 0.0f;
        }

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
                const uint8_t *row_p = x_fp4 + static_cast<uint64_t>(b_tok) * x_rb;
                uint32_t sm_addr = sm120_smem_u32addr(&smem.pipe.x[0][sr][wr_col]);
                sm120_cp_async_ca_16(sm_addr, row_p + lc * 16u, valid);
            }
            sm120_cp_async_commit();
        }

        uint4 gv0 = sm120_ld_v4_evict(gate_base + w0_off + tid * 16u, evict_pol);
        uint4 gv1 = sm120_ld_v4_evict(gate_base + w0_off + static_cast<uint64_t>(H << 2) + tid * 16u, evict_pol);
        uint2 gsc = sm120_ld_v2_evict(gate_base + scales_off + (w0_off >> 3) + ((tid & 1u) ? static_cast<uint64_t>(H >> 1) : 0ull), evict_pol);
        {
            uint32_t x_rb = (H >> 1) + (H >> 4);
            uint32_t x_s_base = H >> 1;
            if (tid_lin < sub) {
                uint32_t b_tok = s_pairs[tid_lin] >> 4;
                uint2 sc = __ldg(reinterpret_cast<const uint2 *>(x_fp4 + static_cast<uint64_t>(b_tok) * x_rb + x_s_base));
                smem.pipe.xs[0][tid_lin][0] = sc.x;
                smem.pipe.xs[0][tid_lin][1] = sc.y;
            } else {
                smem.pipe.xs[0][tid_lin][0] = 0u;
                smem.pipe.xs[0][tid_lin][1] = 0u;
            }
        }
        sm120_cp_async_wait_group<0>();
        __syncthreads();

        #pragma unroll 1
        for (uint32_t iter = 0u; iter < (H >> 7); ++iter) {
            uint32_t cur = iter & 1u;
            uint32_t nxt = cur ^ 1u;
            bool has_next = (iter + 1u < (H >> 7));

            uint32_t ga0_0, ga1_0, ga2_0, ga3_0, ga0_1, ga1_1, ga2_1, ga3_1;
            mc_transpose_u4_4lane(gv0, tid, ga0_0, ga2_0, ga0_1, ga2_1);
            mc_transpose_u4_4lane(gv1, tid, ga1_0, ga3_0, ga1_1, ga3_1);
            uint32_t gsfa0 = sm120_clean_ue4m3(gsc.x);
            uint32_t gsfa1 = sm120_clean_ue4m3(gsc.y);

            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    sm120_mma_m16n8k64_nvfp4(g_acc0[nt][0], g_acc0[nt][1], g_acc0[nt][2], g_acc0[nt][3],
                                             ga0_0, ga1_0, ga2_0, ga3_0,
                                             smem.pipe.x[cur][sr][c0], smem.pipe.x[cur][sr][c0 ^ 4u], gsfa0, smem.pipe.xs[cur][sr][0]);
                }
            }
            if (sub > 64u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        sm120_mma_m16n8k64_nvfp4(g_acc1[nt][0], g_acc1[nt][1], g_acc1[nt][2], g_acc1[nt][3],
                                                 ga0_0, ga1_0, ga2_0, ga3_0,
                                                 smem.pipe.x[cur][sr][c0], smem.pipe.x[cur][sr][c0 ^ 4u], gsfa0, smem.pipe.xs[cur][sr][0]);
                    }
                }
            }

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
                    const uint8_t *row_p = x_fp4 + static_cast<uint64_t>(b_tok) * x_rb;
                    uint32_t sm_addr = sm120_smem_u32addr(&smem.pipe.x[nxt][sr][wr_col]);
                    sm120_cp_async_ca_16(sm_addr, row_p + x_off, valid);
                }
                sm120_cp_async_commit();
            }

            uint64_t iter_w = w0_off + static_cast<uint64_t>(iter) * 64u + tid * 16u;
            uint4 uv0 = sm120_ld_v4_evict(up_base + iter_w, evict_pol);

            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    sm120_mma_m16n8k64_nvfp4(g_acc0[nt][0], g_acc0[nt][1], g_acc0[nt][2], g_acc0[nt][3],
                                             ga0_1, ga1_1, ga2_1, ga3_1,
                                             smem.pipe.x[cur][sr][c0 ^ 8u], smem.pipe.x[cur][sr][c0 ^ 12u], gsfa1, smem.pipe.xs[cur][sr][1]);
                }
            }
            if (sub > 64u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        sm120_mma_m16n8k64_nvfp4(g_acc1[nt][0], g_acc1[nt][1], g_acc1[nt][2], g_acc1[nt][3],
                                                 ga0_1, ga1_1, ga2_1, ga3_1,
                                                 smem.pipe.x[cur][sr][c0 ^ 8u], smem.pipe.x[cur][sr][c0 ^ 12u], gsfa1, smem.pipe.xs[cur][sr][1]);
                    }
                }
            }

            uint4 uv1 = sm120_ld_v4_evict(up_base + iter_w + static_cast<uint64_t>(H << 2), evict_pol);
            uint2 usc = sm120_ld_v2_evict(up_base + scales_off + (w0_off >> 3) + ((tid & 1u) ? static_cast<uint64_t>(H >> 1) : 0ull) + static_cast<uint64_t>(iter) * 8u, evict_pol);
            uint32_t ua0_0, ua1_0, ua2_0, ua3_0, ua0_1, ua1_1, ua2_1, ua3_1;
            mc_transpose_u4_4lane(uv0, tid, ua0_0, ua2_0, ua0_1, ua2_1);
            mc_transpose_u4_4lane(uv1, tid, ua1_0, ua3_0, ua1_1, ua3_1);
            uint32_t usfa0 = sm120_clean_ue4m3(usc.x);
            uint32_t usfa1 = sm120_clean_ue4m3(usc.y);

            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    sm120_mma_m16n8k64_nvfp4(u_acc0[nt][0], u_acc0[nt][1], u_acc0[nt][2], u_acc0[nt][3],
                                             ua0_0, ua1_0, ua2_0, ua3_0,
                                             smem.pipe.x[cur][sr][c0], smem.pipe.x[cur][sr][c0 ^ 4u], usfa0, smem.pipe.xs[cur][sr][0]);
                }
            }
            if (sub > 64u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        sm120_mma_m16n8k64_nvfp4(u_acc1[nt][0], u_acc1[nt][1], u_acc1[nt][2], u_acc1[nt][3],
                                                 ua0_0, ua1_0, ua2_0, ua3_0,
                                                 smem.pipe.x[cur][sr][c0], smem.pipe.x[cur][sr][c0 ^ 4u], usfa0, smem.pipe.xs[cur][sr][0]);
                    }
                }
            }

            if (has_next) {
                uint64_t next_w = w0_off + static_cast<uint64_t>(iter + 1u) * 64u + tid * 16u;
                gv0 = sm120_ld_v4_evict(gate_base + next_w, evict_pol);
            }

            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    sm120_mma_m16n8k64_nvfp4(u_acc0[nt][0], u_acc0[nt][1], u_acc0[nt][2], u_acc0[nt][3],
                                             ua0_1, ua1_1, ua2_1, ua3_1,
                                             smem.pipe.x[cur][sr][c0 ^ 8u], smem.pipe.x[cur][sr][c0 ^ 12u], usfa1, smem.pipe.xs[cur][sr][1]);
                }
            }
            if (sub > 64u) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        sm120_mma_m16n8k64_nvfp4(u_acc1[nt][0], u_acc1[nt][1], u_acc1[nt][2], u_acc1[nt][3],
                                                 ua0_1, ua1_1, ua2_1, ua3_1,
                                                 smem.pipe.x[cur][sr][c0 ^ 8u], smem.pipe.x[cur][sr][c0 ^ 12u], usfa1, smem.pipe.xs[cur][sr][1]);
                    }
                }
            }

            if (has_next) {
                uint64_t next_w = w0_off + static_cast<uint64_t>(iter + 1u) * 64u + tid * 16u;
                gv1 = sm120_ld_v4_evict(gate_base + next_w + static_cast<uint64_t>(H << 2), evict_pol);
                gsc = sm120_ld_v2_evict(gate_base + scales_off + (w0_off >> 3) + ((tid & 1u) ? static_cast<uint64_t>(H >> 1) : 0ull) + static_cast<uint64_t>(iter + 1u) * 8u, evict_pol);
                uint32_t x_rb = (H >> 1) + (H >> 4);
                uint32_t s_off = (H >> 1) + (iter + 1u) * 8u;
                if (tid_lin < sub) {
                    uint32_t b_tok = s_pairs[tid_lin] >> 4;
                    uint2 sc = __ldg(reinterpret_cast<const uint2 *>(x_fp4 + static_cast<uint64_t>(b_tok) * x_rb + s_off));
                    smem.pipe.xs[nxt][tid_lin][0] = sc.x;
                    smem.pipe.xs[nxt][tid_lin][1] = sc.y;
                } else {
                    smem.pipe.xs[nxt][tid_lin][0] = 0u;
                    smem.pipe.xs[nxt][tid_lin][1] = 0u;
                }
                sm120_cp_async_wait_group<0>();
                __syncthreads();
            }
        }
        __syncthreads();

        uint64_t ep_exp_id = static_cast<uint64_t>(tile_meta[ti] >> 16);
        uint64_t s2_off = static_cast<uint64_t>(num_experts) * static_cast<uint64_t>(moe_inter) * static_cast<uint64_t>((H >> 1) + (H >> 4));
        float gs2 = *reinterpret_cast<const float *>(gate_base + s2_off + ep_exp_id * 4u) * 4.0f;
        float us_q = *reinterpret_cast<const float *>(up_base + s2_off + ep_exp_id * 4u) * 0.25f;
        uint32_t lr0 = (tid_lin >> 5) * 16u + group;
        uint32_t lr1 = lr0 + 8u;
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
                uint8_t s_fp8 = mc_f32_to_fp8_e4m3(sc);
                float sc_q = fp8_e4m3_to_f32(s_fp8);
                float inv_q = (am > 0.0f && sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                uint32_t b0 = static_cast<uint32_t>(sm120_f32x2_to_e2m1x2(v4.x * inv_q, v4.y * inv_q));
                uint32_t b1 = static_cast<uint32_t>(sm120_f32x2_to_e2m1x2(v4.z * inv_q, v4.w * inv_q));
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
                    uint8_t *dst_row = act_out_fp4 + p_tok * act_row_bytes;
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

// Prefill Native Blackwell mxf4nvf4 m16n8k64 FP4 Tensor Core MoE Down + atomicAdd.
//     Grid: (H / 64, 256, 1), Block: (128, 1, 1) — 19.5 KiB SMEM.
extern "C" __global__ __launch_bounds__(128, 4) void k_mc_pf_moe_down_acc(
    float *__restrict__ moe_acc,
    const uint8_t *__restrict__ down_base,
    const uint8_t *__restrict__ act_in_fp4,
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
    __shared__ uint32_t s_act[2][128][16];
    __shared__ uint32_t s_acts[2][128][2];
    __shared__ uint32_t s_btok[128];
    __shared__ uint32_t s_ptok[128];
    __shared__ float s_w[128];

    uint32_t n_tiles = *tile_cnt_ptr;
    uint32_t tid_lin = threadIdx.x;
    uint32_t warp_id = tid_lin >> 5;
    uint32_t lane = tid_lin & 31u;
    uint32_t group = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t row_base = blockIdx.x * 64u + warp_id * 16u;
    if (row_base >= H) return;

    const uint64_t evict_pol = sm120_l2_evict_first_policy();
    uint32_t r0 = row_base + group;
    uint32_t r1 = row_base + group + 8u;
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

        // A runtime trip count of 2 or 4 otherwise produces a divergent
        // uniform-register write in the peeled tail with CUDA 13.4.
        #pragma unroll 1
        for (uint32_t u = 0u; u < u_lim; ++u) {
            uint32_t sr = u * 32u + lr;
            bool valid = (sr < sub);
            uint64_t p_tok = valid ? static_cast<uint64_t>(s_ptok[sr]) : 0ull;
            const uint8_t *row_p = act_in_fp4 + p_tok * act_row_bytes;
            uint32_t sm_addr = sm120_smem_u32addr(&s_act[0][sr][wr_col]);
            sm120_cp_async_ca_16(sm_addr, row_p + lc * 16u, valid);
        }
        sm120_cp_async_commit();

        uint4 dv0 = sm120_ld_v4_evict(dw0 + tid, evict_pol);
        uint4 dv1 = sm120_ld_v4_evict(dw1 + tid, evict_pol);
        uint2 dsc = sm120_ld_v2_evict(ds, evict_pol);

        if (tid_lin < sub) {
            uint64_t p_tok = static_cast<uint64_t>(s_ptok[tid_lin]);
            uint2 sc = __ldg(reinterpret_cast<const uint2 *>(act_in_fp4 + p_tok * act_row_bytes + act_s_base));
            s_acts[0][tid_lin][0] = sc.x;
            s_acts[0][tid_lin][1] = sc.y;
        } else {
            s_acts[0][tid_lin][0] = 0u;
            s_acts[0][tid_lin][1] = 0u;
        }
        sm120_cp_async_wait_group<0>();
        __syncthreads();

        #pragma unroll 1
        for (uint32_t iter = 0u; iter < n_iters; ++iter) {
            uint32_t cur = iter & 1u;
            uint32_t nxt = cur ^ 1u;
            bool has_next = (iter + 1u < n_iters);

            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            mc_transpose_u4_4lane(dv0, tid, a0_0, a2_0, a0_1, a2_1);
            mc_transpose_u4_4lane(dv1, tid, a1_0, a3_0, a1_1, a3_1);
            uint32_t sfa0 = sm120_clean_ue4m3(dsc.x);
            uint32_t sfa1 = sm120_clean_ue4m3(dsc.y);

            if (has_next) {
                uint32_t next_it = iter + 1u;
                uint32_t act_off = next_it * 64u + lc * 16u;
                for (uint32_t u = 0u; u < u_lim; ++u) {
                    uint32_t sr = u * 32u + lr;
                    bool valid = (sr < sub);
                    uint64_t p_tok = valid ? static_cast<uint64_t>(s_ptok[sr]) : 0ull;
                    const uint8_t *row_p = act_in_fp4 + p_tok * act_row_bytes;
                    uint32_t sm_addr = sm120_smem_u32addr(&s_act[nxt][sr][wr_col]);
                    sm120_cp_async_ca_16(sm_addr, row_p + act_off, valid);
                }
                sm120_cp_async_commit();
                if (tid_lin < sub) {
                    uint32_t s_off = act_s_base + next_it * 8u;
                    uint64_t p_tok = static_cast<uint64_t>(s_ptok[tid_lin]);
                    uint2 sc = __ldg(reinterpret_cast<const uint2 *>(act_in_fp4 + p_tok * act_row_bytes + s_off));
                    s_acts[nxt][tid_lin][0] = sc.x;
                    s_acts[nxt][tid_lin][1] = sc.y;
                } else {
                    s_acts[nxt][tid_lin][0] = 0u;
                    s_acts[nxt][tid_lin][1] = 0u;
                }
                dv0 = sm120_ld_v4_evict(dw0 + next_it * 4u + tid, evict_pol);
                dv1 = sm120_ld_v4_evict(dw1 + next_it * 4u + tid, evict_pol);
                dsc = sm120_ld_v2_evict(ds + next_it, evict_pol);
            }

            #pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                if (nt * 8u < sub) {
                    uint32_t sr = nt * 8u + group;
                    sm120_mma_m16n8k64_nvfp4(acc0[nt][0], acc0[nt][1], acc0[nt][2], acc0[nt][3],
                                             a0_0, a1_0, a2_0, a3_0,
                                             s_act[cur][sr][c0], s_act[cur][sr][c1], sfa0, s_acts[cur][sr][0]);
                    sm120_mma_m16n8k64_nvfp4(acc0[nt][0], acc0[nt][1], acc0[nt][2], acc0[nt][3],
                                             a0_1, a1_1, a2_1, a3_1,
                                             s_act[cur][sr][c2], s_act[cur][sr][c3], sfa1, s_acts[cur][sr][1]);
                }
            }
            if (has_hi) {
                #pragma unroll
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    if (64u + nt * 8u < sub) {
                        uint32_t sr = 64u + nt * 8u + group;
                        sm120_mma_m16n8k64_nvfp4(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3],
                                                 a0_0, a1_0, a2_0, a3_0,
                                                 s_act[cur][sr][c0], s_act[cur][sr][c1], sfa0, s_acts[cur][sr][0]);
                        sm120_mma_m16n8k64_nvfp4(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3],
                                                 a0_1, a1_1, a2_1, a3_1,
                                                 s_act[cur][sr][c2], s_act[cur][sr][c3], sfa1, s_acts[cur][sr][1]);
                    }
                }
            }

            if (has_next) {
                sm120_cp_async_wait_group<0>();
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

// Batched Shared MLP SwiGLU (silu(gate) * up) + block-128 INT8 quant.
//     Grid: (B_cap, 1, 1), Block: (128, 1, 1) — 0 SMEM, 0 barriers (inter=512 = 4 warps x 128).
extern "C" __global__ void k_mc_pf_swiglu_quant(
    int8_t *__restrict__ out_i8,
    float *__restrict__ out_sc,
    const float *__restrict__ gate,
    const float *__restrict__ up,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t inter
) {
    uint32_t bi = blockIdx.x;
    if (bi >= *batch_ptr) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_sc = inter >> 7;
    uint64_t row_off = static_cast<uint64_t>(bi) * inter;

    for (uint32_t blk = warp; blk < n_sc; blk += 4u) {
        uint64_t base = row_off + blk * 128u;
        float y0 = silu_f32(gate[base + lane      ]) * up[base + lane      ];
        float y1 = silu_f32(gate[base + lane + 32u]) * up[base + lane + 32u];
        float y2 = silu_f32(gate[base + lane + 64u]) * up[base + lane + 64u];
        float y3 = silu_f32(gate[base + lane + 96u]) * up[base + lane + 96u];
        float am = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        am = sm120_warp_max_xor(am);
        float sc = fmaxf(am, 1e-12f) * (1.0f / 127.0f);
        float inv_sc = 1.0f / sc;
        out_i8[base + lane      ] = f32_to_i8(y0, inv_sc);
        out_i8[base + lane + 32u] = f32_to_i8(y1, inv_sc);
        out_i8[base + lane + 64u] = f32_to_i8(y2, inv_sc);
        out_i8[base + lane + 96u] = f32_to_i8(y3, inv_sc);
        if (lane == 0u) out_sc[static_cast<uint64_t>(bi) * n_sc + blk] = sc;
    }
}

// Batched MoE + Shared Expert residual add and moe_acc zero-reset.
//     Grid: (H.div_ceil(256), B_cap, 1), Block: (256, 1, 1).
extern "C" __global__ void k_mc_pf_moe_add_res(
    float *__restrict__ res,
    float *__restrict__ moe_acc,
    const float *__restrict__ sh_out,
    const float *__restrict__ sh_scalar,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    uint32_t bi = blockIdx.y;
    if (bi >= *batch_ptr) return;
    uint32_t row = blockIdx.x * 256u + threadIdx.x;
    if (row >= H) return;

    uint64_t off = static_cast<uint64_t>(bi) * H + row;
    float total = moe_acc[off] + sh_out[off] * __ldg(sh_scalar + bi);
    res[off] += total;
    moe_acc[off] = 0.0f;
}

// Copy final token residual pf_res[(B-1)*H .. B*H] -> scratch::RES for sampling head.
//     Grid: (H.div_ceil(256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void k_mc_pf_copy_last(
    float *__restrict__ dst_res,
    const float *__restrict__ pf_res,
    const uint32_t *__restrict__ batch_ptr,
    uint32_t H
) {
    uint32_t B = *batch_ptr;
    if (B == 0u) return;
    uint32_t row = blockIdx.x * 256u + threadIdx.x;
    if (row >= H) return;
    dst_res[row] = pf_res[static_cast<uint64_t>(B - 1u) * H + row];
}

// ---------------------------------------------------------------------------
// MiniCPM-o 5.5 Ring-0 Audio Encoder (`apm` Whisper-medium + `audio_projection_layer`)
// ---------------------------------------------------------------------------

// 1D im2col for Conv1d(k=3, pad=1, stride=stride_t) matching PyTorch [oc, ic, k] weight order.
//     Grid: (max_t_out, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void k_mc_apm_im2col1d(
    float *__restrict__ out,
    const float *__restrict__ src,
    const uint32_t *__restrict__ t_in_ptr,
    const uint32_t *__restrict__ t_out_ptr,
    uint32_t in_ch,
    uint32_t out_dim,
    uint32_t stride_t
) {
    uint32_t t_out = blockIdx.x;
    uint32_t T_out = *t_out_ptr;
    if (t_out >= T_out) return;

    int32_t T_in = static_cast<int32_t>(*t_in_ptr);
    uint32_t valid_cols = in_ch * 3u;
    uint64_t obase = static_cast<uint64_t>(t_out) * out_dim;
    int32_t t_base = static_cast<int32_t>(t_out * stride_t) - 1;

    for (uint32_t col = threadIdx.x; col < out_dim; col += 256u) {
        float v = 0.0f;
        if (col < valid_cols) {
            uint32_t ic = col / 3u;
            int32_t dt = static_cast<int32_t>(col - ic * 3u);
            int32_t ti = t_base + dt;
            if (ti >= 0 && ti < T_in) {
                v = src[static_cast<uint64_t>(ti) * in_ch + ic];
            }
        }
        out[obase + col] = v;
    }
}

// 1D Whisper positional embedding add (`x[t, d] += bf16(pos_embed[t, d])`).
//     Grid: (MAX_CNN, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void k_mc_apm_pos_add(
    float *__restrict__ x,
    const uint16_t *__restrict__ pos_embed,
    const uint32_t *__restrict__ t_cnn_ptr,
    uint32_t dim
) {
    uint32_t t = blockIdx.x;
    if (t >= *t_cnn_ptr) return;
    uint64_t base = static_cast<uint64_t>(t) * dim;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        x[base + d] += bf16_to_f32(__ldg(pos_embed + base + d));
    }
}

// Whisper-medium BF16 Tensor Core FlashAttention with 50-frame (1 s) block-causal chunk mask.
//     16 heads x head_dim=64, hidden=1024, qkv_stride=3072, scale=0.125f.
//     Grid: (MAX_CNN.div_ceil(64), 16, 1), Block: (128, 1, 1) — 23.5 KiB SMEM.
extern "C" __global__ void k_mc_apm_flash_attn(
    float *__restrict__ out,
    const float *__restrict__ qkv,
    const uint32_t *__restrict__ t_cnn_ptr,
    uint32_t chunk_size
) {
    uint32_t N = *t_cnn_ptr;
    uint32_t q_base = blockIdx.x * 64u;
    if (q_base >= N) return;

    uint32_t h = blockIdx.y; // 0..15
    uint32_t tid = threadIdx.x;
    uint32_t w = tid >> 5;   // 0..3
    uint32_t lane = tid & 31u;
    uint32_t grp = lane >> 2;
    uint32_t t4 = lane & 3u;
    uint32_t h_off = h * 64u;

    __shared__ uint16_t s_Q[64][72];   //  9,216 B
    __shared__ uint16_t s_K[32][72];   //  4,608 B
    __shared__ uint16_t s_Vt[64][40];  //  5,120 B
    __shared__ uint16_t s_P[64][40];   //  5,120 B -> 24,064 B (23.5 KiB)

    for (uint32_t idx = tid; idx < 64u * 64u; idx += 128u) {
        uint32_t qw = idx >> 6;
        uint32_t d = idx & 63u;
        uint32_t qi = q_base + qw;
        s_Q[qw][d] = (qi < N) ? f32_to_bf16(qkv[static_cast<uint64_t>(qi) * 3072u + h_off + d]) : 0u;
    }
    __syncthreads();

    uint32_t wr0 = w * 16u + grp;
    uint32_t wr1 = wr0 + 8u;
    uint32_t qr0 = q_base + wr0;
    uint32_t qr1 = q_base + wr1;

    uint32_t q_last = (q_base + 63u < N) ? (q_base + 63u) : (N - 1u);
    uint32_t tile_k_end = N;
    uint32_t lim0 = (qr0 < N) ? N : 0u;
    uint32_t lim1 = (qr1 < N) ? N : 0u;
    if (chunk_size > 0u) {
        uint32_t te = ((q_last / chunk_size) + 1u) * chunk_size;
        if (te < tile_k_end) tile_k_end = te;
        if (qr0 < N) {
            uint32_t l = ((qr0 / chunk_size) + 1u) * chunk_size;
            if (l < lim0) lim0 = l;
        }
        if (qr1 < N) {
            uint32_t l = ((qr1 / chunk_size) + 1u) * chunk_size;
            if (l < lim1) lim1 = l;
        }
    }

    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;
    float o_acc[8][4];
    #pragma unroll
    for (int di = 0; di < 8; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f;
        o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }

    #pragma unroll 1
    for (uint32_t k_tile = 0u; k_tile < tile_k_end; k_tile += 32u) {
        uint32_t tile_len = ((tile_k_end - k_tile) < 32u) ? (tile_k_end - k_tile) : 32u;

        for (uint32_t idx = tid; idx < 32u * 64u; idx += 128u) {
            uint32_t tk = idx >> 6;
            uint32_t d = idx & 63u;
            if (tk < tile_len) {
                uint32_t ki = k_tile + tk;
                uint64_t kbase = static_cast<uint64_t>(ki) * 3072u + h_off + d;
                s_K[tk][d] = f32_to_bf16(qkv[kbase + 1024u]);
                s_Vt[d][tk] = f32_to_bf16(qkv[kbase + 2048u]);
            } else {
                s_K[tk][d] = 0u;
                s_Vt[d][tk] = 0u;
            }
        }
        __syncthreads();

        float s_acc[4][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f;
            s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 64u; ks += 16u) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_Q[wr0][ks + t4 * 2u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_Q[wr1][ks + t4 * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_Q[wr0][ks + 8u + t4 * 2u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_Q[wr1][ks + 8u + t4 * 2u]);
            #pragma unroll
            for (uint32_t ni = 0u; ni < 4u; ++ni) {
                uint32_t nr = ni * 8u + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_K[nr][ks + t4 * 2u]);
                uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_K[nr][ks + 8u + t4 * 2u]);
                sm120_mma_m16n8k16_bf16(s_acc[ni][0], s_acc[ni][1], s_acc[ni][2], s_acc[ni][3], a0, a1, a2, a3, b0, b1);
            }
        }

        float rmax0 = -1e30f;
        float rmax1 = -1e30f;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c0 = ni * 8u + t4 * 2u;
            uint32_t c1 = c0 + 1u;
            uint32_t k0 = k_tile + c0;
            uint32_t k1 = k_tile + c1;
            s_acc[ni][0] = (k0 < lim0) ? (s_acc[ni][0] * 0.125f) : -1e30f;
            s_acc[ni][1] = (k1 < lim0) ? (s_acc[ni][1] * 0.125f) : -1e30f;
            s_acc[ni][2] = (k0 < lim1) ? (s_acc[ni][2] * 0.125f) : -1e30f;
            s_acc[ni][3] = (k1 < lim1) ? (s_acc[ni][3] * 0.125f) : -1e30f;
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
            float alpha0 = __expf(m0 - m0_new);
            l0 *= alpha0;
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                o_acc[di][0] *= alpha0;
                o_acc[di][1] *= alpha0;
            }
        }
        if (m1 > -1e29f && m1_new > m1) {
            float alpha1 = __expf(m1 - m1_new);
            l1 *= alpha1;
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                o_acc[di][2] *= alpha1;
                o_acc[di][3] *= alpha1;
            }
        }

        float sm0 = (m0_new > -1e29f) ? m0_new : 1e30f;
        float sm1 = (m1_new > -1e29f) ? m1_new : 1e30f;
        float lsum0 = 0.0f;
        float lsum1 = 0.0f;
        #pragma unroll
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            uint32_t c0 = ni * 8u + t4 * 2u;
            uint32_t c1 = c0 + 1u;
            uint32_t k0 = k_tile + c0;
            uint32_t k1 = k_tile + c1;
            float p00 = (k0 < lim0) ? __expf(s_acc[ni][0] - sm0) : 0.0f;
            float p01 = (k1 < lim0) ? __expf(s_acc[ni][1] - sm0) : 0.0f;
            float p10 = (k0 < lim1) ? __expf(s_acc[ni][2] - sm1) : 0.0f;
            float p11 = (k1 < lim1) ? __expf(s_acc[ni][3] - sm1) : 0.0f;
            lsum0 += p00 + p01;
            lsum1 += p10 + p11;
            *reinterpret_cast<uint32_t *>(&s_P[wr0][c0]) = mc_pack_f32x2_bf16(p00, p01);
            *reinterpret_cast<uint32_t *>(&s_P[wr1][c0]) = mc_pack_f32x2_bf16(p10, p11);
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

        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            uint32_t a0 = *reinterpret_cast<const uint32_t *>(&s_P[wr0][ks + t4 * 2u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t *>(&s_P[wr1][ks + t4 * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t *>(&s_P[wr0][ks + 8u + t4 * 2u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t *>(&s_P[wr1][ks + 8u + t4 * 2u]);
            #pragma unroll
            for (uint32_t di = 0u; di < 8u; ++di) {
                uint32_t dr = di * 8u + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t *>(&s_Vt[dr][ks + t4 * 2u]);
                uint32_t b1 = *reinterpret_cast<const uint32_t *>(&s_Vt[dr][ks + 8u + t4 * 2u]);
                sm120_mma_m16n8k16_bf16(o_acc[di][0], o_acc[di][1], o_acc[di][2], o_acc[di][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    float inv_l0 = 1.0f / fmaxf(l0, 1e-12f);
    float inv_l1 = 1.0f / fmaxf(l1, 1e-12f);
    #pragma unroll
    for (uint32_t di = 0u; di < 8u; ++di) {
        uint32_t d0 = di * 8u + t4 * 2u;
        uint32_t d1 = d0 + 1u;
        if (qr0 < N) {
            uint64_t ob0 = static_cast<uint64_t>(qr0) * 1024u + h_off;
            out[ob0 + d0] = o_acc[di][0] * inv_l0;
            out[ob0 + d1] = o_acc[di][1] * inv_l0;
        }
        if (qr1 < N) {
            uint64_t ob1 = static_cast<uint64_t>(qr1) * 1024u + h_off;
            out[ob1 + d0] = o_acc[di][2] * inv_l1;
            out[ob1 + d1] = o_acc[di][3] * inv_l1;
        }
    }
}

// Fused AvgPool1d(kernel=5, stride=5) + F32 -> BF16 pack for projected audio tokens.
//     Grid: (MAX_OUT, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void k_mc_apm_avgpool5_bf16(
    uint16_t *__restrict__ out_bf16,
    const float *__restrict__ in_f32,
    const uint32_t *__restrict__ t_out_ptr,
    uint32_t dim
) {
    uint32_t o = blockIdx.x;
    if (o >= *t_out_ptr) return;
    uint64_t base0 = static_cast<uint64_t>(o * 5u) * dim;
    uint64_t ob = static_cast<uint64_t>(o) * dim;
    for (uint32_t d = threadIdx.x; d < dim; d += 256u) {
        float s = in_f32[base0 + 0u * dim + d]
                + in_f32[base0 + 1u * dim + d]
                + in_f32[base0 + 2u * dim + d]
                + in_f32[base0 + 3u * dim + d]
                + in_f32[base0 + 4u * dim + d];
        out_bf16[ob + d] = f32_to_bf16(s * 0.2f);
    }
}
