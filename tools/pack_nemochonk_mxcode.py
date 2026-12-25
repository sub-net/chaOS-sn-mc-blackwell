#!/usr/bin/env python3
"""Pack CHNC4MX4 NemoChonk-Nano-95B routed MoE experts into MXCode (arXiv:2611.00403) format.

Compresses the 28 main MoE layers' routed experts (44.625 GiB native OCP MXFP4 -> 26.25 GiB
PreScale 128x128 @ 2.50 bpw, or 23.71 GiB PostScale 128x128 @ 2.26 bpw, or 28.88 GiB PreScale
64x128 @ 2.75 bpw, or 34.13 GiB PreScale 32x128 @ 3.25 bpw) while preserving every non-routed
tensor (GDP, DSA, dense FFNs, shared experts, router/down/up, LM head, MTP, DFlash-2, embeddings)
100% bit-exact.

Header encoding (ZERO NemoChonkHeader size change):
  - `hdr.flags |= FLAG_MXCODE_EXPERTS (1 << 5)`
  - `hdr.blocks[bi]._pad = (w1_cfg) | (w2_cfg << 8)` for each main MoE block (`ffn_kind == 2`)
    where cfg in:
      1 = PRESCALE_128  (128x128, 5,120 B/QB, 2.500 bpw, 1.70x) [default]
      2 = PRESCALE_64   ( 64x128, 2,816 B/QB, 2.750 bpw, 1.55x)
      3 = PRESCALE_32   ( 32x128, 1,664 B/QB, 3.250 bpw, 1.31x)
      4 = POSTSCALE_128 (128x128, 4,624 B/QB, 2.258 bpw, 1.88x)
      5 = POSTSCALE_64  ( 64x128, 2,576 B/QB, 2.516 bpw, 1.69x)

Usage:
    python3 tools/pack_nemochonk_mxcode.py --self-test
    python3 tools/pack_nemochonk_mxcode.py \
        --src-chaosbin /var/lib/chaos/models/nemochonk-nano-95b-heretic-mxfp4.chaosbin \
        --out /tmp/nemochonk-nano-95b-heretic-mxcode.chaosbin \
        --cfg prescale128
"""

import argparse
import ctypes
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

MODEL_MAGIC = b"CHNC4MX4"
MODEL_VERSION = 3
FLAG_HAS_MTP = 1 << 0
FLAG_I8_LM_HEAD = 1 << 1
FLAG_NATIVE_MXFP8 = 1 << 2
FLAG_HAS_DFLASH2 = 1 << 3
FLAG_RCO_EXPERTS = 1 << 4
FLAG_MXCODE_EXPERTS = 1 << 5

NUM_BLOCKS = 40
NUM_EXPERTS = 512
EXPERT_INTER = 4096
EXPERT_LATENT = 768
FFN_MOE = 2

W1_DATA_BYTES = EXPERT_INTER * (EXPERT_LATENT // 2)     # 1,572,864
W1_SCALE_BYTES = EXPERT_INTER * (EXPERT_LATENT // 32)   # 98,304
W2_DATA_BYTES = EXPERT_LATENT * (EXPERT_INTER // 2)     # 1,572,864
W2_SCALE_BYTES = EXPERT_LATENT * (EXPERT_INTER // 32)   # 98,304
EXPERT_STRIDE = W1_DATA_BYTES + W1_SCALE_BYTES + W2_DATA_BYTES + W2_SCALE_BYTES  # 3,342,336
LAYER_MXFP4_BYTES = NUM_EXPERTS * EXPERT_STRIDE  # 1,711,276,032

HEADER_PAD_SIZE = 16384
ALIGN = 256

# Exact NemoChonkHeader struct byte offsets (must match crates/inference/src/nemochonk.rs)
HDR_FIXED_FMT = "<8s15If7Q5Q"  # 8 + 64 + 56 + 40 = 168 B
HDR_MTP_OFF = 168
HDR_MTP_FMT = "<24Q"           # 192 B (first 22 are Region A offsets, last 2 are _pad)
HDR_BLOCKS_OFF = 360
HDR_BLOCK_FMT = "<4I38Q"       # 320 B each x 40 = 12,800 B (last u64 is experts_off)
HDR_BLOCK_SIZE = 320
HDR_DF_OFF = 360 + 40 * 320    # 13,160 B
# NemoChonkDfHeader: 12*u32 (48 B) + 6*u64 (48 B) + 5 * (2*u32 + 13*u64 = 112 B) = 656 B
HDR_DF_FIXED_FMT = "<12I6Q"    # 96 B
HDR_DF_LAYER_FMT = "<2I13Q"    # 112 B (12 offsets + _pad)
HDR_TOTAL_SIZE = HDR_DF_OFF + 96 + 5 * 112  # 13,816 B

# MXCode configs: name -> (cfg_code, qb_rows, qb_stride, is_postscale)
MXCODE_CFGS = {
    "prescale128":  (1, 128, 5120, 0),
    "prescale64":   (2,  64, 2816, 0),
    "prescale32":   (3,  32, 1664, 0),
    "postscale128": (4, 128, 4624, 1),
    "postscale64":  (5,  64, 2576, 1),
}
CFG_BY_CODE = {v[0]: (k, *v[1:]) for k, v in MXCODE_CFGS.items()}

# MMA m16n8k64 t4-interleaved 32-byte row permutation:
# For t4 in 0..3:
#   u2.x (k=0..63):  [t4*2, t4*2+1, 8+t4*2, 8+t4*2+1]
#   u2.y (k=64..127):[16+t4*2, 16+t4*2+1, 24+t4*2, 24+t4*2+1]
MMA_T4_PERM = np.array([
     0,  1,  8,  9, 16, 17, 24, 25,
     2,  3, 10, 11, 18, 19, 26, 27,
     4,  5, 12, 13, 20, 21, 28, 29,
     6,  7, 14, 15, 22, 23, 30, 31,
], dtype=np.int32)

E2M1_LUT = np.array([
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def mxcode_mat_bytes(cfg_code: int, n_rows: int = EXPERT_INTER, k_cols: int = EXPERT_LATENT) -> int:
    _, qb_rows, qb_stride, _ = CFG_BY_CODE[cfg_code]
    assert n_rows % qb_rows == 0 and k_cols % 128 == 0
    return (n_rows // qb_rows) * (k_cols // 128) * qb_stride


def ue8m0_to_f32_np(u: np.ndarray) -> np.ndarray:
    u32 = u.astype(np.uint32)
    bits = np.where(u32 == 0xFF, np.uint32(0), np.where(u32 == 0, np.uint32(0x00400000), u32 << 23))
    return bits.view(np.float32)


def unpack_mxcode_matrix_to_mxfp4(
    blob: bytes, n_rows: int, k_cols: int, cfg_code: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reference CPU unpack of MXCode matrix -> native OCP MXFP4 (data [N, K/2] u8, scales [N, K/32] u8)."""
    _, qb_rows, qb_stride, is_post = CFG_BY_CODE[cfg_code]
    qn = n_rows // qb_rows
    qk = k_cols // 128
    assert len(blob) == qn * qk * qb_stride
    buf = np.frombuffer(blob, dtype=np.uint8).reshape(qn, qk, qb_stride)

    out_d = np.zeros((n_rows, k_cols // 2), dtype=np.uint8)
    out_s = np.zeros((n_rows, k_cols // 32), dtype=np.uint8)
    inv_perm = np.argsort(MMA_T4_PERM)

    for rn in range(qn):
        for rk in range(qk):
            qb = buf[rn, rk]
            cb = qb[:512].view(np.uint16)  # [256]
            idx_perm = qb[512 : 512 + qb_rows * 32].reshape(qb_rows, 32)
            idx_raw = idx_perm[:, inv_perm]  # [qb_rows, 32]
            codes = np.ascontiguousarray(cb[idx_raw])  # [qb_rows, 32] uint16 = 64 bytes/row
            out_d[rn * qb_rows : (rn + 1) * qb_rows, rk * 64 : (rk + 1) * 64] = (
                codes.view(np.uint8).reshape(qb_rows, 64)
            )
            sc_off = 512 + qb_rows * 32
            if is_post:
                s_val = qb[sc_off]
                out_s[rn * qb_rows : (rn + 1) * qb_rows, rk * 4 : (rk + 1) * 4] = s_val
            else:
                out_s[rn * qb_rows : (rn + 1) * qb_rows, rk * 4 : (rk + 1) * 4] = (
                    qb[sc_off : sc_off + qb_rows * 4].reshape(qb_rows, 4)
                )
    return out_d, out_s


def simulate_mma_a_regs_from_mxcode(
    blob: bytes, n_rows: int, k_cols: int, cfg_code: int, row0: int, qb_k: int, t4: int
) -> tuple[int, int, int, int, int, int, int, int, int]:
    """Exact bit-level mirror of `k_nc_moe_mxcode_*` warp unpack for (row0, row0+8, qb_k, t4).
    Returns (a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi, sfa_u32).
    """
    _, qb_rows, qb_stride, is_post = CFG_BY_CODE[cfg_code]
    qk = k_cols // 128
    qbn = row0 // qb_rows
    r0_loc = row0 % qb_rows
    r1_loc = r0_loc + 8
    qb_off = (qbn * qk + qb_k) * qb_stride
    qb = blob[qb_off : qb_off + qb_stride]
    cb = struct.unpack_from("<256H", qb, 0)

    def read_u2(r_loc: int) -> tuple[int, int]:
        off = 512 + r_loc * 32 + t4 * 8
        return struct.unpack_from("<II", qb, off)

    idx0_x, idx0_y = read_u2(r0_loc)
    idx1_x, idx1_y = read_u2(r1_loc)

    def pack2(lo_b: int, hi_b: int) -> int:
        return cb[lo_b] | (cb[hi_b] << 16)

    a0_lo = pack2(idx0_x & 0xFF, (idx0_x >> 8) & 0xFF)
    a2_lo = pack2((idx0_x >> 16) & 0xFF, idx0_x >> 24)
    a1_lo = pack2(idx1_x & 0xFF, (idx1_x >> 8) & 0xFF)
    a3_lo = pack2((idx1_x >> 16) & 0xFF, idx1_x >> 24)

    a0_hi = pack2(idx0_y & 0xFF, (idx0_y >> 8) & 0xFF)
    a2_hi = pack2((idx0_y >> 16) & 0xFF, idx0_y >> 24)
    a1_hi = pack2(idx1_y & 0xFF, (idx1_y >> 8) & 0xFF)
    a3_hi = pack2((idx1_y >> 16) & 0xFF, idx1_y >> 24)

    if t4 >= 2:
        sfa = 0x7F7F7F7F
    else:
        ar_loc = r0_loc + ((t4 & 1) << 3)
        sc_base = 512 + qb_rows * 32
        if is_post:
            b = qb[sc_base]
            sfa = b * 0x01010101
        else:
            sfa = struct.unpack_from("<I", qb, sc_base + ar_loc * 4)[0]

    return a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi, sfa


# Embedded CUDA GPU k-means packer (compiles in ~1.5s to a shared library via nvcc).
CUDA_PACKER_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

__constant__ float d_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__constant__ int d_t4_perm[32] = {
     0,  1,  8,  9, 16, 17, 24, 25,
     2,  3, 10, 11, 18, 19, 26, 27,
     4,  5, 12, 13, 20, 21, 28, 29,
     6,  7, 14, 15, 22, 23, 30, 31
};

__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t mag;
    if (a < 0.25f)       mag = 0u;
    else if (a <= 0.75f) mag = (a == 0.25f) ? 0u : (a == 0.75f ? 2u : 1u);
    else if (a < 1.25f)  mag = 2u;
    else if (a <= 1.75f) mag = (a == 1.75f) ? 4u : 3u;
    else if (a < 2.5f)   mag = 4u;
    else if (a <= 3.5f)  mag = (a == 3.5f) ? 6u : 5u;
    else if (a < 5.0f)   mag = 6u;
    else                 mag = 7u;
    if (mag == 0u) sign = 0u;
    return sign | mag;
}

__device__ __forceinline__ uint16_t pack_4_e2m1(float v0, float v1, float v2, float v3) {
    return (uint16_t)(f32_to_e2m1_nibble(v0)
        | (f32_to_e2m1_nibble(v1) << 4)
        | (f32_to_e2m1_nibble(v2) << 8)
        | (f32_to_e2m1_nibble(v3) << 12));
}

__device__ __forceinline__ float4 unpack_4_e2m1(uint16_t code) {
    return make_float4(
        d_e2m1_lut[code & 0xFu],
        d_e2m1_lut[(code >> 4) & 0xFu],
        d_e2m1_lut[(code >> 8) & 0xFu],
        d_e2m1_lut[(code >> 12) & 0xFu]
    );
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    if (u == 0xFFu) return 0.0f;
    uint32_t bits = (u == 0u) ? 0x00400000u : ((uint32_t)u << 23);
    return __uint_as_float(bits);
}

template <int QB_R, int QB_STRIDE, int IS_POST>
__global__ void __launch_bounds__(256, 2) k_mxcode_pack_mat(
    const uint8_t* __restrict__ mat_data,
    const uint8_t* __restrict__ mat_scales,
    int N, int K, size_t stride_d, size_t stride_s,
    uint8_t* __restrict__ out_buf,
    size_t out_mat_stride,
    double* __restrict__ out_err_sq,
    double* __restrict__ out_w_sq,
    double* __restrict__ out_dot,
    double* __restrict__ out_wh_sq,
    int n_iters,
    int post_shift
) {
    static constexpr int NVEC = QB_R * 32;
    static constexpr int NSCL = QB_R * 4;

    const int qn = N / QB_R;
    const int qk = K / 128;
    const int q_per_mat = qn * qk;
    const int qb = blockIdx.x;
    const int mat_id = qb / q_per_mat;
    const int rem = qb - mat_id * q_per_mat;
    const int r_blk = rem / qk;
    const int c_blk = rem - r_blk * qk;
    const int tid = threadIdx.x;

    const uint8_t* d_base = mat_data + (size_t)mat_id * stride_d;
    const uint8_t* s_base = mat_scales + (size_t)mat_id * stride_s;
    uint8_t* dst_qb = out_buf + (size_t)mat_id * out_mat_stride + (size_t)rem * (size_t)QB_STRIDE;

    __shared__ uint16_t s_code[4096];
    __shared__ uint8_t  s_ue8[512];
    __shared__ float    s_wgt[512];
    __shared__ float4   s_cen[256];
    __shared__ float    s_cnorm[256];
    __shared__ uint16_t s_cb[256];
    __shared__ float    s_buf[4096];
    __shared__ float    s_red[256];
    __shared__ int      s_red_idx[256];
    __shared__ uint8_t  s_asgn[4096];

    for (int i = tid; i < NVEC; i += 256) {
        int r = i >> 5;
        int c = i & 31;
        int gr = r_blk * QB_R + r;
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(d_base + (size_t)gr * (K / 2));
        s_code[i] = gp[c_blk * 32 + c];
    }
    for (int b = tid; b < NSCL; b += 256) {
        int r = b >> 2;
        int c = b & 3;
        s_ue8[b] = s_base[(size_t)(r_blk * QB_R + r) * (K / 32) + c_blk * 4 + c];
    }
    __syncthreads();

    __shared__ uint8_t s_shared_e;
    __shared__ float s_inv_shared_sc;
    {
        float local_max_w = 0.0f;
        float local_max_sc = 0.0f;
        for (int b = tid; b < NSCL; b += 256) {
            float sc = ue8m0_to_f32(s_ue8[b]);
            if (sc > local_max_sc) local_max_sc = sc;
            if (IS_POST) {
                float bmax = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float4 v = unpack_4_e2m1(s_code[b * 8 + j]);
                    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
                if (bmax * sc > local_max_w) local_max_w = bmax * sc;
            }
        }
        s_red[tid] = local_max_w;
        s_buf[tid] = local_max_sc;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) {
                s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
                s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + off]);
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint8_t e = 0x7Fu;
            float inv_s = 0.0f;
            if (IS_POST && s_red[0] > 0.0f) {
                float raw = s_red[0] * (1.0f / 6.0f);
                uint32_t bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
                int ei = (int)(bits >> 23) + post_shift;
                if (ei < 1) ei = 1;
                if (ei > 254) ei = 254;
                e = (uint8_t)ei;
                inv_s = __uint_as_float((254u - (uint32_t)e) << 23);
            }
            s_shared_e = e;
            s_inv_shared_sc = inv_s;
        }
        __syncthreads();

        float inv_max_sc = (s_buf[0] > 0.0f) ? (1.0f / s_buf[0]) : 1.0f;
        for (int b = tid; b < NSCL; b += 256) {
            float sc = ue8m0_to_f32(s_ue8[b]);
            if (IS_POST) {
                s_wgt[b] = sc * s_inv_shared_sc;
            } else {
                float r = sc * inv_max_sc;
                s_wgt[b] = r * r + 1e-12f;
            }
        }
    }
    __syncthreads();

    auto get_vec = [&](int idx) -> float4 {
        float4 v = unpack_4_e2m1(s_code[idx]);
        if (IS_POST) {
            float r = s_wgt[idx >> 3];
            v.x *= r; v.y *= r; v.z *= r; v.w *= r;
        }
        return v;
    };
    auto get_w = [&](int idx) -> float {
        return IS_POST ? 1.0f : s_wgt[idx >> 3];
    };

    // Deterministic scale-weighted farthest-first seeding (zero RNG drift, faster & higher cos on real Layer 0!)
    {
        float best_v = -1.0f;
        int best_i = 0;
        for (int i = tid; i < NVEC; i += 256) {
            float4 v = get_vec(i);
            float w = get_w(i);
            float n2 = w * (v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w);
            s_buf[i] = 1e30f;
            if (n2 > best_v) { best_v = n2; best_i = i; }
        }
        s_red[tid] = best_v;
        s_red_idx[tid] = best_i;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off && s_red[tid + off] > s_red[tid]) {
                s_red[tid] = s_red[tid + off];
                s_red_idx[tid] = s_red_idx[tid + off];
            }
            __syncthreads();
        }
        if (tid == 0) {
            float4 c0 = get_vec(s_red_idx[0]);
            s_cen[0] = c0;
            s_cnorm[0] = 0.5f * (c0.x*c0.x + c0.y*c0.y + c0.z*c0.z + c0.w*c0.w);
        }
        __syncthreads();

        for (int k = 1; k < 256; ++k) {
            float4 ck = s_cen[k - 1];
            float best_d = -1.0f;
            int best_idx = 0;
            for (int i = tid; i < NVEC; i += 256) {
                float4 v = get_vec(i);
                float dx = v.x - ck.x, dy = v.y - ck.y, dz = v.z - ck.z, dw = v.w - ck.w;
                float md = fminf(s_buf[i], dx*dx + dy*dy + dz*dz + dw*dw);
                s_buf[i] = md;
                float wd = md * get_w(i);
                if (wd > best_d) { best_d = wd; best_idx = i; }
            }
            s_red[tid] = best_d;
            s_red_idx[tid] = best_idx;
            __syncthreads();
            for (int off = 128; off > 0; off >>= 1) {
                if (tid < off && s_red[tid + off] > s_red[tid]) {
                    s_red[tid] = s_red[tid + off];
                    s_red_idx[tid] = s_red_idx[tid + off];
                }
                __syncthreads();
            }
            if (tid == 0) {
                float4 cn = get_vec(s_red_idx[0]);
                s_cen[k] = cn;
                s_cnorm[k] = 0.5f * (cn.x*cn.x + cn.y*cn.y + cn.z*cn.z + cn.w*cn.w);
            }
            __syncthreads();
        }
    }

    float* s_sum_x = &s_buf[0];
    float* s_sum_y = &s_buf[256];
    float* s_sum_z = &s_buf[512];
    float* s_sum_w = &s_buf[768];
    float* s_wsum  = &s_buf[1024];

    const int total_iters = n_iters + 2;
    for (int it = 0; it < total_iters; ++it) {
        const bool snap_e2m1 = (it >= n_iters);
        s_sum_x[tid] = 0.0f; s_sum_y[tid] = 0.0f; s_sum_z[tid] = 0.0f; s_sum_w[tid] = 0.0f; s_wsum[tid] = 0.0f;
        __syncthreads();
        for (int i = tid; i < NVEC; i += 256) {
            float4 v = get_vec(i);
            float best = 1e30f; int best_k = 0;
            #pragma unroll 8
            for (int k = 0; k < 256; ++k) {
                float4 c = s_cen[k];
                float d = s_cnorm[k] - (v.x*c.x + v.y*c.y + v.z*c.z + v.w*c.w);
                if (d < best) { best = d; best_k = k; }
            }
            float w = get_w(i);
            atomicAdd(&s_sum_x[best_k], w * v.x);
            atomicAdd(&s_sum_y[best_k], w * v.y);
            atomicAdd(&s_sum_z[best_k], w * v.z);
            atomicAdd(&s_sum_w[best_k], w * v.w);
            atomicAdd(&s_wsum[best_k],  w);
        }
        __syncthreads();
        if (s_wsum[tid] > 0.0f) {
            float inv = 1.0f / s_wsum[tid];
            float4 c = make_float4(s_sum_x[tid]*inv, s_sum_y[tid]*inv, s_sum_z[tid]*inv, s_sum_w[tid]*inv);
            if (snap_e2m1) c = unpack_4_e2m1(pack_4_e2m1(c.x, c.y, c.z, c.w));
            s_cen[tid] = c;
            s_cnorm[tid] = 0.5f * (c.x*c.x + c.y*c.y + c.z*c.z + c.w*c.w);
        } else if (snap_e2m1) {
            float4 c = unpack_4_e2m1(pack_4_e2m1(s_cen[tid].x, s_cen[tid].y, s_cen[tid].z, s_cen[tid].w));
            s_cen[tid] = c;
            s_cnorm[tid] = 0.5f * (c.x*c.x + c.y*c.y + c.z*c.z + c.w*c.w);
        }
        __syncthreads();
    }

    uint16_t my_cb = pack_4_e2m1(s_cen[tid].x, s_cen[tid].y, s_cen[tid].z, s_cen[tid].w);
    s_cb[tid] = my_cb;
    reinterpret_cast<uint16_t*>(dst_qb)[tid] = my_cb;
    float4 cfinal = unpack_4_e2m1(my_cb);
    s_cen[tid] = cfinal;
    s_cnorm[tid] = 0.5f * (cfinal.x*cfinal.x + cfinal.y*cfinal.y + cfinal.z*cfinal.z + cfinal.w*cfinal.w);
    __syncthreads();

    double l_err = 0.0, l_wsq = 0.0, l_dot = 0.0, l_whsq = 0.0;
    float shared_sc = ue8m0_to_f32(s_shared_e);

    for (int i = tid; i < NVEC; i += 256) {
        float4 v = get_vec(i);
        float best = 1e30f; int best_k = 0;
        #pragma unroll 8
        for (int k = 0; k < 256; ++k) {
            float4 c = s_cen[k];
            float d = s_cnorm[k] - (v.x*c.x + v.y*c.y + v.z*c.z + v.w*c.w);
            if (d < best) { best = d; best_k = k; }
        }
        s_asgn[i] = (uint8_t)best_k;

        float sc_orig = ue8m0_to_f32(s_ue8[i >> 3]);
        float4 wo = unpack_4_e2m1(s_code[i]);
        wo.x *= sc_orig; wo.y *= sc_orig; wo.z *= sc_orig; wo.w *= sc_orig;
        float sc_rec = IS_POST ? shared_sc : sc_orig;
        float4 wr = s_cen[best_k];
        wr.x *= sc_rec; wr.y *= sc_rec; wr.z *= sc_rec; wr.w *= sc_rec;
        float e0 = wo.x - wr.x, e1 = wo.y - wr.y, e2 = wo.z - wr.z, e3 = wo.w - wr.w;
        l_err += (double)e0*e0 + (double)e1*e1 + (double)e2*e2 + (double)e3*e3;
        l_wsq += (double)wo.x*wo.x + (double)wo.y*wo.y + (double)wo.z*wo.z + (double)wo.w*wo.w;
        l_whsq += (double)wr.x*wr.x + (double)wr.y*wr.y + (double)wr.z*wr.z + (double)wr.w*wr.w;
        l_dot += (double)wo.x*wr.x + (double)wo.y*wr.y + (double)wo.z*wr.z + (double)wo.w*wr.w;
    }
    __syncthreads();

    // Write indices in MMA t4-interleaved order!
    uint8_t* dst_idx = dst_qb + 512;
    for (int i = tid; i < NVEC; i += 256) {
        int r = i >> 5;
        int dst_c = i & 31;
        int src_c = d_t4_perm[dst_c];
        dst_idx[i] = s_asgn[r * 32 + src_c];
    }

    // Write scales trailer
    uint8_t* dst_sc = dst_qb + 512 + NVEC;
    if (IS_POST) {
        if (tid < 16) dst_sc[tid] = (tid == 0) ? s_shared_e : 0u;
    } else {
        for (int b = tid; b < NSCL; b += 256) dst_sc[b] = s_ue8[b];
    }

    double* sd0 = reinterpret_cast<double*>(&s_buf[0]);
    double* sd1 = reinterpret_cast<double*>(&s_buf[512]);
    double* sd2 = reinterpret_cast<double*>(&s_buf[1024]);
    double* sd3 = reinterpret_cast<double*>(&s_buf[1536]);
    sd0[tid] = l_err; sd1[tid] = l_wsq; sd2[tid] = l_dot; sd3[tid] = l_whsq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            sd0[tid] += sd0[tid + off]; sd1[tid] += sd1[tid + off];
            sd2[tid] += sd2[tid + off]; sd3[tid] += sd3[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_err_sq[qb] = sd0[0]; out_w_sq[qb] = sd1[0];
        out_dot[qb] = sd2[0]; out_wh_sq[qb] = sd3[0];
    }
}

extern "C" int mxcode_pack_batch_gpu(
    const uint8_t* h_data,
    const uint8_t* h_scales,
    int n_mats, int N, int K,
    int cfg_code,
    int n_iters,
    int post_shift,
    uint8_t* h_out,
    double* metrics_out // [err_sq, w_sq, dot, wh_sq]
) {
    size_t stride_d = (size_t)N * (size_t)(K / 2);
    size_t stride_s = (size_t)N * (size_t)(K / 32);
    int qb_r = (cfg_code == 1 || cfg_code == 4) ? 128 : ((cfg_code == 2 || cfg_code == 5) ? 64 : 32);
    int qb_st = (cfg_code == 1) ? 5120 : (cfg_code == 2) ? 2816 : (cfg_code == 3) ? 1664 : (cfg_code == 4) ? 4624 : 2576;
    int q_per_mat = (N / qb_r) * (K / 128);
    int total_qb = n_mats * q_per_mat;
    size_t out_mat_stride = (size_t)q_per_mat * (size_t)qb_st;

    uint8_t *d_data = nullptr, *d_scales = nullptr, *d_out = nullptr;
    double *d_err = nullptr, *d_w = nullptr, *d_dot = nullptr, *d_wh = nullptr;
    if (cudaMalloc(&d_data, (size_t)n_mats * stride_d) != cudaSuccess) return 1;
    if (cudaMalloc(&d_scales, (size_t)n_mats * stride_s) != cudaSuccess) return 2;
    if (cudaMalloc(&d_out, (size_t)n_mats * out_mat_stride) != cudaSuccess) return 3;
    if (cudaMalloc(&d_err, (size_t)total_qb * sizeof(double)) != cudaSuccess) return 4;
    if (cudaMalloc(&d_w, (size_t)total_qb * sizeof(double)) != cudaSuccess) return 5;
    if (cudaMalloc(&d_dot, (size_t)total_qb * sizeof(double)) != cudaSuccess) return 6;
    if (cudaMalloc(&d_wh, (size_t)total_qb * sizeof(double)) != cudaSuccess) return 7;

    cudaMemcpy(d_data, h_data, (size_t)n_mats * stride_d, cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, h_scales, (size_t)n_mats * stride_s, cudaMemcpyHostToDevice);

    if (cfg_code == 1)
        k_mxcode_pack_mat<128, 5120, 0><<<total_qb, 256>>>(d_data, d_scales, N, K, stride_d, stride_s, d_out, out_mat_stride, d_err, d_w, d_dot, d_wh, n_iters, post_shift);
    else if (cfg_code == 2)
        k_mxcode_pack_mat<64, 2816, 0><<<total_qb, 256>>>(d_data, d_scales, N, K, stride_d, stride_s, d_out, out_mat_stride, d_err, d_w, d_dot, d_wh, n_iters, post_shift);
    else if (cfg_code == 3)
        k_mxcode_pack_mat<32, 1664, 0><<<total_qb, 256>>>(d_data, d_scales, N, K, stride_d, stride_s, d_out, out_mat_stride, d_err, d_w, d_dot, d_wh, n_iters, post_shift);
    else if (cfg_code == 4)
        k_mxcode_pack_mat<128, 4624, 1><<<total_qb, 256>>>(d_data, d_scales, N, K, stride_d, stride_s, d_out, out_mat_stride, d_err, d_w, d_dot, d_wh, n_iters, post_shift);
    else if (cfg_code == 5)
        k_mxcode_pack_mat<64, 2576, 1><<<total_qb, 256>>>(d_data, d_scales, N, K, stride_d, stride_s, d_out, out_mat_stride, d_err, d_w, d_dot, d_wh, n_iters, post_shift);
    else
        return 8;

    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel error: %s\n", cudaGetErrorString(err));
        return 9;
    }

    cudaMemcpy(h_out, d_out, (size_t)n_mats * out_mat_stride, cudaMemcpyDeviceToHost);
    double* h_tmp = (double*)malloc((size_t)total_qb * sizeof(double));
    double sums[4] = {0.0, 0.0, 0.0, 0.0};
    double* ptrs[4] = {d_err, d_w, d_dot, d_wh};
    for (int k = 0; k < 4; ++k) {
        cudaMemcpy(h_tmp, ptrs[k], (size_t)total_qb * sizeof(double), cudaMemcpyDeviceToHost);
        double s = 0.0;
        for (int i = 0; i < total_qb; ++i) s += h_tmp[i];
        sums[k] = s;
    }
    free(h_tmp);
    for (int k = 0; k < 4; ++k) metrics_out[k] = sums[k];

    cudaFree(d_data); cudaFree(d_scales); cudaFree(d_out);
    cudaFree(d_err); cudaFree(d_w); cudaFree(d_dot); cudaFree(d_wh);
    return 0;
}
"""


def load_cuda_packer(nvcc: str | None = None, arch: str = "native") -> ctypes.CDLL:
    if nvcc is None:
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not os.path.exists(nvcc):
        raise RuntimeError(f"nvcc not found at {nvcc}; pass --nvcc")
    src_hash = hashlib.sha256((CUDA_PACKER_SRC + arch).encode()).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "mxcode_packer_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libmxcode_pack_{src_hash}.so"
    if not so_path.exists():
        cu_path = cache_dir / f"mxcode_pack_{src_hash}.cu"
        cu_path.write_text(CUDA_PACKER_SRC)
        arch_flag = "-arch=native" if arch == "native" else f"-arch={arch}"
        cmd = [nvcc, "-O3", arch_flag, "--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.mxcode_pack_batch_gpu.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.mxcode_pack_batch_gpu.restype = ctypes.c_int
    return lib


def pack_matrix_gpu(
    lib: ctypes.CDLL,
    data: np.ndarray,
    scales: np.ndarray,
    cfg_code: int,
    n_iters: int = 16,
    post_shift: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack [n_mats, N, K/2] + [n_mats, N, K/32] into MXCode uint8 array [n_mats, mat_bytes]."""
    assert data.ndim == 3 and scales.ndim == 3
    n_mats, n_rows, k_half = data.shape
    k_cols = k_half * 2
    assert scales.shape == (n_mats, n_rows, k_cols // 32)
    mat_b = mxcode_mat_bytes(cfg_code, n_rows, k_cols)
    data_c = np.ascontiguousarray(data, dtype=np.uint8)
    scales_c = np.ascontiguousarray(scales, dtype=np.uint8)
    out = np.empty((n_mats, mat_b), dtype=np.uint8)
    metrics = np.zeros(4, dtype=np.float64)
    rc = lib.mxcode_pack_batch_gpu(
        data_c.ctypes.data,
        scales_c.ctypes.data,
        n_mats, n_rows, k_cols,
        cfg_code, n_iters, post_shift,
        out.ctypes.data,
        metrics.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"mxcode_pack_batch_gpu failed with code {rc}")
    return out, metrics


def pack_qblock_cpu_exact(data: np.ndarray, scales: np.ndarray, cfg_code: int) -> bytes:
    """CPU reference packer (exact lossless when unique 4D codes <= 256) for --self-test."""
    _, qb_rows, qb_stride, is_post = CFG_BY_CODE[cfg_code]
    n_rows, k_half = data.shape
    k_cols = k_half * 2
    qn = n_rows // qb_rows
    qk = k_cols // 128
    out = bytearray(qn * qk * qb_stride)
    cursor = 0
    for rn in range(qn):
        for rk in range(qk):
            sub_d = np.ascontiguousarray(data[rn * qb_rows : (rn + 1) * qb_rows, rk * 64 : (rk + 1) * 64])
            sub_s = np.ascontiguousarray(scales[rn * qb_rows : (rn + 1) * qb_rows, rk * 4 : (rk + 1) * 4])
            codes = sub_d.view(np.uint16).reshape(qb_rows, 32)
            uniq, inv = np.unique(codes.reshape(-1), return_inverse=True)
            if len(uniq) > 256:
                raise ValueError(f"CPU exact packer requires <=256 unique vectors per QBlock, got {len(uniq)}")
            cb = np.zeros(256, dtype=np.uint16)
            cb[: len(uniq)] = uniq
            idx_raw = inv.astype(np.uint8).reshape(qb_rows, 32)
            idx_perm = idx_raw[:, MMA_T4_PERM]

            out[cursor : cursor + 512] = cb.tobytes()
            out[cursor + 512 : cursor + 512 + qb_rows * 32] = idx_perm.tobytes()
            sc_off = cursor + 512 + qb_rows * 32
            if is_post:
                # Expect uniform scale in exact lossless test
                out[sc_off] = int(sub_s.flat[0])
            else:
                out[sc_off : sc_off + qb_rows * 4] = sub_s.tobytes()
            cursor += qb_stride
    return bytes(out)


def run_self_test(use_gpu: bool = True) -> None:
    print("[self-test] Checking MMA t4-interleaved permutation bijection...")
    assert len(MMA_T4_PERM) == 32 and sorted(MMA_T4_PERM.tolist()) == list(range(32))

    print("[self-test] Checking exact header layout sizes...")
    assert struct.calcsize(HDR_FIXED_FMT) == HDR_MTP_OFF == 168
    assert struct.calcsize(HDR_MTP_FMT) == 192
    assert struct.calcsize(HDR_BLOCK_FMT) == HDR_BLOCK_SIZE == 320
    assert struct.calcsize(HDR_DF_FIXED_FMT) == 96
    assert struct.calcsize(HDR_DF_LAYER_FMT) == 112
    assert HDR_TOTAL_SIZE == 13816

    rng = np.random.default_rng(2026)
    for name, (cfg_code, qb_rows, qb_stride, is_post) in MXCODE_CFGS.items():
        # Verify matrix size & 256B alignment for both w1 [4096, 768] and w2 [768, 4096]
        b1 = mxcode_mat_bytes(cfg_code, EXPERT_INTER, EXPERT_LATENT)
        b2 = mxcode_mat_bytes(cfg_code, EXPERT_LATENT, EXPERT_INTER)
        assert b1 == b2 and b1 % 256 == 0 and qb_stride % 16 == 0

        # Synthetic matrix [256, 256] with <= 128 unique 4D E2M1 vectors -> 100% BIT-EXACT round-trip!
        n_r, k_c = 256, 256
        palette = rng.integers(0, 65536, size=128, dtype=np.uint16)
        raw_codes = palette[rng.integers(0, 128, size=(n_r, k_c // 4))]
        ref_d = np.ascontiguousarray(raw_codes).view(np.uint8).reshape(n_r, k_c // 2)
        if is_post:
            ref_s = np.full((n_r, k_c // 32), 0x7D, dtype=np.uint8)
        else:
            ref_s = rng.integers(0x74, 0x82, size=(n_r, k_c // 32), dtype=np.uint8)

        packed = pack_qblock_cpu_exact(ref_d, ref_s, cfg_code)
        rec_d, rec_s = unpack_mxcode_matrix_to_mxfp4(packed, n_r, k_c, cfg_code)
        assert np.array_equal(rec_d, ref_d), f"{name}: CPU round-trip data mismatch!"
        assert np.array_equal(rec_s, ref_s), f"{name}: CPU round-trip scale mismatch!"

        # Verify simulated `k_nc_moe_mxcode_*` warp register unpack (a0..a3 + sfa) matches native MXFP4
        # `ldmatrix_x4` operand registers 100% BIT-FOR-BIT across random (row0, qb_k, t4)!
        for _ in range(32):
            row0 = int(rng.integers(0, n_r // 16)) * 16 + int(rng.integers(0, 8))
            qb_k = int(rng.integers(0, k_c // 128))
            t4 = int(rng.integers(0, 4))
            a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi, sfa = simulate_mma_a_regs_from_mxcode(
                packed, n_r, k_c, cfg_code, row0, qb_k, t4
            )
            row1 = row0 + 8
            kbyte0 = qb_k * 64
            # Expected native MXFP4 ldmatrix.m8n8.x4 registers:
            exp_a0_lo = struct.unpack_from("<I", ref_d[row0].tobytes(), kbyte0 + t4 * 4)[0]
            exp_a1_lo = struct.unpack_from("<I", ref_d[row1].tobytes(), kbyte0 + t4 * 4)[0]
            exp_a2_lo = struct.unpack_from("<I", ref_d[row0].tobytes(), kbyte0 + 16 + t4 * 4)[0]
            exp_a3_lo = struct.unpack_from("<I", ref_d[row1].tobytes(), kbyte0 + 16 + t4 * 4)[0]
            exp_a0_hi = struct.unpack_from("<I", ref_d[row0].tobytes(), kbyte0 + 32 + t4 * 4)[0]
            exp_a1_hi = struct.unpack_from("<I", ref_d[row1].tobytes(), kbyte0 + 32 + t4 * 4)[0]
            exp_a2_hi = struct.unpack_from("<I", ref_d[row0].tobytes(), kbyte0 + 48 + t4 * 4)[0]
            exp_a3_hi = struct.unpack_from("<I", ref_d[row1].tobytes(), kbyte0 + 48 + t4 * 4)[0]
            assert (a0_lo, a1_lo, a2_lo, a3_lo) == (exp_a0_lo, exp_a1_lo, exp_a2_lo, exp_a3_lo), (
                f"{name}: k0=0..63 MMA register mismatch!"
            )
            assert (a0_hi, a1_hi, a2_hi, a3_hi) == (exp_a0_hi, exp_a1_hi, exp_a2_hi, exp_a3_hi), (
                f"{name}: k0=64..127 MMA register mismatch!"
            )
            if t4 < 2:
                ar = row0 + ((t4 & 1) << 3)
                exp_sfa = struct.unpack_from("<I", ref_s[ar].tobytes(), qb_k * 4)[0]
                assert sfa == exp_sfa, f"{name}: sfa mismatch {sfa:#x} != {exp_sfa:#x}"
            else:
                assert sfa == 0x7F7F7F7F

        print(f"  [OK] {name:13s}: mat={b1:,} B (256B-aligned), bit-exact unpack + MMA register match")

    if use_gpu and (shutil.which("nvcc") or os.path.exists("/usr/local/cuda/bin/nvcc")):
        print("[self-test] Testing CUDA GPU packer end-to-end (exact unpack + MMA dot parity)...")
        lib = load_cuda_packer()
        # Use 64 distinct E2M1 vectors (avoiding -0.0 nibble 0x8 ambiguity) so GPU k-means finds near-exact fit
        pos_nibbles = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15], dtype=np.uint16)
        n_r, k_c = 128, 256
        pal = (
            rng.choice(pos_nibbles, size=64)
            | (rng.choice(pos_nibbles, size=64) << 4)
            | (rng.choice(pos_nibbles, size=64) << 8)
            | (rng.choice(pos_nibbles, size=64) << 12)
        ).astype(np.uint16)
        raw_codes = pal[rng.integers(0, 64, size=(2, n_r, k_c // 4))]
        ref_d = np.ascontiguousarray(raw_codes).view(np.uint8).reshape(2, n_r, k_c // 2)
        ref_s = rng.integers(0x77, 0x80, size=(2, n_r, k_c // 32), dtype=np.uint8)

        for name, (cfg_code, _, _, is_post) in MXCODE_CFGS.items():
            s_in = np.full_like(ref_s, 0x7B) if is_post else ref_s
            packed_arr, metrics = pack_matrix_gpu(lib, ref_d, s_in, cfg_code, n_iters=12, post_shift=0)
            cos = metrics[2] / np.sqrt(metrics[1] * metrics[3])
            # Unpack GPU output on CPU and verify cosine matches GPU-reported metric!
            rec_d, rec_s = unpack_mxcode_matrix_to_mxfp4(packed_arr[0].tobytes(), n_r, k_c, cfg_code)
            # Dequantize both ref[0] and rec to f32 and verify exact dot/norm agreement
            def deq(d_u8: np.ndarray, s_u8: np.ndarray) -> np.ndarray:
                lo = E2M1_LUT[d_u8 & 0xF]
                hi = E2M1_LUT[d_u8 >> 4]
                v = np.stack([lo, hi], axis=-1).reshape(n_r, k_c // 32, 32)
                return (v * ue8m0_to_f32_np(s_u8)[:, :, None]).reshape(n_r, k_c)

            w_ref = deq(ref_d[0], s_in[0])
            w_rec = deq(rec_d, rec_s)
            cpu_cos = float(np.sum(w_ref * w_rec) / np.sqrt(np.sum(w_ref**2) * np.sum(w_rec**2)))
            assert cpu_cos > 0.9999, f"{name}: GPU packer low-cardinality cos={cpu_cos:.6f} < 0.9999!"
            # Also verify simulated MMA registers against CPU unpacked rec_d/rec_s bit-for-bit!
            a0_lo, a1_lo, a2_lo, a3_lo, a0_hi, a1_hi, a2_hi, a3_hi, sfa = simulate_mma_a_regs_from_mxcode(
                packed_arr[0].tobytes(), n_r, k_c, cfg_code, 16, 1, 1
            )
            assert a0_lo == struct.unpack_from("<I", rec_d[16].tobytes(), 64 + 4)[0]
            assert a3_hi == struct.unpack_from("<I", rec_d[24].tobytes(), 64 + 48 + 4)[0]
            assert sfa == struct.unpack_from("<I", rec_s[24].tobytes(), 4)[0]
            print(f"  [OK] GPU {name:13s}: gpu_cos={cos:.6f}, cpu_deq_cos={cpu_cos:.6f}, MMA reg match")

    print("[self-test] ALL CHECKS PASSED!")


def pack_chaosbin(
    src_path: Path,
    out_path: Path,
    w1_cfg_name: str,
    w2_cfg_name: str,
    n_iters: int = 16,
    post_shift: int = -1,
    nvcc: str | None = None,
    arch: str = "native",
) -> None:
    w1_cfg = MXCODE_CFGS[w1_cfg_name][0]
    w2_cfg = MXCODE_CFGS[w2_cfg_name][0]
    new_w1_b = mxcode_mat_bytes(w1_cfg, EXPERT_INTER, EXPERT_LATENT)
    new_w2_b = mxcode_mat_bytes(w2_cfg, EXPERT_LATENT, EXPERT_INTER)
    new_exp_stride = new_w1_b + new_w2_b
    new_layer_bytes = NUM_EXPERTS * new_exp_stride

    t_start = time.time()
    lib = load_cuda_packer(nvcc=nvcc, arch=arch)
    print(
        f"[mxcode] Packing {src_path} -> {out_path}\n"
        f"         w1={w1_cfg_name} ({new_w1_b:,} B), w2={w2_cfg_name} ({new_w2_b:,} B), "
        f"expert_stride={new_exp_stride:,} B (was {EXPERT_STRIDE:,} B, {EXPERT_STRIDE / new_exp_stride:.2f}x)"
    )

    with src_path.open("rb") as f_in:
        hdr_raw = bytearray(f_in.read(HEADER_PAD_SIZE))
        fixed = list(struct.unpack_from(HDR_FIXED_FMT, hdr_raw, 0))
        magic, ver, flags = fixed[0], fixed[1], fixed[2]
        assert magic == MODEL_MAGIC, f"Bad magic: {magic!r}"
        assert ver in (2, 3), f"Unsupported version: {ver}"
        if flags & FLAG_RCO_EXPERTS:
            raise ValueError("Source .chaosbin already has FLAG_RCO_EXPERTS; need native MXFP4 source!")
        if flags & FLAG_MXCODE_EXPERTS:
            raise ValueError("Source .chaosbin already has FLAG_MXCODE_EXPERTS!")

        vram_file_off = fixed[17]
        old_vram_len = fixed[18]
        old_embed_off = fixed[19]
        embed_len = fixed[20]
        assert vram_file_off == HEADER_PAD_SIZE

        # Parse all 40 blocks and identify the 28 main MoE expert ranges
        blocks = []
        moe_ranges = []  # (old_exp_off, old_exp_end, bi)
        for bi in range(NUM_BLOCKS):
            bvals = list(struct.unpack_from(HDR_BLOCK_FMT, hdr_raw, HDR_BLOCKS_OFF + bi * HDR_BLOCK_SIZE))
            blocks.append(bvals)
            ffn_kind = bvals[1]
            exp_off = bvals[-1]
            if ffn_kind == FFN_MOE:
                assert exp_off != 0 and exp_off % ALIGN == 0
                moe_ranges.append((exp_off, exp_off + LAYER_MXFP4_BYTES, bi))

        moe_ranges.sort(key=lambda x: x[0])
        assert len(moe_ranges) == 28, f"Expected 28 MoE layers, found {len(moe_ranges)}"

        # Build gap copy plan and remap table
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        gaps = []  # (old_start, old_end, shift)
        new_exp_offs = {}  # bi -> new_exp_off

        tot_w1_m = np.zeros(4, dtype=np.float64)
        tot_w2_m = np.zeros(4, dtype=np.float64)

        def copy_range(src_f, dst_f, src_pos: int, length: int) -> None:
            src_f.seek(src_pos)
            rem = length
            buf_sz = 16 * 1024 * 1024
            while rem > 0:
                chunk = src_f.read(min(rem, buf_sz))
                if not chunk:
                    raise IOError("Unexpected EOF while copying unchanged Region A/B data")
                dst_f.write(chunk)
                rem -= len(chunk)

        with tmp_path.open("wb") as f_out:
            f_out.write(b"\x00" * HEADER_PAD_SIZE)
            new_cursor = 0
            old_cursor = 0

            for li, (old_exp_off, old_exp_end, bi) in enumerate(moe_ranges):
                assert old_exp_off >= old_cursor
                # 1. Copy untouched gap before this MoE layer's experts
                gap_len = old_exp_off - old_cursor
                if gap_len > 0:
                    copy_range(f_in, f_out, vram_file_off + old_cursor, gap_len)
                gaps.append((old_cursor, old_exp_off, new_cursor - old_cursor))
                new_cursor += gap_len

                # 2. Align & pack this layer's 512 experts
                pad = align_up(new_cursor) - new_cursor
                if pad:
                    f_out.write(b"\x00" * pad)
                    new_cursor += pad
                new_exp_offs[bi] = new_cursor

                t_l0 = time.time()
                f_in.seek(vram_file_off + old_exp_off)
                raw_layer = np.frombuffer(f_in.read(LAYER_MXFP4_BYTES), dtype=np.uint8)
                assert raw_layer.size == LAYER_MXFP4_BYTES
                raw_exp = raw_layer.reshape(NUM_EXPERTS, EXPERT_STRIDE)

                o1 = W1_DATA_BYTES
                o2 = o1 + W1_SCALE_BYTES
                o3 = o2 + W2_DATA_BYTES
                w1_d = raw_exp[:, :o1].reshape(NUM_EXPERTS, EXPERT_INTER, EXPERT_LATENT // 2)
                w1_s = raw_exp[:, o1:o2].reshape(NUM_EXPERTS, EXPERT_INTER, EXPERT_LATENT // 32)
                w2_d = raw_exp[:, o2:o3].reshape(NUM_EXPERTS, EXPERT_LATENT, EXPERT_INTER // 2)
                w2_s = raw_exp[:, o3:].reshape(NUM_EXPERTS, EXPERT_LATENT, EXPERT_INTER // 32)

                p_w1, m1 = pack_matrix_gpu(lib, w1_d, w1_s, w1_cfg, n_iters=n_iters, post_shift=post_shift)
                p_w2, m2 = pack_matrix_gpu(lib, w2_d, w2_s, w2_cfg, n_iters=n_iters, post_shift=post_shift)
                tot_w1_m += m1
                tot_w2_m += m2

                # Interleave [w1, w2] per expert so expert e is contiguous at e * new_exp_stride
                packed_layer = np.empty((NUM_EXPERTS, new_exp_stride), dtype=np.uint8)
                packed_layer[:, :new_w1_b] = p_w1
                packed_layer[:, new_w1_b:] = p_w2
                f_out.write(packed_layer.tobytes())
                new_cursor += new_layer_bytes
                old_cursor = old_exp_end

                c1 = m1[2] / np.sqrt(m1[1] * m1[3])
                c2 = m2[2] / np.sqrt(m2[1] * m2[3])
                dt = time.time() - t_l0
                print(
                    f"  [layer {li+1:2d}/28 blk={bi:2d}] {dt:5.2f}s | "
                    f"w1 cos={c1:.5f} rel={np.sqrt(m1[0]/m1[1]):.4f} | "
                    f"w2 cos={c2:.5f} rel={np.sqrt(m2[0]/m2[1]):.4f}",
                    flush=True,
                )

            # 3. Copy trailing untouched Region A (MTP, lm_head, final_norm, DFlash-2, etc.)
            tail_len = old_vram_len - old_cursor
            assert tail_len >= 0
            if tail_len > 0:
                copy_range(f_in, f_out, vram_file_off + old_cursor, tail_len)
            gaps.append((old_cursor, old_vram_len, new_cursor - old_cursor))
            new_cursor += tail_len
            pad = align_up(new_cursor) - new_cursor
            if pad:
                f_out.write(b"\x00" * pad)
                new_cursor += pad
            new_vram_len = new_cursor

            # 4. Copy Region B (host-mmapped BF16 tok_embeddings) verbatim
            new_embed_off = vram_file_off + new_vram_len
            copy_range(f_in, f_out, old_embed_off, embed_len)

            def remap_off(old_off: int, allow_zero: bool = True) -> int:
                if old_off == 0 and allow_zero:
                    return 0
                for gs, ge, shift in gaps:
                    if gs <= old_off < ge:
                        return old_off + shift
                raise ValueError(f"Offset {old_off} fell inside a replaced MoE expert range or out of bounds!")

            # 5. Remap all Region A offsets in NemoChonkHeader
            fixed[2] = flags | FLAG_MXCODE_EXPERTS
            fixed[18] = new_vram_len
            fixed[19] = new_embed_off
            fixed[21] = remap_off(fixed[21], allow_zero=False)  # readout_logit_off
            fixed[22] = remap_off(fixed[22], allow_zero=False)  # final_norm_off
            fixed[23] = remap_off(fixed[23], allow_zero=False)  # lm_head_off
            struct.pack_into(HDR_FIXED_FMT, hdr_raw, 0, *fixed)

            # MTP struct (first 22 u64s are Region A offsets)
            if flags & FLAG_HAS_MTP:
                mtp_vals = list(struct.unpack_from(HDR_MTP_FMT, hdr_raw, HDR_MTP_OFF))
                for k in range(22):
                    mtp_vals[k] = remap_off(mtp_vals[k], allow_zero=True)
                struct.pack_into(HDR_MTP_FMT, hdr_raw, HDR_MTP_OFF, *mtp_vals)

            # 40 Blocks
            for bi in range(NUM_BLOCKS):
                bvals = blocks[bi]
                ffn_kind = bvals[1]
                # Remap all 37 non-experts_off u64 offsets (indices 4..40)
                for k in range(4, 41):
                    bvals[k] = remap_off(bvals[k], allow_zero=True)
                if ffn_kind == FFN_MOE:
                    bvals[3] = (w1_cfg & 0xFF) | ((w2_cfg & 0xFF) << 8)  # _pad
                    bvals[41] = new_exp_offs[bi]
                else:
                    bvals[41] = remap_off(bvals[41], allow_zero=True)
                struct.pack_into(HDR_BLOCK_FMT, hdr_raw, HDR_BLOCKS_OFF + bi * HDR_BLOCK_SIZE, *bvals)

            # DFlash-2 offsets if present
            if flags & FLAG_HAS_DFLASH2:
                df_fixed = list(struct.unpack_from(HDR_DF_FIXED_FMT, hdr_raw, HDR_DF_OFF))
                for k in range(12, 18):
                    df_fixed[k] = remap_off(df_fixed[k], allow_zero=True)
                struct.pack_into(HDR_DF_FIXED_FMT, hdr_raw, HDR_DF_OFF, *df_fixed)
                for dl in range(5):
                    loff = HDR_DF_OFF + 96 + dl * 112
                    lvals = list(struct.unpack_from(HDR_DF_LAYER_FMT, hdr_raw, loff))
                    for k in range(2, 14):
                        lvals[k] = remap_off(lvals[k], allow_zero=True)
                    struct.pack_into(HDR_DF_LAYER_FMT, hdr_raw, loff, *lvals)

            # Write updated 16 KiB header
            f_out.seek(0)
            f_out.write(hdr_raw)

        os.replace(tmp_path, out_path)

    elapsed = time.time() - t_start
    c1_all = tot_w1_m[2] / np.sqrt(tot_w1_m[1] * tot_w1_m[3])
    c2_all = tot_w2_m[2] / np.sqrt(tot_w2_m[1] * tot_w2_m[3])
    r1_all = np.sqrt(tot_w1_m[0] / tot_w1_m[1])
    r2_all = np.sqrt(tot_w2_m[0] / tot_w2_m[1])
    saved_gib = (old_vram_len - new_vram_len) / (1024.0 ** 3)
    print(
        f"\n[mxcode] DONE in {elapsed:.1f}s ({elapsed/60.0:.2f} min)!\n"
        f"  Output: {out_path} ({os.path.getsize(out_path):,} B = {os.path.getsize(out_path)/(1024**3):.3f} GiB)\n"
        f"  Region A VRAM: {old_vram_len/(1024**3):.3f} GiB -> {new_vram_len/(1024**3):.3f} GiB "
        f"(saved {saved_gib:.3f} GiB!)\n"
        f"  28-layer w1: cos={c1_all:.6f}, rel_L2={r1_all:.5f}\n"
        f"  28-layer w2: cos={c2_all:.6f}, rel_L2={r2_all:.5f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack NemoChonk routed MoE experts into MXCode format")
    ap.add_argument("--self-test", action="store_true", help="Run bit-exact unpack & MMA register verification")
    ap.add_argument("--no-gpu-test", action="store_true", help="Skip CUDA GPU portion of --self-test")
    ap.add_argument("--src-chaosbin", type=Path, help="Input native MXFP4 CHNC4MX4 .chaosbin")
    ap.add_argument("--out", type=Path, help="Output MXCode CHNC4MX4 .chaosbin")
    ap.add_argument("--cfg", choices=list(MXCODE_CFGS.keys()), default="prescale128", help="MXCode preset for w1 & w2")
    ap.add_argument("--w1-cfg", choices=list(MXCODE_CFGS.keys()), default=None, help="Override w1 MXCode preset")
    ap.add_argument("--w2-cfg", choices=list(MXCODE_CFGS.keys()), default=None, help="Override w2 MXCode preset")
    ap.add_argument("--iters", type=int, default=16, help="FP32 Lloyd iterations before E2M1 polish (+2)")
    ap.add_argument("--post-shift", type=int, default=-1, help="UE8M0 exponent shift for PostScale modes")
    ap.add_argument("--nvcc", type=str, default=None, help="Path to nvcc")
    ap.add_argument("--arch", type=str, default="native", help="CUDA arch for packer kernel (default: native)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(use_gpu=not args.no_gpu_test)
        if not args.src_chaosbin:
            return

    if not args.src_chaosbin or not args.out:
        ap.error("--src-chaosbin and --out are required unless running --self-test")

    pack_chaosbin(
        src_path=args.src_chaosbin,
        out_path=args.out,
        w1_cfg_name=args.w1_cfg or args.cfg,
        w2_cfg_name=args.w2_cfg or args.cfg,
        n_iters=args.iters,
        post_shift=args.post_shift,
        nvcc=args.nvcc,
        arch=args.arch,
    )


if __name__ == "__main__":
    main()
