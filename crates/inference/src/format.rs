//! Binary model layout (`CHQ4NVF4`) shared between the weight packer,
//! bare-metal `virtio-pmem` loader, and `sm_120a` compute dispatch engine.

use core::mem::{align_of, size_of};

pub const MODEL_MAGIC: [u8; 8] = *b"CHQ4NVF4";
pub const MODEL_VERSION: u32 = 5;
pub const NUM_LAYERS: usize = 40;
pub const NUM_EXPERTS: usize = 256;
pub const LOOP_MAX_PASSES: usize = 3;
pub const LOOP_EXTRA_PASSES: usize = LOOP_MAX_PASSES - 1;
pub const LOOP_NUM_MIXERS: usize = 4;

pub const DF2_NUM_LAYERS: usize = 5;
pub const DF2_BLOCK_SIZE: usize = 8;
pub const DF2_NUM_TAPS: usize = 5;
pub const DF2_TARGET_LAYERS: [usize; DF2_NUM_TAPS] = [19, 23, 27, 31, 35];
pub const DF2_WINDOW: u32 = 2048;
pub const DF2_RING_CAP: u32 = 2112;
pub const DF2_MASK_TOKEN_ID: u32 = 248_077;

/// Offsets (relative to GPU `vram_base_va`) for one DFlash2 sliding-window drafter layer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DFlash2LayerOffsets {
    pub input_layernorm: u64,
    pub post_attention_layernorm: u64,
    pub q_proj: u64,
    pub k_proj: u64,
    pub v_proj: u64,
    pub o_proj: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub gate_proj: u64,
    pub up_proj: u64,
    pub down_proj: u64,
    pub attn_conv_base: u64,
    pub attn_conv_proj: u64,
    pub mlp_conv_base: u64,
    pub mlp_conv_proj: u64,
}

/// Optional embedded DFlash2 block speculative drafter section inside VRAM backbone.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DFlash2Offsets {
    pub present: u32,
    pub mask_token_id: u32,
    pub fc: u64,
    pub hidden_norm: u64,
    pub norm: u64,
    pub sel_hidden_proj: u64,
    pub sel_pred_codebook: u64,
    pub sel_succ_codebook: u64,
    pub layers: [DFlash2LayerOffsets; DF2_NUM_LAYERS],
}

/// Optional embedded Looped-Qwen4 Open-Channel (`v4`) recurrence adapter inside VRAM backbone.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LoopOffsets {
    pub present: u32,
    pub num_passes: u32,
    pub core_start: u32,
    pub core_end: u32,
    pub rank: u32,
    pub num_mixers: u32,
    pub mixer_layers: [u32; LOOP_NUM_MIXERS],
    /// `[128, 16384]` BF16 row-major (`workspace_entry.entry_a_t` transposed).
    pub entry_a: u64,
    /// `[8192, 128]` BF16 row-major (`workspace_entry.entry_b_t` transposed).
    pub entry_b: u64,
    /// `[4, 2048]` F32 pre-folded `1.0 + norm_a.weight`.
    pub norm_a_1p: u64,
    /// `[4, 2048]` F32 pre-folded `1.0 + norm_s.weight`.
    pub norm_s_1p: u64,
    /// `[4, 2048]` F32 `tanh(gs)` per extra pass `p = 1..=2`.
    pub gs_tanh: [u64; LOOP_EXTRA_PASSES],
    /// `[4, 2048]` F32 `tanh(gm)` per extra pass `p = 1..=2`.
    pub gm_tanh: [u64; LOOP_EXTRA_PASSES],
    /// `[128, 8192]` BF16 row-major (`mixer.{lid}.mix_a_t` transposed).
    pub mix_a: [u64; LOOP_NUM_MIXERS],
    /// `[8192, 128]` BF16 row-major (`mixer.{lid}.mix_b_t` transposed).
    pub mix_b: [u64; LOOP_NUM_MIXERS],
    /// `[4, 2048]` F32 pre-folded `1.0 + mixer.{lid}.norm.weight`.
    pub mix_norm_1p: [u64; LOOP_NUM_MIXERS],
    /// `[4, 2048]` F32 `tanh(gamma)` per extra pass `p = 1..=2`, per mixer `m = 0..4`.
    pub gamma_tanh: [[u64; LOOP_NUM_MIXERS]; LOOP_EXTRA_PASSES],
    /// `[4, 2048]` F32 `1.0 + tanh(dkappa)` per extra pass `p = 1..=2`, per mixer `m = 0..4`.
    pub one_plus_dkappa_tanh: [[u64; LOOP_NUM_MIXERS]; LOOP_EXTRA_PASSES],
}

/// Expert weight/scale stride constants for Qwen4-35B-A3B-NVFP4 (`hidden=2048, moe_inter=512`).
pub const EXP_GATE_UP_W_BYTES: u64 = 512 * 1024; // [512, 1024] U8
pub const EXP_GATE_UP_S_BYTES: u64 = 512 * 128; // [512, 128] F8_E4M3
pub const EXP_DOWN_W_BYTES: u64 = 2048 * 256; // [2048, 256] U8
pub const EXP_DOWN_S_BYTES: u64 = 2048 * 32; // [2048, 32] F8_E4M3

/// Offsets (relative to GPU `vram_base_va`) for one decoder layer's weights.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LayerOffsets {
    pub attn_hc_norm: u64,
    pub attn_hc_down: u64,
    pub attn_hc_up: u64,
    pub attn_hc_inject: u64,

    pub mlp_hc_norm: u64,
    pub mlp_hc_down: u64,
    pub mlp_hc_up: u64,
    pub mlp_hc_inject: u64,

    /// Attention weights:
    /// - Full attention (QSA): `[q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, 0, 0, 0]`
    /// - Linear attention (GDN): `[in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, conv1d, a_log_f32, dt_bias_f32, norm, out_proj]`
    pub attn: [u64; 9],

    pub router: u64,
    pub shared_gate_proj: u64,
    pub shared_up_proj: u64,
    pub shared_down_proj: u64,
    pub shared_expert_gate: u64,

    /// Contiguous `[256]` NVFP4 stacks: `[w_u8][s_fp8][s2_f32]` for gate, up, and down.
    pub exp_gate_base: u64,
    pub exp_up_base: u64,
    pub exp_down_base: u64,
}

impl LayerOffsets {
    #[inline]
    pub const fn exp_gate_s_off(&self) -> u64 {
        self.exp_gate_base + (NUM_EXPERTS as u64) * EXP_GATE_UP_W_BYTES
    }
    #[inline]
    pub const fn exp_gate_s2_off(&self) -> u64 {
        self.exp_gate_s_off() + (NUM_EXPERTS as u64) * EXP_GATE_UP_S_BYTES
    }
    #[inline]
    pub const fn exp_up_s_off(&self) -> u64 {
        self.exp_up_base + (NUM_EXPERTS as u64) * EXP_GATE_UP_W_BYTES
    }
    #[inline]
    pub const fn exp_up_s2_off(&self) -> u64 {
        self.exp_up_s_off() + (NUM_EXPERTS as u64) * EXP_GATE_UP_S_BYTES
    }
    #[inline]
    pub const fn exp_down_s_off(&self) -> u64 {
        self.exp_down_base + (NUM_EXPERTS as u64) * EXP_DOWN_W_BYTES
    }
    #[inline]
    pub const fn exp_down_s2_off(&self) -> u64 {
        self.exp_down_s_off() + (NUM_EXPERTS as u64) * EXP_DOWN_S_BYTES
    }
}

/// Fixed 16 KiB-bounded header at byte 0 of `qwen4-35b-a3b-nvfp4.chaosbin`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ModelHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub hc_count: u32,
    pub hc_lowrank: u32,
    pub vocab_size: u32,
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_intermediate_size: u32,
    pub num_attn_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub linear_num_k_heads: u32,
    pub linear_num_v_heads: u32,
    pub linear_head_dim: u32,
    pub linear_conv_k: u32,
    pub ple_layer_idx: u32,
    pub ple_ngram_size: u32,
    pub ple_heads_per_ngram: u32,
    pub ple_conv_k: u32,
    pub ple_eos_token_id: u32,
    pub _pad0: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub ple_weight_scale: f32,
    pub _pad1: u32,
    pub layer_is_full_attn: u64,
    pub ple_multipliers: [i64; 3],
    pub ple_head_offsets: [i64; 16],
    pub ple_head_vocab_sizes: [i64; 16],
    pub vram_file_off: u64,
    pub vram_total_bytes: u64,
    pub final_hc_norm: u64,
    pub final_hc_down: u64,
    pub final_hc_up: u64,
    pub lm_head: u64,
    pub ple_key_proj: u64,
    pub ple_value_proj: u64,
    pub ple_norm_key: u64,
    pub ple_norm_query: u64,
    pub ple_norm_conv: u64,
    pub ple_conv1d: u64,
    pub embed_tokens_file_off: u64,
    pub ple_table_file_off: u64,
    pub ple_table_rows: u64,
    pub _reserved: u64,
    pub layers: [LayerOffsets; NUM_LAYERS],
    pub dflash2: DFlash2Offsets,
    pub loop_adapter: LoopOffsets,
}

const _: () = {
    assert!(size_of::<LayerOffsets>() == 200);
    assert!(size_of::<DFlash2LayerOffsets>() == 120);
    assert!(size_of::<DFlash2Offsets>() == 656);
    assert!(size_of::<LoopOffsets>() == 328);
    assert!(size_of::<ModelHeader>() <= 16384);
    assert!(align_of::<ModelHeader>() == 8);
};

impl ModelHeader {
    /// Validate and return a zero-copy reference to `ModelHeader` from a `virtio-pmem` slice.
    pub fn from_bytes(bytes: &[u8]) -> Option<&Self> {
        if bytes.len() < size_of::<Self>() {
            return None;
        }
        if (bytes.as_ptr() as usize) % align_of::<Self>() != 0 {
            return None;
        }
        // SAFETY: Alignment and length checked; `ModelHeader` is plain POD integers/floats.
        let hdr = unsafe { &*(bytes.as_ptr() as *const Self) };
        if hdr.magic != MODEL_MAGIC || hdr.version != MODEL_VERSION || hdr.num_layers as usize != NUM_LAYERS {
            return None;
        }
        Some(hdr)
    }

    #[inline]
    pub const fn is_full_attn(&self, layer: usize) -> bool {
        ((self.layer_is_full_attn >> layer) & 1) != 0
    }
}

/// Decode one IEEE-like FP8 E4M3FN byte (`S1 E4 M3`, bias=7, no inf, 0x7F/0xFF=NaN) to `f32`.
#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b >> 7) as u32) << 31;
    let exp = ((b >> 3) & 0xF) as i32;
    let mant = (b & 0x7) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: (-1)^s * 2^-6 * (mant / 8) = mant * 2^-9
        let v = (mant as f32) * (1.0 / 512.0);
        return if sign != 0 { -v } else { v };
    }
    if exp == 15 && mant == 7 {
        return 0.0;
    }
    let f32_exp = ((exp - 7 + 127) as u32) << 23;
    let f32_mant = mant << 20;
    f32::from_bits(sign | f32_exp | f32_mant)
}

/// Convert `f32` to BF16 (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF).wrapping_add(lsb)) >> 16) as u16
}

/// Compute Layer 1 PLE n-gram row indices (`16` rows = 8 bigrams + 8 trigrams) for token `cur_tok`,
/// given the previous 2 tokens `(prev2, prev1)` in the current segment (reset to `eos` at start/EOS).
pub fn ple_ngram_rows(
    hdr: &ModelHeader,
    prev2: u32,
    prev1: u32,
    cur_tok: u32,
    out_rows: &mut [u64; 16],
) {
    let eos = hdr.ple_eos_token_id as i64;
    let t0 = cur_tok as i64;
    let t1 = if t0 == eos { eos } else { prev1 as i64 };
    let t2 = if t0 == eos || t1 == eos { eos } else { prev2 as i64 };

    let m0 = hdr.ple_multipliers[0];
    let m1 = hdr.ple_multipliers[1];
    let m2 = hdr.ple_multipliers[2];

    let mix2 = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
    let mix3 = mix2 ^ t2.wrapping_mul(m2);

    for h in 0..8 {
        let v = hdr.ple_head_vocab_sizes[h];
        let o = hdr.ple_head_offsets[h];
        out_rows[h] = (mix2.rem_euclid(v) + o) as u64;
    }
    for h in 8..16 {
        let v = hdr.ple_head_vocab_sizes[h];
        let o = hdr.ple_head_offsets[h];
        out_rows[h] = (mix3.rem_euclid(v) + o) as u64;
    }
}

/// Build a 256-entry lookup table mapping FP8 E4M3 bytes directly to scaled BF16 (`u16`).
pub fn build_ple_lut(weight_scale: f32) -> [u16; 256] {
    let mut lut = [0u16; 256];
    for i in 0..256 {
        lut[i] = f32_to_bf16(fp8_e4m3_to_f32(i as u8) * weight_scale);
    }
    lut
}

/// Fast LUT-accelerated Layer 1 PLE lookup directly into a 4096-byte little-endian BF16 buffer.
pub fn ple_lookup_bf16_bytes(
    hdr: &ModelHeader,
    pmem: &[u8],
    lut: &[u16; 256],
    prev2: u32,
    prev1: u32,
    cur_tok: u32,
    out_4096: &mut [u8],
) {
    let mut rows = [0u64; 16];
    ple_ngram_rows(hdr, prev2, prev1, cur_tok, &mut rows);
    let table_base = hdr.ple_table_file_off as usize;
    for (h, &row) in rows.iter().enumerate() {
        let src_off = table_base + (row as usize) * 128;
        let src = &pmem[src_off..src_off + 128];
        let dst = &mut out_4096[h * 256..(h + 1) * 256];
        for i in 0..128 {
            let v = lut[src[i] as usize].to_le_bytes();
            dst[i * 2] = v[0];
            dst[i * 2 + 1] = v[1];
        }
    }
}

/// Lookup one token's `[2048]` BF16 PLE embedding directly from the host-RAM `virtio-pmem` F8_E4M3 table.
pub fn ple_lookup_bf16(
    hdr: &ModelHeader,
    pmem: &[u8],
    prev2: u32,
    prev1: u32,
    cur_tok: u32,
    out_bf16: &mut [u16; 2048],
) {
    let mut rows = [0u64; 16];
    ple_ngram_rows(hdr, prev2, prev1, cur_tok, &mut rows);
    let table_base = hdr.ple_table_file_off as usize;
    let scale = hdr.ple_weight_scale;
    for (h, &row) in rows.iter().enumerate() {
        let src_off = table_base + (row as usize) * 128;
        let src = &pmem[src_off..src_off + 128];
        let dst = &mut out_bf16[h * 128..(h + 1) * 128];
        for i in 0..128 {
            dst[i] = f32_to_bf16(fp8_e4m3_to_f32(src[i]) * scale);
        }
    }
}
