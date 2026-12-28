//! Meta Muse Glimmer 1.5 30B (`CHGL4NV4` v1 / `CHGLKERN` v1) binary model format,
//! `sm_120a` kernel descriptor ABI, and scratch/KV layouts.
//!
//! Architecture (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-assistant`):
//! - 52-layer dense causal transformer: `H=6656`, `inter=19968`, `Q=32`, `KV=2`, `hd=128`, `V=202,048`.
//! - 3:1 hybrid attention: 39 SWA-2048 NeoX-RoPE (`theta=500,000`) layers + 13 Global NoPE layers
//!   (`layer_idx % 4 == 3`).
//! - Scaleless QK RMSNorm (`eps=1e-5`) with `qk_scale_factor = 3.87` (`attn_scale = 3.87 / sqrt(128)`),
//!   sigmoid attention output gate (`self_attn.gate_proj`), 4 centered RMSNorms per layer (`+1.0`
//!   folded at pack time; `eps=1e-5` pre, `eps=1e-8` post), standard final RMSNorm (`eps=1e-5`),
//!   normed token embeddings (scaleless RMSNorm for target; raw un-normed for DFlash-2), and
//!   `20.0 * tanh(logits * (0.19611613513818404 / 20.0))` logit scaling + softcap.
//! - Native QAD NVFP4 weights (bit-exact raw ModelOpt E2M1 + FP8 E4M3FN block-16 scales + `weight_scale_2`)
//!   for all 52 target layers, `embed_tokens`, `lm_head`, and the 5-layer DFlash-2 (`block_size=16`)
//!   block-diffusion drafter with dynamic 2-tap group-16 convolutions and bilinear `CandidateSelector`.

use core::mem::size_of;

pub use crate::bundle::KernelMeta;

pub const MODEL_MAGIC: [u8; 8] = *b"CHGL4NV4";
pub const MODEL_VERSION: u32 = 1;

pub const FLAG_HAS_DFLASH2: u32 = 1 << 0;
pub const FLAG_HAS_VISION: u32 = 1 << 1;

pub const HIDDEN_SIZE: usize = 6656;
pub const INTERMEDIATE_SIZE: usize = 19_968;
pub const VOCAB_SIZE: usize = 202_048;
pub const NUM_LAYERS: usize = 52;
pub const NUM_SWA_LAYERS: usize = 39;
pub const NUM_GLOBAL_LAYERS: usize = 13;
pub const Q_HEADS: usize = 32;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = Q_HEADS * HEAD_DIM; // 4,096
pub const KV_DIM: usize = KV_HEADS * HEAD_DIM; // 256
pub const QKVG_DIM: usize = Q_DIM + KV_DIM + KV_DIM + Q_DIM; // 8,704
pub const GATE_UP_DIM: usize = 2 * INTERMEDIATE_SIZE; // 39,936
pub const SWA_WINDOW: usize = 2048;

pub const ROPE_THETA: f32 = 500_000.0;
pub const RMS_NORM_EPS: f32 = 1e-5;
pub const POST_NORM_EPS: f32 = 1e-8;
/// `3.87 / sqrt(128.0)` — matches `MuseGlimmerTextAttention` (`qk_scale_factor * head_dim**-0.5`).
pub const QK_ATTN_SCALE: f32 = 0.342_062_9;
/// `1 / sqrt(6656 / 256) = 1 / sqrt(26)`.
pub const OUTPUT_MULTIPLIER: f32 = 0.196_116_14;
pub const LOGIT_SOFTCAP: f32 = 20.0;

pub const BOS_TOKEN_ID: u32 = 200_000;
pub const EOS_TOKEN_ID: u32 = 200_001;
pub const EOM_TOKEN_ID: u32 = 200_007;
pub const EOT_TOKEN_ID: u32 = 200_008;
pub const PAD_TOKEN_ID: u32 = 200_018;

// DFlash-2 assistant constants (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`).
pub const DF_NUM_LAYERS: usize = 5;
pub const DF_NUM_TAPS: usize = 5;
pub const DF_TARGET_LAYERS: [u32; DF_NUM_TAPS] = [1, 13, 25, 37, 49];
pub const DF_BLOCK_SIZE: usize = 16; // 1 anchor + 15 draft tokens
pub const DF_NUM_DRAFTS: usize = DF_BLOCK_SIZE - 1; // 15
pub const DF_MASK_TOKEN_ID: u32 = 201_818;
pub const DF_Q_HEADS: usize = 32;
pub const DF_KV_HEADS: usize = 8;
pub const DF_HEAD_DIM: usize = 128;
pub const DF_Q_DIM: usize = DF_Q_HEADS * DF_HEAD_DIM; // 4,096
pub const DF_KV_DIM: usize = DF_KV_HEADS * DF_HEAD_DIM; // 1,024
pub const DF_QKV_DIM: usize = DF_Q_DIM + 2 * DF_KV_DIM; // 6,144
pub const DF_SWA_WINDOW: usize = 2048;
pub const DF_CONV_TAPS: usize = 2;
pub const DF_CONV_GROUP: usize = 16;
pub const DF_CONV_GROUPS: usize = HIDDEN_SIZE / DF_CONV_GROUP; // 416
pub const DF_CONV_PROJ_DIM: usize = 2 * DF_CONV_TAPS * DF_CONV_GROUPS; // 1,664
pub const DF_SEL_RANK: usize = 256;
pub const DF_SEL_TOPK: usize = 16;

pub const LAYER_KIND_SWA: u32 = 0;
pub const LAYER_KIND_GLOBAL: u32 = 1;

/// Maximum prefill micro-batch size for the scratch arena.
pub const GL_MAX_BATCH: usize = 512;
/// Maximum concurrent continuous-batching active slots.
pub const GL_MAX_ACTIVE_SLOTS: usize = 8;
/// Stage-1 LM head grid size (`6 * 170` = 1020 CTAs; full 6 CTAs/SM occupancy on RTX 5090 170 SMs).
pub const LM_HEAD_GRID: u32 = 1020;
/// Maximum simultaneous tokens sampled in one `LmHeadSample1/2` pass (DFlash-2 B=16 verify).
pub const GL_MAX_SAMPLE_BATCH: usize = 16;

/// Basalt 2-bit per-32-group LM-head proxy geometry (`202,048 x 6,656` -> `320.6 + 80.2 = 400.8 MiB`).
pub const GL_Q2_TILES: usize = VOCAB_SIZE / 32; // 6,314
/// 256-byte aligned per-slot `u8[VOCAB_SIZE]` generated-token penalty count stride (`202,240 B`).
pub const PEN_SLOT_STRIDE: usize = (VOCAB_SIZE + 255) & !255;
pub const GL_Q2_NW4: usize = HIDDEN_SIZE / 64;  // 104
pub const GL_Q2_NB: usize = HIDDEN_SIZE / 32;   // 208
pub const GL_Q2_DATA_BYTES: u64 = (GL_Q2_TILES * GL_Q2_NW4 * 32 * 16) as u64; // 336,207,872 B
pub const GL_Q2_SCALE_BYTES: u64 = (GL_Q2_TILES * GL_Q2_NW4 * 32 * 4) as u64; //  84,051,968 B
pub const GL_Q2_CAND_PER_CTA: u32 = 2;

/// Per-token BF16 KV row bytes for one SWA-2048 layer (`K[256] + V[256]` BF16 = `1,024 B`).
pub const KV_ROW_BYTES: usize = 2 * KV_DIM * 2; // 1,024 B
/// Per-token MpFA QK4V8 + BitDecoding-FP4 WHT-16 KV row bytes for one Global-NoPE layer:
/// 2 KV heads x (64 B K-NVFP4 + 8 B K-UE4M3 + 8 B pad + 128 B V-FP8 + 16 B V-FP32) = 448 B (2.29x smaller!).
pub const GLOBAL_KV_ROW_BYTES: usize = 448;
/// Per-slot SWA-2048 KV bytes across all 39 SWA layers (`39 * 2048 * 1024 = 81,788,928 B = 78.0 MiB`).
pub const SWA_SLOT_KV_BYTES: u64 = (NUM_SWA_LAYERS * SWA_WINDOW * KV_ROW_BYTES) as u64;
/// Per-token global QK4V8 KV bytes across all 13 global layers (`13 * 448 = 5,824 B/tok`).
pub const GLOBAL_TOK_KV_BYTES: u64 = (NUM_GLOBAL_LAYERS * GLOBAL_KV_ROW_BYTES) as u64;
/// Per-slot DFlash-2 FP8 E4M3FN KV ring bytes across all 5 layers:
/// `5 * 2048 * (K[1024] + V[1024] + 2*8*f32 scales -> 2112 B/row) = 21,626,880 B (~20.6 MiB)`.
pub const DF_KV_ROW_BYTES: usize = 2 * DF_KV_DIM + 2 * DF_KV_HEADS * 4; // 2,048 + 64 = 2,112 B
pub const DF_RING_SLOT_BYTES: u64 = (DF_NUM_LAYERS * DF_SWA_WINDOW * DF_KV_ROW_BYTES) as u64;

/// Offsets (relative to GPU `weights_va`) for one target decoder layer (`120 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerLayerOffsets {
    pub layer_kind: u32,    // 0 = SWA-2048 + RoPE, 1 = Global + NoPE
    pub kv_layer_idx: u32,  // 0..38 (SWA) or 0..12 (Global)
    pub w_qkvg_s2: f32,     // shared weight_scale_2 for fused [q, k, v, gate]
    pub w_o_s2: f32,        // weight_scale_2 for o_proj
    pub w_gu_s2: f32,       // shared weight_scale_2 for fused [gate, up]
    pub w_down_s2: f32,     // weight_scale_2 for down_proj
    // Pre-centered (+1.0 folded at pack time) FP32 RMSNorm weights [6656]
    pub in_norm: u64,
    pub post_attn_norm: u64,
    pub pre_ffn_norm: u64,
    pub post_ffn_norm: u64,
    // Raw ModelOpt NVFP4 data (E2M1 u8) and block-16 scales (FP8 E4M3FN u8)
    pub w_qkvg_data: u64,   // [8704, 3328]
    pub w_qkvg_scale: u64,  // [8704, 416]
    pub w_o_data: u64,      // [6656, 2048]
    pub w_o_scale: u64,     // [6656, 256]
    pub w_gu_data: u64,     // [39936, 3328]
    pub w_gu_scale: u64,    // [39936, 416]
    pub w_down_data: u64,   // [6656, 9984]
    pub w_down_scale: u64,  // [6656, 1248]
}

impl Default for GlimmerLayerOffsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Offsets (relative to GPU `weights_va`) for one DFlash-2 drafter layer (`144 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerDfLayerOffsets {
    pub w_qkv_s2: f32,
    pub w_o_s2: f32,
    pub w_gu_s2: f32,
    pub w_down_s2: f32,
    // Standard (non-centered) FP32 RMSNorm weights
    pub in_norm: u64,        // [6656]
    pub post_attn_norm: u64, // [6656]
    pub q_norm: u64,         // [128]
    pub k_norm: u64,         // [128]
    // Dynamic 2-tap group-16 convolutions (BF16)
    pub attn_conv_base: u64, // [2, 2, 6656] BF16
    pub attn_conv_proj: u64, // [1664, 6656] BF16
    pub mlp_conv_base: u64,  // [2, 2, 6656] BF16
    pub mlp_conv_proj: u64,  // [1664, 6656] BF16
    // Raw ModelOpt W4A16 NVFP4 weights
    pub w_qkv_data: u64,     // [6144, 3328]
    pub w_qkv_scale: u64,    // [6144, 416]
    pub w_o_data: u64,       // [6656, 2048]
    pub w_o_scale: u64,      // [6656, 256]
    pub w_gu_data: u64,      // [39936, 3328]
    pub w_gu_scale: u64,     // [39936, 416]
    pub w_down_data: u64,    // [6656, 9984]
    pub w_down_scale: u64,   // [6656, 1248]
}

impl Default for GlimmerDfLayerOffsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Embedded DFlash-2 drafter header section (`824 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerDFlash2Offsets {
    pub present: u32,
    pub block_size: u32,         // 16
    pub mask_token_id: u32,      // 201,818
    pub selector_rank: u32,      // 256
    pub selector_top_k: u32,     // 16
    pub target_layers: [u32; DF_NUM_TAPS], // [1, 13, 25, 37, 49] (captured post-layer)
    pub fc_s2: f32,
    pub _pad: u32,
    pub fc_data: u64,            // [6656, 16640] NVFP4
    pub fc_scale: u64,           // [6656, 2080] FP8
    pub hidden_norm: u64,        // [6656] FP32
    pub final_norm: u64,         // [6656] FP32
    pub sel_hidden_proj: u64,    // [256, 6656] BF16
    pub sel_pred_codebook: u64,  // [202048, 256] BF16
    pub sel_succ_codebook: u64,  // [202048, 256] BF16
    pub layers: [GlimmerDfLayerOffsets; DF_NUM_LAYERS],
}

impl Default for GlimmerDFlash2Offsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

/// Fixed binary header at byte 0 of `muse-glimmer-1.5-30b-nvfp4-df2.chaosbin`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GlimmerHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub vocab_size: u32,
    pub num_layers: u32,
    pub num_q_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub sliding_window: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eom_token_id: u32,
    pub eot_token_id: u32,
    pub rope_theta: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub embed_s2: f32,
    pub lm_head_s2: f32,
    pub vram_file_off: u64,
    pub vram_total_bytes: u64,
    pub embed_file_off: u64,    // Optional host Region B BF16 embed table (0 if GPU-only)
    pub embed_total_bytes: u64,
    // Global target weights inside Region A (GDDR7)
    pub embed_data_off: u64,    // [202048, 3328] NVFP4
    pub embed_scale_off: u64,   // [202048, 416] FP8
    pub final_norm_off: u64,    // [6656] FP32 (standard non-centered)
    pub lm_head_data_off: u64,  // [202048, 3328] NVFP4
    pub lm_head_scale_off: u64, // [202048, 416] FP8
    pub _reserved: [u64; 7],
    pub dflash2: GlimmerDFlash2Offsets,
    pub layers: [GlimmerLayerOffsets; NUM_LAYERS],
}

impl GlimmerHeader {
    pub const SIZE: usize = size_of::<Self>();

    pub fn from_bytes(bytes: &[u8]) -> Option<&Self> {
        if bytes.len() < Self::SIZE {
            return None;
        }
        if bytes[0..8] != MODEL_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        if ver != MODEL_VERSION {
            return None;
        }
        // SAFETY: `GlimmerHeader` is `#[repr(C)]` POD with validated magic/version and length.
        let hdr = unsafe { &*(bytes.as_ptr() as *const Self) };
        if hdr.num_layers as usize != NUM_LAYERS
            || hdr.hidden_size as usize != HIDDEN_SIZE
            || hdr.intermediate_size as usize != INTERMEDIATE_SIZE
            || hdr.vocab_size as usize != VOCAB_SIZE
        {
            return None;
        }
        Some(hdr)
    }

    #[inline]
    pub const fn embed_bytes(&self) -> usize {
        (self.hidden_size as usize) * 2
    }

    #[inline]
    pub const fn has_dflash2(&self) -> bool {
        (self.flags & FLAG_HAS_DFLASH2) != 0 && self.dflash2.present != 0
    }
}

