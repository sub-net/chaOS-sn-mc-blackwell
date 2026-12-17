//! Mistral 5 NemoChonk-Nano-95B (`CHNC4MX4` / `CHNCKERN`) binary model format,
//! `sm_120a` kernel descriptor ABI, and scratch/state layouts.

use core::mem::size_of;

pub use crate::bundle::KernelMeta;

pub const MODEL_MAGIC: [u8; 8] = *b"CHNC4MX4";
pub const MODEL_VERSION: u32 = 1;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHNCKERN";
pub const KERNEL_VERSION: u32 = 1;
pub const NUM_KERNELS: usize = 23;

pub const HIDDEN_SIZE: usize = 3072;
pub const VOCAB_SIZE: usize = 262_144;
pub const NUM_BLOCKS: usize = 40;
pub const NUM_GDP_LAYERS: usize = 32;
pub const NUM_DSA_LAYERS: usize = 8;
pub const NUM_EXPERTS: usize = 512;
pub const TOP_K: usize = 10;
pub const EXPERT_LATENT: usize = 768;
pub const EXPERT_INTER: usize = 4096;
pub const DENSE_INTER: usize = 12_288;
pub const GDP_QK_HEADS: usize = 24;
pub const GDP_V_HEADS: usize = 24;
pub const GDP_QK_DIM: usize = 128;
pub const GDP_V_DIM: usize = 64;
pub const GDP_HOUSEHOLDER: usize = 3;
pub const DSA_Q_HEADS: usize = 16;
pub const DSA_KV_HEADS: usize = 1;
pub const DSA_HEAD_DIM: usize = 256;
pub const DSA_IDX_HEADS: usize = 4;
pub const DSA_IDX_DIM: usize = 128;
pub const DSA_TOPK: usize = 2048;
pub const ROUTED_SCALE: f32 = 3.16;

/// Native packed MXFP4 byte offsets inside one routed expert (`3,342,336 B = 0x33_0000`).
pub const EXPERT_W1_DATA_OFF: u64 = 0;
pub const EXPERT_W1_DATA_BYTES: u64 = (EXPERT_INTER * EXPERT_LATENT / 2) as u64; // 1,572,864
pub const EXPERT_W1_SCALE_OFF: u64 = EXPERT_W1_DATA_OFF + EXPERT_W1_DATA_BYTES;
pub const EXPERT_W1_SCALE_BYTES: u64 = (EXPERT_INTER * EXPERT_LATENT / 32) as u64; // 98,304
pub const EXPERT_W2_DATA_OFF: u64 = EXPERT_W1_SCALE_OFF + EXPERT_W1_SCALE_BYTES;
pub const EXPERT_W2_DATA_BYTES: u64 = (EXPERT_LATENT * EXPERT_INTER / 2) as u64; // 1,572,864
pub const EXPERT_W2_SCALE_OFF: u64 = EXPERT_W2_DATA_OFF + EXPERT_W2_DATA_BYTES;
pub const EXPERT_W2_SCALE_BYTES: u64 = (EXPERT_LATENT * EXPERT_INTER / 32) as u64; // 98,304
pub const EXPERT_STRIDE_BYTES: u64 = EXPERT_W2_SCALE_OFF + EXPERT_W2_SCALE_BYTES; // 3,342,336

/// Per-token FP8 DSA KV+Index row: `K[256] + V[256] + IK[128] + scales[5 x f32] + 12 B pad = 672 B`.
pub const DSA_FP8_ROW_BYTES: usize = 672;
pub const DSA_TOKEN_ALL_LAYERS_BYTES: usize = NUM_DSA_LAYERS * DSA_FP8_ROW_BYTES; // 5,376 B

/// Per-GDP-layer recurrent state layout (FP32, 4 KiB-aligned = `991,232 B`).
pub const GDP_CONV_Q_OFF: u64 = 0;
pub const GDP_CONV_Q_BYTES: u64 = (3 * 3072 * 4) as u64; // 36,864
pub const GDP_CONV_K_OFF: u64 = GDP_CONV_Q_OFF + GDP_CONV_Q_BYTES;
pub const GDP_CONV_K_BYTES: u64 = (3 * 9216 * 4) as u64; // 110,592
pub const GDP_CONV_V_OFF: u64 = GDP_CONV_K_OFF + GDP_CONV_K_BYTES;
pub const GDP_CONV_V_BYTES: u64 = (3 * 4608 * 4) as u64; // 55,296
pub const GDP_STATE_S_OFF: u64 = GDP_CONV_V_OFF + GDP_CONV_V_BYTES;
pub const GDP_STATE_S_BYTES: u64 = (24 * 64 * 128 * 4) as u64; // 786,432
pub const GDP_LAYER_STATE_BYTES: u64 = 991_232; // round_up_4k(989,184)
pub const GDP_TOTAL_STATE_BYTES: u64 = (NUM_GDP_LAYERS as u64) * GDP_LAYER_STATE_BYTES; // 31,719,424 B

pub const MIXER_GDP: u32 = 0;
pub const MIXER_DSA: u32 = 1;

pub const FFN_NONE: u32 = 0;
pub const FFN_DENSE: u32 = 1;
pub const FFN_MOE: u32 = 2;

/// Maximum prefill micro-batch size for the Ring-0 NemoChonk scratch arena.
pub const NC_MAX_BATCH: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkBlockOffsets {
    pub mixer_kind: u32,
    pub ffn_kind: u32,
    pub mixer_idx: u32,
    pub _pad: u32,
    // Mixer wide-residual reader/norm + writer (FP32)
    pub mixer_read_logit: u64,
    pub mixer_norm: u64,
    pub mixer_write_logit: u64,
    pub mixer_retention_logit: u64,
    // Mixer projections (BF16)
    pub wq: u64,
    pub wk: u64,
    pub wv: u64,
    pub wo: u64,
    // GDP-only weights (0 for DSA): BF16 mats + FP32 vectors
    pub wo_gate: u64,
    pub w_beta: u64,
    pub w_decay: u64,
    pub q_conv1d: u64,
    pub k_conv1d: u64,
    pub v_conv1d: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub o_norm: u64,
    // DSA-only indexer weights (0 for GDP): BF16 mats + FP32 norms/biases
    pub idx_wq_b: u64,
    pub idx_wk: u64,
    pub idx_weights_proj: u64,
    pub idx_q_norm_w: u64,
    pub idx_q_norm_b: u64,
    pub idx_k_norm_w: u64,
    pub idx_k_norm_b: u64,
    // FFN wide-residual reader/norm + writer (FP32, 0 when FFN_NONE)
    pub ffn_read_logit: u64,
    pub ffn_norm: u64,
    pub ffn_write_logit: u64,
    pub ffn_retention_logit: u64,
    // Shared expert (4096) or dense FFN (12288) projections (BF16, 0 when FFN_NONE)
    pub ffn_w1: u64,
    pub ffn_w2: u64,
    // Shortcut MoE branch (0 when FFN != FFN_MOE)
    pub sc_read_logit: u64,
    pub sc_norm: u64,
    pub router_w: u64,
    pub router_bias: u64,
    pub down_proj: u64,
    pub up_proj: u64,
    pub latent_norm: u64,
    pub experts_off: u64,
}

impl Default for NemoChonkBlockOffsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_blocks: u32,
    pub num_gdp_layers: u32,
    pub num_dsa_layers: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub expert_latent: u32,
    pub expert_inter: u32,
    pub dense_inter: u32,
    pub dsa_topk: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub routed_scale: f32,
    pub vram_file_off: u64,
    pub vram_total_bytes: u64,
    pub embed_file_off: u64,
    pub embed_total_bytes: u64,
    // Final readout + LM head inside Region A (GDDR7)
    pub readout_logit_off: u64, // FP32 [3]
    pub final_norm_off: u64,    // FP32 [3072]
    pub lm_head_off: u64,       // BF16 [262144, 3072]
    pub _reserved: [u64; 5],
    pub blocks: [NemoChonkBlockOffsets; NUM_BLOCKS],
}

impl NemoChonkHeader {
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
        // SAFETY: `NemoChonkHeader` is `#[repr(C)]` POD with validated magic/version and length.
        let hdr = unsafe { &*(bytes.as_ptr() as *const Self) };
        if hdr.num_blocks as usize != NUM_BLOCKS
            || hdr.hidden_size as usize != HIDDEN_SIZE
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
}

/// Canonical NemoChonk `sm_120a` kernel indices matching `tools/build_kernels.py` `NEMOCHONK_KERNEL_NAMES`.
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcKernelId {
    InitWide = 0,
    WideReadNorm = 1,
    WideWrite = 2,
    Bf16Matvec = 3,
    Bf16Gemm = 4,
    ClampedRelu2 = 5,
    GdpConvSilu = 6,
    GdpRecur = 7,
    GdpGatedNorm = 8,
    LayerNorm = 9,
    DsaStoreFp8 = 10,
    DsaIndexScore = 11,
    DsaTopk2048 = 12,
    DsaMqaAttn = 13,
    MoeRouterTopk10 = 14,
    MoeGroupCsr = 15,
    MoeMxfp4UpDecode = 16,
    MoeMxfp4DownMixDecode = 17,
    MoeMxfp4UpBatch = 18,
    MoeMxfp4DownBatch = 19,
    MoeMixNormBatch = 20,
    LmHeadSample1 = 21,
    LmHeadSample2 = 22,
}

pub type NcKernelBundle<'a> = crate::bundle::KernelBundle<'a, NUM_KERNELS>;

#[inline]
pub fn parse_kernel_bundle(raw: &[u8]) -> Option<NcKernelBundle<'_>> {
    crate::bundle::KernelBundle::parse(raw, &KERNEL_MAGIC, KERNEL_VERSION)
}

/// Fixed offsets inside the Ring-0 NemoChonk activation scratch arena (`128 MiB`, sized for `B <= 256`).
pub mod scratch {
    pub const ARENA_BYTES: u64 = 128 * 1024 * 1024;

    pub const SCALARS: u64 = 0x0000_0000;
    pub const SCALAR_POS: u64 = SCALARS;           // u32 (starting position of current batch)
    pub const SCALAR_BATCH: u64 = SCALARS + 4;     // u32 (1..=256)
    pub const SCALAR_INV_TEMP: u64 = SCALARS + 8;  // f32 (0.0 = greedy argmax)
    pub const SCALAR_SEED: u64 = SCALARS + 16;     // u64
    pub const SCALAR_OUT_TOK: u64 = SCALARS + 24;  // u32 (bit 31 = non-finite sentinel)

    pub const EMBED_BF16: u64 = 0x0001_0000;       // 1.5 MiB [256, 3072] BF16
    pub const STREAMS: u64 = 0x0020_0000;          // 9.0 MiB [256, 3, 3072] FP32
    pub const X_BUF: u64 = 0x00B0_0000;            // 3.0 MiB [256, 3072] FP32
    pub const SKIP_BUF: u64 = 0x00E0_0000;         // 3.0 MiB [256, 3072] FP32
    pub const UPDATE_BUF: u64 = 0x0110_0000;       // 3.0 MiB [256, 3072] FP32
    pub const ROUTED_BUF: u64 = 0x0140_0000;       // 3.0 MiB [256, 3072] FP32

    // GDP/DSA mixer workspace (union in memory: 256 tokens max)
    pub const MIX_Q: u64 = 0x0170_0000;            // 4.0 MiB [256, 4096] FP32 (3072 GDP / 4096 DSA)
    pub const MIX_K: u64 = 0x01B0_0000;            // 9.0 MiB [256, 9216] FP32 (9216 GDP / 256 DSA)
    pub const MIX_V: u64 = 0x0240_0000;            // 4.5 MiB [256, 4608] FP32 (4608 GDP / 256 DSA)
    pub const MIX_GATE: u64 = 0x0288_0000;         // 1.5 MiB [256, 1536] FP32
    pub const MIX_BETA: u64 = 0x02A0_0000;         // 128 KiB [256, 72] FP32
    pub const MIX_DECAY: u64 = 0x02A2_0000;        // 64 KiB  [256, 24] FP32
    pub const MIX_Y: u64 = 0x02A4_0000;            // 4.0 MiB [256, 4096] FP32 (1536 GDP / 4096 DSA)

    // DSA indexer scratch (aliased safely after MIX_Y)
    pub const IDX_TMP: u64 = 0x02E4_0000;          // 3.0 MiB [256, 3072] FP32
    pub const IDX_IQ: u64 = 0x0314_0000;           // 512 KiB [256, 512] FP32
    pub const IDX_IK: u64 = 0x031C_0000;           // 128 KiB [256, 128] FP32
    pub const IDX_IW: u64 = 0x031E_0000;           // 16 KiB  [256, 4] FP32
    pub const IDX_SCORES: u64 = 0x0320_0000;       // 4.0 MiB [1,048,576] u32 (for 1 query at a time)
    pub const IDX_TOPK_IDS: u64 = 0x0360_0000;     // 2.0 MiB [256, 2048] u32

    // FFN / MoE scratch (256 tokens max)
    pub const FFN_HIDDEN: u64 = 0x0380_0000;       // 12.0 MiB [256, 12288] FP32
    pub const ROUTER_LOGITS: u64 = 0x0440_0000;    // 512 KiB [256, 512] FP32
    pub const TOP_IDS: u64 = 0x0448_0000;          // 16 KiB  [256, 10] u32
    pub const TOP_WEIGHTS: u64 = 0x0448_4000;      // 16 KiB  [256, 10] FP32
    pub const LATENT_BUF: u64 = 0x0449_0000;       // 768 KiB [256, 768] FP32
    pub const NORMED_BUF: u64 = 0x0455_0000;       // 768 KiB [256, 768] FP32
    pub const MOE_MID: u64 = 0x0461_0000;          // 40.0 MiB [256, 10, 4096] FP32
    pub const MOE_PARTIAL: u64 = 0x06E1_0000;      // 7.5 MiB  [256, 10, 768] FP32

    // MoE CSR grouping metadata (`256 * 10 = 2560` pairs)
    pub const CSR_OFFSETS: u64 = 0x0760_0000;      // 4 KiB [513] u32
    pub const CSR_TOK: u64 = 0x0760_1000;          // 16 KiB [2560] u32
    pub const CSR_DST: u64 = 0x0760_5000;          // 16 KiB [2560] u32
    pub const CSR_ACTIVE_E: u64 = 0x0760_9000;     // 4 KiB [512] u32
    pub const CSR_NUM_ACTIVE: u64 = 0x0760_A000;   // 64 B [1] u32

    // Sampling stage 1/2 scratch
    pub const SAMPLE_VALS: u64 = 0x0761_0000;      // 4 KiB [256] f32
    pub const SAMPLE_IDS: u64 = 0x0761_1000;       // 4 KiB [256] u32
}

// ---------------------------------------------------------------------------
// `#[repr(C)]` CUDA 13.5 `sm_120a` `c[0x0][0x380..]` kernel parameter structs
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcInitWide {
    pub streams: u64,
    pub embed_bf16: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcWideReadNorm {
    pub out_x: u64,
    pub streams: u64,
    pub read_logit: u64,
    pub norm_w: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcWideWrite {
    pub streams: u64,
    pub write_logit: u64,
    pub retention_logit: u64,
    pub y: u64,
    pub extra: u64, // 0 if none
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcBf16Linear {
    pub out: u64,
    pub x: u64,
    pub w: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcClampedRelu2 {
    pub x: u64,
    pub batch_ptr: u64,
    pub row_len: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpConvSilu {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub beta: u64,
    pub decay: u64,
    pub conv_q_w: u64,
    pub conv_k_w: u64,
    pub conv_v_w: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub state_base: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpRecur {
    pub y: u64,
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub gate: u64,
    pub beta: u64,
    pub decay: u64,
    pub state_s: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpGatedNorm {
    pub y: u64,
    pub o_norm: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcLayerNorm {
    pub out: u64,
    pub x: u64,
    pub w: u64,
    pub b: u64,
    pub batch_ptr: u64,
    pub dim: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaStoreFp8 {
    pub k: u64,
    pub v: u64,
    pub ik: u64,
    pub kv_layer_base: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaIndexScore {
    pub scores_out: u64,
    pub iq: u64,
    pub iw: u64,
    pub kv_layer_base: u64,
    pub pos_ptr: u64,
    pub row_idx: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaTopk2048 {
    pub topk_ids_out: u64,
    pub scores_in: u64,
    pub pos_ptr: u64,
    pub row_idx: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaMqaAttn {
    pub y_out: u64,
    pub q: u64,
    pub kv_layer_base: u64,
    pub topk_ids: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeRouter {
    pub logits: u64,
    pub bias: u64,
    pub ids_out: u64,
    pub weights_out: u64,
    pub batch_ptr: u64,
    pub routed_scale: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeGroupCsr {
    pub top_ids: u64,
    pub csr_offsets: u64,
    pub csr_tok: u64,
    pub csr_dst: u64,
    pub csr_active_e: u64,
    pub csr_num_active: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMxfp4Decode {
    pub out: u64,
    pub x: u64,
    pub experts_base: u64,
    pub top_ids: u64,
    pub top_weights: u64,
    pub latent_norm: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMxfp4Batch {
    pub out: u64,
    pub x: u64,
    pub experts_base: u64,
    pub csr_offsets: u64,
    pub csr_tok: u64,
    pub csr_dst: u64,
    pub csr_active_e: u64,
    pub csr_num_active: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMixNormBatch {
    pub out_normed: u64,
    pub partial: u64,
    pub top_weights: u64,
    pub latent_norm: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcLmHeadSample1 {
    pub vals_out: u64,
    pub ids_out: u64,
    pub x_final: u64,
    pub lm_head_w: u64,
    pub batch_ptr: u64,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub pos_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcLmHeadSample2 {
    pub out_tok_ptr: u64,
    pub vals_in: u64,
    pub ids_in: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_expert_layout_alignment() {
        assert_eq!(EXPERT_STRIDE_BYTES, 3_342_336);
        assert_eq!(EXPERT_STRIDE_BYTES % 256, 0);
        assert_eq!(EXPERT_W1_SCALE_OFF % 256, 0);
        assert_eq!(EXPERT_W2_DATA_OFF % 256, 0);
        assert_eq!(EXPERT_W2_SCALE_OFF % 256, 0);
        assert_eq!(DSA_FP8_ROW_BYTES % 16, 0);
        assert_eq!(GDP_LAYER_STATE_BYTES % 4096, 0);
        assert!(NemoChonkHeader::SIZE <= 16_384);
        assert_eq!(size_of::<NemoChonkBlockOffsets>(), 320);
    }
}
