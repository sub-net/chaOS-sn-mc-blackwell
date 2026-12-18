//! Mistral 5 NemoChonk-Nano-95B (`CHNC4MX4` v2 / `CHNCKERN` v2) binary model format,
//! `sm_120a` kernel descriptor ABI, and scratch/state layouts.
//!
//! v2 upgrades over v1:
//! - Native bit-exact MXFP8 (`FP8 E4M3FN` + `UE8M0` block-32) for all 112 `qscale_weight` matrices
//!   (dense FFNs, shared experts, DSA projections, MTP projections).
//! - Fused projections (`w_qkvgbd` GDP, `w_qkv`/`w_idx_kw` DSA, `w_router_down` MoE).
//! - Per-row INT8 `lm_head` (`[262144, 3072]` `i8` + `[262144]` `f32` scales).
//! - Embedded native 1-layer MoE MTP weights (`NemoChonkMtpOffsets`).
//! - Split DSA KV (`544 B/row`) + contiguous FP8 index-key cache (`128 B/row` + `4 B/row` scale).

use core::mem::size_of;

pub use crate::bundle::KernelMeta;

pub const MODEL_MAGIC: [u8; 8] = *b"CHNC4MX4";
pub const MODEL_VERSION: u32 = 2;

pub const FLAG_HAS_MTP: u32 = 1 << 0;
pub const FLAG_I8_LM_HEAD: u32 = 1 << 1;
pub const FLAG_NATIVE_MXFP8: u32 = 1 << 2;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHNCKERN";
pub const KERNEL_VERSION: u32 = 19;
pub const NUM_KERNELS: usize = 82;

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
pub const GDP_QKV_GATE_DIM: usize = 3072 + 9216 + 4608 + 1536; // 18,432 (MXFP4)
pub const GDP_BETA_DECAY_DIM: usize = 72 + 24; // 96 (exact BF16)
pub const GDP_QKVGBD_DIM: usize = GDP_QKV_GATE_DIM + GDP_BETA_DECAY_DIM; // 18,528
pub const DSA_Q_HEADS: usize = 16;
pub const DSA_KV_HEADS: usize = 1;
pub const DSA_HEAD_DIM: usize = 256;
pub const DSA_QKV_DIM: usize = 4096 + 256 + 256; // 4,608
pub const DSA_IDX_KW_DIM: usize = 128 + 4; // 132
pub const DSA_IDX_HEADS: usize = 4;
pub const DSA_IDX_DIM: usize = 128;
pub const DSA_TOPK: usize = 2048;
pub const MOE_ROUTER_DOWN_DIM: usize = NUM_EXPERTS + EXPERT_LATENT; // 1,280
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

/// Per-token FP8 DSA KV row (`K[256] + V[256] + scales[4 x f32] + 16 B pad = 544 B`, 16B-aligned).
/// Index keys (`IK[128]` FP8 + `ik_sc` f32) live in separate contiguous per-layer arrays for
/// 100% cacheline-dense sparse index scoring.
pub const DSA_KV_ROW_BYTES: usize = 544;
pub const DSA_IK_ROW_BYTES: usize = 128;
pub const DSA_IK_SC_BYTES: usize = 4;
pub const DSA_TOKEN_ALL_LAYERS_BYTES: usize =
    NUM_DSA_LAYERS * (DSA_KV_ROW_BYTES + DSA_IK_ROW_BYTES + DSA_IK_SC_BYTES); // 5,408 B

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
/// FP8 E4M3 compressed GDP prefix state per layer: exact FP32 conv hist (202,752 B)
/// + FP8 E4M3 S[24,64,128] (196,608 B) + FP32 row scales (6,144 B) = 405,504 B (exact 4 KiB multiple!).
pub const GDP_PREFIX_LAYER_BYTES: u64 = 405_504;
pub const GDP_PREFIX_TOTAL_BYTES: u64 = (NUM_GDP_LAYERS as u64) * GDP_PREFIX_LAYER_BYTES; // 12,976,128 B (~12.38 MiB)

pub const MIXER_GDP: u32 = 0;
pub const MIXER_DSA: u32 = 1;

pub const FFN_NONE: u32 = 0;
pub const FFN_DENSE: u32 = 1;
pub const FFN_MOE: u32 = 2;

/// Maximum unified (dense + sparse) prefill micro-batch size for the 674 MiB scratch arena.
pub const NC_MAX_BATCH: usize = 1024;
/// Stage-1 LM head grid size (`4 * 188` SMs on RTX PRO 6000 = zero tail wave).
pub const LM_HEAD_GRID: u32 = 752;
/// Maximum simultaneous tokens sampled in one `LmHeadSample1/2` pass (multi-batch / MTP verify).
pub const NC_MAX_SAMPLE_BATCH: usize = 16;
/// Maximum concurrent continuous-batching active slots.
pub const NC_MAX_ACTIVE_SLOTS: usize = 8;
/// Maximum speculative verify batch size (1 anchor + up to 15 drafts: 3 MTP + host suffix/grammar).
pub const NC_MAX_VERIFY_BATCH: usize = 16;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkMtpOffsets {
    pub mtp_norm_e: u64,    // FP32 [3072]
    pub mtp_norm_h: u64,    // FP32 [3072]
    pub mtp_linear: u64,    // MXFP8 [3072, 6144]
    pub mtp_norm: u64,      // FP32 [3072]
    pub attn_norm: u64,     // FP32 [3072]
    pub w_qkv: u64,         // MXFP8 [4608, 3072]
    pub wo: u64,            // MXFP8 [3072, 4096]
    pub idx_wq_b: u64,      // MXFP8 [512, 3072]
    pub w_idx_kw: u64,      // BF16 [132, 3072]
    pub idx_q_norm_w: u64,  // FP32 [3072]
    pub idx_q_norm_b: u64,  // FP32 [3072]
    pub idx_k_norm_w: u64,  // FP32 [128]
    pub idx_k_norm_b: u64,  // FP32 [128]
    pub ffn_norm: u64,      // FP32 [3072]
    pub shared_w1: u64,     // MXFP8 [4096, 3072]
    pub shared_w2: u64,     // MXFP8 [3072, 4096]
    pub sc_norm: u64,       // FP32 [3072]
    pub w_router_down: u64, // BF16 [1280, 3072]
    pub router_bias: u64,   // FP32 [512]
    pub up_proj: u64,       // BF16 [3072, 768]
    pub latent_norm: u64,   // FP32 [768]
    pub experts_off: u64,   // 512 native MXFP4 experts
    pub _pad: [u64; 2],
}

impl Default for NemoChonkMtpOffsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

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
    // Mixer projections:
    // - GDP: `wq` = fused BF16 `w_qkvgbd` [18528, 3072], `wo` = BF16 [3072, 1536]
    // - DSA: `wq` = fused MXFP8 `w_qkv` [4608, 3072], `wo` = MXFP8 [3072, 4096]
    pub wq: u64,
    pub wk: u64,
    pub wv: u64,
    pub wo: u64,
    // GDP-only vectors (FP32, 0 for DSA)
    pub wo_gate: u64,
    pub w_beta: u64,
    pub w_decay: u64,
    pub q_conv1d: u64,
    pub k_conv1d: u64,
    pub v_conv1d: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub o_norm: u64,
    // DSA-only indexer weights: `idx_wq_b` MXFP8 [512, 3072], `idx_wk` fused BF16 [132, 3072]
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
    // Shared expert (4096) or dense FFN (12288) projections (MXFP8, 0 when FFN_NONE)
    pub ffn_w1: u64,
    pub ffn_w2: u64,
    // Shortcut MoE branch (`router_w` = fused BF16 [1280, 3072], `up_proj` BF16 [3072, 768])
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
    // Final readout + per-row INT8 LM head inside Region A (GDDR7)
    pub readout_logit_off: u64, // FP32 [3]
    pub final_norm_off: u64,    // FP32 [3072]
    pub lm_head_off: u64,       // INT8 [262144, 3072] followed immediately by f32[262144] scales
    pub _reserved: [u64; 5],
    pub mtp: NemoChonkMtpOffsets,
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

    #[inline]
    pub const fn has_mtp(&self) -> bool {
        (self.flags & FLAG_HAS_MTP) != 0 && self.mtp.experts_off != 0
    }
}

/// Canonical NemoChonk `sm_120a` kernel indices matching `tools/build_kernels.py` `NEMOCHONK_KERNEL_NAMES`.
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcKernelId {
    InitWide = 0,
    WideReadNorm = 1,
    WideReadNormDual = 2,
    WideWrite = 3,
    Bf16Matvec = 4,
    Bf16Gemm = 5,
    Mxfp8Matvec = 6,
    QuantMxfp8 = 7,
    Mxfp8Gemm = 8,
    ClampedRelu2 = 9,
    GdpConvSilu = 10,
    GdpRecur = 11,
    GdpGatedNorm = 12,
    LayerNorm = 13,
    DsaStoreFp8 = 14,
    DsaIndexScoreBatch = 15,
    DsaTopk2048Batch = 16,
    DsaMqaSplitk = 17,
    DsaMqaReduce = 18,
    MoeRouterTopk10 = 19,
    MoeMxfp4UpDecode = 20,
    MoeMxfp4DownDecode = 21,
    QuantMxfp4 = 22,
    MoeGroupTiles = 23,
    MoeMxfp4UpTc = 24,
    MoeMxfp4DownTc = 25,
    MoeMixNormBatch = 26,
    LmHeadSample1I8 = 27,
    LmHeadSample2 = 28,
    MbGdpConvSilu = 29,
    MbGdpRecur = 30,
    MbDsaStoreFp8 = 31,
    MbDsaIndexScore = 32,
    MbDsaTopk2048 = 33,
    MbDsaMqaSplitk = 34,
    WideReadNormRaw = 35,
    MtpCombine = 36,
    RmsNormDual = 37,
    AddResidualNorm = 38,
    GdpConvSiluSnap = 39,
    GdpRecurSnap = 40,
    LmHeadSample1I8Multi = 41,
    Bf16ToF32 = 42,
    VisRmsNorm = 43,
    VisRope2d = 44,
    VisMha = 45,
    VisSwiglu = 46,
    VisPatchMerge = 47,
    VisActOrCast = 48,
    Bf16MatvecMulti = 49,
    Mxfp8MatvecMulti = 50,
    QuantBf16ToMxfp8 = 51,
    QuantI8ToMxfp4 = 52,
    LmHeadSample1Mxfp4 = 53,
    MoeMxfp4UpMulti = 54,
    MoeMxfp4DownMulti = 55,
    QuantBf16ToNvfp4 = 56,
    Nvfp4Matvec = 57,
    Nvfp4GemmN32 = 58,
    Nvfp4Gemm = 59,
    Bf16TailStrided = 60,
    EmbedLookup = 61,
    MtpStepCtrl = 62,
    MtpCheckAccept = 63,
    GdpRollback = 64,
    GdpStatePackFp8 = 65,
    GdpStateUnpackFp8 = 66,
    GdpConvSiluPar = 67,
    GdpHistCommit = 68,
    Mxfp8GemmN32 = 69,
    QuantNvfp4 = 70,
    QuantMxfp8ToNvfp4 = 71,
    GdpWyPrep = 72,
    GdpWyRecur = 73,
    QuantI8ToQ2 = 74,
    LmHeadScreen1Q2 = 75,
    LmHeadScreen1Q2Multi = 76,
    LmHeadScreen2I8 = 77,
    MbGdpConvSiluSnap = 78,
    MbGdpRecurSnap = 79,
    Nvfp4GemmPf = 80,
    Bf16TailM4 = 81,
}

impl NcKernelId {
    /// True when this `sm_120a` shader executes `griddepcontrol.wait` (`ACQBULK`)
    /// before reading any producer-written VRAM buffer, making it safe to launch
    /// early via Blackwell QMD v5.0 Programmatic Dependent Launch (PDL).
    #[inline]
    pub const fn is_pdl_consumer(self) -> bool {
        !matches!(
            self,
            Self::InitWide
                | Self::Bf16ToF32
                | Self::QuantBf16ToMxfp8
                | Self::QuantI8ToMxfp4
                | Self::QuantI8ToQ2
                | Self::QuantBf16ToNvfp4
                | Self::QuantMxfp8ToNvfp4
                | Self::MoeMxfp4UpDecode
                | Self::MoeMxfp4DownDecode
                | Self::GdpStatePackFp8
                | Self::GdpStateUnpackFp8
        )
    }
}

pub type NcKernelBundle<'a> = crate::bundle::KernelBundle<'a, NUM_KERNELS>;

#[inline]
pub fn parse_kernel_bundle(raw: &[u8]) -> Option<NcKernelBundle<'_>> {
    crate::bundle::KernelBundle::parse(raw, &KERNEL_MAGIC, KERNEL_VERSION)
}

/// Fixed offsets inside the Ring-0 NemoChonk activation scratch arena (`674 MiB`, sized for `B <= 1024` up to `128K` / `B <= 512` up to `256K`).
pub mod scratch {
    /// 674 MiB total scratch arena (`418 MiB` B=1024 activations/MoE + `256 MiB` DSA IDX_SCORES).
    pub const ARENA_BYTES: u64 = 674 * 1024 * 1024;

    pub const SCALARS: u64 = 0x0000_0000;
    pub const SCALAR_POS: u64 = SCALARS;            // u32 (starting position of current batch)
    pub const SCALAR_BATCH: u64 = SCALARS + 4;      // u32 (1..=1024)
    pub const SCALAR_INV_TEMP: u64 = SCALARS + 8;   // f32 (0.0 = greedy argmax)
    pub const SCALAR_SEED: u64 = SCALARS + 16;      // u64
    pub const SCALAR_OUT_TOK: u64 = SCALARS + 24;   // u32[16] (24..88, bit 31 = non-finite sentinel)
    pub const SCALAR_SAMPLE_CNT: u64 = SCALARS + 88;   // u32 (1..=16)
    pub const SCALAR_SCORE_STRIDE: u64 = SCALARS + 92; // u32 (per-query stride in IDX_SCORES, >= pos + batch)
    pub const SCALAR_ACTIVE_SLOT: u64 = SCALARS + 96;  // u32 (active slot 0..7 for single-seq body)
    pub const SCALAR_MTP_POS: u64 = SCALARS + 100;     // u32 (starting position for MTP 1-layer DSA)
    pub const SCALAR_MTP_MODE: u64 = SCALARS + 104;    // u32 (0=draft from MTP_H_CUR, 1=draft from MTP_H_LAST, 2=batch sync)
    pub const SCALAR_SLOT_IDS: u64 = SCALARS + 108;    // u32[16] (108..172)
    pub const SCALAR_SLOT_POS: u64 = SCALARS + 172;    // u32[16] (172..236)
    pub const SCALAR_SLOT_INV_TEMP: u64 = SCALARS + 236; // f32[16] (236..300)
    pub const SCALAR_SLOT_SEED: u64 = SCALARS + 304;   // u64[16] (304..432, 8B-aligned)
    pub const SCALAR_DRAFT_IDS: u64 = SCALARS + 432;   // u32[8]  (432..464: [anchor, d0..d6])
    pub const SCALAR_ACCEPT: u64 = SCALARS + 464;      // u32     (464..468: accepted count 1..=8)
    pub const SCALAR_NEED_ROLLBACK: u64 = SCALARS + 468; // u32   (468..472: snap_idx 0..7 or 0xFFFFFFFF)
    pub const SCALAR_GDP_PACK_DST: u64 = SCALARS + 472; // u64    (472..480: indirect dst VA for FP8 pack/unpack)
    pub const SCALAR_GDP_PACK_SRC: u64 = SCALARS + 480; // u64    (480..488: indirect src VA for FP8 pack/unpack)

    pub const EMBED_BF16: u64 = 0x0001_0000;        // 6.0 MiB  [1024, 3072] BF16
    pub const MTP_EMBED_IN: u64 = 0x0061_0000;      // 64 KiB   [1, 3072] BF16 (MTP single-step input)
    pub const STREAMS: u64 = 0x0062_0000;           // 36.0 MiB [1024, 3, 3072] FP32
    pub const X_BUF: u64 = 0x02A2_0000;             // 12.0 MiB [1024, 3072] FP32
    pub const SKIP_BUF: u64 = 0x0362_0000;          // 12.0 MiB [1024, 3072] FP32
    pub const UPDATE_BUF: u64 = 0x0422_0000;        // 12.0 MiB [1024, 3072] FP32
    pub const ROUTED_BUF: u64 = 0x04E2_0000;        // 12.0 MiB [1024, 3072] FP32

    // Quantized activation buffers for MXFP8 & NVFP4/MXFP4 Tensor Core GEMMs (`B <= 1024`)
    pub const X_MXFP8_DATA: u64 = 0x05A2_0000;      // 12.0 MiB [1024, 12288] FP8 E4M3
    pub const X_MXFP8_SCALES: u64 = 0x0662_0000;    // 384 KiB  [1024, 384] UE8M0
    pub const X_MXFP4_DATA: u64 = 0x0668_0000;      // 8.0 MiB  [1024, 16384/2] E2M1
    pub const X_MXFP4_SCALES: u64 = 0x06E8_0000;    // 1.0 MiB  [1024, 16384/16] UE4M3/UE8M0
    // Dedicated routed-MoE MXFP4 input scratch (`B <= 1024, K = 768`) so shared FFN w1 overlaps MoeMxfp4UpTc!
    pub const MOE_X_MXFP4_DATA: u64 = 0x06F8_0000;  // 384 KiB  [1024, 768/2] E2M1
    pub const MOE_X_MXFP4_SCALES: u64 = 0x06FE_0000;//  64 KiB  [1024, 768/32] UE8M0

    // Fused mixer projections + outputs (`B <= 1024`):
    // - GDP: MIX_QKVGBD [1024, 18528] FP32 (72.38 MiB)
    // - DSA: MIX_QKV aliases MIX_QKVGBD [1024, 4608] FP32 (18.0 MiB)
    pub const MIX_QKVGBD: u64 = 0x06FF_0000;        // 72.38 MiB [1024, 18528] FP32
    pub const MIX_Y: u64 = 0x0B85_0000;             // 16.0 MiB  [1024, 4096] FP32 (1536 GDP / 4096 DSA)

    // DSA indexer + Split-K MQA scratch (`B <= 1024`)
    pub const IDX_TMP: u64 = 0x0C85_0000;           // 12.0 MiB  [1024, 3072] FP32
    pub const IDX_KW: u64 = 0x0D45_0000;            // 576 KiB   [1024, 132] FP32 (ik[128] + iw[4])
    pub const IDX_IK: u64 = 0x0D4E_0000;            // 512 KiB   [1024, 128] FP32 (normed ik)
    pub const IDX_IQ: u64 = 0x0D56_0000;            // 2.0 MiB   [1024, 512] FP32
    pub const IDX_TOPK_IDS: u64 = 0x0D76_0000;      // 8.0 MiB   [1024, 2048] u32
    pub const MQA_SPLIT: u64 = 0x0DF6_0000;         // 32.25 MiB [1024, 2, 16, 258] or [1, 32, 16, 258] FP32
    // Large 256 MiB DSA indexer score buffer (`0x1A20_0000..0x2A20_0000`, B=1024 up to 128K / B=512 up to 256K!)
    pub const IDX_SCORES: u64 = 0x1A20_0000;
    // Chunk-16 WY GDP scratch (`68.27 MiB` for B=1024), aliasing upper `176 MiB` of `IDX_SCORES` during GDP layers
    // (`0..80 MiB` of `IDX_SCORES` holds `out_qkvgbd` [1024, 18528] FP32 = `72.38 MiB`).
    pub const WY_SCRATCH: u64 = IDX_SCORES + 0x0500_0000;

    // FFN / MoE scratch (`B <= 1024`)
    pub const FFN_HIDDEN: u64 = 0x0FFA_0000;        // 48.0 MiB  [1024, 12288] FP32
    pub const ROUTER_DOWN: u64 = 0x12FA_0000;       // 5.0 MiB   [1024, 1280] FP32 (router[512] + latent[768])
    pub const TOP_IDS: u64 = 0x134A_0000;           // 64 KiB    [1024, 10] u32
    pub const TOP_WEIGHTS: u64 = 0x134B_0000;       // 64 KiB    [1024, 10] FP32
    pub const NORMED_BUF: u64 = 0x134C_0000;        // 3.0 MiB   [1024, 768] FP32
    pub const MOE_MID_F32: u64 = 0x137C_0000;       // 192 KiB   [10, 4096] FP32 (legacy decode B=1)
    pub const MOE_MID_MXFP4: u64 = 0x137F_0000;     // 20.0 MiB  [10240, 2048] E2M1 (batched TC MoE)
    pub const MOE_MID_BF16: u64 = MOE_MID_MXFP4;    // [80, 4096] BF16 (multi-token decode/verify MoE)
    pub const MOE_MID_SCALES: u64 = 0x14BF_0000;    // 1.25 MiB  [10240, 128] UE8M0
    pub const MOE_PARTIAL: u64 = 0x14D3_0000;       // 30.0 MiB  [10240, 768] FP32

    // MoE CSR + 32-token tile metadata (`1024 * 10 = 10240` pairs, <= 832 tiles)
    pub const CSR_OFFSETS: u64 = 0x16B3_0000;       // 4 KiB  [513] u32
    pub const CSR_TOK: u64 = 0x16B3_1000;           // 48 KiB [10240] u32
    pub const CSR_DST: u64 = 0x16B3_D000;           // 48 KiB [10240] u32
    pub const CSR_TILE_META: u64 = 0x16B4_9000;     // 16 KiB [4096] u32 (eid << 16 | count)
    pub const CSR_TILE_OFF: u64 = 0x16B4_D000;      // 16 KiB [4096] u32 (start index in csr_tok/dst)
    pub const CSR_NUM_TILES: u64 = 0x16B5_1000;     // 4 KiB  [1] u32

    // Sampling stage 1/2 scratch (`LM_HEAD_GRID = 752` x `16` sample slots)
    pub const SAMPLE_VALS: u64 = 0x16B5_2000;       // 64 KiB [16, 752] f32
    pub const SAMPLE_IDS: u64 = 0x16B6_2000;        // 64 KiB [16, 752] u32
    // Two-stage 2-bit LM head screening scratch (aliases dead MIX_QKVGBD during lm_head!)
    pub const SCREEN_CAND_VALS: u64 = MIX_QKVGBD;               // 192.5 KiB [16, 3008] f32
    pub const SCREEN_CAND_IDS: u64 = MIX_QKVGBD + 0x0004_0000;  // 192.5 KiB [16, 3008] u32

    // Host prefill staging buffer (`6.0 MiB` for `1024 * 3072` BF16)
    pub const PF_STAGE_BF16: u64 = 0x16B8_0000;

    // MTP hidden states & projection scratch (`0x1718_0000..0x1A19_0000`, 48 MiB)
    pub const H_RAW_BUF: u64 = 0x1718_0000;         // 12.0 MiB [1024, 3072] FP32
    pub const MTP_H_LAST: u64 = 0x17D8_0000;        // 64 KiB   [3072] FP32
    pub const MTP_H_CUR: u64 = 0x17D9_0000;         // 12.0 MiB [1024, 3072] FP32
    pub const MTP_Z: u64 = 0x1899_0000;             // 24.0 MiB [1024, 6144] FP32
}

/// Pixtral 30-layer 1540px Ring-0 ViT (`vision_encoder` + `patch_merger` + `vision_language_adapter`)
/// fixed 256-byte-aligned GDDR7 weight and scratch layouts.
pub mod nc_vis {
    pub const PATCH_SIZE: usize = 14;
    pub const SPATIAL_MERGE: usize = 2;
    pub const PATCH_DIM: usize = 3 * PATCH_SIZE * PATCH_SIZE; // 588
    pub const PATCH_DIM_PAD: usize = 640; // 10 * 64 (exact k_nc_bf16_gemm tile multiple)
    pub const HIDDEN: usize = 2048;
    pub const HEADS: usize = 16;
    pub const HEAD_DIM: usize = 128;
    pub const INTER: usize = 6144;
    pub const DEPTH: usize = 30;
    pub const MERGER_IN: usize = HIDDEN * SPATIAL_MERGE * SPATIAL_MERGE; // 8192
    pub const OUT_HIDDEN: usize = 3072;
    pub const MAX_PATCHES: usize = 4096; // up to 64x64 patches (896x896 px -> 1024 tokens, 6 MiB output)
    pub const MAX_MERGED: usize = MAX_PATCHES / (SPATIAL_MERGE * SPATIAL_MERGE); // 1024

    const fn align256(x: u64) -> u64 {
        (x + 255) & !255
    }

    // Weight buffer layout (all linears BF16; RMSNorm vectors FP32)
    pub const W_PATCH_W: u64 = 0; // [2048, 640] BF16
    pub const W_LN_PRE: u64 = align256(W_PATCH_W + (HIDDEN * PATCH_DIM_PAD * 2) as u64); // [2048] FP32
    pub const W_BLOCKS_BASE: u64 = align256(W_LN_PRE + (HIDDEN * 4) as u64);

    pub const BLK_ATTN_NORM: u64 = 0; // [2048] FP32
    pub const BLK_QKV_W: u64 = align256(BLK_ATTN_NORM + (HIDDEN * 4) as u64); // [6144, 2048] BF16
    pub const BLK_WO_W: u64 = align256(BLK_QKV_W + (3 * HIDDEN * HIDDEN * 2) as u64); // [2048, 2048] BF16
    pub const BLK_FFN_NORM: u64 = align256(BLK_WO_W + (HIDDEN * HIDDEN * 2) as u64); // [2048] FP32
    pub const BLK_W13_W: u64 = align256(BLK_FFN_NORM + (HIDDEN * 4) as u64); // [12288, 2048] BF16
    pub const BLK_W2_W: u64 = align256(BLK_W13_W + (2 * INTER * HIDDEN * 2) as u64); // [2048, 6144] BF16
    pub const BLK_STRIDE: u64 = align256(BLK_W2_W + (HIDDEN * INTER * 2) as u64);

    pub const W_PRE_PROJ_NORM: u64 = W_BLOCKS_BASE + (DEPTH as u64) * BLK_STRIDE; // [2048] FP32
    pub const W_MERGER_W: u64 = align256(W_PRE_PROJ_NORM + (HIDDEN * 4) as u64); // [2048, 8192] BF16
    pub const W_ADAPTER_IN: u64 = align256(W_MERGER_W + (HIDDEN * MERGER_IN * 2) as u64); // [3072, 2048] BF16
    pub const W_ADAPTER_OUT: u64 = align256(W_ADAPTER_IN + (OUT_HIDDEN * HIDDEN * 2) as u64); // [3072, 3072] BF16
    pub const WEIGHTS_TOTAL_BYTES: u64 =
        align256(W_ADAPTER_OUT + (OUT_HIDDEN * OUT_HIDDEN * 2) as u64);

    // Vision activation scratch arena (`512 MiB`, allocated only when `want_vision == true`)
    pub const SCRATCH_BYTES: u64 = 512 * 1024 * 1024;
    pub const S_SCALARS: u64 = 0x0000_0000;
    pub const S_SCALAR_NPATCHES: u64 = S_SCALARS;      // u32
    pub const S_SCALAR_GRID_H: u64 = S_SCALARS + 4;    // u32
    pub const S_SCALAR_GRID_W: u64 = S_SCALARS + 8;    // u32
    pub const S_SCALAR_NMERGED: u64 = S_SCALARS + 12;  // u32
    pub const S_PATCHES_BF16: u64 = 0x0000_1000;       // 5 MiB  [4096, 640] BF16
    pub const S_PATCHES_F32: u64 = 0x0080_0000;        // 10 MiB [4096, 640] FP32
    pub const S_X: u64 = 0x0180_0000;                  // 32 MiB [4096, 2048] FP32
    pub const S_NORM: u64 = 0x0380_0000;               // 32 MiB [4096, 2048] FP32
    pub const S_QKV: u64 = 0x0580_0000;                // 96 MiB [4096, 6144] FP32
    pub const S_ATTN_OUT: u64 = 0x0B80_0000;           // 32 MiB [4096, 2048] FP32 (reused for MERGED_IN [1024, 8192] & ADAPTER_MID)
    pub const S_FFN_13: u64 = 0x0D80_0000;             // 192 MiB [4096, 12288] FP32
    pub const S_FFN_ACT: u64 = 0x1980_0000;            // 96 MiB [4096, 6144] FP32
    pub const S_OUT_BF16: u64 = 0x1F80_0000;           // 6 MiB  [1024, 3072] BF16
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
pub struct PNcWideReadNormDual {
    pub out_x0: u64,
    pub out_x1: u64,
    pub streams: u64,
    pub read_logit0: u64,
    pub norm_w0: u64,
    pub read_logit1: u64,
    pub norm_w1: u64,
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
pub struct PNcMxfp8Matvec {
    pub out: u64,
    pub x: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcQuantMxfp8 {
    pub out_data: u64,
    pub out_scales: u64,
    pub x: u64,
    pub batch_ptr: u64,
    pub k_in: u32,
    pub x_stride: u32,
    pub x_col_off: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMxfp8Gemm {
    pub out: u64,
    pub x_data: u64,
    pub x_scales: u64,
    pub w_data: u64,
    pub w_scales: u64,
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
    pub qkvgbd: u64,
    pub conv_q_w: u64,
    pub conv_k_w: u64,
    pub conv_v_w: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub state_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpRecur {
    pub y: u64,
    pub qkvgbd: u64,
    pub state_s: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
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
    pub x_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaStoreFp8 {
    pub qkv: u64, // stride DSA_QKV_DIM (4608): K@4096, V@4352
    pub ik: u64,  // stride 128
    pub kv_layer_base: u64,
    pub ik_layer_base: u64,
    pub ik_sc_layer_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaIndexScoreBatch {
    pub scores_out: u64, // u16[B, score_stride]
    pub iq: u64,         // f32[B, 512]
    pub idx_kw: u64,     // f32[B, 132] (iw at +128)
    pub ik_layer_base: u64,
    pub ik_sc_layer_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub score_stride_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaTopk2048Batch {
    pub topk_ids_out: u64,
    pub scores_in: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub score_stride_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaMqaSplitk {
    pub split_out: u64, // f32[B, n_splits, 16, 260] (m, l, pad, pad, o[256])
    pub qkv: u64,       // stride DSA_QKV_DIM (4608), Q@0
    pub kv_layer_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub topk_ids: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub n_splits: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaMqaReduce {
    pub y_out: u64, // f32[B, 4096]
    pub split_in: u64,
    pub batch_ptr: u64,
    pub n_splits: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeRouter {
    pub router_down: u64, // stride MOE_ROUTER_DOWN_DIM (1280), logits@0
    pub bias: u64,
    pub ids_out: u64,
    pub weights_out: u64,
    pub batch_ptr: u64,
    pub routed_scale: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMxfp4Decode {
    pub out: u64,
    pub x: u64,
    pub experts_base: u64,
    pub top_ids: u64,
    pub x_col_off: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcQuantMxfp4 {
    pub out_data: u64,
    pub out_scales: u64,
    pub x: u64,
    pub batch_ptr: u64,
    pub k_in: u32,
    pub x_stride: u32,
    pub x_col_off: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeGroupTiles {
    pub top_ids: u64,
    pub csr_offsets: u64,
    pub csr_tok: u64,
    pub csr_dst: u64,
    pub tile_meta: u64,
    pub tile_off: u64,
    pub num_tiles: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcQuantBf16ToMxfp8 {
    pub out_data: u64,
    pub out_scales: u64,
    pub w_bf16: u64,
    pub n_out: u32,
    pub k_in: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcQuantI8ToMxfp4 {
    pub out_data: u64,
    pub out_scales: u64,
    pub w_i8: u64,
    pub row_scales: u64,
    pub n_out: u32,
    pub k_in: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMxfp4UpMulti {
    pub mid_bf16: u64,
    pub x_in: u64,
    pub experts_base: u64,
    pub top_ids: u64,
    pub csr_tok: u64,
    pub csr_dst: u64,
    pub tile_meta: u64,
    pub tile_off: u64,
    pub num_tiles: u64,
    pub x_stride: u32,
    pub x_col_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMxfp4DownMulti {
    pub partial_out: u64,
    pub mid_bf16: u64,
    pub experts_base: u64,
    pub top_ids: u64,
    pub csr_dst: u64,
    pub tile_meta: u64,
    pub tile_off: u64,
    pub num_tiles: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMxfp4UpTc {
    pub out_data: u64,
    pub out_scales: u64,
    pub x_data: u64,
    pub x_scales: u64,
    pub experts_base: u64,
    pub csr_tok: u64,
    pub csr_dst: u64,
    pub tile_meta: u64,
    pub tile_off: u64,
    pub num_tiles: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMxfp4DownTc {
    pub partial_out: u64,
    pub mid_data: u64,
    pub mid_scales: u64,
    pub experts_base: u64,
    pub csr_dst: u64,
    pub tile_meta: u64,
    pub tile_off: u64,
    pub num_tiles: u64,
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
pub struct PNcLmHeadSample1I8 {
    pub vals_out: u64,
    pub ids_out: u64,
    pub x_final: u64,
    pub lm_head_i8: u64,
    pub lm_head_scales: u64,
    pub batch_ptr: u64,
    pub sample_cnt_ptr: u64,
    pub inv_temp_arr: u64, // f32[sample_cnt]
    pub seed_arr: u64,     // u64[sample_cnt]
    pub pos_arr: u64,      // u32[sample_cnt] (base pos when sample_cnt==1; per-slot pos when >1)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcLmHeadSample2 {
    pub out_toks_ptr: u64,
    pub vals_in: u64,
    pub ids_in: u64,
    pub sample_cnt_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbGdpConvSilu {
    pub qkvgbd: u64,
    pub conv_q_w: u64,
    pub conv_k_w: u64,
    pub conv_v_w: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub state_base: u64,
    pub slot_stride: u64,
    pub slot_ids_ptr: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbGdpRecur {
    pub y: u64,
    pub qkvgbd: u64,
    pub state_s_base: u64,
    pub slot_stride: u64,
    pub slot_ids_ptr: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbDsaStoreFp8 {
    pub qkv: u64,
    pub ik: u64,
    pub kv_layer_base: u64,
    pub ik_layer_base: u64,
    pub ik_sc_layer_base: u64,
    pub slot_stride: u64,
    pub slot_ids_ptr: u64,
    pub slot_pos_ptr: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbDsaIndexScore {
    pub scores_out: u64,
    pub iq: u64,
    pub idx_kw: u64,
    pub ik_layer_base: u64,
    pub ik_sc_layer_base: u64,
    pub slot_stride: u64,
    pub slot_ids_ptr: u64,
    pub slot_pos_ptr: u64,
    pub batch_ptr: u64,
    pub score_stride_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbDsaTopk2048 {
    pub topk_ids_out: u64,
    pub scores_in: u64,
    pub slot_pos_ptr: u64,
    pub batch_ptr: u64,
    pub score_stride_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbDsaMqaSplitk {
    pub split_out: u64,
    pub qkv: u64,
    pub kv_layer_base: u64,
    pub slot_stride: u64,
    pub slot_ids_ptr: u64,
    pub slot_pos_ptr: u64,
    pub topk_ids: u64,
    pub batch_ptr: u64,
    pub n_splits: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcWideReadNormRaw {
    pub out_x: u64,
    pub out_raw: u64,
    pub streams: u64,
    pub read_logit: u64,
    pub norm_w: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMtpCombine {
    pub out_z: u64,       // f32[B, 6144]
    pub h_cur: u64,       // f32[3072] (used when mode==0)
    pub h_last: u64,      // f32[3072] (used when mode==1 or mode==2 r==0)
    pub h_raw_batch: u64, // f32[B, 3072] (used when mode==2 r>0)
    pub embed_bf16: u64,  // bf16[B, 3072]
    pub norm_h_w: u64,    // f32[3072]
    pub norm_e_w: u64,    // f32[3072]
    pub mode_ptr: u64,    // u32 (0=draft_cur, 1=draft_last, 2=batch_sync)
    pub batch_ptr: u64,   // u32
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcRmsNormDual {
    pub out_x0: u64,
    pub out_x1: u64,
    pub x_in: u64,
    pub norm_w0: u64,
    pub norm_w1: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcAddResidualNorm {
    pub resid_io: u64,
    pub out_norm: u64,
    pub y: u64,
    pub extra: u64, // 0 if none
    pub norm_w: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpConvSiluSnap {
    pub qkvgbd: u64,
    pub conv_q_w: u64,
    pub conv_k_w: u64,
    pub conv_v_w: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub state_base: u64,
    pub snap_base: u64,
    pub snap_stride: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpRecurSnap {
    pub y: u64,
    pub qkvgbd: u64,
    pub state_s: u64,
    pub snap_s_base: u64,
    pub snap_stride: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcBf16ToF32 {
    pub out_f32: u64,
    pub in_bf16: u64,
    pub rows_ptr: u64,
    pub row_len: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcVisRmsNorm {
    pub resid_io: u64, // if != 0 && y != 0: resid_io += y; if out_norm != 0: out_norm = RMSNorm(resid_io, norm_w)
    pub out_norm: u64, // may be 0 (resid-add only)
    pub y: u64,        // may be 0 (norm only)
    pub norm_w: u64,   // FP32 [2048], may be 0 if out_norm == 0
    pub rows_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcVisRope2d {
    pub qkv: u64, // f32[n_patches, 6144] (Q@0..2048, K@2048..4096)
    pub n_patches_ptr: u64,
    pub grid_w_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcVisMha {
    pub out: u64, // f32[n_patches, 2048]
    pub qkv: u64, // f32[n_patches, 6144]
    pub n_patches_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcVisSwiglu {
    pub out: u64,  // f32[n_patches, 6144]
    pub in13: u64, // f32[n_patches, 12288] (gate@0, up@6144)
    pub n_patches_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcVisPatchMerge {
    pub out: u64, // f32[n_merged, 8192] (channel-outer [D=2048, 2, 2])
    pub x: u64,   // f32[n_patches, 2048]
    pub n_merged_ptr: u64,
    pub grid_w_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcVisActOrCast {
    pub dst: u64, // f32 if mode==0, bf16 if mode==1
    pub src: u64, // f32[n_merged, 3072]
    pub rows_ptr: u64,
    pub row_len: u32,
    pub mode: u32, // 0 = gelu_tanh FP32, 1 = FP32 -> BF16 cast
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMxfp4Matvec {
    pub out: u64,
    pub x: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in: u32,
    pub out_stride: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMxfp4Gemm {
    pub out: u64,
    pub x_data: u64,
    pub x_scales: u64,
    pub w_data: u64,
    pub w_scales: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in: u32,
    pub out_stride: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcBf16TailStrided {
    pub out: u64,
    pub x: u64,
    pub w: u64,
    pub batch_ptr: u64,
    pub n_out: u32,
    pub k_in: u32,
    pub out_stride: u32,
    pub out_col_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcEmbedLookup {
    pub dst0: u64,
    pub dst1: u64,
    pub embed_table: u64,
    pub tok_id_ptr: u64,
    pub vocab_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMtpStepCtrl {
    pub scalars_base: u64,
    pub step_idx: u32,
    pub target_depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMtpCheckAccept {
    pub scalars_base: u64,
    pub target_depth: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpRollback {
    pub dst_base: u64,
    pub src_base: u64,
    pub idx_ptr: u64,
    pub stride_bytes: u64,
    pub n_u4: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpStatePack {
    pub dst_va_ptr: u64,
    pub src_va_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpConvSiluPar {
    pub out_qkvgbd: u64,
    pub in_qkvgbd: u64,
    pub conv_q_w: u64,
    pub conv_k_w: u64,
    pub conv_v_w: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub state_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcQuantMxfp8ToNvfp4 {
    pub out_data: u64,
    pub out_scales: u64,
    pub w_mxfp8_data: u64,
    pub w_mxfp8_scales: u64,
    pub n_out: u32,
    pub k_in: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpHistCommit {
    pub in_qkvgbd: u64,
    pub state_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpWyPrep {
    pub wy_buf: u64,
    pub qkvgbd: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpWyRecur {
    pub y: u64,
    pub wy_buf: u64,
    pub state_s: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcQuantI8ToQ2 {
    pub wq_out: u64,
    pub sc_out: u64,
    pub lm_head_i8: u64,
    pub lm_head_scales: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcLmHeadScreen2I8 {
    pub out_toks_ptr: u64,
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub x_final: u64,
    pub lm_head_i8: u64,
    pub lm_head_scales: u64,
    pub batch_ptr: u64,
    pub sample_cnt_ptr: u64,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub pos_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbGdpConvSiluSnap {
    pub qkvgbd: u64,
    pub conv_q_w: u64,
    pub conv_k_w: u64,
    pub conv_v_w: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub state_base: u64,
    pub slot_stride: u64,
    pub snap_base: u64,
    pub snap_stride: u64,
    pub slot_ids_ptr: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbGdpRecurSnap {
    pub y: u64,
    pub qkvgbd: u64,
    pub state_s_base: u64,
    pub slot_stride: u64,
    pub snap_s_base: u64,
    pub snap_stride: u64,
    pub slot_ids_ptr: u64,
    pub batch_ptr: u64,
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
        assert_eq!(DSA_KV_ROW_BYTES % 16, 0);
        assert_eq!(DSA_IK_ROW_BYTES % 128, 0);
        assert_eq!(GDP_LAYER_STATE_BYTES % 4096, 0);
        assert!(NemoChonkHeader::SIZE <= 16_384);
        assert_eq!(size_of::<NemoChonkBlockOffsets>(), 320);
        assert_eq!(size_of::<NemoChonkMtpOffsets>(), 192);
    }
}
