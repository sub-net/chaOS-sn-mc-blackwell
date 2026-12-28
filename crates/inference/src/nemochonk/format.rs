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
pub const MODEL_VERSION: u32 = 3;

pub const FLAG_HAS_MTP: u32 = 1 << 0;
pub const FLAG_I8_LM_HEAD: u32 = 1 << 1;
pub const FLAG_NATIVE_MXFP8: u32 = 1 << 2;
pub const FLAG_HAS_DFLASH2: u32 = 1 << 3;
pub const FLAG_RCO_EXPERTS: u32 = 1 << 4;
pub const FLAG_MXCODE_EXPERTS: u32 = 1 << 5;
pub const FLAG_HAS_DASH: u32 = 1 << 6;

/// MXCode (arXiv:2611.00403) VQ-compressed OCP MXFP4 routed-expert configs packed into
/// `NemoChonkBlockOffsets._pad` (`(w1_cfg as u32) | ((w2_cfg as u32) << 8)`) when
/// `FLAG_MXCODE_EXPERTS` is set.
///
/// Each `[qb_rows, 128]` QBlock stores (16-byte aligned, row-major over `(qb_n, qb_k)`):
/// - `codebook[256]` (`uint16_t`, 512 B): 256 centroids of 4 packed FP4 E2M1 nibbles
/// - `indices[qb_rows][32]` (`uint8_t`, `qb_rows * 32` B): MMA `t4`-interleaved row indices
/// - `scales`: `qb_rows * 4` B UE8M0 (`PreScale`) or 16 B (`PostScale`, byte 0 = shared UE8M0)
pub mod mxcode_cfg {
    pub const NONE: u8 = 0;
    pub const PRESCALE_128: u8 = 1;  // 128x128 PreScale  (5,120 B/QB, 2.500 bpw, 1.70x)
    pub const PRESCALE_64: u8 = 2;   //  64x128 PreScale  (2,816 B/QB, 2.750 bpw, 1.55x)
    pub const PRESCALE_32: u8 = 3;   //  32x128 PreScale  (1,664 B/QB, 3.250 bpw, 1.31x)
    pub const POSTSCALE_128: u8 = 4; // 128x128 PostScale (4,624 B/QB, 2.258 bpw, 1.88x)
    pub const POSTSCALE_64: u8 = 5;  //  64x128 PostScale (2,576 B/QB, 2.516 bpw, 1.69x)

    #[inline]
    pub const fn qblock_rows(cfg: u8) -> u64 {
        match cfg {
            PRESCALE_128 | POSTSCALE_128 => 128,
            PRESCALE_64 | POSTSCALE_64 => 64,
            PRESCALE_32 => 32,
            _ => 0,
        }
    }

    #[inline]
    pub const fn qblock_bytes(cfg: u8) -> u64 {
        match cfg {
            PRESCALE_128 => 5_120,
            PRESCALE_64 => 2_816,
            PRESCALE_32 => 1_664,
            POSTSCALE_128 => 4_624,
            POSTSCALE_64 => 2_576,
            _ => 0,
        }
    }

    #[inline]
    pub const fn is_valid(cfg: u8) -> bool {
        cfg >= PRESCALE_128 && cfg <= POSTSCALE_64
    }

    /// Exact byte size of one routed expert matrix (`w1 [4096, 768]` or `w2 [768, 4096]`,
    /// both `3,145,728` weights, always 256-byte aligned).
    #[inline]
    pub const fn expert_mat_bytes(cfg: u8) -> u64 {
        let r = qblock_rows(cfg);
        if r == 0 {
            return 0;
        }
        (3_145_728 / (r * 128)) * qblock_bytes(cfg)
    }
}

/// CHNC3RCO MoE routed-expert GGML quant type codes packed into `NemoChonkBlockOffsets._pad`
/// (`(w1_qt as u32) | ((w2_qt as u32) << 8)`).
pub mod rco_qtype {
    pub const MXFP4: u8 = 0;
    pub const IQ3_XXS: u8 = 1; //  98 B / 256
    pub const IQ3_S: u8 = 2;   // 110 B / 256
    pub const IQ2_S: u8 = 3;   //  82 B / 256
    pub const IQ2_XS: u8 = 4;  //  74 B / 256
    pub const IQ2_XXS: u8 = 5; //  66 B / 256

    #[inline]
    pub const fn bytes_per_256(qt: u8) -> u64 {
        match qt {
            IQ3_XXS => 98,
            IQ3_S => 110,
            IQ2_S => 82,
            IQ2_XS => 74,
            IQ2_XXS => 66,
            _ => 0,
        }
    }

    /// Exact byte size of one routed expert matrix (`w1 [4096, 768]` or `w2 [768, 4096]`,
    /// both `384 * 32` QK_K=256 super-blocks, always 256-byte aligned).
    #[inline]
    pub const fn expert_mat_bytes(qt: u8) -> u64 {
        12_288 * bytes_per_256(qt)
    }
}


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
/// DAMP (arXiv:2608.27513) decay-aware mixed-precision GDP prefix state per layer:
/// exact FP32 conv hist (202,752 B) + 6 slowest-decay heads in exact FP16 (98,304 B)
/// + 18 faster-decay heads in FP8 E4M3 (147,456 B) + FP32 row scales (6,144 B)
/// = 454,656 B (exact 4 KiB multiple, ~10.25 bits/val — preserves full FP32 reasoning!).
pub const GDP_PREFIX_LAYER_BYTES: u64 = 454_656;
pub const GDP_PREFIX_TOTAL_BYTES: u64 = (NUM_GDP_LAYERS as u64) * GDP_PREFIX_LAYER_BYTES; // 14,548,992 B (~13.88 MiB)

/// Windowed-MTP (arXiv:2607.21535) StreamingLLM ring-buffer KV layout for the MTP draft layer:
/// 64 attention sinks + 1,984 recent tokens + 16 speculative guard slots = 2,064 rows (~1.04 MiB/slot
/// vs 165.0 MiB full-256K DSA KV -> 158x smaller, O(1) draft attention all the way to 256K!).
pub const MTP_WIN_SINK: usize = 64;
pub const MTP_WIN_RECENT: usize = 1984;
pub const MTP_WIN_GUARD: usize = 16;
pub const MTP_WIN_RING_STRIDE: usize = MTP_WIN_RECENT + MTP_WIN_GUARD; // 2000
pub const MTP_WIN_CAP: usize = MTP_WIN_SINK + MTP_WIN_RING_STRIDE; // 2064
pub const MTP_WIN_SLOT_BYTES: u64 = ((MTP_WIN_CAP * DSA_KV_ROW_BYTES) as u64 + 0xFFF) & !0xFFF; // 1,093,632 B (~1.04 MiB)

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
/// Maximum speculative verify batch size (1 anchor + up to 15 drafts: DFlash-2 / MTP + host suffix).
pub const NC_MAX_VERIFY_BATCH: usize = 16;

// Embedded DFlash-2 assistant constants (`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`).
pub const DF_NUM_LAYERS: usize = 5;
pub const DF_NUM_TAPS: usize = 5;
pub const DF_TARGET_LAYERS: [u32; DF_NUM_TAPS] = [0, 10, 19, 29, 39];
/// Byte offset inside `gdp_snap_va` (`484 MiB`) for non-DF teacher `DF_TAPS` (`[<=1024, 5, 3072]` F32 = `60 MiB`),
/// cleanly past `GDP_S` teacher snapshots (`<= 16 * 1.125 MiB = 18 MiB`) with zero overlap.
pub const TEACHER_DF_TAPS_SNAP_OFF: u64 = 32 * 1024 * 1024;
pub const DF_BLOCK_SIZE: usize = 16;
pub const DF_NUM_DRAFTS: usize = DF_BLOCK_SIZE - 1; // 15
pub const DF_MASK_TOKEN_ID: u32 = 999;
pub const DF_Q_HEADS: usize = 24;
pub const DF_KV_HEADS: usize = 8;
pub const DF_HEAD_DIM: usize = 128;
pub const DF_Q_DIM: usize = DF_Q_HEADS * DF_HEAD_DIM; // 3,072
pub const DF_KV_DIM: usize = DF_KV_HEADS * DF_HEAD_DIM; // 1,024
pub const DF_QKV_DIM: usize = DF_Q_DIM + 2 * DF_KV_DIM; // 5,120
pub const DF_INTER: usize = 12_288;
pub const DF_GATE_UP_DIM: usize = 2 * DF_INTER; // 24,576
pub const DF_CONV_TAPS: usize = 4;
pub const DF_CONV_GROUP: usize = 16;
pub const DF_CONV_GROUPS: usize = HIDDEN_SIZE / DF_CONV_GROUP; // 192
pub const DF_CONV_PROJ_DIM: usize = 2 * DF_CONV_TAPS * DF_CONV_GROUPS; // 1,536
pub const DF_SWA_WINDOW: usize = 4096;
pub const DF_GLOBAL_WINDOW: usize = 16_384;
pub const DF_SEL_RANK: usize = 256;
pub const DF_SEL_TOPK: usize = 32;
pub const DF_ROPE_THETA: f32 = 10_000.0;
pub const DF_RMS_NORM_EPS: f32 = 1e-6;
/// Per-token DFlash-2 FP8 E4M3FN KV row (`K[1024] + V[1024] + 2*8*f32 scales = 2,112 B`).
pub const DF_KV_ROW_BYTES: usize = 2 * DF_KV_DIM + 2 * DF_KV_HEADS * 4;
/// Byte offsets of each DFlash-2 layer inside one per-slot FP8 KV ring (`66.0 MiB/slot`).
pub const DF_RING_LAYER_OFFS: [u64; DF_NUM_LAYERS] = [
    0,
    (DF_SWA_WINDOW * DF_KV_ROW_BYTES) as u64,
    (2 * DF_SWA_WINDOW * DF_KV_ROW_BYTES) as u64,
    (3 * DF_SWA_WINDOW * DF_KV_ROW_BYTES) as u64,
    (4 * DF_SWA_WINDOW * DF_KV_ROW_BYTES) as u64,
];
pub const DF_RING_SLOT_BYTES: u64 =
    ((4 * DF_SWA_WINDOW + DF_GLOBAL_WINDOW) * DF_KV_ROW_BYTES) as u64; // 69,206,016 B

// Embedded DASH + DMTP + DFly2 + SlimSpec hybrid drafter constants (`FLAG_HAS_DASH`).
pub const DASH_MAX_LAYERS: usize = 5;
pub const DASH_SLIM_RANK: usize = 384; // d / 8 = 3072 / 8 (SlimSpec arXiv:2605.10453)
pub const DASH_DMTP_RANK: usize = 256; // DMTP T1 bottleneck (arXiv:2611.37561)
pub const DASH_GDP_OUT_DIM: usize = GDP_V_HEADS * GDP_V_DIM; // 24 * 64 = 1,536
pub const DASH_FLAG_DMTP: u32 = 1 << 0;
pub const DASH_FLAG_GDP_READER: u32 = 1 << 1;
pub const DASH_FLAG_DFLY2_DSA: u32 = 1 << 2;
pub const DASH_FLAG_SLIMSPEC: u32 = 1 << 3;
pub const DASH_FLAG_CARRYOVER: u32 = 1 << 4;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkDashLayerOffsets {
    pub use_rope: u32,      // 1 for RoPE layers, 0 for NoPE final layer
    pub gdp_layer_idx: u32, // Target GDP mixer index (0..31) or u32::MAX if unused
    pub dsa_layer_idx: u32, // Target DSA mixer index (0..7) or u32::MAX if unused
    pub _pad: u32,
    pub in_norm: u64,        // FP32 [3072]
    pub post_attn_norm: u64, // FP32 [3072]
    pub q_norm: u64,         // FP32 [128]
    pub k_norm: u64,         // FP32 [128]
    pub w_qkv: u64,          // NVFP4 [5120, 3072] (data + UE4M3 scales)
    pub w_o: u64,            // NVFP4 [3072, 3072]
    pub dsa_k_up: u64,       // BF16 [1024, 256] (DFly2 target DSA K latent adapter)
    pub dsa_v_up: u64,       // BF16 [1024, 256] (DFly2 target DSA V latent adapter)
    pub gdp_in_norm: u64,    // FP32 [3072]
    pub gdp_wq: u64,         // NVFP4 [3072, 3072]
    pub gdp_o_norm: u64,     // FP32 [1536]
    pub gdp_wo: u64,         // NVFP4 [3072, 1536]
    pub w_gu: u64,           // NVFP4 [2*inter, 3072]
    pub w_down: u64,         // NVFP4 [3072, inter]
}

impl Default for NemoChonkDashLayerOffsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkDashHeader {
    pub enabled: u32,
    pub num_layers: u32,    // 1..=DASH_MAX_LAYERS (default 3 for compact3)
    pub inter_size: u32,    // 4096 (compact3) or 12288 (warmstart-df2)
    pub slim_rank: u32,     // 384 (d/8 SlimSpec)
    pub dmtp_rank: u32,     // 256 (DMTP T1 bottleneck)
    pub mask_token_id: u32, // 999
    pub flags: u32,         // DASH_FLAG_* bitmask
    pub _pad0: u32,
    pub final_norm: u64,       // FP32 [3072]
    pub dmtp_norm: u64,        // FP32 [3072]
    pub dmtp_w_down: u64,      // NVFP4 [256, 3072]
    pub dmtp_w_up: u64,        // NVFP4 [3072, 256]
    pub carryover_marker: u64, // FP32 [3072]
    pub slim_w_down: u64,      // NVFP4 [384, 3072]
    pub slim_w_up: u64,        // NVFP4 [262144, 384] (54 MiB total!)
    pub _pad1: u64,
    pub layers: [NemoChonkDashLayerOffsets; DASH_MAX_LAYERS],
}

impl Default for NemoChonkDashHeader {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkDfLayerOffsets {
    pub use_rope: u32,       // 1 for layers 0..3, 0 for layer 4 (no_rope_layers=[4])
    pub window_len: u32,     // 4096 for layers 0..3, 16384 for layer 4
    pub in_norm: u64,        // FP32 [3072]
    pub post_attn_norm: u64, // FP32 [3072]
    pub q_norm: u64,         // FP32 [128]
    pub k_norm: u64,         // FP32 [128]
    pub attn_conv_base: u64, // BF16 [2, 4, 3072]
    pub attn_conv_proj: u64, // BF16 [1536, 3072]
    pub mlp_conv_base: u64,  // BF16 [2, 4, 3072]
    pub mlp_conv_proj: u64,  // BF16 [1536, 3072]
    pub w_qkv: u64,          // MXFP8 [5120, 3072] (Q@0..3072, K@3072..4096, V@4096..5120)
    pub w_o: u64,            // MXFP8 [3072, 3072]
    pub w_gu: u64,           // MXFP8 [24576, 3072] (gate@0..12288, up@12288..24576)
    pub w_down: u64,         // MXFP8 [3072, 12288]
    pub _pad: u64,
}

impl Default for NemoChonkDfLayerOffsets {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkDfHeader {
    pub enabled: u32,
    pub block_size: u32,
    pub mask_token_id: u32,
    pub sel_rank: u32,
    pub sel_topk: u32,
    pub _pad0: u32,
    pub target_layers: [u32; DF_NUM_TAPS],
    pub _pad1: u32,
    pub fc: u64,          // MXFP8 [3072, 15360]
    pub hidden_norm: u64, // FP32 [3072]
    pub final_norm: u64,  // FP32 [3072]
    pub sel_h_proj: u64,  // BF16 [256, 3072]
    pub sel_pred_cb: u64, // BF16 [262144, 256]
    pub sel_succ_cb: u64, // BF16 [262144, 256]
    pub layers: [NemoChonkDfLayerOffsets; DF_NUM_LAYERS],
}

impl Default for NemoChonkDfHeader {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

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

impl NemoChonkBlockOffsets {
    #[inline]
    pub const fn w1_rco_qtype(&self) -> u8 {
        (self._pad & 0xFF) as u8
    }

    #[inline]
    pub const fn w2_rco_qtype(&self) -> u8 {
        ((self._pad >> 8) & 0xFF) as u8
    }

    #[inline]
    pub const fn rco_w1_bytes(&self) -> u64 {
        rco_qtype::expert_mat_bytes(self.w1_rco_qtype())
    }

    #[inline]
    pub const fn rco_w2_bytes(&self) -> u64 {
        rco_qtype::expert_mat_bytes(self.w2_rco_qtype())
    }

    #[inline]
    pub const fn rco_expert_stride(&self) -> u64 {
        self.rco_w1_bytes() + self.rco_w2_bytes()
    }

    #[inline]
    pub const fn w1_mxcode_cfg(&self) -> u8 {
        (self._pad & 0xFF) as u8
    }

    #[inline]
    pub const fn w2_mxcode_cfg(&self) -> u8 {
        ((self._pad >> 8) & 0xFF) as u8
    }

    #[inline]
    pub const fn mxcode_w1_bytes(&self) -> u64 {
        mxcode_cfg::expert_mat_bytes(self.w1_mxcode_cfg())
    }

    #[inline]
    pub const fn mxcode_w2_bytes(&self) -> u64 {
        mxcode_cfg::expert_mat_bytes(self.w2_mxcode_cfg())
    }

    #[inline]
    pub const fn mxcode_expert_stride(&self) -> u64 {
        self.mxcode_w1_bytes() + self.mxcode_w2_bytes()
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
    pub dflash2: NemoChonkDfHeader,
    pub dash: NemoChonkDashHeader,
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
        if ver != MODEL_VERSION && ver != 2 {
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

    #[inline]
    pub const fn has_dflash2(&self) -> bool {
        (self.flags & FLAG_HAS_DFLASH2) != 0 && self.dflash2.enabled != 0 && self.dflash2.fc != 0
    }

    #[inline]
    pub const fn has_dash(&self) -> bool {
        (self.flags & FLAG_HAS_DASH) != 0
            && self.dash.enabled != 0
            && self.dash.num_layers > 0
            && (self.dash.num_layers as usize) <= DASH_MAX_LAYERS
            && self.dash.inter_size > 0
            && (self.dash.inter_size % 16) == 0
            && self.dash.final_norm != 0
            && (self.dash.flags & DASH_FLAG_SLIMSPEC) != 0
            && self.dash.slim_w_down != 0
            && self.dash.slim_w_up != 0
            && self.dash.slim_rank > 0
            && self.dash.slim_rank <= (DASH_SLIM_RANK as u32)
            && (self.dash.slim_rank % 16) == 0
    }

    #[inline]
    pub const fn has_dash_dmtp(&self) -> bool {
        self.has_dash()
            && (self.dash.flags & DASH_FLAG_DMTP) != 0
            && self.dash.dmtp_rank > 0
            && (self.dash.dmtp_rank % 16) == 0
            && self.dash.dmtp_w_down != 0
            && self.dash.dmtp_w_up != 0
    }

    #[inline]
    pub const fn has_dash_slimspec(&self) -> bool {
        self.has_dash()
    }

    #[inline]
    pub const fn has_rco_experts(&self) -> bool {
        (self.flags & FLAG_RCO_EXPERTS) != 0
    }

    #[inline]
    pub const fn has_mxcode_experts(&self) -> bool {
        (self.flags & FLAG_MXCODE_EXPERTS) != 0
    }

    #[inline]
    pub const fn rco_tables_off(&self) -> u64 {
        self._reserved[0]
    }
}

