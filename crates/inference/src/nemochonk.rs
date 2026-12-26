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

pub const KERNEL_MAGIC: [u8; 8] = *b"CHNCKERN";
pub const KERNEL_VERSION: u32 = 43;
pub const NUM_KERNELS: usize = 138;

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
    DfTapCopy = 82,
    DfInitBlock = 83,
    DfRmsNorm = 84,
    DfConv4Pre = 85,
    DfConv4PostAddNorm = 86,
    DfQkNormRopeKv = 87,
    DfWindowGqa = 88,
    DfSwiglu = 89,
    DfLmHeadTop32I8 = 90,
    DfSelectWalk = 91,
    DfCheckAccept = 92,
    WideWriteReadNorm = 93,
    Nvfp4GemmN16 = 94,
    MoeMxfp4UpTcM8 = 95,
    MoeMxfp4DownTcM8 = 96,
    MoeRouteAndGroup = 97,
    Nvfp4GemmPf128 = 98,
    DsaIndexTopkFused = 99,
    DsaMqaGroupPf = 100,
    GdpCommitFactors = 101,
    BootAceGsp = 102,
    MtpDsaStoreWin = 103,
    MtpDsaMqaWin = 104,
    BootDampMask = 105,
    TreeCommitAux = 106,
    PenUpdate = 107,
    DsaTopk2048Ties = 108,
    MbGdpCommitFactors = 109,
    MbMtpCtrl = 110,
    MoeRcoUpM8Iq3Xxs = 111,
    MoeRcoUpM8Iq3S = 112,
    MoeRcoUpM8Iq2S = 113,
    MoeRcoUpM8Iq2Xs = 114,
    MoeRcoUpM8Iq2Xxs = 115,
    MoeRcoDownM8Iq3Xxs = 116,
    MoeRcoDownM8Iq3S = 117,
    MoeRcoDownM8Iq2S = 118,
    MoeRcoDownM8Iq2Xs = 119,
    MoeRcoDownM8Iq2Xxs = 120,
    MoeRcoUpPf = 121,
    MoeRcoDownPf = 122,
    QuantXToQ2 = 123,
    DsaIndexPfEmit = 124,
    DsaIndexPfTies = 125,
    GdpTreeWyVerify = 126,
    GdpTreeWyCtrl = 127,
    MoeMxcodeUpTcM8 = 128,
    MoeMxcodeDownTcM8 = 129,
    MoeMxcodeUpTc = 130,
    MoeMxcodeDownTc = 131,
    DashDmtpInit = 132,
    DashGdpRead = 133,
    DashDfly2Attn = 134,
    DashSlimLmHead = 135,
    LmHeadScreen2Top64 = 136,
    GdpWyRecurTap = 137,
}

impl NcKernelId {
    #[inline]
    pub const fn moe_rco_up_m8(qt: u8) -> Option<Self> {
        match qt {
            rco_qtype::IQ3_XXS => Some(Self::MoeRcoUpM8Iq3Xxs),
            rco_qtype::IQ3_S => Some(Self::MoeRcoUpM8Iq3S),
            rco_qtype::IQ2_S => Some(Self::MoeRcoUpM8Iq2S),
            rco_qtype::IQ2_XS => Some(Self::MoeRcoUpM8Iq2Xs),
            rco_qtype::IQ2_XXS => Some(Self::MoeRcoUpM8Iq2Xxs),
            _ => None,
        }
    }

    #[inline]
    pub const fn moe_rco_down_m8(qt: u8) -> Option<Self> {
        match qt {
            rco_qtype::IQ3_XXS => Some(Self::MoeRcoDownM8Iq3Xxs),
            rco_qtype::IQ3_S => Some(Self::MoeRcoDownM8Iq3S),
            rco_qtype::IQ2_S => Some(Self::MoeRcoDownM8Iq2S),
            rco_qtype::IQ2_XS => Some(Self::MoeRcoDownM8Iq2Xs),
            rco_qtype::IQ2_XXS => Some(Self::MoeRcoDownM8Iq2Xxs),
            _ => None,
        }
    }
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
                | Self::GdpStatePackFp8
                | Self::GdpStateUnpackFp8
                | Self::BootAceGsp
                | Self::BootDampMask
        )
    }
}

pub type NcKernelBundle<'a> = crate::bundle::KernelBundle<'a, NUM_KERNELS>;

/// Bit 24 flag in `SCALAR_COPRUNE_CFG` selecting AcceptMoE (`arxiv:2608.02989`) self-sizing
/// commitment-weighted eligible expert selection with L2 energy-preserving weight rescaling.
pub const COPRUNE_ACCEPTMOE_FLAG: u32 = 0x0100_0000;

/// Encode AcceptMoE configuration into `SCALAR_COPRUNE_CFG`:
/// - `beta_pct`: `round(beta * 100)` clamped to `0..=200` (default `50` -> `beta = 0.50`)
/// - `p_step_pct`: geometric per-step commitment decay `round(p * 100)` in `20..=99` (default `72`)
/// - `use_anc`: protect root/anchor token top-10 experts exactly (`true` by default)
/// - `k_floor`: optional per-token minimum surviving expert floor `0..=9` (default `0`, pure AcceptMoE)
#[inline]
pub const fn encode_acceptmoe_cfg(
    beta_pct: u32,
    p_step_pct: u32,
    use_anc: bool,
    k_floor: u32,
) -> u32 {
    let b = if beta_pct > 200 { 200 } else { beta_pct };
    let p = if p_step_pct < 20 {
        20
    } else if p_step_pct > 99 {
        99
    } else {
        p_step_pct
    };
    let a = if use_anc { 1u32 } else { 0u32 };
    let kf = if k_floor > 9 { 9 } else { k_floor };
    COPRUNE_ACCEPTMOE_FLAG | b | (p << 8) | (a << 16) | (kf << 17)
}

/// Default AcceptMoE config (`beta=0.50, p_step=0.72, anchor=1, k_floor=0` -> `0x0101_4832`).
pub const COPRUNE_ACCEPTMOE_DEFAULT: u32 = encode_acceptmoe_cfg(50, 72, true, 0);

/// DriftGuard (`arXiv:2612.19204`) + AdaptiveSpec (`arXiv:2609.02897`) flags in `NcDriftGuardCfg.flags`.
pub const DG_FLAG_ENABLED: u32 = 1 << 0;
pub const DG_FLAG_PIVOT_TRUNC: u32 = 1 << 1;
pub const DG_FLAG_ADAPTIVE_SPEC: u32 = 1 << 2;

/// Protected-vocabulary bitmask size in bytes (`VOCAB_SIZE / 8 = 32,768 B = 32 KiB`).
pub const DRIFTGUARD_MASK_BYTES: usize = VOCAB_SIZE / 8;

/// GPU control block for DriftGuard (`arXiv:2612.19204`) + AdaptiveSpec (`arXiv:2609.02897`).
/// Lives at `scratch::SCALAR_DG_CFG` (`64 B`, exact `#[repr(C)]` match with `kernels/nemochonk_sm120a.cu`).
/// `flags == 0` disables all DriftGuard/AdaptiveSpec logic with zero overhead and bit-exact behavior.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NcDriftGuardCfg {
    pub flags: u32,      // +0:  0=off, bit0=enabled, bit1=pivot_trunc, bit2=adaptive_spec
    pub r_max: u32,      // +4:  max 1-indexed draft rank in top-64 (e.g. 6 or 12)
    pub m_consec: u32,   // +8:  max consecutive relaxed accepts (e.g. 2 or 3)
    pub _pad0: u32,      // +12
    pub tau_sharp: f32,  // +16: Gate 2 sharpness threshold (reject if p_y >= tau_sharp)
    pub alpha: f32,      // +20: Gate 3 ratio threshold (reject if p_d / p_mode < alpha)
    pub p_min: f32,      // +24: Gate 3 absolute prob floor (reject if p_d < p_min)
    pub d_max: f32,      // +28: Gate 5 leaky-integrator deficit cap D_max
    pub gamma: f32,      // +32: Gate 5 leaky-integrator decay factor gamma in (0, 1)
    pub tau_piv: f32,    // +36: DriftGuard+ PivotTrunc bonus delta_12 threshold (0.0 = off)
    pub mask_va: u64,    // +40: GPU VA of 32 KiB protected-token bitmask (filled by Ring-0)
    pub _pad1: u64,      // +48
    pub _pad2: u64,      // +56
}

impl NcDriftGuardCfg {
    /// Disabled (100% lossless/exact, 0.0 overhead).
    pub const OFF: Self = Self {
        flags: 0,
        r_max: 0,
        m_consec: 0,
        _pad0: 0,
        tau_sharp: 0.0,
        alpha: 1.0,
        p_min: 1.0,
        d_max: 0.0,
        gamma: 0.0,
        tau_piv: 0.0,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    /// DriftGuard Safe (`arXiv:2612.19204` Table 5, `D_max=3.0`) + AdaptiveSpec.
    pub const SAFE: Self = Self {
        flags: DG_FLAG_ENABLED | DG_FLAG_ADAPTIVE_SPEC,
        r_max: 6,
        m_consec: 2,
        _pad0: 0,
        tau_sharp: 0.95,
        alpha: 0.14,
        p_min: 0.040,
        d_max: 3.0,
        gamma: 0.82,
        tau_piv: 0.0,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    /// DriftGuard Strict (extra-conservative math/code fidelity + PivotTrunc).
    pub const STRICT: Self = Self {
        flags: DG_FLAG_ENABLED | DG_FLAG_PIVOT_TRUNC | DG_FLAG_ADAPTIVE_SPEC,
        r_max: 4,
        m_consec: 1,
        _pad0: 0,
        tau_sharp: 0.90,
        alpha: 0.25,
        p_min: 0.080,
        d_max: 1.8,
        gamma: 0.78,
        tau_piv: 1.2,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    /// DriftGuard Fast / Aggressive (`arXiv:2612.19204` Table 5, `D_max=5.5`) + AdaptiveSpec.
    pub const FAST: Self = Self {
        flags: DG_FLAG_ENABLED | DG_FLAG_ADAPTIVE_SPEC,
        r_max: 12,
        m_consec: 3,
        _pad0: 0,
        tau_sharp: 0.98,
        alpha: 0.06,
        p_min: 0.015,
        d_max: 5.5,
        gamma: 0.85,
        tau_piv: 0.0,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    /// AdaptiveSpec (`arXiv:2609.02897`) ratio margin (`kappa=0.20`) guarded by red-zone + ledger.
    pub const ADAPTIVE: Self = Self {
        flags: DG_FLAG_ENABLED | DG_FLAG_ADAPTIVE_SPEC,
        r_max: 16,
        m_consec: 3,
        _pad0: 0,
        tau_sharp: 0.98,
        alpha: 0.20,
        p_min: 0.0,
        d_max: 4.0,
        gamma: 0.85,
        tau_piv: 0.0,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    #[inline]
    pub const fn is_enabled(self) -> bool {
        (self.flags & DG_FLAG_ENABLED) != 0
    }

    #[inline]
    pub const fn is_adaptive_spec(self) -> bool {
        (self.flags & DG_FLAG_ADAPTIVE_SPEC) != 0
    }

    #[inline]
    pub const fn has_pivot_trunc(self) -> bool {
        (self.flags & DG_FLAG_PIVOT_TRUNC) != 0 && self.tau_piv > 0.0
    }

    /// Serialize the 40-byte IPC payload prefix (`flags..tau_piv`; `mask_va` is filled by Ring-0).
    #[inline]
    pub fn to_ipc_bytes(self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..4].copy_from_slice(&self.flags.to_le_bytes());
        out[4..8].copy_from_slice(&self.r_max.to_le_bytes());
        out[8..12].copy_from_slice(&self.m_consec.to_le_bytes());
        out[12..16].copy_from_slice(&0u32.to_le_bytes());
        out[16..20].copy_from_slice(&self.tau_sharp.to_le_bytes());
        out[20..24].copy_from_slice(&self.alpha.to_le_bytes());
        out[24..28].copy_from_slice(&self.p_min.to_le_bytes());
        out[28..32].copy_from_slice(&self.d_max.to_le_bytes());
        out[32..36].copy_from_slice(&self.gamma.to_le_bytes());
        out[36..40].copy_from_slice(&self.tau_piv.to_le_bytes());
        out
    }

    /// Deserialize the 40-byte IPC payload prefix and attach `mask_va`, clamping invalid floats.
    #[inline]
    pub fn from_ipc_bytes(raw: &[u8; 40], mask_va: u64) -> Self {
        let flags = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if (flags & DG_FLAG_ENABLED) == 0 {
            return Self::OFF;
        }
        let r_max = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]).clamp(1, 64);
        let m_consec = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]).clamp(1, 8);
        let clamp_f = |o: usize, lo: f32, hi: f32, def: f32| -> f32 {
            let v = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
            if v.is_finite() { v.clamp(lo, hi) } else { def }
        };
        let tau_sharp = clamp_f(16, 0.0, 1.0, 0.95);
        let alpha = clamp_f(20, 0.0, 1.0, 0.14);
        let p_min = clamp_f(24, 0.0, 1.0, 0.04);
        let d_max = clamp_f(28, 0.0, 32.0, 3.0);
        let gamma = clamp_f(32, 0.0, 0.999, 0.82);
        let tau_piv = clamp_f(36, 0.0, 16.0, 0.0);
        Self {
            flags,
            r_max,
            m_consec,
            _pad0: 0,
            tau_sharp,
            alpha,
            p_min,
            d_max,
            gamma,
            tau_piv,
            mask_va,
            _pad1: 0,
            _pad2: 0,
        }
    }

    /// Serialize the full 64-byte GPU struct (`SCALAR_DG_CFG`).
    #[inline]
    pub fn to_gpu_bytes(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..40].copy_from_slice(&self.to_ipc_bytes());
        out[40..48].copy_from_slice(&self.mask_va.to_le_bytes());
        out
    }
}

/// Per-row DriftGuard probe emitted by `k_nc_lm_head_screen2_i8` (`24 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NcDriftGuardProbe {
    pub p_y: f32,     // +0
    pub p_d: f32,     // +4
    pub ratio: f32,   // +8
    pub deficit: f32, // +12
    pub rank_d: u32,  // +16
    pub _pad: u32,    // +20
}

/// Reference implementation of DriftGuard (`arXiv:2612.19204` Alg. 1) 5-gate mismatch check,
/// matching `k_nc_mtp_check_accept` and `k_nc_mb_mtp_ctrl` mode 7.
/// Returns `Some(next_ledger)` if all 5 gates accept the relaxed draft token, else `None`.
#[inline]
pub fn driftguard_eval_gates(
    cfg: &NcDriftGuardCfg,
    span_locked: bool,
    tgt_protected: bool,
    draft_protected: bool,
    probe: &NcDriftGuardProbe,
    ledger: f32,
    consec: u32,
) -> Option<f32> {
    if !cfg.is_enabled() {
        return None;
    }
    // Gate 1 (Bidirectional Red-Zone + span lock)
    if span_locked || tgt_protected || draft_protected {
        return None;
    }
    // Gate 4 (Anchor spacing)
    if consec >= cfg.m_consec {
        return None;
    }
    // Gate 2 (Sharpness)
    if !probe.p_y.is_finite() || probe.p_y >= cfg.tau_sharp {
        return None;
    }
    // Gate 3 (Rank & ratio & absolute floor: p_d >= max(p_min, alpha * p_mode))
    if probe.rank_d == 0 || probe.rank_d > cfg.r_max {
        return None;
    }
    if !probe.ratio.is_finite() || probe.ratio < cfg.alpha {
        return None;
    }
    if !probe.p_d.is_finite() || probe.p_d < cfg.p_min {
        return None;
    }
    // Gate 5 (Leaky-integrator deficit ledger)
    if !probe.deficit.is_finite() || probe.deficit < 0.0 {
        return None;
    }
    let l_next = cfg.gamma * ledger + probe.deficit;
    if l_next > cfg.d_max {
        return None;
    }
    Some(l_next)
}

/// Reference implementation of DriftGuard+ PivotTrunc on a pruned bonus row (`a >= 1`).
#[inline]
pub fn driftguard_should_pivot_trunc(
    cfg: &NcDriftGuardCfg,
    accept: u32,
    delta_12: f32,
    bonus_protected: bool,
    span_locked: bool,
) -> bool {
    cfg.is_enabled()
        && cfg.has_pivot_trunc()
        && accept >= 2
        && delta_12.is_finite()
        && delta_12 < cfg.tau_piv
        && (bonus_protected || span_locked)
}

/// Reference implementation of AdaptiveSpec (`arXiv:2609.02897`) Draft Confidence Score
/// `DCS_t = min(1, p_draft(top1_t) * RAR_t / 0.5)` and EMA update (`alpha_ema = 0.3`).
#[inline]
pub fn adaptivespec_dcs_prob(p_draft: f32, rar: f32) -> f32 {
    let eff_rar = if rar < 0.25 { 0.25 } else { rar };
    let v = p_draft * eff_rar * 2.0;
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

#[inline]
pub fn adaptivespec_update_rar(rar: f32, accept: u32, eff_depth: u32) -> f32 {
    let step_rate = if eff_depth > 1 {
        ((accept.saturating_sub(1)) as f32) / ((eff_depth - 1) as f32)
    } else {
        0.0
    };
    (0.7 * rar + 0.3 * step_rate).clamp(0.0, 1.0)
}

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
    // DFlash-2 control & output scalars (512..624)
    pub const SCALAR_DF_CTX_LEN: u64 = SCALARS + 512;   // u32 (512..516: committed ring len before current block)
    pub const SCALAR_DF_ANCHOR: u64 = SCALARS + 516;    // u32 (516..520: anchor token id)
    pub const SCALAR_DF_BATCH16: u64 = SCALARS + 520;   // u32 (520..524: constant 16 for draft block)
    pub const SCALAR_DF_SLOTS15: u64 = SCALARS + 524;   // u32 (524..528: constant 15 for LM head / selector)
    pub const SCALAR_DF_DRAFT_IDS: u64 = SCALARS + 528; // u32[16] (528..592: [anchor, d1..d15])
    pub const SCALAR_DF_ACCEPT: u64 = SCALARS + 592;    // u32 (592..596: accepted count 1..=16)
    pub const SCALAR_DF_ROLLBACK: u64 = SCALARS + 596;  // u32 (596..600: snap_idx 0..15 or 0xFFFFFFFF)
    pub const SCALAR_DF_VERIFY_B: u64 = SCALARS + 600;  // u32 (600..604: active verify block size 2..=16)
    pub const SCALAR_DF_SLOTS14: u64 = SCALARS + 604;   // u32 (604..608: constant 14 for DMTP T2..T15)
    pub const SCALAR_DF_ONE: u64 = SCALARS + 608;       // u32 (608..612: constant 1 for DMTP single-row delta)
    pub const SCALAR_DF_ZEROS: u64 = SCALARS + 640;     // 128 B of all zeros (16 x u64) for greedy draft screen
    // HybridSpec / EVICT confidence-gated verification + ACE/RScale MoE control scalars (768..912)
    pub const SCALAR_MTP_CONF: u64 = SCALARS + 768;     // f32[16] (768..832: exact top-1 softmax prob from Screen2I8)
    pub const SCALAR_MTP_PREFIX_P: u64 = SCALARS + 832; // f32[8]  (832..864: running prefix acceptance probs P[0..7])
    pub const SCALAR_EXEC_DEPTH: u64 = SCALARS + 864;   // u32     (864..868: Dinkelbach-selected actual verify batch)
    pub const SCALAR_ACE_THRESH: u64 = SCALARS + 868;   // f32     (868..872: ACE+RScale skip threshold, 0.0 = exact K=10)
    pub const SCALAR_HYBRID_RHO: u64 = SCALARS + 872;   // f32     (872..876: Dinkelbach rho tok/us, 0.0 = disabled)
    pub const SCALAR_HYBRID_COST: u64 = SCALARS + 876;  // f32[9]  (876..912: boot-measured C_tgt[0..8] in us)
    // TreeWY + LumoTree (arXiv:2608.20961, 2609.23900) + Zero Entropy Spec (arXiv:2612.25280) scalars (912..1172)
    pub const SCALAR_MTP_TOP2_TOK: u64 = SCALARS + 912;   // u32[16] (912..976: 2nd-best token from Screen2I8)
    pub const SCALAR_MTP_TOP2_PROB: u64 = SCALARS + 976;  // f32[16] (976..1040: 2nd-best softmax prob from Screen2I8)
    pub const SCALAR_ALT_TOKS: u64 = SCALARS + 1040;      // u32[4]  (1040..1056: saved top-2 alt tokens for steps 0..3)
    pub const SCALAR_ALT_GAINS: u64 = SCALARS + 1056;     // f32[4]  (1056..1072: saved prev_p*p2 expected gains for steps 0..3)
    pub const SCALAR_TREE_PARENT: u64 = SCALARS + 1072;   // i32[8]  (1072..1104: tree parent index -1 or 0..6)
    pub const SCALAR_TREE_ANC_MASK: u64 = SCALARS + 1104; // u32[8]  (1104..1136: ancestor bitmask within 0..7)
    pub const SCALAR_WIN_PATH: u64 = SCALARS + 1136;      // u32[8]  (1136..1168: winning path node indices from CheckAccept)
    pub const SCALAR_MTP_POS_PLUS1: u64 = SCALARS + 1168; // u32     (1168..1172: mtp_pos + 1 for Zero Entropy Spec ZE)
    pub const SCALAR_COPRUNE_CFG: u64 = SCALARS + 1172;   // u32     (1172..1176: LuckySpec CoPrune or AcceptMoE cfg; 0=exact)
    pub const SCALAR_DRAFT_Q2_TILES: u64 = SCALARS + 1176;// u32     (1176..1180: FR-Spec Q2 draft tile cap <= 8192; 8192=full 262K)
    pub const SCALAR_MB_ANCHOR_MASK: u64 = SCALARS + 1180;// u32     (1180..1184: dynamic multi-batch anchor bitmask for CoPrune/AcceptMoE)
    pub const SCALAR_ACCEPT_PROB: u64 = SCALARS + 1184;   // f32[8]  (1184..1216: optional AcceptMoE per-depth commitment probs p_d; 0=geometric prior)
    // Per-lane Ring-0 sampling & penalty config (16 x 32 B = 512 B: [top_p, min_p, top_k, pres_pen, freq_pen, pad, pen_ptr_lo, pen_ptr_hi])
    pub const SCALAR_SAMP_CFG: u64 = SCALARS + 1280;      // u32[16*8] (1280..1792 < 0x1000)
    pub const SCALAR_PEN_MODE: u64 = SCALARS + 1792;      // u32 (0=clear slot, 1=increment tokens)
    pub const SCALAR_PEN_SLOT: u64 = SCALARS + 1796;      // u32 (active slot 0..7)
    pub const SCALAR_PEN_CNT: u64 = SCALARS + 1800;       // u32 (number of tokens to increment, 1..=16)
    pub const SCALAR_PEN_TOKS: u64 = SCALARS + 1808;      // u32[16] (1808..1872: generated tokens)
    // DriftGuard (arXiv:2612.19204) + AdaptiveSpec (arXiv:2609.02897) GPU control, per-slot ledger,
    // and Screen2I8 -> CheckAccept probe slots (`1920..2640 < 0x1000` ACE_GSP_TABLE).
    pub const SCALAR_DG_CFG: u64 = SCALARS + 1920;        // 64 B (`NcDriftGuardCfg`, 1920..1984)
    pub const SCALAR_DG_STATE: u64 = SCALARS + 1984;      // 128 B (`f32 ledger[8], u32 consec[8], f32 rar[8], u32 zero_streak[8]`, 1984..2112)
    pub const SCALAR_DG_LEDGER: u64 = SCALAR_DG_STATE;    // f32[8] (1984..2016)
    pub const SCALAR_DG_CONSEC: u64 = SCALAR_DG_STATE + 32; // u32[8] (2016..2048)
    pub const SCALAR_DG_RAR: u64 = SCALAR_DG_STATE + 64;    // f32[8] (2048..2080)
    pub const SCALAR_DG_ZERO_STREAK: u64 = SCALAR_DG_STATE + 96; // u32[8] (2080..2112)
    pub const SCALAR_DG_SPAN_LOCK: u64 = SCALARS + 2112;  // u32 (bitmask: solo=bit0, MB lane li=bit li, 2112..2116)
    pub const SCALAR_DG_MB_PROBE_TOK: u64 = SCALARS + 2120; // u32[16] (2120..2184: MB child draft token per verify row)
    pub const SCALAR_DG_PROBES: u64 = SCALARS + 2192;     // 16 x 24 B = 384 B (`NcDriftGuardProbe[16]`, 2192..2576)
    pub const SCALAR_DG_DELTA12: u64 = SCALARS + 2576;    // f32[16] (2576..2640: top1-top2 margin per verify row)
    /// Prefill chunk-16 bitmask for `k_nc_gdp_wy_recur_tap` (`0` during 100% of normal serving; 2656..2664 < 0x1000).
    pub const SCALAR_TEACHER_GDP_MASK: u64 = SCALARS + 2656; // u64 (bit c = snapshot post-chunk-c GDP S)
    /// Prefill teacher `DF_TAPS` capture count for `k_nc_df_tap_copy` (`0` during 100% of normal serving; 2664..2668 < 0x1000).
    pub const SCALAR_TEACHER_DF_TAPS: u64 = SCALARS + 2664; // u32 (0 = off, seq_len = capture [L, 5, 3072] F32)
    // Calibration-free ACE Global Spectral Proxy table (`28 MoE layers x 512 experts x f32 = 56 KiB`)
    pub const ACE_GSP_TABLE: u64 = SCALARS + 0x1000;      // 0x1000..0xF000 < 0x10000
    // DAMP (arXiv:2608.27513) per-layer head precision map (`32 GDP layers x 24 heads x u8 = 768 B`: 0..5=FP16, 6..23=FP8)
    pub const DAMP_SLOT_TABLE: u64 = SCALARS + 0xF000;    // 0xF000..0xF300 < 0x10000 (EMBED_BF16)

    pub const EMBED_BF16: u64 = 0x0001_0000;        // 6.0 MiB  [1024, 3072] BF16
    pub const MTP_EMBED_IN: u64 = 0x0061_0000;      // 64 KiB   [1, 3072] BF16 (MTP single-step input)
    pub const STREAMS: u64 = 0x0062_0000;           // 36.0 MiB [1024, 3, 3072] FP32
    pub const X_BUF: u64 = 0x02A2_0000;             // 12.0 MiB [1024, 3072] FP32
    pub const SKIP_BUF: u64 = 0x0362_0000;          // 12.0 MiB [1024, 3072] FP32
    pub const UPDATE_BUF: u64 = 0x0422_0000;        // 12.0 MiB [1024, 3072] FP32
    pub const ROUTED_BUF: u64 = 0x04E2_0000;        // 12.0 MiB [1024, 3072] FP32

    // Quantized activation buffers for MXFP8 & NVFP4/MXFP4 Tensor Core GEMMs (`B <= 1024`)
    pub const X_MXFP8_DATA: u64 = 0x05A2_0000;      // 9.875 MiB [1024, 3072] FP8 E4M3 (DSA uses 3.0 MiB)
    // Dedicated SKIP_BUF NVFP4 buffer (alias upper 1.75 MiB of X_MXFP8_DATA, dead during all mixers & FFN!)
    pub const SKIP_MXFP4_DATA: u64 = 0x0640_0000;   // 1.5 MiB  [1024, 3072/2] E2M1
    pub const SKIP_MXFP4_SCALES: u64 = 0x0658_0000; // 256 KiB  [1024, 3072/16] UE4M3 (ends 0x065C_0000 < 0x0662_0000)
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
    // Pre-quantized L1-resident INT8 activations for 1-wave low-SMEM `LmHeadScreen1Q2Multi` (B=1..16)
    pub const SCREEN_Q2_XI: u64 = MIX_QKVGBD + 0x0008_0000;     //  48.0 KiB [96, 16, 8] i32
    pub const SCREEN_Q2_XD: u64 = MIX_QKVGBD + 0x0008_C000;     //   6.0 KiB [96, 16] f32
    pub const SCREEN_Q2_XS: u64 = MIX_QKVGBD + 0x0008_D800;     //   6.0 KiB [96, 16] f32
    pub const SCREEN_Q2_BAD: u64 = MIX_QKVGBD + 0x0008_F000;    //   4.0 KiB [16] u32

    // Host prefill staging buffer (`6.0 MiB` for `1024 * 3072` BF16)
    pub const PF_STAGE_BF16: u64 = 0x16B8_0000;

    // MTP hidden states & projection scratch (`0x1718_0000..0x1A19_0000`, 48 MiB)
    pub const H_RAW_BUF: u64 = 0x1718_0000;         // 12.0 MiB [1024, 3072] FP32
    pub const MTP_H_LAST: u64 = 0x17D8_0000;        // 64 KiB   [3072] FP32
    pub const MTP_H_CUR: u64 = 0x17D9_0000;         // 12.0 MiB [1024, 3072] FP32
    pub const MTP_Z: u64 = 0x1899_0000;             // 24.0 MiB [1024, 6144] FP32

    // DFlash-2 commit aliases (backbone is idle during df_commit; fits B <= 1024):
    pub const DF_FC_X_DATA: u64 = MIX_QKVGBD;                 // 15.0 MiB [1024, 15360] E4M3
    pub const DF_FC_X_SCALES: u64 = MIX_QKVGBD + 0x0100_0000; // 480 KiB  [1024, 480] UE8M0
    pub const DF_HCTX: u64 = X_BUF;                           // 12.0 MiB [1024, 3072] FP32
    pub const DF_HCTX_NORM: u64 = UPDATE_BUF;                 // 12.0 MiB [1024, 3072] FP32
    pub const DF_KV_OUT: u64 = FFN_HIDDEN;                    //  8.0 MiB [1024, 2048] FP32

    // DFlash-2 draft aliases (inside dead 36 MiB STREAMS; leaves MIX_QKVGBD free for LM-head screen!):
    pub const DF_X: u64 = STREAMS;                            // 192 KiB [16, 3072] FP32
    pub const DF_XN: u64 = STREAMS + 0x0004_0000;             // 192 KiB [16, 3072] FP32
    pub const DF_DYN: u64 = STREAMS + 0x0008_0000;            //  96 KiB [16, 1536] FP32
    pub const DF_CONV: u64 = STREAMS + 0x000A_0000;           // 192 KiB [16, 3072] FP32
    pub const DF_QKV: u64 = STREAMS + 0x000E_0000;            // 320 KiB [16, 5120] FP32
    pub const DF_Q_ROT: u64 = STREAMS + 0x0014_0000;          // 192 KiB [16, 3072] FP32
    pub const DF_K_BLK: u64 = STREAMS + 0x0018_0000;          //  64 KiB [16, 1024] FP32
    pub const DF_V_BLK: u64 = STREAMS + 0x0019_0000;          //  64 KiB [16, 1024] FP32
    pub const DF_ATTN_OUT: u64 = STREAMS + 0x001A_0000;       // 192 KiB [16, 3072] FP32
    pub const DF_SUB_OUT: u64 = STREAMS + 0x001E_0000;        // 192 KiB [16, 3072] FP32
    pub const DF_MLP_GU: u64 = STREAMS + 0x0022_0000;         // 1.5 MiB [16, 24576] FP32
    pub const DF_MLP_ACT: u64 = STREAMS + 0x003A_0000;        // 768 KiB [16, 12288] FP32
    pub const DF_SEL_H: u64 = STREAMS + 0x0046_0000;          //  16 KiB [16, 256] FP32
    pub const DF_TOP32_VALS: u64 = STREAMS + 0x0047_0000;     //   4 KiB [16, 32] FP32
    pub const DF_TOP32_IDS: u64 = STREAMS + 0x0047_1000;      //   4 KiB [16, 32] u32
    // DASH + DMTP + SlimSpec aliases (inside dead 36 MiB STREAMS, 0 B extra VRAM!)
    pub const DF_DMTP_MID: u64 = STREAMS + 0x0048_0000;       //   4 KiB [1, 256] FP32
    pub const DF_DMTP_DELTA: u64 = STREAMS + 0x0048_1000;     //  16 KiB [1, 3072] FP32
    pub const DF_GDP_Q: u64 = STREAMS + 0x0049_0000;          // 192 KiB [16, 3072] FP32
    pub const DF_GDP_O: u64 = STREAMS + 0x004C_0000;          //  96 KiB [16, 1536] FP32
    pub const DF_SLIM_Z: u64 = STREAMS + 0x004E_0000;         //  32 KiB [16, 384] FP32
    // Prefill-speed teacher top-64 exact INT8 logit staging (dead STREAMS during LM head, 0 B extra VRAM!)
    pub const TEACHER_TOP64_IDS: u64 = STREAMS + 0x0050_0000;    //   4 KiB [15, 64] u32 (3,840 B)
    pub const TEACHER_TOP64_LOGITS: u64 = STREAMS + 0x0050_1000; //   4 KiB [15, 64] u16 f16 (1,920 B)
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
    pub out_q_data: u64,   // 0 to skip inline NVFP4 quant
    pub out_q_scales: u64,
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
    pub out_q0_data: u64,   // 0 to skip inline NVFP4 quant of out_x0
    pub out_q0_scales: u64,
    pub out_q1_data: u64,   // 0 to skip inline NVFP4 quant of out_x1
    pub out_q1_scales: u64,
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
pub struct PNcGdpGatedNorm {
    pub y: u64,
    pub o_norm: u64,
    pub batch_ptr: u64,
    pub out_q_data: u64,   // 0 to skip inline NVFP4 quant
    pub out_q_scales: u64,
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
    pub aux_zero_buf: u64, // 0 or IDX_SCORES + 16 MiB (zeros global_hist/low_hist/out_cnt/tie_cnt)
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
    pub tree_anc_ptr: u64, // 0 = linear causal, else u32[8] ancestor bitmask for TreeWY verify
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
    pub tree_anc_ptr: u64, // 0 = linear causal, else u32[8] ancestor bitmask for TreeWY verify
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
    pub out_q_data: u64,   // 0 to skip inline NVFP4 quant
    pub out_q_scales: u64,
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
    pub gsp_layer: u64,      // 0 for MTP/exact; ACE_GSP_TABLE + moe_idx * 2048 for MoE layers
    pub ace_thresh_ptr: u64, // SCALAR_ACE_THRESH (0.0 = exact full K=10)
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
    pub top_weights: u64,
    pub coprune_cfg_ptr: u64,
    pub anchor_mask: u32,
    pub _pad: u32,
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
    pub out_q_data: u64,   // 0 to skip inline NVFP4 quant
    pub out_q_scales: u64,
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
    pub samp_cfg_ptr: u64, // u32[sample_cnt * 8] (0 to disable truncation/penalties)
    pub q2_perm: u64,      // u32[VOCAB_SIZE] permutation (0 = identity)
    pub n_tiles_ptr: u64,  // u32* tile cap (0 = full 8192 tiles = 262K exact)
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
    pub tree_parent_ptr: u64, // 0 = linear chain, else i32[8] parent indices for TreeWY verify
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpRecurSnap {
    pub y: u64,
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
    pub tree_parent_ptr: u64, // 0 = linear chain, else i32[8] parent indices for TreeWY verify
}

/// Standalone parameter packet for parallel 2-barrier Twig/TreeWY GDP verification
/// (`k_nc_gdp_tree_wy_verify`, decoupled from `PNcGdpRecurSnap`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpTreeWyVerify {
    pub y: u64,
    pub qkvgbd: u64,
    pub state_s: u64,
    pub snap_s_base: u64,
    pub snap_stride: u64,
    pub batch_ptr: u64,
    pub tree_parent_ptr: u64,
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
    pub damp_slot_ptr: u64, // DAMP_SLOT_TABLE (32x24 u8: 0..5=FP16, 6..23=FP8)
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
    pub q2_perm: u64,      // u32[VOCAB_SIZE] permutation table
    pub init_ident: u32,   // 1 = write identity perm & pack; 0 = pack using existing q2_perm
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcQuantXToQ2 {
    pub q2_xi: u64,
    pub q2_xd: u64,
    pub q2_xs: u64,
    pub q2_bad: u64,
    pub x_final: u64,
    pub batch_ptr: u64,
    pub sample_cnt_ptr: u64,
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
    pub samp_cfg_ptr: u64,
    pub dg_mode: u32, // 0 = non-verify/disabled, 1 = solo/tree verify, 2 = multi-batch verify
    pub _dg_pad: u32,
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
pub struct PNcDfTapCopy {
    pub taps_out: u64,
    pub x_in: u64,
    pub batch_ptr: u64,
    pub tap_idx: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfInitBlock {
    pub out_buf: u64,      // mode 0: DF_X F32[16, 3072]; mode 1: EMBED_BF16 u16[verify_b, 3072]
    pub embed_table: u64,  // VRAM BF16 [262144, 3072]
    pub ids_or_anchor: u64,// mode 0: SCALAR_DF_ANCHOR; mode 1: SCALAR_DF_DRAFT_IDS
    pub draft_ids_out: u64,// mode 0: SCALAR_DF_DRAFT_IDS (writes [0]=anchor); mode 1: count_ptr (SCALAR_DF_VERIFY_B)
    pub mask_token_id: u32,
    pub mode: u32,         // 0 = init draft DF_X[0..15] F32; 1 = stage EMBED_BF16[0..verify_b-1] BF16
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfRmsNorm {
    pub out_f32: u64,
    pub x_f32: u64,
    pub norm_w: u64,
    pub batch_ptr: u64,
    pub eps: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfConv4Pre {
    pub conv_out: u64,
    pub x_in: u64,
    pub dyn_in: u64,
    pub base_bf16: u64,
    pub block_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfConv4PostAddNorm {
    pub res_inout: u64,
    pub h_out: u64,
    pub sub_in: u64,
    pub dyn_in: u64,
    pub base_bf16: u64,
    pub norm_w: u64,
    pub block_size: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfQkNormRopeKv {
    pub qkv_in: u64,       // mode 0: DF_KV_OUT [B, 2048]; mode 1: DF_QKV [16, 5120]
    pub q_norm: u64,       // FP32 [128] (mode 1 only)
    pub k_norm: u64,       // FP32 [128]
    pub q_rot_out: u64,    // mode 1: DF_Q_ROT [16, 3072]
    pub k_or_ring: u64,    // mode 0: ring_layer_base; mode 1: DF_K_BLK [16, 1024]
    pub v_blk_out: u64,    // mode 1: DF_V_BLK [16, 1024]
    pub pos_ptr: u64,      // SCALAR_POS (mode 0) or SCALAR_DF_CTX_LEN (mode 1)
    pub batch_ptr: u64,    // SCALAR_BATCH (mode 0) or SCALAR_DF_BATCH16 (mode 1)
    pub active_slot_ptr: u64,
    pub ring_slot_stride: u64,
    pub ring_len: u32,
    pub use_rope: u32,
    pub mode: u32,         // 0 = commit KV to FP8 ring; 1 = draft Q/K/V
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfWindowGqa {
    pub attn_out: u64,
    pub q_rot: u64,
    pub k_blk: u64,
    pub v_blk: u64,
    pub ring_layer: u64,
    pub ctx_len_ptr: u64,
    pub active_slot_ptr: u64,
    pub ring_slot_stride: u64,
    pub window_len: u32,
    pub ring_len: u32,
    pub block_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfSwiglu {
    pub out_f32: u64,
    pub gu_f32: u64,
    pub block_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfLmHeadTop32I8 {
    pub vals_out: u64,
    pub ids_out: u64,
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub x_final: u64,
    pub lm_head_i8: u64,
    pub lm_head_scales: u64,
    pub num_slots: u32,
    pub _pad: u32,
    pub samp_cfg_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfSelectWalk {
    pub draft_ids_out: u64,
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub sel_h: u64,
    pub pred_cb: u64,
    pub succ_cb: u64,
    pub num_slots: u32,
    pub _pad: u32,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub pos_ptr: u64,
    pub samp_cfg_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDfCheckAccept {
    pub scalars_base: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDashDmtpInit {
    pub out_buf: u64,       // mode 0: DF_X [16, 3072]; mode 1: DF_DMTP_MID [256]; mode 2: DF_XN [16, 3072]; mode 3: DF_MLP_ACT [16, inter]
    pub aux_in: u64,        // mode 0: embed_table BF16; mode 1: unused; mode 2: res_inout (DF_X); mode 3: DF_MLP_GU [16, 2*inter]
    pub sub_or_delta: u64,  // mode 0: DF_DMTP_DELTA [3072] (0=skip); mode 2: sub_in (DF_SUB_OUT)
    pub norm_or_ids: u64,   // mode 0: anchor_ptr; mode 2: norm_w (0=no norm)
    pub t1_or_extra: u64,   // mode 0: t1_tok_ptr (SCALAR_OUT_TOK, 0=no T1)
    pub draft_ids_out: u64, // mode 0: SCALAR_DF_DRAFT_IDS
    pub param0: u32,        // mode 0: mask_token_id; mode 1: dmtp_rank; mode 2: dim (3072/1536); mode 3: inter_size
    pub param1: u32,        // mode 0/2/3: block_size (16)
    pub mode: u32,          // 0=DMTP dual-anchor init, 1=SiLU in-place, 2=residual add+RMSNorm, 3=var-inter SwiGLU
    pub eps_bits: u32,      // f32::to_bits(DF_RMS_NORM_EPS)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDashGdpRead {
    pub o_out: u64,          // DF_GDP_O [16, 1536] FP32
    pub q_in: u64,           // DF_GDP_Q [16, 3072] FP32
    pub gdp_state_base: u64, // active_gdp_va(0) + layer_idx * GDP_LAYER_STATE_BYTES + GDP_STATE_S_OFF
    pub active_slot_ptr: u64,
    pub gdp_slot_stride: u64,
    pub block_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDashDfly2Attn {
    pub attn_out: u64,       // DF_ATTN_OUT [16, 3072] FP32
    pub q_rot: u64,          // DF_Q_ROT [16, 3072] FP32
    pub k_blk: u64,          // DF_K_BLK [16, 1024] FP32
    pub v_blk: u64,          // DF_V_BLK [16, 1024] FP32
    pub dsa_kv_layer: u64,   // target dsa_slots_va + dsa_layer_idx * dsa_layer_stride (0=block-only)
    pub topk_ids: u64,       // target IDX_TOPK_IDS [2048] u32
    pub dsa_k_up: u64,       // BF16 [1024, 256]
    pub dsa_v_up: u64,       // BF16 [1024, 256]
    pub ctx_len_ptr: u64,    // SCALAR_DF_CTX_LEN
    pub active_slot_ptr: u64,
    pub dsa_slot_stride: u64,
    pub block_size: u32,
    pub topk_cap: u32,       // 2048
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDashSlimLmHead {
    pub vals_out: u64,      // SAMPLE_VALS [16, 752] f32
    pub ids_out: u64,       // SAMPLE_IDS [16, 752] u32
    pub z_in: u64,          // DF_SLIM_Z [num_slots, slim_rank] FP32
    pub w_up_data: u64,     // NVFP4 [VOCAB_SIZE, slim_rank/2] u8
    pub w_up_scales: u64,   // UE4M3 [VOCAB_SIZE, slim_rank/16] u8
    pub num_slots_ptr: u64, // SCALAR_DF_SLOTS14 or SCALAR_DF_SLOTS15
    pub slim_rank: u32,     // 384 (must be <= 512, divisible by 16)
    pub vocab_size: u32,    // 262,144
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcLmHeadScreen2Top64 {
    pub out_ids_ptr: u64,    // TEACHER_TOP64_IDS [15, 64] u32
    pub out_logits_f16: u64, // TEACHER_TOP64_LOGITS [15, 64] u16 (IEEE FP16)
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub x_final: u64,
    pub lm_head_i8: u64,
    pub lm_head_scales: u64,
    pub batch_ptr: u64,
    pub sample_cnt_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpWyRecurTap {
    pub y: u64,
    pub wy_buf: u64,
    pub state_s: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub batch_ptr: u64,
    pub snap_out: u64,      // gdp_snap_va [<=16, 3, 24, 64, 128] BF16 (18 MiB <= 484 MiB!)
    pub snap_mask_ptr: u64, // SCALAR_TEACHER_GDP_MASK (0 during 100% of normal serving!)
    pub tap_layer_idx: u32, // 0, 1, or 2 for GDP layers [7, 18, 30]
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcWideWriteReadNorm {
    pub streams: u64,
    pub write_logit: u64,
    pub retention_logit: u64,
    pub y: u64,
    pub extra: u64,         // 0 if none (mixer/dense); ROUTED_BUF for MoE
    pub out_x0: u64,        // X_BUF
    pub read_logit0: u64,
    pub norm_w0: u64,
    pub out_x1_or_raw: u64, // SKIP_BUF (mode=1), H_RAW_BUF (mode=2), or 0 (mode=0)
    pub read_logit1: u64,   // mode=1 only
    pub norm_w1: u64,       // mode=1 only
    pub batch_ptr: u64,
    pub mode: u32,          // 0=single, 1=dual, 2=single+raw
    pub q0_sc_off: u32,     // byte delta from out_q0_data to out_q0_scales (0x0080_0000)
    pub out_q0_data: u64,   // 0 to skip inline NVFP4 quant of out_x0
    pub out_q1_data: u64,   // mode=1 only, 0 to skip inline NVFP4 quant of out_x1 (scales at +0x0018_0000)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeRouteAndGroup {
    pub router_down: u64,
    pub bias: u64,
    pub ids_out: u64,
    pub weights_out: u64,
    pub csr_offsets: u64,
    pub csr_tok: u64,
    pub csr_dst: u64,
    pub tile_meta: u64,
    pub tile_off: u64,
    pub num_tiles: u64,
    pub batch_ptr: u64,
    pub routed_scale: f32,
    pub rd_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaIndexTopkFused {
    pub topk_ids_out: u64,
    pub cand_buf: u64,
    pub iq: u64,
    pub idx_kw: u64,
    pub ik_layer_base: u64,
    pub ik_sc_layer_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcDsaMqaGroupPf {
    pub y_out: u64,
    pub qkv: u64,
    pub kv_layer_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub topk_ids: u64,
    pub union_scratch: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub out_q_data: u64,
    pub out_q_scales: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcGdpCommitFactors {
    pub state_base: u64,
    pub snap_base: u64,
    pub accept_ptr: u64,
    pub layer_stride: u64,
    pub snap_stride: u64,
    pub win_path_ptr: u64, // 0 = linear 0..accept-1, else u32[8] winning tree path
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcBootAceGsp {
    pub gsp_out: u64,
    pub experts_base: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMtpDsaStoreWin {
    pub qkv: u64,
    pub kv_layer_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub multi_slot: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMtpDsaMqaWin {
    pub split_out: u64,
    pub qkv: u64,
    pub kv_layer_base: u64,
    pub active_slot_ptr: u64,
    pub slot_stride: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub n_splits: u32,
    pub multi_slot: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcBootDampMask {
    pub damp_slot_out: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub layer_idx: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcTreeCommitAux {
    pub dsa_slot0_base: u64,
    pub dsa_layer_stride: u64,
    pub dsa_layer_kv_bytes: u64,
    pub dsa_layer_ik_bytes: u64,
    pub embed_bf16: u64,
    pub h_raw_buf: u64,
    pub pos_ptr: u64,
    pub accept_ptr: u64,
    pub win_path_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcPenUpdate {
    pub pen_counts: u64,
    pub mode_ptr: u64,
    pub slot_ptr: u64,
    pub cnt_ptr: u64,
    pub toks_ptr: u64,
    pub vocab_size: u32,
    pub slot_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbGdpCommitFactors {
    pub state_base: u64,
    pub snap_base: u64,
    pub mb_ctl_base: u64,
    pub slot_stride: u64,
    pub layer_stride: u64,
    pub snap_stride: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMbMtpCtrl {
    pub scalars_base: u64,
    pub mb_ctl_base: u64,
    pub pf_stage_base: u64,
    pub embed_table: u64,
    pub embed_bf16: u64,
    pub mtp_embed_in: u64,
    pub mtp_h_cur: u64,
    pub mtp_h_last: u64,
    pub x_buf: u64,
    pub h_raw_buf: u64,
    pub mode: u32,
    pub step_d: u32,
    pub lane_idx: u32,
    pub vocab_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeRcoUp {
    pub mid_bf16: u64,
    pub x_in: u64,
    pub experts_base: u64,
    pub tables_fp16: u64,
    pub csr_tok: u64,
    pub csr_dst: u64,
    pub tile_meta: u64,
    pub tile_off: u64,
    pub num_tiles: u64,
    pub expert_stride: u64,
    pub x_stride: u32,
    pub x_col_off: u32,
    pub qtype: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeRcoDown {
    pub partial_out: u64,
    pub mid_bf16: u64,
    pub experts_base: u64,
    pub tables_fp16: u64,
    pub csr_dst: u64,
    pub tile_meta: u64,
    pub tile_off: u64,
    pub num_tiles: u64,
    pub expert_stride: u64,
    pub w2_off: u64,
    pub qtype: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMxcodeUp {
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
    pub expert_stride: u64,
    pub cfg: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNcMoeMxcodeDown {
    pub partial_out: u64,
    pub mid_data: u64,
    pub mid_scales: u64,
    pub experts_base: u64,
    pub csr_dst: u64,
    pub tile_meta: u64,
    pub tile_off: u64,
    pub num_tiles: u64,
    pub expert_stride: u64,
    pub w2_off: u64,
    pub cfg: u32,
    pub _pad: u32,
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
        assert_eq!(size_of::<NemoChonkDfLayerOffsets>(), 112);
        assert_eq!(size_of::<NemoChonkDfHeader>(), 656);
        assert_eq!(size_of::<NemoChonkDashLayerOffsets>(), 128);
        assert_eq!(size_of::<NemoChonkDashHeader>(), 736);
        assert!(size_of::<PNcDashDmtpInit>() <= 128);
        assert!(size_of::<PNcDashGdpRead>() <= 128);
        assert!(size_of::<PNcDashDfly2Attn>() <= 128);
        assert!(size_of::<PNcDashSlimLmHead>() <= 128);
        assert_eq!(size_of::<PNcLmHeadScreen2Top64>(), 72);
        assert!(size_of::<PNcLmHeadScreen2Top64>() <= 128);
        assert_eq!(size_of::<PNcGdpWyRecurTap>(), 72);
        assert!(size_of::<PNcGdpWyRecurTap>() <= 128);
        assert_eq!(size_of::<NemoChonkDashHeader>(), 736);
        assert_eq!(core::mem::offset_of!(NemoChonkHeader, dash), 13_816);
        let mut h_dash: NemoChonkHeader = unsafe { core::mem::zeroed() };
        h_dash.flags = FLAG_HAS_DASH;
        h_dash.dash.enabled = 1;
        h_dash.dash.num_layers = 3;
        h_dash.dash.inter_size = 4096;
        h_dash.dash.slim_rank = DASH_SLIM_RANK as u32;
        h_dash.dash.dmtp_rank = DASH_DMTP_RANK as u32;
        h_dash.dash.flags = DASH_FLAG_DMTP | DASH_FLAG_GDP_READER | DASH_FLAG_DFLY2_DSA | DASH_FLAG_SLIMSPEC;
        h_dash.dash.final_norm = 256;
        h_dash.dash.dmtp_w_down = 512;
        h_dash.dash.dmtp_w_up = 768;
        h_dash.dash.slim_w_down = 1024;
        h_dash.dash.slim_w_up = 2048;
        assert!(h_dash.has_dash());
        assert!(h_dash.has_dash_dmtp());
        assert!(h_dash.has_dash_slimspec());
        // Invalid slim_rank (>384 or non-multiple of 16) or missing SlimSpec must be rejected
        let mut h_bad = h_dash;
        h_bad.dash.slim_rank = 512;
        assert!(!h_bad.has_dash());
        h_bad.dash.slim_rank = 380;
        assert!(!h_bad.has_dash());
        h_bad.dash.slim_rank = 384;
        h_bad.dash.flags &= !DASH_FLAG_SLIMSPEC;
        assert!(!h_bad.has_dash());
        assert!(size_of::<PNcWideWriteReadNorm>() <= 128);
        assert!(size_of::<PNcWideReadNormDual>() <= 128);
        assert!(size_of::<PNcMoeRouteAndGroup>() <= 128);
        assert!(size_of::<PNcMoeGroupTiles>() <= 128);
        assert!(size_of::<PNcMoeRouter>() <= 128);
        assert!(size_of::<PNcDsaIndexTopkFused>() <= 128);
        assert_eq!(size_of::<PNcDsaMqaGroupPf>(), 88);
        assert!(size_of::<PNcDsaMqaGroupPf>() <= 128);
        // Verify prefill DSA IDX_SCORES (256 MiB) sub-allocations fit with headroom:
        // - Indexer (1-Pass Prof-K): 4 MiB hist/cnt header + 1024 * 30,720 * 8 B u64 cand_buf = 244 MiB <= 256 MiB
        // - MQA union scratch: 512 pairs * 4096 * 4 B = 8 MiB <= 256 MiB
        let idx_scores_avail = scratch::ARENA_BYTES - scratch::IDX_SCORES;
        assert_eq!(idx_scores_avail, 256 * 1024 * 1024);
        assert!(0x0040_0000u64 + (NC_MAX_BATCH as u64) * 30_720 * 8 <= idx_scores_avail);
        assert!(((NC_MAX_BATCH / 2) as u64) * 4096 * 4 <= idx_scores_avail);
        // Verify strict monotonicity of `nc_idx_bin8` and zero-false-negative invariant of `nc_idx_bin8_fprev`.
        let score_key16 = |f: f32| -> u32 {
            let u = f.to_bits();
            let mut b = if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
                0x7FC0u32
            } else {
                let l = (u >> 16) & 1;
                ((u.wrapping_add(0x7FFF + l)) >> 16) & 0xFFFF
            };
            if (b & 0x7FFF) == 0 {
                b = 0;
            }
            b ^ if (b & 0x8000) != 0 { 0xFFFF } else { 0x8000 }
        };
        let idx_bin8 = |k: u32| -> u32 {
            if k >= 0xBA80 {
                if k < 0xC780 { 36 + ((k - 0xBA80) >> 4) } else { 244 + ((k - 0xC780) >> 11) }
            } else if k > 0x8000 {
                35
            } else if k == 0x8000 {
                34
            } else if k >= 0x4800 {
                33
            } else if k >= 0x3800 {
                1 + ((k - 0x3800) >> 7)
            } else {
                0
            }
        };
        let idx_bin8_fprev = |bin: u32| -> f32 {
            if bin == 0 {
                return f32::NEG_INFINITY;
            }
            if bin == 34 {
                return f32::from_bits(0x8001_0000);
            }
            let k_min = if bin >= 244 {
                0xC780 + ((bin - 244) << 11)
            } else if bin >= 36 {
                0xBA80 + ((bin - 36) << 4)
            } else if bin == 35 {
                0x8001
            } else if bin == 33 {
                0x4800
            } else {
                0x3800 + ((bin - 1) << 7)
            };
            let k_prev = k_min - 1;
            let bf16 = k_prev ^ if (k_prev & 0x8000) != 0 { 0x8000 } else { 0xFFFF };
            f32::from_bits(bf16 << 16)
        };
        let mut prev_bin = 0u32;
        for k in 0u32..=0xFFFF {
            let b = idx_bin8(k);
            assert!(b < 256);
            assert!(b >= prev_bin, "non-monotonic bin8 at k={k:#x}");
            prev_bin = b;
        }
        for bin in 1u32..=251 {
            let fp = idx_bin8_fprev(bin);
            assert!(idx_bin8(score_key16(fp)) < bin, "fprev mapped >= bin={bin}");
        }
        assert!(size_of::<PNcGdpCommitFactors>() <= 128);
        assert!(size_of::<PNcBootAceGsp>() <= 128);
        assert!(size_of::<PNcMtpDsaStoreWin>() <= 128);
        assert!(size_of::<PNcMtpDsaMqaWin>() <= 128);
        assert!(size_of::<PNcBootDampMask>() <= 128);
        assert!(size_of::<PNcTreeCommitAux>() <= 128);
        assert!(size_of::<PNcPenUpdate>() <= 128);
        assert_eq!(GDP_STATE_S_OFF, 202_752);
        assert_eq!(size_of::<PNcMbGdpRecur>(), 88);
        assert_eq!(size_of::<PNcMbGdpRecurSnap>(), 104);
        assert!(size_of::<PNcMbGdpCommitFactors>() <= 128);
        assert!(size_of::<PNcMbMtpCtrl>() <= 128);
        assert!(size_of::<PNcMoeRcoUp>() <= 128);
        assert!(size_of::<PNcMoeRcoDown>() <= 128);
        assert!(size_of::<PNcMoeMxcodeUp>() <= 128);
        assert!(size_of::<PNcMoeMxcodeDown>() <= 128);
        assert_eq!(size_of::<PNcMoeMxcodeUp>(), 96);
        assert_eq!(size_of::<PNcMoeMxcodeDown>(), 88);
        for qt in 1u8..=5u8 {
            assert_eq!(rco_qtype::expert_mat_bytes(qt) % 256, 0);
            assert!(mxcode_cfg::is_valid(qt));
            assert_eq!(mxcode_cfg::qblock_bytes(qt) % 16, 0);
            assert_eq!(mxcode_cfg::expert_mat_bytes(qt) % 256, 0);
        }
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::PRESCALE_128), 983_040);
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::PRESCALE_64), 1_081_344);
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::PRESCALE_32), 1_277_952);
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::POSTSCALE_128), 887_808);
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::POSTSCALE_64), 989_184);
        let mut h: NemoChonkHeader = unsafe { core::mem::zeroed() };
        h.flags = FLAG_RCO_EXPERTS;
        h._reserved[0] = 0; // valid Region A offset 0
        assert!(h.has_rco_experts());
        assert!(!h.has_mxcode_experts());
        h.flags = FLAG_MXCODE_EXPERTS;
        assert!(h.has_mxcode_experts());
        assert!(!h.has_rco_experts());
        assert!(size_of::<PNcLmHeadSample1I8>() <= 128);
        assert!(size_of::<PNcLmHeadScreen2I8>() <= 128);
        assert!(size_of::<PNcQuantXToQ2>() <= 128);
        assert!(scratch::SCREEN_CAND_VALS + (NC_MAX_SAMPLE_BATCH as u64) * (LM_HEAD_GRID as u64) * 4 * 4 <= scratch::SCREEN_CAND_IDS);
        assert!(scratch::SCREEN_CAND_IDS + (NC_MAX_SAMPLE_BATCH as u64) * (LM_HEAD_GRID as u64) * 4 * 4 <= scratch::SCREEN_Q2_XI);
        assert_eq!(scratch::SCREEN_Q2_XD - scratch::SCREEN_Q2_XI, 0xC000);
        assert_eq!(scratch::SCREEN_Q2_XS - scratch::SCREEN_Q2_XI, 0xD800);
        assert_eq!(scratch::SCREEN_Q2_BAD - scratch::SCREEN_Q2_XI, 0xF000);
        assert!(size_of::<PNcDfLmHeadTop32I8>() <= 128);
        assert!(size_of::<PNcDfSelectWalk>() <= 128);
        assert!(size_of::<PNcDsaIndexScoreBatch>() <= 128);
        assert!(size_of::<PNcDsaStoreFp8>() <= 128);
        assert!(size_of::<PNcDsaMqaSplitk>() <= 128);
        assert_eq!(GDP_STATE_S_OFF, 202_752);
        assert_eq!(size_of::<PNcGdpRecur>(), 88);
        assert_eq!(size_of::<PNcGdpRecurSnap>(), 96);
        assert!(size_of::<PNcGdpConvSiluSnap>() <= 128);
        assert!(size_of::<PNcGdpRecurSnap>() <= 128);
        assert_eq!(size_of::<PNcGdpTreeWyVerify>(), 56);
        assert_eq!(GDP_PREFIX_LAYER_BYTES % 4096, 0);
        assert_eq!(MTP_WIN_SLOT_BYTES % 4096, 0);
        assert!(scratch::ACE_GSP_TABLE + 28 * 512 * 4 <= scratch::DAMP_SLOT_TABLE);
        assert!(scratch::DAMP_SLOT_TABLE + 32 * 24 <= scratch::EMBED_BF16);
        assert!(scratch::X_MXFP8_DATA + 1024 * 3072 <= scratch::SKIP_MXFP4_DATA);
        assert!(scratch::SKIP_MXFP4_DATA + 1024 * 1536 <= scratch::SKIP_MXFP4_SCALES);
        assert!(scratch::SKIP_MXFP4_SCALES + 1024 * 192 <= scratch::X_MXFP8_SCALES);
        assert_eq!(scratch::SCALAR_MB_ANCHOR_MASK, scratch::SCALAR_COPRUNE_CFG + 8);
        assert_eq!(scratch::SCALAR_ACCEPT_PROB, scratch::SCALAR_COPRUNE_CFG + 12);
        assert!(scratch::SCALAR_ACCEPT_PROB + 32 <= scratch::SCALAR_SAMP_CFG);
        assert_eq!(COPRUNE_ACCEPTMOE_DEFAULT, 0x0101_4832);
        // DriftGuard + AdaptiveSpec ABI & scratch layout invariants
        assert_eq!(KERNEL_VERSION, 43);
        assert_eq!(size_of::<NcDriftGuardCfg>(), 64);
        assert_eq!(size_of::<NcDriftGuardProbe>(), 24);
        assert_eq!(size_of::<PNcLmHeadScreen2I8>(), 104);
        assert!(size_of::<PNcLmHeadScreen2I8>() <= 128);
        assert_eq!(DRIFTGUARD_MASK_BYTES, 32_768);
        assert!(scratch::SCALAR_PEN_TOKS + 64 <= scratch::SCALAR_DG_CFG);
        assert_eq!(scratch::SCALAR_DG_STATE, scratch::SCALAR_DG_CFG + 64);
        assert_eq!(scratch::SCALAR_DG_SPAN_LOCK, scratch::SCALAR_DG_STATE + 128);
        assert!(scratch::SCALAR_DG_DELTA12 + 64 <= scratch::SCALAR_TEACHER_GDP_MASK);
        assert!(scratch::SCALAR_TEACHER_GDP_MASK + 8 <= scratch::SCALAR_TEACHER_DF_TAPS);
        assert!(scratch::SCALAR_TEACHER_DF_TAPS + 4 <= scratch::ACE_GSP_TABLE);
        assert_eq!(scratch::SCALAR_TEACHER_GDP_MASK % 8, 0);
        assert_eq!(scratch::SCALAR_TEACHER_DF_TAPS % 4, 0);
        assert!(
            (crate::ipc::TEACHER_MAX_ANCHORS * crate::ipc::TEACHER_GDP_ANCHOR_BYTES) as u64
                <= TEACHER_DF_TAPS_SNAP_OFF
        );
        assert!(
            TEACHER_DF_TAPS_SNAP_OFF
                + (crate::ipc::TEACHER_MAX_SEQ * crate::ipc::TEACHER_DF_TAPS_ROW_F32_BYTES) as u64
                <= (NC_MAX_VERIFY_BATCH as u64) * GDP_TOTAL_STATE_BYTES
        );
        assert!(scratch::TEACHER_TOP64_LOGITS + 4096 <= scratch::X_BUF);
    }

    #[test]
    fn driftguard_five_gates_ledger_bounds_and_off_invariance() {
        let probe_ok = NcDriftGuardProbe {
            p_y: 0.60,
            p_d: 0.15,
            ratio: 0.25,
            deficit: 1.386,
            rank_d: 3,
            _pad: 0,
        };
        // Exact zero-effect when OFF
        assert_eq!(
            driftguard_eval_gates(&NcDriftGuardCfg::OFF, false, false, false, &probe_ok, 0.0, 0),
            None
        );
        assert!(!driftguard_should_pivot_trunc(&NcDriftGuardCfg::OFF, 3, 0.2, true, true));

        let safe = NcDriftGuardCfg::SAFE;
        // Gate 1: bidirectional red-zone + span lock
        assert_eq!(driftguard_eval_gates(&safe, true, false, false, &probe_ok, 0.0, 0), None);
        assert_eq!(driftguard_eval_gates(&safe, false, true, false, &probe_ok, 0.0, 0), None);
        assert_eq!(driftguard_eval_gates(&safe, false, false, true, &probe_ok, 0.0, 0), None);
        // Gate 2: sharpness p_y >= tau_sharp (0.95)
        let sharp = NcDriftGuardProbe { p_y: 0.95, ..probe_ok };
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &sharp, 0.0, 0), None);
        // Gate 3: rank > R_max (6), ratio < alpha (0.14), p_d < p_min (0.04)
        let bad_rank = NcDriftGuardProbe { rank_d: 7, ..probe_ok };
        let bad_ratio = NcDriftGuardProbe { ratio: 0.139, ..probe_ok };
        let bad_floor = NcDriftGuardProbe { p_d: 0.039, ..probe_ok };
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &bad_rank, 0.0, 0), None);
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &bad_ratio, 0.0, 0), None);
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &bad_floor, 0.0, 0), None);
        // Gate 4: consecutive cap c >= m_consec (2)
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &probe_ok, 0.0, 2), None);

        // Gate 5: leaky-integrator accumulation, decay, and cap D_max = 3.0
        let l1 = driftguard_eval_gates(&safe, false, false, false, &probe_ok, 0.0, 0).unwrap();
        assert!((l1 - 1.386).abs() < 1e-5);
        let l2 = driftguard_eval_gates(&safe, false, false, false, &probe_ok, l1, 1).unwrap();
        assert!((l2 - (0.82 * 1.386 + 1.386)).abs() < 1e-5);
        assert!(l2 <= safe.d_max);
        // Third step after an exact-match reset (c=0, L *= gamma) would exceed D_max if deficit is large
        let l_decayed = l2 * safe.gamma;
        let big_def = NcDriftGuardProbe { deficit: 1.90, ratio: 0.15, p_d: 0.09, ..probe_ok };
        assert!(safe.gamma * l_decayed + big_def.deficit > safe.d_max);
        assert_eq!(
            driftguard_eval_gates(&safe, false, false, false, &big_def, l_decayed, 0),
            None
        );

        // Theorem 2 asymptotic ledger rate <= (1 - gamma) * D_max over long stream
        let mut ledger = 0.0f32;
        let mut consec = 0u32;
        let mut total_def = 0.0f32;
        let steps = 500usize;
        for step in 0..steps {
            if step % 3 == 2 {
                // exact match or bonus token decays ledger
                consec = 0;
                ledger *= safe.gamma;
            } else if let Some(ln) = driftguard_eval_gates(&safe, false, false, false, &probe_ok, ledger, consec) {
                total_def += probe_ok.deficit;
                ledger = ln;
                consec += 1;
            } else {
                consec = 0;
                ledger *= safe.gamma;
            }
            assert!(ledger <= safe.d_max + 1e-5);
        }
        let asymp_bound = (1.0 - safe.gamma) * safe.d_max + safe.d_max / (steps as f32);
        assert!(total_def / (steps as f32) <= asymp_bound + 1e-3);

        // PivotTrunc fires only when enabled, accept >= 2, delta_12 < tau_piv, and (R or span)
        let strict = NcDriftGuardCfg::STRICT;
        assert!(driftguard_should_pivot_trunc(&strict, 2, 0.8, true, false));
        assert!(driftguard_should_pivot_trunc(&strict, 4, 1.19, false, true));
        assert!(!driftguard_should_pivot_trunc(&strict, 1, 0.2, true, true));
        assert!(!driftguard_should_pivot_trunc(&strict, 3, 1.25, true, true));
        assert!(!driftguard_should_pivot_trunc(&strict, 3, 0.5, false, false));

        // AdaptiveSpec DCS + EMA
        assert!((adaptivespec_dcs_prob(0.40, 0.75) - 0.60).abs() < 1e-6);
        assert!((adaptivespec_dcs_prob(0.80, 0.90) - 1.00).abs() < 1e-6);
        assert!((adaptivespec_update_rar(0.50, 4, 4) - 0.65).abs() < 1e-6);

        // IPC round-trip preserves exact fields & forces OFF cleanly
        let ipc = safe.to_ipc_bytes();
        let rt = NcDriftGuardCfg::from_ipc_bytes(&ipc, 0xDEAD_BEEF);
        assert_eq!(rt.mask_va, 0xDEAD_BEEF);
        assert_eq!(rt.flags, safe.flags);
        assert_eq!(rt.r_max, safe.r_max);
        assert!((rt.d_max - safe.d_max).abs() < 1e-6);
        let off_rt = NcDriftGuardCfg::from_ipc_bytes(&NcDriftGuardCfg::OFF.to_ipc_bytes(), 0x1234);
        assert_eq!(off_rt, NcDriftGuardCfg::OFF);
    }
}
