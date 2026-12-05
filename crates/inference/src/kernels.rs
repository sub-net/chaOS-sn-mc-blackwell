//! Clean-room `CHQ4KERN` kernel bundle parser, scratch VRAM layout, and
//! `#[repr(C)]` CUDA 13.5 `sm_120a` `c[0x0][0x380..]` parameter structs.

use core::mem::size_of;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHQ4KERN";
pub const KERNEL_VERSION: u32 = 1;
pub const NUM_KERNELS: usize = 72;
pub const PREFILL_MAX_BATCH: usize = 16;
pub const MAX_BATCH_SLOTS: usize = 4;

/// `MsgType::TokenStep` mode flags (carried in `payload[4..8]`).
pub const STEP_MODE_PREFILL: u32 = 0;
pub const STEP_MODE_SAMPLE: u32 = 1;
pub const STEP_MODE_DF_MASK_INIT: u32 = 2;
pub const STEP_MODE_DF_DRAFT: u32 = 3;
pub const STEP_MODE_DF_VERIFY: u32 = 4;
pub const STEP_MODE_CACHE_SAVE: u32 = 5;
pub const STEP_MODE_CACHE_RESTORE: u32 = 6;
pub const STEP_MODE_CACHE_INFO: u32 = 7;
pub const STEP_MODE_SLOT_RESET: u32 = 8;
pub const STEP_MODE_SLOT_CACHE_RESTORE: u32 = 9;
pub const STEP_MODE_MB_STEP: u32 = 10;

/// Canonical kernel indices matching `tools/build_kernels.py` `KERNEL_NAMES`.
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelId {
    InitResHc = 0,
    Bf16ToF32 = 1,
    HcNorm = 2,
    Bf16Matvec = 3,
    HcDownInject = 4,
    HcUpMix = 5,
    Bf16MatvecHcCombine = 6,
    PleFused = 7,
    GdnInProj = 8,
    GdnConvSilu = 9,
    GdnDeltaRule = 10,
    QsaQkvProj = 11,
    QsaQkRopeCache = 12,
    QsaGqaDecode = 13,
    MoeRouterTopk8 = 14,
    MoeNvfp4GateUp = 15,
    MoeNvfp4DownHc = 16,
    SharedGateUpSilu = 17,
    SampleStage1 = 18,
    SampleStage2 = 19,
    BInitResHc = 20,
    BHcNorm = 21,
    BBf16Gemm = 22,
    BHcDownInject = 23,
    BHcUpMix = 24,
    BBf16GemmHcCombine = 25,
    BPleFused = 26,
    BGdnInProj = 27,
    BGdnConvSilu = 28,
    BGdnDeltaRule = 29,
    BQsaQkvProj = 30,
    BQsaQkRopeCache = 31,
    BQsaGqaPrefill = 32,
    BMoeRouterTopk8 = 33,
    BMoeNvfp4GateUp = 34,
    BMoeNvfp4DownHc = 35,
    BSharedGateUpSilu = 36,
    I8Matvec = 37,
    BI8Gemm = 38,
    QuantI8 = 39,
    BQuantI8 = 40,
    BTapCopy = 41,
    GdnCommitConvAll = 42,
    GdnCommitSAll = 43,
    PleCommitConv = 44,
    DfInitBlock = 45,
    DfRmsNormQuant = 46,
    DfConv2PreQuant = 47,
    DfConv2PostAdd = 48,
    DfQkRopeRing = 49,
    DfWindowGqa = 50,
    DfSwigluQuant = 51,
    DfTop16Stage1 = 52,
    DfTop16Stage2 = 53,
    DfSelectPath = 54,
    BI8Gemm1W = 55,
    B8I8GemmHead = 56,
    BArgmaxS1 = 57,
    BArgmaxS2 = 58,
    BMoeGroupExperts = 59,
    BMoeReduceHc = 60,
    LoopCopyHc = 61,
    LoopEntryPrep = 62,
    LoopEntryFinish = 63,
    LoopMixerPrep = 64,
    LoopMixerFinish = 65,
    MbPleFused = 66,
    MbGdnConvSilu = 67,
    MbGdnDeltaRule = 68,
    MbQsaQkRopeCache = 69,
    MbQsaGqaDecode = 70,
    MbArgmaxS1 = 71,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct KernelMeta {
    pub code_offset: u32,
    pub code_size: u32,
    pub regs: u16,
    pub barriers: u8,
    pub smem_bytes: u32,
}

/// Parsed `CHQ4KERN` bundle referencing raw SASS code inside `-initrd`.
#[derive(Debug, Clone, Copy)]
pub struct KernelBundle<'a> {
    pub raw: &'a [u8],
    pub entries: [KernelMeta; NUM_KERNELS],
}

impl<'a> KernelBundle<'a> {
    pub fn parse(raw: &'a [u8]) -> Option<Self> {
        let hdr_len = 16 + NUM_KERNELS * 16;
        if raw.len() < hdr_len {
            return None;
        }
        if raw[0..8] != KERNEL_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(raw[8..12].try_into().ok()?);
        let cnt = u32::from_le_bytes(raw[12..16].try_into().ok()?);
        if ver != KERNEL_VERSION || cnt as usize != NUM_KERNELS {
            return None;
        }
        let mut entries = [KernelMeta::default(); NUM_KERNELS];
        for (i, slot) in entries.iter_mut().enumerate() {
            let o = 16 + i * 16;
            let code_offset = u32::from_le_bytes(raw[o..o + 4].try_into().ok()?);
            let code_size = u32::from_le_bytes(raw[o + 4..o + 8].try_into().ok()?);
            let regs = u16::from_le_bytes(raw[o + 8..o + 10].try_into().ok()?);
            let barriers = raw[o + 10];
            let smem_bytes = u32::from_le_bytes(raw[o + 12..o + 16].try_into().ok()?);
            let end = (code_offset as usize).checked_add(code_size as usize)?;
            if end > raw.len() || (code_offset & 0xF) != 0 {
                return None;
            }
            *slot = KernelMeta {
                code_offset,
                code_size,
                regs,
                barriers,
                smem_bytes,
            };
        }
        Some(Self { raw, entries })
    }
}

/// Fixed offsets inside the single 16 MiB GDDR7 activation scratch arena.
/// Single-token decode buffers occupy 0..4 MiB; batched prefill (B<=16) occupies 4..9 MiB.
pub mod scratch {
    pub const ARENA_BYTES: u64 = 16 * 1024 * 1024;

    // --- Scalars & Single-Token Decode Arena (0x0000_0000..0x003F_FFFF) ---
    pub const EMBED_BF16: u64 = 0x0000_0000;      // 4 KiB  [2048] BF16
    pub const PLE_BF16: u64 = 0x0000_1000;        // 4 KiB  [2048] BF16
    pub const SCALARS: u64 = 0x0000_2000;         // 256 B scalar control block
    pub const SCALAR_POS: u64 = SCALARS;          // u32
    pub const SCALAR_INV_TEMP: u64 = SCALARS + 4; // f32
    pub const SCALAR_SEED: u64 = SCALARS + 8;     // u64
    pub const SCALAR_OUT_TOK: u64 = SCALARS + 16; // u32
    pub const SCALAR_BATCH: u64 = SCALARS + 20;   // u32
    pub const SCALAR_VERIFY_MODE: u64 = SCALARS + 24; // u32 (0=normal prefill, 1=verify save-only)
    pub const SCALAR_ACCEPT_LEN: u64 = SCALARS + 28;  // u32 (1..=8)
    pub const SCALAR_DF_BATCH: u64 = SCALARS + 32;    // u32 (fixed 7 or 8 for DFlash2 draft/select)
    pub const SCALAR_DF_ANCHOR_ID: u64 = SCALARS + 36;// u32
    pub const SCALAR_DF_BATCH_8: u64 = SCALARS + 40;  // u32 (constant 8)
    pub const SCALAR_DF_BATCH_7: u64 = SCALARS + 44;  // u32 (constant 7)
    pub const SCALAR_ONE: u64 = SCALARS + 48;         // u32 (constant 1)
    pub const MB_DESC: u64 = 0x0000_2400;             // 248 B MbBatchDesc for multi-slot batching

    pub const RES_HC: u64 = 0x0001_0000;          // 32 KiB [4, 2048] F32
    pub const X_NORM: u64 = 0x0001_8000;          // 32 KiB [4, 2048] F32
    pub const HC_LO: u64 = 0x0002_0000;           // 1 KiB  [256] F32
    pub const HC_GATE: u64 = 0x0002_1000;         // 32 KiB [4, 2048] F32
    pub const HC_INJECT: u64 = 0x0002_9000;       // 256 B  [4] F32
    pub const CUR: u64 = 0x0002_A000;             // 8 KiB  [2048] F32

    pub const PLE_EMB: u64 = 0x0003_0000;         // 8 KiB  [2048] F32
    pub const PLE_K_RAW: u64 = 0x0003_2000;       // 32 KiB [8192] F32
    pub const PLE_V: u64 = 0x0003_A000;           // 8 KiB  [2048] F32

    pub const QKV: u64 = 0x0004_0000;             // 32 KiB [8192] F32
    pub const Z_BUF: u64 = 0x0004_8000;           // 16 KiB [4096] F32
    pub const A_BUF: u64 = 0x0004_C000;           // 1 KiB  [32] F32
    pub const B_BUF: u64 = 0x0004_D000;           // 1 KiB  [32] F32
    pub const ATTN_MID: u64 = 0x0005_0000;        // 16 KiB [4096] F32
    pub const QSA_GATE: u64 = 0x0005_8000;        // 16 KiB [4096] F32
    pub const QSA_K_RAW: u64 = 0x0005_C000;       // 2 KiB  [512] F32
    pub const QSA_V_RAW: u64 = 0x0005_D000;       // 2 KiB  [512] F32

    pub const ROUTER_LOGITS: u64 = 0x0006_0000;   // 1 KiB  [256] F32
    pub const TOP_IDS: u64 = 0x0006_1000;         // 256 B  [8] U32
    pub const TOP_WEIGHTS: u64 = 0x0006_2000;     // 256 B  [8] F32
    pub const MOE_ACT: u64 = 0x0006_4000;         // 16 KiB [8, 512] F32
    pub const SH_MID: u64 = 0x0006_A000;          // 2 KiB  [512] F32
    pub const SH_SCALAR: u64 = 0x0006_B000;       // 256 B  [1] F32
    pub const SH_OUT: u64 = 0x0006_C000;          // 8 KiB  [2048] F32

    pub const SAMPLE_VALS: u64 = 0x0007_0000;     // 1 KiB  [256] F32
    pub const SAMPLE_IDS: u64 = 0x0007_1000;      // 1 KiB  [256] U32
    pub const X_NORM_I8: u64 = 0x0007_2000;       // 8 KiB  [4, 2048] S8
    pub const X_NORM_SC: u64 = 0x0007_4000;       // 256 B  [4] F32
    pub const CUR_I8: u64 = 0x0007_5000;          // 2 KiB  [2048] S8
    pub const CUR_SC: u64 = 0x0007_6000;          // 256 B  [1] F32
    pub const ATTN_MID_I8: u64 = 0x0007_7000;     // 4 KiB  [4096] S8
    pub const ATTN_MID_SC: u64 = 0x0007_8000;     // 256 B  [32] F32
    pub const SH_MID_I8: u64 = 0x0007_9000;       // 512 B  [512] S8
    pub const SH_MID_SC: u64 = 0x0007_A000;       // 256 B  [1] F32
    pub const LOGITS: u64 = 0x0010_0000;          // ~1 MiB [248320] F32

    // --- Batched Prefill Arena (B <= 16, 0x0040_0000..0x008F_FFFF) ---
    pub const B_PAIRS_BF16: u64 = 0x0040_0000;    // 128 KiB [16, 4096] BF16 (embed + ple pairs)
    pub const B_RES_HC: u64 = 0x0042_0000;        // 512 KiB [16, 8192] F32
    pub const B_X_NORM: u64 = 0x004A_0000;        // 512 KiB [16, 8192] F32
    pub const B_HC_LO: u64 = 0x0052_0000;         // 16 KiB  [16, 256] F32
    pub const B_HC_INJECT: u64 = 0x0052_4000;     // 256 B   [16, 4] F32
    pub const B_CUR: u64 = 0x0052_5000;           // 128 KiB [16, 2048] F32

    pub const B_PLE_EMB: u64 = 0x0054_5000;       // 128 KiB [16, 2048] F32
    pub const B_PLE_K_RAW: u64 = 0x0056_5000;     // 512 KiB [16, 8192] F32
    pub const B_PLE_V: u64 = 0x005E_5000;         // 128 KiB [16, 2048] F32

    pub const B_QKV: u64 = 0x0060_5000;           // 512 KiB [16, 8192] F32
    pub const B_Z_BUF: u64 = 0x0068_5000;         // 256 KiB [16, 4096] F32
    pub const B_A_BUF: u64 = 0x006C_5000;         // 2 KiB   [16, 32] F32
    pub const B_B_BUF: u64 = 0x006C_6000;         // 2 KiB   [16, 32] F32
    pub const B_ATTN_MID: u64 = 0x006C_7000;      // 256 KiB [16, 4096] F32
    pub const B_QSA_GATE: u64 = 0x0070_7000;      // 256 KiB [16, 4096] F32
    pub const B_QSA_K_RAW: u64 = 0x0074_7000;     // 32 KiB  [16, 512] F32
    pub const B_QSA_V_RAW: u64 = 0x0074_F000;     // 32 KiB  [16, 512] F32

    pub const B_ROUTER_LOGITS: u64 = 0x0075_7000; // 16 KiB  [16, 256] F32
    pub const B_TOP_IDS: u64 = 0x0075_B000;       // 512 B   [16, 8] U32
    pub const B_TOP_WEIGHTS: u64 = 0x0075_C000;   // 512 B   [16, 8] F32
    pub const B_MOE_ACT: u64 = 0x0075_D000;       // 256 KiB [16, 8, 512] F32
    pub const B_SH_MID: u64 = 0x0079_D000;        // 32 KiB  [16, 512] F32
    pub const B_SH_SCALAR: u64 = 0x007A_5000;     // 64 B    [16] F32
    pub const B_SH_OUT: u64 = 0x007A_6000;        // 128 KiB [16, 2048] F32
    pub const B_X_NORM_I8: u64 = 0x0080_0000;     // 128 KiB [16, 8192] S8
    pub const B_X_NORM_SC: u64 = 0x0082_0000;     // 256 B   [16, 4] F32
    pub const B_CUR_I8: u64 = 0x0082_1000;        // 32 KiB  [16, 2048] S8
    pub const B_CUR_SC: u64 = 0x0082_9000;        // 256 B   [16] F32
    pub const B_ATTN_MID_I8: u64 = 0x0082_A000;   // 64 KiB  [16, 4096] S8
    pub const B_ATTN_MID_SC: u64 = 0x0083_A000;   // 2 KiB   [16, 32] F32 (per-head scales for GDN/QSA)
    pub const B_SH_MID_I8: u64 = 0x0083_B000;     // 8 KiB   [16, 512] S8
    pub const B_SH_MID_SC: u64 = 0x0083_D000;     // 256 B   [16] F32
    pub const B_MOE_EXP_IDS: u64 = 0x0084_0000;   // 512 B   [128] U32
    pub const B_MOE_EXP_COUNTS: u64 = 0x0084_0400;// 512 B   [128] U32
    pub const B_MOE_ACTIVE_CNT: u64 = 0x0084_0800;// 256 B   [1] U32
    pub const B_MOE_EXP_PAIRS: u64 = 0x0084_1000; // 8 KiB   [128, 16] U32
    pub const B_MOE_X_H16: u64 = 0x0084_3000;     // 64 KiB  [16, 2048] F16 (scaled 0.25x)
    pub const B_MOE_PARTIAL: u64 = 0x0086_0000;   // 1 MiB   [16, 8, 2048] F32
    pub const B_CUR_SC_P16: u64 = 0x0096_0000;    // 8 KiB   [16, 128] F32 (per-16 scales for B_CUR_I8)

    // --- Looped-Qwen4 Workspace & Mixer Scratch (0x0098_0000..0x00CA_0000) ---
    pub const LOOP_ANCHOR: u64 = 0x0098_0000;     // 512 KiB [16, 8192] F32
    pub const LOOP_S_PREV: u64 = 0x00A0_0000;     // 512 KiB [16, 8192] F32
    pub const LOOP_S_HAT: u64 = 0x00A8_0000;      // 512 KiB [16, 8192] F32
    pub const LOOP_CAT: u64 = 0x00B0_0000;        // 1 MiB   [16, 16384] F32 (reused as mixer u [16, 8192])
    pub const LOOP_MID: u64 = 0x00C0_0000;        // 64 KiB  [16, 128] F32
    pub const LOOP_DELTA: u64 = 0x00C1_0000;      // 512 KiB [16, 8192] F32
    pub const LOOP_A_RMS: u64 = 0x00C9_0000;      // 4 KiB   [16, 4] F32
}

/// Fixed offsets inside the 56 MiB GDDR7 DFlash2 + Verify workspace arena (supports up to 54 GDN slots).
pub mod df {
    pub const ARENA_BYTES: u64 = 56 * 1024 * 1024;
    pub const RING_LAYER_STRIDE: u64 = 2112 * 2 * 128 * 2; // 1,081,344 B per layer per K/V
    pub const GDN_SAVE_LAYER_QKV_BYTES: u64 = 8 * 8192 * 4;
    pub const GDN_SAVE_LAYER_AB_BYTES: u64 = 8 * 64 * 4;

    pub const GDN_PARAM_PTRS: u64 = 0x0000_0000;   // 2 KiB  [54, 2] U64 (T=3)
    pub const GDN_PARAM_PTRS_T1: u64 = 0x0000_0800;// 2 KiB  [30, 2] U64 (T=1)
    pub const MASK_BF16: u64 = 0x0000_1000;        // 4 KiB  [2048] BF16
    pub const ANCHOR_BF16: u64 = 0x0000_2000;      // 4 KiB  [2048] BF16
    pub const OUT_ARGMAX: u64 = 0x0000_3000;       // 4 KiB  [8] U32
    pub const DRAFT_IDS: u64 = 0x0000_4000;        // 4 KiB  [8] U32
    pub const CAND_VALS: u64 = 0x0000_5000;        // 4 KiB  [8, 16] F32
    pub const CAND_IDS: u64 = 0x0000_6000;         // 4 KiB  [8, 16] U32
    pub const SEL_G: u64 = 0x0000_7000;            // 8 KiB  [8, 256] F32
    pub const PART_VALS: u64 = 0x0001_0000;        // 32 KiB [8, 64, 16] F32
    pub const PART_IDS: u64 = 0x0001_8000;         // 32 KiB [8, 64, 16] U32

    pub const TAPS: u64 = 0x0002_0000;             // 640 KiB [16, 10240] F32
    pub const TAPS_I8: u64 = 0x000C_0000;          // 160 KiB [16, 10240] S8
    pub const TAPS_SC: u64 = 0x000E_8000;          // 4 KiB   [16] F32
    pub const CTX_F32: u64 = 0x000F_0000;          // 128 KiB [16, 2048] F32
    pub const CTX_I8: u64 = 0x0011_0000;           // 32 KiB  [16, 2048] S8
    pub const CTX_SC: u64 = 0x0011_8000;           // 4 KiB   [16] F32

    pub const X: u64 = 0x0012_0000;                // 64 KiB [8, 2048] F32
    pub const XN: u64 = 0x0013_0000;               // 64 KiB [8, 2048] F32
    pub const XN_I8: u64 = 0x0014_0000;            // 16 KiB [8, 2048] S8
    pub const XN_SC: u64 = 0x0014_4000;            // 4 KiB  [8] F32
    pub const DYN: u64 = 0x0014_5000;              // 16 KiB [8, 512] F32
    pub const CONV_I8: u64 = 0x0014_9000;          // 16 KiB [8, 2048] S8
    pub const CONV_SC: u64 = 0x0014_D000;          // 4 KiB  [8] F32
    pub const Q_RAW: u64 = 0x0015_0000;            // 64 KiB [8, 2048] F32
    pub const Q_ROT: u64 = 0x0016_0000;            // 64 KiB [8, 2048] F32
    pub const K_RAW: u64 = 0x0017_0000;            // 16 KiB [16, 256] F32
    pub const V_RAW: u64 = 0x0017_4000;            // 16 KiB [16, 256] F32
    pub const ATTN_OUT: u64 = 0x0018_0000;         // 64 KiB [8, 2048] F32
    pub const TMP: u64 = 0x0019_0000;              // 64 KiB [8, 2048] F32
    pub const GATE: u64 = 0x001A_0000;             // 192 KiB [8, 6144] F32
    pub const UP: u64 = 0x001D_0000;               // 192 KiB [8, 6144] F32
    pub const H_I8: u64 = 0x0020_0000;             // 48 KiB [8, 6144] S8
    pub const H_SC: u64 = 0x0020_C000;             // 4 KiB  [8] F32

    pub const PLE_BACKUP: u64 = 0x0021_0000;       // 288 KiB [9, 8192] F32
    pub const PLE_GVN_SAVE: u64 = 0x0026_0000;     // 256 KiB [8, 8192] F32
    pub const GDN_SAVE_AB: u64 = 0x002A_0000;      // 108 KiB [54, 8, 64] F32
    pub const GDN_SAVE_CONV_IN: u64 = 0x0030_0000; // 13.5 MiB [54, 8, 8192] F32
    pub const GDN_SAVE_QKV: u64 = 0x0110_0000;     // 13.5 MiB [54, 8, 8192] F32
    pub const LOGITS_B8: u64 = 0x01F0_0000;        // 7.58 MiB [8, 248320] F32
    pub const K_RING: u64 = 0x0280_0000;           // 5.16 MiB [5, 2112, 2, 128] BF16
    pub const V_RING: u64 = 0x02E0_0000;           // 5.16 MiB [5, 2112, 2, 128] BF16
}

#[inline]
pub fn param_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}

// --- Single-token decode parameter structs ---

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PInitResHc {
    pub res_hc: u64,
    pub embed_bf16: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16ToF32 {
    pub dst: u64,
    pub src: u64,
    pub n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PHcNorm {
    pub x_norm: u64,
    pub x_norm_i8: u64,
    pub x_norm_sc: u64,
    pub res_hc: u64,
    pub w_bf16: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16Matvec {
    pub out: u64,
    pub w: u64,
    pub x: u64,
    pub m: u32,
    pub k: u32,
    pub scale: f32,
    pub act_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PHcDownInject {
    pub lo_out: u64,
    pub inject_out: u64,
    pub w_down: u64,
    pub w_inject: u64,
    pub x_norm: u64,
    pub x_norm_i8: u64,
    pub x_norm_sc: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PHcUpMix {
    pub cur: u64,
    pub cur_i8: u64,
    pub cur_sc: u64,
    pub w_up: u64,
    pub lo: u64,
    pub x_norm: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16MatvecHcCombine {
    pub res_hc: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_scales: u64,
    pub inject: u64,
    pub k: u32,
    pub head_shift: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPleFused {
    pub res_hc: u64,
    pub ple_k_raw: u64,
    pub ple_v: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub pos_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnInProj {
    pub out_qkv: u64,
    pub out_z: u64,
    pub out_a: u64,
    pub out_b: u64,
    pub w_qkv: u64,
    pub w_z: u64,
    pub w_a: u64,
    pub w_b: u64,
    pub x: u64,
    pub x_i8: u64,
    pub x_sc_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnConvSilu {
    pub qkv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnDeltaRule {
    pub out_i8: u64,
    pub out_sc: u64,
    pub qkv: u64,
    pub z: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm_w: u64,
    pub state_s: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaQkvProj {
    pub out_q: u64,
    pub out_k: u64,
    pub out_v: u64,
    pub w_q: u64,
    pub w_k: u64,
    pub w_v: u64,
    pub x_i8: u64,
    pub x_sc_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaQkRopeCache {
    pub q_out: u64,
    pub gate_out: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub q_gate_raw: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub pos_ptr: u64,
    pub max_seq_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaGqaDecode {
    pub attn_out_i8: u64,
    pub attn_out_sc: u64,
    pub q: u64,
    pub gate: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub pos_ptr: u64,
    pub max_seq_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeRouterTopk8 {
    pub top_ids: u64,
    pub top_weights: u64,
    pub logits: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeNvfp4GateUp {
    pub act_out: u64,
    pub gate_base: u64,
    pub up_base: u64,
    pub x: u64,
    pub top_ids: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeNvfp4DownHc {
    pub res_hc: u64,
    pub down_base: u64,
    pub act_in: u64,
    pub top_ids: u64,
    pub top_weights: u64,
    pub sh_out: u64,
    pub sh_scalar: u64,
    pub inject: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSharedGateUpSilu {
    pub out_mid_i8: u64,
    pub out_mid_sc: u64,
    pub out_scalar: u64,
    pub w_gate: u64,
    pub w_up: u64,
    pub w_sh_gate: u64,
    pub x: u64,
    pub x_i8: u64,
    pub x_sc: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSampleStage1 {
    pub block_vals: u64,
    pub block_ids: u64,
    pub logits: u64,
    pub vocab: u32,
    pub _pad: u32,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSampleStage2 {
    pub out_token: u64,
    pub block_vals: u64,
    pub block_ids: u64,
}

// --- Batched prefill (B <= 16) parameter structs ---

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBInitResHc {
    pub res_hc: u64,
    pub ple_emb: u64,
    pub pairs_bf16: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBHcNorm {
    pub x_norm: u64,
    pub x_norm_i8: u64,
    pub x_norm_sc: u64,
    pub res_hc: u64,
    pub w_bf16: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBBf16Gemm {
    pub out: u64,
    pub w: u64,
    pub x: u64,
    pub m: u32,
    pub k: u32,
    pub scale: f32,
    pub act_mode: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBHcDownInject {
    pub lo_out: u64,
    pub inject_out: u64,
    pub w_down: u64,
    pub w_inject: u64,
    pub x_norm: u64,
    pub x_norm_i8: u64,
    pub x_norm_sc: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBHcUpMix {
    pub cur: u64,
    pub cur_i8: u64,
    pub cur_sc_p16: u64,
    pub w_up: u64,
    pub lo: u64,
    pub x_norm: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBBf16GemmHcCombine {
    pub res_hc: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub inject: u64,
    pub k: u32,
    pub head_shift: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBPleFused {
    pub res_hc: u64,
    pub ple_k_raw: u64,
    pub ple_v: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub verify_mode_ptr: u64,
    pub conv_backup: u64,
    pub ple_gvn_save: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBGdnInProj {
    pub out_qkv: u64,
    pub out_z: u64,
    pub out_a: u64,
    pub out_b: u64,
    pub w_qkv: u64,
    pub w_z: u64,
    pub w_a: u64,
    pub w_b: u64,
    pub x: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBGdnConvSilu {
    pub qkv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub batch_ptr: u64,
    pub verify_mode_ptr: u64,
    pub save_conv_in: u64,
    pub save_qkv: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBGdnDeltaRule {
    pub out_i8: u64,
    pub out_sc: u64,
    pub qkv: u64,
    pub z: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm_w: u64,
    pub state_s: u64,
    pub batch_ptr: u64,
    pub verify_mode_ptr: u64,
    pub save_ab: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBQsaQkvProj {
    pub out_q: u64,
    pub out_k: u64,
    pub out_v: u64,
    pub w_q: u64,
    pub w_k: u64,
    pub w_v: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBQsaQkRopeCache {
    pub q_out: u64,
    pub gate_out: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub q_gate_raw: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub pos_ptr: u64,
    pub max_seq_len: u32,
    pub _pad: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBQsaGqaPrefill {
    pub attn_out_i8: u64,
    pub attn_out_sc: u64,
    pub q: u64,
    pub gate: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub pos_ptr: u64,
    pub max_seq_len: u32,
    pub _pad: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeRouterTopk8 {
    pub top_ids: u64,
    pub top_weights: u64,
    pub logits: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeGroupExperts {
    pub exp_ids: u64,
    pub exp_counts: u64,
    pub exp_pairs: u64,
    pub active_cnt: u64,
    pub x_h16: u64,
    pub x_f32: u64,
    pub top_ids: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeNvfp4GateUp {
    pub act_out_h16: u64,
    pub gate_base: u64,
    pub up_base: u64,
    pub x_h16: u64,
    pub exp_ids: u64,
    pub exp_counts: u64,
    pub exp_pairs: u64,
    pub active_cnt: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeNvfp4DownHc {
    pub partial_out: u64,
    pub down_base: u64,
    pub act_in_h16: u64,
    pub exp_ids: u64,
    pub exp_counts: u64,
    pub exp_pairs: u64,
    pub active_cnt: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeReduceHc {
    pub res_hc: u64,
    pub partial_in: u64,
    pub top_weights: u64,
    pub sh_out: u64,
    pub sh_scalar: u64,
    pub inject: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBSharedGateUpSilu {
    pub out_mid: u64,
    pub out_scalar: u64,
    pub w_gate: u64,
    pub w_up: u64,
    pub w_sh_gate: u64,
    pub x: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PI8Matvec {
    pub out: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_sc_ptr: u64,
    pub m: u32,
    pub k: u32,
    pub scale: f32,
    pub act_mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBI8Gemm {
    pub out: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub m: u32,
    pub k: u32,
    pub scale: f32,
    pub act_mode: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQuantI8 {
    pub dst_i8: u64,
    pub dst_sc: u64,
    pub src: u64,
    pub n: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBQuantI8 {
    pub dst_i8: u64,
    pub dst_sc: u64,
    pub src: u64,
    pub n: u32,
    pub _pad: u32,
    pub batch_ptr: u64,
}

// --- DFlash2 + Verify parameter structs (kernels 41..54) ---

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBTapCopy {
    pub df_taps: u64,
    pub cur: u64,
    pub slot: u32,
    pub _pad: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnCommitConvAll {
    pub gdn_conv_base: u64,
    pub save_conv_in_base: u64,
    pub accept_len_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnCommitSAll {
    pub gdn_s_base: u64,
    pub save_qkv_base: u64,
    pub save_ab_base: u64,
    pub gdn_param_ptrs: u64,
    pub accept_len_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PPleCommitConv {
    pub conv_state: u64,
    pub conv_backup: u64,
    pub ple_gvn_save: u64,
    pub pos_ptr: u64,
    pub accept_len_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfInitBlock {
    pub x_out: u64,
    pub anchor_bf16: u64,
    pub mask_bf16: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfRmsNormQuant {
    pub y_f32: u64,
    pub y_i8: u64,
    pub y_sc: u64,
    pub src: u64,
    pub w_bf16: u64,
    pub row_offset: u32,
    pub _pad: u32,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfConv2PreQuant {
    pub y_i8: u64,
    pub y_sc: u64,
    pub z: u64,
    pub dyn_in: u64,
    pub base_k: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfConv2PostAdd {
    pub x: u64,
    pub z: u64,
    pub dyn_in: u64,
    pub base_k: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfQkRopeRing {
    pub q_out: u64,
    pub k_ring: u64,
    pub v_ring: u64,
    pub q_in: u64,
    pub k_in: u64,
    pub v_in: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub pos_ptr: u64,
    pub batch_ptr: u64,
    pub has_q: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfWindowGqa {
    pub attn_out: u64,
    pub q: u64,
    pub k_ring: u64,
    pub v_ring: u64,
    pub pos_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfSwigluQuant {
    pub h_i8: u64,
    pub h_sc: u64,
    pub gate: u64,
    pub up: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfTop16Stage1 {
    pub part_vals: u64,
    pub part_ids: u64,
    pub logits: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfTop16Stage2 {
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub out_argmax: u64,
    pub part_vals: u64,
    pub part_ids: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PDfSelectPath {
    pub draft_ids: u64,
    pub anchor_id_ptr: u64,
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub sel_g: u64,
    pub pred_cb: u64,
    pub succ_cb: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBArgmaxS1 {
    pub part_vals: u64,
    pub part_ids: u64,
    pub logits: u64,
    pub batch_ptr: u64,
    pub inv_temp_ptr: u64,
    pub seed_ptr: u64,
    pub pos_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBArgmaxS2 {
    pub out_argmax: u64,
    pub part_vals: u64,
    pub part_ids: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopCopyHc {
    pub dst: u64,
    pub src: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopEntryPrep {
    pub cat_out: u64,
    pub s_hat_out: u64,
    pub anchor_rms_out: u64,
    pub anchor: u64,
    pub s_prev: u64,
    pub norm_a_1p: u64,
    pub norm_s_1p: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopEntryFinish {
    pub res_hc: u64,
    pub anchor: u64,
    pub s_hat: u64,
    pub delta: u64,
    pub anchor_rms: u64,
    pub gs_tanh: u64,
    pub gm_tanh: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopMixerPrep {
    pub u_out: u64,
    pub s_prev: u64,
    pub mix_norm_1p: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLoopMixerFinish {
    pub res_hc: u64,
    pub delta: u64,
    pub gamma_tanh: u64,
    pub one_plus_dkappa_tanh: u64,
    pub batch_ptr: u64,
}

/// Multi-slot continuous batch descriptor placed at `scratch::MB_DESC` (248 B).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MbBatchDesc {
    pub batch_size: u32,
    pub _pad0: u32,
    pub pos: [u32; MAX_BATCH_SLOTS],
    pub kv_max_seq: [u32; MAX_BATCH_SLOTS],
    pub inv_temp: [f32; MAX_BATCH_SLOTS],
    pub seed: [u64; MAX_BATCH_SLOTS],
    pub gdn_s_base: [u64; MAX_BATCH_SLOTS],
    pub gdn_conv_base: [u64; MAX_BATCH_SLOTS],
    pub ple_conv_base: [u64; MAX_BATCH_SLOTS],
    pub k_cache_base: [u64; MAX_BATCH_SLOTS],
    pub v_cache_base: [u64; MAX_BATCH_SLOTS],
}

const _: () = {
    assert!(size_of::<MbBatchDesc>() == 248);
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbPleFused {
    pub res_hc: u64,
    pub ple_k_raw: u64,
    pub ple_v: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    pub conv_w: u64,
    pub desc: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbGdnConvSilu {
    pub qkv: u64,
    pub conv_w: u64,
    pub desc: u64,
    pub gdn_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbGdnDeltaRule {
    pub out_i8: u64,
    pub out_sc: u64,
    pub qkv: u64,
    pub z: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm_w: u64,
    pub desc: u64,
    pub gdn_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbQsaQkRopeCache {
    pub q_out: u64,
    pub gate_out: u64,
    pub q_gate_raw: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub q_norm_w: u64,
    pub k_norm_w: u64,
    pub desc: u64,
    pub qsa_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbQsaGqaDecode {
    pub attn_out_i8: u64,
    pub attn_out_sc: u64,
    pub q: u64,
    pub gate: u64,
    pub desc: u64,
    pub qsa_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMbArgmaxS1 {
    pub part_vals: u64,
    pub part_ids: u64,
    pub logits: u64,
    pub desc: u64,
}
