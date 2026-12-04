//! Clean-room `CHQ4KERN` kernel bundle parser, scratch VRAM layout, and
//! `#[repr(C)]` CUDA 13.5 `sm_120a` `c[0x0][0x380..]` parameter structs.

use core::mem::size_of;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHQ4KERN";
pub const KERNEL_VERSION: u32 = 1;
pub const NUM_KERNELS: usize = 37;
pub const PREFILL_MAX_BATCH: usize = 16;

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
    pub const SCALARS: u64 = 0x0000_2000;         // 256 B  [pos:u32, inv_temp:f32, seed:u64, out_tok:u32, batch:u32]
    pub const SCALAR_POS: u64 = SCALARS;
    pub const SCALAR_INV_TEMP: u64 = SCALARS + 4;
    pub const SCALAR_SEED: u64 = SCALARS + 8;
    pub const SCALAR_OUT_TOK: u64 = SCALARS + 16;
    pub const SCALAR_BATCH: u64 = SCALARS + 20;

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
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PHcUpMix {
    pub cur: u64,
    pub w_up: u64,
    pub lo: u64,
    pub x_norm: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16MatvecHcCombine {
    pub res_hc: u64,
    pub w: u64,
    pub x: u64,
    pub inject: u64,
    pub k: u32,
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
    pub out: u64,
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
    pub x: u64,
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
    pub attn_out: u64,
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
    pub out_mid: u64,
    pub out_scalar: u64,
    pub w_gate: u64,
    pub w_up: u64,
    pub w_sh_gate: u64,
    pub x: u64,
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
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBHcUpMix {
    pub cur: u64,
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
    pub x: u64,
    pub inject: u64,
    pub k: u32,
    pub _pad: u32,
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
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBGdnConvSilu {
    pub qkv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBGdnDeltaRule {
    pub out: u64,
    pub qkv: u64,
    pub z: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm_w: u64,
    pub state_s: u64,
    pub batch_ptr: u64,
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
    pub x: u64,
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
    pub attn_out: u64,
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
pub struct PBMoeNvfp4GateUp {
    pub act_out: u64,
    pub gate_base: u64,
    pub up_base: u64,
    pub x: u64,
    pub top_ids: u64,
    pub batch_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBMoeNvfp4DownHc {
    pub res_hc: u64,
    pub down_base: u64,
    pub act_in: u64,
    pub top_ids: u64,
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
    pub batch_ptr: u64,
}
