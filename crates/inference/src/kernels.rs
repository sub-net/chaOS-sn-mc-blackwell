//! Clean-room `CHQ4KERN` kernel bundle parser, scratch VRAM layout, and
//! `#[repr(C)]` CUDA 13.5 `sm_120a` `c[0x0][0x380..]` parameter structs.

use core::mem::size_of;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHQ4KERN";
pub const KERNEL_VERSION: u32 = 1;
pub const NUM_KERNELS: usize = 18;

/// Canonical kernel indices matching `tools/build_kernels.py` `KERNEL_NAMES`.
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelId {
    InitResHc = 0,
    Bf16ToF32 = 1,
    HcNorm = 2,
    Bf16Matvec = 3,
    HcUpMix = 4,
    Bf16MatvecHcCombine = 5,
    PleFused = 6,
    GdnConvSilu = 7,
    GdnDeltaRule = 8,
    QsaQkRopeCache = 9,
    QsaGqaDecode = 10,
    MoeRouterTopk8 = 11,
    MoeNvfp4GateUp = 12,
    MoeNvfp4Down = 13,
    SharedGateUpSilu = 14,
    AddScaledHcCombine = 15,
    SampleStage1 = 16,
    SampleStage2 = 17,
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

/// Fixed offsets inside the single 4 MiB GDDR7 activation scratch arena.
/// All buffers are 256-byte aligned and live comfortably inside RTX 5090's 96 MiB L2 cache.
pub mod scratch {
    pub const ARENA_BYTES: u64 = 4 * 1024 * 1024;

    pub const EMBED_BF16: u64 = 0x0000_0000;      // 4 KiB  [2048] BF16
    pub const PLE_BF16: u64 = 0x0000_1000;        // 4 KiB  [2048] BF16
    pub const SCALARS: u64 = 0x0000_2000;         // 256 B  [pos:u32, inv_temp:f32, seed:u64, out_tok:u32]
    pub const SCALAR_POS: u64 = SCALARS;
    pub const SCALAR_INV_TEMP: u64 = SCALARS + 4;
    pub const SCALAR_SEED: u64 = SCALARS + 8;
    pub const SCALAR_OUT_TOK: u64 = SCALARS + 16;

    pub const RES_HC: u64 = 0x0001_0000;          // 32 KiB [4, 2048] F32
    pub const X_NORM: u64 = 0x0001_8000;          // 32 KiB [4, 2048] F32
    pub const HC_LO: u64 = 0x0002_0000;           // 1 KiB  [256] F32
    pub const HC_GATE: u64 = 0x0002_1000;         // 32 KiB [4, 2048] F32
    pub const HC_INJECT: u64 = 0x0002_9000;       // 256 B  [4] F32
    pub const CUR: u64 = 0x0002_A000;             // 8 KiB  [2048] F32

    pub const PLE_EMB: u64 = 0x0003_0000;         // 8 KiB  [2048] F32
    pub const PLE_K_RAW: u64 = 0x0003_2000;       // 32 KiB [8192] F32
    pub const PLE_V: u64 = 0x0003_A000;           // 8 KiB  [2048] F32

    pub const QKV: u64 = 0x0004_0000;             // 32 KiB [8192] F32 (also QSA q_gate_raw)
    pub const Z_BUF: u64 = 0x0004_8000;           // 16 KiB [4096] F32 (also QSA q_out)
    pub const A_BUF: u64 = 0x0004_C000;           // 1 KiB  [32] F32
    pub const B_BUF: u64 = 0x0004_D000;           // 1 KiB  [32] F32
    pub const ATTN_MID: u64 = 0x0005_0000;        // 16 KiB [4096] F32 (GDN / QSA out before out_proj)
    pub const BLOCK_OUT: u64 = 0x0005_4000;       // 8 KiB  [2048] F32
    pub const QSA_GATE: u64 = 0x0005_8000;        // 16 KiB [4096] F32
    pub const QSA_K_RAW: u64 = 0x0005_C000;       // 2 KiB  [512] F32
    pub const QSA_V_RAW: u64 = 0x0005_D000;       // 2 KiB  [512] F32

    pub const ROUTER_LOGITS: u64 = 0x0006_0000;   // 1 KiB  [256] F32
    pub const TOP_IDS: u64 = 0x0006_1000;         // 256 B  [8] U32
    pub const TOP_WEIGHTS: u64 = 0x0006_2000;     // 256 B  [8] F32
    pub const MOE_ACT: u64 = 0x0006_4000;         // 16 KiB [8, 512] F32
    pub const SH_GATE: u64 = 0x0006_8000;         // 2 KiB  [512] F32
    pub const SH_UP: u64 = 0x0006_9000;           // 2 KiB  [512] F32
    pub const SH_MID: u64 = 0x0006_A000;          // 2 KiB  [512] F32
    pub const SH_SCALAR: u64 = 0x0006_B000;       // 256 B  [1] F32
    pub const SH_OUT: u64 = 0x0006_C000;          // 8 KiB  [2048] F32

    pub const SAMPLE_VALS: u64 = 0x0007_0000;     // 1 KiB  [256] F32
    pub const SAMPLE_IDS: u64 = 0x0007_1000;      // 1 KiB  [256] U32
    pub const LOGITS: u64 = 0x0010_0000;          // ~1 MiB [248320] F32
}

/// Convert any `#[repr(C)]` kernel parameter struct into a byte slice for `c[0x0][0x380..]`.
#[inline]
pub fn param_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}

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
pub struct PMoeNvfp4Down {
    pub ffn_out: u64,
    pub down_base: u64,
    pub act_in: u64,
    pub top_ids: u64,
    pub top_weights: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSharedGateUpSilu {
    pub out_mid: u64,
    pub w_gate: u64,
    pub w_up: u64,
    pub x: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PAddScaledHcCombine {
    pub res_hc: u64,
    pub moe_out: u64,
    pub sh_out: u64,
    pub sh_scalar: u64,
    pub inject: u64,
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
