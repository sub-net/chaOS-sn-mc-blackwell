//! `CHMCKERN` bundle parser, scratch layout, and MiniCPM-o `sm_120a` parameter structs.

use core::mem::size_of;

pub use crate::bundle::KernelMeta;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHMCKERN";
pub const KERNEL_VERSION: u32 = 1;
pub const NUM_KERNELS: usize = 21;

#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McKernelId {
    RmsNormI8 = 0,
    ResidualAddBf16 = 1,
    I8Matvec = 2,
    Bf16Matvec = 3,
    GdnInProj = 4,
    GdnConvSilu = 5,
    GdnDeltaRuleSilu = 6,
    QuantI8 = 7,
    QsaQkv = 8,
    QsaRopeCache = 9,
    QsaGqa = 10,
    MoeRouter = 11,
    MoeGateUp = 12,
    MoeDownRes = 13,
    SharedGateUp = 14,
    SharedDownRes = 15,
    EmbedLookup = 16,
    HiddenBf16 = 17,
    Argmax = 18,
    ListenSpeak = 19,
    Bf16ToF32 = 20,
}

pub type KernelBundle<'a> = crate::bundle::KernelBundle<'a, NUM_KERNELS>;

#[inline]
pub fn parse_kernel_bundle(raw: &[u8]) -> Option<KernelBundle<'_>> {
    crate::bundle::KernelBundle::parse(raw, &KERNEL_MAGIC, KERNEL_VERSION)
}

#[inline]
pub fn param_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((val as *const T) as *const u8, size_of::<T>()) }
}

pub mod scratch {
    pub const ARENA_BYTES: u64 = 16 * 1024 * 1024;
    pub const RES: u64 = 0x0000_0000; // f32[2048]
    pub const NORM: u64 = 0x0000_2000; // f32[2048]
    pub const XI8: u64 = 0x0000_4000; // i8[2048]
    pub const XSC: u64 = 0x0000_4800; // f32[128] block-16 scales
    pub const QKV: u64 = 0x0000_5000; // f32[8192]
    pub const Z: u64 = 0x0000_D000; // f32[4096]
    pub const AA: u64 = 0x0001_1000; // f32[32]
    pub const BB: u64 = 0x0001_1080; // f32[32]
    pub const GDN_I8: u64 = 0x0001_1100; // i8[4096]
    pub const GDN_SC: u64 = 0x0012_2000; // f32[256] block-16 scales for 4096-d GDN out
    pub const QGATE: u64 = 0x0001_2200; // f32[8192]
    pub const KRAW: u64 = 0x0001_A200; // f32[512]
    pub const VRAW: u64 = 0x0001_AA00; // f32[512]
    pub const Q: u64 = 0x0001_B200; // f32[4096]
    pub const GATE: u64 = 0x0001_F200; // f32[4096]
    pub const ATTN_I8: u64 = 0x0002_3200; // i8[4096]
    pub const ATTN_SC: u64 = 0x0012_2400; // f32[256] block-16 scales for 4096-d QSA out
    pub const PROJ: u64 = 0x0002_4300; // f32[2048]
    pub const ROUTER: u64 = 0x0002_6300; // f32[256]
    pub const TOP_IDS: u64 = 0x0002_6700; // u32[8]
    pub const TOP_W: u64 = 0x0002_6720; // f32[8]
    pub const MOE_ACT: u64 = 0x0002_6740; // f32[8*512]
    pub const SH_I8: u64 = 0x0002_A740; // i8[512]
    pub const SH_SC: u64 = 0x0002_A940; // f32[32]
    pub const SH_SCALAR: u64 = 0x0002_A9C0; // f32
    pub const SH_OUT: u64 = 0x0002_A9D0; // f32[2048]
    pub const SH_MID: u64 = 0x0002_C9D0; // f32[512]
    pub const LOGITS: u64 = 0x0002_D1D0; // f32[248168]
    pub const HIDDEN: u64 = 0x0012_0000; // bf16[2048]
    pub const TOKEN: u64 = 0x0012_1000; // u32
    pub const LS: u64 = 0x0012_1010; // f32 listen, f32 speak
    pub const POS: u64 = 0x0012_1020; // u32
    pub const ROPE_DELTA: u64 = 0x0012_1024; // i32
    pub const MROPE: u64 = 0x0012_1030; // u32[3] T,H,W; zero means use POS+delta
    pub const TOK_ID: u64 = 0x0012_1040; // u32 consumed token
    pub const EMBED_BF16: u64 = 0x0012_1100; // bf16[2048] host-supplied embedding
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PRmsNormI8 {
    pub out_f32: u64,
    pub out_i8: u64,
    pub out_sc: u64,
    pub x: u64,
    pub w_bf16: u64,
    pub n: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PResidualAdd {
    pub res: u64,
    pub delta: u64,
    pub n: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PI8Matvec {
    pub out: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub m: u32,
    pub k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16Matvec {
    pub out: u64,
    pub w: u64,
    pub x: u64,
    pub m: u32,
    pub k: u32,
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
    pub x_i8: u64,
    pub x_sc: u64,
    pub x_f32: u64,
    pub hidden: u32,
    pub qkv: u32,
    pub vdim: u32,
    pub vheads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnConv {
    pub qkv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub channels: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnDeltaSilu {
    pub out_f32: u64,
    pub qkv: u64,
    pub z: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub norm_w: u64,
    pub state_s: u64,
    pub k_heads: u32,
    pub v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQuantI8 {
    pub dst_i8: u64,
    pub dst_sc: u64,
    pub src: u64,
    pub n: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaQkv {
    pub out_q: u64,
    pub out_k: u64,
    pub out_v: u64,
    pub w_q: u64,
    pub w_k: u64,
    pub w_v: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub hidden: u32,
    pub q_rows: u32,
    pub kv_rows: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaRope {
    pub q_out: u64,
    pub gate_out: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub q_gate: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub pos_ptr: u64,
    pub rope_delta_ptr: u64,
    pub mrope_ptr: u64,
    pub max_seq: u32,
    pub q_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaGqa {
    pub out_f32: u64,
    pub q: u64,
    pub gate: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub pos_ptr: u64,
    pub max_seq: u32,
    pub q_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeRouter {
    pub top_ids: u64,
    pub top_w: u64,
    pub logits: u64,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeGateUp {
    pub act_out: u64,
    pub gate_base: u64,
    pub up_base: u64,
    pub x: u64,
    pub top_ids: u64,
    pub hidden: u32,
    pub inter: u32,
    pub experts: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeDownRes {
    pub out: u64,
    pub down_base: u64,
    pub act: u64,
    pub top_ids: u64,
    pub top_w: u64,
    pub shared: u64,
    pub shared_scalar: u64,
    pub hidden: u32,
    pub inter: u32,
    pub experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSharedGateUp {
    pub out_mid: u64,
    pub out_scalar: u64,
    pub w_gate: u64,
    pub w_up: u64,
    pub w_scalar: u64,
    pub x: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub hidden: u32,
    pub inter: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSharedDownRes {
    pub residual: u64,
    pub w_down: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub scalar: u64,
    pub hidden: u32,
    pub inter: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PEmbedLookup {
    pub out_f32: u64,
    pub table_bf16: u64,
    pub tok_ptr: u64,
    pub hidden: u32,
    pub vocab: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PHiddenBf16 {
    pub out_bf16: u64,
    pub x: u64,
    pub n: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PArgmax {
    pub out_tok: u64,
    pub logits: u64,
    pub vocab: u32,
    pub mask_controls: u32,
    pub listen_id: u32,
    pub speak_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PListenSpeak {
    pub out_ls: u64,
    pub logits: u64,
    pub listen_id: u32,
    pub speak_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16ToF32 {
    pub out: u64,
    pub src: u64,
    pub n: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<PGdnInProj>() <= 128);
    assert!(size_of::<PQsaRope>() <= 128);
    assert!(size_of::<PMoeDownRes>() <= 128);
    assert!(size_of::<PSharedGateUp>() <= 128);
};
