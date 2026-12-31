//! `CHMCKERN` bundle parser, scratch layout, and MiniCPM-o `sm_120a` parameter structs.

use core::mem::size_of;

pub use crate::bundle::KernelMeta;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHMCKERN";
pub const KERNEL_VERSION: u32 = 7;
pub const NUM_KERNELS: usize = 55;

/// Packed NVFP4 decode matrix bytes: `[M, K/2] e2m1x2 | [M, K/16] ue4m3 | [M] f32`, 256 B aligned.
#[inline]
pub const fn nvfp4_dense_bytes(m: u64, k: u64) -> u64 {
    ((m * (k / 2 + k / 16) + m * 4) + 255) & !255
}

/// Contiguous boot-time NVFP4 pack of every dense INT8 decode matrix.
pub const fn dense_nvfp4_total_bytes() -> u64 {
    let gdn = nvfp4_dense_bytes(8192, 2048)
        + nvfp4_dense_bytes(4096, 2048)
        + nvfp4_dense_bytes(2048, 4096);
    let qsa = nvfp4_dense_bytes(8192, 2048)
        + nvfp4_dense_bytes(512, 2048)
        + nvfp4_dense_bytes(512, 2048)
        + nvfp4_dense_bytes(2048, 4096);
    let sh = nvfp4_dense_bytes(512, 2048) + nvfp4_dense_bytes(512, 2048) + nvfp4_dense_bytes(2048, 512);
    30 * gdn + 10 * qsa + 40 * sh
}

#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McKernelId {
    RmsNormI8 = 0,
    GdnNormQuant = 1,
    I8Matvec = 2,
    GdnInProj = 3,
    GdnConvSilu = 4,
    GdnDeltaRuleSilu = 5,
    QsaQkv = 6,
    QsaRopeCache = 7,
    QsaGqaSplitK = 8,
    MoeRouter = 9,
    MoeGateUp = 10,
    MoeDownSharedRes = 11,
    SharedGateUp = 12,
    QsaGqaReduce = 13,
    EmbedLookup = 14,
    HiddenBf16 = 15,
    SampleTiles = 16,
    SampleFinish = 17,
    Bf16ToF32 = 18,
    VitBf16ToF32 = 19,
    VitPosAdd = 20,
    VitLayerNorm = 21,
    VitTcGemm = 22,
    VitFlashAttn = 23,
    VitGather2x2 = 24,
    VitWin4Attn = 25,
    VitMean4 = 26,
    VitF32ToBf16 = 27,
    PfRmsNormQuant = 28,
    TcI8Gemm = 29,
    PfGdnConvNorm = 30,
    PfGdnDeltaSilu = 31,
    PfGdnNormGateQuant = 32,
    PfQsaRopeCache = 33,
    PfQsaGqa = 34,
    PfMoeRouter = 35,
    PfMoeGroupCsr = 36,
    PfMoeGateUp = 37,
    PfMoeDownAcc = 38,
    PfSwigluQuant = 39,
    PfMoeAddRes = 40,
    PfCopyLast = 41,
    ApmIm2Col1d = 42,
    ApmPosAdd = 43,
    ApmFlashAttn = 44,
    ApmAvgPool5Bf16 = 45,
    QuantI8ToQ2 = 46,
    LmHeadScreen1Q2 = 47,
    LmHeadRescoreI8 = 48,
    QuantI8ToNvfp4 = 49,
    GdnInProjNvfp4 = 50,
    QsaQkvNvfp4 = 51,
    Nvfp4Matvec = 52,
    SharedGateUpNvfp4 = 53,
    MoeDownSharedResNvfp4 = 54,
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
    pub const GDN_SC: u64 = 0x0012_2C00; // f32[256] block-16 scales for 4096-d GDN out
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
    pub const SH_MID: u64 = 0x0002_C9D0; // f32[512]
    pub const LOGITS: u64 = 0x0002_D1D0; // f32[248168]
    pub const HIDDEN: u64 = 0x0012_0000; // bf16[2048]
    pub const POS: u64 = 0x0012_1020; // u32
    pub const ROPE_DELTA: u64 = 0x0012_1024; // i32
    pub const MROPE: u64 = 0x0012_1030; // u32[4] T,H,W,active (active!=0 enables 3D mRoPE)
    pub const TOK_ID: u64 = 0x0012_1040; // u32 consumed token
    pub const SAMPLE_CFG: u64 = TOK_ID + 4; // u32[3] listen, speak, (k << 1) | mask
    pub const EMBED_BF16: u64 = POS + 48; // bf16[2048] host-supplied embedding
    pub const SAMPLE_RESULT: u64 = 0x0012_2800; // f32[2] + up to 64 (f32, u32)
    pub const SAMPLE_TILES: u64 = 0x0013_0000; // 7760 padded warp maxima (f32, u32)
    pub const MOE_PARTIALS: u64 = 0x0014_0000; // f32[8][2048]
    pub const QSA_SPLITK_PARTIAL: u64 = 0x0020_0000; // f32[16][64][258]
    pub const Q2_CAND_VALS: u64 = 0x0040_0000; // f32[1020][4]
    pub const Q2_CAND_IDS: u64 = 0x0041_0000; // u32[1020][4]
    pub const Q2_BAD: u64 = 0x0042_0000; // 64 B
    pub const ATTN_OUT: u64 = 0x0012_4000; // f32[4096] 16 KiB GDN output before norm and gating
}

/// Ring-0 MiniCPM-o 5.5 Vision Tower (`MiniCPMV4_7VisionModel` + `vit_merger` + `resampler.mlp.0`)
/// BF16 GDDR7 weight layout and 160 MiB scratch arena offsets.
pub mod mc_vis {
    pub const PATCH_SIZE: usize = 14;
    pub const PATCH_DIM: usize = 3 * PATCH_SIZE * PATCH_SIZE; // 588
    pub const PATCH_DIM_PAD: usize = 640; // multiple of 32 for k_mc_vit_tc_gemm
    pub const HIDDEN: usize = 1152;
    pub const HEADS: usize = 16;
    pub const HEAD_DIM: usize = 72;
    pub const INTER: usize = 4304;
    pub const DEPTH: usize = 27;
    pub const INSERT_LAYER_ID: usize = 6;
    pub const POS_GRID: usize = 70;
    pub const POS_LEN: usize = POS_GRID * POS_GRID; // 4900
    pub const WIN_HIDDEN: usize = HIDDEN * 4; // 4608
    pub const WIN_INTER: usize = INTER * 4; // 17216
    pub const OUT_HIDDEN: usize = 2048;

    pub const MAX_PATCHES: u32 = 4096; // up to 64x64 patches = 896x896 px
    pub const MAX_MERGED1: u32 = MAX_PATCHES / 4; // 1024 (after vit_merger)
    pub const MAX_MERGED2: u32 = MAX_PATCHES / 16; // 256 (after resampler.mlp.0)

    const fn a256(x: u64) -> u64 {
        (x + 255) & !255
    }

    // --- Weight Buffer Offsets (all BF16, 256-byte aligned) ---
    pub const W_PATCH_W: u64 = 0; // [1152, 640] BF16
    pub const W_PATCH_B: u64 = a256(W_PATCH_W + (HIDDEN * PATCH_DIM_PAD * 2) as u64);
    pub const W_POS_EMBED: u64 = a256(W_PATCH_B + (HIDDEN * 2) as u64); // [4900, 1152] BF16
    pub const W_BLOCKS_BASE: u64 = a256(W_POS_EMBED + (POS_LEN * HIDDEN * 2) as u64);

    // Per-block layout (27 SigLIP encoder layers)
    pub const BLK_NORM1_W: u64 = 0;
    pub const BLK_NORM1_B: u64 = a256(BLK_NORM1_W + (HIDDEN * 2) as u64);
    pub const BLK_QKV_W: u64 = a256(BLK_NORM1_B + (HIDDEN * 2) as u64); // [3456, 1152]
    pub const BLK_QKV_B: u64 = a256(BLK_QKV_W + (HIDDEN * 3 * HIDDEN * 2) as u64);
    pub const BLK_PROJ_W: u64 = a256(BLK_QKV_B + (HIDDEN * 3 * 2) as u64); // [1152, 1152]
    pub const BLK_PROJ_B: u64 = a256(BLK_PROJ_W + (HIDDEN * HIDDEN * 2) as u64);
    pub const BLK_NORM2_W: u64 = a256(BLK_PROJ_B + (HIDDEN * 2) as u64);
    pub const BLK_NORM2_B: u64 = a256(BLK_NORM2_W + (HIDDEN * 2) as u64);
    pub const BLK_FC1_W: u64 = a256(BLK_NORM2_B + (HIDDEN * 2) as u64); // [4304, 1152]
    pub const BLK_FC1_B: u64 = a256(BLK_FC1_W + (INTER * HIDDEN * 2) as u64);
    pub const BLK_FC2_W: u64 = a256(BLK_FC1_B + (INTER * 2) as u64); // [1152, 4304]
    pub const BLK_FC2_B: u64 = a256(BLK_FC2_W + (HIDDEN * INTER * 2) as u64);
    pub const BLK_STRIDE: u64 = a256(BLK_FC2_B + (HIDDEN * 2) as u64);

    // vpm.vit_merger (executed after layer 6)
    pub const W_VM_NORM1_W: u64 = W_BLOCKS_BASE + (DEPTH as u64) * BLK_STRIDE;
    pub const W_VM_NORM1_B: u64 = a256(W_VM_NORM1_W + (HIDDEN * 2) as u64);
    pub const W_VM_QKV_W: u64 = a256(W_VM_NORM1_B + (HIDDEN * 2) as u64);
    pub const W_VM_QKV_B: u64 = a256(W_VM_QKV_W + (HIDDEN * 3 * HIDDEN * 2) as u64);
    pub const W_VM_PROJ_W: u64 = a256(W_VM_QKV_B + (HIDDEN * 3 * 2) as u64);
    pub const W_VM_PROJ_B: u64 = a256(W_VM_PROJ_W + (HIDDEN * HIDDEN * 2) as u64);
    pub const W_VM_PRENORM_W: u64 = a256(W_VM_PROJ_B + (HIDDEN * 2) as u64);
    pub const W_VM_PRENORM_B: u64 = a256(W_VM_PRENORM_W + (WIN_HIDDEN * 2) as u64);
    pub const W_VM_LIN1_W: u64 = a256(W_VM_PRENORM_B + (WIN_HIDDEN * 2) as u64); // [17216, 4608]
    pub const W_VM_LIN1_B: u64 = a256(W_VM_LIN1_W + (WIN_INTER * WIN_HIDDEN * 2) as u64);
    pub const W_VM_LIN2_W: u64 = a256(W_VM_LIN1_B + (WIN_INTER * 2) as u64); // [1152, 17216]
    pub const W_VM_LIN2_B: u64 = a256(W_VM_LIN2_W + (HIDDEN * WIN_INTER * 2) as u64);

    // vpm.post_layernorm + resampler.mlp.0
    pub const W_POST_LN_W: u64 = a256(W_VM_LIN2_B + (HIDDEN * 2) as u64);
    pub const W_POST_LN_B: u64 = a256(W_POST_LN_W + (HIDDEN * 2) as u64);
    pub const W_RES_PRENORM_W: u64 = a256(W_POST_LN_B + (HIDDEN * 2) as u64);
    pub const W_RES_PRENORM_B: u64 = a256(W_RES_PRENORM_W + (WIN_HIDDEN * 2) as u64);
    pub const W_RES_LIN1_W: u64 = a256(W_RES_PRENORM_B + (WIN_HIDDEN * 2) as u64); // [4608, 4608]
    pub const W_RES_LIN1_B: u64 = a256(W_RES_LIN1_W + (WIN_HIDDEN * WIN_HIDDEN * 2) as u64);
    pub const W_RES_LIN2_W: u64 = a256(W_RES_LIN1_B + (WIN_HIDDEN * 2) as u64); // [2048, 4608]
    pub const W_RES_LIN2_B: u64 = a256(W_RES_LIN2_W + (OUT_HIDDEN * WIN_HIDDEN * 2) as u64);
    pub const WEIGHTS_TOTAL_BYTES: u64 = a256(W_RES_LIN2_B + (OUT_HIDDEN * 2) as u64);

    // --- 160 MiB Vision Scratch Arena ---
    pub const SCRATCH_BYTES: u64 = 160 * 1024 * 1024;
    pub const SCALARS: u64 = 0x0000_0000; // u32[8]: n0, n1, gh0, gw0, n2, gh1, gw1, 0
    pub const SCALAR_N0: u64 = SCALARS;
    pub const SCALAR_N1: u64 = SCALARS + 4;
    pub const SCALAR_GH0: u64 = SCALARS + 8;
    pub const SCALAR_GW0: u64 = SCALARS + 12;
    pub const SCALAR_N2: u64 = SCALARS + 16;
    pub const SCALAR_GH1: u64 = SCALARS + 20;
    pub const SCALAR_GW1: u64 = SCALARS + 24;
    pub const PATCHES_BF16: u64 = 0x0000_1000; // 5 MiB  [<=4096, 640] BF16
    pub const OUT_BF16: u64 = 0x0060_0000; // 1 MiB  [<=256, 2048] BF16
    pub const X: u64 = 0x0080_0000; // 18 MiB [<=4096, 1152] F32
    pub const X_WIN: u64 = 0x01A0_0000; // 18 MiB [<=4096, 1152] / [<=1024, 4608] F32
    pub const NORM: u64 = 0x02C0_0000; // 18 MiB [<=4096, 1152] / [<=1024, 4608] F32
    pub const ATTN_OUT: u64 = 0x03E0_0000; // 18 MiB [<=4096, 1152] / [<=256, 2048] F32
    pub const BIG: u64 = 0x0500_0000; // 67.25 MiB [<=4096, 4304] or [<=1024, 17216] F32
}

/// Ring-0 MiniCPM-o 5.5 Audio Encoder (`apm` Whisper-medium + `audio_projection_layer`)
/// BF16 GDDR7 weight layout (~598.18 MiB) and aliased 160 MiB scratch arena offsets.
pub mod mc_aud {
    pub const N_MELS: usize = 80;
    pub const CONV1_K: usize = N_MELS * 3; // 240
    pub const CONV1_K_PAD: usize = 256; // multiple of 32 for k_mc_vit_tc_gemm
    pub const HIDDEN: usize = 1024;
    pub const HEADS: usize = 16;
    pub const HEAD_DIM: usize = 64;
    pub const INTER: usize = 4096;
    pub const DEPTH: usize = 24;
    pub const CONV2_K: usize = HIDDEN * 3; // 3072 (multiple of 64)
    pub const MAX_MEL: u32 = 3000; // 30 s @ 100 fps
    pub const MAX_CNN: u32 = 1500; // 30 s @ 50 fps
    pub const POOL_STEP: u32 = 5;
    pub const MAX_OUT: u32 = MAX_CNN / POOL_STEP; // 300 (30 s @ 10 Hz)
    pub const CHUNK_FRAMES: u32 = 50; // 1.0 s block-causal chunk mask
    pub const OUT_HIDDEN: usize = 2048;

    const fn a256(x: u64) -> u64 {
        (x + 255) & !255
    }

    // --- Weight Buffer Offsets (all BF16, 256-byte aligned) ---
    pub const W_CONV1_W: u64 = 0; // [1024, 256] BF16 (240 valid + 16 zero pad)
    pub const W_CONV1_B: u64 = a256(W_CONV1_W + (HIDDEN * CONV1_K_PAD * 2) as u64);
    pub const W_CONV2_W: u64 = a256(W_CONV1_B + (HIDDEN * 2) as u64); // [1024, 3072] BF16
    pub const W_CONV2_B: u64 = a256(W_CONV2_W + (HIDDEN * CONV2_K * 2) as u64);
    pub const W_POS_EMBED: u64 = a256(W_CONV2_B + (HIDDEN * 2) as u64); // [1500, 1024] BF16
    pub const W_BLOCKS_BASE: u64 = a256(W_POS_EMBED + ((MAX_CNN as usize) * HIDDEN * 2) as u64);

    // Per-block layout (24 Whisper-medium encoder layers; k_proj.bias zero-filled in fused QKV bias)
    pub const BLK_NORM1_W: u64 = 0;
    pub const BLK_NORM1_B: u64 = a256(BLK_NORM1_W + (HIDDEN * 2) as u64);
    pub const BLK_QKV_W: u64 = a256(BLK_NORM1_B + (HIDDEN * 2) as u64); // [3072, 1024]
    pub const BLK_QKV_B: u64 = a256(BLK_QKV_W + (HIDDEN * 3 * HIDDEN * 2) as u64); // [3072]
    pub const BLK_PROJ_W: u64 = a256(BLK_QKV_B + (HIDDEN * 3 * 2) as u64); // [1024, 1024]
    pub const BLK_PROJ_B: u64 = a256(BLK_PROJ_W + (HIDDEN * HIDDEN * 2) as u64);
    pub const BLK_NORM2_W: u64 = a256(BLK_PROJ_B + (HIDDEN * 2) as u64);
    pub const BLK_NORM2_B: u64 = a256(BLK_NORM2_W + (HIDDEN * 2) as u64);
    pub const BLK_FC1_W: u64 = a256(BLK_NORM2_B + (HIDDEN * 2) as u64); // [4096, 1024]
    pub const BLK_FC1_B: u64 = a256(BLK_FC1_W + (INTER * HIDDEN * 2) as u64);
    pub const BLK_FC2_W: u64 = a256(BLK_FC1_B + (INTER * 2) as u64); // [1024, 4096]
    pub const BLK_FC2_B: u64 = a256(BLK_FC2_W + (HIDDEN * INTER * 2) as u64);
    pub const BLK_STRIDE: u64 = a256(BLK_FC2_B + (HIDDEN * 2) as u64);

    // apm.layer_norm + audio_projection_layer (linear1 -> ReLU -> linear2)
    pub const W_FINAL_LN_W: u64 = W_BLOCKS_BASE + (DEPTH as u64) * BLK_STRIDE;
    pub const W_FINAL_LN_B: u64 = a256(W_FINAL_LN_W + (HIDDEN * 2) as u64);
    pub const W_PROJ1_W: u64 = a256(W_FINAL_LN_B + (HIDDEN * 2) as u64); // [2048, 1024]
    pub const W_PROJ1_B: u64 = a256(W_PROJ1_W + (OUT_HIDDEN * HIDDEN * 2) as u64);
    pub const W_PROJ2_W: u64 = a256(W_PROJ1_B + (OUT_HIDDEN * 2) as u64); // [2048, 2048]
    pub const W_PROJ2_B: u64 = a256(W_PROJ2_W + (OUT_HIDDEN * OUT_HIDDEN * 2) as u64);
    pub const WEIGHTS_TOTAL_BYTES: u64 = a256(W_PROJ2_B + (OUT_HIDDEN * 2) as u64);

    // --- Aliased Scratch Arena Offsets (reuses 160 MiB vis_scratch_va, 0 MiB extra VRAM) ---
    pub const SCALARS: u64 = 0x0000_0000; // u32[4]: t_mel, t_cnn, t_out, 0
    pub const SCALAR_TMEL: u64 = SCALARS;
    pub const SCALAR_TCNN: u64 = SCALARS + 4;
    pub const SCALAR_TOUT: u64 = SCALARS + 8;
    pub const MEL_BF16: u64 = 0x0000_1000; // 480 KiB [<=3000, 80] BF16
    pub const OUT_BF16: u64 = 0x0010_0000; // 1.2 MiB [<=300, 2048] BF16
    pub const MEL_F32: u64 = 0x0030_0000; // 960 KiB [<=3000, 80] F32
    pub const IM2COL1: u64 = 0x0050_0000; // 3.07 MiB [<=3000, 256] F32
    pub const CONV1_OUT: u64 = 0x0090_0000; // 12.29 MiB [<=3000, 1024] F32
    pub const IM2COL2: u64 = 0x0190_0000; // 18.43 MiB [<=1500, 3072] F32
    pub const X: u64 = 0x02D0_0000; // 6.14 MiB [<=1500, 1024] F32
    pub const NORM: u64 = 0x0350_0000; // 6.14 MiB [<=1500, 1024] F32
    pub const ATTN_OUT: u64 = 0x03D0_0000; // 6.14 MiB [<=1500, 1024] F32
    pub const BIG: u64 = 0x0450_0000; // 24.58 MiB [<=1500, 4096] F32 (ends @ 93 MiB <= 160 MiB)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PRmsNormI8 {
    pub out_f32: u64,
    pub out_i8: u64,
    pub out_sc: u64,
    pub x: u64,
    pub delta: u64,
    pub w_bf16: u64,
    pub n: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnNormQuant {
    pub dst_i8: u64,
    pub dst_sc: u64,
    pub src: u64,
    pub z: u64,
    pub norm_w: u64,
    pub dst_f32: u64,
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
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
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
pub struct PQsaGqaSplitK {
    pub partial: u64,
    pub q: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub pos_ptr: u64,
    pub max_seq: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaGqaReduce {
    pub dst_i8: u64,
    pub dst_sc: u64,
    pub partial: u64,
    pub gate: u64,
    pub pos_ptr: u64,
    pub dst_f32: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeRouter {
    pub top_ids: u64,
    pub top_w: u64,
    pub logits: u64,
    pub mid: u64,
    pub mid_i8: u64,
    pub mid_sc: u64,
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
pub struct PMoeDownSharedRes {
    pub residual: u64,
    pub w_down: u64,
    pub sh_i8: u64,
    pub sh_sc: u64,
    pub scalar: u64,
    pub down_base: u64,
    pub act: u64,
    pub top_ids: u64,
    pub top_w: u64,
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
    pub w_router: u64,
    pub logits: u64,
    pub hidden: u32,
    pub inter: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQuantI8ToQ2 {
    pub wq: u64,
    pub sc: u64,
    pub w: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLmHeadScreen1Q2 {
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub q2_bad: u64,
    pub x_final: u64,
    pub wq: u64,
    pub sc: u64,
    pub config: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PLmHeadRescoreI8 {
    pub result: u64,
    pub cand_vals: u64,
    pub cand_ids: u64,
    pub q2_bad: u64,
    pub w: u64,
    pub x_i8: u64,
    pub x_sc: u64,
    pub config: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PEmbedLookup {
    pub out_f32: u64,
    pub table_bf16: u64,
    pub tok_ptr: u64,
    pub embed: u64,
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
pub struct PSampleTiles {
    pub tiles: u64,
    pub logits: u64,
    pub config: u64,
    pub vocab: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSampleFinish {
    pub result: u64,
    pub tiles: u64,
    pub logits: u64,
    pub config: u64,
    pub vocab: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PBf16ToF32 {
    pub out: u64,
    pub src: u64,
    pub n: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcVitBf16ToF32 {
    pub out: u64,
    pub in_bf16: u64,
    pub n_rows_ptr: u64,
    pub dim: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcVitPosAdd {
    pub x: u64,
    pub pos_embed: u64,
    pub scalars_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcVitLayerNorm {
    pub out: u64,
    pub x: u64,
    pub w: u64,
    pub b: u64,
    pub n_rows_ptr: u64,
    pub dim: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcVitTcGemm {
    pub out: u64,
    pub w: u64,
    pub bias: u64,
    pub x: u64,
    pub batch_ptr: u64,
    pub m: u32,
    pub k: u32,
    pub act_mode: u32,
    pub add_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcVitFlashAttn {
    pub out: u64,
    pub qkv: u64,
    pub n_patches_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcVitGather2x2 {
    pub dst: u64,
    pub src: u64,
    pub gh_ptr: u64,
    pub gw_ptr: u64,
    pub dim: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcVitWin4Attn {
    pub out: u64,
    pub qkv: u64,
    pub n_win_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcVitMean4 {
    pub out_mean: u64,
    pub in_win: u64,
    pub n_win_ptr: u64,
    pub dim: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcVitF32ToBf16 {
    pub out_bf16: u64,
    pub in_f32: u64,
    pub n_rows_ptr: u64,
    pub dim: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfRmsNormQuant {
    pub out_f32: u64,
    pub out_i8: u64,
    pub out_sc: u64,
    pub out_fp4: u64,
    pub x: u64,
    pub w_bf16: u64,
    pub batch_ptr: u64,
    pub h: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcTcI8Gemm {
    pub out: u64,
    pub w: u64,
    pub x: u64,
    pub x_sc: u64,
    pub batch_ptr: u64,
    pub m: u32,
    pub k: u32,
    pub sc_block: u32,
    pub add_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfGdnConvNorm {
    pub qkv: u64,
    pub conv_w: u64,
    pub conv_state: u64,
    pub batch_ptr: u64,
    pub gdn_qkv: u32,
    pub k_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfGdnDeltaSilu {
    pub out_f32: u64,
    pub qkv: u64,
    pub a_in: u64,
    pub b_in: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub state_s: u64,
    pub batch_ptr: u64,
    pub k_heads: u32,
    pub v_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfGdnNormGateQuant {
    pub out_i8: u64,
    pub out_sc: u64,
    pub o_f32: u64,
    pub z: u64,
    pub norm_w: u64,
    pub batch_ptr: u64,
    pub v_heads: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfQsaRopeCache {
    pub q_out: u64,
    pub gate_out: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub q_gate: u64,
    pub k_raw: u64,
    pub v_raw: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub mrope_pos: u64,
    pub scalars_ptr: u64,
    pub max_seq: u32,
    pub q_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfQsaGqa {
    pub out_i8: u64,
    pub out_sc: u64,
    pub q: u64,
    pub gate: u64,
    pub k_cache: u64,
    pub v_cache: u64,
    pub scalars_ptr: u64,
    pub max_seq: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfMoeRouter {
    pub top_ids: u64,
    pub top_w: u64,
    pub logits: u64,
    pub batch_ptr: u64,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfMoeGroupCsr {
    pub exp_offsets: u64,
    pub active_ids: u64,
    pub active_cnt: u64,
    pub exp_pairs: u64,
    pub top_ids: u64,
    pub batch_ptr: u64,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfMoeGateUp {
    pub act_out_fp4: u64,
    pub gate_base: u64,
    pub up_base: u64,
    pub x_fp4: u64,
    pub tile_offsets: u64,
    pub tile_meta: u64,
    pub tile_cnt_ptr: u64,
    pub exp_pairs: u64,
    pub h: u32,
    pub moe_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfMoeDownAcc {
    pub moe_acc: u64,
    pub down_base: u64,
    pub act_in_fp4: u64,
    pub top_weights: u64,
    pub tile_offsets: u64,
    pub tile_meta: u64,
    pub tile_cnt_ptr: u64,
    pub exp_pairs: u64,
    pub h: u32,
    pub moe_inter: u32,
    pub num_experts: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfSwigluQuant {
    pub out_i8: u64,
    pub out_sc: u64,
    pub gate: u64,
    pub up: u64,
    pub batch_ptr: u64,
    pub inter: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfMoeAddRes {
    pub res: u64,
    pub moe_acc: u64,
    pub sh_out: u64,
    pub sh_scalar: u64,
    pub batch_ptr: u64,
    pub h: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcPfCopyLast {
    pub dst_res: u64,
    pub pf_res: u64,
    pub batch_ptr: u64,
    pub h: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcApmIm2Col1d {
    pub out: u64,
    pub src: u64,
    pub t_in_ptr: u64,
    pub t_out_ptr: u64,
    pub in_ch: u32,
    pub out_dim: u32,
    pub stride_t: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcApmPosAdd {
    pub x: u64,
    pub pos_embed: u64,
    pub t_cnn_ptr: u64,
    pub dim: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcApmFlashAttn {
    pub out: u64,
    pub qkv: u64,
    pub t_cnn_ptr: u64,
    pub chunk_size: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMcApmAvgPool5Bf16 {
    pub out_bf16: u64,
    pub in_f32: u64,
    pub t_out_ptr: u64,
    pub dim: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQuantI8ToNvfp4 {
    pub dst: u64,
    pub src: u64,
    pub m: u32,
    pub k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PGdnInProjNvfp4 {
    pub out_qkv: u64,
    pub out_z: u64,
    pub out_a: u64,
    pub out_b: u64,
    pub w_qkv: u64,
    pub w_z: u64,
    pub w_a: u64,
    pub w_b: u64,
    pub x_f32: u64,
    pub hidden: u32,
    pub qkv: u32,
    pub vdim: u32,
    pub vheads: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PQsaQkvNvfp4 {
    pub out_q: u64,
    pub out_k: u64,
    pub out_v: u64,
    pub w_q: u64,
    pub w_k: u64,
    pub w_v: u64,
    pub x_f32: u64,
    pub hidden: u32,
    pub q_rows: u32,
    pub kv_rows: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PNvfp4Matvec {
    pub out: u64,
    pub w: u64,
    pub x_f32: u64,
    pub m: u32,
    pub k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PSharedGateUpNvfp4 {
    pub out_mid: u64,
    pub out_scalar: u64,
    pub w_gate: u64,
    pub w_up: u64,
    pub w_scalar: u64,
    pub x: u64,
    pub w_router: u64,
    pub logits: u64,
    pub hidden: u32,
    pub inter: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PMoeDownSharedResNvfp4 {
    pub residual: u64,
    pub w_down: u64,
    pub sh_mid: u64,
    pub scalar: u64,
    pub down_base: u64,
    pub act: u64,
    pub top_ids: u64,
    pub top_w: u64,
}

const _: () = {
    assert!(size_of::<PGdnInProj>() <= 128);
    assert!(size_of::<PGdnNormQuant>() <= 128);
    assert!(size_of::<PQsaRope>() <= 128);
    assert!(size_of::<PQsaGqaSplitK>() <= 128);
    assert!(size_of::<PQsaGqaReduce>() <= 128);
    assert!(size_of::<PMoeDownSharedRes>() <= 128);
    assert!(size_of::<PSharedGateUp>() <= 128);
    assert!(size_of::<PQuantI8ToNvfp4>() <= 128);
    assert!(size_of::<PGdnInProjNvfp4>() <= 128);
    assert!(size_of::<PQsaQkvNvfp4>() <= 128);
    assert!(size_of::<PNvfp4Matvec>() <= 128);
    assert!(size_of::<PSharedGateUpNvfp4>() <= 128);
    assert!(size_of::<PMoeDownSharedResNvfp4>() <= 128);
    assert!(dense_nvfp4_total_bytes() == 793_026_560);
    assert!(size_of::<PQuantI8ToQ2>() <= 128);
    assert!(size_of::<PLmHeadScreen1Q2>() <= 128);
    assert!(size_of::<PLmHeadRescoreI8>() <= 128);
    assert!(size_of::<PMcVitTcGemm>() <= 128);
    assert!(size_of::<PMcPfRmsNormQuant>() <= 128);
    assert!(size_of::<PMcTcI8Gemm>() <= 128);
    assert!(size_of::<PMcPfGdnConvNorm>() <= 128);
    assert!(size_of::<PMcPfGdnDeltaSilu>() <= 128);
    assert!(size_of::<PMcPfGdnNormGateQuant>() <= 128);
    assert!(size_of::<PMcPfQsaRopeCache>() <= 128);
    assert!(size_of::<PMcPfQsaGqa>() <= 128);
    assert!(size_of::<PMcPfMoeRouter>() <= 128);
    assert!(size_of::<PMcPfMoeGroupCsr>() <= 128);
    assert!(size_of::<PMcPfMoeGateUp>() <= 128);
    assert!(size_of::<PMcPfMoeDownAcc>() <= 128);
    assert!(size_of::<PMcPfSwigluQuant>() <= 128);
    assert!(size_of::<PMcPfMoeAddRes>() <= 128);
    assert!(size_of::<PMcPfCopyLast>() <= 128);
    assert!(size_of::<PMcApmIm2Col1d>() <= 128);
    assert!(size_of::<PMcApmPosAdd>() <= 128);
    assert!(size_of::<PMcApmFlashAttn>() <= 128);
    assert!(size_of::<PMcApmAvgPool5Bf16>() <= 128);
    assert!(mc_vis::BIG + (mc_vis::MAX_PATCHES as u64) * (mc_vis::INTER as u64) * 4 <= mc_vis::SCRATCH_BYTES);
    assert!(mc_vis::BIG + (mc_vis::MAX_MERGED1 as u64) * (mc_vis::WIN_INTER as u64) * 4 <= mc_vis::SCRATCH_BYTES);
    assert!(mc_aud::BIG + (mc_aud::MAX_CNN as u64) * (mc_aud::INTER as u64) * 4 <= mc_vis::SCRATCH_BYTES);
};
