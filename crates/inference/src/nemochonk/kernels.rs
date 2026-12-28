//! NemoChonk `sm_120a` kernel indices, scratch arena, Pixtral ViT layout, and parameter ABIs.

pub use crate::bundle::KernelMeta;
use super::format::*;

pub const KERNEL_MAGIC: [u8; 8] = *b"CHNCKERN";
pub const KERNEL_VERSION: u32 = 43;
pub const NUM_KERNELS: usize = 138;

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

