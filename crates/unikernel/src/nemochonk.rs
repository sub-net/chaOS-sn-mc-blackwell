//! Bare-metal Ring-0 Mistral 5 NemoChonk-Nano-95B (`CHNC4MX4` v2) inference engine
//! on `BlackwellRuntime` (`sm_120a`, native MXFP4 `OMMA.SF.16864` Tensor Core MoE,
//! native bit-exact MXFP8 `QMMA.SF.16832` Tensor Core linear layers, GDP rank-3
//! Householder linear attention, contiguous-IK batched sparse DSA + shared-KV Split-K MQA,
//! 3-stream wide residual, per-row INT8 LM head, 8-slot continuous batching).

use core::mem::size_of;

use chaos::dma::DmaAllocator;
use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::{BlackwellRuntime, GraphSlice};
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::nemochonk::{
    DASH_FLAG_DFLY2_DSA, DASH_FLAG_GDP_READER, DASH_GDP_OUT_DIM, DENSE_INTER, DF_BLOCK_SIZE,
    DF_CONV_PROJ_DIM, DF_INTER, DF_KV_DIM, DF_NUM_DRAFTS, DF_NUM_LAYERS, DF_NUM_TAPS, DF_Q_DIM,
    DF_Q_HEADS, DF_QKV_DIM, DF_RING_LAYER_OFFS, DF_RING_SLOT_BYTES, DF_RMS_NORM_EPS, DF_SEL_RANK,
    DF_TARGET_LAYERS, DRIFTGUARD_MASK_BYTES, DSA_IDX_KW_DIM, DSA_IK_ROW_BYTES, DSA_IK_SC_BYTES,
    DSA_KV_ROW_BYTES,
    DSA_QKV_DIM, DSA_TOKEN_ALL_LAYERS_BYTES, DSA_TOPK, EXPERT_INTER, EXPERT_LATENT, FFN_DENSE,
    FFN_MOE, GDP_BETA_DECAY_DIM, GDP_LAYER_STATE_BYTES, GDP_PREFIX_TOTAL_BYTES, GDP_QKVGBD_DIM,
    GDP_QKV_GATE_DIM, GDP_STATE_S_OFF, GDP_TOTAL_STATE_BYTES, HIDDEN_SIZE, KERNEL_VERSION,
    KernelMeta, LM_HEAD_GRID, MIXER_DSA, MIXER_GDP, MOE_ROUTER_DOWN_DIM, MTP_WIN_SLOT_BYTES,
    NC_MAX_ACTIVE_SLOTS, NC_MAX_BATCH, NC_MAX_VERIFY_BATCH, NUM_BLOCKS, NUM_DSA_LAYERS,
    NUM_EXPERTS, NUM_GDP_LAYERS, NUM_KERNELS, NcDriftGuardCfg, NcKernelId, NemoChonkDashHeader,
    NemoChonkDfHeader, NemoChonkHeader, PNcAddResidualNorm, PNcBf16Linear, PNcBf16TailStrided,
    PNcBf16ToF32, PNcBootAceGsp, PNcBootDampMask, PNcDashDfly2Attn, PNcDashDmtpInit,
    PNcDashGdpRead, PNcDashSlimLmHead, PNcDfCheckAccept, PNcDfConv4PostAddNorm, PNcDfConv4Pre,
    PNcDfInitBlock, PNcDfLmHeadTop32I8, PNcDfQkNormRopeKv, PNcDfRmsNorm, PNcDfSelectWalk,
    PNcDfSwiglu, PNcDfTapCopy, PNcDfWindowGqa, PNcDsaIndexScoreBatch, PNcDsaIndexTopkFused,
    PNcDsaMqaGroupPf, PNcDsaMqaReduce, PNcDsaMqaSplitk, PNcDsaStoreFp8, PNcDsaTopk2048Batch,
    PNcEmbedLookup, PNcGdpCommitFactors, PNcGdpConvSiluPar, PNcGdpGatedNorm, PNcGdpHistCommit,
    PNcGdpRecur, PNcGdpRecurSnap, PNcGdpRollback, PNcGdpStatePack, PNcGdpWyPrep, PNcGdpWyRecur,
    PNcGdpWyRecurTap, PNcInitWide, PNcLayerNorm, PNcLmHeadSample1I8, PNcLmHeadSample2,
    PNcLmHeadScreen2I8, PNcLmHeadScreen2Top64,
    PNcMbDsaIndexScore, PNcMbDsaMqaSplitk, PNcMbDsaStoreFp8, PNcMbDsaTopk2048,
    PNcMbGdpCommitFactors, PNcMbGdpRecur, PNcMbGdpRecurSnap, PNcMbMtpCtrl, PNcMoeGroupTiles,
    PNcMoeMixNormBatch, PNcMoeMxcodeDown, PNcMoeMxcodeUp, PNcMoeMxfp4Decode, PNcMoeMxfp4DownMulti,
    PNcMoeMxfp4DownTc, PNcMoeMxfp4UpMulti, PNcMoeMxfp4UpTc, PNcMoeRcoDown, PNcMoeRcoUp,
    PNcMoeRouter, PNcMtpCheckAccept, PNcMtpCombine, PNcMtpDsaMqaWin, PNcMtpDsaStoreWin,
    PNcMtpStepCtrl, PNcMxfp4Gemm, PNcMxfp4Matvec, PNcMxfp8Gemm, PNcMxfp8Matvec, PNcPenUpdate,
    PNcQuantBf16ToMxfp8, PNcQuantI8ToQ2, PNcQuantMxfp4, PNcQuantMxfp8, PNcQuantMxfp8ToNvfp4,
    PNcQuantXToQ2, PNcRmsNormDual, PNcTreeCommitAux, PNcVisActOrCast, PNcVisMha, PNcVisPatchMerge,
    PNcVisRmsNorm, PNcVisRope2d,
    PNcVisSwiglu, PNcWideReadNorm, PNcWideReadNormDual, PNcWideWrite, PNcWideWriteReadNorm,
    TEACHER_DF_TAPS_SNAP_OFF, VOCAB_SIZE, mxcode_cfg, nc_vis, parse_kernel_bundle, scratch,
};
use inference::ipc::{
    MAX_BATCH_SLOTS, SamplingParams, TEACHER_DF_TAPS_ROW_F32_BYTES, TEACHER_DSA_LAYERS,
    TEACHER_FLAG_DF_TAPS, TEACHER_FLAG_DSA_KV, TEACHER_FLAG_GDP_S, TEACHER_FLAG_MTP,
    TEACHER_FLAG_TOP64, TEACHER_FLAGS_ALL, TEACHER_GDP_ANCHOR_BYTES, TEACHER_GDP_LAYERS,
    TEACHER_MAX_ANCHORS, TEACHER_MAX_SEQ, TEACHER_MIN_SEQ, TEACHER_NUM_SLOTS,
    TEACHER_SECTION_CLEANUP, TEACHER_SECTION_DF_TAPS, TEACHER_SECTION_DSA_KV,
    TEACHER_SECTION_GDP_S, TEACHER_TOP64_IDS_ANCHOR_BYTES, TEACHER_TOP64_LOGITS_ANCHOR_BYTES,
    f32_to_bf16_rne,
};

const DEFAULT_NC_MAX_SEQ: u32 = 262_144;
const MAX_NC_MAX_SEQ: u32 = 1_048_576;
const MAX_NC_PREFIX_SLOTS: usize = 16;
const NC_MTP_SLOTS: usize = NC_MAX_ACTIVE_SLOTS; // 8 (Windowed-MTP: 1.04 MiB/slot -> +4.22 MiB total!)
const NC_DF_SLOTS: usize = 4; // Embedded DFlash-2 rings stay at 4 slots (0 extra VRAM)
const MQA_SPLITS_DECODE: u32 = 32;
const MQA_SPLITS_VERIFY: u32 = 16;
const MQA_SPLITS_MB: u32 = 8;
const MQA_SPLITS_PREFILL: u32 = 2;
const MTP_H_BYTES: u64 = (HIDDEN_SIZE as u64) * 4;
const MTP_H_SLOT_STRIDE: u64 = 16 * 1024;
const RELU2_FLAG: u32 = 0x8000_0000;

#[inline]
const fn sm_aligned_matvec_grid(n_out: u32) -> u32 {
    // RTX PRO 6000 has 188 SMs (`LM_HEAD_GRID = 752 = 4 * 188`).
    // Snap persistent matvec grids to exact multiples of 188 to eliminate straggler waves
    // (e.g. n_out=3072 -> 384 CTAs would otherwise waste a 3rd wave on 8 stragglers!).
    let raw = n_out.div_ceil(8);
    if raw <= 188 {
        raw
    } else if raw <= 240 {
        188
    } else if raw <= 564 {
        376
    } else if raw <= 640 {
        564
    } else {
        LM_HEAD_GRID
    }
}

#[inline]
const fn nvfp4_matrix_bytes(n_out: usize, k_in: usize) -> u64 {
    let raw = (n_out as u64) * (((k_in / 2) as u64) + ((k_in / 16) as u64));
    (raw + 255) & !255
}

#[repr(C, align(8))]
struct NcHeaderBuf([u8; NemoChonkHeader::SIZE]);
static mut NC_HEADER_BUF: NcHeaderBuf = NcHeaderBuf([0u8; NemoChonkHeader::SIZE]);

#[inline]
fn param_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((v as *const T) as *const u8, size_of::<T>()) }
}

#[derive(Clone, Copy, Default)]
struct NcPrefixSlot {
    gdp_state_va: u64,
    dsa_va: u64,
    mtp_dsa_va: u64,
    mtp_h_va: u64,
    df_ring_va: u64,
    saved_pos: u32,
    has_mtp_kv: bool,
    has_df_ring: bool,
    valid: bool,
}

#[derive(Clone, Copy)]
struct NcActiveSlot {
    pos: u32,
    inv_temp: f32,
    rng_seed: u64,
    mtp_synced: bool,
    df_synced: bool,
    sampling: SamplingParams,
}

impl Default for NcActiveSlot {
    fn default() -> Self {
        Self {
            pos: 0,
            inv_temp: 0.0,
            rng_seed: 1,
            mtp_synced: false,
            df_synced: false,
            sampling: SamplingParams::default(),
        }
    }
}

impl NcActiveSlot {
    #[inline]
    fn encode_samp_cfg(&self, pen_counts_va: u64, sid: usize) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0..4].copy_from_slice(&self.sampling.top_p.to_le_bytes());
        b[4..8].copy_from_slice(&self.sampling.min_p.to_le_bytes());
        b[8..12].copy_from_slice(&self.sampling.top_k.to_le_bytes());
        b[12..16].copy_from_slice(&self.sampling.presence_penalty.to_le_bytes());
        b[16..20].copy_from_slice(&self.sampling.frequency_penalty.to_le_bytes());
        let pen_va = if pen_counts_va != 0 && self.sampling.has_penalty() {
            pen_counts_va + (sid as u64) * (VOCAB_SIZE as u64)
        } else {
            0u64
        };
        b[24..32].copy_from_slice(&pen_va.to_le_bytes());
        b
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LinearMode {
    Decode1,
    Multi4,
    Gemm,
}

#[derive(Clone, Copy)]
enum PostWriteRead {
    /// Standalone `WideWrite` (no fused next read; used by single-block boot profiler).
    None,
    /// Fused `WideWrite` + next block's mixer (or dual mixer+shortcut) `WideReadNorm`.
    NextBlock(usize),
    /// Fused `WideWrite` + final model readout (`save_raw` writes `H_RAW_BUF` for MTP).
    FinalReadout { save_raw: bool },
}

pub struct NemoChonkEngine {
    pub rt: BlackwellRuntime,
    kernels_meta: [KernelMeta; NUM_KERNELS],
    kernel_vas: [u64; NUM_KERNELS],
    header: Option<&'static NemoChonkHeader>,
    max_seq_len: u32,
    pf_max_batch: usize,
    weights_va: u64,
    weights_bytes: u64,
    scratch_va: u64,
    // Active continuous-batching slots (contiguous `num_active_slots` arrays)
    gdp_slots_va: u64,
    dsa_slots_va: u64,
    dsa_slot_bytes: u64,
    dsa_layer_kv_bytes: u64,
    dsa_layer_ik_bytes: u64,
    dsa_layer_ik_sc_bytes: u64,
    dsa_layer_stride: u64,
    num_active_slots: usize,
    active_slots: [NcActiveSlot; NC_MAX_ACTIVE_SLOTS],
    pen_counts_va: u64,
    driftguard_mask_va: u64,
    prefix_slots: [NcPrefixSlot; MAX_NC_PREFIX_SLOTS],
    num_prefix_slots: usize,
    // Native 1-layer MoE MTP speculative decoding state (slot 0)
    mtp_enabled: bool,
    mtp_dsa_va: u64,
    gdp_snap_va: u64,
    prefix_mtp_h_va: u64,
    // Embedded 5-layer DFlash-2 speculative drafter state (slots 0..NC_MTP_SLOTS)
    df_enabled: bool,
    df_taps_va: u64,
    df_rings_va: u64,
    // Embedded DASH + DMTP + DFly2 + SlimSpec zero-KV-cache hybrid drafter (`FLAG_HAS_DASH`)
    dash_enabled: bool,
    dash_dmtp_enabled: bool,
    // Pixtral 30-layer 1540px Ring-0 ViT state (allocated only when want_vision == true)
    vis_weights_va: u64,
    vis_scratch_va: u64,
    // Boot-quantized NVFP4 (block-16 UE4M3) shadows: 32 GDP Q/K/V/Gate + wo (~1,104 MiB) +
    // 28 MoE shared FFN w1/w2 (~396 MiB) + 5 MTP projections (~40 MiB) + MXFP8 MoE up_proj (68 MiB)
    // + Basalt 2-bit LM head proxy (240 MiB, replacing 408 MiB MXFP4 head -> +128 MiB net free VRAM!).
    boot_mxfp8_va: u64,
    block_wq_nvfp4: [u64; NUM_BLOCKS],
    block_wo_nvfp4: [u64; NUM_BLOCKS],
    block_ffn_w1_nvfp4: [u64; NUM_BLOCKS],
    block_ffn_w2_nvfp4: [u64; NUM_BLOCKS],
    block_down_nvfp4: [u64; NUM_BLOCKS],
    block_up_nvfp4: [u64; NUM_BLOCKS],
    mtp_linear_nvfp4: u64,
    mtp_wqkv_nvfp4: u64,
    mtp_wo_nvfp4: u64,
    mtp_w1_nvfp4: u64,
    mtp_w2_nvfp4: u64,
    mtp_down_nvfp4: u64,
    mtp_up_nvfp4: u64,
    lm_head_q2_va: u64,
    lm_head_q2_scales_va: u64,
    lm_head_q2_perm_va: u64,
    block_ace_gsp: [u64; NUM_BLOCKS],
    embed_va: u64,
    embed_total_bytes: u64,
    embed_uploaded: bool,
    // Pre-recorded GDDR7 hardware-chained QMD slices
    decode_body: GraphSlice,
    prefill_body: GraphSlice,
    verify4_body: GraphSlice,
    verify8_body: GraphSlice,
    verify_body: GraphSlice,
    mb_verify_body: GraphSlice,
    mb_verify16_body: GraphSlice,
    mb_decode_body: GraphSlice,
    mb_decode_gemm_body: GraphSlice,
    mb_gemm_preferred: bool,
    gdp_pack_fp8_slice: GraphSlice,
    gdp_unpack_fp8_slice: GraphSlice,
    gdp_commit_slice: GraphSlice,
    mtp_draft_body: GraphSlice,
    mb_mtp_draft_body: GraphSlice,
    mtp_sync_body: GraphSlice,
    mtp_sync_small: GraphSlice,
    mtp_prep0: GraphSlice,
    mtp_prep_cont: [GraphSlice; 6],
    mtp_prep_fin: [GraphSlice; 4],
    mtp_post_check: [GraphSlice; 4],
    mtp_post_commit: GraphSlice,
    pld_embed_stage4: GraphSlice,
    pld_embed_stage8: GraphSlice,
    tree_ctrl: [GraphSlice; 3],
    tree_head_prep: [GraphSlice; 2],
    mb_mtp_prep: [[GraphSlice; 2]; 3],
    mb_mtp_prep2: [GraphSlice; 3],
    mb_mtp_save: [GraphSlice; 2],
    mb_mtp_head_prep: [GraphSlice; 3],
    mb_mtp_head_prep2: [GraphSlice; 3],
    mb_mtp_head_save: [GraphSlice; 3],
    mb_mtp_accept_check: GraphSlice,
    mb_gdp_commit: GraphSlice,
    mb_mtp_sync_prep: [GraphSlice; NC_MTP_SLOTS],
    mb_mtp_sync_done: GraphSlice,
    df_commit_pf_slice: GraphSlice,
    df_commit_ver_slice: GraphSlice,
    df_draft_slice: GraphSlice,
    dash_draft_slice: GraphSlice,
    df_post_slice: GraphSlice,
    vis_encode_body: GraphSlice,
    lm_head_q2_repack: GraphSlice,
    lm_head_sample: GraphSlice,
    lm_head_sample_mtp: GraphSlice,
    lm_head_sample_mb: GraphSlice,
    lm_head_sample_mb_mtp: GraphSlice,
    lm_head_sample_ver4: GraphSlice,
    lm_head_sample_ver8: GraphSlice,
    lm_head_sample_mb_ver8: GraphSlice,
    lm_head_sample_mb_ver16: GraphSlice,
    lm_head_sample_ver: GraphSlice,
    lm_head_teacher_top64: GraphSlice,
    pen_update_slice: GraphSlice,
    teacher_dump_seq_len: u32,
    teacher_dump_anchors: u32,
    teacher_dump_flags: u32,
    graph_ready: bool,
    pdl_active: bool,
    pdl_prev_slot: Option<usize>,
    pdl_next_latch: u32,
    recorded_qmds: usize,
    gpu_fault_count: u64,
}

impl NemoChonkEngine {
    #[inline]
    pub fn embed_bytes(&self) -> usize {
        self.header.map_or(HIDDEN_SIZE * 2, |h| h.embed_bytes())
    }

    #[inline]
    pub fn pair_bytes(&self) -> usize {
        self.embed_bytes()
    }

    #[inline]
    pub fn vis_out_hidden(&self) -> usize {
        nc_vis::OUT_HIDDEN
    }

    #[inline]
    fn dsa_layer_bases_slot0(&self, layer_idx: u32) -> (u64, u64, u64) {
        let base = self.dsa_slots_va + (layer_idx as u64) * self.dsa_layer_stride;
        let kv = base;
        let ik = kv + self.dsa_layer_kv_bytes;
        let ik_sc = ik + self.dsa_layer_ik_bytes;
        (kv, ik, ik_sc)
    }

    #[inline]
    fn active_gdp_va(&self, slot_id: usize) -> u64 {
        self.gdp_slots_va + (slot_id as u64) * GDP_TOTAL_STATE_BYTES
    }

    #[inline]
    fn active_dsa_va(&self, slot_id: usize) -> u64 {
        self.dsa_slots_va + (slot_id as u64) * self.dsa_slot_bytes
    }

    pub fn new(
        mut rt: BlackwellRuntime,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        kernel_bundle_bytes: &[u8],
    ) -> Result<Self, ExecError> {
        let bundle = parse_kernel_bundle(kernel_bundle_bytes).ok_or(ExecError::MissingStaticInfo)?;
        let code_alloc_sz = (((kernel_bundle_bytes.len() as u64) + 0xFFF) & !0xFFF) + 0x1000;
        let (_code_pa, code_va) = rt.alloc_vram_mapped_deferred(bar0, code_alloc_sz, 0x1000)?;
        let (_scr_pa, scratch_va) =
            rt.alloc_vram_mapped_deferred(bar0, scratch::ARENA_BYTES, 2 * 1024 * 1024)?;
        rt.flush_mmu(bar0)?;

        rt.upload_vram_dma(bar0, bar1, code_va, kernel_bundle_bytes)?;
        rt.memset_vram_dma(bar0, bar1, scratch_va, scratch::ARENA_BYTES, 0)?;

        let mut kernel_vas = [0u64; NUM_KERNELS];
        for (i, entry) in bundle.entries.iter().enumerate() {
            kernel_vas[i] = code_va + (entry.code_offset as u64);
        }

        kprintln!(
            "[nc]   loaded {} sm_120a v{} kernels ({} B) @ {:#018x}, scratch @ {:#018x}",
            NUM_KERNELS,
            KERNEL_VERSION,
            kernel_bundle_bytes.len(),
            code_va,
            scratch_va
        );

        let mut eng = Self {
            rt,
            kernels_meta: bundle.entries,
            kernel_vas,
            header: None,
            max_seq_len: DEFAULT_NC_MAX_SEQ,
            pf_max_batch: NC_MAX_BATCH,
            weights_va: 0,
            weights_bytes: 0,
            scratch_va,
            gdp_slots_va: 0,
            dsa_slots_va: 0,
            dsa_slot_bytes: 0,
            dsa_layer_kv_bytes: 0,
            dsa_layer_ik_bytes: 0,
            dsa_layer_ik_sc_bytes: 0,
            dsa_layer_stride: 0,
            num_active_slots: 1,
            active_slots: [NcActiveSlot::default(); NC_MAX_ACTIVE_SLOTS],
            pen_counts_va: 0,
            driftguard_mask_va: 0,
            prefix_slots: [NcPrefixSlot::default(); MAX_NC_PREFIX_SLOTS],
            num_prefix_slots: 0,
            mtp_enabled: false,
            mtp_dsa_va: 0,
            gdp_snap_va: 0,
            prefix_mtp_h_va: 0,
            df_enabled: false,
            df_taps_va: 0,
            df_rings_va: 0,
            dash_enabled: false,
            dash_dmtp_enabled: false,
            vis_weights_va: 0,
            vis_scratch_va: 0,
            boot_mxfp8_va: 0,
            block_wq_nvfp4: [0u64; NUM_BLOCKS],
            block_wo_nvfp4: [0u64; NUM_BLOCKS],
            block_ffn_w1_nvfp4: [0u64; NUM_BLOCKS],
            block_ffn_w2_nvfp4: [0u64; NUM_BLOCKS],
            block_down_nvfp4: [0u64; NUM_BLOCKS],
            block_up_nvfp4: [0u64; NUM_BLOCKS],
            mtp_linear_nvfp4: 0,
            mtp_wqkv_nvfp4: 0,
            mtp_wo_nvfp4: 0,
            mtp_w1_nvfp4: 0,
            mtp_w2_nvfp4: 0,
            mtp_down_nvfp4: 0,
            mtp_up_nvfp4: 0,
            lm_head_q2_va: 0,
            lm_head_q2_scales_va: 0,
            lm_head_q2_perm_va: 0,
            block_ace_gsp: [0; NUM_BLOCKS],
            embed_va: 0,
            embed_total_bytes: 0,
            embed_uploaded: false,
            decode_body: GraphSlice::default(),
            prefill_body: GraphSlice::default(),
            verify4_body: GraphSlice::default(),
            verify8_body: GraphSlice::default(),
            verify_body: GraphSlice::default(),
            mb_verify_body: GraphSlice::default(),
            mb_verify16_body: GraphSlice::default(),
            mb_decode_body: GraphSlice::default(),
            mb_decode_gemm_body: GraphSlice::default(),
            mb_gemm_preferred: false,
            gdp_pack_fp8_slice: GraphSlice::default(),
            gdp_unpack_fp8_slice: GraphSlice::default(),
            gdp_commit_slice: GraphSlice::default(),
            mtp_draft_body: GraphSlice::default(),
            mb_mtp_draft_body: GraphSlice::default(),
            mtp_sync_body: GraphSlice::default(),
            mtp_sync_small: GraphSlice::default(),
            mtp_prep0: GraphSlice::default(),
            mtp_prep_cont: [GraphSlice::default(); 6],
            mtp_prep_fin: [GraphSlice::default(); 4],
            mtp_post_check: [GraphSlice::default(); 4],
            mtp_post_commit: GraphSlice::default(),
            pld_embed_stage4: GraphSlice::default(),
            pld_embed_stage8: GraphSlice::default(),
            tree_ctrl: [GraphSlice::default(); 3],
            tree_head_prep: [GraphSlice::default(); 2],
            mb_mtp_prep: [[GraphSlice::default(); 2]; 3],
            mb_mtp_prep2: [GraphSlice::default(); 3],
            mb_mtp_save: [GraphSlice::default(); 2],
            mb_mtp_head_prep: [GraphSlice::default(); 3],
            mb_mtp_head_prep2: [GraphSlice::default(); 3],
            mb_mtp_head_save: [GraphSlice::default(); 3],
            mb_mtp_accept_check: GraphSlice::default(),
            mb_gdp_commit: GraphSlice::default(),
            mb_mtp_sync_prep: [GraphSlice::default(); NC_MTP_SLOTS],
            mb_mtp_sync_done: GraphSlice::default(),
            df_commit_pf_slice: GraphSlice::default(),
            df_commit_ver_slice: GraphSlice::default(),
            df_draft_slice: GraphSlice::default(),
            dash_draft_slice: GraphSlice::default(),
            df_post_slice: GraphSlice::default(),
            vis_encode_body: GraphSlice::default(),
            lm_head_q2_repack: GraphSlice::default(),
            lm_head_sample: GraphSlice::default(),
            lm_head_sample_mtp: GraphSlice::default(),
            lm_head_sample_mb: GraphSlice::default(),
            lm_head_sample_mb_mtp: GraphSlice::default(),
            lm_head_sample_ver4: GraphSlice::default(),
            lm_head_sample_ver8: GraphSlice::default(),
            lm_head_sample_mb_ver8: GraphSlice::default(),
            lm_head_sample_mb_ver16: GraphSlice::default(),
            lm_head_sample_ver: GraphSlice::default(),
            lm_head_teacher_top64: GraphSlice::default(),
            pen_update_slice: GraphSlice::default(),
            teacher_dump_seq_len: 0,
            teacher_dump_anchors: 0,
            teacher_dump_flags: 0,
            graph_ready: false,
            pdl_active: false,
            pdl_prev_slot: None,
            pdl_next_latch: 1,
            recorded_qmds: 0,
            gpu_fault_count: 0,
        };

        // Boot self-test: WideReadNorm + QMMA.SF.16832 (expect 512.0)
        let mut ones_bf16 = [0u8; HIDDEN_SIZE * 2];
        for i in 0..HIDDEN_SIZE {
            ones_bf16[i * 2..i * 2 + 2].copy_from_slice(&0x3F80u16.to_le_bytes());
        }
        let mut ones_f32 = [0u8; HIDDEN_SIZE * 4];
        for i in 0..HIDDEN_SIZE {
            ones_f32[i * 4..i * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        let zeros_logit = [0u8; 12];
        let w_mxf8_data = [0x40u8; 64 * 128];
        let w_mxf8_sc = [0x80u8; 64 * 4];
        let mut pkt = [0u8; 64];
        pkt[4..8].copy_from_slice(&1u32.to_le_bytes());
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::SCALARS, &pkt)?;
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::EMBED_BF16, &ones_bf16)?;
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::SKIP_BUF, &zeros_logit)?;
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::UPDATE_BUF, &ones_f32)?;
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::IDX_TMP, &w_mxf8_data)?;
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::IDX_IQ, &w_mxf8_sc)?;

        eng.rt.begin_compute_batch();
        let s0 = eng.rt.begin_graph_slice();
        eng.push_k(
            NcKernelId::InitWide,
            [3, 1, 1],
            [256, 1, 1],
            &PNcInitWide {
                streams: scratch_va + scratch::STREAMS,
                embed_bf16: scratch_va + scratch::EMBED_BF16,
                batch_ptr: scratch_va + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        eng.push_k(
            NcKernelId::WideReadNorm,
            [1, 1, 1],
            [256, 1, 1],
            &PNcWideReadNorm {
                out_x: scratch_va + scratch::X_BUF,
                streams: scratch_va + scratch::STREAMS,
                read_logit: scratch_va + scratch::SKIP_BUF,
                norm_w: scratch_va + scratch::UPDATE_BUF,
                batch_ptr: scratch_va + scratch::SCALAR_BATCH,
                out_q_data: 0,
                out_q_scales: 0,
            },
            true,
        )?;
        eng.push_k(
            NcKernelId::QuantMxfp8,
            [1, 1, 1],
            [128, 1, 1],
            &PNcQuantMxfp8 {
                out_data: scratch_va + scratch::X_MXFP8_DATA,
                out_scales: scratch_va + scratch::X_MXFP8_SCALES,
                x: scratch_va + scratch::X_BUF,
                batch_ptr: scratch_va + scratch::SCALAR_BATCH,
                k_in: 128,
                x_stride: HIDDEN_SIZE as u32,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        eng.push_k(
            NcKernelId::Mxfp8Gemm,
            [1, 1, 1],
            [128, 1, 1],
            &PNcMxfp8Gemm {
                out: scratch_va + scratch::ROUTED_BUF,
                x_data: scratch_va + scratch::X_MXFP8_DATA,
                x_scales: scratch_va + scratch::X_MXFP8_SCALES,
                w_data: scratch_va + scratch::IDX_TMP,
                w_scales: scratch_va + scratch::IDX_IQ,
                batch_ptr: scratch_va + scratch::SCALAR_BATCH,
                n_out: 64,
                k_in: 128,
            },
            true,
        )?;
        let slice = eng.rt.end_graph_slice(s0);
        eng.rt.sync_graphs_to_vram(bar0, bar1)?;
        let dt = eng.rt.submit_slices_and_wait(bar0, bar1, &[slice], 50_000_000)?;
        let mut check_norm = [0u8; 4];
        let mut check_mxf8 = [0u8; 4];
        eng.rt.download_vram_dma(bar0, bar1, scratch_va + scratch::X_BUF, &mut check_norm)?;
        eng.rt.download_vram_dma(bar0, bar1, scratch_va + scratch::ROUTED_BUF, &mut check_mxf8)?;
        kprintln!(
            "[nc]   boot self-test OK: dt={}ns norm_v0={} qmma_mxf8_v0={} (expect 512.0)",
            dt,
            f32::from_le_bytes(check_norm),
            f32::from_le_bytes(check_mxf8)
        );
        eng.recorded_qmds = 0;

        Ok(eng)
    }

    #[inline]
    fn begin_pdl_slice(&mut self) -> usize {
        self.pdl_prev_slot = None;
        self.pdl_active = true;
        self.rt.begin_chained_graph_slice()
    }

    #[inline]
    fn end_pdl_slice(&mut self, start: usize) -> Result<GraphSlice, ExecError> {
        self.pdl_prev_slot = None;
        self.pdl_active = false;
        self.rt.end_chained_graph_slice(start)
    }

    #[inline]
    fn push_k<T: Copy>(
        &mut self,
        id: NcKernelId,
        grid: [u32; 3],
        block: [u16; 3],
        params: &T,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let idx = id as usize;
        let meta = self.kernels_meta[idx];
        let wave_was_open = self.rt.is_wave_open();
        let slot = self.rt.push_kernel(
            self.kernel_vas[idx],
            grid,
            block,
            meta.regs,
            meta.smem_bytes,
            meta.barriers,
            param_bytes(params),
            wait_after,
        )?;
        self.rt.set_slot_program_prefetch(slot, self.kernel_vas[idx], meta.code_size);
        if self.pdl_active {
            if !wave_was_open && wait_after {
                if let Some(prev) = self.pdl_prev_slot
                    && id.is_pdl_consumer()
                {
                    let latch_id = self.pdl_next_latch;
                    self.pdl_next_latch = self.pdl_next_latch.wrapping_add(1).max(1);
                    self.rt.set_pdl_edge(prev, slot, latch_id, true);
                }
                self.pdl_prev_slot = Some(slot);
            } else {
                self.pdl_prev_slot = None;
            }
        }
        self.recorded_qmds += 1;
        Ok(())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_bf16_linear_w(
        &mut self,
        mode: LinearMode,
        max_b: u32,
        out: u64,
        x: u64,
        w: u64,
        n_out: u32,
        k_in: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let p = PNcBf16Linear {
            out,
            x,
            w,
            batch_ptr: self.scratch_va + scratch::SCALAR_BATCH,
            n_out,
            k_in,
        };
        match mode {
            LinearMode::Gemm => self.push_k(
                NcKernelId::Bf16Gemm,
                [n_out.div_ceil(64), max_b.div_ceil(32), 1],
                [128, 1, 1],
                &p,
                wait_after,
            ),
            LinearMode::Multi4 => self.push_k(
                NcKernelId::Bf16MatvecMulti,
                [sm_aligned_matvec_grid(n_out), max_b.div_ceil(4), 1],
                [256, 1, 1],
                &p,
                wait_after,
            ),
            LinearMode::Decode1 => self.push_k(
                NcKernelId::Bf16Matvec,
                [sm_aligned_matvec_grid(n_out), max_b, 1],
                [256, 1, 1],
                &p,
                wait_after,
            ),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_bf16_linear(
        &mut self,
        mode: LinearMode,
        max_b: u32,
        out: u64,
        x: u64,
        w: u64,
        n_out: u32,
        k_in: u32,
    ) -> Result<(), ExecError> {
        self.push_bf16_linear_w(mode, max_b, out, x, w, n_out, k_in, true)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_mxfp8_linear(
        &mut self,
        mode: LinearMode,
        max_b: u32,
        out: u64,
        x: u64,
        w_base: u64,
        n_out: u32,
        k_in: u32,
        quantize_x: bool,
    ) -> Result<(), ExecError> {
        self.push_mxfp8_linear_act_w(mode, max_b, out, x, w_base, n_out, k_in, quantize_x, false, true)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_mxfp8_linear_act(
        &mut self,
        mode: LinearMode,
        max_b: u32,
        out: u64,
        x: u64,
        w_base: u64,
        n_out: u32,
        k_in: u32,
        quantize_x: bool,
        apply_relu2: bool,
    ) -> Result<(), ExecError> {
        self.push_mxfp8_linear_act_w(
            mode,
            max_b,
            out,
            x,
            w_base,
            n_out,
            k_in,
            quantize_x,
            apply_relu2,
            true,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_mxfp8_linear_act_w(
        &mut self,
        mode: LinearMode,
        max_b: u32,
        out: u64,
        x: u64,
        w_base: u64,
        n_out: u32,
        k_in: u32,
        quantize_x: bool,
        apply_relu2: bool,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let w_scales = w_base + (n_out as u64) * (k_in as u64);
        let k_in_flags = if apply_relu2 { k_in | RELU2_FLAG } else { k_in };
        let s = self.scratch_va;
        match mode {
            LinearMode::Gemm => {
                if quantize_x {
                    self.push_k(
                        NcKernelId::QuantMxfp8,
                        [k_in.div_ceil(128), max_b, 1],
                        [128, 1, 1],
                        &PNcQuantMxfp8 {
                            out_data: s + scratch::X_MXFP8_DATA,
                            out_scales: s + scratch::X_MXFP8_SCALES,
                            x,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            k_in,
                            x_stride: k_in,
                            x_col_off: 0,
                            _pad: 0,
                        },
                        true,
                    )?;
                }
                if max_b <= 16 && n_out >= 3072 && (k_in & 127) == 0 {
                    self.push_k(
                        NcKernelId::Mxfp8GemmN32,
                        [n_out.div_ceil(32), 1, 1],
                        [128, 1, 1],
                        &PNcMxfp8Gemm {
                            out,
                            x_data: s + scratch::X_MXFP8_DATA,
                            x_scales: s + scratch::X_MXFP8_SCALES,
                            w_data: w_base,
                            w_scales,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out,
                            k_in: k_in_flags,
                        },
                        wait_after,
                    )
                } else {
                    self.push_k(
                        NcKernelId::Mxfp8Gemm,
                        [n_out.div_ceil(64), max_b.div_ceil(32), 1],
                        [128, 1, 1],
                        &PNcMxfp8Gemm {
                            out,
                            x_data: s + scratch::X_MXFP8_DATA,
                            x_scales: s + scratch::X_MXFP8_SCALES,
                            w_data: w_base,
                            w_scales,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out,
                            k_in: k_in_flags,
                        },
                        wait_after,
                    )
                }
            }
            LinearMode::Multi4 => {
                if max_b <= 16 && n_out >= 12288 && (k_in & 127) == 0 {
                    self.push_k(
                        NcKernelId::QuantMxfp8,
                        [k_in.div_ceil(128), max_b, 1],
                        [128, 1, 1],
                        &PNcQuantMxfp8 {
                            out_data: s + scratch::X_MXFP8_DATA,
                            out_scales: s + scratch::X_MXFP8_SCALES,
                            x,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            k_in,
                            x_stride: k_in,
                            x_col_off: 0,
                            _pad: 0,
                        },
                        true,
                    )?;
                    self.push_k(
                        NcKernelId::Mxfp8GemmN32,
                        [n_out.div_ceil(32), 1, 1],
                        [128, 1, 1],
                        &PNcMxfp8Gemm {
                            out,
                            x_data: s + scratch::X_MXFP8_DATA,
                            x_scales: s + scratch::X_MXFP8_SCALES,
                            w_data: w_base,
                            w_scales,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out,
                            k_in: k_in_flags,
                        },
                        wait_after,
                    )
                } else {
                    self.push_k(
                        NcKernelId::Mxfp8MatvecMulti,
                        [sm_aligned_matvec_grid(n_out), max_b.div_ceil(4), 1],
                        [256, 1, 1],
                        &PNcMxfp8Matvec {
                            out,
                            x,
                            w_data: w_base,
                            w_scales,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out,
                            k_in: k_in_flags,
                        },
                        wait_after,
                    )
                }
            }
            LinearMode::Decode1 => self.push_k(
                NcKernelId::Mxfp8Matvec,
                [sm_aligned_matvec_grid(n_out), max_b, 1],
                [256, 1, 1],
                &PNcMxfp8Matvec {
                    out,
                    x,
                    w_data: w_base,
                    w_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out,
                    k_in: k_in_flags,
                },
                wait_after,
            ),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_nvfp4_linear(
        &mut self,
        mode: LinearMode,
        max_b: u32,
        out: u64,
        x: u64,
        w_base: u64,
        n_out: u32,
        k_in: u32,
        out_stride: u32,
        quantize_x: bool,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_nvfp4_linear_act(
            mode,
            max_b,
            out,
            x,
            w_base,
            n_out,
            k_in,
            out_stride,
            quantize_x,
            false,
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_nvfp4_linear_act(
        &mut self,
        mode: LinearMode,
        max_b: u32,
        out: u64,
        x: u64,
        w_base: u64,
        n_out: u32,
        k_in: u32,
        out_stride: u32,
        quantize_x: bool,
        apply_relu2: bool,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let w_scales = w_base + (n_out as u64) * ((k_in / 2) as u64);
        let k_in_flags = if apply_relu2 { k_in | RELU2_FLAG } else { k_in };
        let s = self.scratch_va;
        match mode {
            LinearMode::Decode1 => self.push_k(
                NcKernelId::Nvfp4Matvec,
                // 8 KiB smem -> 4 CTAs/SM = 752 concurrent CTAs: exact n_out/8 avoids 2x straggler rows on N=3072/4096/4608!
                [n_out.div_ceil(8).min(LM_HEAD_GRID), max_b, 1],
                [256, 1, 1],
                &PNcMxfp4Matvec {
                    out,
                    x,
                    w_data: w_base,
                    w_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out,
                    k_in: k_in_flags,
                    out_stride,
                    _pad: 0,
                },
                wait_after,
            ),
            LinearMode::Multi4 | LinearMode::Gemm => {
                if quantize_x {
                    self.push_k(
                        NcKernelId::QuantNvfp4,
                        [k_in.div_ceil(128), max_b, 1],
                        [128, 1, 1],
                        &PNcQuantMxfp4 {
                            out_data: s + scratch::X_MXFP4_DATA,
                            out_scales: s + scratch::X_MXFP4_SCALES,
                            x,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            k_in,
                            x_stride: k_in,
                            x_col_off: 0,
                            _pad: 0,
                        },
                        true,
                    )?;
                }
                // Dispatch NVFP4 Tensor Core GEMM by batch/width regime:
                // - `max_b <= 16 && n_out <= 4608`: `Nvfp4GemmN16` (BM=16, BN=16, 64T, 6 CTAs/SM -> 192..288 CTAs)
                // - `max_b <= 16 && n_out > 4608`: `Nvfp4Gemm` (BM=32, BN=64, 128T -> live v0.55.0/v0.56.0 cold-first
                //   micro-profile proved `Nvfp4Gemm` 18 us cold beats `Nvfp4GemmN32` 29 us cold -> -120 us on ver4/mbver8!)
                // - `max_b >= 512 && n_out >= 4096`: `Nvfp4GemmPf128` (BM=128, BN=128, 1.5x AI, 2x less weight traffic!)
                // - `max_b > 32 && n_out >= 1536`: `Nvfp4GemmPf` (BM=64, BN=128, GROUP_M=8 L2-swizzled, 256T)
                // - Otherwise (`max_b <= 32` wide or `pf512`/`pf1024` narrow `down_proj` `n_out=768`): `Nvfp4Gemm`
                if max_b <= 16 && n_out <= 4608 {
                    self.push_k(
                        NcKernelId::Nvfp4GemmN16,
                        [n_out.div_ceil(16), 1, 1],
                        [64, 1, 1],
                        &PNcMxfp4Gemm {
                            out,
                            x_data: s + scratch::X_MXFP4_DATA,
                            x_scales: s + scratch::X_MXFP4_SCALES,
                            w_data: w_base,
                            w_scales,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out,
                            k_in: k_in_flags,
                            out_stride,
                            _pad: 0,
                        },
                        wait_after,
                    )
                } else if max_b >= 512 && n_out >= 4096 {
                    self.push_k(
                        NcKernelId::Nvfp4GemmPf128,
                        [n_out.div_ceil(128), max_b.div_ceil(128), 1],
                        [256, 1, 1],
                        &PNcMxfp4Gemm {
                            out,
                            x_data: s + scratch::X_MXFP4_DATA,
                            x_scales: s + scratch::X_MXFP4_SCALES,
                            w_data: w_base,
                            w_scales,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out,
                            k_in: k_in_flags,
                            out_stride,
                            _pad: 0,
                        },
                        wait_after,
                    )
                } else if max_b > 32 && n_out >= 1536 {
                    self.push_k(
                        NcKernelId::Nvfp4GemmPf,
                        [n_out.div_ceil(128), max_b.div_ceil(64), 1],
                        [256, 1, 1],
                        &PNcMxfp4Gemm {
                            out,
                            x_data: s + scratch::X_MXFP4_DATA,
                            x_scales: s + scratch::X_MXFP4_SCALES,
                            w_data: w_base,
                            w_scales,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out,
                            k_in: k_in_flags,
                            out_stride,
                            _pad: 0,
                        },
                        wait_after,
                    )
                } else {
                    self.push_k(
                        NcKernelId::Nvfp4Gemm,
                        [n_out.div_ceil(64), max_b.div_ceil(32), 1],
                        [128, 1, 1],
                        &PNcMxfp4Gemm {
                            out,
                            x_data: s + scratch::X_MXFP4_DATA,
                            x_scales: s + scratch::X_MXFP4_SCALES,
                            w_data: w_base,
                            w_scales,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out,
                            k_in: k_in_flags,
                            out_stride,
                            _pad: 0,
                        },
                        wait_after,
                    )
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_model(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        _dma: &mut DmaAllocator,
        hdr_bytes: &[u8],
        requested_max_seq: u32,
        _requested_loop_depth: u32,
        want_vision: bool,
    ) -> Result<(), ExecError> {
        const V2_HEADER_SIZE: usize = NemoChonkHeader::SIZE
            - core::mem::size_of::<NemoChonkDfHeader>()
            - core::mem::size_of::<NemoChonkDashHeader>();
        if hdr_bytes.len() < V2_HEADER_SIZE {
            return Err(ExecError::MissingStaticInfo);
        }
        let hdr: &'static NemoChonkHeader = unsafe {
            let dst = core::ptr::addr_of_mut!(NC_HEADER_BUF.0) as *mut u8;
            core::ptr::write_bytes(dst, 0, NemoChonkHeader::SIZE);
            let copy_len = hdr_bytes.len().min(NemoChonkHeader::SIZE);
            core::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), dst, copy_len);
            NemoChonkHeader::from_bytes(&*core::ptr::addr_of!(NC_HEADER_BUF.0))
                .ok_or(ExecError::MissingStaticInfo)?
        };

        let max_seq = if (256..=MAX_NC_MAX_SEQ).contains(&requested_max_seq) {
            (requested_max_seq + 63) & !63
        } else {
            DEFAULT_NC_MAX_SEQ
        };

        if self.weights_va == 0 {
            let w_bytes = hdr.vram_total_bytes;
            let (_, weights_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, w_bytes, 2 * 1024 * 1024)?;

            // Allocate boot-quantized NVFP4 (block-16 UE4M3) shadows for 32 GDP Q/K/V/Gate + wo,
            // 8 DSA w_qkv + wo, 4 Dense FFN w1/w2, 28 MoE shared FFN w1/w2 + down_proj + up_proj,
            // and 7 MTP projections.
            let mut boot_off = 0u64;
            let mut wq_offs = [0u64; NUM_BLOCKS];
            let mut wo_offs = [0u64; NUM_BLOCKS];
            let mut ffn_w1_offs = [0u64; NUM_BLOCKS];
            let mut ffn_w2_offs = [0u64; NUM_BLOCKS];
            let mut down_offs = [0u64; NUM_BLOCKS];
            let mut up_offs = [0u64; NUM_BLOCKS];
            for bi in 0..NUM_BLOCKS {
                let b = &hdr.blocks[bi];
                if b.mixer_kind == MIXER_GDP {
                    wq_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(GDP_QKV_GATE_DIM, HIDDEN_SIZE);
                    wo_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(HIDDEN_SIZE, 1536);
                } else if b.mixer_kind == MIXER_DSA {
                    wq_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(DSA_QKV_DIM, HIDDEN_SIZE);
                    wo_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(HIDDEN_SIZE, 4096);
                }
                if b.ffn_kind == FFN_DENSE {
                    ffn_w1_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(DENSE_INTER, HIDDEN_SIZE);
                    ffn_w2_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(HIDDEN_SIZE, DENSE_INTER);
                } else if b.ffn_kind == FFN_MOE {
                    ffn_w1_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(EXPERT_INTER, HIDDEN_SIZE);
                    ffn_w2_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(HIDDEN_SIZE, EXPERT_INTER);
                    down_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(EXPERT_LATENT, HIDDEN_SIZE);
                    up_offs[bi] = boot_off;
                    boot_off += nvfp4_matrix_bytes(HIDDEN_SIZE, EXPERT_LATENT);
                }
            }
            let has_mtp = hdr.has_mtp();
            let mut mtp_lin_off = 0u64;
            let mut mtp_qkv_off = 0u64;
            let mut mtp_wo_off = 0u64;
            let mut mtp_w1_off = 0u64;
            let mut mtp_w2_off = 0u64;
            let mut mtp_down_off = 0u64;
            let mut mtp_up_off = 0u64;
            if has_mtp {
                mtp_lin_off = boot_off;
                boot_off += nvfp4_matrix_bytes(HIDDEN_SIZE, 2 * HIDDEN_SIZE);
                mtp_qkv_off = boot_off;
                boot_off += nvfp4_matrix_bytes(DSA_QKV_DIM, HIDDEN_SIZE);
                mtp_wo_off = boot_off;
                boot_off += nvfp4_matrix_bytes(HIDDEN_SIZE, 4096);
                mtp_w1_off = boot_off;
                boot_off += nvfp4_matrix_bytes(EXPERT_INTER, HIDDEN_SIZE);
                mtp_w2_off = boot_off;
                boot_off += nvfp4_matrix_bytes(HIDDEN_SIZE, EXPERT_INTER);
                mtp_down_off = boot_off;
                boot_off += nvfp4_matrix_bytes(EXPERT_LATENT, HIDDEN_SIZE);
                mtp_up_off = boot_off;
                boot_off += nvfp4_matrix_bytes(HIDDEN_SIZE, EXPERT_LATENT);
            }
            let (_, boot_mxfp8_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, boot_off, 2 * 1024 * 1024)?;
            for bi in 0..NUM_BLOCKS {
                let b = &hdr.blocks[bi];
                if b.mixer_kind == MIXER_GDP || b.mixer_kind == MIXER_DSA {
                    self.block_wq_nvfp4[bi] = boot_mxfp8_va + wq_offs[bi];
                    self.block_wo_nvfp4[bi] = boot_mxfp8_va + wo_offs[bi];
                }
                if b.ffn_kind == FFN_DENSE {
                    self.block_ffn_w1_nvfp4[bi] = boot_mxfp8_va + ffn_w1_offs[bi];
                    self.block_ffn_w2_nvfp4[bi] = boot_mxfp8_va + ffn_w2_offs[bi];
                } else if b.ffn_kind == FFN_MOE {
                    self.block_ffn_w1_nvfp4[bi] = boot_mxfp8_va + ffn_w1_offs[bi];
                    self.block_ffn_w2_nvfp4[bi] = boot_mxfp8_va + ffn_w2_offs[bi];
                    self.block_down_nvfp4[bi] = boot_mxfp8_va + down_offs[bi];
                    self.block_up_nvfp4[bi] = boot_mxfp8_va + up_offs[bi];
                }
            }
            if has_mtp {
                self.mtp_linear_nvfp4 = boot_mxfp8_va + mtp_lin_off;
                self.mtp_wqkv_nvfp4 = boot_mxfp8_va + mtp_qkv_off;
                self.mtp_wo_nvfp4 = boot_mxfp8_va + mtp_wo_off;
                self.mtp_w1_nvfp4 = boot_mxfp8_va + mtp_w1_off;
                self.mtp_w2_nvfp4 = boot_mxfp8_va + mtp_w2_off;
                self.mtp_down_nvfp4 = boot_mxfp8_va + mtp_down_off;
                self.mtp_up_nvfp4 = boot_mxfp8_va + mtp_up_off;
            }
            self.boot_mxfp8_va = boot_mxfp8_va;

            // Basalt 2-bit per-32-group LM head proxy (192 MiB wq + 24 MiB FP8 E4M3 scales + 1 MiB FR-Spec perm = 217 MiB)
            // for exact two-stage INT8 screening across dec1, mb8, ver4, ver, and FR-Spec MTP draft!
            let (lm_head_q2_va, lm_head_q2_scales_va, lm_head_q2_perm_va) = {
                let data_bytes = (VOCAB_SIZE as u64) * ((HIDDEN_SIZE / 4) as u64);
                let scale_bytes = (VOCAB_SIZE as u64) * ((HIDDEN_SIZE / 32) as u64);
                let perm_bytes = (VOCAB_SIZE as u64) * 4;
                let (_, va) = self.rt.alloc_vram_mapped_deferred(
                    bar0,
                    data_bytes + scale_bytes + perm_bytes,
                    2 * 1024 * 1024,
                )?;
                (va, va + data_bytes, va + data_bytes + scale_bytes)
            };
            self.lm_head_q2_va = lm_head_q2_va;
            self.lm_head_q2_scales_va = lm_head_q2_scales_va;
            self.lm_head_q2_perm_va = lm_head_q2_perm_va;

            // VRAM-resident BF16 tok_embeddings (~1,536 MiB) for single-submit chained 3-step MTP
            if has_mtp && hdr.embed_total_bytes > 0 {
                let (_, eva) = self.rt.alloc_vram_mapped_deferred(
                    bar0,
                    hdr.embed_total_bytes,
                    2 * 1024 * 1024,
                )?;
                self.embed_va = eva;
                self.embed_total_bytes = hdr.embed_total_bytes;
                self.embed_uploaded = false;
            }

            let dsa_layer_kv_bytes = ((max_seq as u64) * (DSA_KV_ROW_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_layer_ik_bytes = ((max_seq as u64) * (DSA_IK_ROW_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_layer_ik_sc_bytes = ((max_seq as u64) * (DSA_IK_SC_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_layer_stride = dsa_layer_kv_bytes + dsa_layer_ik_bytes + dsa_layer_ik_sc_bytes;
            let dsa_slot_bytes = (NUM_DSA_LAYERS as u64) * dsa_layer_stride;
            let per_slot_bytes = GDP_TOTAL_STATE_BYTES + dsa_slot_bytes;

            let has_df = hdr.has_dflash2();
            let has_dash = hdr.has_dash();
            let df_taps_bytes =
                (NC_MAX_BATCH as u64) * (DF_NUM_TAPS as u64) * (HIDDEN_SIZE as u64) * 4;
            let df_rings_bytes = (NC_DF_SLOTS as u64) * DF_RING_SLOT_BYTES;
            let mtp_extra = if has_mtp {
                // Windowed-MTP (arXiv:2607.21535): 1.04 MiB/slot StreamingLLM ring buffer (158x smaller than full 256K DSA!)
                (NC_MTP_SLOTS as u64) * MTP_WIN_SLOT_BYTES
                    + ((MAX_NC_PREFIX_SLOTS + NC_MTP_SLOTS) as u64) * MTP_H_SLOT_STRIDE
            } else {
                0
            } + if has_mtp || has_df || has_dash {
                (NC_MAX_VERIFY_BATCH as u64) * GDP_TOTAL_STATE_BYTES
            } else {
                0
            } + if has_df {
                df_taps_bytes + df_rings_bytes
            } else {
                0
            };

            // Reserve headroom for Pixtral ViT (~3.61 GiB) + ~400 MiB safety margin
            let reserve: u64 = 4 * 1024 * 1024 * 1024;
            let max_affordable = (self
                .rt
                .free_vram_bytes()
                .saturating_sub(reserve.saturating_add(mtp_extra))
                / per_slot_bytes) as usize;
            let num_active_slots = max_affordable.clamp(1, NC_MAX_ACTIVE_SLOTS);

            let total_gdp_bytes = (num_active_slots as u64) * GDP_TOTAL_STATE_BYTES;
            let total_dsa_bytes = (num_active_slots as u64) * dsa_slot_bytes;
            let pen_bytes = (num_active_slots as u64) * (VOCAB_SIZE as u64);
            let (_, gdp_slots_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, total_gdp_bytes, 2 * 1024 * 1024)?;
            let (_, dsa_slots_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, total_dsa_bytes, 2 * 1024 * 1024)?;
            let (_, pen_counts_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, pen_bytes, 0x1000)?;
            let (_, driftguard_mask_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                DRIFTGUARD_MASK_BYTES as u64,
                0x1000,
            )?;

            let (mtp_dsa_va, prefix_mtp_h_va) = if has_mtp {
                let (_, mdsa) = self.rt.alloc_vram_mapped_deferred(
                    bar0,
                    (NC_MTP_SLOTS as u64) * MTP_WIN_SLOT_BYTES,
                    2 * 1024 * 1024,
                )?;
                let (_, pmh) = self.rt.alloc_vram_mapped_deferred(
                    bar0,
                    ((MAX_NC_PREFIX_SLOTS + NC_MTP_SLOTS) as u64) * MTP_H_SLOT_STRIDE,
                    0x1000,
                )?;
                (mdsa, pmh)
            } else {
                (0, 0)
            };
            let gdp_snap_va = if has_mtp || has_df || has_dash {
                let (_, gsnap) = self.rt.alloc_vram_mapped_deferred(
                    bar0,
                    (NC_MAX_VERIFY_BATCH as u64) * GDP_TOTAL_STATE_BYTES,
                    2 * 1024 * 1024,
                )?;
                gsnap
            } else {
                0
            };
            let (df_taps_va, df_rings_va) = if has_df {
                let (_, dtaps) =
                    self.rt.alloc_vram_mapped_deferred(bar0, df_taps_bytes, 2 * 1024 * 1024)?;
                let (_, drings) =
                    self.rt.alloc_vram_mapped_deferred(bar0, df_rings_bytes, 2 * 1024 * 1024)?;
                (dtaps, drings)
            } else {
                (0, 0)
            };

            // Allocate prefix cache slots from remaining VRAM while keeping reserve.
            // DAMP mixed-precision GDP prefix state (13.88 MiB) + Windowed-MTP ring (1.04 MiB)!
            let per_prefix_bytes = GDP_PREFIX_TOTAL_BYTES
                + dsa_slot_bytes
                + if has_mtp { MTP_WIN_SLOT_BYTES } else { 0 }
                + if has_df { DF_RING_SLOT_BYTES } else { 0 };
            let mut n_prefix = 0usize;
            while n_prefix < MAX_NC_PREFIX_SLOTS
                && self.rt.free_vram_bytes() >= per_prefix_bytes.saturating_add(reserve)
            {
                let (_, pgdp) = self
                    .rt
                    .alloc_vram_mapped_deferred(bar0, GDP_PREFIX_TOTAL_BYTES, 2 * 1024 * 1024)?;
                let (_, pdsa) = self
                    .rt
                    .alloc_vram_mapped_deferred(bar0, dsa_slot_bytes, 2 * 1024 * 1024)?;
                let pmdsa = if has_mtp {
                    let (_, va) = self
                        .rt
                        .alloc_vram_mapped_deferred(bar0, MTP_WIN_SLOT_BYTES, 0x1000)?;
                    va
                } else {
                    0
                };
                let pdf_ring = if has_df {
                    let (_, va) = self
                        .rt
                        .alloc_vram_mapped_deferred(bar0, DF_RING_SLOT_BYTES, 2 * 1024 * 1024)?;
                    va
                } else {
                    0
                };
                self.prefix_slots[n_prefix] = NcPrefixSlot {
                    gdp_state_va: pgdp,
                    dsa_va: pdsa,
                    mtp_dsa_va: pmdsa,
                    mtp_h_va: if has_mtp {
                        prefix_mtp_h_va + (n_prefix as u64) * MTP_H_SLOT_STRIDE
                    } else {
                        0
                    },
                    df_ring_va: pdf_ring,
                    saved_pos: 0,
                    has_mtp_kv: false,
                    has_df_ring: false,
                    valid: false,
                };
                n_prefix += 1;
            }
            self.rt.flush_mmu(bar0)?;

            self.weights_va = weights_va;
            self.weights_bytes = w_bytes;
            self.gdp_slots_va = gdp_slots_va;
            self.dsa_slots_va = dsa_slots_va;
            self.dsa_slot_bytes = dsa_slot_bytes;
            self.dsa_layer_kv_bytes = dsa_layer_kv_bytes;
            self.dsa_layer_ik_bytes = dsa_layer_ik_bytes;
            self.dsa_layer_ik_sc_bytes = dsa_layer_ik_sc_bytes;
            self.dsa_layer_stride = dsa_layer_stride;
            self.num_active_slots = num_active_slots;
            self.pen_counts_va = pen_counts_va;
            self.driftguard_mask_va = driftguard_mask_va;
            self.num_prefix_slots = n_prefix;
            self.mtp_enabled = has_mtp;
            self.mtp_dsa_va = mtp_dsa_va;
            self.gdp_snap_va = gdp_snap_va;
            self.prefix_mtp_h_va = prefix_mtp_h_va;
            self.df_enabled = has_df;
            self.df_taps_va = df_taps_va;
            self.df_rings_va = df_rings_va;
            self.dash_enabled = has_dash;
            self.dash_dmtp_enabled = hdr.has_dash_dmtp();
            self.max_seq_len = max_seq;
            // Dynamic SCALAR_SCORE_STRIDE = ceil64(pos + batch) fits full B=1024 up to 128K
            // context inside the 256 MiB IDX_SCORES budget; above 128K, `pf_chunk_cap(pos)`
            // automatically sub-chunks to B <= 512 inside `exec_pf_large` / `step_slot_prefill`.
            self.pf_max_batch = NC_MAX_BATCH;

            self.rt
                .memset_vram_dma(bar0, bar1, gdp_slots_va, total_gdp_bytes, 0)?;
            self.rt
                .memset_vram_dma(bar0, bar1, pen_counts_va, pen_bytes, 0)?;
            self.rt.memset_vram_dma(
                bar0,
                bar1,
                driftguard_mask_va,
                DRIFTGUARD_MASK_BYTES as u64,
                0,
            )?;

            kprintln!(
                "[nc]   VRAM mapped v4 ({}blk/H={}/{}E/K={}/MTP={}/DF2={}/DASH={}): weights={} MiB | ActiveSlots={} ({}K)={} MiB | pf_max_b={} | PrefixSlots={} ({} MiB free)",
                hdr.num_blocks,
                hdr.hidden_size,
                hdr.num_experts,
                hdr.top_k,
                has_mtp as u8,
                has_df as u8,
                has_dash as u8,
                w_bytes / (1024 * 1024),
                num_active_slots,
                max_seq / 1024,
                (total_gdp_bytes + total_dsa_bytes) / (1024 * 1024),
                self.pf_max_batch,
                n_prefix,
                self.rt.free_vram_bytes() / (1024 * 1024),
            );
        }

        if want_vision && self.vis_weights_va == 0 {
            let (_, vw) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                nc_vis::WEIGHTS_TOTAL_BYTES,
                2 * 1024 * 1024,
            )?;
            let (_, vs) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                nc_vis::SCRATCH_BYTES,
                2 * 1024 * 1024,
            )?;
            self.rt.flush_mmu(bar0)?;
            self.vis_weights_va = vw;
            self.vis_scratch_va = vs;
            kprintln!(
                "[nc]   Pixtral-1540 ViT mapped: weights={} MiB scratch={} MiB ({} MiB free)",
                nc_vis::WEIGHTS_TOTAL_BYTES / (1024 * 1024),
                nc_vis::SCRATCH_BYTES / (1024 * 1024),
                self.rt.free_vram_bytes() / (1024 * 1024),
            );
        }

        self.header = Some(hdr);
        self.graph_ready = false;
        self.active_slots = [NcActiveSlot::default(); NC_MAX_ACTIVE_SLOTS];
        Ok(())
    }

    pub fn upload_vis_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        if self.vis_weights_va == 0
            || vram_off.saturating_add(data.len() as u64) > nc_vis::WEIGHTS_TOTAL_BYTES
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt
            .upload_vram_dma(bar0, bar1, self.vis_weights_va + vram_off, data)
    }

    pub fn upload_embed_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        if self.embed_va == 0
            || vram_off.saturating_add(data.len() as u64) > self.embed_total_bytes
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt
            .upload_vram_dma(bar0, bar1, self.embed_va + vram_off, data)?;
        if vram_off.saturating_add(data.len() as u64) >= self.embed_total_bytes {
            self.embed_uploaded = true;
        }
        Ok(())
    }

    pub fn stage_vis_patches(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u32,
        data: &[u8],
    ) -> Result<(), ExecError> {
        let cap = nc_vis::MAX_PATCHES * nc_vis::PATCH_DIM_PAD * 2;
        if self.vis_scratch_va == 0 || (byte_off as usize).saturating_add(data.len()) > cap {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + nc_vis::S_PATCHES_BF16 + (byte_off as u64),
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn push_vis_gemm(
        &mut self,
        out: u64,
        x: u64,
        w: u64,
        batch_ptr: u64,
        max_b: u32,
        n_out: u32,
        k_in: u32,
    ) -> Result<(), ExecError> {
        self.push_k(
            NcKernelId::Bf16Gemm,
            [n_out.div_ceil(64), max_b.div_ceil(32), 1],
            [128, 1, 1],
            &PNcBf16Linear {
                out,
                x,
                w,
                batch_ptr,
                n_out,
                k_in,
            },
            true,
        )
    }

    fn record_vis_encode(&mut self) -> Result<GraphSlice, ExecError> {
        let w = self.vis_weights_va;
        let s = self.vis_scratch_va;
        let np = nc_vis::MAX_PATCHES as u32;
        let nm = nc_vis::MAX_MERGED as u32;
        let np_ptr = s + nc_vis::S_SCALAR_NPATCHES;
        let gw_ptr = s + nc_vis::S_SCALAR_GRID_W;
        let nm_ptr = s + nc_vis::S_SCALAR_NMERGED;

        let slice = self.begin_pdl_slice();
        // 1. BF16 patches -> FP32 + patch_conv + ln_pre
        self.push_k(
            NcKernelId::Bf16ToF32,
            [(nc_vis::PATCH_DIM_PAD as u32).div_ceil(256), np, 1],
            [256, 1, 1],
            &PNcBf16ToF32 {
                out_f32: s + nc_vis::S_PATCHES_F32,
                in_bf16: s + nc_vis::S_PATCHES_BF16,
                rows_ptr: np_ptr,
                row_len: nc_vis::PATCH_DIM_PAD as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_vis_gemm(
            s + nc_vis::S_X,
            s + nc_vis::S_PATCHES_F32,
            w + nc_vis::W_PATCH_W,
            np_ptr,
            np,
            nc_vis::HIDDEN as u32,
            nc_vis::PATCH_DIM_PAD as u32,
        )?;
        self.push_k(
            NcKernelId::VisRmsNorm,
            [np, 1, 1],
            [256, 1, 1],
            &PNcVisRmsNorm {
                resid_io: s + nc_vis::S_X,
                out_norm: s + nc_vis::S_X,
                y: 0,
                norm_w: w + nc_vis::W_LN_PRE,
                rows_ptr: np_ptr,
            },
            true,
        )?;
        // 2. 30 Pixtral ViT transformer layers (2D RoPE + bidirectional MHA + SwiGLU)
        for li in 0..nc_vis::DEPTH {
            let bb = w + nc_vis::W_BLOCKS_BASE + (li as u64) * nc_vis::BLK_STRIDE;
            self.push_k(
                NcKernelId::VisRmsNorm,
                [np, 1, 1],
                [256, 1, 1],
                &PNcVisRmsNorm {
                    resid_io: s + nc_vis::S_X,
                    out_norm: s + nc_vis::S_NORM,
                    y: 0,
                    norm_w: bb + nc_vis::BLK_ATTN_NORM,
                    rows_ptr: np_ptr,
                },
                true,
            )?;
            self.push_vis_gemm(
                s + nc_vis::S_QKV,
                s + nc_vis::S_NORM,
                bb + nc_vis::BLK_QKV_W,
                np_ptr,
                np,
                (3 * nc_vis::HIDDEN) as u32,
                nc_vis::HIDDEN as u32,
            )?;
            self.push_k(
                NcKernelId::VisRope2d,
                [np, 1, 1],
                [256, 1, 1],
                &PNcVisRope2d {
                    qkv: s + nc_vis::S_QKV,
                    n_patches_ptr: np_ptr,
                    grid_w_ptr: gw_ptr,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::VisMha,
                [nc_vis::HEADS as u32, np.div_ceil(8), 1],
                [256, 1, 1],
                &PNcVisMha {
                    out: s + nc_vis::S_ATTN_OUT,
                    qkv: s + nc_vis::S_QKV,
                    n_patches_ptr: np_ptr,
                },
                true,
            )?;
            self.push_vis_gemm(
                s + nc_vis::S_NORM,
                s + nc_vis::S_ATTN_OUT,
                bb + nc_vis::BLK_WO_W,
                np_ptr,
                np,
                nc_vis::HIDDEN as u32,
                nc_vis::HIDDEN as u32,
            )?;
            self.push_k(
                NcKernelId::VisRmsNorm,
                [np, 1, 1],
                [256, 1, 1],
                &PNcVisRmsNorm {
                    resid_io: s + nc_vis::S_X,
                    out_norm: s + nc_vis::S_NORM,
                    y: s + nc_vis::S_NORM,
                    norm_w: bb + nc_vis::BLK_FFN_NORM,
                    rows_ptr: np_ptr,
                },
                true,
            )?;
            self.push_vis_gemm(
                s + nc_vis::S_FFN_13,
                s + nc_vis::S_NORM,
                bb + nc_vis::BLK_W13_W,
                np_ptr,
                np,
                (2 * nc_vis::INTER) as u32,
                nc_vis::HIDDEN as u32,
            )?;
            self.push_k(
                NcKernelId::VisSwiglu,
                [(nc_vis::INTER as u32).div_ceil(256), np, 1],
                [256, 1, 1],
                &PNcVisSwiglu {
                    out: s + nc_vis::S_FFN_ACT,
                    in13: s + nc_vis::S_FFN_13,
                    n_patches_ptr: np_ptr,
                },
                true,
            )?;
            self.push_vis_gemm(
                s + nc_vis::S_NORM,
                s + nc_vis::S_FFN_ACT,
                bb + nc_vis::BLK_W2_W,
                np_ptr,
                np,
                nc_vis::HIDDEN as u32,
                nc_vis::INTER as u32,
            )?;
            self.push_k(
                NcKernelId::VisRmsNorm,
                [np, 1, 1],
                [256, 1, 1],
                &PNcVisRmsNorm {
                    resid_io: s + nc_vis::S_X,
                    out_norm: 0,
                    y: s + nc_vis::S_NORM,
                    norm_w: 0,
                    rows_ptr: np_ptr,
                },
                true,
            )?;
        }
        // 3. pre_mm_projector_norm -> 2x2 channel-outer patch_merger -> vision_language_adapter
        self.push_k(
            NcKernelId::VisRmsNorm,
            [np, 1, 1],
            [256, 1, 1],
            &PNcVisRmsNorm {
                resid_io: s + nc_vis::S_X,
                out_norm: s + nc_vis::S_NORM,
                y: 0,
                norm_w: w + nc_vis::W_PRE_PROJ_NORM,
                rows_ptr: np_ptr,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::VisPatchMerge,
            [nm, 1, 1],
            [256, 1, 1],
            &PNcVisPatchMerge {
                out: s + nc_vis::S_ATTN_OUT,
                x: s + nc_vis::S_NORM,
                n_merged_ptr: nm_ptr,
                grid_w_ptr: gw_ptr,
            },
            true,
        )?;
        self.push_vis_gemm(
            s + nc_vis::S_X,
            s + nc_vis::S_ATTN_OUT,
            w + nc_vis::W_MERGER_W,
            nm_ptr,
            nm,
            nc_vis::HIDDEN as u32,
            nc_vis::MERGER_IN as u32,
        )?;
        self.push_vis_gemm(
            s + nc_vis::S_ATTN_OUT,
            s + nc_vis::S_X,
            w + nc_vis::W_ADAPTER_IN,
            nm_ptr,
            nm,
            nc_vis::OUT_HIDDEN as u32,
            nc_vis::HIDDEN as u32,
        )?;
        self.push_k(
            NcKernelId::VisActOrCast,
            [(nc_vis::OUT_HIDDEN as u32).div_ceil(256), nm, 1],
            [256, 1, 1],
            &PNcVisActOrCast {
                dst: s + nc_vis::S_ATTN_OUT,
                src: s + nc_vis::S_ATTN_OUT,
                rows_ptr: nm_ptr,
                row_len: nc_vis::OUT_HIDDEN as u32,
                mode: 0, // gelu_tanh
            },
            true,
        )?;
        self.push_vis_gemm(
            s + nc_vis::S_X,
            s + nc_vis::S_ATTN_OUT,
            w + nc_vis::W_ADAPTER_OUT,
            nm_ptr,
            nm,
            nc_vis::OUT_HIDDEN as u32,
            nc_vis::OUT_HIDDEN as u32,
        )?;
        self.push_k(
            NcKernelId::VisActOrCast,
            [(nc_vis::OUT_HIDDEN as u32).div_ceil(256), nm, 1],
            [256, 1, 1],
            &PNcVisActOrCast {
                dst: s + nc_vis::S_OUT_BF16,
                src: s + nc_vis::S_X,
                rows_ptr: nm_ptr,
                row_len: nc_vis::OUT_HIDDEN as u32,
                mode: 1, // FP32 -> BF16
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    pub fn exec_vis_encode(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        grid_h: u32,
        grid_w: u32,
        out_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        if !self.graph_ready
            || self.vis_weights_va == 0
            || grid_h == 0
            || grid_w == 0
            || (grid_h & 1) != 0
            || (grid_w & 1) != 0
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let n_patches = grid_h.saturating_mul(grid_w);
        let n_merged = n_patches / 4;
        let out_bytes = (n_merged as usize) * nc_vis::OUT_HIDDEN * 2;
        if n_patches == 0 || n_patches > nc_vis::MAX_PATCHES as u32 || out_buf.len() < out_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }
        let mut pkt = [0u8; 16];
        pkt[0..4].copy_from_slice(&n_patches.to_le_bytes());
        pkt[4..8].copy_from_slice(&grid_h.to_le_bytes());
        pkt[8..12].copy_from_slice(&grid_w.to_le_bytes());
        pkt[12..16].copy_from_slice(&n_merged.to_le_bytes());
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + nc_vis::S_SCALARS,
            &pkt,
        )?;
        let dt_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.vis_encode_body], 4_000_000_000)?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + nc_vis::S_OUT_BF16,
            &mut out_buf[..out_bytes],
        )?;
        Ok((n_merged, dt_ns))
    }

    pub fn upload_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        if self.weights_va == 0 || vram_off.saturating_add(bytes.len() as u64) > self.weights_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt.upload_vram_dma(bar0, bar1, self.weights_va + vram_off, bytes)
    }

    pub fn upload_weight_chunk_async(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot: usize,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        if self.weights_va == 0 || vram_off.saturating_add(bytes.len() as u64) > self.weights_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }
        let _ = self
            .rt
            .submit_upload_vram_dma_async(bar0, bar1, slot, self.weights_va + vram_off, bytes)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn push_block_end_write(
        &mut self,
        hdr: &NemoChonkHeader,
        write_logit: u64,
        retention_logit: u64,
        extra: u64,
        post_write: PostWriteRead,
        max_b: u32,
        batched: bool,
    ) -> Result<(), ExecError> {
        let w = self.weights_va;
        let s = self.scratch_va;
        match post_write {
            PostWriteRead::None => self.push_k(
                NcKernelId::WideWrite,
                [3, max_b, 1],
                [256, 1, 1],
                &PNcWideWrite {
                    streams: s + scratch::STREAMS,
                    write_logit: w + write_logit,
                    retention_logit: w + retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            ),
            PostWriteRead::NextBlock(next_bi) => {
                let nb = &hdr.blocks[next_bi];
                let dual = nb.ffn_kind == FFN_MOE;
                self.push_k(
                    NcKernelId::WideWriteReadNorm,
                    [max_b, 1, 1],
                    [256, 1, 1],
                    &PNcWideWriteReadNorm {
                        streams: s + scratch::STREAMS,
                        write_logit: w + write_logit,
                        retention_logit: w + retention_logit,
                        y: s + scratch::UPDATE_BUF,
                        extra,
                        out_x0: s + scratch::X_BUF,
                        read_logit0: w + nb.mixer_read_logit,
                        norm_w0: w + nb.mixer_norm,
                        out_x1_or_raw: if dual { s + scratch::SKIP_BUF } else { 0 },
                        read_logit1: if dual { w + nb.sc_read_logit } else { 0 },
                        norm_w1: if dual { w + nb.sc_norm } else { 0 },
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        mode: if dual { 1 } else { 0 },
                        q0_sc_off: (scratch::X_MXFP4_SCALES - scratch::X_MXFP4_DATA) as u32,
                        out_q0_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q1_data: if batched && dual { s + scratch::SKIP_MXFP4_DATA } else { 0 },
                    },
                    true,
                )
            }
            PostWriteRead::FinalReadout { save_raw } => self.push_k(
                NcKernelId::WideWriteReadNorm,
                [max_b, 1, 1],
                [256, 1, 1],
                &PNcWideWriteReadNorm {
                    streams: s + scratch::STREAMS,
                    write_logit: w + write_logit,
                    retention_logit: w + retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra,
                    out_x0: s + scratch::X_BUF,
                    read_logit0: w + hdr.readout_logit_off,
                    norm_w0: w + hdr.final_norm_off,
                    out_x1_or_raw: if save_raw { s + scratch::H_RAW_BUF } else { 0 },
                    read_logit1: 0,
                    norm_w1: 0,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    mode: if save_raw { 2 } else { 0 },
                    q0_sc_off: 0,
                    out_q0_data: 0,
                    out_q1_data: 0,
                },
                true,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_block(
        &mut self,
        hdr: &NemoChonkHeader,
        bi: usize,
        lin_mode: LinearMode,
        multi_slot: bool,
        snap_gdp: bool,
        capture_taps: bool,
        max_b: u32,
        skip_entry_read: bool,
        post_write: PostWriteRead,
    ) -> Result<(), ExecError> {
        let batched = lin_mode != LinearMode::Decode1;
        let b = &hdr.blocks[bi];
        let w = self.weights_va;
        let s = self.scratch_va;

        // 1. Read wide residual for mixer (fused with shortcut MoE read when FFN_MOE + inline NVFP4 when batched).
        //    For `bi > 0` in `record_body`, block `bi - 1`'s fused `WideWriteReadNorm` already produced `X_BUF` (+ `SKIP_BUF` + NVFP4).
        if !skip_entry_read {
            if b.ffn_kind == FFN_MOE {
                self.push_k(
                    NcKernelId::WideReadNormDual,
                    [max_b, 1, 1],
                    [256, 1, 1],
                    &PNcWideReadNormDual {
                        out_x0: s + scratch::X_BUF,
                        out_x1: s + scratch::SKIP_BUF,
                        streams: s + scratch::STREAMS,
                        read_logit0: w + b.mixer_read_logit,
                        norm_w0: w + b.mixer_norm,
                        read_logit1: w + b.sc_read_logit,
                        norm_w1: w + b.sc_norm,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        out_q0_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q0_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                        out_q1_data: if batched { s + scratch::SKIP_MXFP4_DATA } else { 0 },
                        out_q1_scales: if batched { s + scratch::SKIP_MXFP4_SCALES } else { 0 },
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    NcKernelId::WideReadNorm,
                    [max_b, 1, 1],
                    [256, 1, 1],
                    &PNcWideReadNorm {
                        out_x: s + scratch::X_BUF,
                        streams: s + scratch::STREAMS,
                        read_logit: w + b.mixer_read_logit,
                        norm_w: w + b.mixer_norm,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        out_q_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                    },
                    true,
                )?;
            }
        }

        // Capture DFlash-2 `block_readout` tap for completed target block `bi - 1` (`[0, 10, 19, 29]` -> `bi in [1, 11, 20, 30]`)
        if capture_taps && bi > 0 {
            if self.df_enabled {
                for (slot_idx, &tl) in hdr.dflash2.target_layers.iter().enumerate() {
                    if tl + 1 == bi as u32 {
                        self.push_k(
                            NcKernelId::DfTapCopy,
                            [3, max_b, 1],
                            [256, 1, 1],
                            &PNcDfTapCopy {
                                taps_out: self.df_taps_va,
                                x_in: s + scratch::X_BUF,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                tap_idx: slot_idx as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
            } else if self.gdp_snap_va != 0
                && lin_mode == LinearMode::Gemm
                && !multi_slot
                && !snap_gdp
            {
                // Prefill-only zero-overhead teacher `DF_TAPS` capture (`SCALAR_TEACHER_DF_TAPS == 0` on 100% of normal serving!)
                for (slot_idx, &tl) in DF_TARGET_LAYERS.iter().enumerate() {
                    if tl + 1 == bi as u32 {
                        self.push_k(
                            NcKernelId::DfTapCopy,
                            [3, max_b, 1],
                            [256, 1, 1],
                            &PNcDfTapCopy {
                                taps_out: self.gdp_snap_va + TEACHER_DF_TAPS_SNAP_OFF,
                                x_in: s + scratch::X_BUF,
                                batch_ptr: s + scratch::SCALAR_TEACHER_DF_TAPS,
                                tap_idx: slot_idx as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
            }
        }

        // 2. Mixer
        if b.mixer_kind == MIXER_GDP {
            let st_base = self.gdp_slots_va + (b.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
            let tail_w = w + b.wq + (GDP_QKV_GATE_DIM as u64) * (HIDDEN_SIZE as u64) * 2;
            if lin_mode == LinearMode::Decode1 {
                // Solo B=1: overlap 12-CTA exact BF16 Beta/Decay tail with NVFP4 matvec!
                self.push_k(
                    NcKernelId::Bf16TailStrided,
                    [(GDP_BETA_DECAY_DIM as u32).div_ceil(8), max_b, 1],
                    [256, 1, 1],
                    &PNcBf16TailStrided {
                        out: s + scratch::MIX_QKVGBD,
                        x: s + scratch::X_BUF,
                        w: tail_w,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: GDP_BETA_DECAY_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        out_stride: GDP_QKVGBD_DIM as u32,
                        out_col_off: GDP_QKV_GATE_DIM as u32,
                    },
                    false,
                )?;
                self.push_nvfp4_linear(
                    lin_mode,
                    max_b,
                    s + scratch::MIX_QKVGBD,
                    s + scratch::X_BUF,
                    self.block_wq_nvfp4[bi],
                    GDP_QKV_GATE_DIM as u32,
                    HIDDEN_SIZE as u32,
                    GDP_QKVGBD_DIM as u32,
                    false,
                    true,
                )?;
            } else if lin_mode == LinearMode::Multi4 {
                // Multi4 (B<=8): X_MXFP4 is already ready from fused WideWriteReadNorm!
                // Overlap 256T Bf16TailStrided (48/96 CTAs, 0.56 MiB weight L2-resident) behind Nvfp4Gemm(wq)!
                self.push_k(
                    NcKernelId::Bf16TailStrided,
                    [(GDP_BETA_DECAY_DIM as u32).div_ceil(8), max_b, 1],
                    [256, 1, 1],
                    &PNcBf16TailStrided {
                        out: s + scratch::MIX_QKVGBD,
                        x: s + scratch::X_BUF,
                        w: tail_w,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: GDP_BETA_DECAY_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        out_stride: GDP_QKVGBD_DIM as u32,
                        out_col_off: GDP_QKV_GATE_DIM as u32,
                    },
                    false,
                )?;
                self.push_nvfp4_linear(
                    lin_mode,
                    max_b,
                    s + scratch::MIX_QKVGBD,
                    s + scratch::X_BUF,
                    self.block_wq_nvfp4[bi],
                    GDP_QKV_GATE_DIM as u32,
                    HIDDEN_SIZE as u32,
                    GDP_QKVGBD_DIM as u32,
                    false,
                    true,
                )?;
            } else {
                // Gemm (prefill): X_MXFP4 is already ready from fused WideWriteReadNorm!
                // Overlap 256T 4-token exact FP32 Bf16TailM4 directly with Nvfp4GemmPf128(wq) (disjoint columns, -32 barriers!).
                self.push_k(
                    NcKernelId::Bf16TailM4,
                    [(GDP_BETA_DECAY_DIM as u32).div_ceil(8), max_b.div_ceil(4), 1],
                    [256, 1, 1],
                    &PNcBf16TailStrided {
                        out: s + scratch::MIX_QKVGBD,
                        x: s + scratch::X_BUF,
                        w: tail_w,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: GDP_BETA_DECAY_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        out_stride: GDP_QKVGBD_DIM as u32,
                        out_col_off: GDP_QKV_GATE_DIM as u32,
                    },
                    false,
                )?;
                self.push_nvfp4_linear(
                    lin_mode,
                    max_b,
                    s + scratch::MIX_QKVGBD,
                    s + scratch::X_BUF,
                    self.block_wq_nvfp4[bi],
                    GDP_QKV_GATE_DIM as u32,
                    HIDDEN_SIZE as u32,
                    GDP_QKVGBD_DIM as u32,
                    false,
                    true,
                )?;
            }
            if multi_slot && snap_gdp {
                // Fused multi-slot depth-2/3/4 Conv1D + SiLU + L2-norm + beta/g + Twig rank-3 recurrence
                // (eliminates 32 MbGdpConvSiluSnap launches, snap_hist read-backs, and qkvgbd round-trips!)
                let snap_base = self.gdp_snap_va + (b.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
                self.push_k(
                    NcKernelId::MbGdpRecurSnap,
                    [8, 24, NC_MTP_SLOTS as u32],
                    [256, 1, 1],
                    &PNcMbGdpRecurSnap {
                        y: s + scratch::MIX_Y,
                        qkvgbd: s + scratch::MIX_QKVGBD,
                        conv_q_w: w + b.q_conv1d,
                        conv_k_w: w + b.k_conv1d,
                        conv_v_w: w + b.v_conv1d,
                        a_log: w + b.a_log,
                        dt_bias: w + b.dt_bias,
                        state_base: st_base,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        snap_base,
                        snap_stride: GDP_TOTAL_STATE_BYTES,
                        slot_ids_ptr: s + scratch::SCALAR_SLOT_IDS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    true,
                )?;
            } else if multi_slot {
                // Fused multi-slot 1-tok/slot Conv1D + SiLU + L2-norm + beta/g + float4 rank-3 recurrence (-32 barriers!)
                self.push_k(
                    NcKernelId::MbGdpRecur,
                    [8, 24, max_b],
                    [256, 1, 1],
                    &PNcMbGdpRecur {
                        y: s + scratch::MIX_Y,
                        qkvgbd: s + scratch::MIX_QKVGBD,
                        conv_q_w: w + b.q_conv1d,
                        conv_k_w: w + b.k_conv1d,
                        conv_v_w: w + b.v_conv1d,
                        a_log: w + b.a_log,
                        dt_bias: w + b.dt_bias,
                        state_base: st_base,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        slot_ids_ptr: s + scratch::SCALAR_SLOT_IDS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    true,
                )?;
            } else if snap_gdp {
                // Fused split-dv Conv1D + SiLU + L2-norm + beta/g + Tree checkpoint rank-3 Householder recurrence
                // (1 launch for all B=1..8 linear ver4/ver8 AND arbitrary 8-node trees via SCALAR_TREE_PARENT ->
                //  eliminates 32 ConvSiluSnap launches & avoids +830 us 2-launch GdpTreeWyVerify overhead on ver8!)
                let snap_base = self.gdp_snap_va + (b.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
                self.push_k(
                    NcKernelId::GdpRecurSnap,
                    [8, 24, 1],
                    [256, 1, 1],
                    &PNcGdpRecurSnap {
                        y: s + scratch::MIX_Y,
                        qkvgbd: s + scratch::MIX_QKVGBD,
                        conv_q_w: w + b.q_conv1d,
                        conv_k_w: w + b.k_conv1d,
                        conv_v_w: w + b.v_conv1d,
                        a_log: w + b.a_log,
                        dt_bias: w + b.dt_bias,
                        state_base: st_base,
                        snap_base,
                        snap_stride: GDP_TOTAL_STATE_BYTES,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        tree_parent_ptr: s + scratch::SCALAR_TREE_PARENT,
                    },
                    true,
                )?;
            } else if lin_mode == LinearMode::Gemm {
                // Prefill: 100% token-parallel conv1d (MIX_QKVGBD -> IDX_SCORES)
                // followed by parallel GdpHistCommit // 192-CTA GdpWyRecur!
                self.push_k(
                    NcKernelId::GdpConvSiluPar,
                    [168, max_b.div_ceil(8), 1],
                    [32, 1, 1],
                    &PNcGdpConvSiluPar {
                        out_qkvgbd: s + scratch::IDX_SCORES,
                        in_qkvgbd: s + scratch::MIX_QKVGBD,
                        conv_q_w: w + b.q_conv1d,
                        conv_k_w: w + b.k_conv1d,
                        conv_v_w: w + b.v_conv1d,
                        a_log: w + b.a_log,
                        dt_bias: w + b.dt_bias,
                        state_base: st_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::GdpHistCommit,
                    [42, 1, 1],
                    [128, 1, 1],
                    &PNcGdpHistCommit {
                        in_qkvgbd: s + scratch::MIX_QKVGBD,
                        state_base: st_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    false,
                )?;
                self.push_k(
                    NcKernelId::GdpWyPrep,
                    [max_b.div_ceil(16), 24, 1],
                    [256, 1, 1],
                    &PNcGdpWyPrep {
                        wy_buf: s + scratch::WY_SCRATCH,
                        qkvgbd: s + scratch::IDX_SCORES,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    true,
                )?;
                if let Some(tap_idx) = (self.gdp_snap_va != 0)
                    .then(|| {
                        TEACHER_GDP_LAYERS
                            .iter()
                            .position(|&l| l as u32 == b.mixer_idx)
                    })
                    .flatten()
                {
                    self.push_k(
                        NcKernelId::GdpWyRecurTap,
                        [4, 24, 1],
                        [128, 1, 1],
                        &PNcGdpWyRecurTap {
                            y: s + scratch::MIX_Y,
                            wy_buf: s + scratch::WY_SCRATCH,
                            state_s: st_base + GDP_STATE_S_OFF,
                            active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                            slot_stride: GDP_TOTAL_STATE_BYTES,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            snap_out: self.gdp_snap_va,
                            snap_mask_ptr: s + scratch::SCALAR_TEACHER_GDP_MASK,
                            tap_layer_idx: tap_idx as u32,
                            _pad: 0,
                        },
                        true,
                    )?;
                } else {
                    self.push_k(
                        NcKernelId::GdpWyRecur,
                        [4, 24, 1],
                        [128, 1, 1],
                        &PNcGdpWyRecur {
                            y: s + scratch::MIX_Y,
                            wy_buf: s + scratch::WY_SCRATCH,
                            state_s: st_base + GDP_STATE_S_OFF,
                            active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                            slot_stride: GDP_TOTAL_STATE_BYTES,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                        },
                        true,
                    )?;
                }
            } else {
                // Fused split-dv Conv1D + SiLU + L2-norm + beta/g + float4 rank-3 Householder recurrence (-32 launches on dec1!)
                self.push_k(
                    NcKernelId::GdpRecur,
                    [8, 24, 1],
                    [256, 1, 1],
                    &PNcGdpRecur {
                        y: s + scratch::MIX_Y,
                        qkvgbd: s + scratch::MIX_QKVGBD,
                        conv_q_w: w + b.q_conv1d,
                        conv_k_w: w + b.k_conv1d,
                        conv_v_w: w + b.v_conv1d,
                        a_log: w + b.a_log,
                        dt_bias: w + b.dt_bias,
                        state_base: st_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    true,
                )?;
            }
            self.push_k(
                NcKernelId::GdpGatedNorm,
                [24, max_b, 1],
                [32, 1, 1],
                &PNcGdpGatedNorm {
                    y: s + scratch::MIX_Y,
                    o_norm: w + b.o_norm,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    out_q_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                    out_q_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                },
                true,
            )?;
            self.push_nvfp4_linear(
                lin_mode,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::MIX_Y,
                self.block_wo_nvfp4[bi],
                HIDDEN_SIZE as u32,
                1536,
                0,
                false,
                true,
            )?;
        } else {
            debug_assert_eq!(b.mixer_kind, MIXER_DSA);
            let (kv_base, ik_base, ik_sc_base) = self.dsa_layer_bases_slot0(b.mixer_idx);
            if lin_mode == LinearMode::Gemm {
                // Wave A1 (2-way parallel; X_MXFP4 is already ready from fused WideWriteReadNorm!):
                // idx_wk(X_BUF->IDX_KW) // idx_q_norm(X_BUF->IDX_TMP)
                self.push_bf16_linear_w(
                    lin_mode,
                    max_b,
                    s + scratch::IDX_KW,
                    s + scratch::X_BUF,
                    w + b.idx_wk,
                    DSA_IDX_KW_DIM as u32,
                    HIDDEN_SIZE as u32,
                    false,
                )?;
                self.push_k(
                    NcKernelId::LayerNorm,
                    [max_b, 1, 1],
                    [128, 1, 1],
                    &PNcLayerNorm {
                        out: s + scratch::IDX_TMP,
                        x: s + scratch::X_BUF,
                        w: w + b.idx_q_norm_w,
                        b: w + b.idx_q_norm_b,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        dim: HIDDEN_SIZE as u32,
                        x_stride: HIDDEN_SIZE as u32,
                    },
                    true,
                )?;
                // Wave A2 (2-way parallel): Nvfp4Gemm(w_qkv) // idx_k_norm(IDX_KW->IDX_IK)
                self.push_nvfp4_linear(
                    lin_mode,
                    max_b,
                    s + scratch::MIX_QKVGBD,
                    s + scratch::X_BUF,
                    self.block_wq_nvfp4[bi],
                    DSA_QKV_DIM as u32,
                    HIDDEN_SIZE as u32,
                    0,
                    false,
                    false,
                )?;
                self.push_k(
                    NcKernelId::LayerNorm,
                    [max_b, 1, 1],
                    [128, 1, 1],
                    &PNcLayerNorm {
                        out: s + scratch::IDX_IK,
                        x: s + scratch::IDX_KW,
                        w: w + b.idx_k_norm_w,
                        b: w + b.idx_k_norm_b,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        dim: 128,
                        x_stride: DSA_IDX_KW_DIM as u32,
                    },
                    true,
                )?;
                // Wave A3 (2-way parallel): DsaStoreFp8 // QuantMxfp8(IDX_TMP)
                if multi_slot {
                    self.push_k(
                        NcKernelId::MbDsaStoreFp8,
                        [max_b, 1, 1],
                        [160, 1, 1],
                        &PNcMbDsaStoreFp8 {
                            qkv: s + scratch::MIX_QKVGBD,
                            ik: s + scratch::IDX_IK,
                            kv_layer_base: kv_base,
                            ik_layer_base: ik_base,
                            ik_sc_layer_base: ik_sc_base,
                            slot_stride: self.dsa_slot_bytes,
                            slot_ids_ptr: s + scratch::SCALAR_SLOT_IDS,
                            slot_pos_ptr: s + scratch::SCALAR_SLOT_POS,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                        },
                        false,
                    )?;
                } else {
                    self.push_k(
                        NcKernelId::DsaStoreFp8,
                        [max_b, 1, 1],
                        [160, 1, 1],
                        &PNcDsaStoreFp8 {
                            qkv: s + scratch::MIX_QKVGBD,
                            ik: s + scratch::IDX_IK,
                            kv_layer_base: kv_base,
                            ik_layer_base: ik_base,
                            ik_sc_layer_base: ik_sc_base,
                            active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                            slot_stride: self.dsa_slot_bytes,
                            pos_ptr: s + scratch::SCALAR_POS,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            aux_zero_buf: if max_b < 64 {
                                s + scratch::IDX_SCORES + 0x0200_0000
                            } else {
                                (s + scratch::IDX_SCORES) | 1
                            },
                        },
                        false,
                    )?;
                }
                self.push_k(
                    NcKernelId::QuantMxfp8,
                    [(HIDDEN_SIZE as u32).div_ceil(128), max_b, 1],
                    [128, 1, 1],
                    &PNcQuantMxfp8 {
                        out_data: s + scratch::X_MXFP8_DATA,
                        out_scales: s + scratch::X_MXFP8_SCALES,
                        x: s + scratch::IDX_TMP,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        k_in: HIDDEN_SIZE as u32,
                        x_stride: HIDDEN_SIZE as u32,
                        x_col_off: 0,
                        _pad: 0,
                    },
                    true,
                )?;
                self.push_mxfp8_linear(
                    lin_mode,
                    max_b,
                    s + scratch::IDX_IQ,
                    s + scratch::IDX_TMP,
                    w + b.idx_wq_b,
                    512,
                    HIDDEN_SIZE as u32,
                    false,
                )?;
            } else {
                // Decode1 / Multi4: 5 serial pre-attention kernels -> 2 parallel waves (NVFP4 w_qkv)!
                if lin_mode == LinearMode::Decode1 {
                    // Wave A: idx_wk(X_BUF->IDX_KW) // idx_q_norm(X_BUF->IDX_TMP) // w_qkv(NVFP4)
                    self.push_bf16_linear_w(
                        lin_mode,
                        max_b,
                        s + scratch::IDX_KW,
                        s + scratch::X_BUF,
                        w + b.idx_wk,
                        DSA_IDX_KW_DIM as u32,
                        HIDDEN_SIZE as u32,
                        false,
                    )?;
                    self.push_k(
                        NcKernelId::LayerNorm,
                        [max_b, 1, 1],
                        [128, 1, 1],
                        &PNcLayerNorm {
                            out: s + scratch::IDX_TMP,
                            x: s + scratch::X_BUF,
                            w: w + b.idx_q_norm_w,
                            b: w + b.idx_q_norm_b,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            dim: HIDDEN_SIZE as u32,
                            x_stride: HIDDEN_SIZE as u32,
                        },
                        false,
                    )?;
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::MIX_QKVGBD,
                        s + scratch::X_BUF,
                        self.block_wq_nvfp4[bi],
                        DSA_QKV_DIM as u32,
                        HIDDEN_SIZE as u32,
                        0,
                        false,
                        true,
                    )?;
                    // Wave B: idx_k_norm(IDX_KW->IDX_IK) // idx_wq_b(IDX_TMP->IDX_IQ)
                    self.push_k(
                        NcKernelId::LayerNorm,
                        [max_b, 1, 1],
                        [128, 1, 1],
                        &PNcLayerNorm {
                            out: s + scratch::IDX_IK,
                            x: s + scratch::IDX_KW,
                            w: w + b.idx_k_norm_w,
                            b: w + b.idx_k_norm_b,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            dim: 128,
                            x_stride: DSA_IDX_KW_DIM as u32,
                        },
                        false,
                    )?;
                    self.push_mxfp8_linear(
                        lin_mode,
                        max_b,
                        s + scratch::IDX_IQ,
                        s + scratch::IDX_TMP,
                        w + b.idx_wq_b,
                        512,
                        HIDDEN_SIZE as u32,
                        false,
                    )?;
                } else {
                    // Multi4: Wave A1 = idx_wk // idx_q_norm (X_MXFP4 is already ready from fused WideWriteReadNorm!)
                    self.push_bf16_linear_w(
                        lin_mode,
                        max_b,
                        s + scratch::IDX_KW,
                        s + scratch::X_BUF,
                        w + b.idx_wk,
                        DSA_IDX_KW_DIM as u32,
                        HIDDEN_SIZE as u32,
                        false,
                    )?;
                    self.push_k(
                        NcKernelId::LayerNorm,
                        [max_b, 1, 1],
                        [128, 1, 1],
                        &PNcLayerNorm {
                            out: s + scratch::IDX_TMP,
                            x: s + scratch::X_BUF,
                            w: w + b.idx_q_norm_w,
                            b: w + b.idx_q_norm_b,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            dim: HIDDEN_SIZE as u32,
                            x_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    // Wave A2: Nvfp4GemmN32(w_qkv) // idx_k_norm // idx_wq_b
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::MIX_QKVGBD,
                        s + scratch::X_BUF,
                        self.block_wq_nvfp4[bi],
                        DSA_QKV_DIM as u32,
                        HIDDEN_SIZE as u32,
                        0,
                        false,
                        false,
                    )?;
                    self.push_k(
                        NcKernelId::LayerNorm,
                        [max_b, 1, 1],
                        [128, 1, 1],
                        &PNcLayerNorm {
                            out: s + scratch::IDX_IK,
                            x: s + scratch::IDX_KW,
                            w: w + b.idx_k_norm_w,
                            b: w + b.idx_k_norm_b,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            dim: 128,
                            x_stride: DSA_IDX_KW_DIM as u32,
                        },
                        false,
                    )?;
                    self.push_mxfp8_linear(
                        lin_mode,
                        max_b,
                        s + scratch::IDX_IQ,
                        s + scratch::IDX_TMP,
                        w + b.idx_wq_b,
                        512,
                        HIDDEN_SIZE as u32,
                        false,
                    )?;
                }
                if multi_slot {
                    self.push_k(
                        NcKernelId::MbDsaStoreFp8,
                        [max_b, 1, 1],
                        [160, 1, 1],
                        &PNcMbDsaStoreFp8 {
                            qkv: s + scratch::MIX_QKVGBD,
                            ik: s + scratch::IDX_IK,
                            kv_layer_base: kv_base,
                            ik_layer_base: ik_base,
                            ik_sc_layer_base: ik_sc_base,
                            slot_stride: self.dsa_slot_bytes,
                            slot_ids_ptr: s + scratch::SCALAR_SLOT_IDS,
                            slot_pos_ptr: s + scratch::SCALAR_SLOT_POS,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                        },
                        true,
                    )?;
                } else {
                    self.push_k(
                        NcKernelId::DsaStoreFp8,
                        [max_b, 1, 1],
                        [160, 1, 1],
                        &PNcDsaStoreFp8 {
                            qkv: s + scratch::MIX_QKVGBD,
                            ik: s + scratch::IDX_IK,
                            kv_layer_base: kv_base,
                            ik_layer_base: ik_base,
                            ik_sc_layer_base: ik_sc_base,
                            active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                            slot_stride: self.dsa_slot_bytes,
                            pos_ptr: s + scratch::SCALAR_POS,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            aux_zero_buf: if max_b < 64 {
                                s + scratch::IDX_SCORES + 0x0200_0000
                            } else {
                                (s + scratch::IDX_SCORES) | 1
                            },
                        },
                        true,
                    )?;
                }
            }
            let n_splits = if multi_slot {
                MQA_SPLITS_MB
            } else if snap_gdp {
                MQA_SPLITS_VERIFY
            } else if batched {
                MQA_SPLITS_PREFILL
            } else {
                MQA_SPLITS_DECODE
            };
            if multi_slot {
                self.push_k(
                    NcKernelId::MbDsaIndexScore,
                    [188, max_b, 1],
                    [128, 1, 1],
                    &PNcMbDsaIndexScore {
                        scores_out: s + scratch::IDX_SCORES,
                        iq: s + scratch::IDX_IQ,
                        idx_kw: s + scratch::IDX_KW,
                        ik_layer_base: ik_base,
                        ik_sc_layer_base: ik_sc_base,
                        slot_stride: self.dsa_slot_bytes,
                        slot_ids_ptr: s + scratch::SCALAR_SLOT_IDS,
                        slot_pos_ptr: s + scratch::SCALAR_SLOT_POS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        score_stride_ptr: s + scratch::SCALAR_SCORE_STRIDE,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::MbDsaTopk2048,
                    [max_b, 1, 1],
                    [512, 1, 1],
                    &PNcMbDsaTopk2048 {
                        topk_ids_out: s + scratch::IDX_TOPK_IDS,
                        scores_in: s + scratch::IDX_SCORES,
                        slot_pos_ptr: s + scratch::SCALAR_SLOT_POS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        score_stride_ptr: s + scratch::SCALAR_SCORE_STRIDE,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::MbDsaMqaSplitk,
                    [n_splits, max_b, 1],
                    [512, 1, 1],
                    &PNcMbDsaMqaSplitk {
                        split_out: s + scratch::MQA_SPLIT,
                        qkv: s + scratch::MIX_QKVGBD,
                        kv_layer_base: kv_base,
                        slot_stride: self.dsa_slot_bytes,
                        slot_ids_ptr: s + scratch::SCALAR_SLOT_IDS,
                        slot_pos_ptr: s + scratch::SCALAR_SLOT_POS,
                        topk_ids: s + scratch::IDX_TOPK_IDS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_splits,
                        _pad: 0,
                    },
                    true,
                )?;
            } else if max_b >= 64 {
                // 32-Query-Per-CTA x 1-Wave K-Split FP8 TC Exact 1-Pass Prof-K Top-2048:
                // - Fit strictly in 1 wave at 2 CTAs/SM on 188-SM GB202 (376 CTAs/wave -> avoids 384>376 2-wave cliff!):
                //   B=1024 -> 11x32 = 352 CTAs (1 wave); B=512 -> 23x16 = 368 CTAs (1 wave).
                // - Pass 1 (`DsaIndexTopkFused`): O(1) 8,192-key stratified sample histogram (~20 us/L, 0 kv_len slope!)
                // - Pass 2 (`DsaIndexPfEmit`): the ONLY full kv_len FP8 TC scan (25.1 KiB SMEM, 1-compare FP32 filter,
                //   exact 0.0f cap at 2048, 64-entry coalesced SMEM flush -> ~100x fewer global atomics!)
                // - Pass 3 (`DsaIndexPfTies`): exact 2-level 16-bit radix select on L2-hot candidates + exact fallback!
                let q_blocks = max_b.div_ceil(32);
                let k_splits = (376u32 / q_blocks.max(1)).clamp(1, 24);
                let idx_params = PNcDsaIndexTopkFused {
                    topk_ids_out: s + scratch::IDX_TOPK_IDS,
                    cand_buf: s + scratch::IDX_SCORES,
                    iq: s + scratch::IDX_IQ,
                    idx_kw: s + scratch::IDX_KW,
                    ik_layer_base: ik_base,
                    ik_sc_layer_base: ik_sc_base,
                    active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                    slot_stride: self.dsa_slot_bytes,
                    pos_ptr: s + scratch::SCALAR_POS,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                };
                self.push_k(
                    NcKernelId::DsaIndexTopkFused,
                    [k_splits, q_blocks, 1],
                    [256, 1, 1],
                    &idx_params,
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaIndexPfEmit,
                    [k_splits, q_blocks, 1],
                    [256, 1, 1],
                    &idx_params,
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaIndexPfTies,
                    [max_b, 1, 1],
                    [256, 1, 1],
                    &idx_params,
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaMqaGroupPf,
                    [max_b.div_ceil(2), 1, 1],
                    [128, 1, 1],
                    &PNcDsaMqaGroupPf {
                        y_out: s + scratch::MIX_Y,
                        qkv: s + scratch::MIX_QKVGBD,
                        kv_layer_base: kv_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        slot_stride: self.dsa_slot_bytes,
                        topk_ids: s + scratch::IDX_TOPK_IDS,
                        union_scratch: s + scratch::IDX_SCORES,
                        pos_ptr: s + scratch::SCALAR_POS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        out_q_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                    },
                    true,
                )?;
            } else {
                let tree_anc = if snap_gdp {
                    s + scratch::SCALAR_TREE_ANC_MASK
                } else {
                    0
                };
                // All-188-SM FP8 Tensor Core single-pass indexer (reads IK ONCE for all B <= 16)
                // + multi-CTA L2-hot 2-stage exact Top-2048!
                self.push_k(
                    NcKernelId::DsaIndexScoreBatch,
                    [376, 1, 1],
                    [128, 1, 1],
                    &PNcDsaIndexScoreBatch {
                        scores_out: s + scratch::IDX_SCORES,
                        iq: s + scratch::IDX_IQ,
                        idx_kw: s + scratch::IDX_KW,
                        ik_layer_base: ik_base,
                        ik_sc_layer_base: ik_sc_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        slot_stride: self.dsa_slot_bytes,
                        pos_ptr: s + scratch::SCALAR_POS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        score_stride_ptr: s + scratch::SCALAR_SCORE_STRIDE,
                        tree_anc_ptr: tree_anc,
                    },
                    true,
                )?;
                let topk_n_blk = if max_b <= 4 { 48u32 } else { 16u32 };
                self.push_k(
                    NcKernelId::DsaTopk2048Batch,
                    [topk_n_blk, max_b, 1],
                    [256, 1, 1],
                    &PNcDsaTopk2048Batch {
                        topk_ids_out: s + scratch::IDX_TOPK_IDS,
                        scores_in: s + scratch::IDX_SCORES,
                        pos_ptr: s + scratch::SCALAR_POS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        score_stride_ptr: s + scratch::SCALAR_SCORE_STRIDE,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaTopk2048Ties,
                    [max_b, 1, 1],
                    [256, 1, 1],
                    &PNcDsaTopk2048Batch {
                        topk_ids_out: s + scratch::IDX_TOPK_IDS,
                        scores_in: s + scratch::IDX_SCORES,
                        pos_ptr: s + scratch::SCALAR_POS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        score_stride_ptr: s + scratch::SCALAR_SCORE_STRIDE,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaMqaSplitk,
                    [n_splits, max_b, 1],
                    [512, 1, 1],
                    &PNcDsaMqaSplitk {
                        split_out: s + scratch::MQA_SPLIT,
                        qkv: s + scratch::MIX_QKVGBD,
                        kv_layer_base: kv_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        slot_stride: self.dsa_slot_bytes,
                        topk_ids: s + scratch::IDX_TOPK_IDS,
                        pos_ptr: s + scratch::SCALAR_POS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        tree_anc_ptr: tree_anc,
                        n_splits,
                        _pad: 0,
                    },
                    true,
                )?;
            }
            if multi_slot || max_b < 64 {
                self.push_k(
                    NcKernelId::DsaMqaReduce,
                    [16, max_b, 1],
                    [256, 1, 1],
                    &PNcDsaMqaReduce {
                        y_out: s + scratch::MIX_Y,
                        split_in: s + scratch::MQA_SPLIT,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_splits,
                        _pad: 0,
                        out_q_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                    },
                    true,
                )?;
            }
            self.push_nvfp4_linear(
                lin_mode,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::MIX_Y,
                self.block_wo_nvfp4[bi],
                HIDDEN_SIZE as u32,
                4096,
                0,
                false,
                true,
            )?;
        }

        // Write mixer output into 3-stream wide residual, fused with FFN read (+ inline NVFP4 when batched)
        // or next block's mixer(+shortcut) / final readout (when FFN_NONE).
        if b.ffn_kind == FFN_DENSE || b.ffn_kind == FFN_MOE {
            self.push_k(
                NcKernelId::WideWriteReadNorm,
                [max_b, 1, 1],
                [256, 1, 1],
                &PNcWideWriteReadNorm {
                    streams: s + scratch::STREAMS,
                    write_logit: w + b.mixer_write_logit,
                    retention_logit: w + b.mixer_retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra: 0,
                    out_x0: s + scratch::X_BUF,
                    read_logit0: w + b.ffn_read_logit,
                    norm_w0: w + b.ffn_norm,
                    out_x1_or_raw: 0,
                    read_logit1: 0,
                    norm_w1: 0,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    mode: 0,
                    q0_sc_off: (scratch::X_MXFP4_SCALES - scratch::X_MXFP4_DATA) as u32,
                    out_q0_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                    out_q1_data: 0,
                },
                true,
            )?;
        } else {
            self.push_block_end_write(
                hdr,
                b.mixer_write_logit,
                b.mixer_retention_logit,
                0,
                post_write,
                max_b,
                batched,
            )?;
        }

        // 3. FFN (Dense NVFP4 or Shared NVFP4 + Shortcut MXFP4 MoE; X_BUF + X_MXFP4 are already ready!)
        if b.ffn_kind == FFN_DENSE {
            self.push_nvfp4_linear_act(
                lin_mode,
                max_b,
                s + scratch::FFN_HIDDEN,
                s + scratch::X_BUF,
                self.block_ffn_w1_nvfp4[bi],
                DENSE_INTER as u32,
                HIDDEN_SIZE as u32,
                DENSE_INTER as u32,
                false,
                true,
                true,
            )?;
            self.push_nvfp4_linear(
                lin_mode,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::FFN_HIDDEN,
                self.block_ffn_w2_nvfp4[bi],
                HIDDEN_SIZE as u32,
                DENSE_INTER as u32,
                HIDDEN_SIZE as u32,
                true,
                true,
            )?;
            self.push_block_end_write(
                hdr,
                b.ffn_write_logit,
                b.ffn_retention_logit,
                0,
                post_write,
                max_b,
                batched,
            )?;
        } else if b.ffn_kind == FFN_MOE {
            // Shortcut MoE (reads pre-mixer SKIP_BUF) is 100% data-independent from Shared FFN
            // (reads post-mixer X_BUF, already produced by fused mixer WideWriteReadNorm!) until final WideWrite.
            match lin_mode {
                LinearMode::Decode1 => {
                    // Wave 1 (160 CTAs = 1 wave): exact BF16 router(512) // NVFP4 down_proj(768)
                    self.push_k(
                        NcKernelId::Bf16TailStrided,
                        [(NUM_EXPERTS as u32).div_ceil(8), max_b, 1],
                        [256, 1, 1],
                        &PNcBf16TailStrided {
                            out: s + scratch::ROUTER_DOWN,
                            x: s + scratch::SKIP_BUF,
                            w: w + b.router_w,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out: NUM_EXPERTS as u32,
                            k_in: HIDDEN_SIZE as u32,
                            out_stride: MOE_ROUTER_DOWN_DIM as u32,
                            out_col_off: 0,
                        },
                        false,
                    )?;
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTER_DOWN + ((NUM_EXPERTS as u64) * 4),
                        s + scratch::SKIP_BUF,
                        self.block_down_nvfp4[bi],
                        EXPERT_LATENT as u32,
                        HIDDEN_SIZE as u32,
                        MOE_ROUTER_DOWN_DIM as u32,
                        false,
                        true,
                    )?;
                    // Wave 2: MoeRouterTopk10(1 CTA) // shared ffn_w1(NVFP4 + fused relu2)
                    self.push_k(
                        NcKernelId::MoeRouterTopk10,
                        [max_b, 1, 1],
                        [32, 1, 1],
                        &PNcMoeRouter {
                            router_down: s + scratch::ROUTER_DOWN,
                            bias: w + b.router_bias,
                            ids_out: s + scratch::TOP_IDS,
                            weights_out: s + scratch::TOP_WEIGHTS,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            routed_scale: hdr.routed_scale,
                            _pad: 0,
                            gsp_layer: self.block_ace_gsp[bi],
                            ace_thresh_ptr: s + scratch::SCALAR_ACE_THRESH,
                        },
                        false,
                    )?;
                    if hdr.has_mxcode_experts() {
                        self.push_k(
                            NcKernelId::QuantMxfp4,
                            [(EXPERT_LATENT as u32).div_ceil(128), max_b, 1],
                            [128, 1, 1],
                            &PNcQuantMxfp4 {
                                out_data: s + scratch::MOE_X_MXFP4_DATA,
                                out_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                x: s + scratch::ROUTER_DOWN,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                k_in: EXPERT_LATENT as u32,
                                x_stride: MOE_ROUTER_DOWN_DIM as u32,
                                x_col_off: NUM_EXPERTS as u32,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::FFN_HIDDEN,
                        s + scratch::X_BUF,
                        self.block_ffn_w1_nvfp4[bi],
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        false,
                        true,
                        true,
                    )?;
                    // Wave 3: shared ffn_w2(NVFP4) // MoeMxfp4UpDecode (320 CTAs, 1.6 KiB smem, 6 CTAs/SM!)
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::UPDATE_BUF,
                        s + scratch::FFN_HIDDEN,
                        self.block_ffn_w2_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        false,
                        false,
                        false,
                    )?;
                    if hdr.has_rco_experts() {
                        let up_k = NcKernelId::moe_rco_up_m8(b.w1_rco_qtype())
                            .ok_or(ExecError::MissingStaticInfo)?;
                        let dn_k = NcKernelId::moe_rco_down_m8(b.w2_rco_qtype())
                            .ok_or(ExecError::MissingStaticInfo)?;
                        let exp_stride = b.rco_expert_stride();
                        let tables_va = w + hdr.rco_tables_off();
                        self.push_k(
                            up_k,
                            [32, 10, 1],
                            [128, 1, 1],
                            &PNcMoeRcoUp {
                                mid_bf16: s + scratch::MOE_MID_BF16,
                                x_in: s + scratch::ROUTER_DOWN,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_tok: s + scratch::TOP_IDS,
                                csr_dst: 0,
                                tile_meta: 0,
                                tile_off: 0,
                                num_tiles: 0,
                                expert_stride: exp_stride,
                                x_stride: MOE_ROUTER_DOWN_DIM as u32,
                                x_col_off: NUM_EXPERTS as u32,
                                qtype: b.w1_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            dn_k,
                            [24, 10, 1],
                            [128, 1, 1],
                            &PNcMoeRcoDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_bf16: s + scratch::MOE_MID_BF16,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_dst: s + scratch::TOP_IDS,
                                tile_meta: 0,
                                tile_off: 0,
                                num_tiles: 0,
                                expert_stride: exp_stride,
                                w2_off: b.rco_w1_bytes(),
                                qtype: b.w2_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else if hdr.has_mxcode_experts() {
                        if !mxcode_cfg::is_valid(b.w1_mxcode_cfg()) || !mxcode_cfg::is_valid(b.w2_mxcode_cfg()) {
                            return Err(ExecError::MissingStaticInfo);
                        }
                        let exp_stride = b.mxcode_expert_stride();
                        self.push_k(
                            NcKernelId::MoeMxcodeUpTcM8,
                            [(EXPERT_INTER as u32) / 64, 10, 1],
                            [128, 1, 1],
                            &PNcMoeMxcodeUp {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::TOP_IDS,
                                csr_dst: 0,
                                tile_meta: 0,
                                tile_off: 0,
                                num_tiles: 0,
                                expert_stride: exp_stride,
                                cfg: b.w1_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            NcKernelId::MoeMxcodeDownTcM8,
                            [(EXPERT_LATENT as u32) / 32, 10, 1],
                            [64, 1, 1],
                            &PNcMoeMxcodeDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_data: s + scratch::MOE_MID_MXFP4,
                                mid_scales: s + scratch::MOE_MID_SCALES,
                                experts_base: w + b.experts_off,
                                csr_dst: s + scratch::TOP_IDS,
                                tile_meta: 0,
                                tile_off: 0,
                                num_tiles: 0,
                                expert_stride: exp_stride,
                                w2_off: b.mxcode_w1_bytes(),
                                cfg: b.w2_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else {
                        self.push_k(
                            NcKernelId::MoeMxfp4UpDecode,
                            [32, 10, 1],
                            [256, 1, 1],
                            &PNcMoeMxfp4Decode {
                                out: s + scratch::MOE_MID_BF16,
                                x: s + scratch::ROUTER_DOWN,
                                experts_base: w + b.experts_off,
                                top_ids: s + scratch::TOP_IDS,
                                x_col_off: NUM_EXPERTS as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            NcKernelId::MoeMxfp4DownDecode,
                            [48, 10, 1],
                            [128, 1, 1],
                            &PNcMoeMxfp4Decode {
                                out: s + scratch::MOE_PARTIAL,
                                x: s + scratch::MOE_MID_BF16,
                                experts_base: w + b.experts_off,
                                top_ids: s + scratch::TOP_IDS,
                                x_col_off: 0,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                    self.push_k(
                        NcKernelId::MoeMixNormBatch,
                        [max_b, 1, 1],
                        [256, 1, 1],
                        &PNcMoeMixNormBatch {
                            out_normed: s + scratch::NORMED_BUF,
                            partial: s + scratch::MOE_PARTIAL,
                            top_weights: s + scratch::TOP_WEIGHTS,
                            latent_norm: w + b.latent_norm,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            out_q_data: 0,
                            out_q_scales: 0,
                        },
                        true,
                    )?;
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTED_BUF,
                        s + scratch::NORMED_BUF,
                        self.block_up_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_LATENT as u32,
                        0,
                        false,
                        true,
                    )?;
                }
                LinearMode::Multi4 => {
                    // Both SKIP_BUF (+ SKIP_MXFP4) and X_BUF (+ X_MXFP4) are ALREADY ready from fused WideWriteReadNorm!
                    // Wave 1 (3-way parallel): router(BF16) // down_proj(N16) // shared_w1(N16 + relu2) (-1 serial barrier/layer!)
                    self.push_k(
                        NcKernelId::Bf16TailStrided,
                        [(NUM_EXPERTS as u32).div_ceil(8), max_b, 1],
                        [256, 1, 1],
                        &PNcBf16TailStrided {
                            out: s + scratch::ROUTER_DOWN,
                            x: s + scratch::SKIP_BUF,
                            w: w + b.router_w,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out: NUM_EXPERTS as u32,
                            k_in: HIDDEN_SIZE as u32,
                            out_stride: MOE_ROUTER_DOWN_DIM as u32,
                            out_col_off: 0,
                        },
                        false,
                    )?;
                    {
                        let down_w = self.block_down_nvfp4[bi];
                        let down_scales =
                            down_w + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
                        self.push_k(
                            NcKernelId::Nvfp4GemmN16,
                            [(EXPERT_LATENT as u32).div_ceil(16), 1, 1],
                            [64, 1, 1],
                            &PNcMxfp4Gemm {
                                out: s + scratch::ROUTER_DOWN + ((NUM_EXPERTS as u64) * 4),
                                x_data: s + scratch::SKIP_MXFP4_DATA,
                                x_scales: s + scratch::SKIP_MXFP4_SCALES,
                                w_data: down_w,
                                w_scales: down_scales,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                n_out: EXPERT_LATENT as u32,
                                k_in: HIDDEN_SIZE as u32,
                                out_stride: MOE_ROUTER_DOWN_DIM as u32,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::FFN_HIDDEN,
                        s + scratch::X_BUF,
                        self.block_ffn_w1_nvfp4[bi],
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        false,
                        true,
                        true,
                    )?;
                    // Wave 2 (3-way parallel): MoeRouterTopk10 // QuantMxfp4 // QuantNvfp4
                    self.push_k(
                        NcKernelId::MoeRouterTopk10,
                        [max_b, 1, 1],
                        [32, 1, 1],
                        &PNcMoeRouter {
                            router_down: s + scratch::ROUTER_DOWN,
                            bias: w + b.router_bias,
                            ids_out: s + scratch::TOP_IDS,
                            weights_out: s + scratch::TOP_WEIGHTS,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            routed_scale: hdr.routed_scale,
                            _pad: 0,
                            gsp_layer: self.block_ace_gsp[bi],
                            ace_thresh_ptr: s + scratch::SCALAR_ACE_THRESH,
                        },
                        false,
                    )?;
                    if !hdr.has_rco_experts() {
                        self.push_k(
                            NcKernelId::QuantMxfp4,
                            [(EXPERT_LATENT as u32).div_ceil(128), max_b, 1],
                            [128, 1, 1],
                            &PNcQuantMxfp4 {
                                out_data: s + scratch::MOE_X_MXFP4_DATA,
                                out_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                x: s + scratch::ROUTER_DOWN,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                k_in: EXPERT_LATENT as u32,
                                x_stride: MOE_ROUTER_DOWN_DIM as u32,
                                x_col_off: NUM_EXPERTS as u32,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_k(
                        NcKernelId::QuantNvfp4,
                        [(EXPERT_INTER as u32).div_ceil(128), max_b, 1],
                        [128, 1, 1],
                        &PNcQuantMxfp4 {
                            out_data: s + scratch::X_MXFP4_DATA,
                            out_scales: s + scratch::X_MXFP4_SCALES,
                            x: s + scratch::FFN_HIDDEN,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            k_in: EXPERT_INTER as u32,
                            x_stride: EXPERT_INTER as u32,
                            x_col_off: 0,
                            _pad: 0,
                        },
                        true,
                    )?;
                    // Wave 3 (2-way parallel): MoeGroupTiles (+ CoPrune) // shared_w2(N16)
                    // (hides 100% of single-CTA MoeGroupTiles latency behind shared_w2 & frees MoeUp from contention!)
                    self.push_k(
                        NcKernelId::MoeGroupTiles,
                        [1, 1, 1],
                        [512, 1, 1],
                        &PNcMoeGroupTiles {
                            top_ids: s + scratch::TOP_IDS,
                            csr_offsets: s + scratch::CSR_OFFSETS,
                            csr_tok: s + scratch::CSR_TOK,
                            csr_dst: s + scratch::CSR_DST,
                            tile_meta: s + scratch::CSR_TILE_META,
                            tile_off: s + scratch::CSR_TILE_OFF,
                            num_tiles: s + scratch::CSR_NUM_TILES,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            top_weights: s + scratch::TOP_WEIGHTS,
                            coprune_cfg_ptr: if snap_gdp { s + scratch::SCALAR_COPRUNE_CFG } else { 0 },
                            anchor_mask: if multi_slot { u32::MAX } else { 0x01 },
                            _pad: 0,
                        },
                        false,
                    )?;
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::UPDATE_BUF,
                        s + scratch::FFN_HIDDEN,
                        self.block_ffn_w2_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        false,
                        false,
                        true,
                    )?;
                    // Wave 4: MoeUp (RCO or 6-CTA/SM MXFP4) solo on full GDDR7 BW!
                    let max_tiles: u32 = ((max_b * 10).min(NUM_EXPERTS as u32)) + (max_b * 10).div_ceil(32);
                    if hdr.has_rco_experts() {
                        let up_k = NcKernelId::moe_rco_up_m8(b.w1_rco_qtype())
                            .ok_or(ExecError::MissingStaticInfo)?;
                        let dn_k = NcKernelId::moe_rco_down_m8(b.w2_rco_qtype())
                            .ok_or(ExecError::MissingStaticInfo)?;
                        let exp_stride = b.rco_expert_stride();
                        let tables_va = w + hdr.rco_tables_off();
                        self.push_k(
                            up_k,
                            [32, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeRcoUp {
                                mid_bf16: s + scratch::MOE_MID_BF16,
                                x_in: s + scratch::ROUTER_DOWN,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                x_stride: MOE_ROUTER_DOWN_DIM as u32,
                                x_col_off: NUM_EXPERTS as u32,
                                qtype: b.w1_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            dn_k,
                            [24, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeRcoDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_bf16: s + scratch::MOE_MID_BF16,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                w2_off: b.rco_w1_bytes(),
                                qtype: b.w2_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else if hdr.has_mxcode_experts() {
                        if !mxcode_cfg::is_valid(b.w1_mxcode_cfg()) || !mxcode_cfg::is_valid(b.w2_mxcode_cfg()) {
                            return Err(ExecError::MissingStaticInfo);
                        }
                        let exp_stride = b.mxcode_expert_stride();
                        self.push_k(
                            NcKernelId::MoeMxcodeUpTcM8,
                            [(EXPERT_INTER as u32) / 64, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeMxcodeUp {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                cfg: b.w1_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            NcKernelId::MoeMxcodeDownTcM8,
                            [(EXPERT_LATENT as u32) / 32, max_tiles, 1],
                            [64, 1, 1],
                            &PNcMoeMxcodeDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_data: s + scratch::MOE_MID_MXFP4,
                                mid_scales: s + scratch::MOE_MID_SCALES,
                                experts_base: w + b.experts_off,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                w2_off: b.mxcode_w1_bytes(),
                                cfg: b.w2_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else {
                        self.push_k(
                            NcKernelId::MoeMxfp4UpTcM8,
                            [(EXPERT_INTER as u32) / 64, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeMxfp4UpTc {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                            },
                            true,
                        )?;
                        // Wave 4: MoeMxfp4DownTcM8
                        self.push_k(
                            NcKernelId::MoeMxfp4DownTcM8,
                            [(EXPERT_LATENT as u32) / 32, max_tiles, 1],
                            [64, 1, 1],
                            &PNcMoeMxfp4DownTc {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_data: s + scratch::MOE_MID_MXFP4,
                                mid_scales: s + scratch::MOE_MID_SCALES,
                                experts_base: w + b.experts_off,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                            },
                            true,
                        )?;
                    }
                    // Wave 5: MoeMixNormBatch with fused inline NVFP4 quant -> X_MXFP4 (-28 barriers!)
                    self.push_k(
                        NcKernelId::MoeMixNormBatch,
                        [max_b, 1, 1],
                        [256, 1, 1],
                        &PNcMoeMixNormBatch {
                            out_normed: s + scratch::NORMED_BUF,
                            partial: s + scratch::MOE_PARTIAL,
                            top_weights: s + scratch::TOP_WEIGHTS,
                            latent_norm: w + b.latent_norm,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            out_q_data: s + scratch::X_MXFP4_DATA,
                            out_q_scales: s + scratch::X_MXFP4_SCALES,
                        },
                        true,
                    )?;
                    // Wave 6: NVFP4 up_proj (3072 x 768, X_MXFP4 already ready!)
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTED_BUF,
                        s + scratch::NORMED_BUF,
                        self.block_up_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_LATENT as u32,
                        0,
                        false,
                        true,
                    )?;
                }
                LinearMode::Gemm => {
                    // Both MOE_X_MXFP4 (SKIP_BUF) and X_MXFP4 (X_BUF) are ALREADY ready from fused WideWriteReadNorm!
                    // Wave 1 (3-way parallel): exact BF16 router(512) // NVFP4 down_proj(768) // shared ffn_w1(+relu2)
                    self.push_bf16_linear_w(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTER_DOWN,
                        s + scratch::SKIP_BUF,
                        w + b.router_w,
                        NUM_EXPERTS as u32,
                        HIDDEN_SIZE as u32,
                        false,
                    )?;
                    {
                        let down_w = self.block_down_nvfp4[bi];
                        let down_scales =
                            down_w + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
                        self.push_k(
                            NcKernelId::Nvfp4Gemm,
                            [(EXPERT_LATENT as u32).div_ceil(64), max_b.div_ceil(32), 1],
                            [128, 1, 1],
                            &PNcMxfp4Gemm {
                                out: s + scratch::NORMED_BUF,
                                x_data: s + scratch::SKIP_MXFP4_DATA,
                                x_scales: s + scratch::SKIP_MXFP4_SCALES,
                                w_data: down_w,
                                w_scales: down_scales,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                n_out: EXPERT_LATENT as u32,
                                k_in: HIDDEN_SIZE as u32,
                                out_stride: EXPERT_LATENT as u32,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::FFN_HIDDEN,
                        s + scratch::X_BUF,
                        self.block_ffn_w1_nvfp4[bi],
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        false,
                        true,
                        true,
                    )?;
                    // Wave 2 (3-way parallel): MoeRouterTopk10(stride=512) // QuantMxfp4(NORMED_BUF->MOE_X_MXFP4) // QuantNvfp4(FFN_HIDDEN->X_MXFP4)
                    self.push_k(
                        NcKernelId::MoeRouterTopk10,
                        [max_b, 1, 1],
                        [32, 1, 1],
                        &PNcMoeRouter {
                            router_down: s + scratch::ROUTER_DOWN,
                            bias: w + b.router_bias,
                            ids_out: s + scratch::TOP_IDS,
                            weights_out: s + scratch::TOP_WEIGHTS,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            routed_scale: hdr.routed_scale,
                            _pad: NUM_EXPERTS as u32,
                            gsp_layer: self.block_ace_gsp[bi],
                            ace_thresh_ptr: s + scratch::SCALAR_ACE_THRESH,
                        },
                        false,
                    )?;
                    if !hdr.has_rco_experts() {
                        self.push_k(
                            NcKernelId::QuantMxfp4,
                            [(EXPERT_LATENT as u32).div_ceil(128), max_b, 1],
                            [128, 1, 1],
                            &PNcQuantMxfp4 {
                                out_data: s + scratch::MOE_X_MXFP4_DATA,
                                out_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                x: s + scratch::NORMED_BUF,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                k_in: EXPERT_LATENT as u32,
                                x_stride: EXPERT_LATENT as u32,
                                x_col_off: 0,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_k(
                        NcKernelId::QuantNvfp4,
                        [(EXPERT_INTER as u32).div_ceil(128), max_b, 1],
                        [128, 1, 1],
                        &PNcQuantMxfp4 {
                            out_data: s + scratch::X_MXFP4_DATA,
                            out_scales: s + scratch::X_MXFP4_SCALES,
                            x: s + scratch::FFN_HIDDEN,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            k_in: EXPERT_INTER as u32,
                            x_stride: EXPERT_INTER as u32,
                            x_col_off: 0,
                            _pad: 0,
                        },
                        true,
                    )?;
                    // Wave 3 (2-way parallel): MoeGroupTiles // shared ffn_w2(Nvfp4GemmPf)
                    self.push_k(
                        NcKernelId::MoeGroupTiles,
                        [1, 1, 1],
                        [512, 1, 1],
                        &PNcMoeGroupTiles {
                            top_ids: s + scratch::TOP_IDS,
                            csr_offsets: s + scratch::CSR_OFFSETS,
                            csr_tok: s + scratch::CSR_TOK,
                            csr_dst: s + scratch::CSR_DST,
                            tile_meta: s + scratch::CSR_TILE_META,
                            tile_off: s + scratch::CSR_TILE_OFF,
                            num_tiles: s + scratch::CSR_NUM_TILES,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            top_weights: if snap_gdp { s + scratch::TOP_WEIGHTS } else { 0 },
                            coprune_cfg_ptr: if snap_gdp { s + scratch::SCALAR_COPRUNE_CFG } else { 0 },
                            anchor_mask: if multi_slot { u32::MAX } else if snap_gdp { 0x01 } else { 0 },
                            _pad: 0,
                        },
                        false,
                    )?;
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::UPDATE_BUF,
                        s + scratch::FFN_HIDDEN,
                        self.block_ffn_w2_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        false,
                        false,
                        true,
                    )?;
                    // Wave 4 & 5: MoE Up + Down (CHNC3RCO BF16 TC or MXFP4 TC)
                    let max_tiles: u32 = ((max_b * 10).min(NUM_EXPERTS as u32)) + (max_b * 10).div_ceil(32);
                    if hdr.has_rco_experts() {
                        let exp_stride = b.rco_expert_stride();
                        let tables_va = w + hdr.rco_tables_off();
                        // IDX_SCORES (256 MiB) is 100% dead during FFN/MoE -> holds [10240, 4096] BF16 (80 MiB)!
                        self.push_k(
                            NcKernelId::MoeRcoUpPf,
                            [(EXPERT_INTER as u32) / 64, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeRcoUp {
                                mid_bf16: s + scratch::IDX_SCORES,
                                x_in: s + scratch::NORMED_BUF,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                x_stride: EXPERT_LATENT as u32,
                                x_col_off: 0,
                                qtype: b.w1_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            NcKernelId::MoeRcoDownPf,
                            [(EXPERT_LATENT as u32) / 64, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeRcoDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_bf16: s + scratch::IDX_SCORES,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                w2_off: b.rco_w1_bytes(),
                                qtype: b.w2_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else if hdr.has_mxcode_experts() {
                        if !mxcode_cfg::is_valid(b.w1_mxcode_cfg()) || !mxcode_cfg::is_valid(b.w2_mxcode_cfg()) {
                            return Err(ExecError::MissingStaticInfo);
                        }
                        let exp_stride = b.mxcode_expert_stride();
                        self.push_k(
                            NcKernelId::MoeMxcodeUpTc,
                            [(EXPERT_INTER as u32) / 128, max_tiles, 1],
                            [256, 1, 1],
                            &PNcMoeMxcodeUp {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                cfg: b.w1_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            NcKernelId::MoeMxcodeDownTc,
                            [(EXPERT_LATENT as u32) / 128, max_tiles, 1],
                            [256, 1, 1],
                            &PNcMoeMxcodeDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_data: s + scratch::MOE_MID_MXFP4,
                                mid_scales: s + scratch::MOE_MID_SCALES,
                                experts_base: w + b.experts_off,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                w2_off: b.mxcode_w1_bytes(),
                                cfg: b.w2_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else {
                        self.push_k(
                            NcKernelId::MoeMxfp4UpTc,
                            [(EXPERT_INTER as u32) / 128, max_tiles, 1],
                            [256, 1, 1],
                            &PNcMoeMxfp4UpTc {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                            },
                            true,
                        )?;
                        // Wave 5: MoeMxfp4DownTc (BN=128)
                        self.push_k(
                            NcKernelId::MoeMxfp4DownTc,
                            [(EXPERT_LATENT as u32) / 128, max_tiles, 1],
                            [256, 1, 1],
                            &PNcMoeMxfp4DownTc {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_data: s + scratch::MOE_MID_MXFP4,
                                mid_scales: s + scratch::MOE_MID_SCALES,
                                experts_base: w + b.experts_off,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                            },
                            true,
                        )?;
                    }
                    // Wave 6: MoeMixNormBatch with fused inline NVFP4 quant -> X_MXFP4 (-28 barriers!)
                    self.push_k(
                        NcKernelId::MoeMixNormBatch,
                        [max_b, 1, 1],
                        [256, 1, 1],
                        &PNcMoeMixNormBatch {
                            out_normed: s + scratch::NORMED_BUF,
                            partial: s + scratch::MOE_PARTIAL,
                            top_weights: s + scratch::TOP_WEIGHTS,
                            latent_norm: w + b.latent_norm,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            out_q_data: s + scratch::X_MXFP4_DATA,
                            out_q_scales: s + scratch::X_MXFP4_SCALES,
                        },
                        true,
                    )?;
                    // Wave 7: NVFP4 up_proj (X_MXFP4 already ready!)
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTED_BUF,
                        s + scratch::NORMED_BUF,
                        self.block_up_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_LATENT as u32,
                        0,
                        false,
                        true,
                    )?;
                }
            }
            self.push_block_end_write(
                hdr,
                b.ffn_write_logit,
                b.ffn_retention_logit,
                s + scratch::ROUTED_BUF,
                post_write,
                max_b,
                batched,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_body(
        &mut self,
        hdr: &NemoChonkHeader,
        lin_mode: LinearMode,
        multi_slot: bool,
        snap_gdp: bool,
        capture_taps: bool,
        max_b: u32,
    ) -> Result<GraphSlice, ExecError> {
        let s = self.scratch_va;
        let save_raw = (!multi_slot || snap_gdp) && self.mtp_enabled;
        let slice = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::InitWide,
            [3, max_b, 1],
            [256, 1, 1],
            &PNcInitWide {
                streams: s + scratch::STREAMS,
                embed_bf16: s + scratch::EMBED_BF16,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        for bi in 0..NUM_BLOCKS {
            let post_write = if bi + 1 < NUM_BLOCKS {
                PostWriteRead::NextBlock(bi + 1)
            } else {
                PostWriteRead::FinalReadout { save_raw }
            };
            self.record_block(
                hdr,
                bi,
                lin_mode,
                multi_slot,
                snap_gdp,
                capture_taps,
                max_b,
                bi > 0,
                post_write,
            )?;
        }
        // Final block_readout tap (`tl == 39` -> `h_final` in `X_BUF`, already written by block 39's fused FinalReadout!)
        if capture_taps {
            if self.df_enabled {
                for (slot_idx, &tl) in hdr.dflash2.target_layers.iter().enumerate() {
                    if tl as usize == NUM_BLOCKS - 1 {
                        self.push_k(
                            NcKernelId::DfTapCopy,
                            [3, max_b, 1],
                            [256, 1, 1],
                            &PNcDfTapCopy {
                                taps_out: self.df_taps_va,
                                x_in: s + scratch::X_BUF,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                tap_idx: slot_idx as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
            } else if self.gdp_snap_va != 0
                && lin_mode == LinearMode::Gemm
                && !multi_slot
                && !snap_gdp
            {
                for (slot_idx, &tl) in DF_TARGET_LAYERS.iter().enumerate() {
                    if tl as usize == NUM_BLOCKS - 1 {
                        self.push_k(
                            NcKernelId::DfTapCopy,
                            [3, max_b, 1],
                            [256, 1, 1],
                            &PNcDfTapCopy {
                                taps_out: self.gdp_snap_va + TEACHER_DF_TAPS_SNAP_OFF,
                                x_in: s + scratch::X_BUF,
                                batch_ptr: s + scratch::SCALAR_TEACHER_DF_TAPS,
                                tap_idx: slot_idx as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
            }
        }
        self.end_pdl_slice(slice)
    }

    fn record_df_commit(
        &mut self,
        hdr: &NemoChonkHeader,
        max_b: u32,
        use_n32: bool,
    ) -> Result<GraphSlice, ExecError> {
        let dfh = &hdr.dflash2;
        let w = self.weights_va;
        let s = self.scratch_va;
        let taps_k = (DF_NUM_TAPS * HIDDEN_SIZE) as u32; // 15,360
        let h = HIDDEN_SIZE as u32;
        let kv_out = (2 * DF_KV_DIM) as u32; // 2,048

        let slice = self.begin_pdl_slice();
        // 1. Quantize DF_TAPS[0..B, 15360] -> MXFP8
        self.push_k(
            NcKernelId::QuantMxfp8,
            [taps_k.div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp8 {
                out_data: s + scratch::DF_FC_X_DATA,
                out_scales: s + scratch::DF_FC_X_SCALES,
                x: self.df_taps_va,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: taps_k,
                x_stride: taps_k,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // 2. fc [3072, 15360] MXFP8 -> DF_HCTX
        let fc_d = w + dfh.fc;
        let fc_sc = fc_d + (HIDDEN_SIZE * DF_NUM_TAPS * HIDDEN_SIZE) as u64;
        if use_n32 {
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [h.div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_HCTX,
                    x_data: s + scratch::DF_FC_X_DATA,
                    x_scales: s + scratch::DF_FC_X_SCALES,
                    w_data: fc_d,
                    w_scales: fc_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out: h,
                    k_in: taps_k,
                },
                true,
            )?;
        } else {
            self.push_k(
                NcKernelId::Mxfp8Gemm,
                [h.div_ceil(64), max_b.div_ceil(32), 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_HCTX,
                    x_data: s + scratch::DF_FC_X_DATA,
                    x_scales: s + scratch::DF_FC_X_SCALES,
                    w_data: fc_d,
                    w_scales: fc_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out: h,
                    k_in: taps_k,
                },
                true,
            )?;
        }
        // 3. hidden_norm -> DF_HCTX_NORM + quantize once for all 5 layers' KV projections
        self.push_k(
            NcKernelId::DfRmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcDfRmsNorm {
                out_f32: s + scratch::DF_HCTX_NORM,
                x_f32: s + scratch::DF_HCTX,
                norm_w: w + dfh.hidden_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
                eps: DF_RMS_NORM_EPS,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::QuantMxfp8,
            [h.div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp8 {
                out_data: s + scratch::X_MXFP8_DATA,
                out_scales: s + scratch::X_MXFP8_SCALES,
                x: s + scratch::DF_HCTX_NORM,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: h,
                x_stride: h,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // 4. For each of 5 DFlash-2 layers: KV slice of fused w_qkv -> k_norm + optional RoPE + FP8 ring
        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let kv_w_d = w + dlo.w_qkv + (DF_Q_DIM * HIDDEN_SIZE) as u64;
            let kv_w_sc = w
                + dlo.w_qkv
                + (DF_QKV_DIM * HIDDEN_SIZE) as u64
                + (DF_Q_DIM * (HIDDEN_SIZE / 32)) as u64;
            if use_n32 {
                self.push_k(
                    NcKernelId::Mxfp8GemmN32,
                    [kv_out.div_ceil(32), 1, 1],
                    [128, 1, 1],
                    &PNcMxfp8Gemm {
                        out: s + scratch::DF_KV_OUT,
                        x_data: s + scratch::X_MXFP8_DATA,
                        x_scales: s + scratch::X_MXFP8_SCALES,
                        w_data: kv_w_d,
                        w_scales: kv_w_sc,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: kv_out,
                        k_in: h,
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    NcKernelId::Mxfp8Gemm,
                    [kv_out.div_ceil(64), max_b.div_ceil(32), 1],
                    [128, 1, 1],
                    &PNcMxfp8Gemm {
                        out: s + scratch::DF_KV_OUT,
                        x_data: s + scratch::X_MXFP8_DATA,
                        x_scales: s + scratch::X_MXFP8_SCALES,
                        w_data: kv_w_d,
                        w_scales: kv_w_sc,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: kv_out,
                        k_in: h,
                    },
                    true,
                )?;
            }
            self.push_k(
                NcKernelId::DfQkNormRopeKv,
                [8, max_b, 1],
                [32, 1, 1],
                &PNcDfQkNormRopeKv {
                    qkv_in: s + scratch::DF_KV_OUT,
                    q_norm: w + dlo.q_norm,
                    k_norm: w + dlo.k_norm,
                    q_rot_out: 0,
                    k_or_ring: self.df_rings_va + DF_RING_LAYER_OFFS[dl],
                    v_blk_out: 0,
                    pos_ptr: s + scratch::SCALAR_POS,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    ring_len: dlo.window_len,
                    use_rope: dlo.use_rope,
                    mode: 0,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;
        }
        self.end_pdl_slice(slice)
    }

    fn record_df_draft(&mut self, hdr: &NemoChonkHeader) -> Result<GraphSlice, ExecError> {
        let dfh = &hdr.dflash2;
        let w = self.weights_va;
        let s = self.scratch_va;
        let h = HIDDEN_SIZE as u32;
        let bs = DF_BLOCK_SIZE as u32;
        let slots = DF_NUM_DRAFTS as u32;
        let lm_head_i8 = w + hdr.lm_head_off;
        let lm_head_scales = lm_head_i8 + (VOCAB_SIZE * HIDDEN_SIZE) as u64;

        let slice = self.begin_pdl_slice();
        // 1. Init DF_X[0..15] from anchor + mask_token_id & write SCALAR_DF_DRAFT_IDS[0] = anchor
        self.push_k(
            NcKernelId::DfInitBlock,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfInitBlock {
                out_buf: s + scratch::DF_X,
                embed_table: self.embed_va,
                ids_or_anchor: s + scratch::SCALAR_DF_ANCHOR,
                draft_ids_out: s + scratch::SCALAR_DF_DRAFT_IDS,
                mask_token_id: dfh.mask_token_id,
                mode: 0,
            },
            true,
        )?;
        // 2. Layer-0 input RMSNorm -> DF_XN
        self.push_k(
            NcKernelId::DfRmsNorm,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfRmsNorm {
                out_f32: s + scratch::DF_XN,
                x_f32: s + scratch::DF_X,
                norm_w: w + dfh.layers[0].in_norm,
                batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                eps: DF_RMS_NORM_EPS,
                _pad: 0,
            },
            true,
        )?;

        // 3. Five DFlash-2 layers (4-tap dynamic convs + MXFP8 QMMA.SF + bidirectional SWA/Global GQA)
        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            // Attention conv pre
            self.push_k(
                NcKernelId::Bf16Gemm,
                [(DF_CONV_PROJ_DIM as u32).div_ceil(64), 1, 1],
                [128, 1, 1],
                &PNcBf16Linear {
                    out: s + scratch::DF_DYN,
                    x: s + scratch::DF_XN,
                    w: w + dlo.attn_conv_proj,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: DF_CONV_PROJ_DIM as u32,
                    k_in: h,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DfConv4Pre,
                [12, bs, 1],
                [256, 1, 1],
                &PNcDfConv4Pre {
                    conv_out: s + scratch::DF_CONV,
                    x_in: s + scratch::DF_XN,
                    dyn_in: s + scratch::DF_DYN,
                    base_bf16: w + dlo.attn_conv_base,
                    block_size: bs,
                    _pad: 0,
                },
                true,
            )?;
            // QKV MXFP8
            self.push_k(
                NcKernelId::QuantMxfp8,
                [h.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp8 {
                    out_data: s + scratch::X_MXFP8_DATA,
                    out_scales: s + scratch::X_MXFP8_SCALES,
                    x: s + scratch::DF_CONV,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let qkv_d = w + dlo.w_qkv;
            let qkv_sc = qkv_d + (DF_QKV_DIM * HIDDEN_SIZE) as u64;
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [(DF_QKV_DIM as u32).div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_QKV,
                    x_data: s + scratch::X_MXFP8_DATA,
                    x_scales: s + scratch::X_MXFP8_SCALES,
                    w_data: qkv_d,
                    w_scales: qkv_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: DF_QKV_DIM as u32,
                    k_in: h,
                },
                true,
            )?;
            // QK-norm + optional RoPE
            self.push_k(
                NcKernelId::DfQkNormRopeKv,
                [32, bs, 1],
                [32, 1, 1],
                &PNcDfQkNormRopeKv {
                    qkv_in: s + scratch::DF_QKV,
                    q_norm: w + dlo.q_norm,
                    k_norm: w + dlo.k_norm,
                    q_rot_out: s + scratch::DF_Q_ROT,
                    k_or_ring: s + scratch::DF_K_BLK,
                    v_blk_out: s + scratch::DF_V_BLK,
                    pos_ptr: s + scratch::SCALAR_DF_CTX_LEN,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    active_slot_ptr: 0,
                    ring_slot_stride: 0,
                    ring_len: dlo.window_len,
                    use_rope: dlo.use_rope,
                    mode: 1,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;
            // Bidirectional Window/Global GQA (24 Q / 8 KV)
            self.push_k(
                NcKernelId::DfWindowGqa,
                [DF_Q_HEADS as u32, 1, 1],
                [256, 1, 1],
                &PNcDfWindowGqa {
                    attn_out: s + scratch::DF_ATTN_OUT,
                    q_rot: s + scratch::DF_Q_ROT,
                    k_blk: s + scratch::DF_K_BLK,
                    v_blk: s + scratch::DF_V_BLK,
                    ring_layer: self.df_rings_va + DF_RING_LAYER_OFFS[dl],
                    ctx_len_ptr: s + scratch::SCALAR_DF_CTX_LEN,
                    active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    window_len: dlo.window_len,
                    ring_len: dlo.window_len,
                    block_size: bs,
                    _pad: 0,
                },
                true,
            )?;
            // o_proj MXFP8
            self.push_k(
                NcKernelId::QuantMxfp8,
                [(DF_Q_DIM as u32).div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp8 {
                    out_data: s + scratch::X_MXFP8_DATA,
                    out_scales: s + scratch::X_MXFP8_SCALES,
                    x: s + scratch::DF_ATTN_OUT,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: DF_Q_DIM as u32,
                    x_stride: DF_Q_DIM as u32,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let o_d = w + dlo.w_o;
            let o_sc = o_d + (HIDDEN_SIZE * DF_Q_DIM) as u64;
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [h.div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_SUB_OUT,
                    x_data: s + scratch::X_MXFP8_DATA,
                    x_scales: s + scratch::X_MXFP8_SCALES,
                    w_data: o_d,
                    w_scales: o_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: h,
                    k_in: DF_Q_DIM as u32,
                },
                true,
            )?;
            // Attention conv post + residual add + post_attn_norm
            self.push_k(
                NcKernelId::DfConv4PostAddNorm,
                [bs, 1, 1],
                [256, 1, 1],
                &PNcDfConv4PostAddNorm {
                    res_inout: s + scratch::DF_X,
                    h_out: s + scratch::DF_XN,
                    sub_in: s + scratch::DF_SUB_OUT,
                    dyn_in: s + scratch::DF_DYN,
                    base_bf16: w + dlo.attn_conv_base,
                    norm_w: w + dlo.post_attn_norm,
                    block_size: bs,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;

            // MLP conv pre
            self.push_k(
                NcKernelId::Bf16Gemm,
                [(DF_CONV_PROJ_DIM as u32).div_ceil(64), 1, 1],
                [128, 1, 1],
                &PNcBf16Linear {
                    out: s + scratch::DF_DYN,
                    x: s + scratch::DF_XN,
                    w: w + dlo.mlp_conv_proj,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: DF_CONV_PROJ_DIM as u32,
                    k_in: h,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DfConv4Pre,
                [12, bs, 1],
                [256, 1, 1],
                &PNcDfConv4Pre {
                    conv_out: s + scratch::DF_CONV,
                    x_in: s + scratch::DF_XN,
                    dyn_in: s + scratch::DF_DYN,
                    base_bf16: w + dlo.mlp_conv_base,
                    block_size: bs,
                    _pad: 0,
                },
                true,
            )?;
            // Gate+Up MXFP8
            self.push_k(
                NcKernelId::QuantMxfp8,
                [h.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp8 {
                    out_data: s + scratch::X_MXFP8_DATA,
                    out_scales: s + scratch::X_MXFP8_SCALES,
                    x: s + scratch::DF_CONV,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let gu_d = w + dlo.w_gu;
            let gu_sc = gu_d + (2 * DF_INTER * HIDDEN_SIZE) as u64;
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [((2 * DF_INTER) as u32).div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_MLP_GU,
                    x_data: s + scratch::X_MXFP8_DATA,
                    x_scales: s + scratch::X_MXFP8_SCALES,
                    w_data: gu_d,
                    w_scales: gu_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: (2 * DF_INTER) as u32,
                    k_in: h,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DfSwiglu,
                [(DF_INTER as u32) / 256, bs, 1],
                [256, 1, 1],
                &PNcDfSwiglu {
                    out_f32: s + scratch::DF_MLP_ACT,
                    gu_f32: s + scratch::DF_MLP_GU,
                    block_size: bs,
                    _pad: 0,
                },
                true,
            )?;
            // Down MXFP8
            self.push_k(
                NcKernelId::QuantMxfp8,
                [(DF_INTER as u32).div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp8 {
                    out_data: s + scratch::X_MXFP8_DATA,
                    out_scales: s + scratch::X_MXFP8_SCALES,
                    x: s + scratch::DF_MLP_ACT,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: DF_INTER as u32,
                    x_stride: DF_INTER as u32,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let dn_d = w + dlo.w_down;
            let dn_sc = dn_d + (HIDDEN_SIZE * DF_INTER) as u64;
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [h.div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_SUB_OUT,
                    x_data: s + scratch::X_MXFP8_DATA,
                    x_scales: s + scratch::X_MXFP8_SCALES,
                    w_data: dn_d,
                    w_scales: dn_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: h,
                    k_in: DF_INTER as u32,
                },
                true,
            )?;
            // MLP conv post + residual add + next layer in_norm (or final_norm)
            let next_norm = if dl + 1 < DF_NUM_LAYERS {
                w + dfh.layers[dl + 1].in_norm
            } else {
                w + dfh.final_norm
            };
            self.push_k(
                NcKernelId::DfConv4PostAddNorm,
                [bs, 1, 1],
                [256, 1, 1],
                &PNcDfConv4PostAddNorm {
                    res_inout: s + scratch::DF_X,
                    h_out: s + scratch::DF_XN,
                    sub_in: s + scratch::DF_SUB_OUT,
                    dyn_in: s + scratch::DF_DYN,
                    base_bf16: w + dlo.mlp_conv_base,
                    norm_w: next_norm,
                    block_size: bs,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;
        }

        // 4. Basalt Q2 LM head screen + exact INT8 top-32 on DF_XN[1..15] (15 draft slots)
        let x_draft_rows = s + scratch::DF_XN + (HIDDEN_SIZE * 4) as u64;
        self.push_k(
            NcKernelId::QuantXToQ2,
            [slots.div_ceil(8) * 8, 1, 1],
            [128, 1, 1],
            &PNcQuantXToQ2 {
                q2_xi: s + scratch::SCREEN_Q2_XI,
                q2_xd: s + scratch::SCREEN_Q2_XD,
                q2_xs: s + scratch::SCREEN_Q2_XS,
                q2_bad: s + scratch::SCREEN_Q2_BAD,
                x_final: x_draft_rows,
                batch_ptr: s + scratch::SCALAR_DF_SLOTS15,
                sample_cnt_ptr: s + scratch::SCALAR_DF_SLOTS15,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadScreen1Q2Multi,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PNcLmHeadSample1I8 {
                vals_out: s + scratch::SCREEN_CAND_VALS,
                ids_out: s + scratch::SCREEN_CAND_IDS,
                x_final: s + scratch::SCREEN_Q2_XI,
                lm_head_i8: self.lm_head_q2_va,
                lm_head_scales: self.lm_head_q2_scales_va,
                batch_ptr: s + scratch::SCALAR_DF_SLOTS15,
                sample_cnt_ptr: s + scratch::SCALAR_DF_SLOTS15,
                inv_temp_arr: s + scratch::SCALAR_DF_ZEROS,
                seed_arr: s + scratch::SCALAR_DF_ZEROS,
                pos_arr: s + scratch::SCALAR_DF_ZEROS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                q2_perm: self.lm_head_q2_perm_va,
                n_tiles_ptr: s + scratch::SCALAR_DRAFT_Q2_TILES,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::DfLmHeadTop32I8,
            [slots, 1, 1],
            [512, 1, 1],
            &PNcDfLmHeadTop32I8 {
                vals_out: s + scratch::DF_TOP32_VALS,
                ids_out: s + scratch::DF_TOP32_IDS,
                cand_vals: s + scratch::SCREEN_CAND_VALS,
                cand_ids: s + scratch::SCREEN_CAND_IDS,
                x_final: x_draft_rows,
                lm_head_i8,
                lm_head_scales,
                num_slots: slots,
                _pad: 0,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )?;
        // 5. CandidateSelector hidden_projection [256, 3072] + 32-warp greedy/ZE walk
        self.push_k(
            NcKernelId::Bf16Gemm,
            [(DF_SEL_RANK as u32).div_ceil(64), 1, 1],
            [128, 1, 1],
            &PNcBf16Linear {
                out: s + scratch::DF_SEL_H,
                x: x_draft_rows,
                w: w + dfh.sel_h_proj,
                batch_ptr: s + scratch::SCALAR_DF_SLOTS15,
                n_out: DF_SEL_RANK as u32,
                k_in: h,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::DfSelectWalk,
            [1, 1, 1],
            [1024, 1, 1],
            &PNcDfSelectWalk {
                draft_ids_out: s + scratch::SCALAR_DF_DRAFT_IDS,
                cand_vals: s + scratch::DF_TOP32_VALS,
                cand_ids: s + scratch::DF_TOP32_IDS,
                sel_h: s + scratch::DF_SEL_H,
                pred_cb: w + dfh.sel_pred_cb,
                succ_cb: w + dfh.sel_succ_cb,
                num_slots: slots,
                _pad: 0,
                inv_temp_ptr: s + scratch::SCALAR_INV_TEMP,
                seed_ptr: s + scratch::SCALAR_SEED,
                pos_ptr: s + scratch::SCALAR_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )?;
        // 6. Stage EMBED_BF16[0..verify_b-1] from VRAM embed_va for zero-host-roundtrip target verify!
        self.push_k(
            NcKernelId::DfInitBlock,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfInitBlock {
                out_buf: s + scratch::EMBED_BF16,
                embed_table: self.embed_va,
                ids_or_anchor: s + scratch::SCALAR_DF_DRAFT_IDS,
                draft_ids_out: s + scratch::SCALAR_DF_VERIFY_B,
                mask_token_id: dfh.mask_token_id,
                mode: 1,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    /// Record single-submit DASH + DMTP + DFly2 + SlimSpec (`r=384`) hybrid block drafter slice.
    /// Zero drafter KV cache: reads target GDP states in-place (`DashGdpRead`) and target DSA
    /// top-2048 FP8 KV latents (`DashDfly2Attn`), and runs full-262K NVFP4 SlimSpec head (`DashSlimLmHead`).
    fn record_dash_draft(&mut self, hdr: &NemoChonkHeader) -> Result<GraphSlice, ExecError> {
        let dh = &hdr.dash;
        let w = self.weights_va;
        let s = self.scratch_va;
        let h = HIDDEN_SIZE as u32;
        let bs = DF_BLOCK_SIZE as u32;
        let inter = dh.inter_size;
        let use_dmtp = hdr.has_dash_dmtp() && self.mtp_enabled;
        let use_slim = hdr.has_dash_slimspec();
        let eps_bits = DF_RMS_NORM_EPS.to_bits();

        let slice = self.begin_pdl_slice();

        // 1. Optional DMTP T1 zero-init rank-256 bottleneck residual from frozen native MTP `MTP_H_CUR`
        let delta_va = if use_dmtp {
            let dr = dh.dmtp_rank;
            self.push_k(
                NcKernelId::DfRmsNorm,
                [1, 1, 1],
                [256, 1, 1],
                &PNcDfRmsNorm {
                    out_f32: s + scratch::DF_XN,
                    x_f32: s + scratch::MTP_H_CUR,
                    norm_w: w + dh.dmtp_norm,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    eps: DF_RMS_NORM_EPS,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::QuantNvfp4,
                [h.div_ceil(128), 1, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_XN,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let dn_d = w + dh.dmtp_w_down;
            let dn_sc = dn_d + ((dr as u64) * (h as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [dr.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_DMTP_MID,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: dn_d,
                    w_scales: dn_sc,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    n_out: dr,
                    k_in: h,
                    out_stride: dr,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DashDmtpInit,
                [1, 1, 1],
                [256, 1, 1],
                &PNcDashDmtpInit {
                    out_buf: s + scratch::DF_DMTP_MID,
                    aux_in: 0,
                    sub_or_delta: 0,
                    norm_or_ids: 0,
                    t1_or_extra: 0,
                    draft_ids_out: 0,
                    param0: dr,
                    param1: 1,
                    mode: 1, // in-place SiLU
                    eps_bits,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::QuantNvfp4,
                [dr.div_ceil(128), 1, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_DMTP_MID,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    k_in: dr,
                    x_stride: dr,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let up_d = w + dh.dmtp_w_up;
            let up_sc = up_d + ((h as u64) * (dr as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [h.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_DMTP_DELTA,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: up_d,
                    w_scales: up_sc,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    n_out: h,
                    k_in: dr,
                    out_stride: h,
                    _pad: 0,
                },
                true,
            )?;
            s + scratch::DF_DMTP_DELTA
        } else {
            0
        };

        // 2. Dual-anchor block init: [E(A), E(T1)+Delta, E(MASK)..] (or [E(A), E(MASK)..])
        self.push_k(
            NcKernelId::DashDmtpInit,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDashDmtpInit {
                out_buf: s + scratch::DF_X,
                aux_in: self.embed_va,
                sub_or_delta: delta_va,
                norm_or_ids: s + scratch::SCALAR_DF_ANCHOR,
                t1_or_extra: if use_dmtp {
                    s + scratch::SCALAR_DF_DRAFT_IDS + 4
                } else {
                    0
                },
                draft_ids_out: s + scratch::SCALAR_DF_DRAFT_IDS,
                param0: dh.mask_token_id,
                param1: bs,
                mode: 0,
                eps_bits,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::DfRmsNorm,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfRmsNorm {
                out_f32: s + scratch::DF_XN,
                x_f32: s + scratch::DF_X,
                norm_w: w + dh.layers[0].in_norm,
                batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                eps: DF_RMS_NORM_EPS,
                _pad: 0,
            },
            true,
        )?;

        // 3. Compact NVFP4 hybrid draft layers: DFly2 Shared-DSA Attn -> DASH GDP State Reader -> SwiGLU MLP
        let n_layers = dh.num_layers as usize;
        for dl in 0..n_layers {
            let l = &dh.layers[dl];
            // QKV NVFP4
            self.push_k(
                NcKernelId::QuantNvfp4,
                [h.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_XN,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let qkv_d = w + l.w_qkv;
            let qkv_sc = qkv_d + ((DF_QKV_DIM * HIDDEN_SIZE) / 2) as u64;
            self.push_k(
                NcKernelId::Nvfp4Gemm,
                [(DF_QKV_DIM as u32).div_ceil(64), 1, 1],
                [128, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_QKV,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: qkv_d,
                    w_scales: qkv_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: DF_QKV_DIM as u32,
                    k_in: h,
                    out_stride: DF_QKV_DIM as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DfQkNormRopeKv,
                [32, bs, 1],
                [32, 1, 1],
                &PNcDfQkNormRopeKv {
                    qkv_in: s + scratch::DF_QKV,
                    q_norm: w + l.q_norm,
                    k_norm: w + l.k_norm,
                    q_rot_out: s + scratch::DF_Q_ROT,
                    k_or_ring: s + scratch::DF_K_BLK,
                    v_blk_out: s + scratch::DF_V_BLK,
                    pos_ptr: s + scratch::SCALAR_DF_CTX_LEN,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    active_slot_ptr: 0,
                    ring_slot_stride: 0,
                    ring_len: 0,
                    use_rope: l.use_rope,
                    mode: 1,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;
            // DFly2 shared target DSA top-2048 + bidirectional block GQA (0 drafter KV cache!)
            let dsa_kv_va = if (dh.flags & DASH_FLAG_DFLY2_DSA) != 0
                && (l.dsa_layer_idx as usize) < NUM_DSA_LAYERS
                && l.dsa_k_up != 0
                && l.dsa_v_up != 0
            {
                self.dsa_slots_va + (l.dsa_layer_idx as u64) * self.dsa_layer_stride
            } else {
                0
            };
            let use_live_topk =
                dsa_kv_va != 0 && l.dsa_layer_idx == (NUM_DSA_LAYERS as u32 - 1);
            self.push_k(
                NcKernelId::DashDfly2Attn,
                [DF_Q_HEADS as u32, bs, 1],
                [256, 1, 1],
                &PNcDashDfly2Attn {
                    attn_out: s + scratch::DF_ATTN_OUT,
                    q_rot: s + scratch::DF_Q_ROT,
                    k_blk: s + scratch::DF_K_BLK,
                    v_blk: s + scratch::DF_V_BLK,
                    dsa_kv_layer: dsa_kv_va,
                    topk_ids: if use_live_topk {
                        s + scratch::IDX_TOPK_IDS
                    } else {
                        0
                    },
                    dsa_k_up: if dsa_kv_va != 0 { w + l.dsa_k_up } else { 0 },
                    dsa_v_up: if dsa_kv_va != 0 { w + l.dsa_v_up } else { 0 },
                    ctx_len_ptr: s + scratch::SCALAR_DF_CTX_LEN,
                    active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                    dsa_slot_stride: self.dsa_slot_bytes,
                    block_size: bs,
                    topk_cap: DSA_TOPK as u32,
                },
                true,
            )?;
            // o_proj NVFP4
            self.push_k(
                NcKernelId::QuantNvfp4,
                [(DF_Q_DIM as u32).div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_ATTN_OUT,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: DF_Q_DIM as u32,
                    x_stride: DF_Q_DIM as u32,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let o_d = w + l.w_o;
            let o_sc = o_d + ((HIDDEN_SIZE * DF_Q_DIM) / 2) as u64;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [h.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_SUB_OUT,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: o_d,
                    w_scales: o_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: h,
                    k_in: DF_Q_DIM as u32,
                    out_stride: h,
                    _pad: 0,
                },
                true,
            )?;

            // Optional DASH in-place target GDP recurrent state reader
            let use_gdp = (dh.flags & DASH_FLAG_GDP_READER) != 0
                && (l.gdp_layer_idx as usize) < NUM_GDP_LAYERS
                && l.gdp_wq != 0
                && l.gdp_wo != 0;
            self.push_k(
                NcKernelId::DashDmtpInit,
                [bs, 1, 1],
                [256, 1, 1],
                &PNcDashDmtpInit {
                    out_buf: s + scratch::DF_XN,
                    aux_in: s + scratch::DF_X,
                    sub_or_delta: s + scratch::DF_SUB_OUT,
                    norm_or_ids: if use_gdp {
                        w + l.gdp_in_norm
                    } else {
                        w + l.post_attn_norm
                    },
                    t1_or_extra: 0,
                    draft_ids_out: 0,
                    param0: h,
                    param1: bs,
                    mode: 2, // residual add + RMSNorm
                    eps_bits,
                },
                true,
            )?;

            if use_gdp {
                self.push_k(
                    NcKernelId::QuantNvfp4,
                    [h.div_ceil(128), bs, 1],
                    [128, 1, 1],
                    &PNcQuantMxfp4 {
                        out_data: s + scratch::X_MXFP4_DATA,
                        out_scales: s + scratch::X_MXFP4_SCALES,
                        x: s + scratch::DF_XN,
                        batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                        k_in: h,
                        x_stride: h,
                        x_col_off: 0,
                        _pad: 0,
                    },
                    true,
                )?;
                let gq_d = w + l.gdp_wq;
                let gq_sc = gq_d + ((HIDDEN_SIZE * HIDDEN_SIZE) / 2) as u64;
                self.push_k(
                    NcKernelId::Nvfp4GemmN16,
                    [h.div_ceil(16), 1, 1],
                    [64, 1, 1],
                    &PNcMxfp4Gemm {
                        out: s + scratch::DF_GDP_Q,
                        x_data: s + scratch::X_MXFP4_DATA,
                        x_scales: s + scratch::X_MXFP4_SCALES,
                        w_data: gq_d,
                        w_scales: gq_sc,
                        batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                        n_out: h,
                        k_in: h,
                        out_stride: h,
                        _pad: 0,
                    },
                    true,
                )?;
                let gdp_s_base = self.gdp_slots_va
                    + (l.gdp_layer_idx as u64) * GDP_LAYER_STATE_BYTES
                    + GDP_STATE_S_OFF;
                self.push_k(
                    NcKernelId::DashGdpRead,
                    [24, bs, 1],
                    [128, 1, 1],
                    &PNcDashGdpRead {
                        o_out: s + scratch::DF_GDP_O,
                        q_in: s + scratch::DF_GDP_Q,
                        gdp_state_base: gdp_s_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        gdp_slot_stride: GDP_TOTAL_STATE_BYTES,
                        block_size: bs,
                        _pad: 0,
                    },
                    true,
                )?;
                // Normalize 1536-dim GDP output into non-aliasing DF_XN -> quant -> gdp_wo -> add+post_attn_norm
                self.push_k(
                    NcKernelId::DashDmtpInit,
                    [bs, 1, 1],
                    [256, 1, 1],
                    &PNcDashDmtpInit {
                        out_buf: s + scratch::DF_XN,
                        aux_in: s + scratch::DF_GDP_O,
                        sub_or_delta: 0,
                        norm_or_ids: w + l.gdp_o_norm,
                        t1_or_extra: 0,
                        draft_ids_out: 0,
                        param0: DASH_GDP_OUT_DIM as u32,
                        param1: bs,
                        mode: 2,
                        eps_bits,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::QuantNvfp4,
                    [(DASH_GDP_OUT_DIM as u32).div_ceil(128), bs, 1],
                    [128, 1, 1],
                    &PNcQuantMxfp4 {
                        out_data: s + scratch::X_MXFP4_DATA,
                        out_scales: s + scratch::X_MXFP4_SCALES,
                        x: s + scratch::DF_XN,
                        batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                        k_in: DASH_GDP_OUT_DIM as u32,
                        x_stride: DASH_GDP_OUT_DIM as u32,
                        x_col_off: 0,
                        _pad: 0,
                    },
                    true,
                )?;
                let go_d = w + l.gdp_wo;
                let go_sc = go_d + ((HIDDEN_SIZE * DASH_GDP_OUT_DIM) / 2) as u64;
                self.push_k(
                    NcKernelId::Nvfp4GemmN16,
                    [h.div_ceil(16), 1, 1],
                    [64, 1, 1],
                    &PNcMxfp4Gemm {
                        out: s + scratch::DF_SUB_OUT,
                        x_data: s + scratch::X_MXFP4_DATA,
                        x_scales: s + scratch::X_MXFP4_SCALES,
                        w_data: go_d,
                        w_scales: go_sc,
                        batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                        n_out: h,
                        k_in: DASH_GDP_OUT_DIM as u32,
                        out_stride: h,
                        _pad: 0,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::DashDmtpInit,
                    [bs, 1, 1],
                    [256, 1, 1],
                    &PNcDashDmtpInit {
                        out_buf: s + scratch::DF_XN,
                        aux_in: s + scratch::DF_X,
                        sub_or_delta: s + scratch::DF_SUB_OUT,
                        norm_or_ids: w + l.post_attn_norm,
                        t1_or_extra: 0,
                        draft_ids_out: 0,
                        param0: h,
                        param1: bs,
                        mode: 2,
                        eps_bits,
                    },
                    true,
                )?;
            }

            // SwiGLU MLP (variable `inter_size`: 4096 for compact3 or 12288 for warmstart-df2)
            self.push_k(
                NcKernelId::QuantNvfp4,
                [h.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_XN,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let gu_dim = 2 * inter;
            let gu_d = w + l.w_gu;
            let gu_sc = gu_d + ((gu_dim as u64) * (h as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4Gemm,
                [gu_dim.div_ceil(64), 1, 1],
                [128, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_MLP_GU,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: gu_d,
                    w_scales: gu_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: gu_dim,
                    k_in: h,
                    out_stride: gu_dim,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DashDmtpInit,
                [inter.div_ceil(256), bs, 1],
                [256, 1, 1],
                &PNcDashDmtpInit {
                    out_buf: s + scratch::DF_MLP_ACT,
                    aux_in: s + scratch::DF_MLP_GU,
                    sub_or_delta: 0,
                    norm_or_ids: 0,
                    t1_or_extra: 0,
                    draft_ids_out: 0,
                    param0: inter,
                    param1: bs,
                    mode: 3, // variable-inter SwiGLU
                    eps_bits,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::QuantNvfp4,
                [inter.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_MLP_ACT,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: inter,
                    x_stride: inter,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let dn_d = w + l.w_down;
            let dn_sc = dn_d + ((h as u64) * (inter as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [h.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_SUB_OUT,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: dn_d,
                    w_scales: dn_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: h,
                    k_in: inter,
                    out_stride: h,
                    _pad: 0,
                },
                true,
            )?;
            let next_norm = if dl + 1 < n_layers {
                w + dh.layers[dl + 1].in_norm
            } else {
                w + dh.final_norm
            };
            self.push_k(
                NcKernelId::DashDmtpInit,
                [bs, 1, 1],
                [256, 1, 1],
                &PNcDashDmtpInit {
                    out_buf: s + scratch::DF_XN,
                    aux_in: s + scratch::DF_X,
                    sub_or_delta: s + scratch::DF_SUB_OUT,
                    norm_or_ids: next_norm,
                    t1_or_extra: 0,
                    draft_ids_out: 0,
                    param0: h,
                    param1: bs,
                    mode: 2,
                    eps_bits,
                },
                true,
            )?;
        }

        // 4. SlimSpec r=384 full-262K NVFP4 draft LM head -> LmHeadSample2 -> SCALAR_DF_DRAFT_IDS
        let (draft_row_off, slots_cnt, slots_ptr, dst_ids_off) = if use_dmtp {
            // DMTP already fixed slot 0=A and slot 1=T1; predict T2..T15 from DF_XN[1..14] -> draft_ids[2..15]
            ((HIDDEN_SIZE * 4) as u64, 14u32, s + scratch::SCALAR_DF_SLOTS14, 8u64)
        } else {
            // Predict T1..T15 from DF_XN[1..15] -> draft_ids[1..15]
            ((HIDDEN_SIZE * 4) as u64, 15u32, s + scratch::SCALAR_DF_SLOTS15, 4u64)
        };
        let x_draft_rows = s + scratch::DF_XN + draft_row_off;
        if use_slim {
            let sr = dh.slim_rank;
            self.push_k(
                NcKernelId::QuantNvfp4,
                [h.div_ceil(128), slots_cnt, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: x_draft_rows,
                    batch_ptr: slots_ptr,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let sd_d = w + dh.slim_w_down;
            let sd_sc = sd_d + ((sr as u64) * (h as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [sr.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_SLIM_Z,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: sd_d,
                    w_scales: sd_sc,
                    batch_ptr: slots_ptr,
                    n_out: sr,
                    k_in: h,
                    out_stride: sr,
                    _pad: 0,
                },
                true,
            )?;
            let su_d = w + dh.slim_w_up;
            let su_sc = su_d + ((VOCAB_SIZE as u64) * (sr as u64)) / 2;
            self.push_k(
                NcKernelId::DashSlimLmHead,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PNcDashSlimLmHead {
                    vals_out: s + scratch::SAMPLE_VALS,
                    ids_out: s + scratch::SAMPLE_IDS,
                    z_in: s + scratch::DF_SLIM_Z,
                    w_up_data: su_d,
                    w_up_scales: su_sc,
                    num_slots_ptr: slots_ptr,
                    slim_rank: sr,
                    vocab_size: VOCAB_SIZE as u32,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadSample2,
                [slots_cnt, 1, 1],
                [256, 1, 1],
                &PNcLmHeadSample2 {
                    out_toks_ptr: s + scratch::SCALAR_DF_DRAFT_IDS + dst_ids_off,
                    vals_in: s + scratch::SAMPLE_VALS,
                    ids_in: s + scratch::SAMPLE_IDS,
                    sample_cnt_ptr: slots_ptr,
                },
                true,
            )?;
        }

        // 5. Stage EMBED_BF16[0..verify_b-1] from VRAM embed_va for zero-host-roundtrip target verify!
        self.push_k(
            NcKernelId::DfInitBlock,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfInitBlock {
                out_buf: s + scratch::EMBED_BF16,
                embed_table: self.embed_va,
                ids_or_anchor: s + scratch::SCALAR_DF_DRAFT_IDS,
                draft_ids_out: s + scratch::SCALAR_DF_VERIFY_B,
                mask_token_id: dh.mask_token_id,
                mode: 1,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    fn record_df_post(&mut self) -> Result<GraphSlice, ExecError> {
        let s = self.scratch_va;
        let slice = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::DfCheckAccept,
            [1, 1, 1],
            [32, 1, 1],
            &PNcDfCheckAccept {
                scalars_base: s + scratch::SCALARS,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::GdpCommitFactors,
            [8, 24, NUM_GDP_LAYERS as u32],
            [256, 1, 1],
            &PNcGdpCommitFactors {
                state_base: self.active_gdp_va(0),
                snap_base: self.gdp_snap_va,
                accept_ptr: s + scratch::SCALAR_DF_ACCEPT,
                layer_stride: GDP_LAYER_STATE_BYTES,
                snap_stride: GDP_TOTAL_STATE_BYTES,
                win_path_ptr: 0,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    fn record_mtp_draft(&mut self, hdr: &NemoChonkHeader) -> Result<GraphSlice, ExecError> {
        let mtp = &hdr.mtp;
        let w = self.weights_va;
        let s = self.scratch_va;
        let kv_base = self.mtp_dsa_va;

        let slice = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::MtpCombine,
            [1, 1, 1],
            [256, 1, 1],
            &PNcMtpCombine {
                out_z: s + scratch::MTP_Z,
                h_cur: s + scratch::MTP_H_CUR,
                h_last: s + scratch::MTP_H_LAST,
                h_raw_batch: s + scratch::H_RAW_BUF,
                embed_bf16: s + scratch::MTP_EMBED_IN,
                norm_h_w: w + mtp.mtp_norm_h,
                norm_e_w: w + mtp.mtp_norm_e,
                mode_ptr: s + scratch::SCALAR_MTP_MODE,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::MTP_H_CUR,
            s + scratch::MTP_Z,
            self.mtp_linear_nvfp4,
            HIDDEN_SIZE as u32,
            (2 * HIDDEN_SIZE) as u32,
            0,
            false,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::RmsNormDual,
            [1, 1, 1],
            [256, 1, 1],
            &PNcRmsNormDual {
                out_x0: s + scratch::X_BUF,
                out_x1: s + scratch::SKIP_BUF,
                x_in: s + scratch::MTP_H_CUR,
                norm_w0: w + mtp.attn_norm,
                norm_w1: w + mtp.sc_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        // Windowed-MTP (arXiv:2607.21535): O(1) StreamingLLM ring-buffer MQA (64 sinks + 1,984 recent)!
        // Eliminates ALL 6 DSA indexer/top-k kernels from MTP draft + shrinks MTP KV 158x (1.04 MiB/slot)!
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::MIX_QKVGBD,
            s + scratch::X_BUF,
            self.mtp_wqkv_nvfp4,
            DSA_QKV_DIM as u32,
            HIDDEN_SIZE as u32,
            0,
            false,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaStoreWin,
            [1, 1, 1],
            [128, 1, 1],
            &PNcMtpDsaStoreWin {
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_MTP_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                multi_slot: 0,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaMqaWin,
            [MQA_SPLITS_DECODE, 1, 1],
            [512, 1, 1],
            &PNcMtpDsaMqaWin {
                split_out: s + scratch::MQA_SPLIT,
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_MTP_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_splits: MQA_SPLITS_DECODE,
                multi_slot: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::DsaMqaReduce,
            [16, 1, 1],
            [256, 1, 1],
            &PNcDsaMqaReduce {
                y_out: s + scratch::MIX_Y,
                split_in: s + scratch::MQA_SPLIT,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_splits: MQA_SPLITS_DECODE,
                _pad: 0,
                out_q_data: 0,
                out_q_scales: 0,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::UPDATE_BUF,
            s + scratch::MIX_Y,
            self.mtp_wo_nvfp4,
            HIDDEN_SIZE as u32,
            4096,
            0,
            false,
            false,
            true,
        )?;
        // Residual + FFN norm overlapped with Shortcut MoE router_down (reads pre-attn SKIP_BUF!)
        self.push_k(
            NcKernelId::AddResidualNorm,
            [1, 1, 1],
            [256, 1, 1],
            &PNcAddResidualNorm {
                resid_io: s + scratch::MTP_H_CUR,
                out_norm: s + scratch::X_BUF,
                y: s + scratch::UPDATE_BUF,
                extra: 0,
                norm_w: w + mtp.ffn_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            false,
        )?;
        self.push_k(
            NcKernelId::Bf16TailStrided,
            [(NUM_EXPERTS as u32).div_ceil(8), 1, 1],
            [256, 1, 1],
            &PNcBf16TailStrided {
                out: s + scratch::ROUTER_DOWN,
                x: s + scratch::SKIP_BUF,
                w: w + mtp.w_router_down,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_out: NUM_EXPERTS as u32,
                k_in: HIDDEN_SIZE as u32,
                out_stride: MOE_ROUTER_DOWN_DIM as u32,
                out_col_off: 0,
            },
            false,
        )?;
        self.push_nvfp4_linear(
            LinearMode::Decode1,
            1,
            s + scratch::ROUTER_DOWN + ((NUM_EXPERTS as u64) * 4),
            s + scratch::SKIP_BUF,
            self.mtp_down_nvfp4,
            EXPERT_LATENT as u32,
            HIDDEN_SIZE as u32,
            MOE_ROUTER_DOWN_DIM as u32,
            false,
            true,
        )?;
        // Wave 2: MoeRouterTopk10 // shared_w1
        self.push_k(
            NcKernelId::MoeRouterTopk10,
            [1, 1, 1],
            [32, 1, 1],
            &PNcMoeRouter {
                router_down: s + scratch::ROUTER_DOWN,
                bias: w + mtp.router_bias,
                ids_out: s + scratch::TOP_IDS,
                weights_out: s + scratch::TOP_WEIGHTS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                routed_scale: hdr.routed_scale,
                _pad: 0,
                gsp_layer: 0,
                ace_thresh_ptr: 0,
            },
            false,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::FFN_HIDDEN,
            s + scratch::X_BUF,
            self.mtp_w1_nvfp4,
            EXPERT_INTER as u32,
            HIDDEN_SIZE as u32,
            0,
            false,
            true,
            true,
        )?;
        // Wave 3: shared_w2 (NVFP4) // MoeMxfp4UpDecode (320 CTAs, 6 CTAs/SM!)
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::UPDATE_BUF,
            s + scratch::FFN_HIDDEN,
            self.mtp_w2_nvfp4,
            HIDDEN_SIZE as u32,
            EXPERT_INTER as u32,
            0,
            false,
            false,
            false,
        )?;
        self.push_k(
            NcKernelId::MoeMxfp4UpDecode,
            [32, 10, 1],
            [256, 1, 1],
            &PNcMoeMxfp4Decode {
                out: s + scratch::MOE_MID_BF16,
                x: s + scratch::ROUTER_DOWN,
                experts_base: w + mtp.experts_off,
                top_ids: s + scratch::TOP_IDS,
                x_col_off: NUM_EXPERTS as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::MoeMxfp4DownDecode,
            [48, 10, 1],
            [128, 1, 1],
            &PNcMoeMxfp4Decode {
                out: s + scratch::MOE_PARTIAL,
                x: s + scratch::MOE_MID_BF16,
                experts_base: w + mtp.experts_off,
                top_ids: s + scratch::TOP_IDS,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::MoeMixNormBatch,
            [1, 1, 1],
            [256, 1, 1],
            &PNcMoeMixNormBatch {
                out_normed: s + scratch::NORMED_BUF,
                partial: s + scratch::MOE_PARTIAL,
                top_weights: s + scratch::TOP_WEIGHTS,
                latent_norm: w + mtp.latent_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
                out_q_data: 0,
                out_q_scales: 0,
            },
            true,
        )?;
        self.push_nvfp4_linear(
            LinearMode::Decode1,
            1,
            s + scratch::ROUTED_BUF,
            s + scratch::NORMED_BUF,
            self.mtp_up_nvfp4,
            HIDDEN_SIZE as u32,
            EXPERT_LATENT as u32,
            0,
            false,
            true,
        )?;
        // Final residual update (keeps MTP_H_CUR ready for next step) + mtp_norm -> X_BUF for lm_head
        self.push_k(
            NcKernelId::AddResidualNorm,
            [1, 1, 1],
            [256, 1, 1],
            &PNcAddResidualNorm {
                resid_io: s + scratch::MTP_H_CUR,
                out_norm: s + scratch::X_BUF,
                y: s + scratch::UPDATE_BUF,
                extra: s + scratch::ROUTED_BUF,
                norm_w: w + mtp.mtp_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    /// Batched L-lane MTP draft body (`B <= NC_MTP_SLOTS = 8`, `LinearMode::Multi4`):
    /// reads all 8 dense MTP matrices ONCE + runs grouped Tensor Core MoE (`K=10` exact, `sub <= 8`),
    /// keeping `MTP_H_CUR[0..L]` and `X_BUF[0..L]` live in place across draft steps `d = 0..D-2`!
    fn record_mb_mtp_draft(&mut self, hdr: &NemoChonkHeader) -> Result<GraphSlice, ExecError> {
        let mtp = &hdr.mtp;
        let w = self.weights_va;
        let s = self.scratch_va;
        let kv_base = self.mtp_dsa_va;
        let max_b: u32 = NC_MTP_SLOTS as u32;

        let slice = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::MtpCombine,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcMtpCombine {
                out_z: s + scratch::MTP_Z,
                h_cur: s + scratch::MTP_H_CUR,
                h_last: s + scratch::MTP_H_LAST,
                h_raw_batch: s + scratch::H_RAW_BUF,
                embed_bf16: s + scratch::MTP_EMBED_IN,
                norm_h_w: w + mtp.mtp_norm_h,
                norm_e_w: w + mtp.mtp_norm_e,
                mode_ptr: s + scratch::SCALAR_MTP_MODE,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::MTP_H_CUR,
            s + scratch::MTP_Z,
            self.mtp_linear_nvfp4,
            HIDDEN_SIZE as u32,
            (2 * HIDDEN_SIZE) as u32,
            0,
            true,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::RmsNormDual,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcRmsNormDual {
                out_x0: s + scratch::X_BUF,
                out_x1: s + scratch::SKIP_BUF,
                x_in: s + scratch::MTP_H_CUR,
                norm_w0: w + mtp.attn_norm,
                norm_w1: w + mtp.sc_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::MIX_QKVGBD,
            s + scratch::X_BUF,
            self.mtp_wqkv_nvfp4,
            DSA_QKV_DIM as u32,
            HIDDEN_SIZE as u32,
            0,
            true,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaStoreWin,
            [max_b, 1, 1],
            [128, 1, 1],
            &PNcMtpDsaStoreWin {
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_SLOT_IDS,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_SLOT_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                multi_slot: 1,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaMqaWin,
            [MQA_SPLITS_DECODE, max_b, 1],
            [512, 1, 1],
            &PNcMtpDsaMqaWin {
                split_out: s + scratch::MQA_SPLIT,
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_SLOT_IDS,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_SLOT_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_splits: MQA_SPLITS_DECODE,
                multi_slot: 1,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::DsaMqaReduce,
            [16, max_b, 1],
            [256, 1, 1],
            &PNcDsaMqaReduce {
                y_out: s + scratch::MIX_Y,
                split_in: s + scratch::MQA_SPLIT,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_splits: MQA_SPLITS_DECODE,
                _pad: 0,
                out_q_data: s + scratch::X_MXFP4_DATA,
                out_q_scales: s + scratch::X_MXFP4_SCALES,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::UPDATE_BUF,
            s + scratch::MIX_Y,
            self.mtp_wo_nvfp4,
            HIDDEN_SIZE as u32,
            4096,
            0,
            false,
            false,
            true,
        )?;
        // Wave 1 (3-way parallel): AddResidualNorm(->X_BUF) // Bf16TailStrided(router) // QuantNvfp4(SKIP_BUF->SKIP_MXFP4)
        self.push_k(
            NcKernelId::AddResidualNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcAddResidualNorm {
                resid_io: s + scratch::MTP_H_CUR,
                out_norm: s + scratch::X_BUF,
                y: s + scratch::UPDATE_BUF,
                extra: 0,
                norm_w: w + mtp.ffn_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            false,
        )?;
        self.push_k(
            NcKernelId::Bf16TailStrided,
            [(NUM_EXPERTS as u32).div_ceil(8), max_b, 1],
            [256, 1, 1],
            &PNcBf16TailStrided {
                out: s + scratch::ROUTER_DOWN,
                x: s + scratch::SKIP_BUF,
                w: w + mtp.w_router_down,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_out: NUM_EXPERTS as u32,
                k_in: HIDDEN_SIZE as u32,
                out_stride: MOE_ROUTER_DOWN_DIM as u32,
                out_col_off: 0,
            },
            false,
        )?;
        self.push_k(
            NcKernelId::QuantNvfp4,
            [(HIDDEN_SIZE as u32).div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp4 {
                out_data: s + scratch::SKIP_MXFP4_DATA,
                out_scales: s + scratch::SKIP_MXFP4_SCALES,
                x: s + scratch::SKIP_BUF,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: HIDDEN_SIZE as u32,
                x_stride: HIDDEN_SIZE as u32,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // Wave 2 (3-way parallel): MoeRouterTopk10 // mtp_down(N16, SKIP_MXFP4) // QuantNvfp4(X_BUF->X_MXFP4)
        self.push_k(
            NcKernelId::MoeRouterTopk10,
            [max_b, 1, 1],
            [32, 1, 1],
            &PNcMoeRouter {
                router_down: s + scratch::ROUTER_DOWN,
                bias: w + mtp.router_bias,
                ids_out: s + scratch::TOP_IDS,
                weights_out: s + scratch::TOP_WEIGHTS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                routed_scale: hdr.routed_scale,
                _pad: 0,
                gsp_layer: 0,
                ace_thresh_ptr: 0,
            },
            false,
        )?;
        {
            let down_w = self.mtp_down_nvfp4;
            let down_scales = down_w + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [(EXPERT_LATENT as u32).div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::ROUTER_DOWN + ((NUM_EXPERTS as u64) * 4),
                    x_data: s + scratch::SKIP_MXFP4_DATA,
                    x_scales: s + scratch::SKIP_MXFP4_SCALES,
                    w_data: down_w,
                    w_scales: down_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out: EXPERT_LATENT as u32,
                    k_in: HIDDEN_SIZE as u32,
                    out_stride: MOE_ROUTER_DOWN_DIM as u32,
                    _pad: 0,
                },
                false,
            )?;
        }
        self.push_k(
            NcKernelId::QuantNvfp4,
            [(HIDDEN_SIZE as u32).div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp4 {
                out_data: s + scratch::X_MXFP4_DATA,
                out_scales: s + scratch::X_MXFP4_SCALES,
                x: s + scratch::X_BUF,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: HIDDEN_SIZE as u32,
                x_stride: HIDDEN_SIZE as u32,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // Wave 3 (3-way parallel): mtp_w1(N16 + relu2) // MoeGroupTiles(exact K=10) // QuantMxfp4(ROUTER_DOWN->MOE_X_MXFP4)
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::FFN_HIDDEN,
            s + scratch::X_BUF,
            self.mtp_w1_nvfp4,
            EXPERT_INTER as u32,
            HIDDEN_SIZE as u32,
            0,
            false,
            true,
            false,
        )?;
        self.push_k(
            NcKernelId::MoeGroupTiles,
            [1, 1, 1],
            [512, 1, 1],
            &PNcMoeGroupTiles {
                top_ids: s + scratch::TOP_IDS,
                csr_offsets: s + scratch::CSR_OFFSETS,
                csr_tok: s + scratch::CSR_TOK,
                csr_dst: s + scratch::CSR_DST,
                tile_meta: s + scratch::CSR_TILE_META,
                tile_off: s + scratch::CSR_TILE_OFF,
                num_tiles: s + scratch::CSR_NUM_TILES,
                batch_ptr: s + scratch::SCALAR_BATCH,
                top_weights: s + scratch::TOP_WEIGHTS,
                coprune_cfg_ptr: 0,
                anchor_mask: 0,
                _pad: 0,
            },
            false,
        )?;
        self.push_k(
            NcKernelId::QuantMxfp4,
            [(EXPERT_LATENT as u32).div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp4 {
                out_data: s + scratch::MOE_X_MXFP4_DATA,
                out_scales: s + scratch::MOE_X_MXFP4_SCALES,
                x: s + scratch::ROUTER_DOWN,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: EXPERT_LATENT as u32,
                x_stride: MOE_ROUTER_DOWN_DIM as u32,
                x_col_off: NUM_EXPERTS as u32,
                _pad: 0,
            },
            true,
        )?;
        // Wave 4 (2-way parallel): QuantNvfp4(FFN_HIDDEN->X_MXFP4) // MoeMxfp4UpTcM8(B=2, max_tiles=21)
        let max_tiles: u32 = (max_b * 10) + (max_b * 10).div_ceil(32);
        self.push_k(
            NcKernelId::QuantNvfp4,
            [(EXPERT_INTER as u32).div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp4 {
                out_data: s + scratch::X_MXFP4_DATA,
                out_scales: s + scratch::X_MXFP4_SCALES,
                x: s + scratch::FFN_HIDDEN,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: EXPERT_INTER as u32,
                x_stride: EXPERT_INTER as u32,
                x_col_off: 0,
                _pad: 0,
            },
            false,
        )?;
        self.push_k(
            NcKernelId::MoeMxfp4UpTcM8,
            [(EXPERT_INTER as u32) / 64, max_tiles, 1],
            [128, 1, 1],
            &PNcMoeMxfp4UpTc {
                out_data: s + scratch::MOE_MID_MXFP4,
                out_scales: s + scratch::MOE_MID_SCALES,
                x_data: s + scratch::MOE_X_MXFP4_DATA,
                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                experts_base: w + mtp.experts_off,
                csr_tok: s + scratch::CSR_TOK,
                csr_dst: s + scratch::CSR_DST,
                tile_meta: s + scratch::CSR_TILE_META,
                tile_off: s + scratch::CSR_TILE_OFF,
                num_tiles: s + scratch::CSR_NUM_TILES,
            },
            true,
        )?;
        // Wave 5 (2-way parallel): mtp_w2(N16) // MoeMxfp4DownTcM8
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::UPDATE_BUF,
            s + scratch::FFN_HIDDEN,
            self.mtp_w2_nvfp4,
            HIDDEN_SIZE as u32,
            EXPERT_INTER as u32,
            0,
            false,
            false,
            false,
        )?;
        self.push_k(
            NcKernelId::MoeMxfp4DownTcM8,
            [(EXPERT_LATENT as u32) / 32, max_tiles, 1],
            [64, 1, 1],
            &PNcMoeMxfp4DownTc {
                partial_out: s + scratch::MOE_PARTIAL,
                mid_data: s + scratch::MOE_MID_MXFP4,
                mid_scales: s + scratch::MOE_MID_SCALES,
                experts_base: w + mtp.experts_off,
                csr_dst: s + scratch::CSR_DST,
                tile_meta: s + scratch::CSR_TILE_META,
                tile_off: s + scratch::CSR_TILE_OFF,
                num_tiles: s + scratch::CSR_NUM_TILES,
            },
            true,
        )?;
        // Wave 6: MoeMixNormBatch (inline NVFP4 -> X_MXFP4)
        self.push_k(
            NcKernelId::MoeMixNormBatch,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcMoeMixNormBatch {
                out_normed: s + scratch::NORMED_BUF,
                partial: s + scratch::MOE_PARTIAL,
                top_weights: s + scratch::TOP_WEIGHTS,
                latent_norm: w + mtp.latent_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
                out_q_data: s + scratch::X_MXFP4_DATA,
                out_q_scales: s + scratch::X_MXFP4_SCALES,
            },
            true,
        )?;
        // Wave 7: mtp_up(N16, X_MXFP4 ready!)
        self.push_nvfp4_linear(
            LinearMode::Multi4,
            max_b,
            s + scratch::ROUTED_BUF,
            s + scratch::NORMED_BUF,
            self.mtp_up_nvfp4,
            HIDDEN_SIZE as u32,
            EXPERT_LATENT as u32,
            0,
            false,
            true,
        )?;
        // Wave 8: Final residual update (MTP_H_CUR[0..2] live for next step!) + mtp_norm -> X_BUF[0..2]
        self.push_k(
            NcKernelId::AddResidualNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcAddResidualNorm {
                resid_io: s + scratch::MTP_H_CUR,
                out_norm: s + scratch::X_BUF,
                y: s + scratch::UPDATE_BUF,
                extra: s + scratch::ROUTED_BUF,
                norm_w: w + mtp.mtp_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    /// Fast KV-only batched sync of MTP layer 0 (`B <= pf_max_batch`).
    /// Since `n_layers == 1`, prefill and verify commits only need to store exact K/V/IK into `mtp_dsa_va`.
    fn record_mtp_sync(
        &mut self,
        hdr: &NemoChonkHeader,
        max_b: u32,
    ) -> Result<GraphSlice, ExecError> {
        let mtp = &hdr.mtp;
        let w = self.weights_va;
        let s = self.scratch_va;
        let kv_base = self.mtp_dsa_va;

        let slice = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::MtpCombine,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcMtpCombine {
                out_z: s + scratch::MTP_Z,
                h_cur: s + scratch::MTP_H_CUR,
                h_last: s + scratch::MTP_H_LAST,
                h_raw_batch: s + scratch::H_RAW_BUF,
                embed_bf16: s + scratch::EMBED_BF16,
                norm_h_w: w + mtp.mtp_norm_h,
                norm_e_w: w + mtp.mtp_norm_e,
                mode_ptr: s + scratch::SCALAR_MTP_MODE,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_mxfp8_linear(
            LinearMode::Gemm,
            max_b,
            s + scratch::MTP_H_CUR,
            s + scratch::MTP_Z,
            w + mtp.mtp_linear,
            HIDDEN_SIZE as u32,
            (2 * HIDDEN_SIZE) as u32,
            true,
        )?;
        self.push_k(
            NcKernelId::RmsNormDual,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcRmsNormDual {
                out_x0: s + scratch::X_BUF,
                out_x1: s + scratch::SKIP_BUF,
                x_in: s + scratch::MTP_H_CUR,
                norm_w0: w + mtp.attn_norm,
                norm_w1: w + mtp.sc_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::QuantMxfp8,
            [(HIDDEN_SIZE as u32).div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp8 {
                out_data: s + scratch::X_MXFP8_DATA,
                out_scales: s + scratch::X_MXFP8_SCALES,
                x: s + scratch::X_BUF,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: HIDDEN_SIZE as u32,
                x_stride: HIDDEN_SIZE as u32,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // Windowed-MTP sync: skips idx_wk + idx_k_norm, writes KV directly into the 1.04 MiB ring buffer!
        self.push_mxfp8_linear_act_w(
            LinearMode::Gemm,
            max_b,
            s + scratch::MIX_QKVGBD,
            s + scratch::X_BUF,
            w + mtp.w_qkv,
            DSA_QKV_DIM as u32,
            HIDDEN_SIZE as u32,
            false,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaStoreWin,
            [max_b, 1, 1],
            [128, 1, 1],
            &PNcMtpDsaStoreWin {
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_MTP_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                multi_slot: 0,
                _pad: 0,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let w = self.weights_va;
        let s = self.scratch_va;

        // 0. One-shot boot quantization on GPU (<10 ms):
        //    - BF16 32 GDP Q/K/V/Gate (18432 rows) + wo (3072x1536) -> NVFP4 (block-16 UE4M3;
        //      96 Beta/Decay rows stay exact BF16; saves 934 MiB/step & 934 MiB VRAM vs MXFP8!)
        //    - BF16 28 MoE up_proj -> MXFP8
        //    - INT8 lm_head -> MXFP4 draft copy (428 MiB, lossless MTP speedup!)
        {
            self.rt.begin_compute_batch();
            let s_q = self.rt.begin_chained_graph_slice();
            for bi in 0..NUM_BLOCKS {
                let b = &hdr.blocks[bi];
                if b.mixer_kind == MIXER_GDP {
                    let wq_out = self.block_wq_nvfp4[bi];
                    let wq_sc = wq_out + (GDP_QKV_GATE_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
                    self.push_k(
                        NcKernelId::QuantBf16ToNvfp4,
                        [(GDP_QKV_GATE_DIM as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantBf16ToMxfp8 {
                            out_data: wq_out,
                            out_scales: wq_sc,
                            w_bf16: w + b.wq,
                            n_out: GDP_QKV_GATE_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let wo_out = self.block_wo_nvfp4[bi];
                    let wo_sc = wo_out + (HIDDEN_SIZE as u64) * (1536 / 2);
                    self.push_k(
                        NcKernelId::QuantBf16ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantBf16ToMxfp8 {
                            out_data: wo_out,
                            out_scales: wo_sc,
                            w_bf16: w + b.wo,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: 1536,
                        },
                        true,
                    )?;
                } else if b.mixer_kind == MIXER_DSA {
                    let wq_out = self.block_wq_nvfp4[bi];
                    let wq_sc = wq_out + (DSA_QKV_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
                    let wq_src = w + b.wq;
                    let wq_src_sc = wq_src + (DSA_QKV_DIM as u64) * (HIDDEN_SIZE as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(DSA_QKV_DIM as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: wq_out,
                            out_scales: wq_sc,
                            w_mxfp8_data: wq_src,
                            w_mxfp8_scales: wq_src_sc,
                            n_out: DSA_QKV_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let wo_out = self.block_wo_nvfp4[bi];
                    let wo_sc = wo_out + (HIDDEN_SIZE as u64) * (4096 / 2);
                    let wo_src = w + b.wo;
                    let wo_src_sc = wo_src + (HIDDEN_SIZE as u64) * 4096;
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: wo_out,
                            out_scales: wo_sc,
                            w_mxfp8_data: wo_src,
                            w_mxfp8_scales: wo_src_sc,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: 4096,
                        },
                        true,
                    )?;
                }
                if b.ffn_kind == FFN_DENSE {
                    let w1_out = self.block_ffn_w1_nvfp4[bi];
                    let w1_sc = w1_out + (DENSE_INTER as u64) * ((HIDDEN_SIZE / 2) as u64);
                    let w1_src = w + b.ffn_w1;
                    let w1_src_sc = w1_src + (DENSE_INTER as u64) * (HIDDEN_SIZE as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(DENSE_INTER as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: w1_out,
                            out_scales: w1_sc,
                            w_mxfp8_data: w1_src,
                            w_mxfp8_scales: w1_src_sc,
                            n_out: DENSE_INTER as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let w2_out = self.block_ffn_w2_nvfp4[bi];
                    let w2_sc = w2_out + (HIDDEN_SIZE as u64) * ((DENSE_INTER / 2) as u64);
                    let w2_src = w + b.ffn_w2;
                    let w2_src_sc = w2_src + (HIDDEN_SIZE as u64) * (DENSE_INTER as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: w2_out,
                            out_scales: w2_sc,
                            w_mxfp8_data: w2_src,
                            w_mxfp8_scales: w2_src_sc,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: DENSE_INTER as u32,
                        },
                        true,
                    )?;
                } else if b.ffn_kind == FFN_MOE {
                    let w1_out = self.block_ffn_w1_nvfp4[bi];
                    let w1_sc = w1_out + (EXPERT_INTER as u64) * ((HIDDEN_SIZE / 2) as u64);
                    let w1_src = w + b.ffn_w1;
                    let w1_src_sc = w1_src + (EXPERT_INTER as u64) * (HIDDEN_SIZE as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(EXPERT_INTER as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: w1_out,
                            out_scales: w1_sc,
                            w_mxfp8_data: w1_src,
                            w_mxfp8_scales: w1_src_sc,
                            n_out: EXPERT_INTER as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let w2_out = self.block_ffn_w2_nvfp4[bi];
                    let w2_sc = w2_out + (HIDDEN_SIZE as u64) * ((EXPERT_INTER / 2) as u64);
                    let w2_src = w + b.ffn_w2;
                    let w2_src_sc = w2_src + (HIDDEN_SIZE as u64) * (EXPERT_INTER as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: w2_out,
                            out_scales: w2_sc,
                            w_mxfp8_data: w2_src,
                            w_mxfp8_scales: w2_src_sc,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: EXPERT_INTER as u32,
                        },
                        true,
                    )?;
                    let down_out = self.block_down_nvfp4[bi];
                    let down_sc = down_out + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
                    let down_src = w + b.router_w + (NUM_EXPERTS as u64) * (HIDDEN_SIZE as u64) * 2;
                    self.push_k(
                        NcKernelId::QuantBf16ToNvfp4,
                        [(EXPERT_LATENT as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantBf16ToMxfp8 {
                            out_data: down_out,
                            out_scales: down_sc,
                            w_bf16: down_src,
                            n_out: EXPERT_LATENT as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let up_out = self.block_up_nvfp4[bi];
                    let up_sc = up_out + (HIDDEN_SIZE as u64) * ((EXPERT_LATENT / 2) as u64);
                    self.push_k(
                        NcKernelId::QuantBf16ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantBf16ToMxfp8 {
                            out_data: up_out,
                            out_scales: up_sc,
                            w_bf16: w + b.up_proj,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: EXPERT_LATENT as u32,
                        },
                        true,
                    )?;
                }
            }
            if self.mtp_enabled {
                let mtp = &hdr.mtp;
                let mtp_specs: [(u64, u64, u32, u32); 5] = [
                    (self.mtp_linear_nvfp4, w + mtp.mtp_linear, HIDDEN_SIZE as u32, (2 * HIDDEN_SIZE) as u32),
                    (self.mtp_wqkv_nvfp4, w + mtp.w_qkv, DSA_QKV_DIM as u32, HIDDEN_SIZE as u32),
                    (self.mtp_wo_nvfp4, w + mtp.wo, HIDDEN_SIZE as u32, 4096),
                    (self.mtp_w1_nvfp4, w + mtp.shared_w1, EXPERT_INTER as u32, HIDDEN_SIZE as u32),
                    (self.mtp_w2_nvfp4, w + mtp.shared_w2, HIDDEN_SIZE as u32, EXPERT_INTER as u32),
                ];
                for &(dst, src, n_out, k_in) in &mtp_specs {
                    let dst_sc = dst + (n_out as u64) * ((k_in / 2) as u64);
                    let src_sc = src + (n_out as u64) * (k_in as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [n_out.div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: dst,
                            out_scales: dst_sc,
                            w_mxfp8_data: src,
                            w_mxfp8_scales: src_sc,
                            n_out,
                            k_in,
                        },
                        true,
                    )?;
                }
                let mtp_down_sc = self.mtp_down_nvfp4 + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
                let mtp_down_src = w + mtp.w_router_down + (NUM_EXPERTS as u64) * (HIDDEN_SIZE as u64) * 2;
                self.push_k(
                    NcKernelId::QuantBf16ToNvfp4,
                    [(EXPERT_LATENT as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                    [256, 1, 1],
                    &PNcQuantBf16ToMxfp8 {
                        out_data: self.mtp_down_nvfp4,
                        out_scales: mtp_down_sc,
                        w_bf16: mtp_down_src,
                        n_out: EXPERT_LATENT as u32,
                        k_in: HIDDEN_SIZE as u32,
                    },
                    true,
                )?;
                let mtp_up_sc = self.mtp_up_nvfp4 + (HIDDEN_SIZE as u64) * ((EXPERT_LATENT / 2) as u64);
                self.push_k(
                    NcKernelId::QuantBf16ToNvfp4,
                    [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                    [256, 1, 1],
                    &PNcQuantBf16ToMxfp8 {
                        out_data: self.mtp_up_nvfp4,
                        out_scales: mtp_up_sc,
                        w_bf16: w + mtp.up_proj,
                        n_out: HIDDEN_SIZE as u32,
                        k_in: EXPERT_LATENT as u32,
                    },
                    true,
                )?;
            }
            if self.lm_head_q2_va != 0 {
                let lm_head_i8 = w + hdr.lm_head_off;
                let lm_head_scales = lm_head_i8 + ((VOCAB_SIZE as u64) * (HIDDEN_SIZE as u64));
                self.push_k(
                    NcKernelId::QuantI8ToQ2,
                    [4096, 1, 1],
                    [192, 1, 1],
                    &PNcQuantI8ToQ2 {
                        wq_out: self.lm_head_q2_va,
                        sc_out: self.lm_head_q2_scales_va,
                        lm_head_i8,
                        lm_head_scales,
                        q2_perm: self.lm_head_q2_perm_va,
                        init_ident: 1,
                        _pad: 0,
                    },
                    true,
                )?;
            }
            // Calibration-free ACE Global Spectral Proxy (28 MoE) + DAMP Decay Head Mask (32 GDP)
            let mut moe_idx = 0usize;
            for bi in 0..NUM_BLOCKS {
                let b = &hdr.blocks[bi];
                if b.ffn_kind == FFN_MOE && !hdr.has_rco_experts() && !hdr.has_mxcode_experts() {
                    let gsp_va = self.scratch_va + scratch::ACE_GSP_TABLE + (moe_idx as u64) * 2048;
                    self.block_ace_gsp[bi] = gsp_va;
                    moe_idx += 1;
                    self.push_k(
                        NcKernelId::BootAceGsp,
                        [NUM_EXPERTS as u32, 1, 1],
                        [128, 1, 1],
                        &PNcBootAceGsp {
                            gsp_out: gsp_va,
                            experts_base: w + b.experts_off,
                        },
                        true,
                    )?;
                }
                if b.mixer_kind == MIXER_GDP {
                    self.push_k(
                        NcKernelId::BootDampMask,
                        [1, 1, 1],
                        [32, 1, 1],
                        &PNcBootDampMask {
                            damp_slot_out: self.scratch_va + scratch::DAMP_SLOT_TABLE,
                            a_log: w + b.a_log,
                            dt_bias: w + b.dt_bias,
                            layer_idx: b.mixer_idx,
                            _pad: 0,
                        },
                        true,
                    )?;
                }
            }
            let q_slice = self.rt.end_chained_graph_slice(s_q)?;
            self.rt.sync_graphs_to_vram(bar0, bar1)?;
            let q_ns = self
                .rt
                .submit_slices_and_wait(bar0, bar1, &[q_slice], 4_000_000_000)?;
            // Initialize HybridSpec/ACE/TreeWY control scalars (exact K=10 & default linear chain)
            self.rt.memset_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_MTP_CONF,
                404,
                0,
            )?;
            let mut tree_init = [0u8; 96];
            for i in 0..8usize {
                let par: i32 = if i == 0 { -1 } else { (i - 1) as i32 };
                let anc: u32 = (1u32 << (i + 1)) - 1;
                let wp: u32 = i as u32;
                tree_init[i * 4..i * 4 + 4].copy_from_slice(&par.to_le_bytes());
                tree_init[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&anc.to_le_bytes());
                tree_init[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&wp.to_le_bytes());
            }
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_TREE_PARENT,
                &tree_init,
            )?;
            kprintln!(
                "[nc]   boot-quant NVFP4 (32 GDP + 12 Dense + 28 MoE shared + 5 MTP) + MXFP8 (28 MoE up) + Q2 (lm_head proxy) + ACE GSP ({} MoE) + DAMP (32 GDP) in {}us",
                moe_idx,
                q_ns / 1000
            );
        }

        // 0b. Zero-permanent-QMD boot sub-stage micro-profiler (1 GDP+Dense, 1 GDP+MoE, 1 DSA+MoE block)
        {
            let bi_gdp_dense = (0..NUM_BLOCKS)
                .find(|&i| hdr.blocks[i].mixer_kind == MIXER_GDP && hdr.blocks[i].ffn_kind == FFN_DENSE)
                .unwrap_or(0);
            let bi_gdp_moe = (0..NUM_BLOCKS)
                .find(|&i| hdr.blocks[i].mixer_kind == MIXER_GDP && hdr.blocks[i].ffn_kind == FFN_MOE)
                .unwrap_or(4);
            let bi_dsa_moe = (0..NUM_BLOCKS)
                .find(|&i| hdr.blocks[i].mixer_kind == MIXER_DSA && hdr.blocks[i].ffn_kind == FFN_MOE)
                .unwrap_or(7);
            let pf_b = (self.pf_max_batch as u32).min(1024);
            self.rt.begin_compute_batch();
            let s0 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_gdp_dense, LinearMode::Decode1, false, false, false, 1, false, PostWriteRead::None)?;
            let p_d1_gd = self.end_pdl_slice(s0)?;
            let s1 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_gdp_moe, LinearMode::Decode1, false, false, false, 1, false, PostWriteRead::None)?;
            let p_d1_gm = self.end_pdl_slice(s1)?;
            let s2 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_dsa_moe, LinearMode::Decode1, false, false, false, 1, false, PostWriteRead::None)?;
            let p_d1_dm = self.end_pdl_slice(s2)?;
            let s3 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_gdp_moe, LinearMode::Multi4, false, self.mtp_enabled, false, 4, false, PostWriteRead::None)?;
            let p_v4_gm = self.end_pdl_slice(s3)?;
            let s4 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_dsa_moe, LinearMode::Multi4, false, self.mtp_enabled, false, 4, false, PostWriteRead::None)?;
            let p_v4_dm = self.end_pdl_slice(s4)?;
            let s5 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_gdp_moe, LinearMode::Gemm, false, false, false, pf_b, false, PostWriteRead::None)?;
            let p_pf_gm = self.end_pdl_slice(s5)?;
            let s6 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_dsa_moe, LinearMode::Gemm, false, false, false, pf_b, false, PostWriteRead::None)?;
            let p_pf_dm = self.end_pdl_slice(s6)?;
            let b_gm = &hdr.blocks[bi_gdp_moe];
            let st_gm = self.gdp_slots_va + (b_gm.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
            let sn_gm = self.gdp_snap_va + (b_gm.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
            // Sub-kernel micro-breakdown for ver4 (B=4) and pf128 (B=128) on bi_gdp_moe:
            // Time `wq_m4` (actual Multi4 dispatch = Nvfp4Gemm BN=64) BEFORE `wq_n32` (legacy Nvfp4GemmN32)
            // so `wq_m4` has zero L2 warm-up advantage over `wq_n32`!
            let k0 = self.begin_pdl_slice();
            self.push_nvfp4_linear(LinearMode::Multi4, 4, s + scratch::MIX_QKVGBD, s + scratch::X_BUF, self.block_wq_nvfp4[bi_gdp_moe], GDP_QKV_GATE_DIM as u32, HIDDEN_SIZE as u32, GDP_QKVGBD_DIM as u32, true, true)?;
            let p_v4_wq_m4 = self.end_pdl_slice(k0)?;
            let k1 = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantNvfp4,
                [(HIDDEN_SIZE as u32).div_ceil(128), 4, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::X_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    k_in: HIDDEN_SIZE as u32,
                    x_stride: HIDDEN_SIZE as u32,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let wq_base = self.block_wq_nvfp4[bi_gdp_moe];
            let wq_scales = wq_base + (GDP_QKV_GATE_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
            self.push_k(
                NcKernelId::Nvfp4GemmN32,
                [(GDP_QKV_GATE_DIM as u32).div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::MIX_QKVGBD,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: wq_base,
                    w_scales: wq_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out: GDP_QKV_GATE_DIM as u32,
                    k_in: HIDDEN_SIZE as u32,
                    out_stride: GDP_QKVGBD_DIM as u32,
                    _pad: 0,
                },
                true,
            )?;
            let p_v4_wq_n32 = self.end_pdl_slice(k1)?;
            let k2 = self.begin_pdl_slice();
            self.push_k(NcKernelId::GdpRecurSnap, [8, 24, 1], [256, 1, 1], &PNcGdpRecurSnap {
                y: s + scratch::MIX_Y, qkvgbd: s + scratch::MIX_QKVGBD,
                conv_q_w: w + b_gm.q_conv1d, conv_k_w: w + b_gm.k_conv1d, conv_v_w: w + b_gm.v_conv1d,
                a_log: w + b_gm.a_log, dt_bias: w + b_gm.dt_bias,
                state_base: st_gm, snap_base: sn_gm, snap_stride: GDP_TOTAL_STATE_BYTES,
                batch_ptr: s + scratch::SCALAR_BATCH, tree_parent_ptr: 0,
            }, true)?;
            self.push_k(NcKernelId::GdpGatedNorm, [24, 4, 1], [32, 1, 1], &PNcGdpGatedNorm {
                y: s + scratch::MIX_Y, o_norm: w + b_gm.o_norm, batch_ptr: s + scratch::SCALAR_BATCH,
                out_q_data: 0, out_q_scales: 0,
            }, true)?;
            let p_v4_gdp = self.end_pdl_slice(k2)?;
            let k3 = self.begin_pdl_slice();
            let max_t4: u32 = 42;
            if hdr.has_rco_experts() {
                let up_k = NcKernelId::moe_rco_up_m8(b_gm.w1_rco_qtype()).unwrap_or(NcKernelId::MoeRcoUpM8Iq3Xxs);
                let dn_k = NcKernelId::moe_rco_down_m8(b_gm.w2_rco_qtype()).unwrap_or(NcKernelId::MoeRcoDownM8Iq3Xxs);
                self.push_k(NcKernelId::MoeGroupTiles, [1, 1, 1], [512, 1, 1], &PNcMoeGroupTiles {
                    top_ids: s + scratch::TOP_IDS, csr_offsets: s + scratch::CSR_OFFSETS, csr_tok: s + scratch::CSR_TOK,
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, batch_ptr: s + scratch::SCALAR_BATCH,
                    top_weights: 0, coprune_cfg_ptr: 0, anchor_mask: 0, _pad: 0,
                }, true)?;
                self.push_k(up_k, [32, max_t4, 1], [128, 1, 1], &PNcMoeRcoUp {
                    mid_bf16: s + scratch::MOE_MID_BF16, x_in: s + scratch::ROUTER_DOWN,
                    experts_base: w + b_gm.experts_off, tables_fp16: w + hdr.rco_tables_off(),
                    csr_tok: s + scratch::CSR_TOK, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, expert_stride: b_gm.rco_expert_stride(),
                    x_stride: MOE_ROUTER_DOWN_DIM as u32, x_col_off: NUM_EXPERTS as u32,
                    qtype: b_gm.w1_rco_qtype() as u32, _pad: 0,
                }, true)?;
                self.push_k(dn_k, [24, max_t4, 1], [128, 1, 1], &PNcMoeRcoDown {
                    partial_out: s + scratch::MOE_PARTIAL, mid_bf16: s + scratch::MOE_MID_BF16,
                    experts_base: w + b_gm.experts_off, tables_fp16: w + hdr.rco_tables_off(),
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META,
                    tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                    expert_stride: b_gm.rco_expert_stride(), w2_off: b_gm.rco_w1_bytes(),
                    qtype: b_gm.w2_rco_qtype() as u32, _pad: 0,
                }, true)?;
            } else if hdr.has_mxcode_experts() {
                let exp_stride = b_gm.mxcode_expert_stride();
                self.push_k(NcKernelId::QuantMxfp4, [(EXPERT_LATENT as u32).div_ceil(128), 4, 1], [128, 1, 1], &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA, out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::ROUTER_DOWN, batch_ptr: s + scratch::SCALAR_BATCH,
                    k_in: EXPERT_LATENT as u32, x_stride: MOE_ROUTER_DOWN_DIM as u32, x_col_off: NUM_EXPERTS as u32, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeGroupTiles, [1, 1, 1], [512, 1, 1], &PNcMoeGroupTiles {
                    top_ids: s + scratch::TOP_IDS, csr_offsets: s + scratch::CSR_OFFSETS, csr_tok: s + scratch::CSR_TOK,
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, batch_ptr: s + scratch::SCALAR_BATCH,
                    top_weights: 0, coprune_cfg_ptr: 0, anchor_mask: 0, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeMxcodeUpTcM8, [(EXPERT_INTER as u32) / 64, max_t4, 1], [128, 1, 1], &PNcMoeMxcodeUp {
                    out_data: s + scratch::MOE_MID_MXFP4, out_scales: s + scratch::MOE_MID_SCALES,
                    x_data: s + scratch::X_MXFP4_DATA, x_scales: s + scratch::X_MXFP4_SCALES,
                    experts_base: w + b_gm.experts_off, csr_tok: s + scratch::CSR_TOK, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                    expert_stride: exp_stride, cfg: b_gm.w1_mxcode_cfg() as u32, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeMxcodeDownTcM8, [(EXPERT_LATENT as u32) / 32, max_t4, 1], [64, 1, 1], &PNcMoeMxcodeDown {
                    partial_out: s + scratch::MOE_PARTIAL, mid_data: s + scratch::MOE_MID_MXFP4, mid_scales: s + scratch::MOE_MID_SCALES,
                    experts_base: w + b_gm.experts_off, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                    expert_stride: exp_stride, w2_off: b_gm.mxcode_w1_bytes(), cfg: b_gm.w2_mxcode_cfg() as u32, _pad: 0,
                }, true)?;
            } else {
                self.push_k(NcKernelId::QuantMxfp4, [(EXPERT_LATENT as u32).div_ceil(128), 4, 1], [128, 1, 1], &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA, out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::ROUTER_DOWN, batch_ptr: s + scratch::SCALAR_BATCH,
                    k_in: EXPERT_LATENT as u32, x_stride: MOE_ROUTER_DOWN_DIM as u32, x_col_off: NUM_EXPERTS as u32, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeGroupTiles, [1, 1, 1], [512, 1, 1], &PNcMoeGroupTiles {
                    top_ids: s + scratch::TOP_IDS, csr_offsets: s + scratch::CSR_OFFSETS, csr_tok: s + scratch::CSR_TOK,
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, batch_ptr: s + scratch::SCALAR_BATCH,
                    top_weights: 0, coprune_cfg_ptr: 0, anchor_mask: 0, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeMxfp4UpTcM8, [(EXPERT_INTER as u32) / 64, max_t4, 1], [128, 1, 1], &PNcMoeMxfp4UpTc {
                    out_data: s + scratch::MOE_MID_MXFP4, out_scales: s + scratch::MOE_MID_SCALES,
                    x_data: s + scratch::X_MXFP4_DATA, x_scales: s + scratch::X_MXFP4_SCALES,
                    experts_base: w + b_gm.experts_off, csr_tok: s + scratch::CSR_TOK, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                }, true)?;
                self.push_k(NcKernelId::MoeMxfp4DownTcM8, [(EXPERT_LATENT as u32) / 32, max_t4, 1], [64, 1, 1], &PNcMoeMxfp4DownTc {
                    partial_out: s + scratch::MOE_PARTIAL, mid_data: s + scratch::MOE_MID_MXFP4, mid_scales: s + scratch::MOE_MID_SCALES,
                    experts_base: w + b_gm.experts_off, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                }, true)?;
            }
            let p_v4_moe_tc = self.end_pdl_slice(k3)?;
            let k4 = self.begin_pdl_slice();
            self.push_k(NcKernelId::MoeGroupTiles, [1, 1, 1], [512, 1, 1], &PNcMoeGroupTiles {
                top_ids: s + scratch::TOP_IDS, csr_offsets: s + scratch::CSR_OFFSETS, csr_tok: s + scratch::CSR_TOK,
                csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                num_tiles: s + scratch::CSR_NUM_TILES, batch_ptr: s + scratch::SCALAR_BATCH,
                top_weights: 0, coprune_cfg_ptr: 0, anchor_mask: 0, _pad: 0,
            }, true)?;
            if !hdr.has_rco_experts() && !hdr.has_mxcode_experts() {
                self.push_k(NcKernelId::MoeMxfp4UpMulti, [16, max_t4, 1], [256, 1, 1], &PNcMoeMxfp4UpMulti {
                    mid_bf16: s + scratch::MOE_MID_BF16, x_in: s + scratch::ROUTER_DOWN,
                    experts_base: w + b_gm.experts_off, top_ids: s + scratch::TOP_IDS,
                    csr_tok: s + scratch::CSR_TOK, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, x_stride: MOE_ROUTER_DOWN_DIM as u32, x_col_off: NUM_EXPERTS as u32,
                }, true)?;
                self.push_k(NcKernelId::MoeMxfp4DownMulti, [12, max_t4, 1], [256, 1, 1], &PNcMoeMxfp4DownMulti {
                    partial_out: s + scratch::MOE_PARTIAL, mid_bf16: s + scratch::MOE_MID_BF16,
                    experts_base: w + b_gm.experts_off, top_ids: s + scratch::TOP_IDS,
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META,
                    tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                }, true)?;
            }
            let p_v4_moe_mu = self.end_pdl_slice(k4)?;
            let k5 = self.begin_pdl_slice();
            self.push_nvfp4_linear(LinearMode::Gemm, pf_b, s + scratch::MIX_QKVGBD, s + scratch::X_BUF, self.block_wq_nvfp4[bi_gdp_moe], GDP_QKV_GATE_DIM as u32, HIDDEN_SIZE as u32, GDP_QKVGBD_DIM as u32, true, true)?;
            let p_pf_wq = self.end_pdl_slice(k5)?;
            let k6 = self.begin_pdl_slice();
            self.push_k(NcKernelId::GdpConvSiluPar, [168, pf_b.div_ceil(8), 1], [32, 1, 1], &PNcGdpConvSiluPar {
                out_qkvgbd: s + scratch::IDX_SCORES, in_qkvgbd: s + scratch::MIX_QKVGBD,
                conv_q_w: w + b_gm.q_conv1d, conv_k_w: w + b_gm.k_conv1d, conv_v_w: w + b_gm.v_conv1d,
                a_log: w + b_gm.a_log, dt_bias: w + b_gm.dt_bias,
                state_base: st_gm, active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                slot_stride: GDP_TOTAL_STATE_BYTES, batch_ptr: s + scratch::SCALAR_BATCH,
            }, true)?;
            let p_pf_conv = self.end_pdl_slice(k6)?;
            let k7 = self.begin_pdl_slice();
            self.push_k(NcKernelId::GdpWyPrep, [pf_b.div_ceil(16), 24, 1], [256, 1, 1], &PNcGdpWyPrep {
                wy_buf: s + scratch::WY_SCRATCH, qkvgbd: s + scratch::IDX_SCORES,
                batch_ptr: s + scratch::SCALAR_BATCH,
            }, true)?;
            self.push_k(NcKernelId::GdpWyRecur, [4, 24, 1], [128, 1, 1], &PNcGdpWyRecur {
                y: s + scratch::MIX_Y, wy_buf: s + scratch::WY_SCRATCH, state_s: st_gm + GDP_STATE_S_OFF,
                active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT, slot_stride: GDP_TOTAL_STATE_BYTES,
                batch_ptr: s + scratch::SCALAR_BATCH,
            }, true)?;
            let p_pf_rec = self.end_pdl_slice(k7)?;
            self.rt.sync_graphs_to_vram(bar0, bar1)?;
            self.write_solo_scalars(bar0, bar1, 0, 0, 1)?;
            let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[p_d1_gm], 1_000_000_000)?;
            let d1_gd = self.rt.submit_slices_and_wait(bar0, bar1, &[p_d1_gd], 1_000_000_000)? / 1000;
            let d1_gm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_d1_gm], 1_000_000_000)? / 1000;
            let d1_dm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_d1_dm], 1_000_000_000)? / 1000;
            self.write_ver_scalars(bar0, bar1, 0, 4)?;
            let v4_gm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_gm], 1_000_000_000)? / 1000;
            let v4_dm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_dm], 1_000_000_000)? / 1000;
            let v4_wq_m4 = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_wq_m4], 1_000_000_000)? / 1000;
            let v4_wq_n32 = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_wq_n32], 1_000_000_000)? / 1000;
            let v4_gdp = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_gdp], 1_000_000_000)? / 1000;
            let v4_moe_tc = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_moe_tc], 1_000_000_000)? / 1000;
            let v4_moe_mu = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_moe_mu], 1_000_000_000)? / 1000;
            self.write_solo_scalars(bar0, bar1, 0, 0, pf_b)?;
            let pf_gm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_gm], 1_000_000_000)? / 1000;
            let pf_dm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_dm], 1_000_000_000)? / 1000;
            let pf_wq = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_wq], 1_000_000_000)? / 1000;
            let pf_conv = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_conv], 1_000_000_000)? / 1000;
            let pf_rec = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_rec], 1_000_000_000)? / 1000;
            kprintln!(
                "[nc]   stage-profile (1 blk): dec1[gdp+dense={}us gdp+moe={}us dsa+moe={}us] | ver4[gdp+moe={}us dsa+moe={}us] | pf{}[gdp+moe={}us dsa+moe={}us]",
                d1_gd, d1_gm, d1_dm, v4_gm, v4_dm, pf_b, pf_gm, pf_dm
            );
            kprintln!(
                "[nc]   micro-profile (gdp+moe): ver4[wq_m4={}us wq_n32={}us gdp={}us moe_tc={}us moe_multi={}us] | pf{}[wq={}us conv={}us recur={}us]",
                v4_wq_m4, v4_wq_n32, v4_gdp, v4_moe_tc, v4_moe_mu, pf_b, pf_wq, pf_conv, pf_rec
            );
        }

        self.rt.begin_compute_batch();
        self.recorded_qmds = 0;

        // 1. Solo decode body (B = 1, any active slot; persistent matvecs)
        self.decode_body = self.record_body(hdr, LinearMode::Decode1, false, false, true, 1)?;

        // 2. Unified dense + sparse batched prefill body (B <= pf_max_batch, Tensor Core GEMM)
        self.prefill_body = self.record_body(
            hdr,
            LinearMode::Gemm,
            false,
            false,
            true,
            self.pf_max_batch as u32,
        )?;

        // 3. Multi-slot continuous-batching decode bodies:
        //    - `mb_decode_body` (`Multi4`, B <= 4): 4-token-shared persistent matvecs
        //    - `mb_decode_gemm_body` (`Gemm`, B = 5..8): Tensor Core QMMA/OMMA reads weights ONCE!
        let mb_max = self.num_active_slots as u32;
        self.mb_decode_body = self.record_body(hdr, LinearMode::Multi4, true, false, false, mb_max)?;
        if mb_max >= 5 {
            self.mb_decode_gemm_body =
                self.record_body(hdr, LinearMode::Gemm, true, false, false, mb_max)?;
        }

        // 3b. Indirect-pointer DAMP mixed-precision (FP16+FP8) GDP prefix state pack / unpack slices
        {
            let sp = self.rt.begin_chained_graph_slice();
            self.push_k(
                NcKernelId::GdpStatePackFp8,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PNcGdpStatePack {
                    dst_va_ptr: s + scratch::SCALAR_GDP_PACK_DST,
                    src_va_ptr: s + scratch::SCALAR_GDP_PACK_SRC,
                    damp_slot_ptr: s + scratch::DAMP_SLOT_TABLE,
                },
                true,
            )?;
            self.gdp_pack_fp8_slice = self.rt.end_chained_graph_slice(sp)?;

            let su = self.rt.begin_chained_graph_slice();
            self.push_k(
                NcKernelId::GdpStateUnpackFp8,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PNcGdpStatePack {
                    dst_va_ptr: s + scratch::SCALAR_GDP_PACK_DST,
                    src_va_ptr: s + scratch::SCALAR_GDP_PACK_SRC,
                    damp_slot_ptr: s + scratch::DAMP_SLOT_TABLE,
                },
                true,
            )?;
            self.gdp_unpack_fp8_slice = self.rt.end_chained_graph_slice(su)?;
        }

        // 4. Speculative verify bodies:
        //    - `verify4_body` (`B <= 4`): 4-token-shared persistent matvecs (hot path for MTP depth-3!)
        //    - `verify_body` (`B <= 16`): Tensor Core GEMM (for DFlash-2 & host suffix/grammar drafts)
        if self.mtp_enabled || self.df_enabled || self.dash_enabled {
            self.verify_body = self.record_body(
                hdr,
                LinearMode::Gemm,
                false,
                true,
                true,
                NC_MAX_VERIFY_BATCH as u32,
            )?;
        }
        if self.df_enabled {
            self.df_commit_pf_slice =
                self.record_df_commit(hdr, self.pf_max_batch as u32, false)?;
            self.df_commit_ver_slice =
                self.record_df_commit(hdr, NC_MAX_VERIFY_BATCH as u32, true)?;
            if self.embed_va != 0 {
                self.df_draft_slice = self.record_df_draft(hdr)?;
                self.df_post_slice = self.record_df_post()?;
            }
        }
        if self.dash_enabled && self.embed_va != 0 {
            self.dash_draft_slice = self.record_dash_draft(hdr)?;
            if self.df_post_slice.pb_bytes == 0 {
                self.df_post_slice = self.record_df_post()?;
            }
        }
        if self.mtp_enabled {
            self.verify4_body = self.record_body(hdr, LinearMode::Multi4, false, true, false, 4)?;
            self.verify8_body = self.record_body(hdr, LinearMode::Multi4, false, true, false, 8)?;
            self.mb_verify_body =
                self.record_body(hdr, LinearMode::Multi4, true, true, false, 8)?;
            self.mb_verify16_body = self.record_body(
                hdr,
                LinearMode::Gemm,
                true,
                true,
                false,
                NC_MAX_VERIFY_BATCH as u32,
            )?;
            self.mtp_draft_body = self.record_mtp_draft(hdr)?;
            self.mb_mtp_draft_body = self.record_mb_mtp_draft(hdr)?;
            self.mtp_sync_body = self.record_mtp_sync(hdr, self.pf_max_batch as u32)?;
            self.mtp_sync_small = self.record_mtp_sync(hdr, 8)?;

            if self.embed_va != 0 {
                let eb = (HIDDEN_SIZE * 2) as u64;
                // prep0: EmbedLookup(DRAFT_IDS[0] -> MTP_EMBED_IN, EMBED_BF16[0])
                let sp0 = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::EmbedLookup,
                    [3, 1, 1],
                    [256, 1, 1],
                    &PNcEmbedLookup {
                        dst0: s + scratch::MTP_EMBED_IN,
                        dst1: s + scratch::EMBED_BF16,
                        embed_table: self.embed_va,
                        tok_id_ptr: s + scratch::SCALAR_DRAFT_IDS,
                        vocab_size: VOCAB_SIZE as u32,
                        _pad: 0,
                    },
                    true,
                )?;
                self.mtp_prep0 = self.end_pdl_slice(sp0)?;

                // pld_embed_stage4 / pld_embed_stage8: parallel EmbedLookup(DRAFT_IDS[0..k] -> EMBED_BF16[0..k])
                for &(cnt, is8) in &[(4usize, false), (8usize, true)] {
                    let sp = self.begin_pdl_slice();
                    for r in 0..cnt {
                        self.push_k(
                            NcKernelId::EmbedLookup,
                            [3, 1, 1],
                            [256, 1, 1],
                            &PNcEmbedLookup {
                                dst0: s + scratch::EMBED_BF16 + (r as u64) * eb,
                                dst1: 0,
                                embed_table: self.embed_va,
                                tok_id_ptr: s + scratch::SCALAR_DRAFT_IDS + (r as u64) * 4,
                                vocab_size: VOCAB_SIZE as u32,
                                _pad: 0,
                            },
                            r + 1 == cnt,
                        )?;
                    }
                    let sl = self.end_pdl_slice(sp)?;
                    if is8 {
                        self.pld_embed_stage8 = sl;
                    } else {
                        self.pld_embed_stage4 = sl;
                    }
                }

                // prep_cont[s] (s = 0..6): MtpStepCtrl(s, 0) -> EmbedLookup(DRAFT_IDS[s+1] -> MTP_EMBED_IN, EMBED_BF16[s+1])
                for s_idx in 0..6usize {
                    let sp = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MtpStepCtrl,
                        [1, 1, 1],
                        [32, 1, 1],
                        &PNcMtpStepCtrl {
                            scalars_base: s + scratch::SCALARS,
                            step_idx: s_idx as u32,
                            target_depth: 0,
                        },
                        true,
                    )?;
                    self.push_k(
                        NcKernelId::EmbedLookup,
                        [3, 1, 1],
                        [256, 1, 1],
                        &PNcEmbedLookup {
                            dst0: s + scratch::MTP_EMBED_IN,
                            dst1: s + scratch::EMBED_BF16 + ((s_idx as u64) + 1) * eb,
                            embed_table: self.embed_va,
                            tok_id_ptr: s + scratch::SCALAR_DRAFT_IDS + ((s_idx as u64) + 1) * 4,
                            vocab_size: VOCAB_SIZE as u32,
                            _pad: 0,
                        },
                        true,
                    )?;
                    self.mtp_prep_cont[s_idx] = self.end_pdl_slice(sp)?;
                }

                // prep_fin[di] & post_check[di] for depths [3, 4, 6, 8]:
                let depths: [u32; 4] = [3, 4, 6, 8];
                for (di, &depth) in depths.iter().enumerate() {
                    let last_step = depth - 2;
                    let spf = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MtpStepCtrl,
                        [1, 1, 1],
                        [32, 1, 1],
                        &PNcMtpStepCtrl {
                            scalars_base: s + scratch::SCALARS,
                            step_idx: last_step,
                            target_depth: depth,
                        },
                        true,
                    )?;
                    // Re-gather EMBED_BF16[2..depth] in parallel so Multi-Leaf Free TreeWY
                    // replacements on any slot >= 2 always have exact embeddings (< 1 us)!
                    for r in 2..(depth as usize) {
                        self.push_k(
                            NcKernelId::EmbedLookup,
                            [3, 1, 1],
                            [256, 1, 1],
                            &PNcEmbedLookup {
                                dst0: s + scratch::EMBED_BF16 + (r as u64) * eb,
                                dst1: 0,
                                embed_table: self.embed_va,
                                tok_id_ptr: s + scratch::SCALAR_DRAFT_IDS + (r as u64) * 4,
                                vocab_size: VOCAB_SIZE as u32,
                                _pad: 0,
                            },
                            r + 1 == (depth as usize),
                        )?;
                    }
                    self.mtp_prep_fin[di] = self.end_pdl_slice(spf)?;

                    let spc = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MtpCheckAccept,
                        [1, 1, 1],
                        [32, 1, 1],
                        &PNcMtpCheckAccept {
                            scalars_base: s + scratch::SCALARS,
                            target_depth: depth,
                            _pad: 0,
                        },
                        true,
                    )?;
                    self.push_k(
                        NcKernelId::GdpCommitFactors,
                        [8, 24, NUM_GDP_LAYERS as u32],
                        [256, 1, 1],
                        &PNcGdpCommitFactors {
                            state_base: self.active_gdp_va(0),
                            snap_base: self.gdp_snap_va,
                            accept_ptr: s + scratch::SCALAR_ACCEPT,
                            layer_stride: GDP_LAYER_STATE_BYTES,
                            snap_stride: GDP_TOTAL_STATE_BYTES,
                            win_path_ptr: s + scratch::SCALAR_WIN_PATH,
                        },
                        true,
                    )?;
                    self.push_k(
                        NcKernelId::TreeCommitAux,
                        [1, 1, 1],
                        [256, 1, 1],
                        &PNcTreeCommitAux {
                            dsa_slot0_base: self.active_dsa_va(0),
                            dsa_layer_stride: self.dsa_layer_stride,
                            dsa_layer_kv_bytes: self.dsa_layer_kv_bytes,
                            dsa_layer_ik_bytes: self.dsa_layer_ik_bytes,
                            embed_bf16: s + scratch::EMBED_BF16,
                            h_raw_buf: s + scratch::H_RAW_BUF,
                            pos_ptr: s + scratch::SCALAR_POS,
                            accept_ptr: s + scratch::SCALAR_ACCEPT,
                            win_path_ptr: s + scratch::SCALAR_WIN_PATH,
                        },
                        true,
                    )?;
                    self.mtp_post_check[di] = self.end_pdl_slice(spc)?;
                }

                // Standalone 1-launch 32-layer Twig/HybridSpec commit slice (for host `step_verify`)
                let sgc = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::GdpCommitFactors,
                    [8, 24, NUM_GDP_LAYERS as u32],
                    [256, 1, 1],
                    &PNcGdpCommitFactors {
                        state_base: self.active_gdp_va(0),
                        snap_base: self.gdp_snap_va,
                        accept_ptr: s + scratch::SCALAR_ACCEPT,
                        layer_stride: GDP_LAYER_STATE_BYTES,
                        snap_stride: GDP_TOTAL_STATE_BYTES,
                        win_path_ptr: 0,
                    },
                    true,
                )?;
                self.gdp_commit_slice = self.end_pdl_slice(sgc)?;

                // post_commit: copy H_RAW_BUF[accept - 1] -> MTP_H_LAST AFTER mtp_sync_body!
                let spm = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::GdpRollback,
                    [1, 1, 1],
                    [256, 1, 1],
                    &PNcGdpRollback {
                        dst_base: s + scratch::MTP_H_LAST,
                        src_base: s + scratch::H_RAW_BUF,
                        idx_ptr: s + scratch::SCALAR_ACCEPT,
                        stride_bytes: MTP_H_BYTES,
                        n_u4: (MTP_H_BYTES / 16) as u32,
                        mode: 1,
                    },
                    true,
                )?;
                self.mtp_post_commit = self.end_pdl_slice(spm)?;

                // GPU-chained 2-lane depth-4 MB-MTP controller + Twig GDP commit slices!
                let mb_ctl_va = s + scratch::PF_STAGE_BF16 + 0x7_0000;
                let embed_va = self.embed_va;
                let make_mb_ctl = |mode: u32, step_d: u32, lane_idx: u32| PNcMbMtpCtrl {
                    scalars_base: s + scratch::SCALARS,
                    mb_ctl_base: mb_ctl_va,
                    pf_stage_base: s + scratch::PF_STAGE_BF16,
                    embed_table: embed_va,
                    embed_bf16: s + scratch::EMBED_BF16,
                    mtp_embed_in: s + scratch::MTP_EMBED_IN,
                    mtp_h_cur: s + scratch::MTP_H_CUR,
                    mtp_h_last: s + scratch::MTP_H_LAST,
                    x_buf: s + scratch::X_BUF,
                    h_raw_buf: s + scratch::H_RAW_BUF,
                    mode,
                    step_d,
                    lane_idx,
                    vocab_size: VOCAB_SIZE as u32,
                };
                for d in 0..3usize {
                    for li in 0..2usize {
                        let st = self.begin_pdl_slice();
                        self.push_k(
                            NcKernelId::MbMtpCtrl,
                            [1, 1, 1],
                            [256, 1, 1],
                            &make_mb_ctl(0, d as u32, li as u32),
                            true,
                        )?;
                        self.mb_mtp_prep[d][li] = self.end_pdl_slice(st)?;
                    }
                    let st2 = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(8, d as u32, 0),
                        true,
                    )?;
                    self.mb_mtp_prep2[d] = self.end_pdl_slice(st2)?;

                    let shp = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(2, d as u32, 0),
                        true,
                    )?;
                    self.mb_mtp_head_prep[d] = self.end_pdl_slice(shp)?;

                    let shp2 = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(9, d as u32, 0),
                        true,
                    )?;
                    self.mb_mtp_head_prep2[d] = self.end_pdl_slice(shp2)?;

                    let shs = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(3, d as u32, 0),
                        true,
                    )?;
                    self.mb_mtp_head_save[d] = self.end_pdl_slice(shs)?;
                }
                for li in 0..2usize {
                    let ss = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(1, 0, li as u32),
                        true,
                    )?;
                    self.mb_mtp_save[li] = self.end_pdl_slice(ss)?;
                }
                let smc_acc = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::MbMtpCtrl,
                    [1, 1, 1],
                    [256, 1, 1],
                    &make_mb_ctl(7, 0, 0),
                    true,
                )?;
                self.mb_mtp_accept_check = self.end_pdl_slice(smc_acc)?;
                let smc = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::MbGdpCommitFactors,
                    [8, 24, (NUM_GDP_LAYERS * NC_MTP_SLOTS) as u32],
                    [256, 1, 1],
                    &PNcMbGdpCommitFactors {
                        state_base: self.gdp_slots_va,
                        snap_base: self.gdp_snap_va,
                        mb_ctl_base: mb_ctl_va,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        layer_stride: GDP_LAYER_STATE_BYTES,
                        snap_stride: GDP_TOTAL_STATE_BYTES,
                    },
                    true,
                )?;
                self.mb_gdp_commit = self.end_pdl_slice(smc)?;
                for li in 0..NC_MTP_SLOTS {
                    let ssp = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(4, 0, li as u32),
                        true,
                    )?;
                    self.mb_mtp_sync_prep[li] = self.end_pdl_slice(ssp)?;
                }
                let ssd = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::MbMtpCtrl,
                    [1, 1, 1],
                    [256, 1, 1],
                    &make_mb_ctl(6, 0, 0),
                    true,
                )?;
                self.mb_mtp_sync_done = self.end_pdl_slice(ssd)?;

                // Solo 3-step 8-node Confidence-Triggered EVICT Tree-MTP controller slices (`mode=0`, `mode=1`)
                for d in 0..3usize {
                    let st = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::GdpTreeWyCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(0, d as u32, 0),
                        true,
                    )?;
                    self.tree_ctrl[d] = self.end_pdl_slice(st)?;
                }
                for d in 0..2usize {
                    let sh = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::GdpTreeWyCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(1, (d + 1) as u32, 0),
                        true,
                    )?;
                    self.tree_head_prep[d] = self.end_pdl_slice(sh)?;
                }
            }
        }

        // 4b. Pixtral 30-layer Ring-0 ViT encode slice
        if self.vis_weights_va != 0 {
            self.vis_encode_body = self.record_vis_encode()?;
        }

        // 5. Per-row INT8 LM head slices:
        //    - solo (`sample_cnt=1`)
        //    - multi-batch (`sample_cnt<=8`, 4-token shared weight read!)
        //    - verify (`sample_cnt<=16`, 4-token shared weight read!)
        // Basalt 2-bit proxy screening + exact INT8 top-128 rescore across ALL 5 head slices!
        let lm_head_i8 = w + hdr.lm_head_off;
        let lm_head_scales = lm_head_i8 + ((VOCAB_SIZE as u64) * (HIDDEN_SIZE as u64));
        let lm_head_q2 = self.lm_head_q2_va;
        let lm_head_q2_sc = self.lm_head_q2_scales_va;
        let lm_head_q2_perm = self.lm_head_q2_perm_va;

        if lm_head_q2 != 0 {
            let s_repack = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantI8ToQ2,
                [4096, 1, 1],
                [192, 1, 1],
                &PNcQuantI8ToQ2 {
                    wq_out: lm_head_q2,
                    sc_out: lm_head_q2_sc,
                    lm_head_i8,
                    lm_head_scales,
                    q2_perm: lm_head_q2_perm,
                    init_ident: 0,
                    _pad: 0,
                },
                true,
            )?;
            self.lm_head_q2_repack = self.end_pdl_slice(s_repack)?;
        }

        let s_head = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::LmHeadScreen1Q2,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PNcLmHeadSample1I8 {
                vals_out: s + scratch::SCREEN_CAND_VALS,
                ids_out: s + scratch::SCREEN_CAND_IDS,
                x_final: s + scratch::X_BUF,
                lm_head_i8: lm_head_q2,
                lm_head_scales: lm_head_q2_sc,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_arr: s + scratch::SCALAR_INV_TEMP,
                seed_arr: s + scratch::SCALAR_SEED,
                pos_arr: s + scratch::SCALAR_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                q2_perm: lm_head_q2_perm,
                n_tiles_ptr: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadScreen2I8,
            [1, 1, 1],
            [512, 1, 1],
            &PNcLmHeadScreen2I8 {
                out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                cand_vals: s + scratch::SCREEN_CAND_VALS,
                cand_ids: s + scratch::SCREEN_CAND_IDS,
                x_final: s + scratch::X_BUF,
                lm_head_i8,
                lm_head_scales,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_ptr: s + scratch::SCALAR_INV_TEMP,
                seed_ptr: s + scratch::SCALAR_SEED,
                pos_ptr: s + scratch::SCALAR_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                dg_mode: 0,
                _dg_pad: 0,
            },
            true,
        )?;
        self.lm_head_sample = self.end_pdl_slice(s_head)?;

        let s_head_mb = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::QuantXToQ2,
            [mb_max.div_ceil(8) * 8, 1, 1],
            [128, 1, 1],
            &PNcQuantXToQ2 {
                q2_xi: s + scratch::SCREEN_Q2_XI,
                q2_xd: s + scratch::SCREEN_Q2_XD,
                q2_xs: s + scratch::SCREEN_Q2_XS,
                q2_bad: s + scratch::SCREEN_Q2_BAD,
                x_final: s + scratch::X_BUF,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadScreen1Q2Multi,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PNcLmHeadSample1I8 {
                vals_out: s + scratch::SCREEN_CAND_VALS,
                ids_out: s + scratch::SCREEN_CAND_IDS,
                x_final: s + scratch::SCREEN_Q2_XI,
                lm_head_i8: lm_head_q2,
                lm_head_scales: lm_head_q2_sc,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                seed_arr: s + scratch::SCALAR_SLOT_SEED,
                pos_arr: s + scratch::SCALAR_SLOT_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                q2_perm: lm_head_q2_perm,
                n_tiles_ptr: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadScreen2I8,
            [mb_max, 1, 1],
            [512, 1, 1],
            &PNcLmHeadScreen2I8 {
                out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                cand_vals: s + scratch::SCREEN_CAND_VALS,
                cand_ids: s + scratch::SCREEN_CAND_IDS,
                x_final: s + scratch::X_BUF,
                lm_head_i8,
                lm_head_scales,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                pos_ptr: s + scratch::SCALAR_SLOT_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                dg_mode: 0,
                _dg_pad: 0,
            },
            true,
        )?;
        self.lm_head_sample_mb = self.end_pdl_slice(s_head_mb)?;

        if self.mtp_enabled || self.df_enabled || self.dash_enabled {
            let s_head_ver = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantXToQ2,
                [(NC_MAX_VERIFY_BATCH as u32).div_ceil(8) * 8, 1, 1],
                [128, 1, 1],
                &PNcQuantXToQ2 {
                    q2_xi: s + scratch::SCREEN_Q2_XI,
                    q2_xd: s + scratch::SCREEN_Q2_XD,
                    q2_xs: s + scratch::SCREEN_Q2_XS,
                    q2_bad: s + scratch::SCREEN_Q2_BAD,
                    x_final: s + scratch::X_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen1Q2Multi,
                [LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PNcLmHeadSample1I8 {
                    vals_out: s + scratch::SCREEN_CAND_VALS,
                    ids_out: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::SCREEN_Q2_XI,
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_arr: s + scratch::SCALAR_SLOT_SEED,
                    pos_arr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2I8,
                [NC_MAX_VERIFY_BATCH as u32, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2I8 {
                    out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                    pos_ptr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    dg_mode: 0,
                    _dg_pad: 0,
                },
                true,
            )?;
            self.lm_head_sample_ver = self.end_pdl_slice(s_head_ver)?;
        }

        if self.mtp_enabled {
            let s_head_ver4 = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantXToQ2,
                [8, 1, 1],
                [128, 1, 1],
                &PNcQuantXToQ2 {
                    q2_xi: s + scratch::SCREEN_Q2_XI,
                    q2_xd: s + scratch::SCREEN_Q2_XD,
                    q2_xs: s + scratch::SCREEN_Q2_XS,
                    q2_bad: s + scratch::SCREEN_Q2_BAD,
                    x_final: s + scratch::X_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen1Q2Multi,
                [LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PNcLmHeadSample1I8 {
                    vals_out: s + scratch::SCREEN_CAND_VALS,
                    ids_out: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::SCREEN_Q2_XI,
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_arr: s + scratch::SCALAR_SLOT_SEED,
                    pos_arr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2I8,
                [4, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2I8 {
                    out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                    pos_ptr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    dg_mode: 1,
                    _dg_pad: 0,
                },
                true,
            )?;
            self.lm_head_sample_ver4 = self.end_pdl_slice(s_head_ver4)?;

            // Dedicated verify heads with DriftGuard top-64 probe emission (0 overhead when off!):
            // - ver8 (grid=8, dg_mode=1) for solo spec6/spec8, tree8, and PLD>4
            // - mb_ver8 (grid=8, dg_mode=2) & mb_ver16 (grid=16, dg_mode=2) for MB spec
            for &(grid_n, dg_mode, slot_id) in &[(8u32, 1u32, 0usize), (8u32, 2u32, 1usize), (16u32, 2u32, 2usize)] {
                let shv = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::QuantXToQ2,
                    [grid_n.div_ceil(8) * 8, 1, 1],
                    [128, 1, 1],
                    &PNcQuantXToQ2 {
                        q2_xi: s + scratch::SCREEN_Q2_XI,
                        q2_xd: s + scratch::SCREEN_Q2_XD,
                        q2_xs: s + scratch::SCREEN_Q2_XS,
                        q2_bad: s + scratch::SCREEN_Q2_BAD,
                        x_final: s + scratch::X_BUF,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::LmHeadScreen1Q2Multi,
                    [LM_HEAD_GRID, 1, 1],
                    [128, 1, 1],
                    &PNcLmHeadSample1I8 {
                        vals_out: s + scratch::SCREEN_CAND_VALS,
                        ids_out: s + scratch::SCREEN_CAND_IDS,
                        x_final: s + scratch::SCREEN_Q2_XI,
                        lm_head_i8: lm_head_q2,
                        lm_head_scales: lm_head_q2_sc,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                        inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                        seed_arr: s + scratch::SCALAR_SLOT_SEED,
                        pos_arr: s + scratch::SCALAR_SLOT_POS,
                        samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                        q2_perm: lm_head_q2_perm,
                        n_tiles_ptr: 0,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::LmHeadScreen2I8,
                    [grid_n, 1, 1],
                    [512, 1, 1],
                    &PNcLmHeadScreen2I8 {
                        out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                        cand_vals: s + scratch::SCREEN_CAND_VALS,
                        cand_ids: s + scratch::SCREEN_CAND_IDS,
                        x_final: s + scratch::X_BUF,
                        lm_head_i8,
                        lm_head_scales,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                        inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                        seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                        pos_ptr: s + scratch::SCALAR_SLOT_POS,
                        samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                        dg_mode,
                        _dg_pad: 0,
                    },
                    true,
                )?;
                let sl = self.end_pdl_slice(shv)?;
                match slot_id {
                    0 => self.lm_head_sample_ver8 = sl,
                    1 => self.lm_head_sample_mb_ver8 = sl,
                    _ => self.lm_head_sample_mb_ver16 = sl,
                }
            }

            // Shared L-lane (L=1..8) FR-Spec Q2 MTP draft head for `step_nc_mb_spec4` (tile-capped!)
            let s_head_mb_mtp = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantXToQ2,
                [8, 1, 1],
                [128, 1, 1],
                &PNcQuantXToQ2 {
                    q2_xi: s + scratch::SCREEN_Q2_XI,
                    q2_xd: s + scratch::SCREEN_Q2_XD,
                    q2_xs: s + scratch::SCREEN_Q2_XS,
                    q2_bad: s + scratch::SCREEN_Q2_BAD,
                    x_final: s + scratch::X_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen1Q2Multi,
                [LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PNcLmHeadSample1I8 {
                    vals_out: s + scratch::SCREEN_CAND_VALS,
                    ids_out: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::SCREEN_Q2_XI,
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_arr: s + scratch::SCALAR_SLOT_SEED,
                    pos_arr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: s + scratch::SCALAR_DRAFT_Q2_TILES,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2I8,
                [NC_MTP_SLOTS as u32, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2I8 {
                    out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                    pos_ptr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    dg_mode: 0,
                    _dg_pad: 0,
                },
                true,
            )?;
            self.lm_head_sample_mb_mtp = self.end_pdl_slice(s_head_mb_mtp)?;

            // Exact two-stage INT8 draft LM head for MTP with Zero Entropy Spec + lossless FR-Spec tile cap!
            let s_head_mtp = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::LmHeadScreen1Q2,
                [LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PNcLmHeadSample1I8 {
                    vals_out: s + scratch::SCREEN_CAND_VALS,
                    ids_out: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_INV_TEMP,
                    seed_arr: s + scratch::SCALAR_SEED,
                    pos_arr: s + scratch::SCALAR_MTP_POS_PLUS1,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: s + scratch::SCALAR_DRAFT_Q2_TILES,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2I8,
                [1, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2I8 {
                    out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: s + scratch::SCALAR_INV_TEMP,
                    seed_ptr: s + scratch::SCALAR_SEED,
                    pos_ptr: s + scratch::SCALAR_MTP_POS_PLUS1,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    dg_mode: 0,
                    _dg_pad: 0,
                },
                true,
            )?;
            self.lm_head_sample_mtp = self.end_pdl_slice(s_head_mtp)?;

            // Full-262K exact INT8 top-64 logit extraction slice for prefill-speed DASH teacher dumping
            // (zero impact on serving LM heads; runs ONLY on /v1/internal/dash_teacher_dump).
            let s_head_top64 = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantXToQ2,
                [16, 1, 1],
                [128, 1, 1],
                &PNcQuantXToQ2 {
                    q2_xi: s + scratch::SCREEN_Q2_XI,
                    q2_xd: s + scratch::SCREEN_Q2_XD,
                    q2_xs: s + scratch::SCREEN_Q2_XS,
                    q2_bad: s + scratch::SCREEN_Q2_BAD,
                    x_final: s + scratch::X_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen1Q2Multi,
                [LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PNcLmHeadSample1I8 {
                    vals_out: s + scratch::SCREEN_CAND_VALS,
                    ids_out: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::SCREEN_Q2_XI,
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_DF_ZEROS,
                    seed_arr: s + scratch::SCALAR_DF_ZEROS,
                    pos_arr: s + scratch::SCALAR_DF_ZEROS,
                    samp_cfg_ptr: 0,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2Top64,
                [TEACHER_NUM_SLOTS as u32, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2Top64 {
                    out_ids_ptr: s + scratch::TEACHER_TOP64_IDS,
                    out_logits_f16: s + scratch::TEACHER_TOP64_LOGITS,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                },
                true,
            )?;
            self.lm_head_teacher_top64 = self.end_pdl_slice(s_head_top64)?;
        }

        // 5b. Per-slot GPU u8[VOCAB] penalty table maintenance slice (invoked only when penalty != 0)
        if self.pen_counts_va != 0 {
            let s_pen = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::PenUpdate,
                [64, 1, 1],
                [256, 1, 1],
                &PNcPenUpdate {
                    pen_counts: self.pen_counts_va,
                    mode_ptr: s + scratch::SCALAR_PEN_MODE,
                    slot_ptr: s + scratch::SCALAR_PEN_SLOT,
                    cnt_ptr: s + scratch::SCALAR_PEN_CNT,
                    toks_ptr: s + scratch::SCALAR_PEN_TOKS,
                    vocab_size: VOCAB_SIZE as u32,
                    slot_stride: VOCAB_SIZE as u32,
                },
                true,
            )?;
            self.pen_update_slice = self.end_pdl_slice(s_pen)?;
        }

        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;
        // Initialize lossless FR-Spec Q2 draft tile cap to full 262K (8192 tiles) before boot profile
        let full_q2_tiles: u32 = (VOCAB_SIZE / 32) as u32;
        let dg_cfg_off = NcDriftGuardCfg::OFF.to_gpu_bytes();
        let dg_init_state = Self::default_dg_state_bytes();
        let dg_zero_lock = 0u32.to_le_bytes();
        let df_zeros = [0u8; 128];
        let teacher_mask_zero = 0u64.to_le_bytes();
        let teacher_taps_zero = 0u32.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (
                    self.scratch_va + scratch::SCALAR_DRAFT_Q2_TILES,
                    &full_q2_tiles.to_le_bytes(),
                ),
                (self.scratch_va + scratch::SCALAR_DG_CFG, &dg_cfg_off),
                (self.scratch_va + scratch::SCALAR_DG_STATE, &dg_init_state),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &dg_zero_lock),
                (self.scratch_va + scratch::SCALAR_DF_ZEROS, &df_zeros),
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_GDP_MASK,
                    &teacher_mask_zero,
                ),
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_DF_TAPS,
                    &teacher_taps_zero,
                ),
            ],
        )?;

        // Boot profile: dec1, pf128, mb4, mtp1, ver4, then zero state.
        self.write_solo_scalars(bar0, bar1, 0, 0, 1)?;
        let dec_body_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.decode_body], 2_000_000_000)?;
        let head_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.lm_head_sample], 2_000_000_000)?;
        self.write_solo_scalars(bar0, bar1, 0, 0, 1)?;
        let dec_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.lm_head_sample], 2_000_000_000)?;
        let pf_b = (self.pf_max_batch as u32).min(1024);
        self.write_solo_scalars(bar0, bar1, 0, 0, pf_b)?;
        let pf_max_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.prefill_body], 2_000_000_000)?;
        let pf512_ns = if pf_b > 512 {
            self.write_solo_scalars(bar0, bar1, 0, 0, 512)?;
            self.rt
                .submit_slices_and_wait(bar0, bar1, &[self.prefill_body], 2_000_000_000)?
        } else {
            pf_max_ns
        };
        let mb4_ns = if self.num_active_slots >= 4 {
            let slots = [0u32, 1, 2, 3];
            self.write_mb_scalars(bar0, bar1, &slots)?;
            self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mb_decode_body, self.lm_head_sample_mb],
                2_000_000_000,
            )?
        } else {
            0
        };
        let (mb8_m4_ns, mb8_gemm_ns) = if self.num_active_slots >= 8 {
            let slots = [0u32, 1, 2, 3, 4, 5, 6, 7];
            self.write_mb_scalars(bar0, bar1, &slots)?;
            let m4 = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mb_decode_body, self.lm_head_sample_mb],
                2_000_000_000,
            )?;
            let gm = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mb_decode_gemm_body, self.lm_head_sample_mb],
                2_000_000_000,
            )?;
            self.mb_gemm_preferred = gm > 0 && gm < m4;
            (m4, gm)
        } else {
            self.mb_gemm_preferred = false;
            (0, 0)
        };
        let (mtp1_ns, ver4_ns, spec3_ns, spec4_ns, spec6_ns, spec8_ns) = if self.mtp_enabled {
            self.write_mtp_scalars(bar0, bar1, 0, 0, 1, 1)?;
            let m1 = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_draft_body, self.lm_head_sample_mtp],
                2_000_000_000,
            )?;
            self.write_ver_scalars(bar0, bar1, 0, 4)?;
            let v4 = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.verify4_body, self.lm_head_sample_ver4],
                2_000_000_000,
            )?;
            let v4_head = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.lm_head_sample_ver4],
                2_000_000_000,
            )?;
            let v4_gemm = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.verify_body, self.lm_head_sample_ver4],
                2_000_000_000,
            )?;
            let head_ver8 = if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
            self.write_ver_scalars(bar0, bar1, 0, 8)?;
            let v8_m4 = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.verify8_body, head_ver8],
                2_000_000_000,
            )?;
            let v8_head = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[head_ver8],
                2_000_000_000,
            )?;
            self.write_mtp_scalars(bar0, bar1, 0, 0, 1, 1)?;
            let mtp_head = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.lm_head_sample_mtp],
                2_000_000_000,
            )?;
            // Boot-profile multi-slot verify (2 slots x 4 = 8 tokens) & small vs full mtp_sync (B=4)
            self.write_mb_ver_scalars(bar0, bar1, &[0, 1], 4)?;
            let mbv8 = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mb_verify_body, head_ver8],
                2_000_000_000,
            )?;
            self.write_mtp_scalars(bar0, bar1, 0, 0, 4, 2)?;
            let sync4_sm = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_sync_small],
                2_000_000_000,
            )?;
            let sync4_lg = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_sync_body],
                2_000_000_000,
            )?;
            kprintln!(
                "[nc]   head+ver-profile: mtp_head={}us | ver4_head={}us ver4_gemm={}us | ver8_head={}us ver8_m4={}us | mbver8={}us | sync4={}/{}us",
                mtp_head / 1000, v4_head / 1000, v4_gemm / 1000, v8_head / 1000, v8_m4 / 1000, mbv8 / 1000, sync4_sm / 1000, sync4_lg / 1000
            );
            let (sp3, sp4, sp6, sp8) = if self.embed_va != 0 && self.embed_uploaded {
                let mut chain = [GraphSlice::default(); 28];
                self.write_spec_scalars(bar0, bar1, 1, 1, 3, 0)?;
                let n3 = self.build_spec_chain(3, &mut chain);
                let s3 = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n3], 4_000_000_000)?;
                self.write_spec_scalars(bar0, bar1, 1, 1, 4, 0)?;
                let n4 = self.build_spec_chain(4, &mut chain);
                let s4 = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n4], 4_000_000_000)?;
                self.write_spec_scalars(bar0, bar1, 1, 1, 6, 0)?;
                let n6 = self.build_spec_chain(6, &mut chain);
                let s6 = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n6], 4_000_000_000)?;
                self.write_spec_scalars(bar0, bar1, 1, 1, 8, 0)?;
                let n8 = self.build_spec_chain(8, &mut chain);
                let s8 = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n8], 4_000_000_000)?;
                (s3, s4, s6, s8)
            } else {
                (0, 0, 0, 0)
            };
            // Calibrate HybridSpec/EVICT Dinkelbach cost curve C_tgt[0..=8] (us) & arm rho for live serving!
            let d1_f = (dec_ns / 1000) as f32;
            let v4_f = (v4 / 1000) as f32;
            let v8_f = (v8_m4 / 1000) as f32;
            let mut cost_bytes = [0u8; 40]; // rho (4B) + cost_curve[9] (36B)
            // Conservative Dinkelbach rho: 1 token worth ~3,100 us (only truncates genuinely low-prob tails!)
            let rho = 1.0f32 / (d1_f.max(3000.0) * 0.90f32);
            cost_bytes[0..4].copy_from_slice(&rho.to_le_bytes());
            let mut c = [0.0f32; 9];
            c[1] = d1_f;
            c[2] = d1_f + (v4_f - d1_f) * 0.35f32;
            c[3] = d1_f + (v4_f - d1_f) * 0.70f32;
            c[4] = v4_f;
            c[5] = v4_f + (v8_f - v4_f) * 0.25f32;
            c[6] = v4_f + (v8_f - v4_f) * 0.50f32;
            c[7] = v4_f + (v8_f - v4_f) * 0.75f32;
            c[8] = v8_f;
            for i in 0..9 {
                cost_bytes[4 + i * 4..8 + i * 4].copy_from_slice(&c[i].to_le_bytes());
            }
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_HYBRID_RHO,
                &cost_bytes,
            )?;
            (m1, v4, sp3, sp4, sp6, sp8)
        } else {
            (0, 0, 0, 0, 0, 0)
        };
        let total_gdp_bytes = (self.num_active_slots as u64) * GDP_TOTAL_STATE_BYTES;
        if self.df_enabled || self.dash_enabled {
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_BATCH16,
                &(DF_BLOCK_SIZE as u32).to_le_bytes(),
            )?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_SLOTS15,
                &(DF_NUM_DRAFTS as u32).to_le_bytes(),
            )?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_SLOTS14,
                &14u32.to_le_bytes(),
            )?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_ONE,
                &1u32.to_le_bytes(),
            )?;
            self.rt.memset_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_ZEROS,
                128,
                0,
            )?;
            if self.df_enabled && self.embed_va != 0 && self.embed_uploaded {
                // Boot-profile DFlash-2 draft, ver16, commit, and fused B=8 / B=16 steps!
                self.write_df_scalars(bar0, bar1, 1, 1, 16)?;
                let df_dr = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.df_draft_slice],
                    2_000_000_000,
                )?;
                let v16 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.verify_body, self.lm_head_sample_ver],
                    2_000_000_000,
                )?;
                let df_c = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.df_post_slice, self.df_commit_ver_slice],
                    2_000_000_000,
                )?;
                self.write_df_scalars(bar0, bar1, 1, 1, 8)?;
                let df8 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[
                        self.df_draft_slice,
                        self.verify_body,
                        self.lm_head_sample_ver,
                        self.df_post_slice,
                        self.df_commit_ver_slice,
                    ],
                    4_000_000_000,
                )?;
                self.write_df_scalars(bar0, bar1, 1, 1, 16)?;
                let df16 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[
                        self.df_draft_slice,
                        self.verify_body,
                        self.lm_head_sample_ver,
                        self.df_post_slice,
                        self.df_commit_ver_slice,
                    ],
                    4_000_000_000,
                )?;
                kprintln!(
                    "[nc]   dflash2-profile: draft={}us | ver16={}us | post+commit={}us | fused_b8={}us | fused_b16={}us",
                    df_dr / 1000,
                    v16 / 1000,
                    df_c / 1000,
                    df8 / 1000,
                    df16 / 1000
                );
            }
            if self.dash_enabled && self.embed_va != 0 && self.embed_uploaded {
                // Boot-profile DASH+DMTP+DFly2+SlimSpec draft, ver16, post, and fused B=8 / B=16 steps!
                self.write_df_scalars(bar0, bar1, 1, 1, 16)?;
                if self.dash_dmtp_enabled {
                    self.rt.upload_vram_dma(
                        bar0,
                        bar1,
                        self.scratch_va + scratch::SCALAR_DF_DRAFT_IDS + 4,
                        &1u32.to_le_bytes(),
                    )?;
                }
                let dash_dr = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.dash_draft_slice],
                    2_000_000_000,
                )?;
                let v16 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.verify_body, self.lm_head_sample_ver],
                    2_000_000_000,
                )?;
                let dash_post = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.df_post_slice],
                    2_000_000_000,
                )?;
                self.write_df_scalars(bar0, bar1, 1, 1, 8)?;
                if self.dash_dmtp_enabled {
                    self.rt.upload_vram_dma(
                        bar0,
                        bar1,
                        self.scratch_va + scratch::SCALAR_DF_DRAFT_IDS + 4,
                        &1u32.to_le_bytes(),
                    )?;
                }
                let dash8 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[
                        self.dash_draft_slice,
                        self.verify_body,
                        self.lm_head_sample_ver,
                        self.df_post_slice,
                    ],
                    4_000_000_000,
                )?;
                self.write_df_scalars(bar0, bar1, 1, 1, 16)?;
                if self.dash_dmtp_enabled {
                    self.rt.upload_vram_dma(
                        bar0,
                        bar1,
                        self.scratch_va + scratch::SCALAR_DF_DRAFT_IDS + 4,
                        &1u32.to_le_bytes(),
                    )?;
                }
                let dash16 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[
                        self.dash_draft_slice,
                        self.verify_body,
                        self.lm_head_sample_ver,
                        self.df_post_slice,
                    ],
                    4_000_000_000,
                )?;
                kprintln!(
                    "[nc]   dash-profile: draft={}us | ver16={}us | post={}us | fused_b8={}us | fused_b16={}us",
                    dash_dr / 1000,
                    v16 / 1000,
                    dash_post / 1000,
                    dash8 / 1000,
                    dash16 / 1000
                );
            }
        }
        // Quick boot-time ACE+RScale A/B profile (dec1 at exact K=10 vs ace=0.35 / 0.50), then restore 0.0 (exact K=10)!
        {
            self.write_solo_scalars(bar0, bar1, 0, 0, 1)?;
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_ACE_THRESH, &0.35f32.to_le_bytes())?;
            let d_ace35 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.lm_head_sample], 2_000_000_000)? / 1000;
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_ACE_THRESH, &0.50f32.to_le_bytes())?;
            let d_ace50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.lm_head_sample], 2_000_000_000)? / 1000;
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_ACE_THRESH, &0.0f32.to_le_bytes())?;
            kprintln!(
                "[nc]   ace-profile: dec1(exact K=10)={}us | dec1(ace=0.35)={}us ({} tok/s) | dec1(ace=0.50)={}us ({} tok/s) [live default=0.0 exact]",
                dec_ns / 1000,
                d_ace35,
                if d_ace35 > 0 { 1_000_000 / d_ace35 } else { 0 },
                d_ace50,
                if d_ace50 > 0 { 1_000_000 / d_ace50 } else { 0 },
            );
            // Boot-time LuckySpec CoPrune A/B profile (ver4 / ver8_m4 / mbver8 at exact K=10 vs k6r2a1 / k5r0a1 / k5r0), then restore 0 (exact K=10)!
            if self.mtp_enabled {
                let head_ver8 = if self.num_active_slots >= 8 {
                    self.lm_head_sample_mb
                } else {
                    self.lm_head_sample_ver
                };
                let cfg_k6r2a1: u32 = 6 | (2 << 8) | (1 << 16);
                let cfg_k5r0a1: u32 = 5 | (1 << 16);
                let cfg_k5r0: u32 = 5;
                let cfg_accept: u32 = inference::nemochonk::COPRUNE_ACCEPTMOE_DEFAULT;
                self.write_ver_scalars(bar0, bar1, 0, 4)?;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k6r2a1.to_le_bytes())?;
                let v4_62a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify4_body, self.lm_head_sample_ver4], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0a1.to_le_bytes())?;
                let v4_50a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify4_body, self.lm_head_sample_ver4], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                let v4_50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify4_body, self.lm_head_sample_ver4], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                let v4_acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify4_body, self.lm_head_sample_ver4], 2_000_000_000)? / 1000;
                self.write_ver_scalars(bar0, bar1, 0, 8)?;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k6r2a1.to_le_bytes())?;
                let v8_62a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify8_body, head_ver8], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0a1.to_le_bytes())?;
                let v8_50a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify8_body, head_ver8], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                let v8_50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify8_body, head_ver8], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                let v8_acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify8_body, head_ver8], 2_000_000_000)? / 1000;
                self.write_mb_ver_scalars(bar0, bar1, &[0, 1], 4)?;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0a1.to_le_bytes())?;
                let mb_50a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify_body, head_ver8], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                let mb_50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify_body, head_ver8], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                let mb_acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify_body, head_ver8], 2_000_000_000)? / 1000;
                let (mb12_ex, mb12_50, mb12_acc) = if self.num_active_slots >= 4 {
                    self.write_mb_ver_scalars(bar0, bar1, &[0, 1, 2, 3], 3)?;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &0u32.to_le_bytes())?;
                    let ex = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                    let c50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                    let acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    (ex, c50, acc)
                } else {
                    (0, 0, 0)
                };
                let (mb16_ex, mb16_50, mb16_acc) = if self.num_active_slots >= 8 {
                    self.write_mb_ver_scalars(bar0, bar1, &[0, 1, 2, 3, 4, 5, 6, 7], 2)?;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &0u32.to_le_bytes())?;
                    let ex = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                    let c50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                    let acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    (ex, c50, acc)
                } else {
                    (0, 0, 0)
                };
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &0u32.to_le_bytes())?;
                kprintln!(
                    "[nc]   coprune-profile: ver4[exact={}us k6r2a1={}us k5r0a1={}us k5r0={}us accept={}us] | ver8[k6r2a1={}us k5r0a1={}us k5r0={}us accept={}us] | mbver8[k5r0a1={}us k5r0={}us accept={}us] | mbver12[exact={}us k5r0={}us accept={}us] | mbver16[exact={}us k5r0={}us accept={}us] [live default=0 exact]",
                    ver4_ns / 1000, v4_62a, v4_50a, v4_50, v4_acc,
                    v8_62a, v8_50a, v8_50, v8_acc,
                    mb_50a, mb_50, mb_acc,
                    mb12_ex, mb12_50, mb12_acc,
                    mb16_ex, mb16_50, mb16_acc
                );
                // Boot-time lossless FR-Spec Q2 draft LM-head profile (262K / 128K / 96K / 64K), then restore 262K!
                if self.embed_va != 0 && self.embed_uploaded {
                    let mut c4 = [GraphSlice::default(); 28];
                    let n4 = self.build_spec_chain(4, &mut c4);
                    let mut c6 = [GraphSlice::default(); 28];
                    let n6 = self.build_spec_chain(6, &mut c6);
                    let mut c8 = [GraphSlice::default(); 28];
                    let n8 = self.build_spec_chain(8, &mut c8);
                    let mut ct8 = [GraphSlice::default(); 28];
                    let nt8 = self.build_tree8_chain(&mut ct8);
                    let mut mh = [0u64; 4];
                    let mut s4 = [0u64; 4];
                    let mut s6 = [0u64; 4];
                    let mut s8 = [0u64; 4];
                    let mut t8 = [0u64; 4];
                    for (idx, tiles) in [8192u32, 4096, 3072, 2048].iter().enumerate() {
                        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_DRAFT_Q2_TILES, &tiles.to_le_bytes())?;
                        self.write_mtp_scalars(bar0, bar1, 0, 0, 1, 1)?;
                        mh[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &[self.lm_head_sample_mtp], 2_000_000_000)? / 1000;
                        self.write_spec_scalars(bar0, bar1, 1, 1, 4, 0)?;
                        s4[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &c4[..n4], 4_000_000_000)? / 1000;
                        self.write_spec_scalars(bar0, bar1, 1, 1, 6, 0)?;
                        s6[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &c6[..n6], 4_000_000_000)? / 1000;
                        self.write_spec_scalars(bar0, bar1, 1, 1, 8, 0)?;
                        s8[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &c8[..n8], 4_000_000_000)? / 1000;
                        self.write_spec_scalars(bar0, bar1, 1, 1, 8, 0)?;
                        t8[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &ct8[..nt8], 4_000_000_000)? / 1000;
                    }
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_DRAFT_Q2_TILES, &8192u32.to_le_bytes())?;
                    // Boot-profile batched 2-lane, 4-lane, and 8-lane mb_mtp_draft_body vs 2x solo mtp_draft_body
                    self.write_mtp_scalars(bar0, bar1, 0, 0, 1, 1)?;
                    let solo_mtp_body = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mtp_draft_body], 2_000_000_000)? / 1000;
                    self.write_mb_ver_scalars(bar0, bar1, &[0, 1], 1)?;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_MTP_MODE, &4u32.to_le_bytes())?;
                    let mb2_mtp_body = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_mtp_draft_body], 2_000_000_000)? / 1000;
                    self.write_mb_ver_scalars(bar0, bar1, &[0, 1, 2, 3], 1)?;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_MTP_MODE, &4u32.to_le_bytes())?;
                    let mb4_mtp_body = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_mtp_draft_body], 2_000_000_000)? / 1000;
                    let mb8_mtp_body = if self.num_active_slots >= 8 {
                        self.write_mb_ver_scalars(bar0, bar1, &[0, 1, 2, 3, 4, 5, 6, 7], 1)?;
                        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_MTP_MODE, &4u32.to_le_bytes())?;
                        self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_mtp_draft_body], 2_000_000_000)? / 1000
                    } else {
                        0
                    };
                    kprintln!(
                        "[nc]   frspec-profile (lossless): mtp_head[262k={} 128k={} 96k={} 64k={}]us | spec4[{}/{}/{}/{}]us | spec6[{}/{}/{}/{}]us | spec8[{}/{}/{}/{}]us | tree8[{}/{}/{}/{}]us | mtp_body[2x1={}us mb2={}us mb4={}us mb8={}us]",
                        mh[0], mh[1], mh[2], mh[3],
                        s4[0], s4[1], s4[2], s4[3],
                        s6[0], s6[1], s6[2], s6[3],
                        s8[0], s8[1], s8[2], s8[3],
                        t8[0], t8[1], t8[2], t8[3],
                        solo_mtp_body * 2, mb2_mtp_body, mb4_mtp_body, mb8_mtp_body
                    );
                }
            }
        }
        self.rt
            .memset_vram_dma(bar0, bar1, self.gdp_slots_va, total_gdp_bytes, 0)?;
        if self.mtp_enabled {
            self.rt
                .memset_vram_dma(bar0, bar1, self.scratch_va + scratch::MTP_H_LAST, MTP_H_BYTES, 0)?;
        }
        self.active_slots = [NcActiveSlot::default(); NC_MAX_ACTIVE_SLOTS];

        let dec_us = dec_ns / 1000;
        let tps = if dec_us > 0 { 1_000_000 / dec_us } else { 0 };
        let pf_us = pf_max_ns / 1000;
        let pf_tps = if pf_us > 0 { ((pf_b as u64) * 1_000_000) / pf_us } else { 0 };
        let pf512_us = pf512_ns / 1000;
        let pf512_tps = if pf512_us > 0 { 512_000_000 / pf512_us } else { 0 };
        let mb4_us = mb4_ns / 1000;
        let mb4_tps = if mb4_us > 0 { 4_000_000 / mb4_us } else { 0 };
        let mb8_best_us = mb8_m4_ns.min(mb8_gemm_ns) / 1000;
        let mb8_tps = if mb8_best_us > 0 { 8_000_000 / mb8_best_us } else { 0 };
        kprintln!(
            "[nc]   READY v{} ({} QMDs) | dec1={}us ({} tok/s; body={}us head={}us) | pf512={}us ({}) pf{}={}us ({} tok/s) | mb4={}us ({}) mb8={}us/{}us ({} agg, gemm={}) | mtp1={}us ver4={}us spec3/4/6/8={}/{}/{}/{}us",
            KERNEL_VERSION,
            self.recorded_qmds,
            dec_us,
            tps,
            dec_body_ns / 1000,
            head_ns / 1000,
            pf512_us,
            pf512_tps,
            pf_b,
            pf_us,
            pf_tps,
            mb4_us,
            mb4_tps,
            mb8_m4_ns / 1000,
            mb8_gemm_ns / 1000,
            mb8_tps,
            self.mb_gemm_preferred,
            mtp1_ns / 1000,
            ver4_ns / 1000,
            spec3_ns / 1000,
            spec4_ns / 1000,
            spec6_ns / 1000,
            spec8_ns / 1000,
        );
        Ok(self.recorded_qmds)
    }

    fn zero_pen_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
    ) -> Result<(), ExecError> {
        if self.pen_counts_va == 0
            || self.pen_update_slice.pb_bytes == 0
            || !self.active_slots[sid].sampling.has_penalty()
        {
            return Ok(());
        }
        let mut hdr = [0u8; 8];
        hdr[0..4].copy_from_slice(&0u32.to_le_bytes());
        hdr[4..8].copy_from_slice(&(sid as u32).to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_PEN_MODE, &hdr)?;
        let _ = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.pen_update_slice], 500_000_000)?;
        Ok(())
    }

    fn inc_pen_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
        toks: &[u32],
    ) -> Result<(), ExecError> {
        if self.pen_counts_va == 0
            || self.pen_update_slice.pb_bytes == 0
            || toks.is_empty()
            || !self.active_slots[sid].sampling.has_penalty()
        {
            return Ok(());
        }
        for chunk in toks.chunks(16) {
            let mut pkt = [0u8; 80];
            pkt[0..4].copy_from_slice(&1u32.to_le_bytes());
            pkt[4..8].copy_from_slice(&(sid as u32).to_le_bytes());
            pkt[8..12].copy_from_slice(&(chunk.len() as u32).to_le_bytes());
            for (i, &tk) in chunk.iter().enumerate() {
                pkt[16 + i * 4..20 + i * 4].copy_from_slice(&tk.to_le_bytes());
            }
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_PEN_MODE,
                &pkt[..16 + chunk.len() * 4],
            )?;
            let _ = self
                .rt
                .submit_slices_and_wait(bar0, bar1, &[self.pen_update_slice], 500_000_000)?;
        }
        Ok(())
    }

    fn write_solo_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: usize,
        pos: u32,
        batch: u32,
    ) -> Result<(), ExecError> {
        let slot = self.active_slots[slot_id];
        let mut pkt = [0u8; (scratch::SCALAR_MTP_MODE as usize) + 4];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&batch.to_le_bytes());
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&slot.inv_temp.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&slot.rng_seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        let score_stride = pos
            .saturating_add(batch)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&(slot_id as u32).to_le_bytes());
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, slot_id);
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
            ],
        )
    }

    #[inline]
    fn active_mtp_dsa_va(&self, sid: usize) -> u64 {
        self.mtp_dsa_va + (sid as u64) * MTP_WIN_SLOT_BYTES
    }

    #[inline]
    fn active_mtp_h_va(&self, sid: usize) -> u64 {
        self.prefix_mtp_h_va + ((MAX_NC_PREFIX_SLOTS + sid) as u64) * MTP_H_SLOT_STRIDE
    }

    fn write_mtp_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        mtp_pos: u32,
        batch: u32,
        mode: u32,
    ) -> Result<(), ExecError> {
        let slot_idx = (slot_id as usize).min(NC_MAX_ACTIVE_SLOTS - 1);
        let slot = self.active_slots[slot_idx];
        let mut pkt = [0u8; (scratch::SCALAR_MTP_MODE as usize) + 4];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&mtp_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&batch.to_le_bytes());
        // Zero Entropy Spec (ZE): draft shares exact target (inv_temp, rng_seed, pos+1)
        let inv_t = if mode <= 1 { slot.inv_temp } else { 0.0f32 };
        let seed = if mode <= 1 { slot.rng_seed } else { 1u64 };
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&inv_t.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&self.max_seq_len.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&slot_id.to_le_bytes());
        pkt[scratch::SCALAR_MTP_POS as usize..scratch::SCALAR_MTP_POS as usize + 4]
            .copy_from_slice(&mtp_pos.to_le_bytes());
        pkt[scratch::SCALAR_MTP_MODE as usize..scratch::SCALAR_MTP_MODE as usize + 4]
            .copy_from_slice(&mode.to_le_bytes());
        let pos_p1 = mtp_pos.saturating_add(1).to_le_bytes();
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, slot_idx);
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_MTP_POS_PLUS1, &pos_p1),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
            ],
        )
    }

    fn write_mb_ver_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        depth: usize,
    ) -> Result<(), ExecError> {
        let l_cnt = lane_slots.len();
        let total = (l_cnt * depth) as u32;
        let mut pkt = [0u8; (scratch::SCALAR_SLOT_SEED as usize) + 16 * 8];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&total.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&total.to_le_bytes());
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&self.max_seq_len.to_le_bytes());
        let id_base = scratch::SCALAR_SLOT_IDS as usize;
        let pos_base = scratch::SCALAR_SLOT_POS as usize;
        let inv_base = scratch::SCALAR_SLOT_INV_TEMP as usize;
        let seed_base = scratch::SCALAR_SLOT_SEED as usize;
        let mut anc_mask = 0u32;
        for (li, &sid) in lane_slots.iter().enumerate() {
            anc_mask |= 1u32 << (li * depth);
            let st = self.active_slots[sid as usize];
            let cfg = st.encode_samp_cfg(self.pen_counts_va, sid as usize);
            for r in 0..depth {
                let row = li * depth + r;
                pkt[id_base + row * 4..id_base + row * 4 + 4].copy_from_slice(&sid.to_le_bytes());
                pkt[pos_base + row * 4..pos_base + row * 4 + 4]
                    .copy_from_slice(&(st.pos + r as u32).to_le_bytes());
                pkt[inv_base + row * 4..inv_base + row * 4 + 4]
                    .copy_from_slice(&st.inv_temp.to_le_bytes());
                pkt[seed_base + row * 8..seed_base + row * 8 + 8]
                    .copy_from_slice(&st.rng_seed.to_le_bytes());
                cfgs[row * 32..row * 32 + 32].copy_from_slice(&cfg);
            }
        }
        let anc_bytes = anc_mask.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_MB_ANCHOR_MASK, &anc_bytes),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(total as usize) * 32],
                ),
            ],
        )
    }

    fn write_mb_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
    ) -> Result<(), ExecError> {
        let b = lane_slots.len() as u32;
        let mut pkt = [0u8; (scratch::SCALAR_SLOT_SEED as usize) + 16 * 8];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&b.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&b.to_le_bytes());
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&self.max_seq_len.to_le_bytes());
        let id_base = scratch::SCALAR_SLOT_IDS as usize;
        let pos_base = scratch::SCALAR_SLOT_POS as usize;
        let inv_base = scratch::SCALAR_SLOT_INV_TEMP as usize;
        let seed_base = scratch::SCALAR_SLOT_SEED as usize;
        for (r, &sid) in lane_slots.iter().enumerate() {
            let st = self.active_slots[sid as usize];
            let cfg = st.encode_samp_cfg(self.pen_counts_va, sid as usize);
            pkt[id_base + r * 4..id_base + r * 4 + 4].copy_from_slice(&sid.to_le_bytes());
            pkt[pos_base + r * 4..pos_base + r * 4 + 4].copy_from_slice(&st.pos.to_le_bytes());
            pkt[inv_base + r * 4..inv_base + r * 4 + 4]
                .copy_from_slice(&st.inv_temp.to_le_bytes());
            pkt[seed_base + r * 8..seed_base + r * 8 + 8]
                .copy_from_slice(&st.rng_seed.to_le_bytes());
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(b as usize) * 32],
                ),
            ],
        )
    }

    fn write_ver_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        start_pos: u32,
        batch: u32,
    ) -> Result<(), ExecError> {
        let st = self.active_slots[0];
        let cfg = st.encode_samp_cfg(self.pen_counts_va, 0);
        let mut pkt = [0u8; (scratch::SCALAR_SLOT_SEED as usize) + 16 * 8];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&start_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&batch.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&batch.to_le_bytes());
        let score_stride = start_pos
            .saturating_add(batch)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        let pos_base = scratch::SCALAR_SLOT_POS as usize;
        let inv_base = scratch::SCALAR_SLOT_INV_TEMP as usize;
        let seed_base = scratch::SCALAR_SLOT_SEED as usize;
        for r in 0..(batch as usize) {
            pkt[pos_base + r * 4..pos_base + r * 4 + 4]
                .copy_from_slice(&(start_pos + r as u32).to_le_bytes());
            pkt[inv_base + r * 4..inv_base + r * 4 + 4]
                .copy_from_slice(&st.inv_temp.to_le_bytes());
            pkt[seed_base + r * 8..seed_base + r * 8 + 8]
                .copy_from_slice(&st.rng_seed.to_le_bytes());
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(batch as usize) * 32],
                ),
            ],
        )
    }

    fn check_tok(&mut self, slot_id: usize, raw: u32) -> u32 {
        if (raw & 0x8000_0000) != 0 {
            self.gpu_fault_count = self.gpu_fault_count.saturating_add(1);
            if self.gpu_fault_count <= 16 || (self.gpu_fault_count & 0xFF) == 0 {
                kprintln!(
                    "[fault] [nc] GPU non-finite logit sentinel slot={} pos={} raw=0x{:08x} total={}",
                    slot_id,
                    self.active_slots[slot_id].pos,
                    raw,
                    self.gpu_fault_count
                );
            }
            raw & 0x7FFF_FFFF
        } else {
            raw
        }
    }

    fn read_sampled_tok(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: usize,
    ) -> Result<u32, ExecError> {
        let mut raw = [0u8; 4];
        self.rt
            .download_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_OUT_TOK, &mut raw)?;
        Ok(self.check_tok(slot_id, u32::from_le_bytes(raw)))
    }

    fn exec_slot_batch_in_embed(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: usize,
        batch: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let pos = self.active_slots[slot_id].pos;
        self.write_solo_scalars(bar0, bar1, slot_id, pos, batch)?;
        let body = if batch == 1 {
            self.decode_body
        } else {
            self.prefill_body
        };
        let mut dt_ns = if want_sample {
            self.rt
                .submit_slices_and_wait(bar0, bar1, &[body, self.lm_head_sample], 4_000_000_000)?
        } else {
            self.rt
                .submit_slices_and_wait(bar0, bar1, &[body], 4_000_000_000)?
        };
        let tok = if want_sample {
            self.read_sampled_tok(bar0, bar1, slot_id)?
        } else {
            0
        };
        if self.df_enabled
            && slot_id < NC_DF_SLOTS
            && (pos == 0 || self.active_slots[slot_id].df_synced)
        {
            // SCALAR_POS, SCALAR_BATCH, SCALAR_ACTIVE_SLOT are still live from `body`!
            let df_slice = if batch <= (NC_MAX_VERIFY_BATCH as u32) {
                self.df_commit_ver_slice
            } else {
                self.df_commit_pf_slice
            };
            dt_ns = dt_ns.saturating_add(self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[df_slice],
                4_000_000_000,
            )?);
            self.active_slots[slot_id].df_synced = true;
        }
        if self.mtp_enabled && slot_id < NC_MTP_SLOTS {
            let h_slot_va = self.active_mtp_h_va(slot_id);
            if pos == 0 {
                if batch >= 2 {
                    self.write_mtp_scalars(bar0, bar1, slot_id as u32, 0, batch - 1, 3)?;
                    dt_ns = dt_ns.saturating_add(self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[self.mtp_sync_body],
                        4_000_000_000,
                    )?);
                }
            } else {
                self.rt.copy_vram_dma_batch(
                    bar0,
                    bar1,
                    &[(self.scratch_va + scratch::MTP_H_LAST, h_slot_va, MTP_H_BYTES)],
                )?;
                self.write_mtp_scalars(bar0, bar1, slot_id as u32, pos - 1, batch, 2)?;
                dt_ns = dt_ns.saturating_add(self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.mtp_sync_body],
                    4_000_000_000,
                )?);
            }
            let src_last = self.scratch_va + scratch::H_RAW_BUF + ((batch - 1) as u64) * MTP_H_BYTES;
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[
                    (h_slot_va, src_last, MTP_H_BYTES),
                    (self.scratch_va + scratch::MTP_H_LAST, src_last, MTP_H_BYTES),
                ],
            )?;
            self.active_slots[slot_id].mtp_synced = true;
        }
        self.active_slots[slot_id].pos = pos.saturating_add(batch);
        if want_sample {
            self.inc_pen_tokens(bar0, bar1, slot_id, &[tok])?;
        }
        Ok((tok, dt_ns))
    }

    pub fn step_draft(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        step_idx: u32,
        embed_bf16: &[u8],
    ) -> Result<([u32; 7], [u8; 7], u64), ExecError> {
        let eb = self.embed_bytes();
        if !self.graph_ready
            || !self.mtp_enabled
            || self.active_slots[0].pos == 0
            || embed_bf16.len() < eb
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let mtp_pos = (self.active_slots[0].pos - 1).saturating_add(step_idx);
        if mtp_pos >= self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::MTP_EMBED_IN,
            &embed_bf16[..eb],
        )?;
        let mode = if step_idx == 0 { 1u32 } else { 0u32 };
        if step_idx == 0 {
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(
                    self.scratch_va + scratch::MTP_H_LAST,
                    self.active_mtp_h_va(0),
                    MTP_H_BYTES,
                )],
            )?;
        }
        self.write_mtp_scalars(bar0, bar1, 0, mtp_pos, 1, mode)?;
        let dt_ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.mtp_draft_body, self.lm_head_sample_mtp],
            4_000_000_000,
        )?;
        let tok = self.read_sampled_tok(bar0, bar1, 0)?;
        let mut ids = [0u32; 7];
        ids[0] = tok;
        Ok((ids, [0u8; 7], dt_ns))
    }

    fn build_spec_chain(&self, depth: u32, out: &mut [GraphSlice; 28]) -> usize {
        let di = match depth {
            8 => 3,
            6 => 2,
            4 => 1,
            _ => 0,
        };
        let mut n = 0usize;
        out[n] = self.mtp_prep0;
        n += 1;
        let cont_steps = (depth as usize).saturating_sub(2);
        for s_idx in 0..cont_steps {
            out[n] = self.mtp_draft_body;
            out[n + 1] = self.lm_head_sample_mtp;
            out[n + 2] = self.mtp_prep_cont[s_idx];
            n += 3;
        }
        out[n] = self.mtp_draft_body;
        out[n + 1] = self.lm_head_sample_mtp;
        out[n + 2] = self.mtp_prep_fin[di];
        n += 3;
        if depth <= 4 {
            out[n] = self.verify4_body;
            out[n + 1] = self.lm_head_sample_ver4;
        } else {
            out[n] = self.verify8_body;
            out[n + 1] = if self.lm_head_sample_ver8.pb_bytes != 0 {
                self.lm_head_sample_ver8
            } else if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
        }
        out[n + 2] = self.mtp_post_check[di];
        out[n + 3] = self.mtp_sync_small;
        out[n + 4] = self.mtp_post_commit;
        n + 5
    }

    fn build_tree8_chain(&self, out: &mut [GraphSlice; 28]) -> usize {
        let head_mtp_mb = if self.lm_head_sample_mb_mtp.pb_bytes != 0 {
            self.lm_head_sample_mb_mtp
        } else {
            self.lm_head_sample_mb
        };
        let head_ver8 = if self.lm_head_sample_ver8.pb_bytes != 0 {
            self.lm_head_sample_ver8
        } else if self.num_active_slots >= 8 {
            self.lm_head_sample_mb
        } else {
            self.lm_head_sample_ver
        };
        out[0] = self.mtp_prep0;
        out[1] = self.mtp_draft_body;
        out[2] = self.lm_head_sample_mtp;
        out[3] = self.tree_ctrl[0];
        out[4] = self.mb_mtp_draft_body;
        out[5] = self.tree_head_prep[0];
        out[6] = head_mtp_mb;
        out[7] = self.tree_ctrl[1];
        out[8] = self.mb_mtp_draft_body;
        out[9] = self.tree_head_prep[1];
        out[10] = head_mtp_mb;
        out[11] = self.tree_ctrl[2];
        out[12] = self.verify8_body;
        out[13] = head_ver8;
        out[14] = self.mtp_post_check[3];
        out[15] = self.mtp_sync_small;
        out[16] = self.mtp_post_commit;
        17
    }

    fn write_spec_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        start_pos: u32,
        anchor_tok: u32,
        depth: u32,
        span_lock: u32,
    ) -> Result<(), ExecError> {
        let slot = self.active_slots[0];
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, 0);
        let mut pkt = [0u8; (scratch::SCALAR_NEED_ROLLBACK as usize) + 4];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&start_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        // Zero Entropy Spec (arXiv:2612.25280): draft shares exact target (inv_temp, rng_seed, start_pos+d)!
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&slot.inv_temp.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&slot.rng_seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        let score_stride = start_pos
            .saturating_add(depth)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&0u32.to_le_bytes());
        let mtp_pos = start_pos.saturating_sub(1);
        pkt[scratch::SCALAR_MTP_POS as usize..scratch::SCALAR_MTP_POS as usize + 4]
            .copy_from_slice(&mtp_pos.to_le_bytes());
        pkt[scratch::SCALAR_MTP_MODE as usize..scratch::SCALAR_MTP_MODE as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        for r in 0..(depth as usize) {
            let po = (scratch::SCALAR_SLOT_POS as usize) + r * 4;
            pkt[po..po + 4].copy_from_slice(&(start_pos + r as u32).to_le_bytes());
            let io = (scratch::SCALAR_SLOT_INV_TEMP as usize) + r * 4;
            pkt[io..io + 4].copy_from_slice(&slot.inv_temp.to_le_bytes());
            let so = (scratch::SCALAR_SLOT_SEED as usize) + r * 8;
            pkt[so..so + 8].copy_from_slice(&slot.rng_seed.to_le_bytes());
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
        }
        let d0 = scratch::SCALAR_DRAFT_IDS as usize;
        pkt[d0..d0 + 4].copy_from_slice(&anchor_tok.to_le_bytes());
        let pos_p1 = start_pos.to_le_bytes();
        let span_bytes = (span_lock & 1).to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_MTP_POS_PLUS1, &pos_p1),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(depth as usize) * 32],
                ),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &span_bytes),
            ],
        )
    }

    /// Single-submit fused N-step MTP draft + verify (`depth in {4, 6, 8}`) + on-GPU accept check
    /// + conditional GDP rollback + MTP KV sync + MTP_H_LAST commit (1 GPU submit, 0 host uploads!).
    pub fn step_nc_spec(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_tok: u32,
        depth_req: u32,
    ) -> Result<(u32, [u32; 8], u64), ExecError> {
        if !self.graph_ready || !self.mtp_enabled || !self.embed_uploaded || self.embed_va == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let span_lock = (depth_req >> 31) & 1;
        let depth_raw = depth_req & 0x7FFF_FFFF;
        let is_tree8 = depth_raw == 108 && self.tree_ctrl[0].pb_bytes != 0;
        let depth = if is_tree8 || depth_raw >= 8 {
            8u32
        } else if depth_raw >= 6 {
            6u32
        } else if depth_raw >= 4 {
            4u32
        } else {
            3u32
        };
        let start_pos = self.active_slots[0].pos;
        if start_pos == 0 || start_pos.saturating_add(depth) > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[(
                self.scratch_va + scratch::MTP_H_LAST,
                self.active_mtp_h_va(0),
                MTP_H_BYTES,
            )],
        )?;
        self.write_spec_scalars(bar0, bar1, start_pos, anchor_tok, depth, span_lock)?;
        let mut chain = [GraphSlice::default(); 28];
        let n_slices = if is_tree8 {
            self.build_tree8_chain(&mut chain)
        } else {
            self.build_spec_chain(depth, &mut chain)
        };
        let total_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &chain[..n_slices], 4_000_000_000)?;
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[(
                self.active_mtp_h_va(0),
                self.scratch_va + scratch::MTP_H_LAST,
                MTP_H_BYTES,
            )],
        )?;
        let mut raw_toks = [0u8; 32];
        let mut raw_acc = [0u8; 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw_toks[..(depth as usize) * 4],
        )?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_ACCEPT,
            &mut raw_acc,
        )?;
        let accept = u32::from_le_bytes(raw_acc).clamp(1, depth);
        let mut out_toks = [0u32; 8];
        for r in 0..(depth as usize) {
            let v = u32::from_le_bytes(raw_toks[r * 4..r * 4 + 4].try_into().unwrap());
            out_toks[r] = if (r as u32) < accept {
                self.check_tok(0, v)
            } else {
                v & 0x7FFF_FFFF
            };
        }
        self.active_slots[0].pos = start_pos.saturating_add(accept);
        self.active_slots[0].mtp_synced = true;
        self.active_slots[0].df_synced = false;
        self.inc_pen_tokens(bar0, bar1, 0, &out_toks[..accept as usize])?;
        Ok((accept, out_toks, total_ns))
    }

    /// Single-submit lossless PLD/Suffix-Match direct verify (`2 <= draft_toks.len() <= 8`):
    /// parallel on-GPU EmbedLookup + target verify4/verify8 + on-GPU accept/GDP commit + MTP KV sync
    /// (zero host embedding uploads, zero MTP draft passes!).
    pub fn step_nc_pld(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        draft_toks: &[u32],
        span_lock: u32,
    ) -> Result<(u32, [u32; 8], u64), ExecError> {
        let depth = draft_toks.len() as u32;
        if !self.graph_ready
            || !self.mtp_enabled
            || !self.embed_uploaded
            || self.embed_va == 0
            || !(2..=8).contains(&depth)
            || self.pld_embed_stage8.pb_bytes == 0
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let start_pos = self.active_slots[0].pos;
        if start_pos == 0 || start_pos.saturating_add(depth) > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[(
                self.scratch_va + scratch::MTP_H_LAST,
                self.active_mtp_h_va(0),
                MTP_H_BYTES,
            )],
        )?;
        let slot = self.active_slots[0];
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, 0);
        let mut pkt = [0u8; (scratch::SCALAR_NEED_ROLLBACK as usize) + 4];
        let mut cfgs = [0u8; 8 * 32];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&start_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&depth.to_le_bytes());
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&slot.inv_temp.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&slot.rng_seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&depth.to_le_bytes());
        let score_stride = start_pos
            .saturating_add(depth)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&0u32.to_le_bytes());
        for r in 0..(depth as usize) {
            let po = (scratch::SCALAR_SLOT_POS as usize) + r * 4;
            pkt[po..po + 4].copy_from_slice(&(start_pos + r as u32).to_le_bytes());
            let io = (scratch::SCALAR_SLOT_INV_TEMP as usize) + r * 4;
            pkt[io..io + 4].copy_from_slice(&slot.inv_temp.to_le_bytes());
            let so = (scratch::SCALAR_SLOT_SEED as usize) + r * 8;
            pkt[so..so + 8].copy_from_slice(&slot.rng_seed.to_le_bytes());
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
            let doff = (scratch::SCALAR_DRAFT_IDS as usize) + r * 4;
            pkt[doff..doff + 4].copy_from_slice(&draft_toks[r].to_le_bytes());
        }
        let exec_d = depth.to_le_bytes();
        let mut lin_tree = [0u8; 64];
        for i in 0..8usize {
            let par: i32 = if i == 0 { -1 } else { (i - 1) as i32 };
            let anc: u32 = (1u32 << (i + 1)) - 1;
            lin_tree[i * 4..i * 4 + 4].copy_from_slice(&par.to_le_bytes());
            lin_tree[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&anc.to_le_bytes());
        }
        let span_bytes = (span_lock & 1).to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_EXEC_DEPTH, &exec_d),
                (self.scratch_va + scratch::SCALAR_TREE_PARENT, &lin_tree),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(depth as usize) * 32],
                ),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &span_bytes),
            ],
        )?;
        let (embed_sl, ver_body, ver_head) = if depth <= 4 {
            (
                self.pld_embed_stage4,
                self.verify4_body,
                self.lm_head_sample_ver4,
            )
        } else {
            let h8 = if self.lm_head_sample_ver8.pb_bytes != 0 {
                self.lm_head_sample_ver8
            } else if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
            (self.pld_embed_stage8, self.verify8_body, h8)
        };
        let total_ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[
                embed_sl,
                ver_body,
                ver_head,
                self.mtp_post_check[3],
                self.mtp_sync_small,
                self.mtp_post_commit,
            ],
            4_000_000_000,
        )?;
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[(
                self.active_mtp_h_va(0),
                self.scratch_va + scratch::MTP_H_LAST,
                MTP_H_BYTES,
            )],
        )?;
        let mut raw_toks = [0u8; 32];
        let mut raw_acc = [0u8; 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw_toks[..(depth as usize) * 4],
        )?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_ACCEPT,
            &mut raw_acc,
        )?;
        let accept = u32::from_le_bytes(raw_acc).clamp(1, depth);
        let mut out_toks = [0u32; 8];
        for r in 0..(depth as usize) {
            let v = u32::from_le_bytes(raw_toks[r * 4..r * 4 + 4].try_into().unwrap());
            out_toks[r] = if (r as u32) < accept {
                self.check_tok(0, v)
            } else {
                v & 0x7FFF_FFFF
            };
        }
        self.active_slots[0].pos = start_pos.saturating_add(accept);
        self.active_slots[0].mtp_synced = true;
        self.active_slots[0].df_synced = false;
        self.inc_pen_tokens(bar0, bar1, 0, &out_toks[..accept as usize])?;
        Ok((accept, out_toks, total_ns))
    }

    fn write_df_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        start_pos: u32,
        anchor_tok: u32,
        verify_b: u32,
    ) -> Result<(), ExecError> {
        let slot = self.active_slots[0];
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, 0);
        let mut pkt = [0u8; (scratch::SCALAR_SLOT_SEED as usize) + 16 * 8];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&start_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&verify_b.to_le_bytes());
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&slot.inv_temp.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&slot.rng_seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&verify_b.to_le_bytes());
        let score_stride = start_pos
            .saturating_add(verify_b)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&0u32.to_le_bytes());
        for r in 0..16usize {
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
        }
        for r in 0..(verify_b as usize) {
            let po = (scratch::SCALAR_SLOT_POS as usize) + r * 4;
            pkt[po..po + 4].copy_from_slice(&(start_pos + r as u32).to_le_bytes());
            let io = (scratch::SCALAR_SLOT_INV_TEMP as usize) + r * 4;
            pkt[io..io + 4].copy_from_slice(&slot.inv_temp.to_le_bytes());
            let so = (scratch::SCALAR_SLOT_SEED as usize) + r * 8;
            pkt[so..so + 8].copy_from_slice(&slot.rng_seed.to_le_bytes());
        }
        let mut df_ctl = [0u8; 8];
        df_ctl[0..4].copy_from_slice(&start_pos.to_le_bytes()); // SCALAR_DF_CTX_LEN
        df_ctl[4..8].copy_from_slice(&anchor_tok.to_le_bytes()); // SCALAR_DF_ANCHOR
        let vb_bytes = verify_b.to_le_bytes();
        // Reset linear tree metadata so `verify_body` never inherits stale `tree8` masks!
        let mut lin_tree = [0u8; 64];
        for i in 0..8usize {
            let par: i32 = if i == 0 { -1 } else { (i - 1) as i32 };
            let anc: u32 = (1u32 << (i + 1)) - 1;
            lin_tree[i * 4..i * 4 + 4].copy_from_slice(&par.to_le_bytes());
            lin_tree[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&anc.to_le_bytes());
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_EXEC_DEPTH, &vb_bytes),
                (self.scratch_va + scratch::SCALAR_TREE_PARENT, &lin_tree),
                (self.scratch_va + scratch::SCALAR_DF_CTX_LEN, &df_ctl),
                (self.scratch_va + scratch::SCALAR_DF_VERIFY_B, &vb_bytes),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfgs),
            ],
        )
    }

    /// Single-submit fused DFlash-2 (`block_size=16`, configurable verify `B=2..=16`) on slot 0:
    /// 5L DFlash-2 draft + CandidateSelector walk + VRAM embed stage + 40-block target verify
    /// + on-GPU accept check + conditional GDP rollback + DFlash-2 FP8 KV ring commit.
    pub fn step_nc_df16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_tok: u32,
        verify_b_req: u32,
    ) -> Result<(u32, [u32; 16], u64), ExecError> {
        let use_dash = self.dash_enabled;
        if !self.graph_ready
            || (!use_dash && (!self.df_enabled || !self.active_slots[0].df_synced))
            || (use_dash
                && self.dash_dmtp_enabled
                && (!self.mtp_enabled || !self.active_slots[0].mtp_synced))
            || !self.embed_uploaded
            || self.embed_va == 0
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let verify_b = verify_b_req.clamp(2, DF_BLOCK_SIZE as u32);
        let start_pos = self.active_slots[0].pos;
        if start_pos == 0 || start_pos.saturating_add(verify_b) > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut dmtp_ns = 0u64;
        let mut dmtp_t1: Option<u32> = None;
        let run_dmtp = use_dash && self.dash_dmtp_enabled && self.mtp_enabled;
        if run_dmtp {
            // Load slot 0's live MTP_H_LAST before Stage A DMTP (matches step_nc_spec)
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(
                    self.scratch_va + scratch::MTP_H_LAST,
                    self.active_mtp_h_va(0),
                    MTP_H_BYTES,
                )],
            )?;
            // DMTP Stage A: 1-step native Windowed-MTP -> T1 + pre-logit h_mtp in MTP_H_CUR
            self.write_mtp_scalars(bar0, bar1, 0, start_pos.saturating_sub(1), 1, 1)?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DRAFT_IDS,
                &anchor_tok.to_le_bytes(),
            )?;
            dmtp_ns = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_prep0, self.mtp_draft_body, self.lm_head_sample_mtp],
                2_000_000_000,
            )?;
            let mut t1_raw = [0u8; 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_OUT_TOK,
                &mut t1_raw,
            )?;
            dmtp_t1 = Some(u32::from_le_bytes(t1_raw) & 0x7FFF_FFFF);
        }
        self.write_df_scalars(bar0, bar1, start_pos, anchor_tok, verify_b)?;
        if let Some(t1) = dmtp_t1 {
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_DRAFT_IDS + 4,
                &t1.to_le_bytes(),
            )?;
        }
        let step_ns = if use_dash {
            // Zero drafter KV cache -> skip df_commit_ver_slice!
            self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[
                    self.dash_draft_slice,
                    self.verify_body,
                    self.lm_head_sample_ver,
                    self.df_post_slice,
                ],
                4_000_000_000,
            )?
        } else {
            self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[
                    self.df_draft_slice,
                    self.verify_body,
                    self.lm_head_sample_ver,
                    self.df_post_slice,
                    self.df_commit_ver_slice,
                ],
                4_000_000_000,
            )?
        };
        let total_ns = dmtp_ns.saturating_add(step_ns);
        let mut raw_toks = [0u8; 64];
        let mut raw_acc = [0u8; 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw_toks[..(verify_b as usize) * 4],
        )?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_ACCEPT,
            &mut raw_acc,
        )?;
        let accept = u32::from_le_bytes(raw_acc).clamp(1, verify_b);
        let mut sync_ns = 0u64;
        if run_dmtp {
            // Keep Windowed-MTP KV ring + active_mtp_h_va(0) synced across continuous DMTP rounds
            self.write_mtp_scalars(bar0, bar1, 0, start_pos.saturating_sub(1), accept, 2)?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_ACCEPT,
                &accept.to_le_bytes(),
            )?;
            let sync_slice = if accept <= 8 {
                self.mtp_sync_small
            } else {
                self.mtp_sync_body
            };
            sync_ns = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[sync_slice, self.mtp_post_commit],
                2_000_000_000,
            )?;
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(
                    self.active_mtp_h_va(0),
                    self.scratch_va + scratch::MTP_H_LAST,
                    MTP_H_BYTES,
                )],
            )?;
        }
        let total_ns = total_ns.saturating_add(sync_ns);
        let mut out_toks = [0u32; 16];
        for r in 0..(verify_b as usize) {
            let v = u32::from_le_bytes(raw_toks[r * 4..r * 4 + 4].try_into().unwrap());
            out_toks[r] = if (r as u32) < accept {
                self.check_tok(0, v)
            } else {
                v & 0x7FFF_FFFF
            };
        }
        self.active_slots[0].pos = start_pos.saturating_add(accept);
        self.active_slots[0].rng_seed = self.active_slots[0].rng_seed.wrapping_add(verify_b as u64);
        self.active_slots[0].df_synced = !use_dash;
        self.active_slots[0].mtp_synced = run_dmtp;
        self.inc_pen_tokens(bar0, bar1, 0, &out_toks[..accept as usize])?;
        Ok((accept, out_toks, total_ns))
    }

    /// Multi-slot depth-4 MTP speculative decoding (`2 <= L <= 4` slots in `0..NC_MTP_SLOTS`).
    /// Drafts 3 steps per lane sharing ONE `lm_head_sample_mb` per step, verifies all 8 tokens
    /// in ONE `mb_verify_body + head_ver8` pass, commits Twig GDP factors for both lanes in ONE
    /// launch, and syncs both lanes' MTP KV rings in ONE GPU-chained post-verify submit (0 DMA copies!).
    /// Runtime LuckySpec CoPrune configuration (`0` = exact K=10; `k_min | (resid<<8) | (use_anc<<16)`).
    fn default_dg_state_bytes() -> [u8; 128] {
        let mut st = [0u8; 128];
        // ledger[0..8] = 0.0, consec[0..8] = 0, rar[0..8] = 0.65, zero_streak[0..8] = 0
        for s in 0..8usize {
            st[64 + s * 4..68 + s * 4].copy_from_slice(&0.65f32.to_le_bytes());
        }
        st
    }

    fn reset_dg_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
    ) -> Result<(), ExecError> {
        if sid >= 8 {
            return Ok(());
        }
        let off = (sid as u64) * 4;
        let zero_f = 0.0f32.to_le_bytes();
        let zero_u = 0u32.to_le_bytes();
        let init_rar = 0.65f32.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALAR_DG_LEDGER + off, &zero_f),
                (self.scratch_va + scratch::SCALAR_DG_CONSEC + off, &zero_u),
                (self.scratch_va + scratch::SCALAR_DG_RAR + off, &init_rar),
                (self.scratch_va + scratch::SCALAR_DG_ZERO_STREAK + off, &zero_u),
            ],
        )
    }

    /// Configure opt-in DriftGuard (`arXiv:2612.19204`) + AdaptiveSpec (`arXiv:2609.02897`),
    /// optionally uploading the 32 KiB protected-token bitmask (`262,144` bits) once at boot.
    pub fn set_driftguard_cfg(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        cfg_raw: &[u8; 40],
        mask_opt: Option<&[u8]>,
    ) -> Result<u32, ExecError> {
        if !self.graph_ready || self.driftguard_mask_va == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        if let Some(mask) = mask_opt {
            if mask.len() != DRIFTGUARD_MASK_BYTES {
                return Err(ExecError::MissingStaticInfo);
            }
            self.rt
                .upload_vram_dma(bar0, bar1, self.driftguard_mask_va, mask)?;
        }
        let cfg = NcDriftGuardCfg::from_ipc_bytes(cfg_raw, self.driftguard_mask_va);
        let cfg_bytes = cfg.to_gpu_bytes();
        let st_bytes = Self::default_dg_state_bytes();
        let zero_lock = 0u32.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALAR_DG_CFG, &cfg_bytes),
                (self.scratch_va + scratch::SCALAR_DG_STATE, &st_bytes),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &zero_lock),
            ],
        )?;
        Ok(cfg.flags)
    }

    pub fn set_coprune_cfg(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        cfg: u32,
        accept_probs: Option<&[u8; 32]>,
    ) -> Result<(), ExecError> {
        if !self.graph_ready {
            return Err(ExecError::MissingStaticInfo);
        }
        let zeros = [0u8; 32];
        let p_bytes: &[u8] = match accept_probs {
            Some(p) => p,
            None => &zeros,
        };
        let cfg_bytes = cfg.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_bytes),
                (self.scratch_va + scratch::SCALAR_ACCEPT_PROB, p_bytes),
            ],
        )
    }

    /// Upload a chunk of the 262K Q2 permutation (`q2_perm[262144]`), optionally repack Q2 in-place
    /// (`commit == 2`, ~8 ms) and set the lossless FR-Spec draft tile cap (`draft_tiles <= 8192`).
    pub fn set_frspec_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u64,
        data: &[u8],
        draft_tiles: u32,
        commit: u32,
    ) -> Result<u64, ExecError> {
        if !self.graph_ready || self.lm_head_q2_perm_va == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let max_bytes = (VOCAB_SIZE as u64) * 4;
        if !data.is_empty() {
            if byte_off.saturating_add(data.len() as u64) > max_bytes {
                return Err(ExecError::MissingStaticInfo);
            }
            self.rt.upload_vram_dma(bar0, bar1, self.lm_head_q2_perm_va + byte_off, data)?;
        }
        let mut repack_ns = 0u64;
        if commit != 0 {
            if commit >= 2 && self.lm_head_q2_repack.pb_bytes != 0 {
                repack_ns = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.lm_head_q2_repack],
                    4_000_000_000,
                )?;
            }
            let max_tiles = (VOCAB_SIZE / 32) as u32;
            let clamped = if draft_tiles == 0 || draft_tiles > max_tiles {
                max_tiles
            } else {
                draft_tiles.max(64)
            };
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DRAFT_Q2_TILES,
                &clamped.to_le_bytes(),
            )?;
        }
        Ok(repack_ns)
    }

    pub fn step_nc_mb_spec4(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        anchors: &[u32],
        depth_req: usize,
        lane_span_mask: u32,
    ) -> Result<([u8; MAX_BATCH_SLOTS], [u32; 32], u64), ExecError> {
        let l_cnt = lane_slots.len();
        if !self.graph_ready
            || !self.mtp_enabled
            || !self.embed_uploaded
            || self.embed_va == 0
            || !(1..=NC_MTP_SLOTS).contains(&l_cnt)
            || self.mb_mtp_prep2[0].pb_bytes == 0
            || anchors.len() < l_cnt
        {
            return Err(ExecError::MissingStaticInfo);
        }
        // Default scaling across all 8 active slots (`B = L * D <= 16`):
        // - L in 1..=2 -> depth=4 (B=4..8, `mb_verify_body`)
        // - L in 3..=4 -> depth=2 default (B=6..8, `mb_verify_body`; explicit `depth_req=3` runs `mb_verify16_body`)
        // - L in 5..=8 -> depth=2 (B=10..16, `mb_verify16_body`, 1 batched MTP draft step)
        let default_d: usize = if l_cnt <= 2 { 4 } else { 2 };
        let depth: usize = if depth_req == 0 {
            default_d
        } else if (2..=4).contains(&depth_req) && l_cnt * depth_req <= NC_MAX_VERIFY_BATCH {
            depth_req
        } else {
            return Err(ExecError::MissingStaticInfo);
        };
        let total_b = l_cnt * depth;
        let mut max_raw_pos = 0u32;
        for &sid in lane_slots {
            let s = sid as usize;
            if s >= NC_MTP_SLOTS
                || s >= self.num_active_slots
                || self.active_slots[s].pos == 0
                || self.active_slots[s].pos.saturating_add(depth as u32) > self.max_seq_len
            {
                return Err(ExecError::MissingStaticInfo);
            }
            max_raw_pos = max_raw_pos.max(self.active_slots[s].pos);
        }
        let s = self.scratch_va;
        let (ver_body, ver_head) = if total_b <= 8 {
            let head_ver8 = if self.lm_head_sample_mb_ver8.pb_bytes != 0 {
                self.lm_head_sample_mb_ver8
            } else if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
            (self.mb_verify_body, head_ver8)
        } else {
            let head_ver16 = if self.lm_head_sample_mb_ver16.pb_bytes != 0 {
                self.lm_head_sample_mb_ver16
            } else {
                self.lm_head_sample_ver
            };
            (self.mb_verify16_body, head_ver16)
        };
        let mb_ctl_va = s + scratch::PF_STAGE_BF16 + 0x7_0000;

        // Pack 8-lane NcMbMtpCtlBuf header (+0..624; exact 720 B struct with accepts@624, ver_toks@656)
        let mut ctl = [0u8; 624];
        for li in 0..l_cnt {
            let sid = lane_slots[li];
            let st = self.active_slots[sid as usize];
            ctl[li * 4..li * 4 + 4].copy_from_slice(&sid.to_le_bytes());
            ctl[32 + li * 4..36 + li * 4].copy_from_slice(&st.pos.to_le_bytes());
            ctl[64 + li * 4..68 + li * 4].copy_from_slice(&st.inv_temp.to_le_bytes());
            ctl[96 + li * 8..104 + li * 8].copy_from_slice(&st.rng_seed.to_le_bytes());
            ctl[160 + li * 4..164 + li * 4].copy_from_slice(&anchors[li].to_le_bytes());
            ctl[192 + li * 8..200 + li * 8]
                .copy_from_slice(&self.active_mtp_h_va(sid as usize).to_le_bytes());
            ctl[256 + li * 32..288 + li * 32]
                .copy_from_slice(&st.encode_samp_cfg(self.pen_counts_va, sid as usize));
        }
        let max_p = max_raw_pos
            .saturating_add(depth as u32)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        ctl[608..612].copy_from_slice(&max_p.to_le_bytes());
        ctl[612..616].copy_from_slice(&self.max_seq_len.to_le_bytes());
        ctl[616..620].copy_from_slice(&(l_cnt as u32).to_le_bytes());
        ctl[620..624].copy_from_slice(&(depth as u32).to_le_bytes());
        let span_bytes = (lane_span_mask & 0xFF).to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (mb_ctl_va, &ctl),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &span_bytes),
            ],
        )?;

        // Single-submit fused batched L-lane (L=1..8, B=L*D<=16) MTP + FR-Spec shared draft heads
        // + mb_verify_body/mb_verify16_body + on-GPU accept check + Twig GDP commit + L-lane MTP KV sync!
        let head_mtp_mb = if self.lm_head_sample_mb_mtp.pb_bytes != 0 {
            self.lm_head_sample_mb_mtp
        } else {
            self.lm_head_sample_mb
        };
        let mut chain = [GraphSlice::default(); 40];
        let mut n = 0usize;
        for d in 0..(depth - 1) {
            chain[n] = self.mb_mtp_prep2[d];
            chain[n + 1] = self.mb_mtp_draft_body;
            chain[n + 2] = self.mb_mtp_head_prep2[d];
            chain[n + 3] = head_mtp_mb;
            chain[n + 4] = self.mb_mtp_head_save[d];
            n += 5;
        }
        chain[n] = ver_body;
        chain[n + 1] = ver_head;
        chain[n + 2] = self.mb_mtp_accept_check;
        chain[n + 3] = self.mb_gdp_commit;
        n += 4;
        for li in 0..l_cnt {
            chain[n] = self.mb_mtp_sync_prep[li];
            chain[n + 1] = self.mtp_sync_small;
            n += 2;
        }
        chain[n] = self.mb_mtp_sync_done;
        n += 1;
        let total_ns = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n], 4_000_000_000)?;

        // Single 96-byte download: accepts[8] (+624) + raw ver_toks[16] (+656..720)
        let mut raw_res = [0u8; 96];
        self.rt.download_vram_dma(bar0, bar1, mb_ctl_va + 624, &mut raw_res)?;

        let mut accepts = [0u8; MAX_BATCH_SLOTS];
        let mut acc_u32 = [0u32; MAX_BATCH_SLOTS];
        let mut out_toks = [0u32; 32];
        for li in 0..l_cnt {
            let sid = lane_slots[li] as usize;
            let acc = (u32::from_le_bytes(raw_res[li * 4..li * 4 + 4].try_into().unwrap()) as usize)
                .clamp(1, depth);
            accepts[li] = acc as u8;
            acc_u32[li] = acc as u32;
            for r in 0..depth {
                let src_row = li * depth + r;
                let off = 32 + src_row * 4;
                let v = u32::from_le_bytes(raw_res[off..off + 4].try_into().unwrap());
                out_toks[li * 4 + r] = self.check_tok(sid, v);
            }
        }

        for li in 0..l_cnt {
            let sid = lane_slots[li] as usize;
            let acc = acc_u32[li] as usize;
            self.active_slots[sid].pos = self.active_slots[sid].pos.saturating_add(acc as u32);
            self.active_slots[sid].mtp_synced = true;
            self.active_slots[sid].df_synced = false;
            self.inc_pen_tokens(bar0, bar1, sid, &out_toks[li * 4..li * 4 + acc])?;
        }

        Ok((accepts, out_toks, total_ns))
    }

    pub fn step_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        batch: u32,
        draft_ids: &[u32; 15],
    ) -> Result<(u32, [u32; 16], [u32; 26], u64), ExecError> {
        let b = batch as usize;
        let eb = self.embed_bytes();
        if !self.graph_ready
            || !self.mtp_enabled
            || !(2..=NC_MAX_VERIFY_BATCH).contains(&b)
            || pairs_bytes.len() < b * eb
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let start_pos = self.active_slots[0].pos;
        if start_pos.saturating_add(batch) > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..b * eb],
        )?;
        self.write_ver_scalars(bar0, bar1, start_pos, batch)?;
        let (vbody, vhead) = if batch <= 4 {
            (self.verify4_body, self.lm_head_sample_ver4)
        } else if batch <= 8 {
            let head8 = if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
            (self.verify8_body, head8)
        } else {
            (self.verify_body, self.lm_head_sample_ver)
        };
        let mut total_ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[vbody, vhead],
            4_000_000_000,
        )?;
        let mut raw = [0u8; NC_MAX_VERIFY_BATCH * 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw[..b * 4],
        )?;
        let mut out_toks = [0u32; 16];
        for r in 0..b {
            let v = u32::from_le_bytes(raw[r * 4..r * 4 + 4].try_into().unwrap());
            out_toks[r] = self.check_tok(0, v);
        }
        let mut accept = 1usize;
        while accept < b && out_toks[accept - 1] == draft_ids[accept - 1] {
            accept += 1;
        }
        // Commit accepted GDP state across all 32 layers in ONE Twig/HybridSpec launch
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_ACCEPT,
            &(accept as u32).to_le_bytes(),
        )?;
        total_ns = total_ns.saturating_add(self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.gdp_commit_slice],
            2_000_000_000,
        )?);
        if start_pos > 0 {
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(self.scratch_va + scratch::MTP_H_LAST, self.active_mtp_h_va(0), MTP_H_BYTES)],
            )?;
            self.write_mtp_scalars(bar0, bar1, 0, start_pos - 1, accept as u32, 2)?;
            let sync_slice = if accept <= 8 {
                self.mtp_sync_small
            } else {
                self.mtp_sync_body
            };
            total_ns = total_ns.saturating_add(self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[sync_slice],
                4_000_000_000,
            )?);
        }
        let src_last = self.scratch_va + scratch::H_RAW_BUF + ((accept - 1) as u64) * MTP_H_BYTES;
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.active_mtp_h_va(0), src_last, MTP_H_BYTES),
                (self.scratch_va + scratch::MTP_H_LAST, src_last, MTP_H_BYTES),
            ],
        )?;
        self.active_slots[0].pos = start_pos.saturating_add(accept as u32);
        self.active_slots[0].mtp_synced = true;
        self.active_slots[0].df_synced = false;
        self.inc_pen_tokens(bar0, bar1, 0, &out_toks[..accept])?;
        Ok((accept as u32, out_toks, [0u32; 26], total_ns))
    }

    pub fn reset_active_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        _req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        let sid = slot_id as usize;
        if !self.graph_ready || sid >= self.num_active_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let gdp_va = self.active_gdp_va(sid);
        self.rt
            .memset_vram_dma(bar0, bar1, gdp_va, GDP_TOTAL_STATE_BYTES, 0)?;
        if sid < NC_MTP_SLOTS && self.mtp_enabled {
            self.rt
                .memset_vram_dma(bar0, bar1, self.active_mtp_dsa_va(sid), MTP_WIN_SLOT_BYTES, 0)?;
            self.rt
                .memset_vram_dma(bar0, bar1, self.active_mtp_h_va(sid), MTP_H_BYTES, 0)?;
            if sid == 0 {
                self.rt
                    .memset_vram_dma(bar0, bar1, self.scratch_va + scratch::MTP_H_LAST, MTP_H_BYTES, 0)?;
            }
        }
        self.active_slots[sid] = NcActiveSlot {
            pos: 0,
            inv_temp: if sampling.temperature > 1.0e-6 {
                1.0 / sampling.temperature
            } else {
                0.0
            },
            rng_seed: seed.max(1),
            mtp_synced: false,
            df_synced: false,
            sampling,
        };
        self.zero_pen_slot(bar0, bar1, sid)?;
        self.reset_dg_slot(bar0, bar1, sid)?;
        Ok(())
    }

    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        self.reset_active_slot(bar0, bar1, 0, sampling, seed, req_loop_depth)
    }

    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        if self.recorded_qmds == 0 {
            return (0, 0, 0, 0, 0, 0, 0);
        }
        (
            self.num_prefix_slots as u32,
            self.max_seq_len,
            DSA_TOKEN_ALL_LAYERS_BYTES as u32,
            self.max_seq_len,
            self.num_active_slots as u32,
            self.pf_max_batch as u32,
            self.max_seq_len,
        )
    }

    #[inline]
    fn pf_chunk_cap(&self, _pos: u32) -> usize {
        // LiteTopK (`k_nc_dsa_index_topk_fused`) eliminates the O(B * seq_len) IDX_SCORES
        // matrix, unlocking full `pf_max_batch = 1024` all the way to `256K` context!
        self.pf_max_batch
    }

    pub fn step_slot_prefill(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let sid = slot_id as usize;
        if !self.graph_ready || sid >= self.num_active_slots || token_count == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let eb = self.embed_bytes();
        let total = token_count as usize;
        if pairs_bytes.len() < total * eb {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut done = 0usize;
        let mut total_ns = 0u64;
        let mut tok = 0u32;
        while done < total {
            let cap = self.pf_chunk_cap(self.active_slots[sid].pos);
            let chunk = (total - done).min(cap);
            let is_last = done + chunk == total;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::EMBED_BF16,
                &pairs_bytes[done * eb..(done + chunk) * eb],
            )?;
            let (t, dt) = self.exec_slot_batch_in_embed(
                bar0,
                bar1,
                sid,
                chunk as u32,
                want_sample && is_last,
            )?;
            tok = t;
            total_ns = total_ns.saturating_add(dt);
            done += chunk;
        }
        Ok((tok, total_ns))
    }

    pub fn step_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        self.step_slot_prefill(bar0, bar1, 0, pairs_bytes, token_count, want_sample)
    }

    pub fn step_multi_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        lane_slots: &[u32],
        _use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), ExecError> {
        let b = lane_slots.len();
        if !self.graph_ready || b == 0 || b > self.num_active_slots || b > MAX_BATCH_SLOTS {
            return Err(ExecError::MissingStaticInfo);
        }
        for &sid in lane_slots {
            if (sid as usize) >= self.num_active_slots {
                return Err(ExecError::MissingStaticInfo);
            }
        }
        let eb = self.embed_bytes();
        if pairs_bytes.len() < b * eb {
            return Err(ExecError::MissingStaticInfo);
        }
        if b == 1 {
            let sid = lane_slots[0];
            let (tok, dt) = self.step_slot_prefill(bar0, bar1, sid, pairs_bytes, 1, true)?;
            let mut out = [0u32; MAX_BATCH_SLOTS];
            out[0] = tok;
            return Ok((out, dt));
        }

        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..b * eb],
        )?;
        self.write_mb_scalars(bar0, bar1, lane_slots)?;
        let body_slice = if b >= 5 && self.mb_gemm_preferred {
            self.mb_decode_gemm_body
        } else {
            self.mb_decode_body
        };
        let dt_ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[body_slice, self.lm_head_sample_mb],
            4_000_000_000,
        )?;
        for &sid in lane_slots {
            let s = sid as usize;
            self.active_slots[s].pos = self.active_slots[s].pos.saturating_add(1);
            self.active_slots[s].mtp_synced = false;
            self.active_slots[s].df_synced = false;
        }
        let mut raw = [0u8; MAX_BATCH_SLOTS * 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw[..b * 4],
        )?;
        let mut out = [0u32; MAX_BATCH_SLOTS];
        for r in 0..b {
            let v = u32::from_le_bytes(raw[r * 4..r * 4 + 4].try_into().unwrap());
            let sid = lane_slots[r] as usize;
            out[r] = self.check_tok(sid, v);
            self.inc_pen_tokens(bar0, bar1, sid, &[out[r]])?;
        }
        Ok((out, dt_ns))
    }

    pub fn stage_pf_pairs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_off: u32,
        tok_count: u32,
        pairs_bytes: &[u8],
    ) -> Result<(), ExecError> {
        if !self.graph_ready {
            return Err(ExecError::MissingStaticInfo);
        }
        let eb = self.embed_bytes();
        let end = (tok_off as usize).saturating_add(tok_count as usize);
        if end > self.pf_max_batch || pairs_bytes.len() < (tok_count as usize) * eb {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::PF_STAGE_BF16 + (tok_off as u64) * (eb as u64),
            &pairs_bytes[..(tok_count as usize) * eb],
        )
    }

    pub fn exec_pf_large(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        _skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<u64, ExecError> {
        let sid = slot_id as usize;
        if !self.graph_ready
            || sid >= self.num_active_slots
            || tok_count == 0
            || (tok_count as usize) > self.pf_max_batch
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let eb = self.embed_bytes() as u64;
        let total = tok_count as usize;
        let mut done = 0usize;
        let mut total_ns = 0u64;
        while done < total {
            let cap = self.pf_chunk_cap(self.active_slots[sid].pos);
            let sub = (total - done).min(cap);
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(
                    self.scratch_va + scratch::EMBED_BF16,
                    self.scratch_va + scratch::PF_STAGE_BF16 + (done as u64) * eb,
                    (sub as u64) * eb,
                )],
            )?;
            let (_, dt) = self.exec_slot_batch_in_embed(bar0, bar1, sid, sub as u32, false)?;
            total_ns = total_ns.saturating_add(dt);
            done += sub;
        }
        Ok(total_ns)
    }

    fn exec_gdp_fp8_transfer(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_va: u64,
        src_va: u64,
        unpack: bool,
    ) -> Result<(), ExecError> {
        let mut ptrs = [0u8; 16];
        ptrs[0..8].copy_from_slice(&dst_va.to_le_bytes());
        ptrs[8..16].copy_from_slice(&src_va.to_le_bytes());
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_GDP_PACK_DST,
            &ptrs,
        )?;
        let slice = if unpack {
            self.gdp_unpack_fp8_slice
        } else {
            self.gdp_pack_fp8_slice
        };
        let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[slice], 2_000_000_000)?;
        Ok(())
    }

    fn prefix_slot_regions(
        &self,
        slot: NcPrefixSlot,
    ) -> ([(u64, u64); 1 + NUM_DSA_LAYERS * 3 + 4], usize, u64) {
        let pos = slot.saved_pos as u64;
        let kv_copy = pos * (DSA_KV_ROW_BYTES as u64);
        let ik_copy = pos * (DSA_IK_ROW_BYTES as u64);
        let sc_copy = pos * (DSA_IK_SC_BYTES as u64);
        let mut regions = [(0u64, 0u64); 1 + NUM_DSA_LAYERS * 3 + 4];
        regions[0] = (slot.gdp_state_va, GDP_PREFIX_TOTAL_BYTES);
        let mut n = 1usize;
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            regions[n] = (slot.dsa_va + loff, kv_copy);
            regions[n + 1] = (slot.dsa_va + ik_off, ik_copy);
            regions[n + 2] = (slot.dsa_va + sc_off, sc_copy);
            n += 3;
        }
        if slot.has_mtp_kv && slot.mtp_dsa_va != 0 {
            // Windowed-MTP ring buffer: only 1.04 MiB KV (158x smaller than 165 MiB full-256K DSA!)
            regions[n] = (slot.mtp_dsa_va, MTP_WIN_SLOT_BYTES);
            regions[n + 1] = (slot.mtp_h_va, MTP_H_BYTES);
            n += 2;
        }
        let mut total = 0u64;
        for &(_, len) in &regions[..n] {
            total += len;
        }
        (regions, n, total)
    }

    pub fn save_prefix_slot_from_active(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        active_slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        let aid = active_slot_id as usize;
        if !self.graph_ready || aid >= self.num_active_slots || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[aid].pos;
        if pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let src_gdp = self.active_gdp_va(aid);
        let src_dsa = self.active_dsa_va(aid);
        let dst_gdp = self.prefix_slots[idx].gdp_state_va;
        let dst_dsa = self.prefix_slots[idx].dsa_va;
        let kv_copy = (pos as u64) * (DSA_KV_ROW_BYTES as u64);
        let ik_copy = (pos as u64) * (DSA_IK_ROW_BYTES as u64);
        let sc_copy = (pos as u64) * (DSA_IK_SC_BYTES as u64);
        let mut ops = [(0u64, 0u64, 0u64); NUM_DSA_LAYERS * 3 + 5];
        let mut n_ops = NUM_DSA_LAYERS * 3;
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            ops[d * 3] = (dst_dsa + loff, src_dsa + loff, kv_copy);
            ops[d * 3 + 1] = (dst_dsa + ik_off, src_dsa + ik_off, ik_copy);
            ops[d * 3 + 2] = (dst_dsa + sc_off, src_dsa + sc_off, sc_copy);
        }
        let save_mtp = self.mtp_enabled
            && aid < NC_MTP_SLOTS
            && self.active_slots[aid].mtp_synced
            && self.prefix_slots[idx].mtp_dsa_va != 0;
        if save_mtp {
            let dst_m = self.prefix_slots[idx].mtp_dsa_va;
            let src_m = self.active_mtp_dsa_va(aid);
            ops[n_ops] = (dst_m, src_m, MTP_WIN_SLOT_BYTES);
            ops[n_ops + 1] = (
                self.prefix_slots[idx].mtp_h_va,
                self.active_mtp_h_va(aid),
                MTP_H_BYTES,
            );
            n_ops += 2;
        }
        let save_df = self.df_enabled
            && aid < NC_DF_SLOTS
            && self.active_slots[aid].df_synced
            && self.prefix_slots[idx].df_ring_va != 0;
        if save_df {
            ops[n_ops] = (
                self.prefix_slots[idx].df_ring_va,
                self.df_rings_va + (aid as u64) * DF_RING_SLOT_BYTES,
                DF_RING_SLOT_BYTES,
            );
            n_ops += 1;
        }
        let t0 = chaos::time::now_ns();
        self.exec_gdp_fp8_transfer(bar0, bar1, dst_gdp, src_gdp, false)?;
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        let dt = chaos::time::now_ns().saturating_sub(t0);
        self.prefix_slots[idx].saved_pos = pos;
        self.prefix_slots[idx].has_mtp_kv = save_mtp;
        self.prefix_slots[idx].has_df_ring = save_df;
        self.prefix_slots[idx].valid = true;
        Ok((pos, dt))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn restore_prefix_to_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        active_slot_id: u32,
        cache_slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        _req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        let aid = active_slot_id as usize;
        let idx = cache_slot_id as usize;
        if !self.graph_ready
            || aid >= self.num_active_slots
            || idx >= self.num_prefix_slots
            || !self.prefix_slots[idx].valid
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
        let dst_gdp = self.active_gdp_va(aid);
        let dst_dsa = self.active_dsa_va(aid);
        let kv_copy = (slot.saved_pos as u64) * (DSA_KV_ROW_BYTES as u64);
        let ik_copy = (slot.saved_pos as u64) * (DSA_IK_ROW_BYTES as u64);
        let sc_copy = (slot.saved_pos as u64) * (DSA_IK_SC_BYTES as u64);
        let mut ops = [(0u64, 0u64, 0u64); NUM_DSA_LAYERS * 3 + 5];
        let mut n_ops = NUM_DSA_LAYERS * 3;
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            ops[d * 3] = (dst_dsa + loff, slot.dsa_va + loff, kv_copy);
            ops[d * 3 + 1] = (dst_dsa + ik_off, slot.dsa_va + ik_off, ik_copy);
            ops[d * 3 + 2] = (dst_dsa + sc_off, slot.dsa_va + sc_off, sc_copy);
        }
        let restore_mtp = self.mtp_enabled && aid < NC_MTP_SLOTS && slot.has_mtp_kv;
        if restore_mtp {
            let src_m = slot.mtp_dsa_va;
            let dst_m = self.active_mtp_dsa_va(aid);
            ops[n_ops] = (dst_m, src_m, MTP_WIN_SLOT_BYTES);
            ops[n_ops + 1] = (
                self.active_mtp_h_va(aid),
                slot.mtp_h_va,
                MTP_H_BYTES,
            );
            n_ops += 2;
        }
        let restore_df = self.df_enabled && aid < NC_DF_SLOTS && slot.has_df_ring;
        if restore_df {
            ops[n_ops] = (
                self.df_rings_va + (aid as u64) * DF_RING_SLOT_BYTES,
                slot.df_ring_va,
                DF_RING_SLOT_BYTES,
            );
            n_ops += 1;
        }
        let t0 = chaos::time::now_ns();
        self.exec_gdp_fp8_transfer(bar0, bar1, dst_gdp, slot.gdp_state_va, true)?;
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        if self.mtp_enabled && aid < NC_MTP_SLOTS && !restore_mtp {
            self.rt
                .memset_vram_dma(bar0, bar1, self.active_mtp_dsa_va(aid), MTP_WIN_SLOT_BYTES, 0)?;
            self.rt
                .memset_vram_dma(bar0, bar1, self.active_mtp_h_va(aid), MTP_H_BYTES, 0)?;
        }
        let dt = chaos::time::now_ns().saturating_sub(t0);
        self.active_slots[aid] = NcActiveSlot {
            pos: slot.saved_pos,
            inv_temp: if sampling.temperature > 1.0e-6 {
                1.0 / sampling.temperature
            } else {
                0.0
            },
            rng_seed: seed.max(1),
            mtp_synced: restore_mtp,
            df_synced: restore_df,
            sampling,
        };
        self.zero_pen_slot(bar0, bar1, aid)?;
        self.reset_dg_slot(bar0, bar1, aid)?;
        Ok((slot.saved_pos, dt))
    }

    pub fn export_prefix_meta(&self, slot_id: u32) -> Result<(u32, bool, u64), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
        if !slot.valid || slot.saved_pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let (_, _, total_bytes) = self.prefix_slot_regions(slot);
        Ok((slot.saved_pos, slot.has_mtp_kv, total_bytes))
    }

    pub fn export_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        let (_, _, total_bytes) = self.export_prefix_meta(slot_id)?;
        let chunk_len = dst_buf.len() as u64;
        if chunk_len == 0
            || chunk_len > 8 * 1024 * 1024
            || byte_offset.checked_add(chunk_len).is_none_or(|e| e > total_bytes)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
        let (regions, n_regions, _) = self.prefix_slot_regions(slot);
        let byte_end = byte_offset + chunk_len;
        let t0 = chaos::time::now_ns();
        let mut cursor = 0u64;
        for &(va, len) in &regions[..n_regions] {
            if len == 0 {
                continue;
            }
            let ov_s = cursor.max(byte_offset);
            let ov_e = (cursor + len).min(byte_end);
            if ov_s < ov_e {
                let lo = (ov_s - byte_offset) as usize;
                let hi = (ov_e - byte_offset) as usize;
                self.rt
                    .download_vram_dma(bar0, bar1, va + (ov_s - cursor), &mut dst_buf[lo..hi])?;
            }
            cursor += len;
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        Ok((dst_buf.len() as u32, dt_ns))
    }

    pub fn import_prefix_begin(
        &mut self,
        slot_id: u32,
        saved_pos: u32,
        use_t1: bool,
    ) -> Result<(u64, u32), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready
            || idx >= self.num_prefix_slots
            || saved_pos == 0
            || saved_pos > self.max_seq_len
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let has_mtp_kv = use_t1 && self.mtp_enabled && self.prefix_slots[idx].mtp_dsa_va != 0;
        self.prefix_slots[idx].saved_pos = saved_pos;
        self.prefix_slots[idx].has_mtp_kv = has_mtp_kv;
        self.prefix_slots[idx].has_df_ring = false;
        self.prefix_slots[idx].valid = false;
        let (_, _, total_bytes) = self.prefix_slot_regions(self.prefix_slots[idx]);
        Ok((total_bytes, 0))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn import_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        src_buf: &[u8],
        is_final: bool,
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
        if slot.valid || slot.saved_pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let (regions, n_regions, total_bytes) = self.prefix_slot_regions(slot);
        let chunk_len = src_buf.len() as u64;
        if chunk_len == 0
            || chunk_len > 8 * 1024 * 1024
            || byte_offset.checked_add(chunk_len).is_none_or(|e| e > total_bytes)
            || (is_final && byte_offset + chunk_len != total_bytes)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let byte_end = byte_offset + chunk_len;
        let t0 = chaos::time::now_ns();
        let mut cursor = 0u64;
        for &(va, len) in &regions[..n_regions] {
            if len == 0 {
                continue;
            }
            let ov_s = cursor.max(byte_offset);
            let ov_e = (cursor + len).min(byte_end);
            if ov_s < ov_e {
                let lo = (ov_s - byte_offset) as usize;
                let hi = (ov_e - byte_offset) as usize;
                self.rt
                    .upload_vram_dma(bar0, bar1, va + (ov_s - cursor), &src_buf[lo..hi])?;
            }
            cursor += len;
        }
        if is_final {
            self.prefix_slots[idx].valid = true;
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        Ok((src_buf.len() as u32, dt_ns))
    }

    pub fn restore_prefix_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        self.restore_prefix_to_slot(bar0, bar1, 0, slot_id, sampling, seed, req_loop_depth)
    }

    pub fn evict_prefix_slot(&mut self, slot_id: u32) -> Result<u32, ExecError> {
        let idx = slot_id as usize;
        if idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        self.prefix_slots[idx].valid = false;
        self.prefix_slots[idx].saved_pos = 0;
        Ok(0)
    }

    #[inline]
    fn teacher_df_taps_va(&self) -> u64 {
        if self.df_enabled && self.df_taps_va != 0 {
            self.df_taps_va
        } else if self.gdp_snap_va != 0 {
            self.gdp_snap_va + TEACHER_DF_TAPS_SNAP_OFF
        } else {
            0
        }
    }

    /// Stage BF16 token embeddings `[seq_len, 3072]` into `EMBED_BF16` for prefill-speed teacher dumping.
    pub fn stage_nc_teacher_embeds(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        embed_bytes: &[u8],
        seq_len: u32,
    ) -> Result<(), ExecError> {
        let l = seq_len as usize;
        let max_l = self.pf_max_batch.min(TEACHER_MAX_SEQ);
        let eb = self.embed_bytes();
        if !self.graph_ready
            || l < TEACHER_MIN_SEQ
            || l > max_l
            || embed_bytes.len() < l.saturating_mul(eb)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &embed_bytes[..l * eb],
        )
    }

    /// Execute one prefill-speed (`B = seq_len <= 1024`) teacher feature + top-64 exact INT8 logit
    /// extraction pass on transient slot 0 (`CHNCFEAT` v1). Zero impact on normal serving or prefix cache.
    pub fn exec_nc_teacher_run(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        seq_len: u32,
        anchors: &[u32],
        req_flags: u32,
        out_inline: &mut [u8],
    ) -> Result<(u32, u32, u64, u32, u32, u32), ExecError> {
        let l = seq_len as usize;
        let m = anchors.len();
        let max_l = self.pf_max_batch.min(TEACHER_MAX_SEQ);
        if !self.graph_ready
            || l < TEACHER_MIN_SEQ
            || l > max_l
            || m == 0
            || m > TEACHER_MAX_ANCHORS
            || self.lm_head_teacher_top64.pb_bytes == 0
        {
            return Err(ExecError::MissingStaticInfo);
        }

        let mut actual_flags = req_flags & TEACHER_FLAGS_ALL;
        if !self.mtp_enabled {
            actual_flags &= !TEACHER_FLAG_MTP;
        }
        if self.gdp_snap_va == 0 {
            actual_flags &= !TEACHER_FLAG_GDP_S;
        }
        if self.teacher_df_taps_va() == 0 {
            actual_flags &= !TEACHER_FLAG_DF_TAPS;
        }

        let need_gdp = (actual_flags & TEACHER_FLAG_GDP_S) != 0;
        let mut prev_a: Option<u32> = None;
        let mut gdp_mask: u64 = 0;
        for &a in anchors {
            if a == 0 || (a as usize) + TEACHER_NUM_SLOTS >= l {
                return Err(ExecError::MissingStaticInfo);
            }
            if let Some(pa) = prev_a
                && a <= pa
            {
                return Err(ExecError::MissingStaticInfo);
            }
            if need_gdp {
                if a < 16 || (a % 16) != 0 {
                    return Err(ExecError::MissingStaticInfo);
                }
                let chunk_idx = (a / 16) - 1;
                if chunk_idx >= 63 {
                    return Err(ExecError::MissingStaticInfo);
                }
                gdp_mask |= 1u64 << chunk_idx;
            }
            prev_a = Some(a);
        }

        let top64_ids_total = if (actual_flags & TEACHER_FLAG_TOP64) != 0 {
            m * TEACHER_TOP64_IDS_ANCHOR_BYTES
        } else {
            0
        };
        let top64_log_total = if (actual_flags & TEACHER_FLAG_TOP64) != 0 {
            m * TEACHER_TOP64_LOGITS_ANCHOR_BYTES
        } else {
            0
        };
        let t1_total = if (actual_flags & TEACHER_FLAG_MTP) != 0 {
            m * 4
        } else {
            0
        };
        let hmtp_total = if (actual_flags & TEACHER_FLAG_MTP) != 0 {
            m * HIDDEN_SIZE * 2
        } else {
            0
        };
        let inline_bytes = top64_ids_total + top64_log_total + t1_total + hmtp_total;
        if out_inline.len() < inline_bytes {
            return Err(ExecError::MissingStaticInfo);
        }

        self.teacher_dump_seq_len = 0;
        self.teacher_dump_anchors = 0;
        self.teacher_dump_flags = 0;

        // Clean transient slot 0 reset (never touches prefix cache slots!)
        self.reset_active_slot(bar0, bar1, 0, SamplingParams::default(), 1, 0)?;

        // 1. Single full-sequence target prefill pass (`B = seq_len`) with optional chunk-16 GDP & 5-block DF_TAPS taps
        let df_taps_cnt: u32 = if (actual_flags & TEACHER_FLAG_DF_TAPS) != 0 && !self.df_enabled {
            seq_len
        } else {
            0
        };
        let gdp_mask_bytes = gdp_mask.to_le_bytes();
        let df_taps_cnt_bytes = df_taps_cnt.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_GDP_MASK,
                    &gdp_mask_bytes,
                ),
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_DF_TAPS,
                    &df_taps_cnt_bytes,
                ),
            ],
        )?;
        self.write_solo_scalars(bar0, bar1, 0, 0, seq_len)?;
        let pf_res = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.prefill_body], 4_000_000_000);
        // Unconditionally clear teacher scalars so normal serving ALWAYS sees 0!
        let zero_u64 = 0u64.to_le_bytes();
        let zero_u32 = 0u32.to_le_bytes();
        let _ = self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_GDP_MASK,
                    &zero_u64,
                ),
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_DF_TAPS,
                    &zero_u32,
                ),
            ],
        );
        let mut total_gpu_ns = pf_res?;
        self.active_slots[0].pos = seq_len;

        // 2. Exact full-262K INT8 top-64 logits for all 15 draft positions `A ..= A+14` (predicting A+1 ..= A+15)
        let ids_base = 0usize;
        let log_base = ids_base + top64_ids_total;
        if (actual_flags & TEACHER_FLAG_TOP64) != 0 {
            let s = self.scratch_va;
            let scnt_bytes = (TEACHER_NUM_SLOTS as u32).to_le_bytes();
            for (mi, &a) in anchors.iter().enumerate() {
                let batch_end = a + (TEACHER_NUM_SLOTS as u32);
                self.rt.upload_vram_dma_batch(
                    bar0,
                    bar1,
                    &[
                        (s + scratch::SCALAR_BATCH, &batch_end.to_le_bytes()),
                        (s + scratch::SCALAR_SAMPLE_CNT, &scnt_bytes),
                    ],
                )?;
                total_gpu_ns = total_gpu_ns.saturating_add(self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.lm_head_teacher_top64],
                    2_000_000_000,
                )?);
                let id_off = ids_base + mi * TEACHER_TOP64_IDS_ANCHOR_BYTES;
                let lg_off = log_base + mi * TEACHER_TOP64_LOGITS_ANCHOR_BYTES;
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    s + scratch::TEACHER_TOP64_IDS,
                    &mut out_inline[id_off..id_off + TEACHER_TOP64_IDS_ANCHOR_BYTES],
                )?;
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    s + scratch::TEACHER_TOP64_LOGITS,
                    &mut out_inline[lg_off..lg_off + TEACHER_TOP64_LOGITS_ANCHOR_BYTES],
                )?;
                // Guard against non-finite Q2 screen sentinel (bit 31 on rank-0 id of any slot)
                for slot in 0..TEACHER_NUM_SLOTS {
                    let o = id_off + slot * 64 * 4;
                    let top0 = u32::from_le_bytes(out_inline[o..o + 4].try_into().unwrap());
                    if (top0 & 0x8000_0000) != 0 {
                        return Err(ExecError::MissingStaticInfo);
                    }
                }
            }
        }

        // 3. Frozen native 1-step Windowed-MTP at each anchor `A` (`mtp_pos = A - 1`) -> `t1_id` + `h_mtp` (`MTP_H_CUR`)
        let t1_base = log_base + top64_log_total;
        let hmtp_base = t1_base + t1_total;
        if (actual_flags & TEACHER_FLAG_MTP) != 0 {
            let s = self.scratch_va;
            // Populate causal Windowed-MTP KV ring [0 .. L-2] ONCE (~1 ms, L <= 1024 < 2048 -> 0 wrap!)
            self.write_mtp_scalars(bar0, bar1, 0, 0, seq_len - 1, 3)?;
            total_gpu_ns = total_gpu_ns.saturating_add(self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_sync_body],
                4_000_000_000,
            )?);
            let mut h_f32_raw = [0u8; HIDDEN_SIZE * 4];
            let eb_u64 = (HIDDEN_SIZE * 2) as u64;
            for (mi, &a) in anchors.iter().enumerate() {
                let h_src = s + scratch::H_RAW_BUF + ((a - 1) as u64) * MTP_H_BYTES;
                let e_src = s + scratch::EMBED_BF16 + (a as u64) * eb_u64;
                self.rt.copy_vram_dma_batch(
                    bar0,
                    bar1,
                    &[
                        (s + scratch::MTP_H_LAST, h_src, MTP_H_BYTES),
                        (s + scratch::MTP_EMBED_IN, e_src, eb_u64),
                    ],
                )?;
                self.write_mtp_scalars(bar0, bar1, 0, a - 1, 1, 1)?;
                total_gpu_ns = total_gpu_ns.saturating_add(self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.mtp_draft_body, self.lm_head_sample_mtp],
                    2_000_000_000,
                )?);
                let mut t1_raw = [0u8; 4];
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    s + scratch::SCALAR_OUT_TOK,
                    &mut t1_raw,
                )?;
                let t1 = u32::from_le_bytes(t1_raw) & 0x7FFF_FFFF;
                out_inline[t1_base + mi * 4..t1_base + mi * 4 + 4]
                    .copy_from_slice(&t1.to_le_bytes());
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    s + scratch::MTP_H_CUR,
                    &mut h_f32_raw,
                )?;
                let dst = &mut out_inline[hmtp_base + mi * HIDDEN_SIZE * 2
                    ..hmtp_base + (mi + 1) * HIDDEN_SIZE * 2];
                for i in 0..HIDDEN_SIZE {
                    let f = f32::from_le_bytes(h_f32_raw[i * 4..i * 4 + 4].try_into().unwrap());
                    let b = f32_to_bf16_rne(f);
                    dst[i * 2..i * 2 + 2].copy_from_slice(&b.to_le_bytes());
                }
            }
        }

        self.teacher_dump_seq_len = seq_len;
        self.teacher_dump_anchors = m as u32;
        self.teacher_dump_flags = actual_flags;

        let dsa_total_bytes = if (actual_flags & TEACHER_FLAG_DSA_KV) != 0 {
            (TEACHER_DSA_LAYERS.len() * l * DSA_KV_ROW_BYTES) as u32
        } else {
            0
        };
        let gdp_total_bytes = if (actual_flags & TEACHER_FLAG_GDP_S) != 0 {
            (m * TEACHER_GDP_ANCHOR_BYTES) as u32
        } else {
            0
        };
        let df_taps_f32_bytes = if (actual_flags & TEACHER_FLAG_DF_TAPS) != 0 {
            (l * TEACHER_DF_TAPS_ROW_F32_BYTES) as u32
        } else {
            0
        };
        Ok((
            actual_flags,
            inline_bytes as u32,
            total_gpu_ns,
            dsa_total_bytes,
            gdp_total_bytes,
            df_taps_f32_bytes,
        ))
    }

    /// Stream VRAM teacher sections (`DSA_KV` / `GDP_S` / `DF_TAPS`) back to SHM in bounded chunks,
    /// or clean up transient slot 0 (`TEACHER_SECTION_CLEANUP`).
    pub fn step_nc_teacher_read(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        section: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<u32, ExecError> {
        if !self.graph_ready {
            return Err(ExecError::MissingStaticInfo);
        }
        match section {
            TEACHER_SECTION_CLEANUP => {
                self.teacher_dump_seq_len = 0;
                self.teacher_dump_anchors = 0;
                self.teacher_dump_flags = 0;
                self.reset_active_slot(bar0, bar1, 0, SamplingParams::default(), 1, 0)?;
                Ok(0)
            }
            TEACHER_SECTION_DSA_KV => {
                if (self.teacher_dump_flags & TEACHER_FLAG_DSA_KV) == 0
                    || self.teacher_dump_seq_len == 0
                    || dst_buf.is_empty()
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                let layer_bytes =
                    (self.teacher_dump_seq_len as u64) * (DSA_KV_ROW_BYTES as u64);
                let total = layer_bytes * (TEACHER_DSA_LAYERS.len() as u64);
                let chunk_len = dst_buf.len() as u64;
                if byte_offset
                    .checked_add(chunk_len)
                    .is_none_or(|e| e > total)
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                let byte_end = byte_offset + chunk_len;
                for (li, &dsa_layer) in TEACHER_DSA_LAYERS.iter().enumerate() {
                    let cur_s = (li as u64) * layer_bytes;
                    let cur_e = cur_s + layer_bytes;
                    let ov_s = cur_s.max(byte_offset);
                    let ov_e = cur_e.min(byte_end);
                    if ov_s < ov_e {
                        let lo = (ov_s - byte_offset) as usize;
                        let hi = (ov_e - byte_offset) as usize;
                        let va = self.dsa_slots_va
                            + (dsa_layer as u64) * self.dsa_layer_stride
                            + (ov_s - cur_s);
                        self.rt.download_vram_dma(bar0, bar1, va, &mut dst_buf[lo..hi])?;
                    }
                }
                Ok(dst_buf.len() as u32)
            }
            TEACHER_SECTION_GDP_S => {
                if (self.teacher_dump_flags & TEACHER_FLAG_GDP_S) == 0
                    || self.teacher_dump_anchors == 0
                    || self.gdp_snap_va == 0
                    || dst_buf.is_empty()
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                let total =
                    (self.teacher_dump_anchors as u64) * (TEACHER_GDP_ANCHOR_BYTES as u64);
                let chunk_len = dst_buf.len() as u64;
                if byte_offset
                    .checked_add(chunk_len)
                    .is_none_or(|e| e > total)
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    self.gdp_snap_va + byte_offset,
                    dst_buf,
                )?;
                Ok(dst_buf.len() as u32)
            }
            TEACHER_SECTION_DF_TAPS => {
                let taps_va = self.teacher_df_taps_va();
                if (self.teacher_dump_flags & TEACHER_FLAG_DF_TAPS) == 0
                    || self.teacher_dump_seq_len == 0
                    || taps_va == 0
                    || dst_buf.is_empty()
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                let total = (self.teacher_dump_seq_len as u64)
                    * (TEACHER_DF_TAPS_ROW_F32_BYTES as u64);
                let chunk_len = dst_buf.len() as u64;
                if byte_offset
                    .checked_add(chunk_len)
                    .is_none_or(|e| e > total)
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    taps_va + byte_offset,
                    dst_buf,
                )?;
                Ok(dst_buf.len() as u32)
            }
            _ => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}
