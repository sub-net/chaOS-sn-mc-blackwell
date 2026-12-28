//! Bare-metal Ring-0 Mistral 5 NemoChonk-Nano-95B (`CHNC4MX4` v2) inference engine
//! on `BlackwellRuntime` (`sm_120a`, native MXFP4 `OMMA.SF.16864` Tensor Core MoE,
//! native bit-exact MXFP8 `QMMA.SF.16832` Tensor Core linear layers, GDP rank-3
//! Householder linear attention, contiguous-IK batched sparse DSA + shared-KV Split-K MQA,
//! 3-stream wide residual, per-row INT8 LM head, 8-slot continuous batching).

mod exec;
mod finalize;
mod layers;
mod prefix_teacher;
mod spec_graphs;
mod vit;

use core::mem::size_of;

use chaos::dma::DmaAllocator;
use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::{BlackwellRuntime, GraphSlice};
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::nemochonk::{
    DENSE_INTER, DF_NUM_TAPS, DF_RING_SLOT_BYTES, DRIFTGUARD_MASK_BYTES, DSA_IK_ROW_BYTES,
    DSA_IK_SC_BYTES, DSA_KV_ROW_BYTES, DSA_QKV_DIM, EXPERT_INTER, EXPERT_LATENT, FFN_DENSE,
    FFN_MOE, GDP_PREFIX_TOTAL_BYTES, GDP_QKV_GATE_DIM, GDP_TOTAL_STATE_BYTES, HIDDEN_SIZE,
    KERNEL_VERSION, KernelMeta, LM_HEAD_GRID, MIXER_DSA, MIXER_GDP, MTP_WIN_SLOT_BYTES,
    NC_MAX_ACTIVE_SLOTS, NC_MAX_BATCH, NC_MAX_VERIFY_BATCH, NUM_BLOCKS, NUM_DSA_LAYERS,
    NUM_KERNELS, NcKernelId, NemoChonkDashHeader, NemoChonkDfHeader, NemoChonkHeader,
    PNcBf16Linear, PNcInitWide, PNcMxfp4Gemm, PNcMxfp4Matvec, PNcMxfp8Gemm, PNcMxfp8Matvec,
    PNcQuantMxfp4, PNcQuantMxfp8, PNcWideReadNorm, VOCAB_SIZE, nc_vis, parse_kernel_bundle,
    scratch,
};
use inference::ipc::SamplingParams;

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


    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}
