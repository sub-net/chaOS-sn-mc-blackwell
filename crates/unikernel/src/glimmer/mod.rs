//! Bare-metal Ring-0 Meta Muse Glimmer 1.5 30B NVFP4 + DFlash-2 (`CHGL4NV4` v1) inference engine
//! on `BlackwellRuntime` (`sm_120a`).
//!
//! Features:
//! - 52-layer dense transformer: 39 SWA-2048 NeoX-RoPE (`theta=500,000`) + 13 Global NoPE layers.
//! - Native QAD NVFP4 weights (bit-exact raw ModelOpt E2M1 + FP8 E4M3FN block-16 scales):
//!   - Exact W4A16 on `B=1` decode, attention projections (`w_qkvg`, `w_o`), `embed_tokens`, `lm_head`,
//!     and all 5 DFlash-2 drafter layers.
//!   - Native Blackwell SM120a `OMMA.SF.16864.UE4M3` QAT W4A4 Tensor Cores on all 52 MLPs (`B > 1`)
//!     and L2-swizzled prefill (`BM=64, BN=128`).
//! - Single-RPC, single-GPU-submit fused DFlash-2 (`block_size=16`, 15 draft tokens/step) with
//!   dynamic 2-tap group-16 convolutions, bidirectional window GQA, full-vocab W4A16 top-16,
//!   bilinear `CandidateSelector`, on-GPU accept check, and chained DFlash-2 KV ring commit.

mod dflash2;
mod exec;
mod layers;
mod vit;

use core::mem::size_of;

use chaos::dma::DmaAllocator;
use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::{BlackwellRuntime, GraphSlice};
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::glimmer::{
    DF_BLOCK_SIZE, DF_CONV_GROUPS, DF_NUM_DRAFTS, DF_RING_SLOT_BYTES, DF_SWA_WINDOW, GATE_UP_DIM,
    GL_MAX_ACTIVE_SLOTS, GL_MAX_BATCH, GL_Q2_DATA_BYTES, GL_Q2_SCALE_BYTES, GL_Q2_TILES,
    GLOBAL_KV_ROW_BYTES, GlKernelId, GlimmerHeader, HIDDEN_SIZE,
    INTERMEDIATE_SIZE, KERNEL_VERSION, KV_HEADS, KV_ROW_BYTES, KernelMeta, LM_HEAD_GRID,
    NUM_GLOBAL_LAYERS, NUM_KERNELS, PEN_SLOT_STRIDE, PGlBf16ToF32Norm, PGlDfConv2Apply,
    PGlDfConv2ProjPre, PGlGqaReduceGate, PGlGqaVerSplitk, PGlNvfp4Gemm, PGlPenUpdate,
    PGlPostNormAddPreNorm, PGlQkNormRopeCache, PGlQuantNvfp4ToQ2, PGlSwigluQuantNvfp4,
    POST_NORM_EPS, Q_DIM, Q_HEADS, QK_ATTN_SCALE, QKVG_DIM, RMS_NORM_EPS,
    SWA_SLOT_KV_BYTES, SWA_WINDOW, VOCAB_SIZE, gl_vis, parse_kernel_bundle, scratch,
};
use inference::ipc::{MAX_BATCH_SLOTS, SamplingParams};

const DEFAULT_GL_MAX_SEQ_32G: u32 = 131_072;
const DEFAULT_GL_MAX_SEQ_96G: u32 = 262_144;
const MAX_GL_MAX_SEQ: u32 = 1_048_576;
const MAX_GL_PREFIX_SLOTS: usize = 16;
const GL_MB_DF16_MAX_LANES: usize = 4;
const GQA_SPLITS_DECODE: u32 = 16;

/// `ln(500_000.0) / 128.0` for NeoX RoPE inv_freq (`exp(-2 * half * rope_inv_step)`).
const ROPE_INV_STEP_500K: f32 = 0.102_519_28;

#[inline]
const fn sm_aligned_matvec_grid(n_out: u32) -> u32 {
    // RTX 5090 has 170 SMs (`LM_HEAD_GRID = 680 = 4 * 170`).
    let raw = n_out.div_ceil(8);
    if raw <= 170 {
        raw
    } else if raw <= 220 {
        170
    } else if raw <= 510 {
        340
    } else if raw <= 600 {
        510
    } else {
        LM_HEAD_GRID
    }
}

#[repr(C, align(8))]
struct GlHeaderBuf([u8; GlimmerHeader::SIZE]);
static mut GL_HEADER_BUF: GlHeaderBuf = GlHeaderBuf([0u8; GlimmerHeader::SIZE]);

#[inline]
fn param_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { core::slice::from_raw_parts((v as *const T) as *const u8, size_of::<T>()) }
}

#[derive(Clone, Copy, Default)]
struct GlPrefixSlot {
    swa_va: u64,
    global_va: u64,
    df_ring_va: u64,
    saved_pos: u32,
    valid: bool,
    has_df_ring: bool,
}

#[derive(Clone, Copy)]
struct GlActiveSlot {
    pos: u32,
    inv_temp: f32,
    rng_seed: u64,
    df_synced: bool,
    sampling: SamplingParams,
}

impl Default for GlActiveSlot {
    fn default() -> Self {
        Self {
            pos: 0,
            inv_temp: 0.0,
            rng_seed: 1,
            df_synced: false,
            sampling: SamplingParams::default(),
        }
    }
}

impl GlActiveSlot {
    #[inline]
    fn encode_samp_cfg(&self, pen_counts_va: u64, sid: usize) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0..4].copy_from_slice(&self.sampling.top_p.to_le_bytes());
        b[4..8].copy_from_slice(&self.sampling.min_p.to_le_bytes());
        b[8..12].copy_from_slice(&self.sampling.top_k.to_le_bytes());
        b[12..16].copy_from_slice(&self.sampling.presence_penalty.to_le_bytes());
        b[16..20].copy_from_slice(&self.sampling.frequency_penalty.to_le_bytes());
        let pen_va = if pen_counts_va != 0 && self.sampling.has_penalty() {
            pen_counts_va + (sid as u64) * (PEN_SLOT_STRIDE as u64)
        } else {
            0u64
        };
        b[24..32].copy_from_slice(&pen_va.to_le_bytes());
        b
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BodyKind {
    Decode1,
    Verify16,
    Verify16Tree,
    Verify32,
    MbVerify16B32,
    MbVerify16,
    Prefill,
    MultiBatch,
}

pub struct GlimmerEngine {
    pub rt: BlackwellRuntime,
    kernels_meta: [KernelMeta; NUM_KERNELS],
    kernel_vas: [u64; NUM_KERNELS],
    header: Option<&'static GlimmerHeader>,
    max_seq_len: u32,
    weights_va: u64,
    weights_bytes: u64,
    scratch_va: u64,
    // Active KV slots:
    //   swa_slots_va:    [num_active_slots][39 SWA layers][2048][1024 B]
    //   global_slots_va: [num_active_slots][13 Global layers][max_seq_len][1024 B]
    swa_slots_va: u64,
    global_slots_va: u64,
    global_layer_bytes: u64,
    global_slot_bytes: u64,
    // DFlash-2 FP8 E4M3FN context KV ring (slot 0): [5 layers][2048][2112 B] = ~20.6 MiB
    df_ring_va: u64,
    df_ring_layer_bytes: u64,
    df_enabled: bool,
    // Dedicated B=32 Bilinear Lattice Draft Tree scratch KV (1.40 MiB total, single 2 MiB alloc):
    //   swa_tree_kv_va: [39 SWA layers][32][1024 B] = 1,277,952 B
    //   glb_tree_kv_va: [13 Global layers][32][448 B] = 186,368 B
    swa_tree_kv_va: u64,
    glb_tree_kv_va: u64,
    // Basalt 2-bit LM-head proxy (400.8 MiB total: 320.6 MiB packed u2 + 80.2 MiB FP16 scales)
    lm_head_q2_va: u64,
    lm_head_q2_sc_va: u64,
    // Ring-0 Muse-Glimmer 50-layer ViT weights (~1.62 GiB, allocated only when want_vision == true;
    // reuses `scratch_va` above 0x0001_0000 for 0 B extra scratch VRAM!)
    vis_weights_va: u64,
    // Per-slot generated-token u8 frequency table (`num_active_slots * PEN_SLOT_STRIDE` ~0.8-1.5 MiB)
    pen_counts_va: u64,
    num_active_slots: usize,
    active_slots: [GlActiveSlot; GL_MAX_ACTIVE_SLOTS],
    prefix_slots: [GlPrefixSlot; MAX_GL_PREFIX_SLOTS],
    num_prefix_slots: usize,
    // Precompiled QMD graphs
    g_decode1: GraphSlice,
    g_decode1_nosample: GraphSlice,
    g_verify16: GraphSlice,
    g_prefill_nosample: GraphSlice,
    g_prefill_sample: GraphSlice,
    g_mb_decode: GraphSlice,
    g_df_commit_b16: GraphSlice,
    g_df_commit_pf: GraphSlice,
    g_df16_spec: GraphSlice,
    g_df16_spec_tree16: GraphSlice,
    g_df16_spec_lin16: GraphSlice,
    g_df16_draft_only: GraphSlice,
    g_mb_verify16_b32: GraphSlice,
    g_mb_verify16: GraphSlice,
    g_df16_tail_commit: GraphSlice,
    g_mb_lane_copy: [GraphSlice; 3],
    g_mb_lm_all: GraphSlice,
    g_mb_df_commit: [GraphSlice; GL_MB_DF16_MAX_LANES],
    g_mb_df_commit_all: GraphSlice,
    g_mb_df_body_b32: GraphSlice,
    g_mb_df_body_b64: GraphSlice,
    g_mb_df_q2_all: GraphSlice,
    g_mb_df_sel: [GraphSlice; GL_MB_DF16_MAX_LANES],
    g_vis_encode: GraphSlice,
    g_pen_update: GraphSlice,
    // PDL recording state
    pdl_active: bool,
    pdl_prev_slot: Option<usize>,
    pdl_next_latch: u32,
    recorded_qmds: usize,
}

impl GlimmerEngine {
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
        if self.vis_weights_va != 0 {
            gl_vis::OUT_HIDDEN
        } else {
            0
        }
    }

    #[inline]
    fn swa_layer_va(&self, slot: usize, swa_idx: u32) -> u64 {
        self.swa_slots_va
            + (slot as u64) * SWA_SLOT_KV_BYTES
            + (swa_idx as u64) * ((SWA_WINDOW * KV_ROW_BYTES) as u64)
    }

    #[inline]
    fn global_layer_va(&self, slot: usize, global_idx: u32) -> u64 {
        self.global_slots_va
            + (slot as u64) * self.global_slot_bytes
            + (global_idx as u64) * self.global_layer_bytes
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
            "[gl]   loaded {} sm_120a v{} kernels ({} B) @ {:#018x}, scratch @ {:#018x}",
            NUM_KERNELS,
            KERNEL_VERSION,
            kernel_bundle_bytes.len(),
            code_va,
            scratch_va
        );

        let eng = Self {
            rt,
            kernels_meta: bundle.entries,
            kernel_vas,
            header: None,
            max_seq_len: DEFAULT_GL_MAX_SEQ_32G,
            weights_va: 0,
            weights_bytes: 0,
            scratch_va,
            swa_slots_va: 0,
            global_slots_va: 0,
            global_layer_bytes: 0,
            global_slot_bytes: 0,
            df_ring_va: 0,
            df_ring_layer_bytes: (DF_SWA_WINDOW * inference::glimmer::DF_KV_ROW_BYTES) as u64,
            df_enabled: false,
            swa_tree_kv_va: 0,
            glb_tree_kv_va: 0,
            lm_head_q2_va: 0,
            lm_head_q2_sc_va: 0,
            vis_weights_va: 0,
            pen_counts_va: 0,
            num_active_slots: 1,
            active_slots: [GlActiveSlot::default(); GL_MAX_ACTIVE_SLOTS],
            prefix_slots: [GlPrefixSlot::default(); MAX_GL_PREFIX_SLOTS],
            num_prefix_slots: 0,
            g_decode1: GraphSlice::default(),
            g_decode1_nosample: GraphSlice::default(),
            g_verify16: GraphSlice::default(),
            g_prefill_nosample: GraphSlice::default(),
            g_prefill_sample: GraphSlice::default(),
            g_mb_decode: GraphSlice::default(),
            g_df_commit_b16: GraphSlice::default(),
            g_df_commit_pf: GraphSlice::default(),
            g_df16_spec: GraphSlice::default(),
            g_df16_spec_tree16: GraphSlice::default(),
            g_df16_spec_lin16: GraphSlice::default(),
            g_df16_draft_only: GraphSlice::default(),
            g_mb_verify16_b32: GraphSlice::default(),
            g_mb_verify16: GraphSlice::default(),
            g_df16_tail_commit: GraphSlice::default(),
            g_mb_lane_copy: [GraphSlice::default(); 3],
            g_mb_lm_all: GraphSlice::default(),
            g_mb_df_commit: [GraphSlice::default(); GL_MB_DF16_MAX_LANES],
            g_mb_df_commit_all: GraphSlice::default(),
            g_mb_df_body_b32: GraphSlice::default(),
            g_mb_df_body_b64: GraphSlice::default(),
            g_mb_df_q2_all: GraphSlice::default(),
            g_mb_df_sel: [GraphSlice::default(); GL_MB_DF16_MAX_LANES],
            g_vis_encode: GraphSlice::default(),
            g_pen_update: GraphSlice::default(),
            pdl_active: false,
            pdl_prev_slot: None,
            pdl_next_latch: 1,
            recorded_qmds: 0,
        };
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
        id: GlKernelId,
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
        if hdr_bytes.len() < GlimmerHeader::SIZE {
            return Err(ExecError::MissingStaticInfo);
        }
        let hdr: &'static GlimmerHeader = unsafe {
            let ptr = (&raw mut GL_HEADER_BUF) as *mut u8;
            core::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), ptr, GlimmerHeader::SIZE);
            let slice = core::slice::from_raw_parts(ptr as *const u8, GlimmerHeader::SIZE);
            GlimmerHeader::from_bytes(slice).ok_or(ExecError::MissingStaticInfo)?
        };
        self.header = Some(hdr);
        self.weights_bytes = hdr.vram_total_bytes;
        self.df_enabled = hdr.has_dflash2();
        self.recorded_qmds = 0;

        let free_before = self.rt.free_vram_bytes();
        let default_max_seq = if free_before >= 48 * (1u64 << 30) {
            DEFAULT_GL_MAX_SEQ_96G
        } else {
            DEFAULT_GL_MAX_SEQ_32G
        };
        let req_seq = if requested_max_seq == 0 {
            default_max_seq
        } else {
            requested_max_seq.clamp(4096, MAX_GL_MAX_SEQ)
        };
        let max_seq = (req_seq + 255) & !255;
        self.max_seq_len = max_seq;

        let (_w_pa, weights_va) =
            self.rt.alloc_vram_mapped_deferred(bar0, hdr.vram_total_bytes, 2 * 1024 * 1024)?;
        self.weights_va = weights_va;

        // MpFA QK4V8 + BitDecoding-FP4 WHT-16 Global-NoPE KV: 448 B/row (2.29x smaller than BF16).
        self.global_layer_bytes = (max_seq as u64) * (GLOBAL_KV_ROW_BYTES as u64);
        self.global_slot_bytes = (NUM_GLOBAL_LAYERS as u64) * self.global_layer_bytes;
        let per_slot_kv_bytes = SWA_SLOT_KV_BYTES + self.global_slot_bytes;

        // Allocate DFlash-2 FP8 rings for all active slots (up to 4 on 32G = 82.5 MiB, 8 on 96G = 165 MiB)
        let target_active = if free_before >= 48 * (1u64 << 30) { 8usize } else { 4usize };
        if self.df_enabled {
            let (_df_pa, df_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                (target_active as u64) * DF_RING_SLOT_BYTES,
                2 * 1024 * 1024,
            )?;
            self.df_ring_va = df_va;

            let swa_tree_bytes = (inference::glimmer::NUM_SWA_LAYERS * 32 * KV_ROW_BYTES) as u64;
            let glb_tree_bytes = (NUM_GLOBAL_LAYERS * 32 * GLOBAL_KV_ROW_BYTES) as u64;
            let (_tkv_pa, tkv_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                swa_tree_bytes + glb_tree_bytes,
                2 * 1024 * 1024,
            )?;
            self.swa_tree_kv_va = tkv_va;
            self.glb_tree_kv_va = tkv_va + swa_tree_bytes;
        }

        // Allocate optional Ring-0 Muse-Glimmer 50-layer ViT weights (~1.62 GiB)
        if want_vision {
            let (_vw_pa, vw_va) = self.rt.alloc_vram_mapped_deferred(
                bar0,
                gl_vis::WEIGHTS_TOTAL_BYTES,
                2 * 1024 * 1024,
            )?;
            self.vis_weights_va = vw_va;
        } else {
            self.vis_weights_va = 0;
        }

        // Reserve Basalt 2-bit LM-head proxy (~400.8 MiB) ahead of prefix slots so decode speed
        // never regresses when vision is enabled.
        let q2_need = GL_Q2_DATA_BYTES + GL_Q2_SCALE_BYTES;
        if self.rt.free_vram_bytes() >= q2_need + per_slot_kv_bytes + 512 * 1024 * 1024 {
            let (_q2d_pa, q2d_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, GL_Q2_DATA_BYTES, 2 * 1024 * 1024)?;
            let (_q2s_pa, q2s_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, GL_Q2_SCALE_BYTES, 2 * 1024 * 1024)?;
            self.lm_head_q2_va = q2d_va;
            self.lm_head_q2_sc_va = q2s_va;
        } else {
            self.lm_head_q2_va = 0;
            self.lm_head_q2_sc_va = 0;
        }

        // Budget remaining VRAM for active continuous-batch slots + prefix cache slots
        let free_now = self.rt.free_vram_bytes();
        let reserve = 384 * 1024 * 1024u64;
        let usable = free_now.saturating_sub(reserve);

        let max_active_fit = (usable / per_slot_kv_bytes).max(1) as usize;
        let num_active = target_active.min(max_active_fit).min(GL_MAX_ACTIVE_SLOTS);
        self.num_active_slots = num_active;

        let swa_total = (num_active as u64) * SWA_SLOT_KV_BYTES;
        let global_total = (num_active as u64) * self.global_slot_bytes;
        let (_swa_pa, swa_va) =
            self.rt.alloc_vram_mapped_deferred(bar0, swa_total, 2 * 1024 * 1024)?;
        let (_glb_pa, glb_va) =
            self.rt.alloc_vram_mapped_deferred(bar0, global_total, 2 * 1024 * 1024)?;
        self.swa_slots_va = swa_va;
        self.global_slots_va = glb_va;

        // Allocate prefix cache slots from remaining VRAM
        let per_prefix_bytes = per_slot_kv_bytes + if self.df_enabled { DF_RING_SLOT_BYTES } else { 0 };
        let rem_for_prefix = self.rt.free_vram_bytes().saturating_sub(reserve);
        let n_prefix = ((rem_for_prefix / per_prefix_bytes) as usize).min(MAX_GL_PREFIX_SLOTS);
        self.num_prefix_slots = n_prefix;
        for slot in self.prefix_slots.iter_mut().take(n_prefix) {
            let (_p1, swa_p) =
                self.rt.alloc_vram_mapped_deferred(bar0, SWA_SLOT_KV_BYTES, 2 * 1024 * 1024)?;
            let (_p2, glb_p) =
                self.rt.alloc_vram_mapped_deferred(bar0, self.global_slot_bytes, 2 * 1024 * 1024)?;
            let df_p = if self.df_enabled {
                let (_p3, dv) =
                    self.rt.alloc_vram_mapped_deferred(bar0, DF_RING_SLOT_BYTES, 2 * 1024 * 1024)?;
                dv
            } else {
                0
            };
            *slot = GlPrefixSlot {
                swa_va: swa_p,
                global_va: glb_p,
                df_ring_va: df_p,
                saved_pos: 0,
                valid: false,
                has_df_ring: false,
            };
        }

        if self.vis_weights_va != 0 {
            kprintln!(
                "[gl]   Muse-Glimmer 50L ViT mapped: weights={} MiB (0 MiB extra scratch, {} MiB free)",
                gl_vis::WEIGHTS_TOTAL_BYTES / (1024 * 1024),
                self.rt.free_vram_bytes() / (1024 * 1024),
            );
        }

        // Allocate compact per-slot u8[VOCAB_SIZE] penalty count buffers (~0.8-1.5 MiB)
        // from the remaining headroom without reducing active or prefix slot counts.
        let pen_bytes = ((num_active as u64) * (PEN_SLOT_STRIDE as u64) + 0xFFFF) & !0xFFFF;
        if self.rt.free_vram_bytes() >= pen_bytes + 4 * 1024 * 1024 {
            let (_pen_pa, pen_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, pen_bytes, 64 * 1024)?;
            self.pen_counts_va = pen_va;
        } else {
            self.pen_counts_va = 0;
        }

        self.rt.flush_mmu(bar0)?;
        if self.pen_counts_va != 0 {
            self.rt
                .memset_vram_dma(bar0, bar1, self.pen_counts_va, pen_bytes, 0)?;
        }
        // Zero suffix extension length at boot (pure DFlash-2 unless host supplies suffix > 15)
        self.rt
            .memset_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_DF_SUFFIX, 128, 0)?;
        // Initialize constant batch scalars (16, 15, and 32) in scratch
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_BATCH_16,
            &(DF_BLOCK_SIZE as u32).to_le_bytes(),
        )?;
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_BATCH_15,
            &(DF_NUM_DRAFTS as u32).to_le_bytes(),
        )?;
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_BATCH_32,
            &32u32.to_le_bytes(),
        )?;

        kprintln!(
            "[gl]   init_model OK: weights={} MiB, max_seq={}, active_slots={}, prefix_slots={}, dflash2={}, lm_head_q2={}, vram_free={} MiB",
            hdr.vram_total_bytes >> 20,
            self.max_seq_len,
            self.num_active_slots,
            self.num_prefix_slots,
            self.df_enabled,
            self.lm_head_q2_va != 0,
            self.rt.free_vram_bytes() >> 20
        );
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
        let _ = self.rt.submit_upload_vram_dma_async(
            bar0,
            bar1,
            slot,
            self.weights_va + vram_off,
            bytes,
        )?;
        Ok(())
    }

    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        self.rt.flush_ce()?;
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let b_ptr = sb + scratch::SCALAR_BATCH;
        let pos_ptr = sb + scratch::SCALAR_POS;
        self.recorded_qmds = 0;

        // 0. One-shot boot pack of Basalt 2-bit LM-head proxy (400.8 MiB) directly from VRAM NVFP4 weights
        if self.lm_head_q2_va != 0 {
            let s_q = self.rt.begin_chained_graph_slice();
            self.push_k(
                GlKernelId::QuantNvfp4ToQ2,
                [GL_Q2_TILES as u32, 1, 1],
                [256, 1, 1],
                &PGlQuantNvfp4ToQ2 {
                    wq_out: self.lm_head_q2_va,
                    sc_out: self.lm_head_q2_sc_va,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    w_s2: hdr.lm_head_s2,
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    _pad: 0,
                },
                true,
            )?;
            let q_slice = self.rt.end_chained_graph_slice(s_q)?;
            self.rt.sync_graphs_to_vram(bar0, bar1)?;
            let q_ns = self
                .rt
                .submit_slices_and_wait(bar0, bar1, &[q_slice], 4_000_000_000)?;
            kprintln!(
                "[gl]   boot-quant Basalt Q2 lm_head proxy ({} MiB) in {}us",
                (GL_Q2_DATA_BYTES + GL_Q2_SCALE_BYTES) >> 20,
                q_ns / 1000
            );
        }

        // 0b. Zero-permanent-QMD boot stage micro-profiler (B=16 verify + DFlash-2 breakdown!)
        {
            self.rt.begin_compute_batch();
            let l0 = &hdr.layers[0];
            let b16 = sb + scratch::SCALAR_DF_BATCH_16;
            let kv0 = self.swa_layer_va(0, 0);
            let s_kv = SWA_SLOT_KV_BYTES;

            let p_qkv_n64 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN32, [(QKVG_DIM as u32).div_ceil(32), 1, 1], [128, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::QKVG_OUT, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_qkvg_data, w_scales: wb + l0.w_qkvg_scale, batch_ptr: b16,
                        n_out: QKVG_DIM as u32, k_in: HIDDEN_SIZE as u32, w_s2: l0.w_qkvg_s2, out_stride: QKVG_DIM as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_attn = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::QkNormRopeCache, [34, 16, 1], [128, 1, 1],
                    &PGlQkNormRopeCache { q_rot_out: sb + scratch::Q_ROT, kv_cache_layer: kv0, qkvg_in: sb + scratch::QKVG_OUT,
                        pos_ptr, batch_ptr: b16, active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT, slot_kv_stride: s_kv,
                        tree_depth_ptr: 0, is_swa: 1, swa_window: SWA_WINDOW as u32, rope_inv_step: ROPE_INV_STEP_500K, eps: RMS_NORM_EPS }, true)?;
                self.push_k(GlKernelId::GqaVerSplitk, [KV_HEADS as u32, 2, 16], [256, 1, 1],
                    &PGlGqaVerSplitk { partial_out: sb + scratch::SPLITK_PARTIAL, q_rot: sb + scratch::Q_ROT, kv_cache_layer: kv0,
                        pos_ptr, batch_ptr: b16, active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT, slot_kv_stride: s_kv,
                        tree_kv_layer: 0, tree_anc_ptr: 0, num_splits: 16, is_swa: 1, swa_window: SWA_WINDOW as u32, attn_scale: QK_ATTN_SCALE }, true)?;
                self.push_k(GlKernelId::GqaReduceGate, [Q_HEADS as u32, 16, 1], [128, 1, 1],
                    &PGlGqaReduceGate { attn_out: sb + scratch::ATTN_OUT, partial_in: sb + scratch::SPLITK_PARTIAL,
                        qkvg_in: sb + scratch::QKVG_OUT, batch_ptr: b16, out_data: sb + scratch::ACT_NVFP4_DATA,
                        out_scales: sb + scratch::ACT_NVFP4_SC, out_s2: sb + scratch::ACT_NVFP4_S2, num_splits: 16, _pad: 0 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_swiglu = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::SwigluQuantNvfp4, [16, 13, 1], [256, 1, 1],
                    &PGlSwigluQuantNvfp4 { out_f32: sb + scratch::FFN_ACT, out_data: sb + scratch::ACT_NVFP4_DATA,
                        out_scales: sb + scratch::ACT_NVFP4_SC, out_s2: sb + scratch::ACT_NVFP4_S2,
                        gate_up_f32: sb + scratch::GATE_UP_OUT, batch_ptr: b16, inter_size: INTERMEDIATE_SIZE as u32, write_nvfp4: 1 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_postn = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::PostNormAddPreNorm, [16, 1, 1], [1024, 1, 1],
                    &PGlPostNormAddPreNorm { res_inout: sb + scratch::RES, h_out: sb + scratch::NORM_OUT,
                        delta_in: sb + scratch::DELTA, w_post: wb + l0.post_attn_norm, w_pre: wb + l0.pre_ffn_norm,
                        batch_ptr: b16, out_data: sb + scratch::ACT_NVFP4_DATA, out_scales: sb + scratch::ACT_NVFP4_SC,
                        out_s2: sb + scratch::ACT_NVFP4_S2, hidden_size: HIDDEN_SIZE as u32, eps_post: POST_NORM_EPS,
                        eps_pre: RMS_NORM_EPS, write_h_out: 2, split_k_cnt: 1, split_k_stride: 0, _pad: 0 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_o_sk1 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN16, [(HIDDEN_SIZE as u32).div_ceil(16), 1, 1], [128, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::DELTA, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_o_data, w_scales: wb + l0.w_o_scale, batch_ptr: b16,
                        n_out: HIDDEN_SIZE as u32, k_in: Q_DIM as u32, w_s2: l0.w_o_s2, out_stride: HIDDEN_SIZE as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_gu64 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN64, [(GATE_UP_DIM as u32).div_ceil(64), 1, 1], [256, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::GATE_UP_OUT, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_gu_data, w_scales: wb + l0.w_gu_scale, batch_ptr: b16,
                        n_out: GATE_UP_DIM as u32, k_in: HIDDEN_SIZE as u32, w_s2: l0.w_gu_s2, out_stride: GATE_UP_DIM as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_dn_sk1 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN16, [(HIDDEN_SIZE as u32).div_ceil(16), 1, 1], [128, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::DELTA, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_down_data, w_scales: wb + l0.w_down_scale, batch_ptr: b16,
                        n_out: HIDDEN_SIZE as u32, k_in: INTERMEDIATE_SIZE as u32, w_s2: l0.w_down_s2, out_stride: HIDDEN_SIZE as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_lm = {
                let s = self.begin_pdl_slice();
                self.record_lm_head_sample(hdr, b16, 16, false)?;
                self.end_pdl_slice(s)?
            };
            let p_dfc = if self.df_enabled {
                let s = self.begin_pdl_slice();
                let d0 = &hdr.dflash2.layers[0];
                self.push_k(GlKernelId::DfConv2ProjPre, [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 4, 1], [256, 1, 1],
                    &PGlDfConv2ProjPre { coeff_part: sb + scratch::DF_CONV_PART, x_in: sb + scratch::DF_XN,
                        proj_bf16: wb + d0.attn_conv_proj, hidden_size: HIDDEN_SIZE as u32, block_size: DF_BLOCK_SIZE as u32 }, true)?;
                self.push_k(GlKernelId::DfConv2Apply, [16, 1, 1], [512, 1, 1],
                    &PGlDfConv2Apply { conv_out: sb + scratch::DF_CONV_OUT, coeff_out: sb + scratch::DF_CONV_COEFF,
                        coeff_part: sb + scratch::DF_CONV_PART, x_in: sb + scratch::DF_XN, base_bf16: wb + d0.attn_conv_base,
                        out_data: sb + scratch::ACT_NVFP4_DATA, out_scales: sb + scratch::ACT_NVFP4_SC, out_s2: sb + scratch::ACT_NVFP4_S2,
                        hidden_size: HIDDEN_SIZE as u32, block_size: DF_BLOCK_SIZE as u32, split_k_cnt: 4, write_nvfp4: 1 }, true)?;
                self.end_pdl_slice(s)?
            } else {
                GraphSlice::default()
            };
            let p_dfc2 = if self.df_enabled {
                let s = self.begin_pdl_slice();
                let d0 = &hdr.dflash2.layers[0];
                self.push_k(GlKernelId::DfConv2ProjPre, [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1], [256, 1, 1],
                    &PGlDfConv2ProjPre { coeff_part: sb + scratch::DF_CONV_PART, x_in: sb + scratch::DF_XN,
                        proj_bf16: wb + d0.attn_conv_proj, hidden_size: HIDDEN_SIZE as u32, block_size: DF_BLOCK_SIZE as u32 }, true)?;
                self.push_k(GlKernelId::DfConv2Apply, [16, 1, 1], [512, 1, 1],
                    &PGlDfConv2Apply { conv_out: sb + scratch::DF_CONV_OUT, coeff_out: sb + scratch::DF_CONV_COEFF,
                        coeff_part: sb + scratch::DF_CONV_PART, x_in: sb + scratch::DF_XN, base_bf16: wb + d0.attn_conv_base,
                        out_data: sb + scratch::ACT_NVFP4_DATA, out_scales: sb + scratch::ACT_NVFP4_SC, out_s2: sb + scratch::ACT_NVFP4_S2,
                        hidden_size: HIDDEN_SIZE as u32, block_size: DF_BLOCK_SIZE as u32, split_k_cnt: 2, write_nvfp4: 1 }, true)?;
                self.end_pdl_slice(s)?
            } else {
                GraphSlice::default()
            };

            let b32 = sb + scratch::SCALAR_DF_BATCH_32;
            let p_qkv32 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN32, [(QKVG_DIM as u32).div_ceil(32), 1, 1], [128, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::QKVG_OUT, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_qkvg_data, w_scales: wb + l0.w_qkvg_scale, batch_ptr: b32,
                        n_out: QKVG_DIM as u32, k_in: HIDDEN_SIZE as u32, w_s2: l0.w_qkvg_s2, out_stride: QKVG_DIM as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_o32 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN64, [(HIDDEN_SIZE as u32).div_ceil(64), 2, 1], [256, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::DELTA, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_o_data, w_scales: wb + l0.w_o_scale, batch_ptr: b32,
                        n_out: HIDDEN_SIZE as u32, k_in: Q_DIM as u32, w_s2: l0.w_o_s2, out_stride: HIDDEN_SIZE as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_gu32 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN64, [(GATE_UP_DIM as u32).div_ceil(64), 1, 1], [256, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::GATE_UP_OUT, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_gu_data, w_scales: wb + l0.w_gu_scale, batch_ptr: b32,
                        n_out: GATE_UP_DIM as u32, k_in: HIDDEN_SIZE as u32, w_s2: l0.w_gu_s2, out_stride: GATE_UP_DIM as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_dn32 = {
                let s = self.begin_pdl_slice();
                self.push_k(GlKernelId::Nvfp4GemmN64, [(HIDDEN_SIZE as u32).div_ceil(64), 3, 1], [256, 1, 1],
                    &PGlNvfp4Gemm { out_f32: sb + scratch::DELTA, x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC, x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + l0.w_down_data, w_scales: wb + l0.w_down_scale, batch_ptr: b32,
                        n_out: HIDDEN_SIZE as u32, k_in: INTERMEDIATE_SIZE as u32, w_s2: l0.w_down_s2, out_stride: HIDDEN_SIZE as u32 }, true)?;
                self.end_pdl_slice(s)?
            };
            let p_lm32 = if self.lm_head_q2_va != 0 {
                let s = self.begin_pdl_slice();
                self.record_lm_head_sample_tree32(hdr)?;
                self.end_pdl_slice(s)?
            } else {
                GraphSlice::default()
            };

            self.rt.sync_graphs_to_vram(bar0, bar1)?;
            self.upload_single_scalars(bar0, bar1, 0, 128, 16, 16)?;
            // Warmup + measure
            let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[p_qkv_n64], 1_000_000_000)?;
            let t_qkv_n64 = self.rt.submit_slices_and_wait(bar0, bar1, &[p_qkv_n64], 1_000_000_000)? / 1000;
            let t_attn    = self.rt.submit_slices_and_wait(bar0, bar1, &[p_attn], 1_000_000_000)? / 1000;
            let t_o_sk1   = self.rt.submit_slices_and_wait(bar0, bar1, &[p_o_sk1], 1_000_000_000)? / 1000;
            let t_postn   = self.rt.submit_slices_and_wait(bar0, bar1, &[p_postn], 1_000_000_000)? / 1000;
            let t_gu64    = self.rt.submit_slices_and_wait(bar0, bar1, &[p_gu64], 1_000_000_000)? / 1000;
            let t_swiglu  = self.rt.submit_slices_and_wait(bar0, bar1, &[p_swiglu], 1_000_000_000)? / 1000;
            let t_dn_sk1  = self.rt.submit_slices_and_wait(bar0, bar1, &[p_dn_sk1], 1_000_000_000)? / 1000;
            let t_lm      = self.rt.submit_slices_and_wait(bar0, bar1, &[p_lm], 1_000_000_000)? / 1000;
            let t_dfc     = if self.df_enabled {
                self.rt.submit_slices_and_wait(bar0, bar1, &[p_dfc], 1_000_000_000)? / 1000
            } else { 0 };
            let t_dfc2    = if self.df_enabled {
                self.rt.submit_slices_and_wait(bar0, bar1, &[p_dfc2], 1_000_000_000)? / 1000
            } else { 0 };
            let t_qkv32   = self.rt.submit_slices_and_wait(bar0, bar1, &[p_qkv32], 1_000_000_000)? / 1000;
            let t_o32     = self.rt.submit_slices_and_wait(bar0, bar1, &[p_o32], 1_000_000_000)? / 1000;
            let t_gu32    = self.rt.submit_slices_and_wait(bar0, bar1, &[p_gu32], 1_000_000_000)? / 1000;
            let t_dn32    = self.rt.submit_slices_and_wait(bar0, bar1, &[p_dn32], 1_000_000_000)? / 1000;
            let t_lm32    = if self.lm_head_q2_va != 0 {
                self.rt.submit_slices_and_wait(bar0, bar1, &[p_lm32], 1_000_000_000)? / 1000
            } else { 0 };
            self.upload_single_scalars(bar0, bar1, 0, 0, 1, 1)?;
            kprintln!(
                "[gl]   stage-profile B=16 (1L): qkv={}us attn_q={}us o={}us postn={}us | gu={}us swiglu13={}us dn16={}us | lm_q2={}us dfc4={}us dfc2={}us",
                t_qkv_n64, t_attn, t_o_sk1, t_postn, t_gu64, t_swiglu, t_dn_sk1, t_lm, t_dfc, t_dfc2
            );
            kprintln!(
                "[gl]   stage-profile B=32 (1L): qkv32={}us o32_sk2={}us gu32_n64={}us dn32_sk3={}us | lm_q2_32={}us",
                t_qkv32, t_o32, t_gu32, t_dn32, t_lm32
            );
            self.rt.begin_compute_batch();
            self.recorded_qmds = 0;
        }

        // 1. Solo B=1 decode (with sampling)
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [1, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Decode1, 1, b_ptr, pos_ptr, self.df_enabled)?;
            self.record_lm_head_sample(hdr, b_ptr, 1, false)?;
            self.g_decode1 = self.end_pdl_slice(start)?;
        }

        // 2. Solo B=1 no-sample (prefill single token)
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [1, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Decode1, 1, b_ptr, pos_ptr, self.df_enabled)?;
            self.g_decode1_nosample = self.end_pdl_slice(start)?;
        }

        // 3. Host-draft verify (B <= 16)
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [16, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Verify16, 16, b_ptr, pos_ptr, self.df_enabled)?;
            self.record_lm_head_sample(hdr, b_ptr, 16, false)?;
            self.g_verify16 = self.end_pdl_slice(start)?;
        }

        // 4. Prefill (B <= 512, no sample + sample)
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [GL_MAX_BATCH as u32, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(
                hdr,
                BodyKind::Prefill,
                GL_MAX_BATCH as u32,
                b_ptr,
                pos_ptr,
                self.df_enabled,
            )?;
            self.g_prefill_nosample = self.end_pdl_slice(start)?;
        }
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [GL_MAX_BATCH as u32, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(
                hdr,
                BodyKind::Prefill,
                GL_MAX_BATCH as u32,
                b_ptr,
                pos_ptr,
                self.df_enabled,
            )?;
            self.record_lm_head_sample(hdr, b_ptr, 1, false)?;
            self.g_prefill_sample = self.end_pdl_slice(start)?;
        }

        // 5. Continuous multi-batch decode (L <= 8)
        {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::Bf16ToF32Norm,
                [MAX_BATCH_SLOTS as u32, 1, 1],
                [256, 1, 1],
                &PGlBf16ToF32Norm {
                    out_f32: sb + scratch::RES,
                    in_bf16: sb + scratch::EMBED_BF16,
                    batch_ptr: b_ptr,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(
                hdr,
                BodyKind::MultiBatch,
                MAX_BATCH_SLOTS as u32,
                b_ptr,
                pos_ptr,
                false,
            )?;
            self.record_lm_head_sample(hdr, b_ptr, MAX_BATCH_SLOTS as u32, true)?;
            self.g_mb_decode = self.end_pdl_slice(start)?;
        }

        // 6. DFlash-2 standalone context commit graphs + fused B=16 spec graph
        if self.df_enabled {
            let s1 = self.begin_pdl_slice();
            self.record_df_commit_ops(
                hdr,
                sb + scratch::SCALAR_DF_COMMIT_B,
                sb + scratch::SCALAR_DF_COMMIT_POS,
                16,
                false,
            )?;
            self.g_df_commit_b16 = self.end_pdl_slice(s1)?;

            let s2 = self.begin_pdl_slice();
            self.record_df_commit_ops(
                hdr,
                sb + scratch::SCALAR_DF_COMMIT_B,
                sb + scratch::SCALAR_DF_COMMIT_POS,
                GL_MAX_BATCH as u32,
                true,
            )?;
            self.g_df_commit_pf = self.end_pdl_slice(s2)?;

            self.g_df16_spec = self.record_df16_spec_graph_mode(hdr, 0)?;
            self.g_df16_spec_tree16 = self.record_df16_spec_graph_mode(hdr, 1)?;
            self.g_df16_spec_lin16 = self.record_df16_spec_graph_mode(hdr, 2)?;
            self.g_df16_draft_only = self.record_df16_draft_graph(hdr)?;
            self.g_mb_verify16_b32 = self.record_mb_verify16_graph(hdr, true)?;
            self.g_mb_verify16 = self.record_mb_verify16_graph(hdr, false)?;
            self.g_df16_tail_commit = self.record_df16_tail_commit_graph(hdr)?;
            for li in 1..GL_MB_DF16_MAX_LANES {
                self.g_mb_lane_copy[li - 1] = self.record_mb_lane_copy_graph(li)?;
            }
            for li in 0..GL_MB_DF16_MAX_LANES {
                self.g_mb_df_commit[li] = self.record_mb_df_commit_graph(hdr, li)?;
            }
            if self.lm_head_q2_va != 0 {
                self.g_mb_lm_all = self.record_mb_lm_all_graph(hdr)?;
                self.g_mb_df_commit_all = self.record_mb_df_commit_all_graph(hdr)?;
                self.g_mb_df_body_b32 = self.record_mb_df_body_batched_graph(hdr, 2)?;
                self.g_mb_df_body_b64 = self.record_mb_df_body_batched_graph(hdr, GL_MB_DF16_MAX_LANES)?;
                self.g_mb_df_q2_all = self.record_mb_df_q2_all_graph(hdr)?;
                for li in 0..GL_MB_DF16_MAX_LANES {
                    self.g_mb_df_sel[li] = self.record_mb_df_sel_graph(hdr, li)?;
                }
            }
        }

        // 7. Optional Ring-0 Muse-Glimmer 50-layer ViT encode graph
        if self.vis_weights_va != 0 {
            self.g_vis_encode = self.record_vis_encode()?;
        }

        // 8. Per-slot generated-token u8 penalty table maintenance graph (invoked only when penalty != 0)
        if self.pen_counts_va != 0 {
            let start = self.begin_pdl_slice();
            self.push_k(
                GlKernelId::PenUpdate,
                [64, 1, 1],
                [256, 1, 1],
                &PGlPenUpdate {
                    pen_counts: self.pen_counts_va,
                    mode_ptr: sb + scratch::SCALAR_PEN_UPD_MODE,
                    slot_ptr: sb + scratch::SCALAR_PEN_UPD_SLOT,
                    cnt_ptr: sb + scratch::SCALAR_PEN_UPD_CNT,
                    toks_ptr: sb + scratch::SCALAR_PEN_UPD_TOKS,
                    vocab_size: VOCAB_SIZE as u32,
                    slot_stride: PEN_SLOT_STRIDE as u32,
                },
                true,
            )?;
            self.g_pen_update = self.end_pdl_slice(start)?;
        }

        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        kprintln!(
            "[gl]   finalize_graph OK: {} QMDs compiled (dflash2={}, vision={})",
            self.recorded_qmds,
            self.df_enabled,
            self.vis_weights_va != 0
        );
        Ok(self.recorded_qmds)
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}
