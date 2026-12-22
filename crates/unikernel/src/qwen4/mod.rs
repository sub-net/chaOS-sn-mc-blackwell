//! Bare-metal Ring-0 `Qwen4-35B-A3B-NVFP4` inference runner on `BlackwellRuntime`.
//!
//! Pre-records SKED hardware-chained (`DEPENDENT_QMD0`) GDDR7-resident [`GraphSlice`]
//! segments for both stock `T=1` (40 layers) and `Looped-Qwen4` `T=3` (72 effective
//! layers), plus `DFlash2` block speculative drafting and exact Gumbel-max verification.

mod dflash2;
mod exec;
mod layers;
mod prefill_large;
mod vit;

use core::mem::size_of;

use chaos::dma::{DmaAllocator, DmaBuf};
use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::{BlackwellRuntime, GraphSlice, MAX_BATCH_QMDS};
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::ipc::{MAX_BATCH_SLOTS, PREFILL_MAX_BATCH, SamplingParams};
use inference::qwen4::format::{DF2_NUM_LAYERS, LOOP_MAX_PASSES, ModelHeader};
use inference::qwen4::kernels::{
    DF2_DRAFT_VOCAB_N, KernelId, KernelMeta, MbBatchDesc, NUM_KERNELS, PBBf16Gemm, PBI8Gemm,
    PBInitResHc, PBNvfp4Gemm1W, PBNvfp4Swiglu1W, PBQuantI8, PBf16Matvec, PDfHiDraftXfer,
    PGdnSSnapFp8, PHcNorm, PI8Matvec, PInitResHc, PQ4PenUpdate, PQuantI8ToNvfp4, df, param_bytes,
    parse_kernel_bundle, scratch, vis,
};
use inference::qwen4::kv_pool::{
    KV_BLOCK_BYTES, KV_BLOCK_SHIFT, KV_BLOCK_TOKENS, KV_NVFP4_ROW_BYTES, KvBlockPool, KvPoolConfig,
    KvPoolLayout,
};

use self::dflash2::{DfConfig, DfDraftMode};
use self::layers::{BatchLayerKind, BodyKind};
use self::prefill_large::PfArena;

struct PfSubProbes {
    gdn_in_proj: GraphSlice,
    gdn_conv: GraphSlice,
    gdn_prep: GraphSlice,
    gdn_recur: GraphSlice,
    gdn_out: GraphSlice,
    gdn_out_proj: GraphSlice,
    qsa_qkv: GraphSlice,
    qsa_rope_kv: GraphSlice,
    qsa_flash: GraphSlice,
    qsa_o: GraphSlice,
}

#[derive(Default, Clone, Copy)]
struct PfSubTimings {
    gdn_in_proj_ns: u64,
    gdn_conv_ns: u64,
    gdn_prep_ns: u64,
    gdn_recur_ns: u64,
    gdn_out_ns: u64,
    gdn_out_proj_ns: u64,
    qsa_qkv_ns: u64,
    qsa_rope_kv_ns: u64,
    qsa_flash_ns: u64,
    qsa_o_ns: u64,
}

struct StageProbes {
    init_res: GraphSlice,
    hc: GraphSlice,
    gdn_base: GraphSlice,
    gdn_lora: Option<GraphSlice>,
    qsa: GraphSlice,
    moe_base: GraphSlice,
    moe_lora: Option<GraphSlice>,
    mixer: Option<GraphSlice>,
    pf_sub: Option<PfSubProbes>,
}

#[derive(Default, Clone, Copy)]
struct StageTimings {
    hc_ns: u64,
    gdn_ns: u64,
    qsa_ns: u64,
    moe_ns: u64,
    lora_ns: u64,
    mixer_ns: u64,
    pf_sub: Option<PfSubTimings>,
}

/// Default KV cache capacity in tokens (131,072 = 128K virtual context per slot).
pub const DEFAULT_MAX_SEQ_LEN: u32 = 131_072;
/// Maximum GDDR7 VRAM prefix-cache checkpoint slots allocated from spare VRAM.
pub const MAX_PREFIX_SLOTS: usize = 16;

#[derive(Debug, Clone, Copy, Default)]
struct ActiveSlot {
    gdn_s_va: u64,
    gdn_conv_va: u64,
    ple_conv_va: u64,
    block_table_va: u64,
    df_k_ring_va: u64,
    df_v_ring_va: u64,
    max_seq: u32,
    max_blocks: u32,
    pos: u32,
    rope_delta: i32,
    inv_temp: f32,
    rng_seed: u64,
    sampling: SamplingParams,
    use_t1: bool,
    allocated: bool,
}

impl ActiveSlot {
    #[inline]
    fn encode_samp_cfg(&self, pen_counts_va: u64, pen_slot_stride: u64, sid: usize) -> [u8; 32] {
        let mut b = [0u8; 32];
        b[0..4].copy_from_slice(&self.sampling.top_p.to_le_bytes());
        b[4..8].copy_from_slice(&self.sampling.min_p.to_le_bytes());
        b[8..12].copy_from_slice(&self.sampling.top_k.to_le_bytes());
        b[12..16].copy_from_slice(&self.sampling.presence_penalty.to_le_bytes());
        b[16..20].copy_from_slice(&self.sampling.frequency_penalty.to_le_bytes());
        let pen_va = if pen_counts_va != 0 && self.sampling.has_penalty() {
            pen_counts_va + (sid as u64) * pen_slot_stride
        } else {
            0u64
        };
        b[24..32].copy_from_slice(&pen_va.to_le_bytes());
        b
    }

    /// Populate one lane of `MbBatchDesc` from this active slot's VRAM addresses and scalar state.
    #[inline]
    fn fill_mb_lane(&self, desc: &mut MbBatchDesc, lane: usize, accept_len: u32, kv_pool_va: u64) {
        desc.pos[lane] = self.pos;
        desc.kv_max_blocks[lane] = self.max_blocks;
        desc.accept_len[lane] = accept_len;
        desc.inv_temp[lane] = self.inv_temp;
        desc.seed[lane] = self.rng_seed;
        desc.gdn_s_base[lane] = self.gdn_s_va;
        desc.gdn_conv_base[lane] = self.gdn_conv_va;
        desc.ple_conv_base[lane] = self.ple_conv_va;
        desc.kv_block_table[lane] = self.block_table_va;
        desc.kv_pool_base[lane] = kv_pool_va;
        desc.df_k_ring_base[lane] = self.df_k_ring_va;
        desc.df_v_ring_base[lane] = self.df_v_ring_va;
        desc.rope_delta[lane] = self.rope_delta;
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PrefixSlot {
    gdn_s_va: u64,
    gdn_conv_va: u64,
    ple_conv_va: u64,
    df_k_ring_va: u64,
    df_v_ring_va: u64,
    saved_pos: u32,
    use_t1: bool,
    valid: bool,
}

#[derive(Clone, Copy)]
struct SlotVramAddrs {
    gdn_s_va: u64,
    gdn_conv_va: u64,
    ple_conv_va: u64,
    df_k_ring_va: u64,
    df_v_ring_va: u64,
    block_table_va: u64,
}

fn alloc_slot_vram(
    rt: &mut BlackwellRuntime,
    bar0: &MmioRegion,
    gdn_s_bytes: u64,
    gdn_conv_bytes: u64,
    ple_conv_bytes: u64,
    df_ring_bytes: u64,
    block_table_bytes: u64,
) -> Result<SlotVramAddrs, ExecError> {
    let (_, gdn_s_va) = rt.alloc_vram_mapped_deferred(bar0, gdn_s_bytes, 2 * 1024 * 1024)?;
    let (_, gdn_conv_va) = rt.alloc_vram_mapped_deferred(bar0, gdn_conv_bytes, 2 * 1024 * 1024)?;
    let (_, ple_conv_va) = rt.alloc_vram_mapped_deferred(bar0, ple_conv_bytes, 0x1000)?;
    let df_ring_aligned = (df_ring_bytes + 0xFFFF) & !0xFFFF;
    let (_, df_k_ring_va) =
        rt.alloc_vram_mapped_deferred(bar0, df_ring_aligned * 2, 2 * 1024 * 1024)?;
    let df_v_ring_va = df_k_ring_va + df_ring_aligned;
    let block_table_va = if block_table_bytes > 0 {
        let (_, va) = rt.alloc_vram_mapped_deferred(bar0, block_table_bytes, 0x1000)?;
        va
    } else {
        0
    };
    Ok(SlotVramAddrs {
        gdn_s_va,
        gdn_conv_va,
        ple_conv_va,
        df_k_ring_va,
        df_v_ring_va,
        block_table_va,
    })
}

/// Static BSS storage for `ModelHeader` (~9.5 KiB) so we never touch the Ring-0 stack.
#[repr(C, align(8))]
struct HeaderStorage([u8; size_of::<ModelHeader>()]);
static mut HEADER_BUF: HeaderStorage = HeaderStorage([0u8; size_of::<ModelHeader>()]);

/// Static BSS storage for the 42,048-entry DFlash2 draft vocabulary + 1,024-entry context ring.
static mut DF_ROW_IDS_BUF: [u32; DF2_DRAFT_VOCAB_N] = [0xFFFF_FFFF; DF2_DRAFT_VOCAB_N];

/// Pure `no_std` `1.0 / sqrt(x)` accurate to full FP32 precision via Newton-Raphson in `f64`.
fn inv_sqrt_f32(x: f32) -> f32 {
    let xd = x as f64;
    if xd <= 0.0 {
        return 0.0;
    }
    // Initial guess from half-exponent
    let mut y = f64::from_bits(0x5FE6_EB50_C7B5_37A9u64.wrapping_sub(xd.to_bits() >> 1));
    for _ in 0..5 {
        y = y * (1.5 - 0.5 * xd * y * y);
    }
    y as f32
}

/// Pure `no_std` natural logarithm `ln(x)` accurate to full FP32 precision via range reduction + atanh series in `f64`.
fn ln_f32(x: f32) -> f32 {
    let mut m = x as f64;
    if m <= 0.0 {
        return 0.0;
    }
    let mut k = 0i32;
    while m >= 2.0 {
        m *= 0.5;
        k += 1;
    }
    while m < 1.0 {
        m *= 2.0;
        k -= 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = 0.0f64;
    for d in [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0] {
        sum += term / d;
        term *= y2;
    }
    ((k as f64) * core::f64::consts::LN_2 + 2.0 * sum) as f32
}

/// Active Qwen4 model allocations & pre-recorded compute graphs on Blackwell GDDR7.
pub struct Qwen4Engine {
    pub rt: BlackwellRuntime,
    kernels_meta: [KernelMeta; NUM_KERNELS],
    kernel_vas: [u64; NUM_KERNELS],

    header: Option<&'static ModelHeader>,
    max_seq_len: u32,
    weights_va: u64,
    weights_bytes: u64,
    scratch_va: u64,
    gdn_s_va: u64,
    gdn_s_bytes: u64,
    gdn_layer_s_bytes: u64,
    gdn_conv_va: u64,
    gdn_conv_bytes: u64,
    gdn_layer_conv_bytes: u64,
    ple_conv_va: u64,
    ple_conv_bytes: u64,
    kv_pool_va: u64,
    kv_pool_bytes: u64,
    kv_max_blocks: u32,
    kv_heads: u32,
    kv_pool: KvBlockPool,
    _kv_pool_meta: Option<DmaBuf>,
    n_gdn_total: u32,
    n_qsa_total: u32,
    n_gdn_t1: u32,
    n_qsa_t1: u32,
    kv_token_bytes: u32,
    df_va: u64,
    df_k_ring_va: u64,
    df_v_ring_va: u64,
    df_ring_layer_stride: u64,
    df_enabled: bool,
    df_nvfp4_converted: bool,
    lm_q2_wq_va: u64,
    lm_q2_sc_va: u64,
    lm_q2_built: bool,
    gdn_nvfp4_converted: bool,
    gdn_nvfp4_enabled: bool,
    df_ctx_ring_head: usize,
    df_ctx_pending: [(u64, [u8; 4]); 32],
    df_ctx_pending_len: usize,
    loop_depth: u32,
    n_gdn_active: u32,

    prefix_slots: [PrefixSlot; MAX_PREFIX_SLOTS],
    num_prefix_slots: usize,
    prefix_max_seq: u32,

    active_slots: [ActiveSlot; MAX_BATCH_SLOTS],
    num_active_slots: usize,
    aux_slot_max_seq: u32,

    decode_body: GraphSlice,
    decode_head: GraphSlice,
    prefill_batch: GraphSlice,
    verify_head: GraphSlice,
    verify_commit: GraphSlice,
    decode_body_t1: GraphSlice,
    prefill_batch_t1: GraphSlice,
    verify_commit_t1: GraphSlice,
    mb_decode: GraphSlice,
    mb_decode_t1: GraphSlice,
    mb_head: GraphSlice,
    mb_verify_commit: GraphSlice,
    mb_verify_commit_t1: GraphSlice,
    mb_df_commit: GraphSlice,
    mb_df_draft_b4: GraphSlice,
    mb_df_draft_b8: GraphSlice,
    pf: PfArena,
    pf_large_body: GraphSlice,
    pf_large_body_t1: GraphSlice,
    pf_large_df_commit: GraphSlice,
    gdn_s_snap_slice: GraphSlice,
    hidraft_xfer_slice: GraphSlice,
    mid_qsa_layer: usize,
    df_kv_heads: u32,
    df_rope_inv_step: f32,
    gpu_fault_count: u64,
    vis_enabled: bool,
    vis_out_hidden: usize,
    vis_weights_va: u64,
    vis_scratch_va: u64,
    vit_body: GraphSlice,
    has_dual_t1: bool,
    active_use_t1: bool,
    df_commit: GraphSlice,
    df_draft: GraphSlice,
    graph_ready: bool,
    recorded_qmds: usize,
    pdl_active: bool,
    pdl_prev_slot: Option<usize>,
    pdl_next_latch: u32,

    // Per-slot generated-token u8 frequency table (`num_active_slots * pen_slot_stride` ~1.9 MiB)
    pen_counts_va: u64,
    pen_slot_stride: u64,
    pen_update_slice: GraphSlice,

    // Active session sampling parameters
    pos: u32,
    rope_delta: i32,
    mrope_active: bool,
    inv_temp: f32,
    rng_seed: u64,
    sampling: SamplingParams,
}

impl Qwen4Engine {
    #[inline]
    pub fn embed_bytes(&self) -> usize {
        self.header.as_ref().map_or(4096, |h| h.embed_bytes())
    }

    #[inline]
    pub fn pair_bytes(&self) -> usize {
        self.header.as_ref().map_or(8192, |h| h.pair_bytes())
    }

    /// Upload the `CHQ4KERN` `sm_120a` shader bundle into GDDR7 and allocate the 24 MiB scratch arena.
    pub fn new(
        mut rt: BlackwellRuntime,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        kernel_bundle_bytes: &[u8],
    ) -> Result<Self, ExecError> {
        let bundle = parse_kernel_bundle(kernel_bundle_bytes).ok_or(ExecError::MissingStaticInfo)?;
        // Extra 4 KiB guard page after shader bundle prevents instruction-prefetch MMU faults.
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
            "[q4]   loaded {} sm_120a kernels ({} B) @ {:#018x}, scratch @ {:#018x}",
            NUM_KERNELS,
            kernel_bundle_bytes.len(),
            code_va,
            scratch_va
        );

        let mut eng = Self {
            rt,
            kernels_meta: bundle.entries,
            kernel_vas,
            header: None,
            max_seq_len: DEFAULT_MAX_SEQ_LEN,
            weights_va: 0,
            weights_bytes: 0,
            scratch_va,
            gdn_s_va: 0,
            gdn_s_bytes: 0,
            gdn_layer_s_bytes: 0,
            gdn_conv_va: 0,
            gdn_conv_bytes: 0,
            gdn_layer_conv_bytes: 0,
            ple_conv_va: 0,
            ple_conv_bytes: 0,
            kv_pool_va: 0,
            kv_pool_bytes: 0,
            kv_max_blocks: DEFAULT_MAX_SEQ_LEN >> KV_BLOCK_SHIFT,
            kv_heads: 2,
            kv_pool: KvBlockPool::empty(),
            _kv_pool_meta: None,
            n_gdn_total: 0,
            n_qsa_total: 0,
            n_gdn_t1: 0,
            n_qsa_t1: 0,
            kv_token_bytes: KV_NVFP4_ROW_BYTES as u32,
            df_va: 0,
            df_k_ring_va: 0,
            df_v_ring_va: 0,
            df_ring_layer_stride: 0,
            df_enabled: false,
            df_nvfp4_converted: false,
            lm_q2_wq_va: 0,
            lm_q2_sc_va: 0,
            lm_q2_built: false,
            gdn_nvfp4_converted: false,
            gdn_nvfp4_enabled: false,
            df_ctx_ring_head: 0,
            df_ctx_pending: [(0, [0; 4]); 32],
            df_ctx_pending_len: 0,
            loop_depth: 1,
            n_gdn_active: 0,
            prefix_slots: [PrefixSlot::default(); MAX_PREFIX_SLOTS],
            num_prefix_slots: 0,
            prefix_max_seq: DEFAULT_MAX_SEQ_LEN,
            active_slots: [ActiveSlot::default(); MAX_BATCH_SLOTS],
            num_active_slots: 0,
            aux_slot_max_seq: DEFAULT_MAX_SEQ_LEN,
            decode_body: GraphSlice::default(),
            decode_head: GraphSlice::default(),
            prefill_batch: GraphSlice::default(),
            verify_head: GraphSlice::default(),
            verify_commit: GraphSlice::default(),
            decode_body_t1: GraphSlice::default(),
            prefill_batch_t1: GraphSlice::default(),
            verify_commit_t1: GraphSlice::default(),
            mb_decode: GraphSlice::default(),
            mb_decode_t1: GraphSlice::default(),
            mb_head: GraphSlice::default(),
            mb_verify_commit: GraphSlice::default(),
            mb_verify_commit_t1: GraphSlice::default(),
            mb_df_commit: GraphSlice::default(),
            mb_df_draft_b4: GraphSlice::default(),
            mb_df_draft_b8: GraphSlice::default(),
            pf: PfArena::default(),
            pf_large_body: GraphSlice::default(),
            pf_large_body_t1: GraphSlice::default(),
            pf_large_df_commit: GraphSlice::default(),
            gdn_s_snap_slice: GraphSlice::default(),
            hidraft_xfer_slice: GraphSlice::default(),
            mid_qsa_layer: usize::MAX,
            df_kv_heads: 0,
            df_rope_inv_step: 0.0,
            gpu_fault_count: 0,
            vis_enabled: false,
            vis_out_hidden: 0,
            vis_weights_va: 0,
            vis_scratch_va: 0,
            vit_body: GraphSlice::default(),
            has_dual_t1: false,
            active_use_t1: false,
            df_commit: GraphSlice::default(),
            df_draft: GraphSlice::default(),
            graph_ready: false,
            recorded_qmds: 0,
            pdl_active: false,
            pdl_prev_slot: None,
            pdl_next_latch: 1,
            pen_counts_va: 0,
            pen_slot_stride: 0,
            pen_update_slice: GraphSlice::default(),
            pos: 0,
            rope_delta: 0,
            mrope_active: false,
            inv_temp: 0.0,
            rng_seed: 1,
            sampling: SamplingParams::default(),
        };

        // Quick 1-ms boot sanity check (k_init_res_hc + k_hc_norm).
        let mut ones = [0u8; 4096];
        for i in 0..2048 {
            ones[i * 2..i * 2 + 2].copy_from_slice(&0x3F80u16.to_le_bytes());
        }
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::EMBED_BF16, &ones)?;
        for c in 0..4u64 {
            eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::HC_GATE + c * 4096, &ones)?;
        }
        eng.rt.begin_compute_batch();
        let s0 = eng.rt.begin_graph_slice();
        eng.push_k(
            KernelId::InitResHc,
            [8, 1, 1],
            [256, 1, 1],
            &PInitResHc {
                res_hc: scratch_va + scratch::RES_HC,
                embed_bf16: scratch_va + scratch::EMBED_BF16,
                hidden_size: 2048,
            },
            true,
        )?;
        eng.push_k(
            KernelId::HcNorm,
            [4, 1, 1],
            [512, 1, 1],
            &PHcNorm {
                x_norm: scratch_va + scratch::X_NORM,
                x_norm_i8: scratch_va + scratch::X_NORM_I8,
                x_norm_sc: scratch_va + scratch::X_NORM_SC,
                res_hc: scratch_va + scratch::RES_HC,
                w_bf16: scratch_va + scratch::HC_GATE,
                hidden_size: 2048,
            },
            true,
        )?;
        let slice = eng.rt.end_graph_slice(s0);
        eng.rt.sync_graphs_to_vram(bar0, bar1)?;
        let dt = eng.rt.submit_slices_and_wait(bar0, bar1, &[slice], 50_000_000)?;
        let mut check = [0u8; 4];
        eng.rt.download_vram_dma(bar0, bar1, scratch_va + scratch::X_NORM, &mut check)?;
        kprintln!(
            "[q4]   boot self-test OK: dt={}ns norm_v0={}",
            dt,
            f32::from_le_bytes(check)
        );

        Ok(eng)
    }

    /// Handle `MsgType::ModelInit`: validate `ModelHeader` from bulk IPC, allocate VRAM backbone,
    /// GDN recurrent/conv states, PLE conv state, and the unified paged QSA KV pool in GDDR7.
    #[allow(clippy::too_many_arguments)]
    pub fn init_model(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dma: &mut DmaAllocator,
        hdr_bytes: &[u8],
        requested_max_seq: u32,
        requested_loop_depth: u32,
        want_vision: bool,
    ) -> Result<(), ExecError> {
        if hdr_bytes.len() < size_of::<ModelHeader>() {
            return Err(ExecError::MissingStaticInfo);
        }
        let hdr: &'static ModelHeader = unsafe {
            let dst = core::ptr::addr_of_mut!(HEADER_BUF.0) as *mut u8;
            core::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), dst, size_of::<ModelHeader>());
            ModelHeader::from_bytes(&*core::ptr::addr_of!(HEADER_BUF.0))
                .ok_or(ExecError::MissingStaticInfo)?
        };

        let raw_max_seq = if (256..=524_288).contains(&requested_max_seq) {
            requested_max_seq
        } else {
            DEFAULT_MAX_SEQ_LEN
        };
        let max_blocks = raw_max_seq.div_ceil(KV_BLOCK_TOKENS);
        let max_seq = max_blocks * KV_BLOCK_TOKENS;

        let max_supported_passes = if hdr.loop_adapter.present != 0 {
            hdr.loop_adapter.num_passes.clamp(1, LOOP_MAX_PASSES as u32)
        } else {
            1
        };
        let active_loop_depth = if requested_loop_depth == 0 {
            max_supported_passes
        } else {
            requested_loop_depth.clamp(1, max_supported_passes)
        };

        if self.weights_va == 0 {
            let w_bytes = hdr.vram_total_bytes;
            let (_, weights_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, w_bytes, 2 * 1024 * 1024)?;

            let num_layers = hdr.num_layers as usize;
            let mut n_gdn = 0u64;
            let mut n_qsa = 0u64;
            for l in 0..num_layers {
                if hdr.is_full_attn(l) {
                    n_qsa += 1;
                } else {
                    n_gdn += 1;
                }
            }
            let n_gdn_t1 = n_gdn as u32;
            let n_qsa_t1 = n_qsa as u32;
            if max_supported_passes > 1 {
                let cs = hdr.loop_adapter.core_start as usize;
                let ce = (hdr.loop_adapter.core_end as usize).min(num_layers);
                let mut core_gdn = 0u64;
                let mut core_qsa = 0u64;
                for l in cs..ce {
                    if hdr.is_full_attn(l) {
                        core_qsa += 1;
                    } else {
                        core_gdn += 1;
                    }
                }
                let extra = (max_supported_passes - 1) as u64;
                n_gdn += core_gdn * extra;
                n_qsa += core_qsa * extra;
            }

            let gdn_layer_s_bytes = (hdr.linear_num_v_heads as u64) * 128 * 128 * 4;
            let gdn_s_bytes = n_gdn * gdn_layer_s_bytes;
            let (_, gdn_s_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, gdn_s_bytes, 2 * 1024 * 1024)?;

            let gdn_layer_conv_bytes = (hdr.gdn_qkv_dim() as u64) * 3 * 4;
            let gdn_conv_bytes = n_gdn * gdn_layer_conv_bytes;
            let (_, gdn_conv_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, gdn_conv_bytes, 2 * 1024 * 1024)?;

            let ple_conv_bytes = 9 * (hdr.hc_dim() as u64) * 4;
            let (_, ple_conv_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, ple_conv_bytes, 0x1000)?;

            let kv_tok_bytes = KV_NVFP4_ROW_BYTES;
            let kv_heads = hdr.num_kv_heads as u64;
            let total_streams = (n_qsa as usize) * (kv_heads as usize);
            let bt_bytes = ((total_streams as u64) * (max_blocks as u64) * 4).max(0x1000);
            let (_, slot0_bt_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, bt_bytes, 0x1000)?;

            let df_ring_layer_stride = hdr.df2_ring_layer_stride();
            let df_ring_bytes = (DF2_NUM_LAYERS as u64) * df_ring_layer_stride;
            let df_ring_aligned = (df_ring_bytes + 0xF_FFFF) & !0xF_FFFF;
            let df_arena_bytes = df::RING_BASE + 2 * df_ring_aligned;
            let (_, df_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, df_arena_bytes, 2 * 1024 * 1024)?;
            let df_k_ring_va = df_va + df::RING_BASE;
            let df_v_ring_va = df_k_ring_va + df_ring_aligned;

            // Active concurrent sequence slot 0 aliases the primary non-KV buffers (full max_seq).
            self.active_slots[0] = ActiveSlot {
                gdn_s_va,
                gdn_conv_va,
                ple_conv_va,
                block_table_va: slot0_bt_va,
                df_k_ring_va,
                df_v_ring_va,
                max_seq,
                max_blocks,
                pos: 0,
                rope_delta: 0,
                inv_temp: 0.0,
                rng_seed: 1,
                use_t1: false,
                allocated: true,
                sampling: SamplingParams::default(),
            };

            let align2m = |x: u64| (x + (2 * 1024 * 1024 - 1)) & !(2 * 1024 * 1024 - 1);
            let align4k = |x: u64| (x + 0xFFF) & !0xFFF;

            // 0. Basalt 2-bit Q2 LM-head proxy index (`154 MiB` for H=2048, `192 MiB` for H=2560):
            //    cuts `verify_head` ~409 -> ~125 us AND gives 100% full 248,320-vocab DFlash2 drafting!
            if (hdr.hidden_size & 255) == 0 && hdr.hidden_size <= 2560 {
                let q2_tiles = (hdr.vocab_size as u64).div_ceil(32);
                let q2_nw4 = (hdr.hidden_size as u64) >> 6;
                let q2_wq_bytes = align2m(q2_tiles * q2_nw4 * 32 * 16);
                let q2_sc_bytes = align2m(q2_tiles * q2_nw4 * 32 * 4);
                if self.rt.free_vram_bytes()
                    >= q2_wq_bytes.saturating_add(q2_sc_bytes).saturating_add(4 * 1024 * 1024 * 1024)
                {
                    let (_, wq_va) =
                        self.rt.alloc_vram_mapped_deferred(bar0, q2_wq_bytes, 2 * 1024 * 1024)?;
                    let (_, sc_va) =
                        self.rt.alloc_vram_mapped_deferred(bar0, q2_sc_bytes, 2 * 1024 * 1024)?;
                    self.lm_q2_wq_va = wq_va;
                    self.lm_q2_sc_va = sc_va;
                }
            }

            // 1. Optional Ring-0 Qwen4-VL Vision Encoder (~855 MiB BF16 weights + 144 MiB scratch).
            if want_vision && (hdr.hidden_size as usize) <= vis::MAX_OUT_HIDDEN {
                let vis_out = hdr.hidden_size as usize;
                let vw_bytes = align2m(vis::weights_total_bytes(vis_out));
                let vs_bytes = align2m(vis::SCRATCH_TOTAL_BYTES);
                if self.rt.free_vram_bytes()
                    >= vw_bytes.saturating_add(vs_bytes).saturating_add(3 * 1024 * 1024 * 1024)
                {
                    let (_, vw_va) =
                        self.rt.alloc_vram_mapped_deferred(bar0, vw_bytes, 2 * 1024 * 1024)?;
                    let (_, vs_va) =
                        self.rt.alloc_vram_mapped_deferred(bar0, vs_bytes, 2 * 1024 * 1024)?;
                    self.vis_out_hidden = vis_out;
                    self.vis_weights_va = vw_va;
                    self.vis_scratch_va = vs_va;
                    self.vis_enabled = true;
                }
            }

            // 2. Dedicated Tensor Core Large-Batch Prefill Arena: cap at 2048 on 32 GiB GPUs
            //    so the unified paged KV pool keeps maximum headroom, 4096 on >= 48 GiB GPUs.
            let high_vram = self.rt.free_vram_bytes() >= 16 * 1024 * 1024 * 1024;
            let pf_candidates: &[u32] = if high_vram {
                &[4096, 2048, 1024, 512, 256]
            } else {
                &[2048, 1024, 512, 256]
            };
            let pf_kv_reserve: u64 = 4 * 1024 * 1024 * 1024;
            let mut chosen_pf = PfArena::default();
            for &cand_cap in pf_candidates {
                let probe = PfArena::layout(hdr, cand_cap, 0);
                let need = align2m(probe.total_bytes);
                if self.rt.free_vram_bytes() >= need.saturating_add(pf_kv_reserve) {
                    let (_, pf_va) =
                        self.rt.alloc_vram_mapped_deferred(bar0, need, 2 * 1024 * 1024)?;
                    chosen_pf = PfArena::layout(hdr, cand_cap, pf_va);
                    break;
                }
            }
            if chosen_pf.cap == 0 {
                let probe = PfArena::layout(hdr, 256, 0);
                let need = align2m(probe.total_bytes);
                if self.rt.free_vram_bytes() >= need.saturating_add(256 * 1024 * 1024) {
                    let (_, pf_va) =
                        self.rt.alloc_vram_mapped_deferred(bar0, need, 2 * 1024 * 1024)?;
                    chosen_pf = PfArena::layout(hdr, 256, pf_va);
                }
            }
            self.pf = chosen_pf;

            // 3. Extra concurrent active batch slots 1..MAX_BATCH_SLOTS (non-KV state + small
            //    GPU block table only; every active slot shares the full `max_seq` virtual cap).
            let kv_pool_floor: u64 = ((n_qsa * kv_heads * (max_seq as u64) * kv_tok_bytes * 2)
                .clamp(2 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024))
            .saturating_add(512 * 1024 * 1024);
            let df_ring_pair_aligned = ((df_ring_bytes + 0xFFFF) & !0xFFFF) * 2;
            let non_kv_slot_est = align2m(gdn_s_bytes)
                + align2m(gdn_conv_bytes)
                + align4k(ple_conv_bytes)
                + align2m(df_ring_pair_aligned);
            let aux_slot_est = non_kv_slot_est + align4k(bt_bytes);
            let mut n_active = 1usize;
            while n_active < MAX_BATCH_SLOTS
                && self.rt.free_vram_bytes() >= aux_slot_est.saturating_add(kv_pool_floor)
            {
                let a = alloc_slot_vram(
                    &mut self.rt,
                    bar0,
                    gdn_s_bytes,
                    gdn_conv_bytes,
                    ple_conv_bytes,
                    df_ring_bytes,
                    bt_bytes,
                )?;
                self.active_slots[n_active] = ActiveSlot {
                    gdn_s_va: a.gdn_s_va,
                    gdn_conv_va: a.gdn_conv_va,
                    ple_conv_va: a.ple_conv_va,
                    block_table_va: a.block_table_va,
                    df_k_ring_va: a.df_k_ring_va,
                    df_v_ring_va: a.df_v_ring_va,
                    max_seq,
                    max_blocks,
                    pos: 0,
                    rope_delta: 0,
                    inv_temp: 0.0,
                    rng_seed: 1,
                    use_t1: false,
                    allocated: true,
                    sampling: SamplingParams::default(),
                };
                n_active += 1;
            }
            self.num_active_slots = n_active;
            self.aux_slot_max_seq = max_seq;

            // 4. GDDR7 prefix-cache checkpoint slots 0..MAX_PREFIX_SLOTS (GDN S stored as 3.88x
            //    compressed FP8 E4M3 + per-128-row FP32 scale; zero dedicated QSA KV VRAM!).
            let gdn_s_snap_bytes =
                n_gdn * (hdr.linear_num_v_heads as u64) * 128 * 132;
            let prefix_slot_est = align2m(gdn_s_snap_bytes)
                + align2m(gdn_conv_bytes)
                + align4k(ple_conv_bytes)
                + align2m(df_ring_pair_aligned);
            let mut allocated_slots = 0usize;
            while allocated_slots < MAX_PREFIX_SLOTS
                && self.rt.free_vram_bytes() >= prefix_slot_est.saturating_add(kv_pool_floor)
            {
                let a = alloc_slot_vram(
                    &mut self.rt,
                    bar0,
                    gdn_s_snap_bytes,
                    gdn_conv_bytes,
                    ple_conv_bytes,
                    df_ring_bytes,
                    0,
                )?;
                self.prefix_slots[allocated_slots] = PrefixSlot {
                    gdn_s_va: a.gdn_s_va,
                    gdn_conv_va: a.gdn_conv_va,
                    ple_conv_va: a.ple_conv_va,
                    df_k_ring_va: a.df_k_ring_va,
                    df_v_ring_va: a.df_v_ring_va,
                    saved_pos: 0,
                    use_t1: false,
                    valid: false,
                };
                allocated_slots += 1;
            }
            self.num_prefix_slots = allocated_slots;
            self.prefix_max_seq = max_seq;

            // 5. Unified physical paged KV pool from all remaining VRAM down to a 256 MiB reserve.
            let pool_reserve: u64 = 256 * 1024 * 1024;
            let pool_avail = self
                .rt
                .free_vram_bytes()
                .saturating_sub(pool_reserve)
                & !(2 * 1024 * 1024 - 1);
            let total_phys_blocks = (pool_avail / KV_BLOCK_BYTES) as usize;
            if total_phys_blocks < total_streams * 4 {
                return Err(ExecError::DmaOutOfMemory);
            }
            let kv_pool_bytes = (total_phys_blocks as u64) * KV_BLOCK_BYTES;
            let (_, kv_pool_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, kv_pool_bytes, 2 * 1024 * 1024)?;

            let pool_cfg = KvPoolConfig {
                total_phys_blocks,
                num_active_slots: n_active,
                num_prefix_slots: allocated_slots,
                total_streams,
                max_blocks: max_blocks as usize,
            };
            let pool_layout = KvPoolLayout::compute(pool_cfg).ok_or(ExecError::MissingStaticInfo)?;
            let meta_dma = dma
                .alloc_zeroed(pool_layout.total_bytes, 4096)
                .map_err(|_| ExecError::DmaOutOfMemory)?;
            let kv_pool = unsafe {
                KvBlockPool::init_in_place(meta_dma.ptr(), meta_dma.len(), pool_cfg)
                    .ok_or(ExecError::MissingStaticInfo)?
            };

            let pen_slot_stride = ((hdr.vocab_size as u64) + 255) & !255;
            let pen_bytes = ((n_active as u64) * pen_slot_stride + 0xFFFF) & !0xFFFF;
            let pen_counts_va = if self.rt.free_vram_bytes() >= pen_bytes + 4 * 1024 * 1024 {
                let (_, va) = self.rt.alloc_vram_mapped_deferred(bar0, pen_bytes, 64 * 1024)?;
                va
            } else {
                0
            };

            self.rt.flush_mmu(bar0)?;
            if pen_counts_va != 0 {
                self.rt.memset_vram_dma(bar0, bar1, pen_counts_va, pen_bytes, 0)?;
            }
            self.pen_counts_va = pen_counts_va;
            self.pen_slot_stride = pen_slot_stride;

            self.weights_va = weights_va;
            self.weights_bytes = w_bytes;
            self.gdn_s_va = gdn_s_va;
            self.gdn_s_bytes = gdn_s_bytes;
            self.gdn_layer_s_bytes = gdn_layer_s_bytes;
            self.gdn_conv_va = gdn_conv_va;
            self.gdn_conv_bytes = gdn_conv_bytes;
            self.gdn_layer_conv_bytes = gdn_layer_conv_bytes;
            self.ple_conv_va = ple_conv_va;
            self.ple_conv_bytes = ple_conv_bytes;
            self.kv_pool_va = kv_pool_va;
            self.kv_pool_bytes = kv_pool_bytes;
            self.kv_max_blocks = max_blocks;
            self.kv_heads = hdr.num_kv_heads;
            self.kv_pool = kv_pool;
            self._kv_pool_meta = Some(meta_dma);
            self.n_gdn_total = n_gdn as u32;
            self.n_qsa_total = n_qsa as u32;
            self.n_gdn_t1 = n_gdn_t1;
            self.n_qsa_t1 = n_qsa_t1;
            self.kv_token_bytes = kv_tok_bytes as u32;
            self.df_va = df_va;
            self.df_k_ring_va = df_k_ring_va;
            self.df_v_ring_va = df_v_ring_va;
            self.df_ring_layer_stride = df_ring_layer_stride;
            self.max_seq_len = max_seq;

            self.rt.memset_vram_dma(bar0, bar1, gdn_s_va, gdn_s_bytes, 0)?;
            self.rt.memset_vram_dma(bar0, bar1, gdn_conv_va, gdn_conv_bytes, 0)?;
            self.rt.memset_vram_dma(bar0, bar1, ple_conv_va, ple_conv_bytes, 0)?;
            self.rt.memset_vram_dma(bar0, bar1, df_va, df_arena_bytes, 0)?;
            if self.pf.cap > 0 {
                self.rt.memset_vram_dma(bar0, bar1, self.pf.moe_acc, self.pf.moe_acc_bytes, 0)?;
            }
            if self.vis_enabled {
                self.rt.memset_vram_dma(bar0, bar1, self.vis_scratch_va, vis::SCRATCH_TOTAL_BYTES, 0)?;
            }

            let pooled_toks_full =
                (total_phys_blocks as u64 / (total_streams as u64)) * (KV_BLOCK_TOKENS as u64);
            let pooled_toks_t1 = (total_phys_blocks as u64
                / ((n_qsa_t1 as u64) * kv_heads).max(1))
                * (KV_BLOCK_TOKENS as u64);
            kprintln!(
                "[q4]   VRAM mapped ({}L/H={}/{}E/K={}): weights={} MiB @ {:#x} | GDN({} slots)={} MiB | PagedKV({} streams, blk=64)={} MiB ({} blks, ~{}K tok full / ~{}K T1, meta={} KiB) | DF2={} MiB | PfCap={} ({} MiB) | BatchSlots={} ({}K) | PrefixCache={} ({}K COW) ({} MiB free, 512M={}pg) (df2={} loop_T={}/{} vis={})",
                hdr.num_layers,
                hdr.hidden_size,
                hdr.num_experts,
                hdr.num_experts_per_tok,
                w_bytes / (1024 * 1024),
                weights_va,
                n_gdn,
                (gdn_s_bytes + gdn_conv_bytes) / (1024 * 1024),
                total_streams,
                kv_pool_bytes / (1024 * 1024),
                total_phys_blocks,
                pooled_toks_full / 1024,
                pooled_toks_t1 / 1024,
                pool_layout.total_bytes / 1024,
                df_arena_bytes / (1024 * 1024),
                self.pf.cap,
                self.pf.total_bytes / (1024 * 1024),
                n_active,
                max_seq / 1024,
                allocated_slots,
                max_seq / 1024,
                self.rt.free_vram_bytes() / (1024 * 1024),
                self.rt.mapped_512m_pages(),
                hdr.dflash2.present != 0,
                active_loop_depth,
                max_supported_passes,
                self.vis_enabled,
            );
        }

        self.header = Some(hdr);
        self.df_enabled = hdr.dflash2.present != 0;
        self.df_nvfp4_converted = false;
        self.df_ctx_ring_head = 0;
        self.loop_depth = active_loop_depth;
        self.graph_ready = false;
        Ok(())
    }

    /// Handle `MsgType::ModelChunk`: stream a chunk of the GDDR7 weight backbone via CE DMA.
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
        if vram_off == 0 {
            self.lm_q2_built = false;
            self.gdn_nvfp4_converted = false;
            self.gdn_nvfp4_enabled = false;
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
        if vram_off == 0 {
            self.lm_q2_built = false;
            self.gdn_nvfp4_converted = false;
            self.gdn_nvfp4_enabled = false;
        }
        let _ = self
            .rt
            .submit_upload_vram_dma_async(bar0, bar1, slot, self.weights_va + vram_off, bytes)?;
        Ok(())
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
        id: KernelId,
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
    fn push_matvec(
        &mut self,
        out: u64,
        w: u64,
        x: u64,
        m: u32,
        k: u32,
        scale: f32,
        act_mode: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let p = PBf16Matvec {
            out,
            w,
            x,
            m,
            k,
            scale,
            act_mode,
        };
        let (warps_per_blk, block_x): (u32, u16) = if m <= 512 { (1, 32) } else { (4, 128) };
        let grid_x = m.div_ceil(warps_per_blk);
        self.push_k(KernelId::Bf16Matvec, [grid_x, 1, 1], [block_x, 1, 1], &p, wait_after)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_b_nvfp4_gemm_bp(
        &mut self,
        out: u64,
        w: u64,
        x_i8: u64,
        x_sc: u64,
        m: u32,
        k: u32,
        scale: f32,
        batch_ptr: u64,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_k(
            KernelId::BNvfp4Gemm1W,
            [m.div_ceil(16), 1, 1],
            [128, 1, 1],
            &PBNvfp4Gemm1W {
                out,
                w,
                x_i8,
                x_sc,
                m,
                k,
                scale,
                _pad: 0,
                batch_ptr,
            },
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_b_nvfp4_swiglu_bp(
        &mut self,
        out: u64,
        w_gate: u64,
        w_up: u64,
        x_i8: u64,
        x_sc: u64,
        m: u32,
        k: u32,
        batch_ptr: u64,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_k(
            KernelId::BNvfp4Swiglu1W,
            [m.div_ceil(16), 1, 1],
            [128, 1, 1],
            &PBNvfp4Swiglu1W {
                out,
                w_gate,
                w_up,
                x_i8,
                x_sc,
                m,
                k,
                batch_ptr,
            },
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_tc_nvfp4_gemm_bp(
        &mut self,
        out: u64,
        w: u64,
        x_i8: u64,
        x_sc: u64,
        m: u32,
        k: u32,
        scale: f32,
        batch_ptr: u64,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_k(
            KernelId::TcNvfp4Gemm,
            [m.div_ceil(64), 1, 1],
            [128, 1, 1],
            &PBNvfp4Gemm1W {
                out,
                w,
                x_i8,
                x_sc,
                m,
                k,
                scale,
                _pad: 0,
                batch_ptr,
            },
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_tc_nvfp4_swiglu_bp(
        &mut self,
        out: u64,
        w_gate: u64,
        w_up: u64,
        x_i8: u64,
        x_sc: u64,
        m: u32,
        k: u32,
        batch_ptr: u64,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_k(
            KernelId::TcNvfp4Swiglu,
            [m.div_ceil(64), 1, 1],
            [128, 1, 1],
            &PBNvfp4Swiglu1W {
                out,
                w_gate,
                w_up,
                x_i8,
                x_sc,
                m,
                k,
                batch_ptr,
            },
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_b_quant_i8_bp(
        &mut self,
        dst_i8: u64,
        dst_sc: u64,
        src: u64,
        n: u32,
        batch_ptr: u64,
        max_b: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_k(
            KernelId::BQuantI8,
            [max_b, 1, 1],
            [256, 1, 1],
            &PBQuantI8 {
                dst_i8,
                dst_sc,
                src,
                n,
                _pad: 0,
                batch_ptr,
            },
            wait_after,
        )
    }

    #[inline]
    fn push_b_quant_i8(
        &mut self,
        dst_i8: u64,
        dst_sc: u64,
        src: u64,
        n: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_b_quant_i8_bp(
            dst_i8,
            dst_sc,
            src,
            n,
            self.scratch_va + scratch::SCALAR_BATCH,
            PREFILL_MAX_BATCH as u32,
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_i8_matvec(
        &mut self,
        out: u64,
        w: u64,
        x_i8: u64,
        x_sc_ptr: u64,
        m: u32,
        k: u32,
        scale: f32,
        act_mode: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let p = PI8Matvec {
            out,
            w,
            x_i8,
            x_sc_ptr,
            m,
            k,
            scale,
            act_mode,
        };
        let (warps_per_blk, block_x): (u32, u16) = if m <= 512 { (1, 32) } else { (4, 128) };
        let grid_x = m.div_ceil(warps_per_blk);
        self.push_k(KernelId::I8Matvec, [grid_x, 1, 1], [block_x, 1, 1], &p, wait_after)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_b_i8_gemm_bp(
        &mut self,
        out: u64,
        w: u64,
        x_i8: u64,
        x_sc: u64,
        m: u32,
        k: u32,
        scale: f32,
        act_mode: u32,
        batch_ptr: u64,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let p = PBI8Gemm {
            out,
            w,
            x_i8,
            x_sc,
            m,
            k,
            scale,
            act_mode,
            batch_ptr,
        };
        if m <= 16384 {
            let (warps_per_blk, block_x): (u32, u16) = if m <= 512 { (1, 32) } else { (4, 128) };
            let grid_x = m.div_ceil(warps_per_blk);
            self.push_k(KernelId::BI8Gemm1W, [grid_x, 1, 1], [block_x, 1, 1], &p, wait_after)
        } else {
            let grid_x = m.div_ceil(4);
            self.push_k(KernelId::B8I8GemmHead, [grid_x, 1, 1], [128, 1, 1], &p, wait_after)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_b_i8_gemm(
        &mut self,
        out: u64,
        w: u64,
        x_i8: u64,
        x_sc: u64,
        m: u32,
        k: u32,
        scale: f32,
        act_mode: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_b_i8_gemm_bp(
            out,
            w,
            x_i8,
            x_sc,
            m,
            k,
            scale,
            act_mode,
            self.scratch_va + scratch::SCALAR_BATCH,
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_b_gemm_bp(
        &mut self,
        out: u64,
        w: u64,
        x: u64,
        m: u32,
        k: u32,
        scale: f32,
        act_mode: u32,
        batch_ptr: u64,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let p = PBBf16Gemm {
            out,
            w,
            x,
            m,
            k,
            scale,
            act_mode,
            batch_ptr,
        };
        let (warps_per_blk, block_x): (u32, u16) = if m <= 512 { (1, 32) } else { (4, 128) };
        let grid_x = m.div_ceil(warps_per_blk);
        self.push_k(KernelId::BBf16Gemm, [grid_x, 1, 1], [block_x, 1, 1], &p, wait_after)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_b_gemm(
        &mut self,
        out: u64,
        w: u64,
        x: u64,
        m: u32,
        k: u32,
        scale: f32,
        act_mode: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_b_gemm_bp(
            out,
            w,
            x,
            m,
            k,
            scale,
            act_mode,
            self.scratch_va + scratch::SCALAR_BATCH,
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn make_scalar_pkt_rope(
        pos: u32,
        inv_temp: f32,
        seed: u64,
        batch: u32,
        verify_mode: u32,
        accept_len: u32,
        df_batch: u32,
        df_anchor_id: u32,
        rope_delta: i32,
        mrope_mode: u32,
    ) -> [u8; 60] {
        let mut pkt = [0u8; 60];
        pkt[0..4].copy_from_slice(&pos.to_le_bytes());
        pkt[4..8].copy_from_slice(&inv_temp.to_le_bytes());
        pkt[8..16].copy_from_slice(&seed.to_le_bytes());
        pkt[16..20].copy_from_slice(&0u32.to_le_bytes());
        pkt[20..24].copy_from_slice(&batch.to_le_bytes());
        pkt[24..28].copy_from_slice(&verify_mode.to_le_bytes());
        pkt[28..32].copy_from_slice(&accept_len.to_le_bytes());
        pkt[32..36].copy_from_slice(&df_batch.to_le_bytes());
        pkt[36..40].copy_from_slice(&df_anchor_id.to_le_bytes());
        pkt[40..44].copy_from_slice(&8u32.to_le_bytes());
        pkt[44..48].copy_from_slice(&7u32.to_le_bytes());
        pkt[48..52].copy_from_slice(&1u32.to_le_bytes());
        pkt[52..56].copy_from_slice(&rope_delta.to_le_bytes());
        pkt[56..60].copy_from_slice(&mrope_mode.to_le_bytes());
        pkt
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn make_scalar_pkt(
        pos: u32,
        inv_temp: f32,
        seed: u64,
        batch: u32,
        verify_mode: u32,
        accept_len: u32,
        df_batch: u32,
        df_anchor_id: u32,
    ) -> [u8; 60] {
        Self::make_scalar_pkt_rope(
            pos,
            inv_temp,
            seed,
            batch,
            verify_mode,
            accept_len,
            df_batch,
            df_anchor_id,
            0,
            0,
        )
    }

    /// Upload GDN `(a_log_va, dt_bias_va)` pointer table in exact pass/layer execution order
    /// for single-launch verify commit (30 for 35B T=1, 54 for 35B T=3, 36 for Flash-Next 48L).
    fn upload_gdn_param_ptrs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        hdr: &ModelHeader,
        depth: usize,
        dst_va: u64,
    ) -> Result<u32, ExecError> {
        let wb = self.weights_va;
        let num_layers = hdr.num_layers as usize;
        let core_start = if depth > 1 { hdr.loop_adapter.core_start as usize } else { 0 };
        let core_end = if depth > 1 {
            (hdr.loop_adapter.core_end as usize).min(num_layers)
        } else {
            num_layers
        };
        let mut gdn_ptrs = [0u8; 64 * 16];
        let mut gi = 0usize;
        let mut push_gdn_ptr = |li: usize| {
            if !hdr.is_full_attn(li) && gi < 64 {
                let a_va = wb + hdr.layers[li].attn[5];
                let d_va = wb + hdr.layers[li].attn[6];
                gdn_ptrs[gi * 16..gi * 16 + 8].copy_from_slice(&a_va.to_le_bytes());
                gdn_ptrs[gi * 16 + 8..gi * 16 + 16].copy_from_slice(&d_va.to_le_bytes());
                gi += 1;
            }
        };
        for li in 0..core_start {
            push_gdn_ptr(li);
        }
        for _pass in 0..depth {
            for li in core_start..core_end {
                push_gdn_ptr(li);
            }
        }
        for li in core_end..num_layers {
            push_gdn_ptr(li);
        }
        self.rt.upload_vram_dma(bar0, bar1, dst_va, &gdn_ptrs[..gi * 16])?;
        Ok(gi as u32)
    }

    fn seed_probe_pairs_bf16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_va: u64,
        n_toks: u32,
        hidden_size: u32,
    ) -> Result<(), ExecError> {
        let tok_bytes = (hidden_size as usize) * 4; // 2 * H BF16s (embed + ple)
        let seed_toks = (n_toks as usize).min(32);
        let mut buf = [0u8; 16_384];
        let mut rng = 0x9E37_79B9u32;
        let total_seed_bytes = seed_toks * tok_bytes;
        let mut off = 0usize;
        while off < total_seed_bytes {
            let chunk = (total_seed_bytes - off).min(buf.len());
            let mut i = 0usize;
            while i + 1 < chunk {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                // Deterministic uniform [-0.5, +0.5] encoded as BF16
                let frac = ((rng >> 8) as f32) * (1.0 / 16_777_216.0) - 0.5;
                let bf16 = (frac.to_bits() >> 16) as u16;
                let le = bf16.to_le_bytes();
                buf[i] = le[0];
                buf[i + 1] = le[1];
                i += 2;
            }
            self.rt.upload_vram_dma(bar0, bar1, dst_va + off as u64, &buf[..chunk])?;
            off += chunk;
        }
        let mut filled = total_seed_bytes as u64;
        let total_bytes = (n_toks as u64) * (tok_bytes as u64);
        while filled < total_bytes {
            let copy_len = filled.min(total_bytes - filled);
            self.rt.copy_vram_dma_batch(bar0, bar1, &[(dst_va + filled, dst_va, copy_len)])?;
            filled += copy_len;
        }
        Ok(())
    }

    fn time_stage_probes(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        p: &StageProbes,
    ) -> Result<StageTimings, ExecError> {
        let run4 = |rt: &mut BlackwellRuntime, s: GraphSlice| -> Result<u64, ExecError> {
            let _ = rt.submit_slices_and_wait(bar0, bar1, &[s], 1_000_000_000)?;
            let dt = rt.submit_slices_and_wait(bar0, bar1, &[s, s, s, s], 4_000_000_000)?;
            Ok(dt / 4)
        };
        let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[p.init_res, p.hc], 1_000_000_000)?;
        let hc_ns = run4(&mut self.rt, p.hc)?;
        let gdn_ns = run4(&mut self.rt, p.gdn_base)?;
        let gdn_lora_ns = match p.gdn_lora {
            Some(s) => run4(&mut self.rt, s)?.saturating_sub(gdn_ns),
            None => 0,
        };
        let qsa_ns = run4(&mut self.rt, p.qsa)?;
        // Refresh HC output right before MoE so the router sees realistic non-zero activations.
        let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[p.init_res, p.hc], 1_000_000_000)?;
        let moe_ns = run4(&mut self.rt, p.moe_base)?;
        let moe_lora_ns = match p.moe_lora {
            Some(s) => run4(&mut self.rt, s)?.saturating_sub(moe_ns),
            None => 0,
        };
        let mixer_ns = match p.mixer {
            Some(s) => run4(&mut self.rt, s)?,
            None => 0,
        };
        let pf_sub = if let Some(ref sub) = p.pf_sub {
            let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[p.init_res, p.hc], 1_000_000_000)?;
            let gdn_in_proj_ns = run4(&mut self.rt, sub.gdn_in_proj)?;
            let gdn_conv_ns = run4(&mut self.rt, sub.gdn_conv)?;
            let gdn_prep_ns = run4(&mut self.rt, sub.gdn_prep)?;
            let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[sub.gdn_prep, sub.gdn_recur], 1_000_000_000)?;
            let prep_recur_ns = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[
                    sub.gdn_prep, sub.gdn_recur,
                    sub.gdn_prep, sub.gdn_recur,
                    sub.gdn_prep, sub.gdn_recur,
                    sub.gdn_prep, sub.gdn_recur,
                ],
                4_000_000_000,
            )? / 4;
            let gdn_recur_ns = prep_recur_ns.saturating_sub(gdn_prep_ns);
            let gdn_out_ns = run4(&mut self.rt, sub.gdn_out)?;
            let gdn_out_proj_ns = run4(&mut self.rt, sub.gdn_out_proj)?;
            let qsa_qkv_ns = run4(&mut self.rt, sub.qsa_qkv)?;
            let qsa_rope_kv_ns = run4(&mut self.rt, sub.qsa_rope_kv)?;
            let qsa_flash_ns = run4(&mut self.rt, sub.qsa_flash)?;
            let qsa_o_ns = run4(&mut self.rt, sub.qsa_o)?;
            Some(PfSubTimings {
                gdn_in_proj_ns,
                gdn_conv_ns,
                gdn_prep_ns,
                gdn_recur_ns,
                gdn_out_ns,
                gdn_out_proj_ns,
                qsa_qkv_ns,
                qsa_rope_kv_ns,
                qsa_flash_ns,
                qsa_o_ns,
            })
        } else {
            None
        };
        Ok(StageTimings {
            hc_ns,
            gdn_ns,
            qsa_ns,
            moe_ns,
            lora_ns: gdn_lora_ns.saturating_add(moe_lora_ns),
            mixer_ns,
            pf_sub,
        })
    }

    fn record_ver8_stage_probes(
        &mut self,
        hdr: &ModelHeader,
        gdn_li: usize,
        qsa_li: usize,
        loop_depth: usize,
    ) -> Result<Option<StageProbes>, ExecError> {
        if self.recorded_qmds + 200 > MAX_BATCH_QMDS {
            return Ok(None);
        }
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let h = hdr.hidden_size;
        let l_gdn = &hdr.layers[gdn_li];
        let l_qsa = &hdr.layers[qsa_li];
        let lora = if loop_depth > 1 { Self::lora_for_core(hdr, gdn_li) } else { None };
        let has_mixer = loop_depth > 1 && hdr.loop_adapter.num_mixers > 0;

        let s = self.begin_pdl_slice();
        self.push_k(
            KernelId::BInitResHc,
            [h.div_ceil(256), PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PBInitResHc {
                res_hc: sb + scratch::B_RES_HC,
                ple_emb: sb + scratch::B_PLE_EMB,
                pairs_bf16: sb + scratch::B_PAIRS_BF16,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        let init_res = self.end_pdl_slice(s)?;

        let s = self.begin_pdl_slice();
        self.record_b_hc_block(
            hdr,
            wb + l_gdn.mlp_hc_norm,
            wb + l_gdn.mlp_hc_down,
            wb + l_gdn.mlp_hc_up,
            Some(wb + l_gdn.mlp_hc_inject),
            sb + scratch::B_MOE_X_H16,
        )?;
        let hc = self.end_pdl_slice(s)?;

        let s = self.begin_pdl_slice();
        self.record_b_gdn_attn(hdr, l_gdn, 0, None)?;
        let gdn_base = self.end_pdl_slice(s)?;

        let gdn_lora = if lora.is_some() {
            let s = self.begin_pdl_slice();
            self.record_b_gdn_attn(hdr, l_gdn, 0, lora)?;
            Some(self.end_pdl_slice(s)?)
        } else {
            None
        };

        let s = self.begin_pdl_slice();
        self.record_b_qsa_attn(hdr, l_qsa, 0, None, false)?;
        let qsa = self.end_pdl_slice(s)?;

        let s = self.begin_pdl_slice();
        self.record_b_moe_block(hdr, BatchLayerKind::Prefill, l_gdn, None)?;
        let moe_base = self.end_pdl_slice(s)?;

        let moe_lora = if lora.is_some() {
            let s = self.begin_pdl_slice();
            self.record_b_moe_block(hdr, BatchLayerKind::Prefill, l_gdn, lora)?;
            Some(self.end_pdl_slice(s)?)
        } else {
            None
        };

        let mixer = if has_mixer {
            let s = self.begin_pdl_slice();
            self.record_loop_mixer(hdr, 0, 0, sb + scratch::B_RES_HC, true)?;
            Some(self.end_pdl_slice(s)?)
        } else {
            None
        };

        Ok(Some(StageProbes {
            init_res,
            hc,
            gdn_base,
            gdn_lora,
            qsa,
            moe_base,
            moe_lora,
            mixer,
            pf_sub: None,
        }))
    }

    fn record_pf_stage_probes(
        &mut self,
        hdr: &ModelHeader,
        gdn_li: usize,
        qsa_li: usize,
        loop_depth: usize,
    ) -> Result<Option<StageProbes>, ExecError> {
        if self.pf.cap == 0 || self.recorded_qmds + 250 > MAX_BATCH_QMDS {
            return Ok(None);
        }
        let wb = self.weights_va;
        let bp = self.scratch_va + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let h = hdr.hidden_size;
        let l_gdn = &hdr.layers[gdn_li];
        let l_qsa = &hdr.layers[qsa_li];
        let lora = if loop_depth > 1 { Self::lora_for_core(hdr, gdn_li) } else { None };
        let has_mixer = loop_depth > 1 && hdr.loop_adapter.num_mixers > 0;

        let s = self.begin_pdl_slice();
        self.push_k(
            KernelId::BInitResHc,
            [h.div_ceil(256), cap, 1],
            [256, 1, 1],
            &PBInitResHc {
                res_hc: pf.res_hc,
                ple_emb: pf.ple_emb,
                pairs_bf16: pf.pairs_bf16,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        let init_res = self.end_pdl_slice(s)?;

        let s = self.begin_pdl_slice();
        self.record_pf_large_hc(
            hdr,
            wb + l_gdn.mlp_hc_norm,
            wb + l_gdn.mlp_hc_down,
            wb + l_gdn.mlp_hc_up,
            wb + l_gdn.mlp_hc_inject,
            pf.moe_x_h16,
        )?;
        let hc = self.end_pdl_slice(s)?;

        let s = self.begin_pdl_slice();
        self.record_pf_large_gdn(hdr, l_gdn, 0, None)?;
        let gdn_base = self.end_pdl_slice(s)?;

        let gdn_lora = if lora.is_some() {
            let s = self.begin_pdl_slice();
            self.record_pf_large_gdn(hdr, l_gdn, 0, lora)?;
            Some(self.end_pdl_slice(s)?)
        } else {
            None
        };

        let s = self.begin_pdl_slice();
        self.record_pf_large_qsa(hdr, l_qsa, 0, None)?;
        let qsa = self.end_pdl_slice(s)?;

        let s = self.begin_pdl_slice();
        self.record_pf_large_moe(hdr, l_gdn, None)?;
        let moe_base = self.end_pdl_slice(s)?;

        let moe_lora = if lora.is_some() {
            let s = self.begin_pdl_slice();
            self.record_pf_large_moe(hdr, l_gdn, lora)?;
            Some(self.end_pdl_slice(s)?)
        } else {
            None
        };

        let mixer = if has_mixer {
            let s = self.begin_pdl_slice();
            self.record_pf_large_mixer(hdr, 0, 0)?;
            Some(self.end_pdl_slice(s)?)
        } else {
            None
        };

        let s = self.begin_pdl_slice();
        self.record_pf_large_gdn_in_proj(hdr, l_gdn, None)?;
        let gdn_in_proj = self.end_pdl_slice(s)?;
        let s = self.begin_pdl_slice();
        self.record_pf_large_gdn_conv(hdr, l_gdn, 0)?;
        let gdn_conv = self.end_pdl_slice(s)?;
        let s = self.begin_pdl_slice();
        self.record_pf_large_gdn_prep(hdr, l_gdn)?;
        let gdn_prep = self.end_pdl_slice(s)?;
        let s = self.begin_pdl_slice();
        self.record_pf_large_gdn_recur(hdr, 0)?;
        let gdn_recur = self.end_pdl_slice(s)?;
        let s = self.begin_pdl_slice();
        self.record_pf_large_gdn_out(hdr, l_gdn, false)?;
        let gdn_out = self.end_pdl_slice(s)?;
        let s = self.begin_pdl_slice();
        self.record_pf_large_gdn_out_proj(hdr, l_gdn, None)?;
        let gdn_out_proj = self.end_pdl_slice(s)?;

        let s = self.begin_pdl_slice();
        self.record_pf_large_qsa_qkv(hdr, l_qsa, None)?;
        let qsa_qkv = self.end_pdl_slice(s)?;
        let s = self.begin_pdl_slice();
        self.record_pf_large_qsa_rope_kv(hdr, l_qsa, 0)?;
        let qsa_rope_kv = self.end_pdl_slice(s)?;
        let s = self.begin_pdl_slice();
        self.record_pf_large_qsa_flash(hdr, 0)?;
        let qsa_flash = self.end_pdl_slice(s)?;
        let s = self.begin_pdl_slice();
        self.record_pf_large_qsa_o(hdr, l_qsa, None)?;
        let qsa_o = self.end_pdl_slice(s)?;

        Ok(Some(StageProbes {
            init_res,
            hc,
            gdn_base,
            gdn_lora,
            qsa,
            moe_base,
            moe_lora,
            mixer,
            pf_sub: Some(PfSubProbes {
                gdn_in_proj,
                gdn_conv,
                gdn_prep,
                gdn_recur,
                gdn_out,
                gdn_out_proj,
                qsa_qkv,
                qsa_rope_kv,
                qsa_flash,
                qsa_o,
            }),
        }))
    }

    /// Track B3: round every unique GDN layer's dense INT8 projections (`in_proj_qkv`, `in_proj_z`,
    /// `out_proj`) to NVFP4 (`4/6` block-16 MSE search) in-place on GPU before graph recording.
    /// Keeps GDN `in_proj_a`/`in_proj_b` in BF16 and all QSA layers in INT8.
    fn init_gdn_nvfp4(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        hdr: &ModelHeader,
    ) -> Result<(), ExecError> {
        let h = hdr.hidden_size;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_v_dim = hdr.gdn_v_dim();
        if !self.df_enabled || (h & 63) != 0 || (gdn_qkv & 63) != 0 || (gdn_v_dim & 63) != 0 {
            self.gdn_nvfp4_enabled = false;
            return Ok(());
        }
        let wb = self.weights_va;
        let tmp_va = self.df_va + df::GDN_SAVE_CONV_IN; // 68 MiB contiguous free scratch during finalize
        const TMP_CAP: u64 = 68 * 1024 * 1024;
        if !self.gdn_nvfp4_converted {
            let t0 = chaos::time::now_ns();
            let mut n_mats = 0u32;
            let num_layers = hdr.num_layers as usize;
            for li in 0..num_layers {
                if hdr.is_full_attn(li) {
                    continue;
                }
                let l = &hdr.layers[li];
                let mats: [(u64, u32, u32); 3] = [
                    (wb + l.attn[0], gdn_qkv, h),
                    (wb + l.attn[1], gdn_v_dim, h),
                    (wb + l.attn[8], h, gdn_v_dim),
                ];
                for (w_va, m, k) in mats {
                    let i8_body = (((m as u64) * (k as u64)) + 63) & !63;
                    let i8_len = i8_body + (m as u64) * 4;
                    if i8_len > TMP_CAP {
                        self.gdn_nvfp4_enabled = false;
                        return Ok(());
                    }
                    self.rt.copy_vram_dma_batch(bar0, bar1, &[(tmp_va, w_va, i8_len)])?;
                    self.rt.begin_compute_batch();
                    let qs = self.rt.begin_graph_slice();
                    self.push_k(
                        KernelId::QuantI8ToNvfp4,
                        [m, 1, 1],
                        [256, 1, 1],
                        &PQuantI8ToNvfp4 {
                            dst: w_va,
                            src: tmp_va,
                            m,
                            k,
                        },
                        true,
                    )?;
                    let qs_slice = self.rt.end_graph_slice(qs);
                    self.rt.sync_graphs_to_vram(bar0, bar1)?;
                    let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[qs_slice], 500_000_000)?;
                    n_mats += 1;
                }
            }
            self.gdn_nvfp4_converted = true;
            let dt_us = chaos::time::now_ns().saturating_sub(t0) / 1_000;
            kprintln!(
                "[q4]   GDN NVFP4: {} projections rounded INT8->NVFP4 (4/6 MSE) in {}us",
                n_mats,
                dt_us
            );
        }
        self.gdn_nvfp4_enabled = true;
        Ok(())
    }

    /// Handle `MsgType::ModelFinalize`: pre-record all hardware-chained `sm_120a` graphs into GDDR7.
    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        self.rt.flush_ce()?;
        self.df_ctx_pending_len = 0;
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        self.pdl_active = false;
        self.pdl_prev_slot = None;
        let sb = self.scratch_va;
        let db = self.df_va;
        let loop_depth = self.loop_depth as usize;
        let dual_t1 = loop_depth > 1;

        self.n_gdn_active =
            self.upload_gdn_param_ptrs(bar0, bar1, hdr, loop_depth, db + df::GDN_PARAM_PTRS)?;
        if dual_t1 {
            let _ = self.upload_gdn_param_ptrs(bar0, bar1, hdr, 1, db + df::GDN_PARAM_PTRS_T1)?;
        }

        let df = DfConfig::from_header(hdr);
        self.df_kv_heads = df.kv_heads;
        self.df_rope_inv_step = df.rope_inv_step;
        {
            let mut qsa_layers = [0usize; 64];
            let mut n_qsa_phys = 0usize;
            for li in 0..(hdr.num_layers as usize).min(64) {
                if hdr.is_full_attn(li) {
                    qsa_layers[n_qsa_phys] = li;
                    n_qsa_phys += 1;
                }
            }
            self.mid_qsa_layer = if n_qsa_phys > 0 {
                qsa_layers[n_qsa_phys / 2]
            } else {
                usize::MAX
            };
        }
        if self.df_enabled {
            self.init_df2_vocab_and_nvfp4(bar0, bar1, hdr, df)?;
        }
        self.init_lm_head_q2(bar0, bar1, hdr)?;
        self.init_gdn_nvfp4(bar0, bar1, hdr)?;

        self.rt.begin_compute_batch();
        // Stage 4A: Blackwell QMD v5.0 CWD_MEMBAR_TASK_CHASING_ENABLE + c[0x0] PREFETCH_PRE.
        self.rt.set_qmd_tuning(true, true);
        self.recorded_qmds = 0;

        // --- Slices 1-3: `decode_body`, `decode_head`, `prefill_batch` ---
        self.decode_body = self.record_body_slice(hdr, BodyKind::Decode, loop_depth)?;
        self.decode_head = self.record_decode_head(hdr)?;
        self.prefill_batch = self.record_body_slice(hdr, BodyKind::Prefill, loop_depth)?;

        // --- Slices 4-7: DFlash2 single-slot verify_head, verify_commit, df_commit, df_draft ---
        if self.df_enabled {
            self.verify_head = self.record_verify_head(hdr, df)?;
            self.verify_commit = self.record_verify_commit(hdr, df, false)?;
            self.df_commit = self.record_df_commit(hdr, df, None)?;
            self.df_draft = self.record_df_draft(hdr, df, DfDraftMode::Single)?;
        }

        // --- Optional Dual Fast T=1 Graphs (0 ms per-request switch alongside T=3!) ---
        if dual_t1 {
            self.decode_body_t1 = self.record_body_slice(hdr, BodyKind::Decode, 1)?;
            self.prefill_batch_t1 = self.record_body_slice(hdr, BodyKind::Prefill, 1)?;
            if self.df_enabled {
                self.verify_commit_t1 = self.record_verify_commit(hdr, df, true)?;
            }
            self.has_dual_t1 = true;
        } else {
            self.has_dual_t1 = false;
        }
        self.active_use_t1 = false;

        // --- Multi-Slot Continuous Batching + Multi-Slot DFlash2 Graphs ---
        self.mb_decode = self.record_body_slice(hdr, BodyKind::MultiBatch, loop_depth)?;
        if dual_t1 {
            self.mb_decode_t1 = self.record_body_slice(hdr, BodyKind::MultiBatch, 1)?;
        }
        self.mb_head = self.record_mb_head(hdr)?;
        if self.df_enabled {
            self.mb_verify_commit = self.record_mb_verify_commit(hdr, false)?;
            if dual_t1 {
                self.mb_verify_commit_t1 = self.record_mb_verify_commit(hdr, true)?;
            }
            self.mb_df_commit = self.record_df_commit(hdr, df, Some(sb + scratch::MB_DESC))?;
            self.mb_df_draft_b4 = self.record_df_draft(hdr, df, DfDraftMode::MultiBatch { k_blk: 4 })?;
            self.mb_df_draft_b8 = self.record_df_draft(hdr, df, DfDraftMode::MultiBatch { k_blk: 8 })?;
        }
        {
            let snap_start = self.rt.begin_graph_slice();
            self.push_k(
                KernelId::GdnSSnapFp8,
                [1024, 1, 1],
                [128, 1, 1],
                &PGdnSSnapFp8 {
                    desc: sb + scratch::GDN_SNAP_DESC,
                },
                true,
            )?;
            self.gdn_s_snap_slice = self.rt.end_graph_slice(snap_start);
        }
        if self.df_enabled {
            let hd_start = self.rt.begin_graph_slice();
            self.push_k(
                KernelId::DfHiDraftXfer,
                [df.kv_heads, 32 * 64, DF2_NUM_LAYERS as u32],
                [128, 1, 1],
                &PDfHiDraftXfer {
                    desc: db + df::HIDRAFT_DESC,
                },
                true,
            )?;
            self.hidraft_xfer_slice = self.rt.end_graph_slice(hd_start);
        }

        if self.pen_counts_va != 0 {
            let pen_start = self.rt.begin_graph_slice();
            self.push_k(
                KernelId::Q4PenUpdate,
                [64, 1, 1],
                [256, 1, 1],
                &PQ4PenUpdate {
                    pen_counts: self.pen_counts_va,
                    mode_ptr: sb + scratch::SCALAR_PEN_UPD_MODE,
                    slot_ptr: sb + scratch::SCALAR_PEN_UPD_SLOT,
                    cnt_ptr: sb + scratch::SCALAR_PEN_UPD_CNT,
                    toks_ptr: sb + scratch::SCALAR_PEN_UPD_TOKS,
                    vocab_size: hdr.vocab_size,
                    slot_stride: self.pen_slot_stride as u32,
                },
                true,
            )?;
            self.pen_update_slice = self.rt.end_graph_slice(pen_start);
        }

        // --- High-Throughput Tensor Core Large-Batch Prefill Graphs (B <= pf.cap, T=loop_depth + optional dual T=1) ---
        if self.pf.cap > 0 {
            self.record_pf_large_graphs(hdr, df, loop_depth, dual_t1)?;
        }

        // --- Ring-0 27-layer Qwen4-VL Vision Encoder (`vit_body`, 196 SKED-chained QMDs) ---
        if self.vis_enabled {
            self.vit_body = self.record_vit_body()?;
        }

        // --- Zero-overhead boot-only per-stage GPU micro-profiler probes (not stored on self) ---
        let num_layers = hdr.num_layers as usize;
        let core_start = if loop_depth > 1 { hdr.loop_adapter.core_start as usize } else { 0 };
        let core_end = if loop_depth > 1 {
            (hdr.loop_adapter.core_end as usize).min(num_layers)
        } else {
            num_layers
        };
        let probe_gdn_li = (core_start..core_end)
            .find(|&li| !hdr.is_full_attn(li) && Self::lora_for_core(&hdr, li).is_some())
            .or_else(|| (0..num_layers).find(|&li| !hdr.is_full_attn(li)))
            .unwrap_or(0);
        let probe_qsa_li = (core_start..core_end)
            .find(|&li| hdr.is_full_attn(li))
            .or_else(|| (0..num_layers).find(|&li| hdr.is_full_attn(li)))
            .unwrap_or(0);
        let ver8_probes = self.record_ver8_stage_probes(&hdr, probe_gdn_li, probe_qsa_li, loop_depth)?;
        let pf_probes = self.record_pf_stage_probes(&hdr, probe_gdn_li, probe_qsa_li, loop_depth)?;

        let qmd_count = self.recorded_qmds;

        // Sync all QMD + CB0 descriptors ONCE into GDDR7 VRAM!
        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;

        // Warmup + exact GPU timing summary (temporarily allocate slot-0 KV blocks for boot probes).
        self.ensure_slot_kv_writable(bar0, bar1, 0, 0, self.pf.cap.max(32), false)?;
        let pkt = Self::make_scalar_pkt(0, 0.0, 1, 16, 0, 1, 1, 0);
        self.rt.upload_vram_dma(bar0, bar1, sb + scratch::SCALARS, &pkt)?;
        let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.decode_head], 500_000_000)?;
        let dt_both = self.rt.submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.decode_head], 500_000_000)?;
        let dt_pf16 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.prefill_batch], 2_000_000_000)?;
        let mut dt_vb = 0u64;
        let mut dt_vh = 0u64;
        let mut dt_vc = 0u64;
        let mut dt_df = 0u64;
        if self.df_enabled {
            let pkt8 = Self::make_scalar_pkt(0, 0.0, 1, 8, 1, 4, 4, 0);
            self.rt.upload_vram_dma(bar0, bar1, sb + scratch::SCALARS, &pkt8)?;
            dt_vb = self.rt.submit_slices_and_wait(bar0, bar1, &[self.prefill_batch], 2_000_000_000)?;
            dt_vh = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify_head], 2_000_000_000)?;
            dt_vc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify_commit], 500_000_000)?;
            dt_df = self.rt.submit_slices_and_wait(bar0, bar1, &[self.df_draft], 500_000_000)?;
        }
        let mut dt_t1_dec = 0u64;
        let mut dt_t1_vb = 0u64;
        if self.has_dual_t1 {
            let pkt1 = Self::make_scalar_pkt(0, 0.0, 1, 8, 1, 4, 4, 0);
            self.rt.upload_vram_dma(bar0, bar1, sb + scratch::SCALARS, &pkt1)?;
            dt_t1_dec = self.rt.submit_slices_and_wait(bar0, bar1, &[self.decode_body_t1, self.decode_head], 500_000_000)?;
            dt_t1_vb = self.rt.submit_slices_and_wait(bar0, bar1, &[self.prefill_batch_t1], 2_000_000_000)?;
        }
        let ver8_breakdown = if let Some(ref probes) = ver8_probes {
            self.seed_probe_pairs_bf16(bar0, bar1, sb + scratch::B_PAIRS_BF16, 8, hdr.hidden_size)?;
            let pkt8 = Self::make_scalar_pkt(0, 0.0, 1, 8, u32::from(self.df_enabled), 4, 4, 0);
            self.rt.upload_vram_dma(bar0, bar1, sb + scratch::SCALARS, &pkt8)?;
            Some(self.time_stage_probes(bar0, bar1, probes)?)
        } else {
            None
        };
        let mut dt_pf_large = 0u64;
        let mut pf_breakdown = None;
        if self.pf.cap > 0 {
            let mut desc = MbBatchDesc {
                batch_size: 1,
                tokens_per_lane: self.pf.cap,
                verify_mode: 0,
                ..Default::default()
            };
            self.active_slots[0].fill_mb_lane(&mut desc, 0, self.pf.cap, self.kv_pool_va);
            let pkt_pf = Self::make_scalar_pkt(0, 0.0, 1, self.pf.cap, 0, 0, self.pf.cap, 0);
            self.rt.upload_vram_dma_batch(
                bar0,
                bar1,
                &[
                    (sb + scratch::SCALARS, &pkt_pf),
                    (sb + scratch::MB_DESC, param_bytes(&desc)),
                ],
            )?;
            dt_pf_large = self.rt.submit_slices_and_wait(bar0, bar1, &[self.pf_large_body], 4_000_000_000)?;
            if let Some(ref probes) = pf_probes {
                self.seed_probe_pairs_bf16(bar0, bar1, self.pf.pairs_bf16, self.pf.cap, hdr.hidden_size)?;
                pf_breakdown = Some(self.time_stage_probes(bar0, bar1, probes)?);
            }
        }
        self.rt.memset_vram_dma(bar0, bar1, self.gdn_s_va, self.gdn_s_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, self.gdn_conv_va, self.gdn_conv_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, self.ple_conv_va, self.ple_conv_bytes, 0)?;
        self.kv_pool.release_active_slot(0);
        if self.pf.cap > 0 {
            kprintln!(
                "[q4]   GPU profile (TC prefill B={}): {}us ({} tok/s)",
                self.pf.cap,
                dt_pf_large / 1000,
                if dt_pf_large > 0 { (self.pf.cap as u64) * 1_000_000_000 / dt_pf_large } else { 0 },
            );
        }
        if let Some(b) = ver8_breakdown {
            kprintln!(
                "[q4]   GPU breakdown (ver8 1L):     hc={}us gdn={}us qsa={}us moe={}us lora={}us mixer={}us",
                b.hc_ns / 1000,
                b.gdn_ns / 1000,
                b.qsa_ns / 1000,
                b.moe_ns / 1000,
                b.lora_ns / 1000,
                b.mixer_ns / 1000,
            );
        }
        if let Some(b) = pf_breakdown {
            kprintln!(
                "[q4]   GPU breakdown (pf_large 1L): hc={}us gdn={}us qsa={}us moe={}us lora={}us mixer={}us",
                b.hc_ns / 1000,
                b.gdn_ns / 1000,
                b.qsa_ns / 1000,
                b.moe_ns / 1000,
                b.lora_ns / 1000,
                b.mixer_ns / 1000,
            );
            if let Some(sub) = b.pf_sub {
                kprintln!(
                    "[q4]   GPU breakdown (pf_large GDN): in_proj={}us conv={}us prep={}us recur={}us out={}us out_proj={}us",
                    sub.gdn_in_proj_ns / 1000,
                    sub.gdn_conv_ns / 1000,
                    sub.gdn_prep_ns / 1000,
                    sub.gdn_recur_ns / 1000,
                    sub.gdn_out_ns / 1000,
                    sub.gdn_out_proj_ns / 1000,
                );
                kprintln!(
                    "[q4]   GPU breakdown (pf_large QSA): proj={}us (qkv={}us o={}us) rope_kv={}us flash={}us",
                    (sub.qsa_qkv_ns + sub.qsa_o_ns) / 1000,
                    sub.qsa_qkv_ns / 1000,
                    sub.qsa_o_ns / 1000,
                    sub.qsa_rope_kv_ns / 1000,
                    sub.qsa_flash_ns / 1000,
                );
            }
        }

        if self.vis_enabled {
            let mut vsc = [0u8; 16];
            vsc[0..4].copy_from_slice(&1024u32.to_le_bytes());
            vsc[4..8].copy_from_slice(&256u32.to_le_bytes());
            vsc[8..12].copy_from_slice(&32u32.to_le_bytes());
            vsc[12..16].copy_from_slice(&32u32.to_le_bytes());
            self.rt
                .upload_vram_dma(bar0, bar1, self.vis_scratch_va + vis::SCALARS, &vsc)?;
            let dt_vis = self
                .rt
                .submit_slices_and_wait(bar0, bar1, &[self.vit_body], 4_000_000_000)?;
            kprintln!(
                "[q4]   GPU profile (Ring-0 ViT 512x512 N=1024->256 tok): {}us ({}.{} ms)",
                dt_vis / 1000,
                dt_vis / 1_000_000,
                (dt_vis % 1_000_000) / 100_000,
            );
        }

        kprintln!(
            "[q4]   pre-recorded Qwen4+DF2 graphs: {} sm_120a QMDs (SKED-chained, df2={}, loop_T={}, dual_t1={}, gdn_slots={})",
            qmd_count,
            self.df_enabled,
            self.loop_depth,
            self.has_dual_t1,
            self.n_gdn_active,
        );
        kprintln!(
            "[q4]   GPU profile (T={}): dec1={}us ({} tok/s) | pf16={}us | ver8={}+{}us + commit={}us | df2_draft={}us",
            self.loop_depth,
            dt_both / 1000,
            if dt_both > 0 { 1_000_000_000 / dt_both } else { 0 },
            dt_pf16 / 1000,
            dt_vb / 1000,
            dt_vh / 1000,
            dt_vc / 1000,
            dt_df / 1000,
        );
        if self.has_dual_t1 {
            kprintln!(
                "[q4]   GPU profile (T=1 dual): dec1={}us ({} tok/s) | ver8={}us",
                dt_t1_dec / 1000,
                if dt_t1_dec > 0 { 1_000_000_000 / dt_t1_dec } else { 0 },
                dt_t1_vb / 1000,
            );
        }
        Ok(qmd_count)
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}
