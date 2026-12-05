//! Bare-metal Ring-0 `Qwen4-35B-A3B-NVFP4` inference runner on `BlackwellRuntime`.
//!
//! Pre-records SKED hardware-chained (`DEPENDENT_QMD0`) GDDR7-resident [`GraphSlice`]
//! segments for both stock `T=1` (40 layers) and `Looped-Qwen4` `T=3` (72 effective
//! layers), plus `DFlash2` block speculative drafting and exact Gumbel-max verification.

use core::mem::size_of;

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::{BlackwellRuntime, GraphSlice};
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::format::{DF2_NUM_LAYERS, LOOP_MAX_PASSES, LayerOffsets, ModelHeader};
use inference::kernels::{
    KernelBundle, KernelId, KernelMeta, MAX_BATCH_SLOTS, MbBatchDesc, NUM_KERNELS,
    PREFILL_MAX_BATCH, PBArgmaxS1, PBArgmaxS2, PBBf16Gemm, PBBf16GemmHcCombine, PBGdnConvSilu,
    PBGdnDeltaRule, PBGdnInProj, PBHcDownInject, PBHcNorm, PBHcUpMix, PBI8Gemm, PBInitResHc,
    PBMoeGroupExperts, PBMoeNvfp4DownHc, PBMoeNvfp4GateUp, PBMoeReduceHc, PBMoeRouterTopk8,
    PBPleFused, PBQsaGqaPrefill, PBQsaQkRopeCache, PBQsaQkvProj, PBQuantI8, PBSharedGateUpSilu,
    PBTapCopy, PBf16Matvec, PBf16MatvecHcCombine, PBf16ToF32, PDfConv2PostAdd, PDfConv2PreQuant,
    PDfInitBlock, PDfQkRopeRing, PDfRmsNormQuant, PDfSelectPath, PDfSwigluQuant, PDfTop16Stage1,
    PDfTop16Stage2, PDfWindowGqa, PGdnCommitConvAll, PGdnCommitSAll, PGdnConvSilu, PGdnDeltaRule,
    PGdnInProj, PHcDownInject, PHcNorm, PHcUpMix, PI8Matvec, PInitResHc, PLoopCopyHc,
    PLoopEntryFinish, PLoopEntryPrep, PLoopMixerFinish, PLoopMixerPrep, PMbArgmaxS1,
    PMbGdnConvSilu, PMbGdnDeltaRule, PMbPleFused, PMbQsaGqaDecode, PMbQsaQkRopeCache,
    PMoeNvfp4DownHc, PMoeNvfp4GateUp, PMoeRouterTopk8, PPleCommitConv, PPleFused, PQsaGqaDecode,
    PQsaQkRopeCache, PQsaQkvProj, PSampleStage1, PSampleStage2, PSharedGateUpSilu, df, param_bytes,
    scratch,
};

/// NVFP4 QSA KV cache row stride per `(kv_head, token)` for `head_dim=256`:
/// 128 B packed `e2m1x2` + 32 B FP16 block scales (16 blocks of 16 elements) = 160 B (3.2x smaller than BF16).
pub const KV_NVFP4_ROW_BYTES: u64 = 160;
/// Default KV cache capacity in tokens (131,072 = 128K context -> 1,440 MiB NVFP4 across 18 QSA slots).
pub const DEFAULT_MAX_SEQ_LEN: u32 = 131_072;
/// Maximum prefix length stored per GDDR7 prefix-cache checkpoint slot (32K -> 360 MiB KV + 124 MiB GDN/DF2).
pub const PREFIX_SLOT_MAX_SEQ: u32 = 32_768;
/// Maximum KV capacity for extra concurrent batch slots `1..MAX_BATCH_SLOTS` (32K NVFP4 = 360 MiB/slot).
pub const BATCH_SLOT_MAX_SEQ: u32 = 32_768;
/// Maximum GDDR7 VRAM prefix-cache checkpoint slots allocated from spare VRAM.
pub const MAX_PREFIX_SLOTS: usize = 16;

#[derive(Debug, Clone, Copy, Default)]
struct ActiveSlot {
    gdn_s_va: u64,
    gdn_conv_va: u64,
    ple_conv_va: u64,
    k_cache_va: u64,
    v_cache_va: u64,
    max_seq: u32,
    pos: u32,
    inv_temp: f32,
    rng_seed: u64,
    use_t1: bool,
    allocated: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct PrefixSlot {
    gdn_s_va: u64,
    gdn_conv_va: u64,
    ple_conv_va: u64,
    df_k_ring_va: u64,
    df_v_ring_va: u64,
    k_cache_va: u64,
    v_cache_va: u64,
    saved_pos: u32,
    use_t1: bool,
    valid: bool,
}

/// Static BSS storage for `ModelHeader` (~9.5 KiB) so we never touch the Ring-0 stack.
#[repr(C, align(8))]
struct HeaderStorage([u8; size_of::<ModelHeader>()]);
static mut HEADER_BUF: HeaderStorage = HeaderStorage([0u8; size_of::<ModelHeader>()]);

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
    k_cache_va: u64,
    v_cache_va: u64,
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
    loop_depth: u32,
    n_gdn_active: u32,

    prefix_slots: [PrefixSlot; MAX_PREFIX_SLOTS],
    num_prefix_slots: usize,
    prefix_max_seq: u32,

    active_slots: [ActiveSlot; MAX_BATCH_SLOTS],
    num_active_slots: usize,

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
    has_dual_t1: bool,
    active_use_t1: bool,
    df_commit: GraphSlice,
    df_draft: GraphSlice,
    graph_ready: bool,

    // Active session sampling parameters
    pos: u32,
    inv_temp: f32,
    rng_seed: u64,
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
        let bundle = KernelBundle::parse(kernel_bundle_bytes).ok_or(ExecError::MissingStaticInfo)?;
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
            k_cache_va: 0,
            v_cache_va: 0,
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
            loop_depth: 1,
            n_gdn_active: 0,
            prefix_slots: [PrefixSlot::default(); MAX_PREFIX_SLOTS],
            num_prefix_slots: 0,
            prefix_max_seq: PREFIX_SLOT_MAX_SEQ,
            active_slots: [ActiveSlot::default(); MAX_BATCH_SLOTS],
            num_active_slots: 0,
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
            has_dual_t1: false,
            active_use_t1: false,
            df_commit: GraphSlice::default(),
            df_draft: GraphSlice::default(),
            graph_ready: false,
            pos: 0,
            inv_temp: 0.0,
            rng_seed: 1,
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
    /// GDN recurrent/conv states, PLE conv state, and QSA KV caches in GDDR7.
    pub fn init_model(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        hdr_bytes: &[u8],
        requested_max_seq: u32,
        requested_loop_depth: u32,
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

        let max_seq = if (256..=524_288).contains(&requested_max_seq) {
            requested_max_seq
        } else {
            DEFAULT_MAX_SEQ_LEN
        };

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
            let kv_bytes = n_qsa * kv_heads * (max_seq as u64) * kv_tok_bytes;
            let (_, k_cache_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)?;
            let (_, v_cache_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)?;

            let df_ring_layer_stride = hdr.df2_ring_layer_stride();
            let df_ring_bytes = (DF2_NUM_LAYERS as u64) * df_ring_layer_stride;
            let df_ring_aligned = (df_ring_bytes + 0xF_FFFF) & !0xF_FFFF;
            let df_arena_bytes = df::RING_BASE + 2 * df_ring_aligned;
            let (_, df_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, df_arena_bytes, 2 * 1024 * 1024)?;
            let df_k_ring_va = df_va + df::RING_BASE;
            let df_v_ring_va = df_k_ring_va + df_ring_aligned;

            // Active concurrent sequence slot 0 aliases the primary buffers (full max_seq).
            self.active_slots[0] = ActiveSlot {
                gdn_s_va,
                gdn_conv_va,
                ple_conv_va,
                k_cache_va,
                v_cache_va,
                max_seq,
                pos: 0,
                inv_temp: 0.0,
                rng_seed: 1,
                use_t1: false,
                allocated: true,
            };
            let align2m = |x: u64| (x + (2 * 1024 * 1024 - 1)) & !(2 * 1024 * 1024 - 1);
            // Allocate extra concurrent active batch slots 1..MAX_BATCH_SLOTS (32K NVFP4 KV each).
            let batch_max_seq = max_seq.min(BATCH_SLOT_MAX_SEQ);
            let batch_kv_bytes = n_qsa * kv_heads * (batch_max_seq as u64) * kv_tok_bytes;
            let batch_slot_est = align2m(gdn_s_bytes)
                + align2m(gdn_conv_bytes)
                + align2m(ple_conv_bytes)
                + align2m(batch_kv_bytes) * 2;
            let batch_reserve: u64 = 1024 * 1024 * 1024;
            let mut n_active = 1usize;
            while n_active < MAX_BATCH_SLOTS
                && self.rt.free_vram_bytes() >= batch_slot_est.saturating_add(batch_reserve)
            {
                let (_, b_gdn_s) =
                    self.rt.alloc_vram_mapped_deferred(bar0, gdn_s_bytes, 2 * 1024 * 1024)?;
                let (_, b_gdn_conv) =
                    self.rt.alloc_vram_mapped_deferred(bar0, gdn_conv_bytes, 2 * 1024 * 1024)?;
                let (_, b_ple_conv) =
                    self.rt.alloc_vram_mapped_deferred(bar0, ple_conv_bytes, 0x1000)?;
                let (_, b_k) =
                    self.rt.alloc_vram_mapped_deferred(bar0, batch_kv_bytes, 2 * 1024 * 1024)?;
                let (_, b_v) =
                    self.rt.alloc_vram_mapped_deferred(bar0, batch_kv_bytes, 2 * 1024 * 1024)?;
                self.active_slots[n_active] = ActiveSlot {
                    gdn_s_va: b_gdn_s,
                    gdn_conv_va: b_gdn_conv,
                    ple_conv_va: b_ple_conv,
                    k_cache_va: b_k,
                    v_cache_va: b_v,
                    max_seq: batch_max_seq,
                    pos: 0,
                    inv_temp: 0.0,
                    rng_seed: 1,
                    use_t1: false,
                    allocated: true,
                };
                n_active += 1;
            }
            self.num_active_slots = n_active;

            // Allocate GDDR7 prefix-cache checkpoint slots from remaining spare VRAM (leaving >= 1 GiB headroom).
            let prefix_max_seq = max_seq.min(PREFIX_SLOT_MAX_SEQ);
            let slot_kv_bytes = n_qsa * kv_heads * (prefix_max_seq as u64) * kv_tok_bytes;
            let slot_est = align2m(gdn_s_bytes)
                + align2m(gdn_conv_bytes)
                + align2m(ple_conv_bytes)
                + align2m(df_ring_bytes) * 2
                + align2m(slot_kv_bytes) * 2;
            let reserve_bytes: u64 = 1024 * 1024 * 1024;
            let mut allocated_slots = 0usize;
            while allocated_slots < MAX_PREFIX_SLOTS
                && self.rt.free_vram_bytes() >= slot_est.saturating_add(reserve_bytes)
            {
                let (_, s_gdn_s) =
                    self.rt.alloc_vram_mapped_deferred(bar0, gdn_s_bytes, 2 * 1024 * 1024)?;
                let (_, s_gdn_conv) =
                    self.rt.alloc_vram_mapped_deferred(bar0, gdn_conv_bytes, 2 * 1024 * 1024)?;
                let (_, s_ple_conv) =
                    self.rt.alloc_vram_mapped_deferred(bar0, ple_conv_bytes, 0x1000)?;
                let (_, s_df_k) =
                    self.rt.alloc_vram_mapped_deferred(bar0, df_ring_bytes, 2 * 1024 * 1024)?;
                let (_, s_df_v) =
                    self.rt.alloc_vram_mapped_deferred(bar0, df_ring_bytes, 2 * 1024 * 1024)?;
                let (_, s_k) =
                    self.rt.alloc_vram_mapped_deferred(bar0, slot_kv_bytes, 2 * 1024 * 1024)?;
                let (_, s_v) =
                    self.rt.alloc_vram_mapped_deferred(bar0, slot_kv_bytes, 2 * 1024 * 1024)?;
                self.prefix_slots[allocated_slots] = PrefixSlot {
                    gdn_s_va: s_gdn_s,
                    gdn_conv_va: s_gdn_conv,
                    ple_conv_va: s_ple_conv,
                    df_k_ring_va: s_df_k,
                    df_v_ring_va: s_df_v,
                    k_cache_va: s_k,
                    v_cache_va: s_v,
                    saved_pos: 0,
                    use_t1: false,
                    valid: false,
                };
                allocated_slots += 1;
            }
            self.num_prefix_slots = allocated_slots;
            self.prefix_max_seq = prefix_max_seq;

            self.rt.flush_mmu(bar0)?;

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
            self.k_cache_va = k_cache_va;
            self.v_cache_va = v_cache_va;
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

            kprintln!(
                "[q4]   VRAM mapped ({}L/H={}/{}E/K={}): weights={} MiB @ {:#x} | GDN({} slots)={} MiB | KV({} slots, {} tok)={} MiB | DF2={} MiB | BatchSlots={} | PrefixCache={} slots ({} MiB free) (df2={} loop_T={}/{})",
                hdr.num_layers,
                hdr.hidden_size,
                hdr.num_experts,
                hdr.num_experts_per_tok,
                w_bytes / (1024 * 1024),
                weights_va,
                n_gdn,
                (gdn_s_bytes + gdn_conv_bytes) / (1024 * 1024),
                n_qsa,
                max_seq,
                (kv_bytes * 2) / (1024 * 1024),
                df_arena_bytes / (1024 * 1024),
                n_active,
                allocated_slots,
                self.rt.free_vram_bytes() / (1024 * 1024),
                hdr.dflash2.present != 0,
                active_loop_depth,
                max_supported_passes,
            );
        }

        self.header = Some(hdr);
        self.df_enabled = hdr.dflash2.present != 0;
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
        self.rt.upload_vram_dma(bar0, bar1, self.weights_va + vram_off, bytes)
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
        let _ = self.rt.push_kernel(
            self.kernel_vas[idx],
            grid,
            block,
            meta.regs,
            meta.smem_bytes,
            meta.barriers,
            param_bytes(params),
            wait_after,
        )?;
        Ok(())
    }

    #[inline]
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

    fn record_hc_block(
        &mut self,
        hdr: &ModelHeader,
        w_norm: u64,
        w_down: u64,
        w_up: u64,
        w_inject: Option<u64>,
    ) -> Result<usize, ExecError> {
        let sb = self.scratch_va;
        let h = hdr.hidden_size;
        let hc_lo = hdr.hc_lowrank;
        self.push_k(
            KernelId::HcNorm,
            [4, 1, 1],
            [512, 1, 1],
            &PHcNorm {
                x_norm: sb + scratch::X_NORM,
                x_norm_i8: sb + scratch::X_NORM_I8,
                x_norm_sc: sb + scratch::X_NORM_SC,
                res_hc: sb + scratch::RES_HC,
                w_bf16: w_norm,
                hidden_size: h,
            },
            true,
        )?;
        let (grid_down, w_inj_va) = match w_inject {
            Some(v) => (hc_lo + 4, v),
            None => (hc_lo, w_down),
        };
        self.push_k(
            KernelId::HcDownInject,
            [grid_down, 1, 1],
            [256, 1, 1],
            &PHcDownInject {
                lo_out: sb + scratch::HC_LO,
                inject_out: sb + scratch::HC_INJECT,
                w_down,
                w_inject: w_inj_va,
                x_norm: sb + scratch::X_NORM,
                x_norm_i8: sb + scratch::X_NORM_I8,
                x_norm_sc: sb + scratch::X_NORM_SC,
                hidden_size: h,
                hc_lowrank: hc_lo,
            },
            true,
        )?;
        self.push_k(
            KernelId::HcUpMix,
            [h / 16, 1, 1],
            [256, 1, 1],
            &PHcUpMix {
                cur: sb + scratch::CUR,
                cur_i8: sb + scratch::CUR_I8,
                cur_sc: sb + scratch::CUR_SC,
                w_up,
                lo: sb + scratch::HC_LO,
                x_norm: sb + scratch::X_NORM,
                hidden_size: h,
                hc_lowrank: hc_lo,
            },
            true,
        )?;
        Ok(3)
    }

    fn record_gdn_attn(&mut self, hdr: &ModelHeader, l: &LayerOffsets, gdn_idx: u64) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let h = hdr.hidden_size;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_v_dim = hdr.gdn_v_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let total_in_rows = gdn_qkv + gdn_v_dim + 2 * gdn_v_heads;
        self.push_k(
            KernelId::GdnInProj,
            [total_in_rows.div_ceil(4), 1, 1],
            [128, 1, 1],
            &PGdnInProj {
                out_qkv: sb + scratch::QKV,
                out_z: sb + scratch::Z_BUF,
                out_a: sb + scratch::A_BUF,
                out_b: sb + scratch::B_BUF,
                w_qkv: wb + l.attn[0],
                w_z: wb + l.attn[1],
                w_a: wb + l.attn[2],
                w_b: wb + l.attn[3],
                x: sb + scratch::CUR,
                x_i8: sb + scratch::CUR_I8,
                x_sc_ptr: sb + scratch::CUR_SC,
                hidden_size: h,
                gdn_qkv,
                gdn_v_dim,
                gdn_v_heads,
            },
            true,
        )?;
        let layer_conv_va = self.gdn_conv_va + gdn_idx * self.gdn_layer_conv_bytes;
        let layer_s_va = self.gdn_s_va + gdn_idx * self.gdn_layer_s_bytes;
        self.push_k(
            KernelId::GdnConvSilu,
            [gdn_qkv.div_ceil(256), 1, 1],
            [256, 1, 1],
            &PGdnConvSilu {
                qkv: sb + scratch::QKV,
                conv_w: wb + l.attn[4],
                conv_state: layer_conv_va,
                gdn_qkv,
            },
            true,
        )?;
        self.push_k(
            KernelId::GdnDeltaRule,
            [gdn_v_heads, 1, 1],
            [128, 1, 1],
            &PGdnDeltaRule {
                out_i8: sb + scratch::ATTN_MID_I8,
                out_sc: sb + scratch::ATTN_MID_SC,
                qkv: sb + scratch::QKV,
                z: sb + scratch::Z_BUF,
                a_in: sb + scratch::A_BUF,
                b_in: sb + scratch::B_BUF,
                a_log: wb + l.attn[5],
                dt_bias: wb + l.attn[6],
                norm_w: wb + l.attn[7],
                state_s: layer_s_va,
                gdn_k_heads,
                gdn_v_heads,
            },
            true,
        )?;
        self.push_k(
            KernelId::Bf16MatvecHcCombine,
            [h / 4, 1, 1],
            [128, 1, 1],
            &PBf16MatvecHcCombine {
                res_hc: sb + scratch::RES_HC,
                w: wb + l.attn[8],
                x_i8: sb + scratch::ATTN_MID_I8,
                x_scales: sb + scratch::ATTN_MID_SC,
                inject: sb + scratch::HC_INJECT,
                k: gdn_v_dim,
                head_shift: 7,
                hidden_size: h,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_qsa_attn(&mut self, hdr: &ModelHeader, l: &LayerOffsets, qsa_idx: u64) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let h = hdr.hidden_size;
        let q_heads = hdr.num_attn_heads;
        let kv_heads = hdr.num_kv_heads;
        let q_dim = hdr.qsa_q_dim();
        let q_rows = q_dim * 2;
        let kv_rows = hdr.qsa_kv_dim();
        let max_seq = self.max_seq_len;
        let kv_layer_stride = (kv_heads as u64) * (max_seq as u64) * (self.kv_token_bytes as u64);
        let layer_k_va = self.k_cache_va + qsa_idx * kv_layer_stride;
        let layer_v_va = self.v_cache_va + qsa_idx * kv_layer_stride;

        self.push_k(
            KernelId::QsaQkvProj,
            [(q_rows + 2 * kv_rows).div_ceil(4), 1, 1],
            [128, 1, 1],
            &PQsaQkvProj {
                out_q: sb + scratch::QKV,
                out_k: sb + scratch::QSA_K_RAW,
                out_v: sb + scratch::QSA_V_RAW,
                w_q: wb + l.attn[0],
                w_k: wb + l.attn[1],
                w_v: wb + l.attn[2],
                x_i8: sb + scratch::CUR_I8,
                x_sc_ptr: sb + scratch::CUR_SC,
                hidden_size: h,
                q_rows,
                kv_rows,
            },
            true,
        )?;
        self.push_k(
            KernelId::QsaQkRopeCache,
            [q_heads + kv_heads, 1, 1],
            [256, 1, 1],
            &PQsaQkRopeCache {
                q_out: sb + scratch::Z_BUF,
                gate_out: sb + scratch::QSA_GATE,
                k_cache: layer_k_va,
                v_cache: layer_v_va,
                q_gate_raw: sb + scratch::QKV,
                k_raw: sb + scratch::QSA_K_RAW,
                v_raw: sb + scratch::QSA_V_RAW,
                q_norm_w: wb + l.attn[4],
                k_norm_w: wb + l.attn[5],
                pos_ptr: sb + scratch::SCALAR_POS,
                max_seq_len: max_seq,
                q_heads,
            },
            true,
        )?;
        self.push_k(
            KernelId::QsaGqaDecode,
            [q_heads, 1, 1],
            [256, 1, 1],
            &PQsaGqaDecode {
                attn_out_i8: sb + scratch::ATTN_MID_I8,
                attn_out_sc: sb + scratch::ATTN_MID_SC,
                q: sb + scratch::Z_BUF,
                gate: sb + scratch::QSA_GATE,
                k_cache: layer_k_va,
                v_cache: layer_v_va,
                pos_ptr: sb + scratch::SCALAR_POS,
                max_seq_len: max_seq,
                q_per_kv: hdr.qsa_q_per_kv(),
            },
            true,
        )?;
        self.push_k(
            KernelId::Bf16MatvecHcCombine,
            [h / 4, 1, 1],
            [128, 1, 1],
            &PBf16MatvecHcCombine {
                res_hc: sb + scratch::RES_HC,
                w: wb + l.attn[3],
                x_i8: sb + scratch::ATTN_MID_I8,
                x_scales: sb + scratch::ATTN_MID_SC,
                inject: sb + scratch::HC_INJECT,
                k: q_dim,
                head_shift: 8,
                hidden_size: h,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_moe_block(&mut self, hdr: &ModelHeader, l: &LayerOffsets) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let h = hdr.hidden_size;
        let num_experts = hdr.num_experts;
        let top_k = hdr.num_experts_per_tok;
        let moe_inter = hdr.moe_intermediate_size;
        let shared_inter = hdr.shared_intermediate_size;

        // 1. BF16 router logits + fused INT8 shared gate/up/quant run concurrently (1 WFI)!
        self.push_matvec(sb + scratch::ROUTER_LOGITS, wb + l.router, sb + scratch::CUR, num_experts, h, 1.0, 0, false)?;
        self.push_k(
            KernelId::SharedGateUpSilu,
            [shared_inter / 16 + 1, 1, 1],
            [256, 1, 1],
            &PSharedGateUpSilu {
                out_mid_i8: sb + scratch::SH_MID_I8,
                out_mid_sc: sb + scratch::SH_MID_SC,
                out_scalar: sb + scratch::SH_SCALAR,
                w_gate: wb + l.shared_gate_proj,
                w_up: wb + l.shared_up_proj,
                w_sh_gate: wb + l.shared_expert_gate,
                x: sb + scratch::CUR,
                x_i8: sb + scratch::CUR_I8,
                x_sc: sb + scratch::CUR_SC,
                hidden_size: h,
                shared_inter,
            },
            true,
        )?;

        // 2. Top-K router selection & shared INT8 down projection run concurrently (1 WFI)!
        self.push_k(
            KernelId::MoeRouterTopk8,
            [1, 1, 1],
            [256, 1, 1],
            &PMoeRouterTopk8 {
                top_ids: sb + scratch::TOP_IDS,
                top_weights: sb + scratch::TOP_WEIGHTS,
                logits: sb + scratch::ROUTER_LOGITS,
                num_experts,
                top_k,
            },
            false,
        )?;
        self.push_i8_matvec(
            sb + scratch::SH_OUT,
            wb + l.shared_down_proj,
            sb + scratch::SH_MID_I8,
            sb + scratch::SH_MID_SC,
            h,
            shared_inter,
            1.0,
            0,
            true,
        )?;

        // 3. NVFP4 Gate+Up -> Fused NVFP4 Down + Shared Add + HC Combine!
        self.push_k(
            KernelId::MoeNvfp4GateUp,
            [moe_inter / 8, top_k, 1],
            [256, 1, 1],
            &PMoeNvfp4GateUp {
                act_out: sb + scratch::MOE_ACT,
                gate_base: wb + l.exp_gate_base,
                up_base: wb + l.exp_up_base,
                x: sb + scratch::CUR,
                top_ids: sb + scratch::TOP_IDS,
                hidden_size: h,
                moe_inter,
                num_experts,
            },
            true,
        )?;

        // 4. Fused NVFP4 Down + Shared Add + HC Combine!
        self.push_k(
            KernelId::MoeNvfp4DownHc,
            [h / 4, 1, 1],
            [128, 1, 1],
            &PMoeNvfp4DownHc {
                res_hc: sb + scratch::RES_HC,
                down_base: wb + l.exp_down_base,
                act_in: sb + scratch::MOE_ACT,
                top_ids: sb + scratch::TOP_IDS,
                top_weights: sb + scratch::TOP_WEIGHTS,
                sh_out: sb + scratch::SH_OUT,
                sh_scalar: sb + scratch::SH_SCALAR,
                inject: sb + scratch::HC_INJECT,
                hidden_size: h,
                moe_inter,
                num_experts,
                top_k,
            },
            true,
        )?;
        Ok(6)
    }

    fn record_b_hc_block(
        &mut self,
        hdr: &ModelHeader,
        w_norm: u64,
        w_down: u64,
        w_up: u64,
        w_inject: Option<u64>,
    ) -> Result<usize, ExecError> {
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let h = hdr.hidden_size;
        let hc_lo = hdr.hc_lowrank;
        self.push_k(
            KernelId::BHcNorm,
            [4, PREFILL_MAX_BATCH as u32, 1],
            [512, 1, 1],
            &PBHcNorm {
                x_norm: sb + scratch::B_X_NORM,
                x_norm_i8: sb + scratch::B_X_NORM_I8,
                x_norm_sc: sb + scratch::B_X_NORM_SC,
                res_hc: sb + scratch::B_RES_HC,
                w_bf16: w_norm,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        let (grid_down, w_inj_va) = match w_inject {
            Some(v) => (hc_lo + 4, v),
            None => (hc_lo, w_down),
        };
        self.push_k(
            KernelId::BHcDownInject,
            [grid_down, 1, 1],
            [128, 1, 1],
            &PBHcDownInject {
                lo_out: sb + scratch::B_HC_LO,
                inject_out: sb + scratch::B_HC_INJECT,
                w_down,
                w_inject: w_inj_va,
                x_norm: sb + scratch::B_X_NORM,
                x_norm_i8: sb + scratch::B_X_NORM_I8,
                x_norm_sc: sb + scratch::B_X_NORM_SC,
                batch_ptr: bp,
                hidden_size: h,
                hc_lowrank: hc_lo,
            },
            true,
        )?;
        self.push_k(
            KernelId::BHcUpMix,
            [h / 16, 1, 1],
            [512, 1, 1],
            &PBHcUpMix {
                cur: sb + scratch::B_CUR,
                cur_i8: sb + scratch::B_CUR_I8,
                cur_sc_p16: sb + scratch::B_CUR_SC_P16,
                w_up,
                lo: sb + scratch::B_HC_LO,
                x_norm: sb + scratch::B_X_NORM,
                batch_ptr: bp,
                hidden_size: h,
                hc_lowrank: hc_lo,
            },
            true,
        )?;
        Ok(3)
    }

    fn record_b_gdn_attn(&mut self, hdr: &ModelHeader, l: &LayerOffsets, gdn_idx: u64) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let vmp = sb + scratch::SCALAR_VERIFY_MODE;
        let h = hdr.hidden_size;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_v_dim = hdr.gdn_v_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let total_in_rows = gdn_qkv + gdn_v_dim + 2 * gdn_v_heads;
        self.push_k(
            KernelId::BGdnInProj,
            [total_in_rows.div_ceil(4), 1, 1],
            [128, 1, 1],
            &PBGdnInProj {
                out_qkv: sb + scratch::B_QKV,
                out_z: sb + scratch::B_Z_BUF,
                out_a: sb + scratch::B_A_BUF,
                out_b: sb + scratch::B_B_BUF,
                w_qkv: wb + l.attn[0],
                w_z: wb + l.attn[1],
                w_a: wb + l.attn[2],
                w_b: wb + l.attn[3],
                x: sb + scratch::B_CUR,
                x_i8: sb + scratch::B_CUR_I8,
                x_sc: sb + scratch::B_CUR_SC_P16,
                batch_ptr: bp,
                hidden_size: h,
                gdn_qkv,
                gdn_v_dim,
                gdn_v_heads,
            },
            true,
        )?;
        let layer_conv_va = self.gdn_conv_va + gdn_idx * self.gdn_layer_conv_bytes;
        let layer_s_va = self.gdn_s_va + gdn_idx * self.gdn_layer_s_bytes;
        let save_layer_qkv_bytes = 8u64 * (gdn_qkv as u64) * 4;
        let save_layer_ab_bytes = 8u64 * (2 * gdn_v_heads as u64) * 4;
        let save_conv_in = db + df::GDN_SAVE_CONV_IN + gdn_idx * save_layer_qkv_bytes;
        let save_qkv = db + df::GDN_SAVE_QKV + gdn_idx * save_layer_qkv_bytes;
        let save_ab = db + df::GDN_SAVE_AB + gdn_idx * save_layer_ab_bytes;
        self.push_k(
            KernelId::BGdnConvSilu,
            [gdn_qkv.div_ceil(256), 1, 1],
            [256, 1, 1],
            &PBGdnConvSilu {
                qkv: sb + scratch::B_QKV,
                conv_w: wb + l.attn[4],
                conv_state: layer_conv_va,
                batch_ptr: bp,
                verify_mode_ptr: vmp,
                save_conv_in,
                save_qkv,
                gdn_qkv,
            },
            true,
        )?;
        self.push_k(
            KernelId::BGdnDeltaRule,
            [gdn_v_heads, 1, 1],
            [512, 1, 1],
            &PBGdnDeltaRule {
                out_i8: sb + scratch::B_ATTN_MID_I8,
                out_sc: sb + scratch::B_ATTN_MID_SC,
                qkv: sb + scratch::B_QKV,
                z: sb + scratch::B_Z_BUF,
                a_in: sb + scratch::B_A_BUF,
                b_in: sb + scratch::B_B_BUF,
                a_log: wb + l.attn[5],
                dt_bias: wb + l.attn[6],
                norm_w: wb + l.attn[7],
                state_s: layer_s_va,
                batch_ptr: bp,
                verify_mode_ptr: vmp,
                save_ab,
                gdn_qkv,
                gdn_k_heads,
                gdn_v_heads,
            },
            true,
        )?;
        self.push_k(
            KernelId::BBf16GemmHcCombine,
            [h / 4, 1, 1],
            [128, 1, 1],
            &PBBf16GemmHcCombine {
                res_hc: sb + scratch::B_RES_HC,
                w: wb + l.attn[8],
                x_i8: sb + scratch::B_ATTN_MID_I8,
                x_sc: sb + scratch::B_ATTN_MID_SC,
                inject: sb + scratch::B_HC_INJECT,
                k: gdn_v_dim,
                head_shift: 7,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_b_qsa_attn(&mut self, hdr: &ModelHeader, l: &LayerOffsets, qsa_idx: u64) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let h = hdr.hidden_size;
        let q_heads = hdr.num_attn_heads;
        let kv_heads = hdr.num_kv_heads;
        let q_dim = hdr.qsa_q_dim();
        let q_rows = q_dim * 2;
        let kv_rows = hdr.qsa_kv_dim();
        let max_seq = self.max_seq_len;
        let kv_layer_stride = (kv_heads as u64) * (max_seq as u64) * (self.kv_token_bytes as u64);
        let layer_k_va = self.k_cache_va + qsa_idx * kv_layer_stride;
        let layer_v_va = self.v_cache_va + qsa_idx * kv_layer_stride;

        self.push_k(
            KernelId::BQsaQkvProj,
            [(q_rows + 2 * kv_rows).div_ceil(4), 1, 1],
            [128, 1, 1],
            &PBQsaQkvProj {
                out_q: sb + scratch::B_QKV,
                out_k: sb + scratch::B_QSA_K_RAW,
                out_v: sb + scratch::B_QSA_V_RAW,
                w_q: wb + l.attn[0],
                w_k: wb + l.attn[1],
                w_v: wb + l.attn[2],
                x_i8: sb + scratch::B_CUR_I8,
                x_sc: sb + scratch::B_CUR_SC_P16,
                batch_ptr: bp,
                hidden_size: h,
                q_rows,
                kv_rows,
            },
            true,
        )?;
        self.push_k(
            KernelId::BQsaQkRopeCache,
            [q_heads + kv_heads, PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PBQsaQkRopeCache {
                q_out: sb + scratch::B_Z_BUF,
                gate_out: sb + scratch::B_QSA_GATE,
                k_cache: layer_k_va,
                v_cache: layer_v_va,
                q_gate_raw: sb + scratch::B_QKV,
                k_raw: sb + scratch::B_QSA_K_RAW,
                v_raw: sb + scratch::B_QSA_V_RAW,
                q_norm_w: wb + l.attn[4],
                k_norm_w: wb + l.attn[5],
                pos_ptr: sb + scratch::SCALAR_POS,
                max_seq_len: max_seq,
                q_heads,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::BQsaGqaPrefill,
            [q_heads, PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PBQsaGqaPrefill {
                attn_out_i8: sb + scratch::B_ATTN_MID_I8,
                attn_out_sc: sb + scratch::B_ATTN_MID_SC,
                q: sb + scratch::B_Z_BUF,
                gate: sb + scratch::B_QSA_GATE,
                k_cache: layer_k_va,
                v_cache: layer_v_va,
                pos_ptr: sb + scratch::SCALAR_POS,
                max_seq_len: max_seq,
                q_heads,
                batch_ptr: bp,
                q_per_kv: hdr.qsa_q_per_kv(),
            },
            true,
        )?;
        self.push_k(
            KernelId::BBf16GemmHcCombine,
            [h / 4, 1, 1],
            [128, 1, 1],
            &PBBf16GemmHcCombine {
                res_hc: sb + scratch::B_RES_HC,
                w: wb + l.attn[3],
                x_i8: sb + scratch::B_ATTN_MID_I8,
                x_sc: sb + scratch::B_ATTN_MID_SC,
                inject: sb + scratch::B_HC_INJECT,
                k: q_dim,
                head_shift: 8,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_b_moe_block(&mut self, hdr: &ModelHeader, l: &LayerOffsets) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let h = hdr.hidden_size;
        let num_experts = hdr.num_experts;
        let top_k = hdr.num_experts_per_tok;
        let moe_inter = hdr.moe_intermediate_size;
        let shared_inter = hdr.shared_intermediate_size;

        self.push_b_gemm(sb + scratch::B_ROUTER_LOGITS, wb + l.router, sb + scratch::B_CUR, num_experts, h, 1.0, 0, true)?;
        self.push_k(
            KernelId::BSharedGateUpSilu,
            [shared_inter + 1, 1, 1],
            [32, 1, 1],
            &PBSharedGateUpSilu {
                out_mid: sb + scratch::B_SH_MID,
                out_scalar: sb + scratch::B_SH_SCALAR,
                w_gate: wb + l.shared_gate_proj,
                w_up: wb + l.shared_up_proj,
                w_sh_gate: wb + l.shared_expert_gate,
                x: sb + scratch::B_CUR,
                x_i8: sb + scratch::B_CUR_I8,
                x_sc: sb + scratch::B_CUR_SC_P16,
                batch_ptr: bp,
                hidden_size: h,
                shared_inter,
            },
            true,
        )?;
        self.push_k(
            KernelId::BMoeRouterTopk8,
            [PREFILL_MAX_BATCH as u32, 1, 1],
            [256, 1, 1],
            &PBMoeRouterTopk8 {
                top_ids: sb + scratch::B_TOP_IDS,
                top_weights: sb + scratch::B_TOP_WEIGHTS,
                logits: sb + scratch::B_ROUTER_LOGITS,
                batch_ptr: bp,
                num_experts,
                top_k,
            },
            false,
        )?;
        self.push_b_quant_i8(sb + scratch::B_SH_MID_I8, sb + scratch::B_SH_MID_SC, sb + scratch::B_SH_MID, shared_inter, true)?;
        self.push_b_i8_gemm(
            sb + scratch::B_SH_OUT,
            wb + l.shared_down_proj,
            sb + scratch::B_SH_MID_I8,
            sb + scratch::B_SH_MID_SC,
            h,
            shared_inter,
            1.0,
            0,
            false,
        )?;
        self.push_k(
            KernelId::BMoeGroupExperts,
            [1, 1, 1],
            [256, 1, 1],
            &PBMoeGroupExperts {
                exp_ids: sb + scratch::B_MOE_EXP_IDS,
                exp_counts: sb + scratch::B_MOE_EXP_COUNTS,
                exp_pairs: sb + scratch::B_MOE_EXP_PAIRS,
                active_cnt: sb + scratch::B_MOE_ACTIVE_CNT,
                x_h16: sb + scratch::B_MOE_X_H16,
                x_f32: sb + scratch::B_CUR,
                top_ids: sb + scratch::B_TOP_IDS,
                batch_ptr: bp,
                hidden_size: h,
                num_experts,
                top_k,
            },
            true,
        )?;
        self.push_k(
            KernelId::BMoeNvfp4GateUp,
            [moe_inter / 32, 32, 1],
            [64, 1, 1],
            &PBMoeNvfp4GateUp {
                act_out_h16: sb + scratch::B_MOE_ACT,
                gate_base: wb + l.exp_gate_base,
                up_base: wb + l.exp_up_base,
                x_h16: sb + scratch::B_MOE_X_H16,
                exp_ids: sb + scratch::B_MOE_EXP_IDS,
                exp_counts: sb + scratch::B_MOE_EXP_COUNTS,
                exp_pairs: sb + scratch::B_MOE_EXP_PAIRS,
                active_cnt: sb + scratch::B_MOE_ACTIVE_CNT,
                hidden_size: h,
                moe_inter,
                num_experts,
                top_k,
            },
            true,
        )?;
        self.push_k(
            KernelId::BMoeNvfp4DownHc,
            [h / 64, 16, 1],
            [128, 1, 1],
            &PBMoeNvfp4DownHc {
                partial_out: sb + scratch::B_MOE_PARTIAL,
                down_base: wb + l.exp_down_base,
                act_in_h16: sb + scratch::B_MOE_ACT,
                exp_ids: sb + scratch::B_MOE_EXP_IDS,
                exp_counts: sb + scratch::B_MOE_EXP_COUNTS,
                exp_pairs: sb + scratch::B_MOE_EXP_PAIRS,
                active_cnt: sb + scratch::B_MOE_ACTIVE_CNT,
                hidden_size: h,
                moe_inter,
                num_experts,
                top_k,
            },
            true,
        )?;
        self.push_k(
            KernelId::BMoeReduceHc,
            [h.div_ceil(256), PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PBMoeReduceHc {
                res_hc: sb + scratch::B_RES_HC,
                partial_in: sb + scratch::B_MOE_PARTIAL,
                top_weights: sb + scratch::B_TOP_WEIGHTS,
                sh_out: sb + scratch::B_SH_OUT,
                sh_scalar: sb + scratch::B_SH_SCALAR,
                inject: sb + scratch::B_HC_INJECT,
                batch_ptr: bp,
                hidden_size: h,
                top_k,
            },
            true,
        )?;
        Ok(9)
    }

    fn record_loop_copy_hc(
        &mut self,
        hdr: &ModelHeader,
        dst: u64,
        src: u64,
        batch_ptr: u64,
        max_b: u32,
    ) -> Result<usize, ExecError> {
        let h = hdr.hidden_size;
        self.push_k(
            KernelId::LoopCopyHc,
            [h.div_ceil(256), max_b, 1],
            [256, 1, 1],
            &PLoopCopyHc {
                dst,
                src,
                batch_ptr,
                hidden_size: h,
            },
            true,
        )?;
        Ok(1)
    }

    fn record_loop_workspace_entry(
        &mut self,
        hdr: &ModelHeader,
        extra_pass: usize,
        res_hc: u64,
        batched: bool,
    ) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let la = &hdr.loop_adapter;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let (bp, max_b) = if batched {
            (sb + scratch::SCALAR_BATCH, PREFILL_MAX_BATCH as u32)
        } else {
            (sb + scratch::SCALAR_ONE, 1u32)
        };
        let rank = la.rank;
        self.push_k(
            KernelId::LoopEntryPrep,
            [4, max_b, 1],
            [256, 1, 1],
            &PLoopEntryPrep {
                cat_out: sb + scratch::LOOP_CAT,
                s_hat_out: sb + scratch::LOOP_S_HAT,
                anchor_rms_out: sb + scratch::LOOP_A_RMS,
                anchor: sb + scratch::LOOP_ANCHOR,
                s_prev: sb + scratch::LOOP_S_PREV,
                norm_a_1p: wb + la.norm_a_1p,
                norm_s_1p: wb + la.norm_s_1p,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        if batched {
            self.push_b_gemm(sb + scratch::LOOP_MID, wb + la.entry_a, sb + scratch::LOOP_CAT, rank, hc_dim * 2, 1.0, 0, true)?;
            self.push_b_gemm(sb + scratch::LOOP_DELTA, wb + la.entry_b, sb + scratch::LOOP_MID, hc_dim, rank, 1.0, 0, true)?;
        } else {
            self.push_matvec(sb + scratch::LOOP_MID, wb + la.entry_a, sb + scratch::LOOP_CAT, rank, hc_dim * 2, 1.0, 0, true)?;
            self.push_matvec(sb + scratch::LOOP_DELTA, wb + la.entry_b, sb + scratch::LOOP_MID, hc_dim, rank, 1.0, 0, true)?;
        }
        self.push_k(
            KernelId::LoopEntryFinish,
            [4, max_b, 1],
            [256, 1, 1],
            &PLoopEntryFinish {
                res_hc,
                anchor: sb + scratch::LOOP_ANCHOR,
                s_hat: sb + scratch::LOOP_S_HAT,
                delta: sb + scratch::LOOP_DELTA,
                anchor_rms: sb + scratch::LOOP_A_RMS,
                gs_tanh: wb + la.gs_tanh[extra_pass],
                gm_tanh: wb + la.gm_tanh[extra_pass],
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_loop_mixer(
        &mut self,
        hdr: &ModelHeader,
        extra_pass: usize,
        m_idx: usize,
        res_hc: u64,
        batched: bool,
    ) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let la = &hdr.loop_adapter;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let (bp, max_b) = if batched {
            (sb + scratch::SCALAR_BATCH, PREFILL_MAX_BATCH as u32)
        } else {
            (sb + scratch::SCALAR_ONE, 1u32)
        };
        let rank = la.rank;
        self.push_k(
            KernelId::LoopMixerPrep,
            [4, max_b, 1],
            [256, 1, 1],
            &PLoopMixerPrep {
                u_out: sb + scratch::LOOP_CAT,
                s_prev: sb + scratch::LOOP_S_PREV,
                mix_norm_1p: wb + la.mix_norm_1p[m_idx],
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        if batched {
            self.push_b_gemm(sb + scratch::LOOP_MID, wb + la.mix_a[m_idx], sb + scratch::LOOP_CAT, rank, hc_dim, 1.0, 0, true)?;
            self.push_b_gemm(sb + scratch::LOOP_DELTA, wb + la.mix_b[m_idx], sb + scratch::LOOP_MID, hc_dim, rank, 1.0, 0, true)?;
        } else {
            self.push_matvec(sb + scratch::LOOP_MID, wb + la.mix_a[m_idx], sb + scratch::LOOP_CAT, rank, hc_dim, 1.0, 0, true)?;
            self.push_matvec(sb + scratch::LOOP_DELTA, wb + la.mix_b[m_idx], sb + scratch::LOOP_MID, hc_dim, rank, 1.0, 0, true)?;
        }
        self.push_k(
            KernelId::LoopMixerFinish,
            [4, max_b, 1],
            [256, 1, 1],
            &PLoopMixerFinish {
                res_hc,
                delta: sb + scratch::LOOP_DELTA,
                gamma_tanh: wb + la.gamma_tanh[extra_pass][m_idx],
                one_plus_dkappa_tanh: wb + la.one_plus_dkappa_tanh[extra_pass][m_idx],
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        Ok(4)
    }

    #[inline]
    fn mixer_slot_for_layer(hdr: &ModelHeader, li: usize) -> Option<usize> {
        let la = &hdr.loop_adapter;
        let cnt = (la.num_mixers as usize).min(la.mixer_layers.len());
        for m in 0..cnt {
            if la.mixer_layers[m] as usize == li {
                return Some(m);
            }
        }
        None
    }

    fn record_decode_layer(
        &mut self,
        hdr: &ModelHeader,
        li: usize,
        is_final_pass: bool,
        gdn_idx: &mut u64,
        qsa_idx: &mut u64,
    ) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let inv_sqrt_h = inv_sqrt_f32(h as f32);
        let l = &hdr.layers[li];
        let mut q = 0usize;

        if li as u32 == hdr.ple_layer_idx {
            self.push_k(
                KernelId::Bf16ToF32,
                [h.div_ceil(256), 1, 1],
                [256, 1, 1],
                &PBf16ToF32 {
                    dst: sb + scratch::PLE_EMB,
                    src: sb + scratch::EMBED_BF16 + (hdr.embed_bytes() as u64),
                    n: h,
                },
                true,
            )?;
            self.push_matvec(sb + scratch::PLE_K_RAW, wb + hdr.ple_key_proj, sb + scratch::PLE_EMB, hc_dim, h, 1.0, 0, false)?;
            self.push_matvec(sb + scratch::PLE_V, wb + hdr.ple_value_proj, sb + scratch::PLE_EMB, h, h, 1.0, 0, true)?;
            self.push_k(
                KernelId::PleFused,
                [4, 1, 1],
                [256, 1, 1],
                &PPleFused {
                    res_hc: sb + scratch::RES_HC,
                    ple_k_raw: sb + scratch::PLE_K_RAW,
                    ple_v: sb + scratch::PLE_V,
                    norm_key: wb + hdr.ple_norm_key,
                    norm_query: wb + hdr.ple_norm_query,
                    norm_conv: wb + hdr.ple_norm_conv,
                    conv_w: wb + hdr.ple_conv1d,
                    conv_state: self.ple_conv_va,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    hidden_size: h,
                    inv_sqrt_h,
                },
                true,
            )?;
            q += 4;
        }

        q += self.record_hc_block(
            hdr,
            wb + l.attn_hc_norm,
            wb + l.attn_hc_down,
            wb + l.attn_hc_up,
            Some(wb + l.attn_hc_inject),
        )?;
        if self.df_enabled
            && is_final_pass
            && let Some(slot) = Self::tap_slot_for_layer(hdr, li)
        {
            self.push_k(
                KernelId::BTapCopy,
                [h.div_ceil(256), 1, 1],
                [256, 1, 1],
                &PBTapCopy {
                    df_taps: db + df::TAPS,
                    cur: sb + scratch::CUR,
                    slot,
                    hidden_size: h,
                    batch_ptr: sb + scratch::SCALAR_ONE,
                },
                true,
            )?;
            q += 1;
        }
        if !hdr.is_full_attn(li) {
            q += self.record_gdn_attn(hdr, l, *gdn_idx)?;
            *gdn_idx += 1;
        } else {
            q += self.record_qsa_attn(hdr, l, *qsa_idx)?;
            *qsa_idx += 1;
        }

        q += self.record_hc_block(
            hdr,
            wb + l.mlp_hc_norm,
            wb + l.mlp_hc_down,
            wb + l.mlp_hc_up,
            Some(wb + l.mlp_hc_inject),
        )?;
        q += self.record_moe_block(hdr, l)?;
        Ok(q)
    }

    fn record_prefill_layer(
        &mut self,
        hdr: &ModelHeader,
        li: usize,
        is_final_pass: bool,
        b_gdn_idx: &mut u64,
        b_qsa_idx: &mut u64,
    ) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let vmp = sb + scratch::SCALAR_VERIFY_MODE;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let inv_sqrt_h = inv_sqrt_f32(h as f32);
        let l = &hdr.layers[li];
        let mut q = 0usize;

        if li as u32 == hdr.ple_layer_idx {
            self.push_b_gemm(sb + scratch::B_PLE_K_RAW, wb + hdr.ple_key_proj, sb + scratch::B_PLE_EMB, hc_dim, h, 1.0, 0, false)?;
            self.push_b_gemm(sb + scratch::B_PLE_V, wb + hdr.ple_value_proj, sb + scratch::B_PLE_EMB, h, h, 1.0, 0, true)?;
            self.push_k(
                KernelId::BPleFused,
                [4, 1, 1],
                [256, 1, 1],
                &PBPleFused {
                    res_hc: sb + scratch::B_RES_HC,
                    ple_k_raw: sb + scratch::B_PLE_K_RAW,
                    ple_v: sb + scratch::B_PLE_V,
                    norm_key: wb + hdr.ple_norm_key,
                    norm_query: wb + hdr.ple_norm_query,
                    norm_conv: wb + hdr.ple_norm_conv,
                    conv_w: wb + hdr.ple_conv1d,
                    conv_state: self.ple_conv_va,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    batch_ptr: bp,
                    verify_mode_ptr: vmp,
                    conv_backup: db + df::PLE_BACKUP,
                    ple_gvn_save: db + df::PLE_GVN_SAVE,
                    hidden_size: h,
                    inv_sqrt_h,
                },
                true,
            )?;
            q += 3;
        }

        q += self.record_b_hc_block(
            hdr,
            wb + l.attn_hc_norm,
            wb + l.attn_hc_down,
            wb + l.attn_hc_up,
            Some(wb + l.attn_hc_inject),
        )?;
        if self.df_enabled
            && is_final_pass
            && let Some(slot) = Self::tap_slot_for_layer(hdr, li)
        {
            self.push_k(
                KernelId::BTapCopy,
                [h.div_ceil(256), PREFILL_MAX_BATCH as u32, 1],
                [256, 1, 1],
                &PBTapCopy {
                    df_taps: db + df::TAPS,
                    cur: sb + scratch::B_CUR,
                    slot,
                    hidden_size: h,
                    batch_ptr: bp,
                },
                true,
            )?;
            q += 1;
        }
        if !hdr.is_full_attn(li) {
            q += self.record_b_gdn_attn(hdr, l, *b_gdn_idx)?;
            *b_gdn_idx += 1;
        } else {
            q += self.record_b_qsa_attn(hdr, l, *b_qsa_idx)?;
            *b_qsa_idx += 1;
        }

        q += self.record_b_hc_block(
            hdr,
            wb + l.mlp_hc_norm,
            wb + l.mlp_hc_down,
            wb + l.mlp_hc_up,
            Some(wb + l.mlp_hc_inject),
        )?;
        q += self.record_b_moe_block(hdr, l)?;
        Ok(q)
    }

    fn record_mb_gdn_attn(&mut self, hdr: &ModelHeader, l: &LayerOffsets, gdn_idx: u32) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let desc = sb + scratch::MB_DESC;
        let h = hdr.hidden_size;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_v_dim = hdr.gdn_v_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let total_in_rows = gdn_qkv + gdn_v_dim + 2 * gdn_v_heads;
        self.push_k(
            KernelId::BGdnInProj,
            [total_in_rows.div_ceil(4), 1, 1],
            [128, 1, 1],
            &PBGdnInProj {
                out_qkv: sb + scratch::B_QKV,
                out_z: sb + scratch::B_Z_BUF,
                out_a: sb + scratch::B_A_BUF,
                out_b: sb + scratch::B_B_BUF,
                w_qkv: wb + l.attn[0],
                w_z: wb + l.attn[1],
                w_a: wb + l.attn[2],
                w_b: wb + l.attn[3],
                x: sb + scratch::B_CUR,
                x_i8: sb + scratch::B_CUR_I8,
                x_sc: sb + scratch::B_CUR_SC_P16,
                batch_ptr: bp,
                hidden_size: h,
                gdn_qkv,
                gdn_v_dim,
                gdn_v_heads,
            },
            true,
        )?;
        self.push_k(
            KernelId::MbGdnConvSilu,
            [gdn_qkv.div_ceil(256), MAX_BATCH_SLOTS as u32, 1],
            [256, 1, 1],
            &PMbGdnConvSilu {
                qkv: sb + scratch::B_QKV,
                conv_w: wb + l.attn[4],
                desc,
                gdn_idx,
                gdn_qkv,
            },
            true,
        )?;
        self.push_k(
            KernelId::MbGdnDeltaRule,
            [gdn_v_heads, MAX_BATCH_SLOTS as u32, 1],
            [512, 1, 1],
            &PMbGdnDeltaRule {
                out_i8: sb + scratch::B_ATTN_MID_I8,
                out_sc: sb + scratch::B_ATTN_MID_SC,
                qkv: sb + scratch::B_QKV,
                z: sb + scratch::B_Z_BUF,
                a_in: sb + scratch::B_A_BUF,
                b_in: sb + scratch::B_B_BUF,
                a_log: wb + l.attn[5],
                dt_bias: wb + l.attn[6],
                norm_w: wb + l.attn[7],
                desc,
                gdn_idx,
                gdn_qkv,
                gdn_k_heads,
                gdn_v_heads,
            },
            true,
        )?;
        self.push_k(
            KernelId::BBf16GemmHcCombine,
            [h / 4, 1, 1],
            [128, 1, 1],
            &PBBf16GemmHcCombine {
                res_hc: sb + scratch::B_RES_HC,
                w: wb + l.attn[8],
                x_i8: sb + scratch::B_ATTN_MID_I8,
                x_sc: sb + scratch::B_ATTN_MID_SC,
                inject: sb + scratch::B_HC_INJECT,
                k: gdn_v_dim,
                head_shift: 7,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_mb_qsa_attn(&mut self, hdr: &ModelHeader, l: &LayerOffsets, qsa_idx: u32) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let desc = sb + scratch::MB_DESC;
        let h = hdr.hidden_size;
        let q_heads = hdr.num_attn_heads;
        let kv_heads = hdr.num_kv_heads;
        let q_dim = hdr.qsa_q_dim();
        let q_rows = q_dim * 2;
        let kv_rows = hdr.qsa_kv_dim();
        self.push_k(
            KernelId::BQsaQkvProj,
            [(q_rows + 2 * kv_rows).div_ceil(4), 1, 1],
            [128, 1, 1],
            &PBQsaQkvProj {
                out_q: sb + scratch::B_QKV,
                out_k: sb + scratch::B_QSA_K_RAW,
                out_v: sb + scratch::B_QSA_V_RAW,
                w_q: wb + l.attn[0],
                w_k: wb + l.attn[1],
                w_v: wb + l.attn[2],
                x_i8: sb + scratch::B_CUR_I8,
                x_sc: sb + scratch::B_CUR_SC_P16,
                batch_ptr: bp,
                hidden_size: h,
                q_rows,
                kv_rows,
            },
            true,
        )?;
        self.push_k(
            KernelId::MbQsaQkRopeCache,
            [q_heads + kv_heads, MAX_BATCH_SLOTS as u32, 1],
            [256, 1, 1],
            &PMbQsaQkRopeCache {
                q_out: sb + scratch::B_Z_BUF,
                gate_out: sb + scratch::B_QSA_GATE,
                q_gate_raw: sb + scratch::B_QKV,
                k_raw: sb + scratch::B_QSA_K_RAW,
                v_raw: sb + scratch::B_QSA_V_RAW,
                q_norm_w: wb + l.attn[4],
                k_norm_w: wb + l.attn[5],
                desc,
                qsa_idx,
                q_heads,
            },
            true,
        )?;
        self.push_k(
            KernelId::MbQsaGqaDecode,
            [q_heads, MAX_BATCH_SLOTS as u32, 1],
            [256, 1, 1],
            &PMbQsaGqaDecode {
                attn_out_i8: sb + scratch::B_ATTN_MID_I8,
                attn_out_sc: sb + scratch::B_ATTN_MID_SC,
                q: sb + scratch::B_Z_BUF,
                gate: sb + scratch::B_QSA_GATE,
                desc,
                qsa_idx,
                q_heads,
                q_per_kv: hdr.qsa_q_per_kv(),
            },
            true,
        )?;
        self.push_k(
            KernelId::BBf16GemmHcCombine,
            [h / 4, 1, 1],
            [128, 1, 1],
            &PBBf16GemmHcCombine {
                res_hc: sb + scratch::B_RES_HC,
                w: wb + l.attn[3],
                x_i8: sb + scratch::B_ATTN_MID_I8,
                x_sc: sb + scratch::B_ATTN_MID_SC,
                inject: sb + scratch::B_HC_INJECT,
                k: q_dim,
                head_shift: 8,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_mb_layer(
        &mut self,
        hdr: &ModelHeader,
        li: usize,
        mb_gdn_idx: &mut u32,
        mb_qsa_idx: &mut u32,
    ) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let desc = sb + scratch::MB_DESC;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let inv_sqrt_h = inv_sqrt_f32(h as f32);
        let l = &hdr.layers[li];
        let mut q = 0usize;

        if li as u32 == hdr.ple_layer_idx {
            self.push_b_gemm(sb + scratch::B_PLE_K_RAW, wb + hdr.ple_key_proj, sb + scratch::B_PLE_EMB, hc_dim, h, 1.0, 0, false)?;
            self.push_b_gemm(sb + scratch::B_PLE_V, wb + hdr.ple_value_proj, sb + scratch::B_PLE_EMB, h, h, 1.0, 0, true)?;
            self.push_k(
                KernelId::MbPleFused,
                [4, MAX_BATCH_SLOTS as u32, 1],
                [256, 1, 1],
                &PMbPleFused {
                    res_hc: sb + scratch::B_RES_HC,
                    ple_k_raw: sb + scratch::B_PLE_K_RAW,
                    ple_v: sb + scratch::B_PLE_V,
                    norm_key: wb + hdr.ple_norm_key,
                    norm_query: wb + hdr.ple_norm_query,
                    norm_conv: wb + hdr.ple_norm_conv,
                    conv_w: wb + hdr.ple_conv1d,
                    desc,
                    hidden_size: h,
                    inv_sqrt_h,
                },
                true,
            )?;
            q += 3;
        }

        q += self.record_b_hc_block(
            hdr,
            wb + l.attn_hc_norm,
            wb + l.attn_hc_down,
            wb + l.attn_hc_up,
            Some(wb + l.attn_hc_inject),
        )?;
        if !hdr.is_full_attn(li) {
            q += self.record_mb_gdn_attn(hdr, l, *mb_gdn_idx)?;
            *mb_gdn_idx += 1;
        } else {
            q += self.record_mb_qsa_attn(hdr, l, *mb_qsa_idx)?;
            *mb_qsa_idx += 1;
        }

        q += self.record_b_hc_block(
            hdr,
            wb + l.mlp_hc_norm,
            wb + l.mlp_hc_down,
            wb + l.mlp_hc_up,
            Some(wb + l.mlp_hc_inject),
        )?;
        q += self.record_b_moe_block(hdr, l)?;
        Ok(q)
    }

    #[inline]
    fn tap_slot_for_layer(hdr: &ModelHeader, li: usize) -> Option<u32> {
        for (slot, &tl) in hdr.dflash2.target_layers.iter().enumerate() {
            if (tl as usize) + 1 == li {
                return Some(slot as u32);
            }
        }
        None
    }

    #[inline]
    fn make_scalar_pkt(
        pos: u32,
        inv_temp: f32,
        seed: u64,
        batch: u32,
        verify_mode: u32,
        accept_len: u32,
        df_batch: u32,
        df_anchor_id: u32,
    ) -> [u8; 52] {
        let mut pkt = [0u8; 52];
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
        pkt
    }

    /// Handle `MsgType::ModelFinalize`: pre-record all hardware-chained `sm_120a` graphs into GDDR7.
    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let num_layers = hdr.num_layers as usize;
        let h = hdr.hidden_size;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let loop_depth = self.loop_depth as usize;
        let core_start = if loop_depth > 1 {
            hdr.loop_adapter.core_start as usize
        } else {
            0
        };
        let core_end = if loop_depth > 1 {
            (hdr.loop_adapter.core_end as usize).min(num_layers)
        } else {
            num_layers
        };

        // Upload active GDN (a_log_va, dt_bias_va) pointer table in exact pass/layer execution order
        // for single-launch verify commit (30 for 35B T=1, 54 for 35B T=3, 36 for Flash-Next 48L).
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
        for _pass in 0..loop_depth {
            for li in core_start..core_end {
                push_gdn_ptr(li);
            }
        }
        for li in core_end..num_layers {
            push_gdn_ptr(li);
        }
        self.n_gdn_active = gi as u32;
        self.rt.upload_vram_dma(bar0, bar1, db + df::GDN_PARAM_PTRS, &gdn_ptrs[..gi * 16])?;

        // Also upload T=1 GDN pointer table when pre-recording dual T=1 + T=3 graphs!
        let dual_t1 = loop_depth > 1;
        if dual_t1 {
            let mut gdn_ptrs_t1 = [0u8; 64 * 16];
            let mut g1 = 0usize;
            for li in 0..num_layers {
                if !hdr.is_full_attn(li) && g1 < 64 {
                    let a_va = wb + hdr.layers[li].attn[5];
                    let d_va = wb + hdr.layers[li].attn[6];
                    gdn_ptrs_t1[g1 * 16..g1 * 16 + 8].copy_from_slice(&a_va.to_le_bytes());
                    gdn_ptrs_t1[g1 * 16 + 8..g1 * 16 + 16].copy_from_slice(&d_va.to_le_bytes());
                    g1 += 1;
                }
            }
            self.rt.upload_vram_dma(bar0, bar1, db + df::GDN_PARAM_PTRS_T1, &gdn_ptrs_t1[..g1 * 16])?;
        }

        self.rt.begin_compute_batch();
        let mut qmd_count = 0usize;

        // --- Slice 1: `decode_body` (num_layers, optionally looped T=2/3, SKED-chained!) ---
        let body_start = self.rt.begin_chained_graph_slice();
        self.push_k(
            KernelId::InitResHc,
            [h.div_ceil(256), 1, 1],
            [256, 1, 1],
            &PInitResHc {
                res_hc: sb + scratch::RES_HC,
                embed_bf16: sb + scratch::EMBED_BF16,
                hidden_size: h,
            },
            true,
        )?;
        qmd_count += 1;

        let mut gdn_idx = 0u64;
        let mut qsa_idx = 0u64;

        for li in 0..core_start {
            qmd_count += self.record_decode_layer(hdr, li, true, &mut gdn_idx, &mut qsa_idx)?;
        }
        if loop_depth > 1 {
            qmd_count += self.record_loop_copy_hc(
                hdr,
                sb + scratch::LOOP_ANCHOR,
                sb + scratch::RES_HC,
                sb + scratch::SCALAR_ONE,
                1,
            )?;
        }
        for pass in 0..loop_depth {
            if pass > 0 {
                qmd_count += self.record_loop_workspace_entry(hdr, pass - 1, sb + scratch::RES_HC, false)?;
            }
            let is_final = pass + 1 == loop_depth;
            for li in core_start..core_end {
                if pass > 0
                    && let Some(m_idx) = Self::mixer_slot_for_layer(hdr, li)
                {
                    qmd_count += self.record_loop_mixer(hdr, pass - 1, m_idx, sb + scratch::RES_HC, false)?;
                }
                qmd_count += self.record_decode_layer(hdr, li, is_final, &mut gdn_idx, &mut qsa_idx)?;
            }
            if pass + 1 < loop_depth {
                qmd_count += self.record_loop_copy_hc(
                    hdr,
                    sb + scratch::LOOP_S_PREV,
                    sb + scratch::RES_HC,
                    sb + scratch::SCALAR_ONE,
                    1,
                )?;
            }
        }
        for li in core_end..num_layers {
            qmd_count += self.record_decode_layer(hdr, li, true, &mut gdn_idx, &mut qsa_idx)?;
        }
        self.decode_body = self.rt.end_chained_graph_slice(body_start)?;

        // --- Slice 2: `decode_head` (final HC + lm_head + sampler) ---
        let head_start = self.rt.begin_chained_graph_slice();
        qmd_count += self.record_hc_block(
            hdr,
            wb + hdr.final_hc_norm,
            wb + hdr.final_hc_down,
            wb + hdr.final_hc_up,
            None,
        )?;
        self.push_i8_matvec(
            sb + scratch::LOGITS,
            wb + hdr.lm_head,
            sb + scratch::CUR_I8,
            sb + scratch::CUR_SC,
            hdr.vocab_size,
            h,
            1.0,
            0,
            true,
        )?;
        self.push_k(
            KernelId::SampleStage1,
            [256, 1, 1],
            [256, 1, 1],
            &PSampleStage1 {
                block_vals: sb + scratch::SAMPLE_VALS,
                block_ids: sb + scratch::SAMPLE_IDS,
                logits: sb + scratch::LOGITS,
                vocab: hdr.vocab_size,
                _pad: 0,
                inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_SEED,
            },
            true,
        )?;
        self.push_k(
            KernelId::SampleStage2,
            [1, 1, 1],
            [256, 1, 1],
            &PSampleStage2 {
                out_token: sb + scratch::SCALAR_OUT_TOK,
                block_vals: sb + scratch::SAMPLE_VALS,
                block_ids: sb + scratch::SAMPLE_IDS,
            },
            true,
        )?;
        qmd_count += 3;
        self.decode_head = self.rt.end_chained_graph_slice(head_start)?;

        // --- Slice 3: `prefill_batch` (dynamic B=1..16 prefill & DFlash2 B=8 verify!) ---
        let prefill_start = self.rt.begin_chained_graph_slice();
        let bp = sb + scratch::SCALAR_BATCH;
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
        qmd_count += 1;

        let mut b_gdn_idx = 0u64;
        let mut b_qsa_idx = 0u64;

        for li in 0..core_start {
            qmd_count += self.record_prefill_layer(hdr, li, true, &mut b_gdn_idx, &mut b_qsa_idx)?;
        }
        if loop_depth > 1 {
            qmd_count += self.record_loop_copy_hc(
                hdr,
                sb + scratch::LOOP_ANCHOR,
                sb + scratch::B_RES_HC,
                bp,
                PREFILL_MAX_BATCH as u32,
            )?;
        }
        for pass in 0..loop_depth {
            if pass > 0 {
                qmd_count += self.record_loop_workspace_entry(hdr, pass - 1, sb + scratch::B_RES_HC, true)?;
            }
            let is_final = pass + 1 == loop_depth;
            for li in core_start..core_end {
                if pass > 0
                    && let Some(m_idx) = Self::mixer_slot_for_layer(hdr, li)
                {
                    qmd_count += self.record_loop_mixer(hdr, pass - 1, m_idx, sb + scratch::B_RES_HC, true)?;
                }
                qmd_count += self.record_prefill_layer(hdr, li, is_final, &mut b_gdn_idx, &mut b_qsa_idx)?;
            }
            if pass + 1 < loop_depth {
                qmd_count += self.record_loop_copy_hc(
                    hdr,
                    sb + scratch::LOOP_S_PREV,
                    sb + scratch::B_RES_HC,
                    bp,
                    PREFILL_MAX_BATCH as u32,
                )?;
            }
        }
        for li in core_end..num_layers {
            qmd_count += self.record_prefill_layer(hdr, li, true, &mut b_gdn_idx, &mut b_qsa_idx)?;
        }
        self.prefill_batch = self.rt.end_chained_graph_slice(prefill_start)?;

        if self.df_enabled {
            let dfh = &hdr.dflash2;
            let df_h = if dfh.hidden_size != 0 { dfh.hidden_size } else { h };
            let df_inter = if dfh.intermediate_size != 0 { dfh.intermediate_size } else { 6144 };
            let df_q_heads = if dfh.num_q_heads != 0 { dfh.num_q_heads } else { 16 };
            let df_kv_heads = if dfh.num_kv_heads != 0 { dfh.num_kv_heads } else { 2 };
            let df_hd = if dfh.head_dim != 0 { dfh.head_dim } else { 128 };
            let df_q_dim = df_q_heads * df_hd;
            let df_kv_dim = df_kv_heads * df_hd;
            let df_dyn_dim = (df_h / 16) * 4;
            let df_taps_dim = df_h * 5;
            let df_rope_theta = if dfh.rope_theta > 1.0 { dfh.rope_theta } else { 10_000_000.0 };
            let df_rope_inv_step = ln_f32(df_rope_theta) / (df_hd as f32);

            // --- Slice 4: `verify_head` (batched final HC + lm_head + greedy argmax for B<=8) ---
            let vh_start = self.rt.begin_chained_graph_slice();
            qmd_count += self.record_b_hc_block(
                hdr,
                wb + hdr.final_hc_norm,
                wb + hdr.final_hc_down,
                wb + hdr.final_hc_up,
                None,
            )?;
            self.push_b_quant_i8_bp(sb + scratch::B_CUR_I8, sb + scratch::B_CUR_SC, sb + scratch::B_CUR, h, bp, 8, true)?;
            self.push_b_i8_gemm_bp(
                db + df::LOGITS_B8,
                wb + hdr.lm_head,
                sb + scratch::B_CUR_I8,
                sb + scratch::B_CUR_SC,
                hdr.vocab_size,
                h,
                1.0,
                0,
                bp,
                true,
            )?;
            self.push_k(
                KernelId::BArgmaxS1,
                [64, 8, 1],
                [256, 1, 1],
                &PBArgmaxS1 {
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    logits: db + df::LOGITS_B8,
                    batch_ptr: bp,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    pos_ptr: sb + scratch::SCALAR_POS,
                },
                true,
            )?;
            self.push_k(
                KernelId::BArgmaxS2,
                [8, 1, 1],
                [64, 1, 1],
                &PBArgmaxS2 {
                    out_argmax: db + df::OUT_ARGMAX,
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    batch_ptr: bp,
                },
                true,
            )?;
            qmd_count += 4;
            self.verify_head = self.rt.end_chained_graph_slice(vh_start)?;

            // --- Slice 5: `verify_commit` (commit accept_len tokens to GDN conv/S + PLE conv) ---
            let vc_start = self.rt.begin_chained_graph_slice();
            let acc_p = sb + scratch::SCALAR_ACCEPT_LEN;
            let n_gdn_y = self.n_gdn_active;
            self.push_k(
                KernelId::GdnCommitConvAll,
                [gdn_qkv.div_ceil(256), n_gdn_y, 1],
                [256, 1, 1],
                &PGdnCommitConvAll {
                    gdn_conv_base: self.gdn_conv_va,
                    save_conv_in_base: db + df::GDN_SAVE_CONV_IN,
                    accept_len_ptr: acc_p,
                    gdn_qkv,
                },
                true,
            )?;
            self.push_k(
                KernelId::GdnCommitSAll,
                [gdn_v_heads, n_gdn_y, 1],
                [512, 1, 1],
                &PGdnCommitSAll {
                    gdn_s_base: self.gdn_s_va,
                    save_qkv_base: db + df::GDN_SAVE_QKV,
                    save_ab_base: db + df::GDN_SAVE_AB,
                    gdn_param_ptrs: db + df::GDN_PARAM_PTRS,
                    accept_len_ptr: acc_p,
                    gdn_qkv,
                    gdn_k_heads,
                    gdn_v_heads,
                },
                true,
            )?;
            self.push_k(
                KernelId::PleCommitConv,
                [4, 1, 1],
                [256, 1, 1],
                &PPleCommitConv {
                    conv_state: self.ple_conv_va,
                    conv_backup: db + df::PLE_BACKUP,
                    ple_gvn_save: db + df::PLE_GVN_SAVE,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    accept_len_ptr: acc_p,
                    hidden_size: h,
                },
                true,
            )?;
            qmd_count += 3;
            self.verify_commit = self.rt.end_chained_graph_slice(vc_start)?;

            // --- Slice 6: `df_commit` (project SCALAR_DF_BATCH tap rows into 5-layer KV rings) ---
            let dc_start = self.rt.begin_chained_graph_slice();
            let df_bp = sb + scratch::SCALAR_DF_BATCH;
            self.push_b_quant_i8_bp(db + df::TAPS_I8, db + df::TAPS_SC, db + df::TAPS, df_taps_dim, df_bp, 16, true)?;
            self.push_b_i8_gemm_bp(db + df::CTX_F32, wb + dfh.fc, db + df::TAPS_I8, db + df::TAPS_SC, df_h, df_taps_dim, 1.0, 0, df_bp, true)?;
            self.push_k(
                KernelId::DfRmsNormQuant,
                [16, 1, 1],
                [256, 1, 1],
                &PDfRmsNormQuant {
                    y_f32: 0,
                    y_i8: db + df::CTX_I8,
                    y_sc: db + df::CTX_SC,
                    src: db + df::CTX_F32,
                    w_bf16: wb + dfh.hidden_norm,
                    row_offset: 0,
                    hidden_size: df_h,
                    batch_ptr: df_bp,
                },
                true,
            )?;
            qmd_count += 3;
            for dl in 0..DF2_NUM_LAYERS {
                let dlo = &dfh.layers[dl];
                let kr = self.df_k_ring_va + (dl as u64) * self.df_ring_layer_stride;
                let vr = self.df_v_ring_va + (dl as u64) * self.df_ring_layer_stride;
                self.push_b_i8_gemm_bp(db + df::K_RAW, wb + dlo.k_proj, db + df::CTX_I8, db + df::CTX_SC, df_kv_dim, df_h, 1.0, 0, df_bp, true)?;
                self.push_b_i8_gemm_bp(db + df::V_RAW, wb + dlo.v_proj, db + df::CTX_I8, db + df::CTX_SC, df_kv_dim, df_h, 1.0, 0, df_bp, true)?;
                self.push_k(
                    KernelId::DfQkRopeRing,
                    [df_kv_heads, 16, 1],
                    [128, 1, 1],
                    &PDfQkRopeRing {
                        q_out: 0,
                        k_ring: kr,
                        v_ring: vr,
                        q_in: 0,
                        k_in: db + df::K_RAW,
                        v_in: db + df::V_RAW,
                        q_norm_w: wb + dlo.q_norm,
                        k_norm_w: wb + dlo.k_norm,
                        pos_ptr: sb + scratch::SCALAR_POS,
                        batch_ptr: df_bp,
                        has_q: 0,
                        df_q_heads,
                        df_kv_heads,
                        rope_inv_step: df_rope_inv_step,
                    },
                    true,
                )?;
                qmd_count += 3;
            }
            self.df_commit = self.rt.end_chained_graph_slice(dc_start)?;

            // --- Slice 7: `df_draft` (5-layer sliding-window block drafter B=8 -> 7 draft IDs!) ---
            let dd_start = self.rt.begin_chained_graph_slice();
            let bp8 = sb + scratch::SCALAR_DF_BATCH_8;
            let bp7 = sb + scratch::SCALAR_DF_BATCH_7;
            self.push_k(
                KernelId::DfInitBlock,
                [8, 1, 1],
                [256, 1, 1],
                &PDfInitBlock {
                    x_out: db + df::X,
                    anchor_bf16: db + df::ANCHOR_BF16,
                    mask_bf16: db + df::MASK_BF16,
                    hidden_size: df_h,
                },
                true,
            )?;
            qmd_count += 1;

            for dl in 0..DF2_NUM_LAYERS {
                let dlo = &dfh.layers[dl];
                let kr = self.df_k_ring_va + (dl as u64) * self.df_ring_layer_stride;
                let vr = self.df_v_ring_va + (dl as u64) * self.df_ring_layer_stride;

                // Attention sublayer wrapped in 2-tap group-16 dynamic conv
                self.push_k(
                    KernelId::DfRmsNormQuant,
                    [8, 1, 1],
                    [256, 1, 1],
                    &PDfRmsNormQuant {
                        y_f32: db + df::XN,
                        y_i8: db + df::XN_I8,
                        y_sc: db + df::XN_SC,
                        src: db + df::X,
                        w_bf16: wb + dlo.input_layernorm,
                        row_offset: 0,
                        hidden_size: df_h,
                        batch_ptr: bp8,
                    },
                    true,
                )?;
                self.push_b_i8_gemm_bp(db + df::DYN, wb + dlo.attn_conv_proj, db + df::XN_I8, db + df::XN_SC, df_dyn_dim, df_h, 1.0, 0, bp8, true)?;
                self.push_k(
                    KernelId::DfConv2PreQuant,
                    [8, 1, 1],
                    [256, 1, 1],
                    &PDfConv2PreQuant {
                        y_i8: db + df::CONV_I8,
                        y_sc: db + df::CONV_SC,
                        z: db + df::XN,
                        dyn_in: db + df::DYN,
                        base_k: wb + dlo.attn_conv_base,
                        hidden_size: df_h,
                    },
                    true,
                )?;
                self.push_b_i8_gemm_bp(db + df::Q_RAW, wb + dlo.q_proj, db + df::CONV_I8, db + df::CONV_SC, df_q_dim, df_h, 1.0, 0, bp8, true)?;
                self.push_b_i8_gemm_bp(db + df::K_RAW, wb + dlo.k_proj, db + df::CONV_I8, db + df::CONV_SC, df_kv_dim, df_h, 1.0, 0, bp8, true)?;
                self.push_b_i8_gemm_bp(db + df::V_RAW, wb + dlo.v_proj, db + df::CONV_I8, db + df::CONV_SC, df_kv_dim, df_h, 1.0, 0, bp8, true)?;
                self.push_k(
                    KernelId::DfQkRopeRing,
                    [df_q_heads + df_kv_heads, 8, 1],
                    [128, 1, 1],
                    &PDfQkRopeRing {
                        q_out: db + df::Q_ROT,
                        k_ring: kr,
                        v_ring: vr,
                        q_in: db + df::Q_RAW,
                        k_in: db + df::K_RAW,
                        v_in: db + df::V_RAW,
                        q_norm_w: wb + dlo.q_norm,
                        k_norm_w: wb + dlo.k_norm,
                        pos_ptr: sb + scratch::SCALAR_POS,
                        batch_ptr: bp8,
                        has_q: 1,
                        df_q_heads,
                        df_kv_heads,
                        rope_inv_step: df_rope_inv_step,
                    },
                    true,
                )?;
                self.push_k(
                    KernelId::DfWindowGqa,
                    [df_q_heads, 8, 1],
                    [128, 1, 1],
                    &PDfWindowGqa {
                        attn_out: db + df::ATTN_OUT,
                        q: db + df::Q_ROT,
                        k_ring: kr,
                        v_ring: vr,
                        pos_ptr: sb + scratch::SCALAR_POS,
                        df_q_heads,
                        df_kv_heads,
                    },
                    true,
                )?;
                self.push_b_quant_i8_bp(db + df::CONV_I8, db + df::CONV_SC, db + df::ATTN_OUT, df_q_dim, bp8, 8, true)?;
                self.push_b_i8_gemm_bp(db + df::TMP, wb + dlo.o_proj, db + df::CONV_I8, db + df::CONV_SC, df_h, df_q_dim, 1.0, 0, bp8, true)?;
                self.push_k(
                    KernelId::DfConv2PostAdd,
                    [8, 1, 1],
                    [256, 1, 1],
                    &PDfConv2PostAdd {
                        x: db + df::X,
                        z: db + df::TMP,
                        dyn_in: db + df::DYN,
                        base_k: wb + dlo.attn_conv_base,
                        hidden_size: df_h,
                    },
                    true,
                )?;

                // MLP sublayer wrapped in 2-tap group-16 dynamic conv
                self.push_k(
                    KernelId::DfRmsNormQuant,
                    [8, 1, 1],
                    [256, 1, 1],
                    &PDfRmsNormQuant {
                        y_f32: db + df::XN,
                        y_i8: db + df::XN_I8,
                        y_sc: db + df::XN_SC,
                        src: db + df::X,
                        w_bf16: wb + dlo.post_attention_layernorm,
                        row_offset: 0,
                        hidden_size: df_h,
                        batch_ptr: bp8,
                    },
                    true,
                )?;
                self.push_b_i8_gemm_bp(db + df::DYN, wb + dlo.mlp_conv_proj, db + df::XN_I8, db + df::XN_SC, df_dyn_dim, df_h, 1.0, 0, bp8, true)?;
                self.push_k(
                    KernelId::DfConv2PreQuant,
                    [8, 1, 1],
                    [256, 1, 1],
                    &PDfConv2PreQuant {
                        y_i8: db + df::CONV_I8,
                        y_sc: db + df::CONV_SC,
                        z: db + df::XN,
                        dyn_in: db + df::DYN,
                        base_k: wb + dlo.mlp_conv_base,
                        hidden_size: df_h,
                    },
                    true,
                )?;
                self.push_b_i8_gemm_bp(db + df::GATE, wb + dlo.gate_proj, db + df::CONV_I8, db + df::CONV_SC, df_inter, df_h, 1.0, 0, bp8, true)?;
                self.push_b_i8_gemm_bp(db + df::UP, wb + dlo.up_proj, db + df::CONV_I8, db + df::CONV_SC, df_inter, df_h, 1.0, 0, bp8, true)?;
                self.push_k(
                    KernelId::DfSwigluQuant,
                    [8, 1, 1],
                    [256, 1, 1],
                    &PDfSwigluQuant {
                        h_i8: db + df::H_I8,
                        h_sc: db + df::H_SC,
                        gate: db + df::GATE,
                        up: db + df::UP,
                        df_inter,
                    },
                    true,
                )?;
                self.push_b_i8_gemm_bp(db + df::TMP, wb + dlo.down_proj, db + df::H_I8, db + df::H_SC, df_h, df_inter, 1.0, 0, bp8, true)?;
                self.push_k(
                    KernelId::DfConv2PostAdd,
                    [8, 1, 1],
                    [256, 1, 1],
                    &PDfConv2PostAdd {
                        x: db + df::X,
                        z: db + df::TMP,
                        dyn_in: db + df::DYN,
                        base_k: wb + dlo.mlp_conv_base,
                        hidden_size: df_h,
                    },
                    true,
                )?;
                qmd_count += 19;
            }

            // Rows 1..7 -> norm -> target lm_head (B=7) -> Top-16 -> candidate_selector -> draft_ids[7]!
            self.push_k(
                KernelId::DfRmsNormQuant,
                [7, 1, 1],
                [256, 1, 1],
                &PDfRmsNormQuant {
                    y_f32: db + df::XN,
                    y_i8: db + df::XN_I8,
                    y_sc: db + df::XN_SC,
                    src: db + df::X,
                    w_bf16: wb + dfh.norm,
                    row_offset: 1,
                    hidden_size: df_h,
                    batch_ptr: bp7,
                },
                true,
            )?;
            self.push_b_i8_gemm_bp(
                db + df::LOGITS_B8,
                wb + hdr.lm_head,
                db + df::XN_I8,
                db + df::XN_SC,
                hdr.vocab_size,
                df_h,
                1.0,
                0,
                bp7,
                true,
            )?;
            self.push_k(
                KernelId::DfTop16Stage1,
                [64, 7, 1],
                [256, 1, 1],
                &PDfTop16Stage1 {
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    logits: db + df::LOGITS_B8,
                    batch_ptr: bp7,
                },
                true,
            )?;
            self.push_k(
                KernelId::DfTop16Stage2,
                [7, 1, 1],
                [256, 1, 1],
                &PDfTop16Stage2 {
                    cand_vals: db + df::CAND_VALS,
                    cand_ids: db + df::CAND_IDS,
                    out_argmax: db + df::OUT_ARGMAX,
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    batch_ptr: bp7,
                },
                true,
            )?;
            self.push_b_gemm_bp(
                db + df::SEL_G,
                wb + dfh.sel_hidden_proj,
                db + df::XN,
                256,
                df_h,
                1.0,
                0,
                bp7,
                true,
            )?;
            self.push_k(
                KernelId::DfSelectPath,
                [1, 1, 1],
                [512, 1, 1],
                &PDfSelectPath {
                    draft_ids: db + df::DRAFT_IDS,
                    anchor_id_ptr: sb + scratch::SCALAR_DF_ANCHOR_ID,
                    cand_vals: db + df::CAND_VALS,
                    cand_ids: db + df::CAND_IDS,
                    sel_g: db + df::SEL_G,
                    pred_cb: wb + dfh.sel_pred_codebook,
                    succ_cb: wb + dfh.sel_succ_codebook,
                },
                true,
            )?;
            qmd_count += 6;
            self.df_draft = self.rt.end_chained_graph_slice(dd_start)?;
        }

        // --- Optional Dual Fast T=1 Graphs (0 ms per-request switch alongside T=3!) ---
        if dual_t1 {
            let b1_start = self.rt.begin_chained_graph_slice();
            self.push_k(
                KernelId::InitResHc,
                [h.div_ceil(256), 1, 1],
                [256, 1, 1],
                &PInitResHc {
                    res_hc: sb + scratch::RES_HC,
                    embed_bf16: sb + scratch::EMBED_BF16,
                    hidden_size: h,
                },
                true,
            )?;
            qmd_count += 1;
            let mut g1 = 0u64;
            let mut q1 = 0u64;
            for li in 0..num_layers {
                qmd_count += self.record_decode_layer(hdr, li, true, &mut g1, &mut q1)?;
            }
            self.decode_body_t1 = self.rt.end_chained_graph_slice(b1_start)?;

            let p1_start = self.rt.begin_chained_graph_slice();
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
            qmd_count += 1;
            let mut bg1 = 0u64;
            let mut bq1 = 0u64;
            for li in 0..num_layers {
                qmd_count += self.record_prefill_layer(hdr, li, true, &mut bg1, &mut bq1)?;
            }
            self.prefill_batch_t1 = self.rt.end_chained_graph_slice(p1_start)?;

            if self.df_enabled {
                let vc1_start = self.rt.begin_chained_graph_slice();
                let acc_p = sb + scratch::SCALAR_ACCEPT_LEN;
                let n_gdn_t1 = self.n_gdn_t1;
                self.push_k(
                    KernelId::GdnCommitConvAll,
                    [gdn_qkv.div_ceil(256), n_gdn_t1, 1],
                    [256, 1, 1],
                    &PGdnCommitConvAll {
                        gdn_conv_base: self.gdn_conv_va,
                        save_conv_in_base: db + df::GDN_SAVE_CONV_IN,
                        accept_len_ptr: acc_p,
                        gdn_qkv,
                    },
                    true,
                )?;
                self.push_k(
                    KernelId::GdnCommitSAll,
                    [gdn_v_heads, n_gdn_t1, 1],
                    [512, 1, 1],
                    &PGdnCommitSAll {
                        gdn_s_base: self.gdn_s_va,
                        save_qkv_base: db + df::GDN_SAVE_QKV,
                        save_ab_base: db + df::GDN_SAVE_AB,
                        gdn_param_ptrs: db + df::GDN_PARAM_PTRS_T1,
                        accept_len_ptr: acc_p,
                        gdn_qkv,
                        gdn_k_heads,
                        gdn_v_heads,
                    },
                    true,
                )?;
                self.push_k(
                    KernelId::PleCommitConv,
                    [4, 1, 1],
                    [256, 1, 1],
                    &PPleCommitConv {
                        conv_state: self.ple_conv_va,
                        conv_backup: db + df::PLE_BACKUP,
                        ple_gvn_save: db + df::PLE_GVN_SAVE,
                        pos_ptr: sb + scratch::SCALAR_POS,
                        accept_len_ptr: acc_p,
                        hidden_size: h,
                    },
                    true,
                )?;
                qmd_count += 3;
                self.verify_commit_t1 = self.rt.end_chained_graph_slice(vc1_start)?;
            }
            self.has_dual_t1 = true;
        } else {
            self.has_dual_t1 = false;
        }
        self.active_use_t1 = false;

        // --- Multi-Slot Continuous Batching Graphs (`mb_decode`, `mb_decode_t1`, `mb_head`) ---
        {
            let mb_start = self.rt.begin_chained_graph_slice();
            self.push_k(
                KernelId::BInitResHc,
                [h.div_ceil(256), MAX_BATCH_SLOTS as u32, 1],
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
            qmd_count += 1;
            let mut mg = 0u32;
            let mut mq = 0u32;
            for li in 0..core_start {
                qmd_count += self.record_mb_layer(hdr, li, &mut mg, &mut mq)?;
            }
            if loop_depth > 1 {
                qmd_count += self.record_loop_copy_hc(
                    hdr,
                    sb + scratch::LOOP_ANCHOR,
                    sb + scratch::B_RES_HC,
                    bp,
                    MAX_BATCH_SLOTS as u32,
                )?;
            }
            for pass in 0..loop_depth {
                if pass > 0 {
                    qmd_count += self.record_loop_workspace_entry(hdr, pass - 1, sb + scratch::B_RES_HC, true)?;
                }
                for li in core_start..core_end {
                    if pass > 0
                        && let Some(m_idx) = Self::mixer_slot_for_layer(hdr, li)
                    {
                        qmd_count += self.record_loop_mixer(hdr, pass - 1, m_idx, sb + scratch::B_RES_HC, true)?;
                    }
                    qmd_count += self.record_mb_layer(hdr, li, &mut mg, &mut mq)?;
                }
                if pass + 1 < loop_depth {
                    qmd_count += self.record_loop_copy_hc(
                        hdr,
                        sb + scratch::LOOP_S_PREV,
                        sb + scratch::B_RES_HC,
                        bp,
                        MAX_BATCH_SLOTS as u32,
                    )?;
                }
            }
            for li in core_end..num_layers {
                qmd_count += self.record_mb_layer(hdr, li, &mut mg, &mut mq)?;
            }
            self.mb_decode = self.rt.end_chained_graph_slice(mb_start)?;

            if dual_t1 {
                let mb1_start = self.rt.begin_chained_graph_slice();
                self.push_k(
                    KernelId::BInitResHc,
                    [h.div_ceil(256), MAX_BATCH_SLOTS as u32, 1],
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
                qmd_count += 1;
                let mut mg1 = 0u32;
                let mut mq1 = 0u32;
                for li in 0..num_layers {
                    qmd_count += self.record_mb_layer(hdr, li, &mut mg1, &mut mq1)?;
                }
                self.mb_decode_t1 = self.rt.end_chained_graph_slice(mb1_start)?;
            }

            let mh_start = self.rt.begin_chained_graph_slice();
            qmd_count += self.record_b_hc_block(
                hdr,
                wb + hdr.final_hc_norm,
                wb + hdr.final_hc_down,
                wb + hdr.final_hc_up,
                None,
            )?;
            self.push_b_quant_i8_bp(
                sb + scratch::B_CUR_I8,
                sb + scratch::B_CUR_SC,
                sb + scratch::B_CUR,
                h,
                bp,
                MAX_BATCH_SLOTS as u32,
                true,
            )?;
            self.push_b_i8_gemm_bp(
                db + df::LOGITS_B8,
                wb + hdr.lm_head,
                sb + scratch::B_CUR_I8,
                sb + scratch::B_CUR_SC,
                hdr.vocab_size,
                h,
                1.0,
                0,
                bp,
                true,
            )?;
            self.push_k(
                KernelId::MbArgmaxS1,
                [64, MAX_BATCH_SLOTS as u32, 1],
                [256, 1, 1],
                &PMbArgmaxS1 {
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    logits: db + df::LOGITS_B8,
                    desc: sb + scratch::MB_DESC,
                },
                true,
            )?;
            self.push_k(
                KernelId::BArgmaxS2,
                [MAX_BATCH_SLOTS as u32, 1, 1],
                [64, 1, 1],
                &PBArgmaxS2 {
                    out_argmax: db + df::OUT_ARGMAX,
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    batch_ptr: bp,
                },
                true,
            )?;
            qmd_count += 4;
            self.mb_head = self.rt.end_chained_graph_slice(mh_start)?;
        }

        // Sync all QMD + CB0 descriptors ONCE into GDDR7 VRAM!
        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;

        // Warmup + exact GPU timing summary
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
            dt_vc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify_commit, self.df_commit], 500_000_000)?;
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
        self.rt.memset_vram_dma(bar0, bar1, self.gdn_s_va, self.gdn_s_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, self.gdn_conv_va, self.gdn_conv_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, self.ple_conv_va, self.ple_conv_bytes, 0)?;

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

    #[inline]
    fn active_decode_body(&self) -> GraphSlice {
        if self.active_use_t1 && self.has_dual_t1 {
            self.decode_body_t1
        } else {
            self.decode_body
        }
    }

    #[inline]
    fn active_prefill_batch(&self) -> GraphSlice {
        if self.active_use_t1 && self.has_dual_t1 {
            self.prefill_batch_t1
        } else {
            self.prefill_batch
        }
    }

    #[inline]
    fn active_verify_commit(&self) -> GraphSlice {
        if self.active_use_t1 && self.has_dual_t1 {
            self.verify_commit_t1
        } else {
            self.verify_commit
        }
    }

    /// Handle `MsgType::SessionReset`: zero GDN + PLE recurrent states, select per-request T=1/T=3, and set sampling params.
    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        temp: f32,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        if !self.graph_ready {
            return Err(ExecError::MissingStaticInfo);
        }
        self.pos = 0;
        self.inv_temp = if temp > 1e-5 { 1.0 / temp } else { 0.0 };
        self.rng_seed = seed.max(1);
        self.active_use_t1 = self.has_dual_t1 && req_loop_depth == 1;
        self.active_slots[0].pos = 0;
        self.active_slots[0].inv_temp = self.inv_temp;
        self.active_slots[0].rng_seed = self.rng_seed;
        self.active_slots[0].use_t1 = self.active_use_t1;
        self.rt.memset_vram_dma(bar0, bar1, self.gdn_s_va, self.gdn_s_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, self.gdn_conv_va, self.gdn_conv_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, self.ple_conv_va, self.ple_conv_bytes, 0)?;
        Ok(())
    }

    /// Return `(num_prefix_slots, max_seq_len, kv_token_bytes, prefix_max_seq, num_active_slots)`.
    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32) {
        (
            self.num_prefix_slots as u32,
            self.max_seq_len,
            self.kv_token_bytes,
            self.prefix_max_seq,
            self.num_active_slots as u32,
        )
    }

    /// Reset any active concurrent sequence slot `0..num_active_slots`.
    pub fn reset_active_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        temp: f32,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        let sid = slot_id as usize;
        if !self.graph_ready || sid >= self.num_active_slots || !self.active_slots[sid].allocated {
            return Err(ExecError::MissingStaticInfo);
        }
        let inv_temp = if temp > 1e-5 { 1.0 / temp } else { 0.0 };
        let eff_seed = seed.max(1);
        let use_t1 = self.has_dual_t1 && req_loop_depth == 1;
        let sl = &mut self.active_slots[sid];
        sl.pos = 0;
        sl.inv_temp = inv_temp;
        sl.rng_seed = eff_seed;
        sl.use_t1 = use_t1;
        let gdn_s_va = sl.gdn_s_va;
        let gdn_conv_va = sl.gdn_conv_va;
        let ple_conv_va = sl.ple_conv_va;
        if sid == 0 {
            self.pos = 0;
            self.inv_temp = inv_temp;
            self.rng_seed = eff_seed;
            self.active_use_t1 = use_t1;
        }
        self.rt.memset_vram_dma(bar0, bar1, gdn_s_va, self.gdn_s_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, gdn_conv_va, self.gdn_conv_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, ple_conv_va, self.ple_conv_bytes, 0)?;
        Ok(())
    }

    /// Restore a GDDR7 prefix-cache slot directly into active batch slot `active_slot_id`.
    pub fn restore_prefix_to_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        active_slot_id: u32,
        cache_slot_id: u32,
        temp: f32,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        let aid = active_slot_id as usize;
        let cid = cache_slot_id as usize;
        if !self.graph_ready
            || aid >= self.num_active_slots
            || !self.active_slots[aid].allocated
            || cid >= self.num_prefix_slots
        {
            return Err(ExecError::MissingStaticInfo);
        }
        if aid == 0 {
            let res = self.restore_prefix_slot(bar0, bar1, cache_slot_id, temp, seed, req_loop_depth)?;
            self.active_slots[0].pos = self.pos;
            self.active_slots[0].inv_temp = self.inv_temp;
            self.active_slots[0].rng_seed = self.rng_seed;
            self.active_slots[0].use_t1 = self.active_use_t1;
            return Ok(res);
        }
        let cslot = self.prefix_slots[cid];
        let aslot = self.active_slots[aid];
        let want_t1 = self.has_dual_t1 && req_loop_depth == 1;
        if !cslot.valid || cslot.use_t1 != want_t1 || cslot.saved_pos > aslot.max_seq {
            return Err(ExecError::MissingStaticInfo);
        }

        let n_gdn = if want_t1 { self.n_gdn_t1 } else { self.n_gdn_total } as u64;
        let n_qsa = if want_t1 { self.n_qsa_t1 } else { self.n_qsa_total } as usize;
        let gdn_s_len = n_gdn * self.gdn_layer_s_bytes;
        let gdn_conv_len = n_gdn * self.gdn_layer_conv_bytes;
        let ple_len = self.ple_conv_bytes;

        let mut ops = [(0u64, 0u64, 0u64); 128];
        let mut n_ops = 0usize;
        let mut push_op = |dst: u64, src: u64, len: u64| {
            if len > 0 && n_ops < ops.len() {
                ops[n_ops] = (dst, src, len);
                n_ops += 1;
            }
        };
        push_op(aslot.gdn_s_va, cslot.gdn_s_va, gdn_s_len);
        push_op(aslot.gdn_conv_va, cslot.gdn_conv_va, gdn_conv_len);
        push_op(aslot.ple_conv_va, cslot.ple_conv_va, ple_len);

        let active_head_stride = (aslot.max_seq as u64) * (self.kv_token_bytes as u64);
        let cache_head_stride = (self.prefix_max_seq as u64) * (self.kv_token_bytes as u64);
        let copy_len = (cslot.saved_pos as u64) * (self.kv_token_bytes as u64);
        if copy_len > 0 {
            let n_heads = n_qsa * 2;
            for h in 0..n_heads {
                let a_off = (h as u64) * active_head_stride;
                let c_off = (h as u64) * cache_head_stride;
                push_op(aslot.k_cache_va + a_off, cslot.k_cache_va + c_off, copy_len);
                push_op(aslot.v_cache_va + a_off, cslot.v_cache_va + c_off, copy_len);
            }
        }
        let t0 = chaos::time::now_ns();
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);

        let sl = &mut self.active_slots[aid];
        sl.pos = cslot.saved_pos;
        sl.inv_temp = if temp > 1e-5 { 1.0 / temp } else { 0.0 };
        sl.rng_seed = seed.max(1);
        sl.use_t1 = want_t1;
        Ok((cslot.saved_pos, dt_ns))
    }

    /// Execute one batched forward + sample step across `1..=4` independent active slots simultaneously.
    pub fn step_multi_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        lane_slots: &[u32],
        use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let pair_sz = hdr.pair_bytes();
        let b = lane_slots.len();
        if !self.graph_ready || b == 0 || b > MAX_BATCH_SLOTS || pairs_bytes.len() < b * pair_sz {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut desc = MbBatchDesc {
            batch_size: b as u32,
            ..Default::default()
        };
        for (bi, &sid_u32) in lane_slots.iter().enumerate() {
            let sid = sid_u32 as usize;
            if sid >= self.num_active_slots || !self.active_slots[sid].allocated {
                return Err(ExecError::MissingStaticInfo);
            }
            let sl = self.active_slots[sid];
            if sl.pos >= sl.max_seq {
                return Err(ExecError::DmaOutOfMemory);
            }
            desc.pos[bi] = sl.pos;
            desc.kv_max_seq[bi] = sl.max_seq;
            desc.inv_temp[bi] = sl.inv_temp;
            desc.seed[bi] = sl.rng_seed;
            desc.gdn_s_base[bi] = sl.gdn_s_va;
            desc.gdn_conv_base[bi] = sl.gdn_conv_va;
            desc.ple_conv_base[bi] = sl.ple_conv_va;
            desc.k_cache_base[bi] = sl.k_cache_va;
            desc.v_cache_base[bi] = sl.v_cache_va;
        }

        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::B_PAIRS_BF16, &pairs_bytes[..b * pair_sz])?;
        let pkt = Self::make_scalar_pkt(0, 0.0, 1, b as u32, 0, 0, b as u32, 0);
        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)?;
        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::MB_DESC, param_bytes(&desc))?;

        let body = if use_t1 && self.has_dual_t1 {
            self.mb_decode_t1
        } else {
            self.mb_decode
        };
        let dt_ns = self.rt.submit_slices_and_wait(bar0, bar1, &[body, self.mb_head], 2_000_000_000)?;

        let mut raw = [0u8; 16];
        self.rt.download_vram_dma(bar0, bar1, self.df_va + df::OUT_ARGMAX, &mut raw)?;
        let mut out_toks = [0u32; MAX_BATCH_SLOTS];
        for bi in 0..b {
            out_toks[bi] = u32::from_le_bytes(raw[bi * 4..bi * 4 + 4].try_into().unwrap());
            let sid = lane_slots[bi] as usize;
            self.active_slots[sid].pos += 1;
            if sid == 0 {
                self.pos = self.active_slots[0].pos;
            }
        }
        Ok((out_toks, dt_ns))
    }

    fn copy_prefix_state(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_idx: usize,
        pos: u32,
        use_t1: bool,
        save: bool,
    ) -> Result<u64, ExecError> {
        if slot_idx >= self.num_prefix_slots {
            return Err(ExecError::DmaOutOfMemory);
        }
        let slot = self.prefix_slots[slot_idx];
        let n_gdn = if use_t1 { self.n_gdn_t1 } else { self.n_gdn_total } as u64;
        let n_qsa = if use_t1 { self.n_qsa_t1 } else { self.n_qsa_total } as usize;
        let gdn_s_len = n_gdn * self.gdn_layer_s_bytes;
        let gdn_conv_len = n_gdn * self.gdn_layer_conv_bytes;
        let ple_len = self.ple_conv_bytes;
        let df_ring_len = (DF2_NUM_LAYERS as u64) * self.df_ring_layer_stride;

        // 2 (gdn_s, gdn_conv) + 1 (ple) + 2 (df rings) + up to 24*2*2 (QSA K/V heads) <= 104 ops.
        let mut ops = [(0u64, 0u64, 0u64); 128];
        let mut n_ops = 0usize;
        let mut push_op = |a: u64, b: u64, len: u64| {
            if len > 0 && n_ops < ops.len() {
                // save: dst=slot (b), src=active (a); restore: dst=active (a), src=slot (b).
                ops[n_ops] = if save { (b, a, len) } else { (a, b, len) };
                n_ops += 1;
            }
        };

        push_op(self.gdn_s_va, slot.gdn_s_va, gdn_s_len);
        push_op(self.gdn_conv_va, slot.gdn_conv_va, gdn_conv_len);
        push_op(self.ple_conv_va, slot.ple_conv_va, ple_len);
        if self.df_enabled {
            push_op(self.df_k_ring_va, slot.df_k_ring_va, df_ring_len);
            push_op(self.df_v_ring_va, slot.df_v_ring_va, df_ring_len);
        }

        let active_head_stride = (self.max_seq_len as u64) * (self.kv_token_bytes as u64);
        let slot_head_stride = (self.prefix_max_seq as u64) * (self.kv_token_bytes as u64);
        let copy_len = (pos as u64) * (self.kv_token_bytes as u64);
        if copy_len > 0 {
            let n_heads = n_qsa * 2;
            for h in 0..n_heads {
                let a_off = (h as u64) * active_head_stride;
                let s_off = (h as u64) * slot_head_stride;
                push_op(self.k_cache_va + a_off, slot.k_cache_va + s_off, copy_len);
                push_op(self.v_cache_va + a_off, slot.v_cache_va + s_off, copy_len);
            }
        }

        let t0 = chaos::time::now_ns();
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        Ok(chaos::time::now_ns().saturating_sub(t0))
    }

    /// Snapshot current active GDN/PLE/DFlash2/QSA-KV state into GDDR7 prefix cache slot `slot_id`.
    pub fn save_prefix_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready
            || idx >= self.num_prefix_slots
            || self.pos == 0
            || self.pos > self.prefix_max_seq
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.pos;
        let use_t1 = self.active_use_t1;
        let dt_ns = self.copy_prefix_state(bar0, bar1, idx, pos, use_t1, true)?;
        self.prefix_slots[idx].saved_pos = pos;
        self.prefix_slots[idx].use_t1 = use_t1;
        self.prefix_slots[idx].valid = true;
        Ok((pos, dt_ns))
    }

    /// Restore a GDDR7 prefix cache slot into active session state and configure sampling params.
    pub fn restore_prefix_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        temp: f32,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
        let want_t1 = self.has_dual_t1 && req_loop_depth == 1;
        if !slot.valid || slot.use_t1 != want_t1 {
            return Err(ExecError::MissingStaticInfo);
        }
        let dt_ns = self.copy_prefix_state(bar0, bar1, idx, slot.saved_pos, want_t1, false)?;
        self.pos = slot.saved_pos;
        self.inv_temp = if temp > 1e-5 { 1.0 / temp } else { 0.0 };
        self.rng_seed = seed.max(1);
        self.active_use_t1 = want_t1;
        Ok((slot.saved_pos, dt_ns))
    }

    /// Upload the static `<|MASK|>` BF16 embedding row (`hidden_size * 2` B) once for DFlash2 drafting.
    pub fn set_df_mask(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        mask_bf16: &[u8],
    ) -> Result<(), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let emb_bytes = hdr.embed_bytes();
        if !self.graph_ready || !self.df_enabled || mask_bf16.len() < emb_bytes {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(bar0, bar1, self.df_va + df::MASK_BF16, &mask_bf16[..emb_bytes])
    }

    /// Draft 7 candidate tokens from `anchor_id` (`anchor_bf16`, `hidden_size * 2` B) at `self.pos`.
    pub fn step_draft(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_id: u32,
        anchor_bf16: &[u8],
    ) -> Result<([u32; 7], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let emb_bytes = hdr.embed_bytes();
        if !self.graph_ready || !self.df_enabled || anchor_bf16.len() < emb_bytes {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(bar0, bar1, self.df_va + df::ANCHOR_BF16, &anchor_bf16[..emb_bytes])?;
        let pkt = Self::make_scalar_pkt(self.pos, self.inv_temp, self.rng_seed, 8, 0, 0, 8, anchor_id);
        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)?;

        let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[self.df_draft], 500_000_000)?;
        let mut raw = [0u8; 28];
        self.rt.download_vram_dma(bar0, bar1, self.df_va + df::DRAFT_IDS, &mut raw)?;
        let mut ids = [0u32; 7];
        for i in 0..7 {
            ids[i] = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
        }
        Ok((ids, dt))
    }

    /// Verify a block of `batch` tokens (`[anchor, draft_0..draft_{batch-2}]`, `2 <= batch <= 8`),
    /// accept matching prefix + 1 bonus token, commit exact target + DFlash2 states, and return
    /// `(accept_len, out_tokens[0..8], total_gpu_ns)`.
    pub fn step_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        batch: u32,
        draft_ids: &[u32; 7],
    ) -> Result<(u32, [u32; 8], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        if !self.graph_ready || !self.df_enabled || batch < 2 || batch > 8 {
            return Err(ExecError::MissingStaticInfo);
        }
        let byte_len = (batch as usize) * hdr.pair_bytes();
        if pairs_bytes.len() < byte_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        if self.pos.saturating_add(batch) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }

        // 1. Run target verify_batch (output-only for GDN/PLE states) + verify_head (greedy / exact Gumbel-max).
        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::B_PAIRS_BF16, &pairs_bytes[..byte_len])?;
        let pkt = Self::make_scalar_pkt(self.pos, self.inv_temp, self.rng_seed, batch, 1, 0, batch, 0);
        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)?;
        let prefill_s = self.active_prefill_batch();
        let dt1 = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[prefill_s, self.verify_head],
            2_000_000_000,
        )?;

        let mut raw = [0u8; 32];
        self.rt.download_vram_dma(bar0, bar1, self.df_va + df::OUT_ARGMAX, &mut raw)?;
        let mut target_toks = [0u32; 8];
        for i in 0..8 {
            target_toks[i] = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
        }

        // 2. Acceptance: anchor (b=0) always produces target_toks[0]; each matching draft unlocks next!
        //    For temp > 0, target_toks[b] uses exact Gumbel-max -> P(accept d)=p(d) and exact conditional resample!
        let mut accept_len = 1u32;
        while accept_len < batch {
            let idx = (accept_len - 1) as usize;
            if target_toks[idx] == draft_ids[idx] {
                accept_len += 1;
            } else {
                break;
            }
        }

        // 3. Commit EXACT accept_len tokens to GDN conv/S, PLE conv, and DFlash2 5-layer KV rings!
        let pkt_c = Self::make_scalar_pkt(self.pos, self.inv_temp, self.rng_seed, batch, 1, accept_len, accept_len, 0);
        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt_c)?;
        let vc_s = self.active_verify_commit();
        let dt2 = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[vc_s, self.df_commit],
            500_000_000,
        )?;
        self.pos += accept_len;
        self.active_slots[0].pos = self.pos;
        Ok((accept_len, target_toks, dt1.saturating_add(dt2)))
    }

    /// Execute one or more tokens from the bulk `(embed_bf16[2*H B], ple_bf16[2*H B])` array.
    pub fn step_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        if !self.graph_ready || token_count == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let pair_sz = hdr.pair_bytes();
        let total = token_count as usize;
        if pairs_bytes.len() < total * pair_sz {
            return Err(ExecError::DmaOutOfMemory);
        }
        if self.pos.saturating_add(token_count) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }

        let prefill_s = self.active_prefill_batch();
        let decode_s = self.active_decode_body();
        let mut total_gpu_ns = 0u64;
        let prefill_end = if want_sample { total - 1 } else { total };
        let mut idx = 0usize;

        while idx < prefill_end {
            let rem = prefill_end - idx;
            if rem >= 2 {
                let batch = rem.min(PREFILL_MAX_BATCH);
                let chunk = &pairs_bytes[idx * pair_sz..(idx + batch) * pair_sz];
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::B_PAIRS_BF16, chunk)?;

                let pkt = Self::make_scalar_pkt(self.pos, self.inv_temp, 0, batch as u32, 0, 0, batch as u32, 0);
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)?;

                let dt = if self.df_enabled {
                    self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[prefill_s, self.df_commit],
                        2_000_000_000,
                    )?
                } else {
                    self.rt.submit_slices_and_wait(bar0, bar1, &[prefill_s], 2_000_000_000)?
                };
                total_gpu_ns = total_gpu_ns.saturating_add(dt);
                self.pos += batch as u32;
                idx += batch;
            } else {
                let pair = &pairs_bytes[idx * pair_sz..(idx + 1) * pair_sz];
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::EMBED_BF16, pair)?;

                let pkt = Self::make_scalar_pkt(self.pos, self.inv_temp, 0, 1, 0, 0, 1, 0);
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)?;

                let dt = if self.df_enabled {
                    self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[decode_s, self.df_commit],
                        500_000_000,
                    )?
                } else {
                    self.rt.submit_slices_and_wait(bar0, bar1, &[decode_s], 500_000_000)?
                };
                total_gpu_ns = total_gpu_ns.saturating_add(dt);
                self.pos += 1;
                idx += 1;
            }
        }

        let mut out_tok = 0u32;
        if want_sample {
            let pair = &pairs_bytes[(total - 1) * pair_sz..total * pair_sz];
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::EMBED_BF16, pair)?;

            let step_seed = self
                .rng_seed
                .wrapping_add((self.pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let pkt = Self::make_scalar_pkt(self.pos, self.inv_temp, step_seed, 1, 0, 0, 1, 0);
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)?;

            let dt = if self.df_enabled {
                self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[decode_s, self.decode_head, self.df_commit],
                    500_000_000,
                )?
            } else {
                self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[decode_s, self.decode_head],
                    500_000_000,
                )?
            };
            total_gpu_ns = total_gpu_ns.saturating_add(dt);
            self.pos += 1;

            let mut tok_bytes = [0u8; 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_OUT_TOK,
                &mut tok_bytes,
            )?;
            out_tok = u32::from_le_bytes(tok_bytes);
        }
        self.active_slots[0].pos = self.pos;
        Ok((out_tok, total_gpu_ns))
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}
