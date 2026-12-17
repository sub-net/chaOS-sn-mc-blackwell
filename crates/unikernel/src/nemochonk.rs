//! Bare-metal Ring-0 Mistral 5 NemoChonk-Nano-95B (`CHNC4MX4`) inference engine
//! on `BlackwellRuntime` (`sm_120a`, native MXFP4 routed experts, GDP rank-3
//! Householder linear attention, DSA FP8 top-2048 sparse MQA, 3-stream wide residual).

use core::mem::size_of;

use chaos::dma::DmaAllocator;
use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::{BlackwellRuntime, GraphSlice};
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::nemochonk::{
    DENSE_INTER, DSA_FP8_ROW_BYTES, DSA_TOPK, EXPERT_INTER, EXPERT_LATENT, FFN_DENSE, FFN_MOE,
    GDP_LAYER_STATE_BYTES, GDP_STATE_S_OFF, GDP_TOTAL_STATE_BYTES, HIDDEN_SIZE, KernelMeta,
    MIXER_DSA, MIXER_GDP, NC_MAX_BATCH, NUM_BLOCKS, NUM_DSA_LAYERS, NUM_EXPERTS, NUM_KERNELS,
    NcKernelId, NemoChonkHeader, PNcBf16Linear, PNcClampedRelu2, PNcDsaIndexScore, PNcDsaMqaAttn,
    PNcDsaStoreFp8, PNcDsaTopk2048, PNcGdpConvSilu, PNcGdpGatedNorm, PNcGdpRecur, PNcInitWide,
    PNcLayerNorm, PNcLmHeadSample1, PNcLmHeadSample2, PNcMoeGroupCsr, PNcMoeMixNormBatch,
    PNcMoeMxfp4Batch, PNcMoeMxfp4Decode, PNcMoeRouter, PNcWideReadNorm, PNcWideWrite,
    parse_kernel_bundle, scratch,
};

const DEFAULT_NC_MAX_SEQ: u32 = 131_072;
const MAX_NC_MAX_SEQ: u32 = 1_048_576;
const MAX_NC_PREFIX_SLOTS: usize = 8;
const SPARSE_CHUNK: usize = 32;
/// Dedicated 1.5 MiB staging buffer inside the 128 MiB scratch arena (`0x0770_0000..0x0788_0000`).
const PF_STAGE_BF16: u64 = 0x0770_0000;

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
    dsa_kv_va: u64,
    saved_pos: u32,
    valid: bool,
}

pub struct NemoChonkEngine {
    pub rt: BlackwellRuntime,
    kernels_meta: [KernelMeta; NUM_KERNELS],
    kernel_vas: [u64; NUM_KERNELS],
    header: Option<&'static NemoChonkHeader>,
    max_seq_len: u32,
    weights_va: u64,
    weights_bytes: u64,
    scratch_va: u64,
    gdp_state_va: u64,
    dsa_kv_va: u64,
    dsa_layer_kv_bytes: u64,
    prefix_slots: [NcPrefixSlot; MAX_NC_PREFIX_SLOTS],
    num_prefix_slots: usize,
    // Pre-recorded GDDR7 hardware-chained QMD slices
    decode_body: GraphSlice,
    prefill_dense_body: GraphSlice,
    prefill_sparse_segs: [GraphSlice; NUM_DSA_LAYERS + 1],
    dsa_idx_row: [[GraphSlice; SPARSE_CHUNK]; NUM_DSA_LAYERS],
    lm_head_sample: GraphSlice,
    graph_ready: bool,
    recorded_qmds: usize,
    pos: u32,
    inv_temp: f32,
    rng_seed: u64,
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
            "[nc]   loaded {} sm_120a kernels ({} B) @ {:#018x}, scratch @ {:#018x}",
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
            max_seq_len: DEFAULT_NC_MAX_SEQ,
            weights_va: 0,
            weights_bytes: 0,
            scratch_va,
            gdp_state_va: 0,
            dsa_kv_va: 0,
            dsa_layer_kv_bytes: 0,
            prefix_slots: [NcPrefixSlot::default(); MAX_NC_PREFIX_SLOTS],
            num_prefix_slots: 0,
            decode_body: GraphSlice::default(),
            prefill_dense_body: GraphSlice::default(),
            prefill_sparse_segs: [GraphSlice::default(); NUM_DSA_LAYERS + 1],
            dsa_idx_row: [[GraphSlice::default(); SPARSE_CHUNK]; NUM_DSA_LAYERS],
            lm_head_sample: GraphSlice::default(),
            graph_ready: false,
            recorded_qmds: 0,
            pos: 0,
            inv_temp: 0.0,
            rng_seed: 1,
            gpu_fault_count: 0,
        };

        // Quick 1-ms boot sanity check: InitWide + WideReadNorm on an all-1.0 BF16 vector.
        let mut ones_bf16 = [0u8; HIDDEN_SIZE * 2];
        for i in 0..HIDDEN_SIZE {
            ones_bf16[i * 2..i * 2 + 2].copy_from_slice(&0x3F80u16.to_le_bytes());
        }
        let mut ones_f32 = [0u8; HIDDEN_SIZE * 4];
        for i in 0..HIDDEN_SIZE {
            ones_f32[i * 4..i * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        let mut zeros_logit = [0u8; 12]; // sigmoid(0)=0.5 -> 1.5*1.0 -> RMSNorm -> 1.0
        for i in 0..3 {
            zeros_logit[i * 4..i * 4 + 4].copy_from_slice(&0.0f32.to_le_bytes());
        }
        let mut pkt = [0u8; 16];
        pkt[4..8].copy_from_slice(&1u32.to_le_bytes()); // SCALAR_BATCH = 1
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::SCALARS, &pkt)?;
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::EMBED_BF16, &ones_bf16)?;
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::SKIP_BUF, &zeros_logit)?;
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::UPDATE_BUF, &ones_f32)?;

        eng.rt.begin_compute_batch();
        let s0 = eng.rt.begin_graph_slice();
        eng.push_k(
            NcKernelId::InitWide,
            [12, 1, 1],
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
            },
            true,
        )?;
        let slice = eng.rt.end_graph_slice(s0);
        eng.rt.sync_graphs_to_vram(bar0, bar1)?;
        let dt = eng.rt.submit_slices_and_wait(bar0, bar1, &[slice], 50_000_000)?;
        let mut check = [0u8; 4];
        eng.rt.download_vram_dma(bar0, bar1, scratch_va + scratch::X_BUF, &mut check)?;
        kprintln!(
            "[nc]   boot self-test OK: dt={}ns norm_v0={}",
            dt,
            f32::from_le_bytes(check)
        );
        eng.recorded_qmds = 0;

        Ok(eng)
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
        self.recorded_qmds += 1;
        Ok(())
    }

    #[inline]
    fn push_linear(
        &mut self,
        batched: bool,
        max_b: u32,
        out: u64,
        x: u64,
        w: u64,
        n_out: u32,
        k_in: u32,
    ) -> Result<(), ExecError> {
        let p = PNcBf16Linear {
            out,
            x,
            w,
            batch_ptr: self.scratch_va + scratch::SCALAR_BATCH,
            n_out,
            k_in,
        };
        if batched {
            self.push_k(
                NcKernelId::Bf16Gemm,
                [n_out.div_ceil(64), max_b.div_ceil(32), 1],
                [128, 1, 1],
                &p,
                true,
            )
        } else {
            self.push_k(
                NcKernelId::Bf16Matvec,
                [n_out.div_ceil(4), 1, 1],
                [128, 1, 1],
                &p,
                true,
            )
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
        _want_vision: bool,
    ) -> Result<(), ExecError> {
        if hdr_bytes.len() < NemoChonkHeader::SIZE {
            return Err(ExecError::MissingStaticInfo);
        }
        let hdr: &'static NemoChonkHeader = unsafe {
            let dst = core::ptr::addr_of_mut!(NC_HEADER_BUF.0) as *mut u8;
            core::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), dst, NemoChonkHeader::SIZE);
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

            let (_, gdp_state_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, GDP_TOTAL_STATE_BYTES, 2 * 1024 * 1024)?;

            let dsa_layer_kv_bytes = ((max_seq as u64) * (DSA_FP8_ROW_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_total_kv_bytes = (NUM_DSA_LAYERS as u64) * dsa_layer_kv_bytes;
            let (_, dsa_kv_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, dsa_total_kv_bytes, 2 * 1024 * 1024)?;

            // Allocate prefix cache slots from remaining VRAM while keeping >= 1 GiB free reserve.
            let reserve: u64 = 1024 * 1024 * 1024;
            let per_slot_bytes = GDP_TOTAL_STATE_BYTES + dsa_total_kv_bytes;
            let mut n_slots = 0usize;
            while n_slots < MAX_NC_PREFIX_SLOTS
                && self.rt.free_vram_bytes() >= per_slot_bytes.saturating_add(reserve)
            {
                let (_, pgdp) = self
                    .rt
                    .alloc_vram_mapped_deferred(bar0, GDP_TOTAL_STATE_BYTES, 2 * 1024 * 1024)?;
                let (_, pkv) = self
                    .rt
                    .alloc_vram_mapped_deferred(bar0, dsa_total_kv_bytes, 2 * 1024 * 1024)?;
                self.prefix_slots[n_slots] = NcPrefixSlot {
                    gdp_state_va: pgdp,
                    dsa_kv_va: pkv,
                    saved_pos: 0,
                    valid: false,
                };
                n_slots += 1;
            }
            self.rt.flush_mmu(bar0)?;

            self.weights_va = weights_va;
            self.weights_bytes = w_bytes;
            self.gdp_state_va = gdp_state_va;
            self.dsa_kv_va = dsa_kv_va;
            self.dsa_layer_kv_bytes = dsa_layer_kv_bytes;
            self.num_prefix_slots = n_slots;
            self.max_seq_len = max_seq;

            self.rt
                .memset_vram_dma(bar0, bar1, gdp_state_va, GDP_TOTAL_STATE_BYTES, 0)?;

            kprintln!(
                "[nc]   VRAM mapped ({}blk/H={}/{}E/K={}): weights={} MiB @ {:#x} | GDP={} MiB | DSA_KV(8L FP8, {}K)={} MiB | PrefixSlots={} ({} MiB free)",
                hdr.num_blocks,
                hdr.hidden_size,
                hdr.num_experts,
                hdr.top_k,
                w_bytes / (1024 * 1024),
                weights_va,
                GDP_TOTAL_STATE_BYTES / (1024 * 1024),
                max_seq / 1024,
                dsa_total_kv_bytes / (1024 * 1024),
                n_slots,
                self.rt.free_vram_bytes() / (1024 * 1024),
            );
        }

        self.header = Some(hdr);
        self.graph_ready = false;
        self.pos = 0;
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

    fn record_block_prefix_before_mqa(
        &mut self,
        hdr: &NemoChonkHeader,
        bi: usize,
        batched: bool,
        max_b: u32,
        include_dsa_row0_idx: bool,
    ) -> Result<(), ExecError> {
        let b = &hdr.blocks[bi];
        let w = self.weights_va;
        let s = self.scratch_va;

        // 1. Read wide residual for mixer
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
            },
            true,
        )?;

        // 2. Shortcut MoE pre-mixer read (reads streams BEFORE mixer writes!)
        if b.ffn_kind == FFN_MOE {
            self.push_k(
                NcKernelId::WideReadNorm,
                [max_b, 1, 1],
                [256, 1, 1],
                &PNcWideReadNorm {
                    out_x: s + scratch::SKIP_BUF,
                    streams: s + scratch::STREAMS,
                    read_logit: w + b.sc_read_logit,
                    norm_w: w + b.sc_norm,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
        }

        // 3. Mixer projections + recurrence / DSA store+indexer
        if b.mixer_kind == MIXER_GDP {
            let st_base = self.gdp_state_va + (b.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
            self.push_linear(batched, max_b, s + scratch::MIX_Q, s + scratch::X_BUF, w + b.wq, 3072, HIDDEN_SIZE as u32)?;
            self.push_linear(batched, max_b, s + scratch::MIX_K, s + scratch::X_BUF, w + b.wk, 9216, HIDDEN_SIZE as u32)?;
            self.push_linear(batched, max_b, s + scratch::MIX_V, s + scratch::X_BUF, w + b.wv, 4608, HIDDEN_SIZE as u32)?;
            self.push_linear(batched, max_b, s + scratch::MIX_GATE, s + scratch::X_BUF, w + b.wo_gate, 1536, HIDDEN_SIZE as u32)?;
            self.push_linear(batched, max_b, s + scratch::MIX_BETA, s + scratch::X_BUF, w + b.w_beta, 72, HIDDEN_SIZE as u32)?;
            self.push_linear(batched, max_b, s + scratch::MIX_DECAY, s + scratch::X_BUF, w + b.w_decay, 24, HIDDEN_SIZE as u32)?;

            self.push_k(
                NcKernelId::GdpConvSilu,
                [42, 1, 1],
                [128, 1, 1],
                &PNcGdpConvSilu {
                    q: s + scratch::MIX_Q,
                    k: s + scratch::MIX_K,
                    v: s + scratch::MIX_V,
                    beta: s + scratch::MIX_BETA,
                    decay: s + scratch::MIX_DECAY,
                    conv_q_w: w + b.q_conv1d,
                    conv_k_w: w + b.k_conv1d,
                    conv_v_w: w + b.v_conv1d,
                    a_log: w + b.a_log,
                    dt_bias: w + b.dt_bias,
                    state_base: st_base,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::GdpRecur,
                [16, 24, 1],
                [128, 1, 1],
                &PNcGdpRecur {
                    y: s + scratch::MIX_Y,
                    q: s + scratch::MIX_Q,
                    k: s + scratch::MIX_K,
                    v: s + scratch::MIX_V,
                    gate: s + scratch::MIX_GATE,
                    beta: s + scratch::MIX_BETA,
                    decay: s + scratch::MIX_DECAY,
                    state_s: st_base + GDP_STATE_S_OFF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::GdpGatedNorm,
                [24, max_b, 1],
                [32, 1, 1],
                &PNcGdpGatedNorm {
                    y: s + scratch::MIX_Y,
                    o_norm: w + b.o_norm,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
            self.push_linear(batched, max_b, s + scratch::UPDATE_BUF, s + scratch::MIX_Y, w + b.wo, HIDDEN_SIZE as u32, 1536)?;
            self.push_k(
                NcKernelId::WideWrite,
                [12, max_b, 1],
                [256, 1, 1],
                &PNcWideWrite {
                    streams: s + scratch::STREAMS,
                    write_logit: w + b.mixer_write_logit,
                    retention_logit: w + b.mixer_retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra: 0,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
        } else {
            debug_assert_eq!(b.mixer_kind, MIXER_DSA);
            let kv_base = self.dsa_kv_va + (b.mixer_idx as u64) * self.dsa_layer_kv_bytes;
            self.push_linear(batched, max_b, s + scratch::MIX_Q, s + scratch::X_BUF, w + b.wq, 4096, HIDDEN_SIZE as u32)?;
            self.push_linear(batched, max_b, s + scratch::MIX_K, s + scratch::X_BUF, w + b.wk, 256, HIDDEN_SIZE as u32)?;
            self.push_linear(batched, max_b, s + scratch::MIX_V, s + scratch::X_BUF, w + b.wv, 256, HIDDEN_SIZE as u32)?;
            // Always compute & store index key `ik` so prefix remains valid past 2048 tokens.
            self.push_linear(batched, max_b, s + scratch::IDX_TMP, s + scratch::X_BUF, w + b.idx_wk, 128, HIDDEN_SIZE as u32)?;
            self.push_k(
                NcKernelId::LayerNorm,
                [max_b, 1, 1],
                [128, 1, 1],
                &PNcLayerNorm {
                    out: s + scratch::IDX_IK,
                    x: s + scratch::IDX_TMP,
                    w: w + b.idx_k_norm_w,
                    b: w + b.idx_k_norm_b,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    dim: 128,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DsaStoreFp8,
                [max_b, 1, 1],
                [160, 1, 1],
                &PNcDsaStoreFp8 {
                    k: s + scratch::MIX_K,
                    v: s + scratch::MIX_V,
                    ik: s + scratch::IDX_IK,
                    kv_layer_base: kv_base,
                    pos_ptr: s + scratch::SCALAR_POS,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
            // Compute indexer queries & weights (cheap: 1x LN + 512x3072 + 4x3072).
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
                    _pad: 0,
                },
                true,
            )?;
            self.push_linear(batched, max_b, s + scratch::IDX_IQ, s + scratch::IDX_TMP, w + b.idx_wq_b, 512, HIDDEN_SIZE as u32)?;
            self.push_linear(batched, max_b, s + scratch::IDX_IW, s + scratch::X_BUF, w + b.idx_weights_proj, 4, HIDDEN_SIZE as u32)?;

            if include_dsa_row0_idx {
                self.push_k(
                    NcKernelId::DsaIndexScore,
                    [256, 1, 1],
                    [256, 1, 1],
                    &PNcDsaIndexScore {
                        scores_out: s + scratch::IDX_SCORES,
                        iq: s + scratch::IDX_IQ,
                        iw: s + scratch::IDX_IW,
                        kv_layer_base: kv_base,
                        pos_ptr: s + scratch::SCALAR_POS,
                        row_idx: 0,
                        _pad: 0,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaTopk2048,
                    [1, 1, 1],
                    [512, 1, 1],
                    &PNcDsaTopk2048 {
                        topk_ids_out: s + scratch::IDX_TOPK_IDS,
                        scores_in: s + scratch::IDX_SCORES,
                        pos_ptr: s + scratch::SCALAR_POS,
                        row_idx: 0,
                        _pad: 0,
                    },
                    true,
                )?;
            }
        }
        Ok(())
    }

    fn record_block_post_mqa_and_ffn(
        &mut self,
        hdr: &NemoChonkHeader,
        bi: usize,
        batched: bool,
        max_b: u32,
    ) -> Result<(), ExecError> {
        let b = &hdr.blocks[bi];
        let w = self.weights_va;
        let s = self.scratch_va;

        if b.mixer_kind == MIXER_DSA {
            let kv_base = self.dsa_kv_va + (b.mixer_idx as u64) * self.dsa_layer_kv_bytes;
            self.push_k(
                NcKernelId::DsaMqaAttn,
                [16, max_b, 1],
                [128, 1, 1],
                &PNcDsaMqaAttn {
                    y_out: s + scratch::MIX_Y,
                    q: s + scratch::MIX_Q,
                    kv_layer_base: kv_base,
                    topk_ids: s + scratch::IDX_TOPK_IDS,
                    pos_ptr: s + scratch::SCALAR_POS,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
            self.push_linear(batched, max_b, s + scratch::UPDATE_BUF, s + scratch::MIX_Y, w + b.wo, HIDDEN_SIZE as u32, 4096)?;
            self.push_k(
                NcKernelId::WideWrite,
                [12, max_b, 1],
                [256, 1, 1],
                &PNcWideWrite {
                    streams: s + scratch::STREAMS,
                    write_logit: w + b.mixer_write_logit,
                    retention_logit: w + b.mixer_retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra: 0,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
        }

        if b.ffn_kind == FFN_DENSE {
            self.push_k(
                NcKernelId::WideReadNorm,
                [max_b, 1, 1],
                [256, 1, 1],
                &PNcWideReadNorm {
                    out_x: s + scratch::X_BUF,
                    streams: s + scratch::STREAMS,
                    read_logit: w + b.ffn_read_logit,
                    norm_w: w + b.ffn_norm,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
            self.push_linear(batched, max_b, s + scratch::FFN_HIDDEN, s + scratch::X_BUF, w + b.ffn_w1, DENSE_INTER as u32, HIDDEN_SIZE as u32)?;
            self.push_k(
                NcKernelId::ClampedRelu2,
                [(DENSE_INTER as u32).div_ceil(256), max_b, 1],
                [256, 1, 1],
                &PNcClampedRelu2 {
                    x: s + scratch::FFN_HIDDEN,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    row_len: DENSE_INTER as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_linear(batched, max_b, s + scratch::UPDATE_BUF, s + scratch::FFN_HIDDEN, w + b.ffn_w2, HIDDEN_SIZE as u32, DENSE_INTER as u32)?;
            self.push_k(
                NcKernelId::WideWrite,
                [12, max_b, 1],
                [256, 1, 1],
                &PNcWideWrite {
                    streams: s + scratch::STREAMS,
                    write_logit: w + b.ffn_write_logit,
                    retention_logit: w + b.ffn_retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra: 0,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
        } else if b.ffn_kind == FFN_MOE {
            // Shared expert on post-mixer wide read
            self.push_k(
                NcKernelId::WideReadNorm,
                [max_b, 1, 1],
                [256, 1, 1],
                &PNcWideReadNorm {
                    out_x: s + scratch::X_BUF,
                    streams: s + scratch::STREAMS,
                    read_logit: w + b.ffn_read_logit,
                    norm_w: w + b.ffn_norm,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
            self.push_linear(batched, max_b, s + scratch::FFN_HIDDEN, s + scratch::X_BUF, w + b.ffn_w1, EXPERT_INTER as u32, HIDDEN_SIZE as u32)?;
            self.push_k(
                NcKernelId::ClampedRelu2,
                [(EXPERT_INTER as u32).div_ceil(256), max_b, 1],
                [256, 1, 1],
                &PNcClampedRelu2 {
                    x: s + scratch::FFN_HIDDEN,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    row_len: EXPERT_INTER as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_linear(batched, max_b, s + scratch::UPDATE_BUF, s + scratch::FFN_HIDDEN, w + b.ffn_w2, HIDDEN_SIZE as u32, EXPERT_INTER as u32)?;

            // Routed latent-shortcut MXFP4 MoE on pre-mixer `SKIP_BUF`
            self.push_linear(batched, max_b, s + scratch::ROUTER_LOGITS, s + scratch::SKIP_BUF, w + b.router_w, NUM_EXPERTS as u32, HIDDEN_SIZE as u32)?;
            self.push_k(
                NcKernelId::MoeRouterTopk10,
                [max_b, 1, 1],
                [32, 1, 1],
                &PNcMoeRouter {
                    logits: s + scratch::ROUTER_LOGITS,
                    bias: w + b.router_bias,
                    ids_out: s + scratch::TOP_IDS,
                    weights_out: s + scratch::TOP_WEIGHTS,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    routed_scale: hdr.routed_scale,
                    _pad: 0,
                },
                true,
            )?;
            self.push_linear(batched, max_b, s + scratch::LATENT_BUF, s + scratch::SKIP_BUF, w + b.down_proj, EXPERT_LATENT as u32, HIDDEN_SIZE as u32)?;

            if !batched {
                self.push_k(
                    NcKernelId::MoeMxfp4UpDecode,
                    [(EXPERT_INTER as u32) / 4, 10, 1],
                    [128, 1, 1],
                    &PNcMoeMxfp4Decode {
                        out: s + scratch::MOE_MID,
                        x: s + scratch::LATENT_BUF,
                        experts_base: w + b.experts_off,
                        top_ids: s + scratch::TOP_IDS,
                        top_weights: s + scratch::TOP_WEIGHTS,
                        latent_norm: w + b.latent_norm,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::MoeMxfp4DownMixDecode,
                    [EXPERT_LATENT as u32, 10, 1],
                    [128, 1, 1],
                    &PNcMoeMxfp4Decode {
                        out: s + scratch::MOE_PARTIAL,
                        x: s + scratch::MOE_MID,
                        experts_base: w + b.experts_off,
                        top_ids: s + scratch::TOP_IDS,
                        top_weights: s + scratch::TOP_WEIGHTS,
                        latent_norm: w + b.latent_norm,
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    NcKernelId::MoeGroupCsr,
                    [1, 1, 1],
                    [512, 1, 1],
                    &PNcMoeGroupCsr {
                        top_ids: s + scratch::TOP_IDS,
                        csr_offsets: s + scratch::CSR_OFFSETS,
                        csr_tok: s + scratch::CSR_TOK,
                        csr_dst: s + scratch::CSR_DST,
                        csr_active_e: s + scratch::CSR_ACTIVE_E,
                        csr_num_active: s + scratch::CSR_NUM_ACTIVE,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::MoeMxfp4UpBatch,
                    [(EXPERT_INTER as u32) / 4, NUM_EXPERTS as u32, 1],
                    [128, 1, 1],
                    &PNcMoeMxfp4Batch {
                        out: s + scratch::MOE_MID,
                        x: s + scratch::LATENT_BUF,
                        experts_base: w + b.experts_off,
                        csr_offsets: s + scratch::CSR_OFFSETS,
                        csr_tok: s + scratch::CSR_TOK,
                        csr_dst: s + scratch::CSR_DST,
                        csr_active_e: s + scratch::CSR_ACTIVE_E,
                        csr_num_active: s + scratch::CSR_NUM_ACTIVE,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::MoeMxfp4DownBatch,
                    [EXPERT_LATENT as u32, NUM_EXPERTS as u32, 1],
                    [128, 1, 1],
                    &PNcMoeMxfp4Batch {
                        out: s + scratch::MOE_PARTIAL,
                        x: s + scratch::MOE_MID,
                        experts_base: w + b.experts_off,
                        csr_offsets: s + scratch::CSR_OFFSETS,
                        csr_tok: s + scratch::CSR_TOK,
                        csr_dst: s + scratch::CSR_DST,
                        csr_active_e: s + scratch::CSR_ACTIVE_E,
                        csr_num_active: s + scratch::CSR_NUM_ACTIVE,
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
                },
                true,
            )?;
            self.push_linear(batched, max_b, s + scratch::ROUTED_BUF, s + scratch::NORMED_BUF, w + b.up_proj, HIDDEN_SIZE as u32, EXPERT_LATENT as u32)?;
            self.push_k(
                NcKernelId::WideWrite,
                [12, max_b, 1],
                [256, 1, 1],
                &PNcWideWrite {
                    streams: s + scratch::STREAMS,
                    write_logit: w + b.ffn_write_logit,
                    retention_logit: w + b.ffn_retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra: s + scratch::ROUTED_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            )?;
        }
        Ok(())
    }

    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let w = self.weights_va;
        let s = self.scratch_va;

        self.rt.begin_compute_batch();
        self.recorded_qmds = 0;

        // 1. Decode body (B = 1, handles both dense < 2048 and sparse >= 2048 in 1 kick)
        let s_dec = self.rt.begin_chained_graph_slice();
        self.push_k(
            NcKernelId::InitWide,
            [12, 1, 1],
            [256, 1, 1],
            &PNcInitWide {
                streams: s + scratch::STREAMS,
                embed_bf16: s + scratch::EMBED_BF16,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        for bi in 0..NUM_BLOCKS {
            self.record_block_prefix_before_mqa(hdr, bi, false, 1, true)?;
            self.record_block_post_mqa_and_ffn(hdr, bi, false, 1)?;
        }
        self.push_k(
            NcKernelId::WideReadNorm,
            [1, 1, 1],
            [256, 1, 1],
            &PNcWideReadNorm {
                out_x: s + scratch::X_BUF,
                streams: s + scratch::STREAMS,
                read_logit: w + hdr.readout_logit_off,
                norm_w: w + hdr.final_norm_off,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.decode_body = self.rt.end_chained_graph_slice(s_dec)?;

        // 2. Dense batched prefill body (B <= 256, used when pos + B <= 2048)
        let max_b = NC_MAX_BATCH as u32;
        let s_pf = self.rt.begin_chained_graph_slice();
        self.push_k(
            NcKernelId::InitWide,
            [12, max_b, 1],
            [256, 1, 1],
            &PNcInitWide {
                streams: s + scratch::STREAMS,
                embed_bf16: s + scratch::EMBED_BF16,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        for bi in 0..NUM_BLOCKS {
            self.record_block_prefix_before_mqa(hdr, bi, true, max_b, false)?;
            self.record_block_post_mqa_and_ffn(hdr, bi, true, max_b)?;
        }
        self.push_k(
            NcKernelId::WideReadNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcWideReadNorm {
                out_x: s + scratch::X_BUF,
                streams: s + scratch::STREAMS,
                read_logit: w + hdr.readout_logit_off,
                norm_w: w + hdr.final_norm_off,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.prefill_dense_body = self.rt.end_chained_graph_slice(s_pf)?;

        // 3. Sparse batched prefill (B <= 32, split across the 8 DSA layers + per-row indexer)
        let sp_b = SPARSE_CHUNK as u32;
        let mut cur_seg = self.rt.begin_chained_graph_slice();
        let mut seg_idx = 0usize;
        self.push_k(
            NcKernelId::InitWide,
            [12, sp_b, 1],
            [256, 1, 1],
            &PNcInitWide {
                streams: s + scratch::STREAMS,
                embed_bf16: s + scratch::EMBED_BF16,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        for bi in 0..NUM_BLOCKS {
            let is_dsa = hdr.blocks[bi].mixer_kind == MIXER_DSA;
            self.record_block_prefix_before_mqa(hdr, bi, true, sp_b, false)?;
            if is_dsa {
                self.prefill_sparse_segs[seg_idx] = self.rt.end_chained_graph_slice(cur_seg)?;
                seg_idx += 1;
                cur_seg = self.rt.begin_chained_graph_slice();
            }
            self.record_block_post_mqa_and_ffn(hdr, bi, true, sp_b)?;
        }
        self.push_k(
            NcKernelId::WideReadNorm,
            [sp_b, 1, 1],
            [256, 1, 1],
            &PNcWideReadNorm {
                out_x: s + scratch::X_BUF,
                streams: s + scratch::STREAMS,
                read_logit: w + hdr.readout_logit_off,
                norm_w: w + hdr.final_norm_off,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.prefill_sparse_segs[seg_idx] = self.rt.end_chained_graph_slice(cur_seg)?;

        for d in 0..NUM_DSA_LAYERS {
            let kv_base = self.dsa_kv_va + (d as u64) * self.dsa_layer_kv_bytes;
            for r in 0..SPARSE_CHUNK {
                let s_idx = self.rt.begin_chained_graph_slice();
                self.push_k(
                    NcKernelId::DsaIndexScore,
                    [256, 1, 1],
                    [256, 1, 1],
                    &PNcDsaIndexScore {
                        scores_out: s + scratch::IDX_SCORES,
                        iq: s + scratch::IDX_IQ,
                        iw: s + scratch::IDX_IW,
                        kv_layer_base: kv_base,
                        pos_ptr: s + scratch::SCALAR_POS,
                        row_idx: r as u32,
                        _pad: 0,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaTopk2048,
                    [1, 1, 1],
                    [512, 1, 1],
                    &PNcDsaTopk2048 {
                        topk_ids_out: s + scratch::IDX_TOPK_IDS,
                        scores_in: s + scratch::IDX_SCORES,
                        pos_ptr: s + scratch::SCALAR_POS,
                        row_idx: r as u32,
                        _pad: 0,
                    },
                    true,
                )?;
                self.dsa_idx_row[d][r] = self.rt.end_chained_graph_slice(s_idx)?;
            }
        }

        // 4. Shared LM head + Gumbel/argmax sampling slice (2 QMDs)
        let s_head = self.rt.begin_chained_graph_slice();
        self.push_k(
            NcKernelId::LmHeadSample1,
            [256, 1, 1],
            [128, 1, 1],
            &PNcLmHeadSample1 {
                vals_out: s + scratch::SAMPLE_VALS,
                ids_out: s + scratch::SAMPLE_IDS,
                x_final: s + scratch::X_BUF,
                lm_head_w: w + hdr.lm_head_off,
                batch_ptr: s + scratch::SCALAR_BATCH,
                inv_temp_ptr: s + scratch::SCALAR_INV_TEMP,
                seed_ptr: s + scratch::SCALAR_SEED,
                pos_ptr: s + scratch::SCALAR_POS,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadSample2,
            [1, 1, 1],
            [256, 1, 1],
            &PNcLmHeadSample2 {
                out_tok_ptr: s + scratch::SCALAR_OUT_TOK,
                vals_in: s + scratch::SAMPLE_VALS,
                ids_in: s + scratch::SAMPLE_IDS,
            },
            true,
        )?;
        self.lm_head_sample = self.rt.end_chained_graph_slice(s_head)?;

        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;

        // Quick boot profile: measure 1-token decode and 16-token prefill, then reset state to 0.
        self.write_scalars(bar0, bar1, 0, 1)?;
        let dec_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.lm_head_sample], 2_000_000_000)?;
        self.write_scalars(bar0, bar1, 0, 16)?;
        let pf16_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.prefill_dense_body], 2_000_000_000)?;
        self.rt
            .memset_vram_dma(bar0, bar1, self.gdp_state_va, GDP_TOTAL_STATE_BYTES, 0)?;
        self.pos = 0;

        let dec_us = dec_ns / 1000;
        let tps = if dec_us > 0 { 1_000_000 / dec_us } else { 0 };
        kprintln!(
            "[nc]   READY ({} QMDs) | GPU profile: dec1={}us ({} tok/s) | pf16={}us",
            self.recorded_qmds,
            dec_us,
            tps,
            pf16_ns / 1000,
        );
        Ok(self.recorded_qmds)
    }

    fn write_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pos: u32,
        batch: u32,
    ) -> Result<(), ExecError> {
        let mut pkt = [0u8; 24];
        pkt[0..4].copy_from_slice(&pos.to_le_bytes());
        pkt[4..8].copy_from_slice(&batch.to_le_bytes());
        pkt[8..12].copy_from_slice(&self.inv_temp.to_le_bytes());
        pkt[16..24].copy_from_slice(&self.rng_seed.to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)
    }

    fn read_sampled_tok(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<u32, ExecError> {
        let mut raw = [0u8; 4];
        self.rt
            .download_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_OUT_TOK, &mut raw)?;
        let v = u32::from_le_bytes(raw);
        if (v & 0x8000_0000) != 0 {
            self.gpu_fault_count = self.gpu_fault_count.saturating_add(1);
            if self.gpu_fault_count <= 16 || (self.gpu_fault_count & 0xFF) == 0 {
                kprintln!(
                    "[fault] [nc] GPU non-finite logit sentinel pos={} raw=0x{:08x} total={}",
                    self.pos,
                    v,
                    self.gpu_fault_count
                );
            }
            Ok(v & 0x7FFF_FFFF)
        } else {
            Ok(v)
        }
    }

    fn exec_batch_in_embed(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        batch: u32,
        want_sample: bool,
    ) -> Result<u64, ExecError> {
        self.write_scalars(bar0, bar1, self.pos, batch)?;
        let dt_ns = if batch == 1 {
            if want_sample {
                self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.decode_body, self.lm_head_sample],
                    2_000_000_000,
                )?
            } else {
                self.rt
                    .submit_slices_and_wait(bar0, bar1, &[self.decode_body], 2_000_000_000)?
            }
        } else if (self.pos + batch) <= (DSA_TOPK as u32) {
            if want_sample {
                self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.prefill_dense_body, self.lm_head_sample],
                    4_000_000_000,
                )?
            } else {
                self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.prefill_dense_body],
                    4_000_000_000,
                )?
            }
        } else {
            // Sparse prefill (pos + batch > 2048): chain 9 segments + 8*batch indexer slices in 1 kick.
            let b = (batch as usize).min(SPARSE_CHUNK);
            let mut slices = [GraphSlice::default(); NUM_DSA_LAYERS + 1 + NUM_DSA_LAYERS * SPARSE_CHUNK + 1];
            let mut n = 0usize;
            for d in 0..NUM_DSA_LAYERS {
                slices[n] = self.prefill_sparse_segs[d];
                n += 1;
                for r in 0..b {
                    if (self.pos as usize) + r >= DSA_TOPK {
                        slices[n] = self.dsa_idx_row[d][r];
                        n += 1;
                    }
                }
            }
            slices[n] = self.prefill_sparse_segs[NUM_DSA_LAYERS];
            n += 1;
            if want_sample {
                slices[n] = self.lm_head_sample;
                n += 1;
            }
            self.rt
                .submit_slices_and_wait(bar0, bar1, &slices[..n], 4_000_000_000)?
        };
        self.pos = self.pos.saturating_add(batch);
        Ok(dt_ns)
    }

    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        temp: f32,
        seed: u64,
        _req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        if !self.graph_ready {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt
            .memset_vram_dma(bar0, bar1, self.gdp_state_va, GDP_TOTAL_STATE_BYTES, 0)?;
        self.pos = 0;
        self.inv_temp = if temp > 1.0e-6 { 1.0 / temp } else { 0.0 };
        self.rng_seed = seed.max(1);
        Ok(())
    }

    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        (
            self.num_prefix_slots as u32,
            self.max_seq_len,
            (NUM_DSA_LAYERS * DSA_FP8_ROW_BYTES) as u32,
            self.max_seq_len,
            1, // active_slots (solo fast path)
            NC_MAX_BATCH as u32,
            self.max_seq_len,
        )
    }

    pub fn step_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        if !self.graph_ready || token_count == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let eb = self.embed_bytes();
        let total = token_count as usize;
        if pairs_bytes.len() < total * eb {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut done = 0usize;
        let mut total_ns = 0u64;
        while done < total {
            let rem = total - done;
            let cap = if (self.pos as usize) + rem <= DSA_TOPK {
                NC_MAX_BATCH
            } else if (self.pos as usize) < DSA_TOPK {
                (DSA_TOPK - (self.pos as usize)).min(NC_MAX_BATCH)
            } else {
                SPARSE_CHUNK
            };
            let chunk = rem.min(cap);
            let is_last = done + chunk == total;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::EMBED_BF16,
                &pairs_bytes[done * eb..(done + chunk) * eb],
            )?;
            total_ns = total_ns.saturating_add(self.exec_batch_in_embed(
                bar0,
                bar1,
                chunk as u32,
                want_sample && is_last,
            )?);
            done += chunk;
        }
        let tok = if want_sample {
            self.read_sampled_tok(bar0, bar1)?
        } else {
            0
        };
        Ok((tok, total_ns))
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
        if end > NC_MAX_BATCH || pairs_bytes.len() < (tok_count as usize) * eb {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + PF_STAGE_BF16 + (tok_off as u64) * (eb as u64),
            &pairs_bytes[..(tok_count as usize) * eb],
        )
    }

    pub fn exec_pf_large(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        _skip_df_commit: bool,
        _slot_id: u32,
    ) -> Result<u64, ExecError> {
        if !self.graph_ready || tok_count == 0 || (tok_count as usize) > NC_MAX_BATCH {
            return Err(ExecError::MissingStaticInfo);
        }
        let eb = self.embed_bytes() as u64;
        let total = tok_count as usize;
        let mut done = 0usize;
        let mut total_ns = 0u64;
        while done < total {
            let rem = total - done;
            let cap = if (self.pos as usize) + rem <= DSA_TOPK {
                NC_MAX_BATCH
            } else if (self.pos as usize) < DSA_TOPK {
                (DSA_TOPK - (self.pos as usize)).min(NC_MAX_BATCH)
            } else {
                SPARSE_CHUNK
            };
            let chunk = rem.min(cap);
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(
                    self.scratch_va + scratch::EMBED_BF16,
                    self.scratch_va + PF_STAGE_BF16 + (done as u64) * eb,
                    (chunk as u64) * eb,
                )],
            )?;
            total_ns = total_ns.saturating_add(self.exec_batch_in_embed(
                bar0,
                bar1,
                chunk as u32,
                false,
            )?);
            done += chunk;
        }
        Ok(total_ns)
    }

    pub fn save_prefix_slot_from_active(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        active_slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready || active_slot_id != 0 || idx >= self.num_prefix_slots || self.pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let dst_gdp = self.prefix_slots[idx].gdp_state_va;
        let dst_kv = self.prefix_slots[idx].dsa_kv_va;
        let kv_copy = (self.pos as u64) * (DSA_FP8_ROW_BYTES as u64);
        let mut ops = [(0u64, 0u64, 0u64); NUM_DSA_LAYERS + 1];
        ops[0] = (dst_gdp, self.gdp_state_va, GDP_TOTAL_STATE_BYTES);
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_kv_bytes;
            ops[1 + d] = (dst_kv + loff, self.dsa_kv_va + loff, kv_copy);
        }
        let t0 = chaos::time::now_ns();
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops)?;
        let dt = chaos::time::now_ns().saturating_sub(t0);
        self.prefix_slots[idx].saved_pos = self.pos;
        self.prefix_slots[idx].valid = true;
        Ok((self.pos, dt))
    }

    pub fn restore_prefix_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        temp: f32,
        seed: u64,
        _req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready || idx >= self.num_prefix_slots || !self.prefix_slots[idx].valid {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
        let kv_copy = (slot.saved_pos as u64) * (DSA_FP8_ROW_BYTES as u64);
        let mut ops = [(0u64, 0u64, 0u64); NUM_DSA_LAYERS + 1];
        ops[0] = (self.gdp_state_va, slot.gdp_state_va, GDP_TOTAL_STATE_BYTES);
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_kv_bytes;
            ops[1 + d] = (self.dsa_kv_va + loff, slot.dsa_kv_va + loff, kv_copy);
        }
        let t0 = chaos::time::now_ns();
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops)?;
        let dt = chaos::time::now_ns().saturating_sub(t0);
        self.pos = slot.saved_pos;
        self.inv_temp = if temp > 1.0e-6 { 1.0 / temp } else { 0.0 };
        self.rng_seed = seed.max(1);
        Ok((slot.saved_pos, dt))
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

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}
