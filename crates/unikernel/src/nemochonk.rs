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
    DENSE_INTER, DSA_IDX_KW_DIM, DSA_IK_ROW_BYTES, DSA_IK_SC_BYTES, DSA_KV_ROW_BYTES, DSA_QKV_DIM,
    DSA_TOKEN_ALL_LAYERS_BYTES, EXPERT_INTER, EXPERT_LATENT, FFN_DENSE, FFN_MOE,
    GDP_LAYER_STATE_BYTES, GDP_QKVGBD_DIM, GDP_STATE_S_OFF, GDP_TOTAL_STATE_BYTES, HIDDEN_SIZE,
    KernelMeta, LM_HEAD_GRID, MIXER_DSA, MIXER_GDP, MOE_ROUTER_DOWN_DIM, NC_MAX_ACTIVE_SLOTS,
    NC_MAX_BATCH, NUM_BLOCKS, NUM_DSA_LAYERS, NUM_EXPERTS, NUM_KERNELS, NcKernelId,
    NemoChonkHeader, PNcBf16Linear, PNcClampedRelu2, PNcDsaIndexScoreBatch, PNcDsaMqaReduce,
    PNcDsaMqaSplitk, PNcDsaStoreFp8, PNcDsaTopk2048Batch, PNcGdpConvSilu, PNcGdpGatedNorm,
    PNcGdpRecur, PNcInitWide, PNcLayerNorm, PNcLmHeadSample1I8, PNcLmHeadSample2,
    PNcMbDsaIndexScore, PNcMbDsaMqaSplitk, PNcMbDsaStoreFp8, PNcMbDsaTopk2048, PNcMbGdpConvSilu,
    PNcMbGdpRecur, PNcMoeGroupTiles, PNcMoeMixNormBatch, PNcMoeMxfp4Decode, PNcMoeMxfp4DownTc,
    PNcMoeMxfp4UpTc, PNcMoeRouter, PNcMxfp8Gemm, PNcMxfp8Matvec, PNcQuantMxfp4, PNcQuantMxfp8,
    PNcWideReadNorm, PNcWideReadNormDual, PNcWideWrite, VOCAB_SIZE, parse_kernel_bundle, scratch,
};
use inference::qwen4::kernels::MAX_BATCH_SLOTS;

const DEFAULT_NC_MAX_SEQ: u32 = 131_072;
const MAX_NC_MAX_SEQ: u32 = 1_048_576;
const MAX_NC_PREFIX_SLOTS: usize = 8;
const MQA_SPLITS_DECODE: u32 = 32;
const MQA_SPLITS_MB: u32 = 8;
const MQA_SPLITS_PREFILL: u32 = 4;
const IDX_SCORES_BUDGET_BYTES: u64 = 32 * 1024 * 1024; // 32 MiB reserved for IDX_SCORES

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
    saved_pos: u32,
    valid: bool,
}

#[derive(Clone, Copy)]
struct NcActiveSlot {
    pos: u32,
    inv_temp: f32,
    rng_seed: u64,
}

impl Default for NcActiveSlot {
    fn default() -> Self {
        Self {
            pos: 0,
            inv_temp: 0.0,
            rng_seed: 1,
        }
    }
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
    prefix_slots: [NcPrefixSlot; MAX_NC_PREFIX_SLOTS],
    num_prefix_slots: usize,
    // Pre-recorded GDDR7 hardware-chained QMD slices
    decode_body: GraphSlice,
    prefill_body: GraphSlice,
    mb_decode_body: GraphSlice,
    lm_head_sample: GraphSlice,
    lm_head_sample_mb: GraphSlice,
    graph_ready: bool,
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
            "[nc]   loaded {} sm_120a v3 kernels ({} B) @ {:#018x}, scratch @ {:#018x}",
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
            prefix_slots: [NcPrefixSlot::default(); MAX_NC_PREFIX_SLOTS],
            num_prefix_slots: 0,
            decode_body: GraphSlice::default(),
            prefill_body: GraphSlice::default(),
            mb_decode_body: GraphSlice::default(),
            lm_head_sample: GraphSlice::default(),
            lm_head_sample_mb: GraphSlice::default(),
            graph_ready: false,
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
    fn push_bf16_linear(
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
                [n_out.div_ceil(8), max_b, 1],
                [256, 1, 1],
                &p,
                true,
            )
        }
    }

    #[inline]
    fn push_mxfp8_linear(
        &mut self,
        batched: bool,
        max_b: u32,
        out: u64,
        x: u64,
        w_base: u64,
        n_out: u32,
        k_in: u32,
        quantize_x: bool,
    ) -> Result<(), ExecError> {
        let w_scales = w_base + (n_out as u64) * (k_in as u64);
        let s = self.scratch_va;
        if batched {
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
                    k_in,
                },
                true,
            )
        } else {
            self.push_k(
                NcKernelId::Mxfp8Matvec,
                [n_out.div_ceil(8), max_b, 1],
                [256, 1, 1],
                &PNcMxfp8Matvec {
                    out,
                    x,
                    w_data: w_base,
                    w_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out,
                    k_in,
                },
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

            let dsa_layer_kv_bytes = ((max_seq as u64) * (DSA_KV_ROW_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_layer_ik_bytes = ((max_seq as u64) * (DSA_IK_ROW_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_layer_ik_sc_bytes = ((max_seq as u64) * (DSA_IK_SC_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_layer_stride = dsa_layer_kv_bytes + dsa_layer_ik_bytes + dsa_layer_ik_sc_bytes;
            let dsa_slot_bytes = (NUM_DSA_LAYERS as u64) * dsa_layer_stride;
            let per_slot_bytes = GDP_TOTAL_STATE_BYTES + dsa_slot_bytes;

            // Reserve headroom for Pixtral ViT (~3.5 GiB) + MTP KV + 1 GiB safety margin
            let reserve: u64 = 5 * 1024 * 1024 * 1024;
            let max_affordable = (self.rt.free_vram_bytes().saturating_sub(reserve) / per_slot_bytes) as usize;
            let num_active_slots = max_affordable.clamp(1, NC_MAX_ACTIVE_SLOTS);

            let total_gdp_bytes = (num_active_slots as u64) * GDP_TOTAL_STATE_BYTES;
            let total_dsa_bytes = (num_active_slots as u64) * dsa_slot_bytes;
            let (_, gdp_slots_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, total_gdp_bytes, 2 * 1024 * 1024)?;
            let (_, dsa_slots_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, total_dsa_bytes, 2 * 1024 * 1024)?;

            // Allocate prefix cache slots from remaining VRAM while keeping reserve.
            let mut n_prefix = 0usize;
            while n_prefix < MAX_NC_PREFIX_SLOTS
                && self.rt.free_vram_bytes() >= per_slot_bytes.saturating_add(reserve)
            {
                let (_, pgdp) = self
                    .rt
                    .alloc_vram_mapped_deferred(bar0, GDP_TOTAL_STATE_BYTES, 2 * 1024 * 1024)?;
                let (_, pdsa) = self
                    .rt
                    .alloc_vram_mapped_deferred(bar0, dsa_slot_bytes, 2 * 1024 * 1024)?;
                self.prefix_slots[n_prefix] = NcPrefixSlot {
                    gdp_state_va: pgdp,
                    dsa_va: pdsa,
                    saved_pos: 0,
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
            self.num_prefix_slots = n_prefix;
            self.max_seq_len = max_seq;
            self.pf_max_batch = ((IDX_SCORES_BUDGET_BYTES / ((max_seq as u64) * 2)) as usize)
                .clamp(1, NC_MAX_BATCH);

            self.rt
                .memset_vram_dma(bar0, bar1, gdp_slots_va, total_gdp_bytes, 0)?;

            kprintln!(
                "[nc]   VRAM mapped v3 ({}blk/H={}/{}E/K={}/MTP={}): weights={} MiB | ActiveSlots={} ({}K)={} MiB | pf_max_b={} | PrefixSlots={} ({} MiB free)",
                hdr.num_blocks,
                hdr.hidden_size,
                hdr.num_experts,
                hdr.top_k,
                hdr.has_mtp() as u8,
                w_bytes / (1024 * 1024),
                num_active_slots,
                max_seq / 1024,
                (total_gdp_bytes + total_dsa_bytes) / (1024 * 1024),
                self.pf_max_batch,
                n_prefix,
                self.rt.free_vram_bytes() / (1024 * 1024),
            );
        }

        self.header = Some(hdr);
        self.graph_ready = false;
        self.active_slots = [NcActiveSlot::default(); NC_MAX_ACTIVE_SLOTS];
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

    fn record_block(
        &mut self,
        hdr: &NemoChonkHeader,
        bi: usize,
        batched: bool,
        multi_slot: bool,
        max_b: u32,
    ) -> Result<(), ExecError> {
        let b = &hdr.blocks[bi];
        let w = self.weights_va;
        let s = self.scratch_va;

        // 1. Read wide residual for mixer (fused with shortcut MoE read when FFN_MOE)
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
                },
                true,
            )?;
        }

        // 2. Mixer
        if b.mixer_kind == MIXER_GDP {
            let st_base = self.gdp_slots_va + (b.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
            self.push_bf16_linear(
                batched,
                max_b,
                s + scratch::MIX_QKVGBD,
                s + scratch::X_BUF,
                w + b.wq,
                GDP_QKVGBD_DIM as u32,
                HIDDEN_SIZE as u32,
            )?;
            if multi_slot {
                self.push_k(
                    NcKernelId::MbGdpConvSilu,
                    [42, max_b, 1],
                    [128, 1, 1],
                    &PNcMbGdpConvSilu {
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
                self.push_k(
                    NcKernelId::MbGdpRecur,
                    [8, 24, max_b],
                    [256, 1, 1],
                    &PNcMbGdpRecur {
                        y: s + scratch::MIX_Y,
                        qkvgbd: s + scratch::MIX_QKVGBD,
                        state_s_base: st_base + GDP_STATE_S_OFF,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        slot_ids_ptr: s + scratch::SCALAR_SLOT_IDS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    NcKernelId::GdpConvSilu,
                    [42, 1, 1],
                    [128, 1, 1],
                    &PNcGdpConvSilu {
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
                self.push_k(
                    NcKernelId::GdpRecur,
                    [8, 24, 1],
                    [256, 1, 1],
                    &PNcGdpRecur {
                        y: s + scratch::MIX_Y,
                        qkvgbd: s + scratch::MIX_QKVGBD,
                        state_s: st_base + GDP_STATE_S_OFF,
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
                },
                true,
            )?;
            self.push_bf16_linear(
                batched,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::MIX_Y,
                w + b.wo,
                HIDDEN_SIZE as u32,
                1536,
            )?;
        } else {
            debug_assert_eq!(b.mixer_kind, MIXER_DSA);
            let (kv_base, ik_base, ik_sc_base) = self.dsa_layer_bases_slot0(b.mixer_idx);
            self.push_mxfp8_linear(
                batched,
                max_b,
                s + scratch::MIX_QKVGBD,
                s + scratch::X_BUF,
                w + b.wq,
                DSA_QKV_DIM as u32,
                HIDDEN_SIZE as u32,
                true,
            )?;
            self.push_bf16_linear(
                batched,
                max_b,
                s + scratch::IDX_KW,
                s + scratch::X_BUF,
                w + b.idx_wk,
                DSA_IDX_KW_DIM as u32,
                HIDDEN_SIZE as u32,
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
                    },
                    true,
                )?;
            }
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
            self.push_mxfp8_linear(
                batched,
                max_b,
                s + scratch::IDX_IQ,
                s + scratch::IDX_TMP,
                w + b.idx_wq_b,
                512,
                HIDDEN_SIZE as u32,
                true,
            )?;
            let n_splits = if multi_slot {
                MQA_SPLITS_MB
            } else if batched {
                MQA_SPLITS_PREFILL
            } else {
                MQA_SPLITS_DECODE
            };
            if multi_slot {
                self.push_k(
                    NcKernelId::MbDsaIndexScore,
                    [128, max_b, 1],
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
            } else {
                self.push_k(
                    NcKernelId::DsaIndexScoreBatch,
                    [128, max_b.div_ceil(4), 1],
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
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaTopk2048Batch,
                    [max_b, 1, 1],
                    [512, 1, 1],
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
                        n_splits,
                        _pad: 0,
                    },
                    true,
                )?;
            }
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
                },
                true,
            )?;
            self.push_mxfp8_linear(
                batched,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::MIX_Y,
                w + b.wo,
                HIDDEN_SIZE as u32,
                4096,
                true,
            )?;
        }

        // Write mixer output into 3-stream wide residual
        self.push_k(
            NcKernelId::WideWrite,
            [3, max_b, 1],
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

        // 3. FFN (Dense MXFP8 or Shared MXFP8 + Shortcut MXFP4 MoE)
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
            self.push_mxfp8_linear(
                batched,
                max_b,
                s + scratch::FFN_HIDDEN,
                s + scratch::X_BUF,
                w + b.ffn_w1,
                DENSE_INTER as u32,
                HIDDEN_SIZE as u32,
                true,
            )?;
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
            self.push_mxfp8_linear(
                batched,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::FFN_HIDDEN,
                w + b.ffn_w2,
                HIDDEN_SIZE as u32,
                DENSE_INTER as u32,
                true,
            )?;
            self.push_k(
                NcKernelId::WideWrite,
                [3, max_b, 1],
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
            self.push_mxfp8_linear(
                batched,
                max_b,
                s + scratch::FFN_HIDDEN,
                s + scratch::X_BUF,
                w + b.ffn_w1,
                EXPERT_INTER as u32,
                HIDDEN_SIZE as u32,
                true,
            )?;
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
            self.push_mxfp8_linear(
                batched,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::FFN_HIDDEN,
                w + b.ffn_w2,
                HIDDEN_SIZE as u32,
                EXPERT_INTER as u32,
                true,
            )?;

            self.push_bf16_linear(
                batched,
                max_b,
                s + scratch::ROUTER_DOWN,
                s + scratch::SKIP_BUF,
                w + b.router_w,
                MOE_ROUTER_DOWN_DIM as u32,
                HIDDEN_SIZE as u32,
            )?;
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
                },
                true,
            )?;

            if !batched {
                self.push_k(
                    NcKernelId::MoeMxfp4UpDecode,
                    [(EXPERT_INTER as u32) / 8, 10, 1],
                    [256, 1, 1],
                    &PNcMoeMxfp4Decode {
                        out: s + scratch::MOE_MID_F32,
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
                    [(EXPERT_LATENT as u32) / 4, 10, 1],
                    [128, 1, 1],
                    &PNcMoeMxfp4Decode {
                        out: s + scratch::MOE_PARTIAL,
                        x: s + scratch::MOE_MID_F32,
                        experts_base: w + b.experts_off,
                        top_ids: s + scratch::TOP_IDS,
                        x_col_off: 0,
                        _pad: 0,
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    NcKernelId::QuantMxfp4,
                    [(EXPERT_LATENT as u32).div_ceil(128), max_b, 1],
                    [128, 1, 1],
                    &PNcQuantMxfp4 {
                        out_data: s + scratch::X_MXFP4_DATA,
                        out_scales: s + scratch::X_MXFP4_SCALES,
                        x: s + scratch::ROUTER_DOWN,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        k_in: EXPERT_LATENT as u32,
                        x_stride: MOE_ROUTER_DOWN_DIM as u32,
                        x_col_off: NUM_EXPERTS as u32,
                        _pad: 0,
                    },
                    true,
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
                    },
                    true,
                )?;
                let max_tiles: u32 = ((max_b * 10).min(NUM_EXPERTS as u32)) + (max_b * 10).div_ceil(32);
                self.push_k(
                    NcKernelId::MoeMxfp4UpTc,
                    [(EXPERT_INTER as u32) / 64, max_tiles, 1],
                    [128, 1, 1],
                    &PNcMoeMxfp4UpTc {
                        out_data: s + scratch::MOE_MID_MXFP4,
                        out_scales: s + scratch::MOE_MID_SCALES,
                        x_data: s + scratch::X_MXFP4_DATA,
                        x_scales: s + scratch::X_MXFP4_SCALES,
                        experts_base: w + b.experts_off,
                        csr_tok: s + scratch::CSR_TOK,
                        csr_dst: s + scratch::CSR_DST,
                        tile_meta: s + scratch::CSR_TILE_META,
                        tile_off: s + scratch::CSR_TILE_OFF,
                        num_tiles: s + scratch::CSR_NUM_TILES,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::MoeMxfp4DownTc,
                    [(EXPERT_LATENT as u32) / 64, max_tiles, 1],
                    [128, 1, 1],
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
            self.push_bf16_linear(
                batched,
                max_b,
                s + scratch::ROUTED_BUF,
                s + scratch::NORMED_BUF,
                w + b.up_proj,
                HIDDEN_SIZE as u32,
                EXPERT_LATENT as u32,
            )?;
            self.push_k(
                NcKernelId::WideWrite,
                [3, max_b, 1],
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

    fn record_body(
        &mut self,
        hdr: &NemoChonkHeader,
        batched: bool,
        multi_slot: bool,
        max_b: u32,
    ) -> Result<GraphSlice, ExecError> {
        let w = self.weights_va;
        let s = self.scratch_va;
        let slice = self.rt.begin_chained_graph_slice();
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
            self.record_block(hdr, bi, batched, multi_slot, max_b)?;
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
        self.rt.end_chained_graph_slice(slice)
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

        // 1. Solo decode body (B = 1, any active slot)
        self.decode_body = self.record_body(hdr, false, false, 1)?;

        // 2. Unified dense + sparse batched prefill body (B <= pf_max_batch, any active slot)
        self.prefill_body = self.record_body(hdr, true, false, self.pf_max_batch as u32)?;

        // 3. Multi-slot continuous-batching decode body (B <= num_active_slots <= 8)
        let mb_max = self.num_active_slots as u32;
        self.mb_decode_body = self.record_body(hdr, true, true, mb_max)?;

        // 4. Per-row INT8 LM head slices: solo (`sample_cnt=1`) and multi-batch (`sample_cnt<=8`)
        let lm_head_i8 = w + hdr.lm_head_off;
        let lm_head_scales = lm_head_i8 + ((VOCAB_SIZE as u64) * (HIDDEN_SIZE as u64));

        let s_head = self.rt.begin_chained_graph_slice();
        self.push_k(
            NcKernelId::LmHeadSample1I8,
            [LM_HEAD_GRID, 1, 1],
            [256, 1, 1],
            &PNcLmHeadSample1I8 {
                vals_out: s + scratch::SAMPLE_VALS,
                ids_out: s + scratch::SAMPLE_IDS,
                x_final: s + scratch::X_BUF,
                lm_head_i8,
                lm_head_scales,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_arr: s + scratch::SCALAR_INV_TEMP,
                seed_arr: s + scratch::SCALAR_SEED,
                pos_arr: s + scratch::SCALAR_POS,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadSample2,
            [1, 1, 1],
            [256, 1, 1],
            &PNcLmHeadSample2 {
                out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                vals_in: s + scratch::SAMPLE_VALS,
                ids_in: s + scratch::SAMPLE_IDS,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
            },
            true,
        )?;
        self.lm_head_sample = self.rt.end_chained_graph_slice(s_head)?;

        let s_head_mb = self.rt.begin_chained_graph_slice();
        self.push_k(
            NcKernelId::LmHeadSample1I8,
            [LM_HEAD_GRID, mb_max, 1],
            [256, 1, 1],
            &PNcLmHeadSample1I8 {
                vals_out: s + scratch::SAMPLE_VALS,
                ids_out: s + scratch::SAMPLE_IDS,
                x_final: s + scratch::X_BUF,
                lm_head_i8,
                lm_head_scales,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                seed_arr: s + scratch::SCALAR_SLOT_SEED,
                pos_arr: s + scratch::SCALAR_SLOT_POS,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadSample2,
            [mb_max, 1, 1],
            [256, 1, 1],
            &PNcLmHeadSample2 {
                out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                vals_in: s + scratch::SAMPLE_VALS,
                ids_in: s + scratch::SAMPLE_IDS,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
            },
            true,
        )?;
        self.lm_head_sample_mb = self.rt.end_chained_graph_slice(s_head_mb)?;

        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;

        // Boot profile: dec1 (body + head), pf128, mb4 (if >= 4 slots), then zero GDP state.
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
        let pf_b = (self.pf_max_batch as u32).min(128);
        self.write_solo_scalars(bar0, bar1, 0, 0, pf_b)?;
        let pf_max_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.prefill_body], 2_000_000_000)?;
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
        let total_gdp_bytes = (self.num_active_slots as u64) * GDP_TOTAL_STATE_BYTES;
        self.rt
            .memset_vram_dma(bar0, bar1, self.gdp_slots_va, total_gdp_bytes, 0)?;
        self.active_slots = [NcActiveSlot::default(); NC_MAX_ACTIVE_SLOTS];

        let dec_us = dec_ns / 1000;
        let tps = if dec_us > 0 { 1_000_000 / dec_us } else { 0 };
        let pf_us = pf_max_ns / 1000;
        let pf_tps = if pf_us > 0 { ((pf_b as u64) * 1_000_000) / pf_us } else { 0 };
        let mb4_us = mb4_ns / 1000;
        let mb4_tps = if mb4_us > 0 { 4_000_000 / mb4_us } else { 0 };
        kprintln!(
            "[nc]   READY v3 ({} QMDs) | dec1={}us ({} tok/s; body={}us head={}us) | pf{}={}us ({} tok/s) | mb4={}us ({} agg tok/s)",
            self.recorded_qmds,
            dec_us,
            tps,
            dec_body_ns / 1000,
            head_ns / 1000,
            pf_b,
            pf_us,
            pf_tps,
            mb4_us,
            mb4_tps,
        );
        Ok(self.recorded_qmds)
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
        let mut pkt = [0u8; 68];
        pkt[0..4].copy_from_slice(&pos.to_le_bytes());
        pkt[4..8].copy_from_slice(&batch.to_le_bytes());
        pkt[8..12].copy_from_slice(&slot.inv_temp.to_le_bytes());
        pkt[16..24].copy_from_slice(&slot.rng_seed.to_le_bytes());
        pkt[56..60].copy_from_slice(&1u32.to_le_bytes()); // sample_cnt = 1
        pkt[60..64].copy_from_slice(&self.max_seq_len.to_le_bytes());
        pkt[64..68].copy_from_slice(&(slot_id as u32).to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)
    }

    fn write_mb_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
    ) -> Result<(), ExecError> {
        let b = lane_slots.len() as u32;
        let mut pkt = [0u8; 232];
        pkt[4..8].copy_from_slice(&b.to_le_bytes());
        pkt[56..60].copy_from_slice(&b.to_le_bytes()); // sample_cnt = b
        pkt[60..64].copy_from_slice(&self.max_seq_len.to_le_bytes());
        for (r, &sid) in lane_slots.iter().enumerate() {
            let st = self.active_slots[sid as usize];
            pkt[68 + r * 4..72 + r * 4].copy_from_slice(&sid.to_le_bytes());
            pkt[100 + r * 4..104 + r * 4].copy_from_slice(&st.pos.to_le_bytes());
            pkt[132 + r * 4..136 + r * 4].copy_from_slice(&st.inv_temp.to_le_bytes());
            pkt[168 + r * 8..176 + r * 8].copy_from_slice(&st.rng_seed.to_le_bytes());
        }
        self.rt
            .upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)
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
    ) -> Result<u64, ExecError> {
        let pos = self.active_slots[slot_id].pos;
        self.write_solo_scalars(bar0, bar1, slot_id, pos, batch)?;
        let body = if batch == 1 {
            self.decode_body
        } else {
            self.prefill_body
        };
        let dt_ns = if want_sample {
            self.rt
                .submit_slices_and_wait(bar0, bar1, &[body, self.lm_head_sample], 4_000_000_000)?
        } else {
            self.rt
                .submit_slices_and_wait(bar0, bar1, &[body], 4_000_000_000)?
        };
        self.active_slots[slot_id].pos = pos.saturating_add(batch);
        Ok(dt_ns)
    }

    pub fn reset_active_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        temp: f32,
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
        self.active_slots[sid] = NcActiveSlot {
            pos: 0,
            inv_temp: if temp > 1.0e-6 { 1.0 / temp } else { 0.0 },
            rng_seed: seed.max(1),
        };
        Ok(())
    }

    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        temp: f32,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        self.reset_active_slot(bar0, bar1, 0, temp, seed, req_loop_depth)
    }

    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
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
        while done < total {
            let chunk = (total - done).min(self.pf_max_batch);
            let is_last = done + chunk == total;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::EMBED_BF16,
                &pairs_bytes[done * eb..(done + chunk) * eb],
            )?;
            total_ns = total_ns.saturating_add(self.exec_slot_batch_in_embed(
                bar0,
                bar1,
                sid,
                chunk as u32,
                want_sample && is_last,
            )?);
            done += chunk;
        }
        let tok = if want_sample {
            self.read_sampled_tok(bar0, bar1, sid)?
        } else {
            0
        };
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
        let dt_ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.mb_decode_body, self.lm_head_sample_mb],
            4_000_000_000,
        )?;
        for &sid in lane_slots {
            let s = sid as usize;
            self.active_slots[s].pos = self.active_slots[s].pos.saturating_add(1);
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
            out[r] = self.check_tok(lane_slots[r] as usize, v);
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
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[(
                self.scratch_va + scratch::EMBED_BF16,
                self.scratch_va + scratch::PF_STAGE_BF16,
                (tok_count as u64) * eb,
            )],
        )?;
        self.exec_slot_batch_in_embed(bar0, bar1, sid, tok_count, false)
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
        let mut ops = [(0u64, 0u64, 0u64); 1 + NUM_DSA_LAYERS * 3];
        ops[0] = (dst_gdp, src_gdp, GDP_TOTAL_STATE_BYTES);
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            ops[1 + d * 3] = (dst_dsa + loff, src_dsa + loff, kv_copy);
            ops[1 + d * 3 + 1] = (dst_dsa + ik_off, src_dsa + ik_off, ik_copy);
            ops[1 + d * 3 + 2] = (dst_dsa + sc_off, src_dsa + sc_off, sc_copy);
        }
        let t0 = chaos::time::now_ns();
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops)?;
        let dt = chaos::time::now_ns().saturating_sub(t0);
        self.prefix_slots[idx].saved_pos = pos;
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
        temp: f32,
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
        let mut ops = [(0u64, 0u64, 0u64); 1 + NUM_DSA_LAYERS * 3];
        ops[0] = (dst_gdp, slot.gdp_state_va, GDP_TOTAL_STATE_BYTES);
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            ops[1 + d * 3] = (dst_dsa + loff, slot.dsa_va + loff, kv_copy);
            ops[1 + d * 3 + 1] = (dst_dsa + ik_off, slot.dsa_va + ik_off, ik_copy);
            ops[1 + d * 3 + 2] = (dst_dsa + sc_off, slot.dsa_va + sc_off, sc_copy);
        }
        let t0 = chaos::time::now_ns();
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops)?;
        let dt = chaos::time::now_ns().saturating_sub(t0);
        self.active_slots[aid] = NcActiveSlot {
            pos: slot.saved_pos,
            inv_temp: if temp > 1.0e-6 { 1.0 / temp } else { 0.0 },
            rng_seed: seed.max(1),
        };
        Ok((slot.saved_pos, dt))
    }

    pub fn restore_prefix_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        temp: f32,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        self.restore_prefix_to_slot(bar0, bar1, 0, slot_id, temp, seed, req_loop_depth)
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
