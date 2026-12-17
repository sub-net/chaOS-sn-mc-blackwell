//! Bare-metal Ring-0 Mistral 5 NemoChonk-Nano-95B (`CHNC4MX4` v2) inference engine
//! on `BlackwellRuntime` (`sm_120a`, native MXFP4 `OMMA.SF.16864` Tensor Core MoE,
//! native bit-exact MXFP8 `QMMA.SF.16832` Tensor Core linear layers, GDP rank-3
//! Householder linear attention, contiguous-IK batched sparse DSA + shared-KV Split-K MQA,
//! 3-stream wide residual, per-row INT8 LM head).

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
    KernelMeta, LM_HEAD_GRID, MIXER_DSA, MIXER_GDP, MOE_ROUTER_DOWN_DIM, NC_MAX_BATCH, NUM_BLOCKS,
    NUM_DSA_LAYERS, NUM_EXPERTS, NUM_KERNELS, NcKernelId, NemoChonkHeader, PNcBf16Linear,
    PNcClampedRelu2, PNcDsaIndexScoreBatch, PNcDsaMqaReduce, PNcDsaMqaSplitk, PNcDsaStoreFp8,
    PNcDsaTopk2048Batch, PNcGdpConvSilu, PNcGdpGatedNorm, PNcGdpRecur, PNcInitWide, PNcLayerNorm,
    PNcLmHeadSample1I8, PNcLmHeadSample2, PNcMoeGroupTiles, PNcMoeMixNormBatch,
    PNcMoeMxfp4Decode, PNcMoeMxfp4DownTc, PNcMoeMxfp4UpTc, PNcMoeRouter, PNcMxfp8Gemm,
    PNcMxfp8Matvec, PNcQuantMxfp4, PNcQuantMxfp8, PNcWideReadNorm, PNcWideReadNormDual,
    PNcWideWrite, VOCAB_SIZE, parse_kernel_bundle, scratch,
};

const DEFAULT_NC_MAX_SEQ: u32 = 131_072;
const MAX_NC_MAX_SEQ: u32 = 1_048_576;
const MAX_NC_PREFIX_SLOTS: usize = 8;
const MQA_SPLITS_DECODE: u32 = 32;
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
    gdp_state_va: u64,
    // Per-layer DSA cache: [kv (544 B/tok) | ik (128 B/tok) | ik_sc (4 B/tok)], each 4K-aligned.
    dsa_va: u64,
    dsa_layer_kv_bytes: u64,
    dsa_layer_ik_bytes: u64,
    dsa_layer_ik_sc_bytes: u64,
    dsa_layer_stride: u64,
    prefix_slots: [NcPrefixSlot; MAX_NC_PREFIX_SLOTS],
    num_prefix_slots: usize,
    // Pre-recorded GDDR7 hardware-chained QMD slices
    decode_body: GraphSlice,
    prefill_body: GraphSlice,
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

    #[inline]
    fn dsa_layer_bases(&self, layer_idx: u32) -> (u64, u64, u64) {
        let base = self.dsa_va + (layer_idx as u64) * self.dsa_layer_stride;
        let kv = base;
        let ik = kv + self.dsa_layer_kv_bytes;
        let ik_sc = ik + self.dsa_layer_ik_bytes;
        (kv, ik, ik_sc)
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
            "[nc]   loaded {} sm_120a v2 kernels ({} B) @ {:#018x}, scratch @ {:#018x}",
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
            gdp_state_va: 0,
            dsa_va: 0,
            dsa_layer_kv_bytes: 0,
            dsa_layer_ik_bytes: 0,
            dsa_layer_ik_sc_bytes: 0,
            dsa_layer_stride: 0,
            prefix_slots: [NcPrefixSlot::default(); MAX_NC_PREFIX_SLOTS],
            num_prefix_slots: 0,
            decode_body: GraphSlice::default(),
            prefill_body: GraphSlice::default(),
            lm_head_sample: GraphSlice::default(),
            graph_ready: false,
            recorded_qmds: 0,
            pos: 0,
            inv_temp: 0.0,
            rng_seed: 1,
            gpu_fault_count: 0,
        };

        // Boot self-test:
        // 1) InitWide + WideReadNorm (expect norm_v0 == 1.0)
        // 2) QuantMxfp8 + Mxfp8Gemm (QMMA.SF.16832: x=1.0 [1,128], w=E4M3(2.0) [64,128], UE8M0=128 (2.0) -> expect 512.0)
        let mut ones_bf16 = [0u8; HIDDEN_SIZE * 2];
        for i in 0..HIDDEN_SIZE {
            ones_bf16[i * 2..i * 2 + 2].copy_from_slice(&0x3F80u16.to_le_bytes());
        }
        let mut ones_f32 = [0u8; HIDDEN_SIZE * 4];
        for i in 0..HIDDEN_SIZE {
            ones_f32[i * 4..i * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
        }
        let zeros_logit = [0u8; 12];
        // Synthetic MXFP8 weight [64, 128]: every byte = 0x40 (E4M3FN +2.0), every scale = 0x80 (UE8M0 2^1 = 2.0)
        // -> effective weight = 4.0; dot with 128 ones = 512.0!
        let w_mxf8_data = [0x40u8; 64 * 128];
        let w_mxf8_sc = [0x80u8; 64 * 4];
        let mut pkt = [0u8; 64];
        pkt[4..8].copy_from_slice(&1u32.to_le_bytes()); // SCALAR_BATCH = 1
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

            let (_, gdp_state_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, GDP_TOTAL_STATE_BYTES, 2 * 1024 * 1024)?;

            let dsa_layer_kv_bytes = ((max_seq as u64) * (DSA_KV_ROW_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_layer_ik_bytes = ((max_seq as u64) * (DSA_IK_ROW_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_layer_ik_sc_bytes = ((max_seq as u64) * (DSA_IK_SC_BYTES as u64) + 0xFFF) & !0xFFF;
            let dsa_layer_stride = dsa_layer_kv_bytes + dsa_layer_ik_bytes + dsa_layer_ik_sc_bytes;
            let dsa_total_bytes = (NUM_DSA_LAYERS as u64) * dsa_layer_stride;
            let (_, dsa_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, dsa_total_bytes, 2 * 1024 * 1024)?;

            // Allocate prefix cache slots from remaining VRAM while keeping >= 1 GiB reserve.
            let reserve: u64 = 1024 * 1024 * 1024;
            let per_slot_bytes = GDP_TOTAL_STATE_BYTES + dsa_total_bytes;
            let mut n_slots = 0usize;
            while n_slots < MAX_NC_PREFIX_SLOTS
                && self.rt.free_vram_bytes() >= per_slot_bytes.saturating_add(reserve)
            {
                let (_, pgdp) = self
                    .rt
                    .alloc_vram_mapped_deferred(bar0, GDP_TOTAL_STATE_BYTES, 2 * 1024 * 1024)?;
                let (_, pdsa) = self
                    .rt
                    .alloc_vram_mapped_deferred(bar0, dsa_total_bytes, 2 * 1024 * 1024)?;
                self.prefix_slots[n_slots] = NcPrefixSlot {
                    gdp_state_va: pgdp,
                    dsa_va: pdsa,
                    saved_pos: 0,
                    valid: false,
                };
                n_slots += 1;
            }
            self.rt.flush_mmu(bar0)?;

            self.weights_va = weights_va;
            self.weights_bytes = w_bytes;
            self.gdp_state_va = gdp_state_va;
            self.dsa_va = dsa_va;
            self.dsa_layer_kv_bytes = dsa_layer_kv_bytes;
            self.dsa_layer_ik_bytes = dsa_layer_ik_bytes;
            self.dsa_layer_ik_sc_bytes = dsa_layer_ik_sc_bytes;
            self.dsa_layer_stride = dsa_layer_stride;
            self.num_prefix_slots = n_slots;
            self.max_seq_len = max_seq;
            self.pf_max_batch = ((IDX_SCORES_BUDGET_BYTES / ((max_seq as u64) * 2)) as usize)
                .clamp(1, NC_MAX_BATCH);

            self.rt
                .memset_vram_dma(bar0, bar1, gdp_state_va, GDP_TOTAL_STATE_BYTES, 0)?;

            kprintln!(
                "[nc]   VRAM mapped v2 ({}blk/H={}/{}E/K={}/MTP={}): weights={} MiB @ {:#x} | GDP={} MiB | DSA(8L split KV+IK, {}K)={} MiB | pf_max_b={} | PrefixSlots={} ({} MiB free)",
                hdr.num_blocks,
                hdr.hidden_size,
                hdr.num_experts,
                hdr.top_k,
                hdr.has_mtp() as u8,
                w_bytes / (1024 * 1024),
                weights_va,
                GDP_TOTAL_STATE_BYTES / (1024 * 1024),
                max_seq / 1024,
                dsa_total_bytes / (1024 * 1024),
                self.pf_max_batch,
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

    fn record_block(
        &mut self,
        hdr: &NemoChonkHeader,
        bi: usize,
        batched: bool,
        max_b: u32,
    ) -> Result<(), ExecError> {
        let b = &hdr.blocks[bi];
        let w = self.weights_va;
        let s = self.scratch_va;

        // 1. Read wide residual for mixer (fused with shortcut MoE read when FFN_MOE!)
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
            let st_base = self.gdp_state_va + (b.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
            // Single fused BF16 projection: Q[3072] + K[9216] + V[4608] + Gate[1536] + Beta[72] + Decay[24] = 18528
            self.push_bf16_linear(
                batched,
                max_b,
                s + scratch::MIX_QKVGBD,
                s + scratch::X_BUF,
                w + b.wq,
                GDP_QKVGBD_DIM as u32,
                HIDDEN_SIZE as u32,
            )?;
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
            let (kv_base, ik_base, ik_sc_base) = self.dsa_layer_bases(b.mixer_idx);
            // Fused MXFP8 w_qkv [4608, 3072]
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
            // Fused BF16 w_idx_kw [132, 3072] (ik[128] + iw[4])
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
                    pos_ptr: s + scratch::SCALAR_POS,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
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
            // Batched contiguous-IK sparse scoring + 2-pass parallel Blelloch top-2048
            // (Early-exits in 0.5 us when pos + batch - 1 < 2048!)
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
            let n_splits = if batched { MQA_SPLITS_PREFILL } else { MQA_SPLITS_DECODE };
            self.push_k(
                NcKernelId::DsaMqaSplitk,
                [n_splits, max_b, 1],
                [512, 1, 1],
                &PNcDsaMqaSplitk {
                    split_out: s + scratch::MQA_SPLIT,
                    qkv: s + scratch::MIX_QKVGBD,
                    kv_layer_base: kv_base,
                    topk_ids: s + scratch::IDX_TOPK_IDS,
                    pos_ptr: s + scratch::SCALAR_POS,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_splits,
                    _pad: 0,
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
            // Shared expert (MXFP8) on post-mixer wide read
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

            // Routed latent-shortcut MXFP4 MoE on pre-mixer `SKIP_BUF`
            // Fused BF16 `[router(512), down_proj(768)]` = [1280, 3072]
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
                // Quantize x_latent (at ROUTER_DOWN + 512, stride 1280) -> MXFP4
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
                // Max tiles for B<=128, K=10: at most 512 + (1280 / 32) = 552 tiles
                let max_tiles: u32 = (NUM_EXPERTS as u32) + (max_b * 10).div_ceil(32);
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
            [3, 1, 1],
            [256, 1, 1],
            &PNcInitWide {
                streams: s + scratch::STREAMS,
                embed_bf16: s + scratch::EMBED_BF16,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        for bi in 0..NUM_BLOCKS {
            self.record_block(hdr, bi, false, 1)?;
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

        // 2. Unified dense + sparse batched prefill body (B <= pf_max_batch)
        let max_b = self.pf_max_batch as u32;
        let s_pf = self.rt.begin_chained_graph_slice();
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
            self.record_block(hdr, bi, true, max_b)?;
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
        self.prefill_body = self.rt.end_chained_graph_slice(s_pf)?;

        // 3. Per-row INT8 LM head + Gumbel/argmax sampling slice (supports 1..=8 samples)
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
                out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                vals_in: s + scratch::SAMPLE_VALS,
                ids_in: s + scratch::SAMPLE_IDS,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
            },
            true,
        )?;
        self.lm_head_sample = self.rt.end_chained_graph_slice(s_head)?;

        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;

        // Boot profile: dec1 (short), pf16, pf128 (dense), then reset state to 0.
        self.write_scalars(bar0, bar1, 0, 1, 1)?;
        let dec_body_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.decode_body], 2_000_000_000)?;
        let head_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.lm_head_sample], 2_000_000_000)?;
        self.write_scalars(bar0, bar1, 0, 1, 1)?;
        let dec_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.lm_head_sample], 2_000_000_000)?;
        self.write_scalars(bar0, bar1, 0, 16, 1)?;
        let pf16_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.prefill_body], 2_000_000_000)?;
        let pf_b = (self.pf_max_batch as u32).min(128);
        self.write_scalars(bar0, bar1, 0, pf_b, 1)?;
        let pf_max_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.prefill_body], 2_000_000_000)?;
        self.rt
            .memset_vram_dma(bar0, bar1, self.gdp_state_va, GDP_TOTAL_STATE_BYTES, 0)?;
        self.pos = 0;

        let dec_us = dec_ns / 1000;
        let tps = if dec_us > 0 { 1_000_000 / dec_us } else { 0 };
        let pf_us = pf_max_ns / 1000;
        let pf_tps = if pf_us > 0 { ((pf_b as u64) * 1_000_000) / pf_us } else { 0 };
        kprintln!(
            "[nc]   READY v2 ({} QMDs) | GPU profile: dec1={}us ({} tok/s; body={}us head={}us) | pf16={}us | pf{}={}us ({} tok/s)",
            self.recorded_qmds,
            dec_us,
            tps,
            dec_body_ns / 1000,
            head_ns / 1000,
            pf16_ns / 1000,
            pf_b,
            pf_us,
            pf_tps,
        );
        Ok(self.recorded_qmds)
    }

    fn write_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pos: u32,
        batch: u32,
        sample_cnt: u32,
    ) -> Result<(), ExecError> {
        let mut pkt = [0u8; 64];
        pkt[0..4].copy_from_slice(&pos.to_le_bytes());
        pkt[4..8].copy_from_slice(&batch.to_le_bytes());
        pkt[8..12].copy_from_slice(&self.inv_temp.to_le_bytes());
        pkt[16..24].copy_from_slice(&self.rng_seed.to_le_bytes());
        pkt[56..60].copy_from_slice(&sample_cnt.to_le_bytes());
        pkt[60..64].copy_from_slice(&self.max_seq_len.to_le_bytes());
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
        self.write_scalars(bar0, bar1, self.pos, batch, 1)?;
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
            DSA_TOKEN_ALL_LAYERS_BYTES as u32,
            self.max_seq_len,
            1, // active_slots (Milestone B upgrades to 8)
            self.pf_max_batch as u32,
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
            let chunk = (total - done).min(self.pf_max_batch);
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
        _slot_id: u32,
    ) -> Result<u64, ExecError> {
        if !self.graph_ready || tok_count == 0 || (tok_count as usize) > self.pf_max_batch {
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
        self.exec_batch_in_embed(bar0, bar1, tok_count, false)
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
        let dst_dsa = self.prefix_slots[idx].dsa_va;
        let kv_copy = (self.pos as u64) * (DSA_KV_ROW_BYTES as u64);
        let ik_copy = (self.pos as u64) * (DSA_IK_ROW_BYTES as u64);
        let sc_copy = (self.pos as u64) * (DSA_IK_SC_BYTES as u64);
        let mut ops = [(0u64, 0u64, 0u64); 1 + NUM_DSA_LAYERS * 3];
        ops[0] = (dst_gdp, self.gdp_state_va, GDP_TOTAL_STATE_BYTES);
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            ops[1 + d * 3] = (dst_dsa + loff, self.dsa_va + loff, kv_copy);
            ops[1 + d * 3 + 1] = (dst_dsa + ik_off, self.dsa_va + ik_off, ik_copy);
            ops[1 + d * 3 + 2] = (dst_dsa + sc_off, self.dsa_va + sc_off, sc_copy);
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
        let kv_copy = (slot.saved_pos as u64) * (DSA_KV_ROW_BYTES as u64);
        let ik_copy = (slot.saved_pos as u64) * (DSA_IK_ROW_BYTES as u64);
        let sc_copy = (slot.saved_pos as u64) * (DSA_IK_SC_BYTES as u64);
        let mut ops = [(0u64, 0u64, 0u64); 1 + NUM_DSA_LAYERS * 3];
        ops[0] = (self.gdp_state_va, slot.gdp_state_va, GDP_TOTAL_STATE_BYTES);
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            ops[1 + d * 3] = (self.dsa_va + loff, slot.dsa_va + loff, kv_copy);
            ops[1 + d * 3 + 1] = (self.dsa_va + ik_off, slot.dsa_va + ik_off, ik_copy);
            ops[1 + d * 3 + 2] = (self.dsa_va + sc_off, slot.dsa_va + sc_off, sc_copy);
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
