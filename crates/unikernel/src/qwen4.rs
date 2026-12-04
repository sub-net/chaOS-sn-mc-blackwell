//! Bare-metal Ring-0 `Qwen4-35B-A3B-NVFP4` inference runner on `BlackwellRuntime`.
//!
//! Pre-records the 40-layer Qwen4 transformer into two reusable GDDR7-resident
//! [`GraphSlice`] segments (`decode_body` = ~685 QMDs, `decode_head` = 6 QMDs):
//! - Intermediate prefill tokens execute `decode_body` only (skipping the 1 GB `lm_head`).
//! - Decode and final prefill tokens chain `[decode_body, decode_head]` in one doorbell ring.

use core::mem::size_of;

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::{BlackwellRuntime, GraphSlice};
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::format::{LayerOffsets, ModelHeader, NUM_LAYERS};
use inference::kernels::{
    KernelBundle, KernelId, KernelMeta, NUM_KERNELS, PREFILL_MAX_BATCH, PBBf16Gemm,
    PBBf16GemmHcCombine, PBGdnConvSilu, PBGdnDeltaRule, PBGdnInProj, PBHcDownInject, PBHcNorm,
    PBHcUpMix, PBInitResHc, PBMoeNvfp4DownHc, PBMoeNvfp4GateUp, PBMoeRouterTopk8, PBPleFused,
    PBQsaGqaPrefill, PBQsaQkRopeCache, PBQsaQkvProj, PBSharedGateUpSilu, PBf16Matvec,
    PBf16MatvecHcCombine, PBf16ToF32, PGdnConvSilu, PGdnDeltaRule, PGdnInProj, PHcDownInject,
    PHcNorm, PHcUpMix, PInitResHc, PMoeNvfp4DownHc, PMoeNvfp4GateUp, PMoeRouterTopk8, PPleFused,
    PQsaGqaDecode, PQsaQkRopeCache, PQsaQkvProj, PSampleStage1, PSampleStage2, PSharedGateUpSilu,
    param_bytes, scratch,
};

/// Default KV cache capacity in tokens (16,384 tokens -> 320 MiB BF16 across 10 QSA layers).
pub const DEFAULT_MAX_SEQ_LEN: u32 = 16_384;

/// Static BSS storage for the 8.5 KiB `ModelHeader` so we never touch the Ring-0 stack.
#[repr(C, align(8))]
struct HeaderStorage([u8; size_of::<ModelHeader>()]);
static mut HEADER_BUF: HeaderStorage = HeaderStorage([0u8; size_of::<ModelHeader>()]);

/// Active Qwen4 model allocations & pre-recorded compute graphs on RTX 5090 GDDR7.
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
    gdn_conv_va: u64,
    gdn_conv_bytes: u64,
    ple_conv_va: u64,
    ple_conv_bytes: u64,
    k_cache_va: u64,
    v_cache_va: u64,

    decode_body: GraphSlice,
    decode_head: GraphSlice,
    prefill_batch: GraphSlice,
    graph_ready: bool,

    // Active session sampling parameters
    pos: u32,
    inv_temp: f32,
    rng_seed: u64,
}

impl Qwen4Engine {
    /// Upload the `CHQ4KERN` `sm_120a` shader bundle into GDDR7 and allocate the 4 MiB scratch arena.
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
            gdn_conv_va: 0,
            gdn_conv_bytes: 0,
            ple_conv_va: 0,
            ple_conv_bytes: 0,
            k_cache_va: 0,
            v_cache_va: 0,
            decode_body: GraphSlice::default(),
            decode_head: GraphSlice::default(),
            prefill_batch: GraphSlice::default(),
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
            },
            true,
        )?;
        eng.push_k(
            KernelId::HcNorm,
            [4, 1, 1],
            [512, 1, 1],
            &PHcNorm {
                x_norm: scratch_va + scratch::X_NORM,
                res_hc: scratch_va + scratch::RES_HC,
                w_bf16: scratch_va + scratch::HC_GATE,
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

        let max_seq = if (256..=65536).contains(&requested_max_seq) {
            requested_max_seq
        } else {
            DEFAULT_MAX_SEQ_LEN
        };

        if self.weights_va == 0 {
            let w_bytes = hdr.vram_total_bytes;
            let (_, weights_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, w_bytes, 2 * 1024 * 1024)?;

            let mut n_gdn = 0u64;
            let mut n_qsa = 0u64;
            for l in 0..NUM_LAYERS {
                if hdr.is_full_attn(l) {
                    n_qsa += 1;
                } else {
                    n_gdn += 1;
                }
            }

            let gdn_s_bytes = n_gdn * 32 * 128 * 128 * 4;
            let (_, gdn_s_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, gdn_s_bytes, 2 * 1024 * 1024)?;

            let gdn_conv_bytes = n_gdn * 8192 * 3 * 4;
            let (_, gdn_conv_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, gdn_conv_bytes, 2 * 1024 * 1024)?;

            let ple_conv_bytes = 9 * 8192 * 4;
            let (_, ple_conv_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, ple_conv_bytes, 0x1000)?;

            let kv_bytes = n_qsa * 2 * (max_seq as u64) * 256 * 2;
            let (_, k_cache_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)?;
            let (_, v_cache_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, kv_bytes, 2 * 1024 * 1024)?;

            self.rt.flush_mmu(bar0)?;

            self.weights_va = weights_va;
            self.weights_bytes = w_bytes;
            self.gdn_s_va = gdn_s_va;
            self.gdn_s_bytes = gdn_s_bytes;
            self.gdn_conv_va = gdn_conv_va;
            self.gdn_conv_bytes = gdn_conv_bytes;
            self.ple_conv_va = ple_conv_va;
            self.ple_conv_bytes = ple_conv_bytes;
            self.k_cache_va = k_cache_va;
            self.v_cache_va = v_cache_va;
            self.max_seq_len = max_seq;

            self.rt.memset_vram_dma(bar0, bar1, gdn_s_va, gdn_s_bytes, 0)?;
            self.rt.memset_vram_dma(bar0, bar1, gdn_conv_va, gdn_conv_bytes, 0)?;
            self.rt.memset_vram_dma(bar0, bar1, ple_conv_va, ple_conv_bytes, 0)?;

            kprintln!(
                "[q4]   VRAM mapped: weights={} MiB @ {:#x} | GDN={} MiB | KV({} tok)={} MiB",
                w_bytes / (1024 * 1024),
                weights_va,
                (gdn_s_bytes + gdn_conv_bytes) / (1024 * 1024),
                max_seq,
                (kv_bytes * 2) / (1024 * 1024),
            );
        }

        self.header = Some(hdr);
        self.graph_ready = false;
        Ok(())
    }

    /// Handle `MsgType::ModelChunk`: stream a chunk of the 21.17 GiB GDDR7 backbone via CE DMA.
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
        let p = PBBf16Gemm {
            out,
            w,
            x,
            m,
            k,
            scale,
            act_mode,
            batch_ptr: self.scratch_va + scratch::SCALAR_BATCH,
        };
        let grid_x = m.div_ceil(32);
        self.push_k(KernelId::BBf16Gemm, [grid_x, 1, 1], [128, 1, 1], &p, wait_after)
    }

    fn record_hc_block(
        &mut self,
        w_norm: u64,
        w_down: u64,
        w_up: u64,
        w_inject: Option<u64>,
    ) -> Result<usize, ExecError> {
        let sb = self.scratch_va;
        self.push_k(
            KernelId::HcNorm,
            [4, 1, 1],
            [512, 1, 1],
            &PHcNorm {
                x_norm: sb + scratch::X_NORM,
                res_hc: sb + scratch::RES_HC,
                w_bf16: w_norm,
            },
            true,
        )?;
        let (grid_down, w_inj_va) = match w_inject {
            Some(v) => (260, v),
            None => (256, w_down),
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
            },
            true,
        )?;
        self.push_k(
            KernelId::HcUpMix,
            [512, 1, 1],
            [128, 1, 1],
            &PHcUpMix {
                cur: sb + scratch::CUR,
                w_up,
                lo: sb + scratch::HC_LO,
                x_norm: sb + scratch::X_NORM,
            },
            true,
        )?;
        Ok(3)
    }

    fn record_gdn_attn(&mut self, l: &LayerOffsets, gdn_idx: u64) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        self.push_k(
            KernelId::GdnInProj,
            [3088, 1, 1],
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
            },
            true,
        )?;
        let layer_conv_va = self.gdn_conv_va + gdn_idx * (8192 * 3 * 4);
        let layer_s_va = self.gdn_s_va + gdn_idx * (32 * 128 * 128 * 4);
        self.push_k(
            KernelId::GdnConvSilu,
            [32, 1, 1],
            [256, 1, 1],
            &PGdnConvSilu {
                qkv: sb + scratch::QKV,
                conv_w: wb + l.attn[4],
                conv_state: layer_conv_va,
            },
            true,
        )?;
        self.push_k(
            KernelId::GdnDeltaRule,
            [32, 1, 1],
            [128, 1, 1],
            &PGdnDeltaRule {
                out: sb + scratch::ATTN_MID,
                qkv: sb + scratch::QKV,
                z: sb + scratch::Z_BUF,
                a_in: sb + scratch::A_BUF,
                b_in: sb + scratch::B_BUF,
                a_log: wb + l.attn[5],
                dt_bias: wb + l.attn[6],
                norm_w: wb + l.attn[7],
                state_s: layer_s_va,
            },
            true,
        )?;
        self.push_k(
            KernelId::Bf16MatvecHcCombine,
            [512, 1, 1],
            [128, 1, 1],
            &PBf16MatvecHcCombine {
                res_hc: sb + scratch::RES_HC,
                w: wb + l.attn[8],
                x: sb + scratch::ATTN_MID,
                inject: sb + scratch::HC_INJECT,
                k: 4096,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_qsa_attn(&mut self, l: &LayerOffsets, qsa_idx: u64) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let max_seq = self.max_seq_len;
        let kv_layer_stride = 2u64 * (max_seq as u64) * 256 * 2;
        let layer_k_va = self.k_cache_va + qsa_idx * kv_layer_stride;
        let layer_v_va = self.v_cache_va + qsa_idx * kv_layer_stride;

        self.push_k(
            KernelId::QsaQkvProj,
            [2304, 1, 1],
            [128, 1, 1],
            &PQsaQkvProj {
                out_q: sb + scratch::QKV,
                out_k: sb + scratch::QSA_K_RAW,
                out_v: sb + scratch::QSA_V_RAW,
                w_q: wb + l.attn[0],
                w_k: wb + l.attn[1],
                w_v: wb + l.attn[2],
                x: sb + scratch::CUR,
            },
            true,
        )?;
        self.push_k(
            KernelId::QsaQkRopeCache,
            [18, 1, 1],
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
            },
            true,
        )?;
        self.push_k(
            KernelId::QsaGqaDecode,
            [16, 1, 1],
            [256, 1, 1],
            &PQsaGqaDecode {
                attn_out: sb + scratch::ATTN_MID,
                q: sb + scratch::Z_BUF,
                gate: sb + scratch::QSA_GATE,
                k_cache: layer_k_va,
                v_cache: layer_v_va,
                pos_ptr: sb + scratch::SCALAR_POS,
                max_seq_len: max_seq,
            },
            true,
        )?;
        self.push_k(
            KernelId::Bf16MatvecHcCombine,
            [512, 1, 1],
            [128, 1, 1],
            &PBf16MatvecHcCombine {
                res_hc: sb + scratch::RES_HC,
                w: wb + l.attn[3],
                x: sb + scratch::ATTN_MID,
                inject: sb + scratch::HC_INJECT,
                k: 4096,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_moe_block(&mut self, l: &LayerOffsets) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;

        // 1. Router logits + fused shared gate/up/scalar run concurrently (all read `cur`)!
        self.push_matvec(sb + scratch::ROUTER_LOGITS, wb + l.router, sb + scratch::CUR, 256, 2048, 1.0, 0, false)?;
        self.push_k(
            KernelId::SharedGateUpSilu,
            [257, 1, 1],
            [64, 1, 1],
            &PSharedGateUpSilu {
                out_mid: sb + scratch::SH_MID,
                out_scalar: sb + scratch::SH_SCALAR,
                w_gate: wb + l.shared_gate_proj,
                w_up: wb + l.shared_up_proj,
                w_sh_gate: wb + l.shared_expert_gate,
                x: sb + scratch::CUR,
            },
            true,
        )?;

        // 2. Top-8 router selection & shared down projection run concurrently (1 WFI)!
        self.push_k(
            KernelId::MoeRouterTopk8,
            [1, 1, 1],
            [256, 1, 1],
            &PMoeRouterTopk8 {
                top_ids: sb + scratch::TOP_IDS,
                top_weights: sb + scratch::TOP_WEIGHTS,
                logits: sb + scratch::ROUTER_LOGITS,
            },
            false,
        )?;
        self.push_matvec(sb + scratch::SH_OUT, wb + l.shared_down_proj, sb + scratch::SH_MID, 2048, 512, 1.0, 0, true)?;

        // 3. NVFP4 Gate+Up -> Fused NVFP4 Down + Shared Add + HC Combine!
        self.push_k(
            KernelId::MoeNvfp4GateUp,
            [64, 8, 1],
            [256, 1, 1],
            &PMoeNvfp4GateUp {
                act_out: sb + scratch::MOE_ACT,
                gate_base: wb + l.exp_gate_base,
                up_base: wb + l.exp_up_base,
                x: sb + scratch::CUR,
                top_ids: sb + scratch::TOP_IDS,
            },
            true,
        )?;

        // 4. Fused NVFP4 Down + Shared Add + HC Combine!
        self.push_k(
            KernelId::MoeNvfp4DownHc,
            [512, 1, 1],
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
            },
            true,
        )?;
        Ok(6)
    }

    fn record_b_hc_block(
        &mut self,
        w_norm: u64,
        w_down: u64,
        w_up: u64,
        w_inject: u64,
    ) -> Result<usize, ExecError> {
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        self.push_k(
            KernelId::BHcNorm,
            [4, PREFILL_MAX_BATCH as u32, 1],
            [512, 1, 1],
            &PBHcNorm {
                x_norm: sb + scratch::B_X_NORM,
                res_hc: sb + scratch::B_RES_HC,
                w_bf16: w_norm,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::BHcDownInject,
            [33, 1, 1],
            [128, 1, 1],
            &PBHcDownInject {
                lo_out: sb + scratch::B_HC_LO,
                inject_out: sb + scratch::B_HC_INJECT,
                w_down,
                w_inject,
                x_norm: sb + scratch::B_X_NORM,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::BHcUpMix,
            [64, 1, 1],
            [128, 1, 1],
            &PBHcUpMix {
                cur: sb + scratch::B_CUR,
                w_up,
                lo: sb + scratch::B_HC_LO,
                x_norm: sb + scratch::B_X_NORM,
                batch_ptr: bp,
            },
            true,
        )?;
        Ok(3)
    }

    fn record_b_gdn_attn(&mut self, l: &LayerOffsets, gdn_idx: u64) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        self.push_k(
            KernelId::BGdnInProj,
            [386, 1, 1],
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
                batch_ptr: bp,
            },
            true,
        )?;
        let layer_conv_va = self.gdn_conv_va + gdn_idx * (8192 * 3 * 4);
        let layer_s_va = self.gdn_s_va + gdn_idx * (32 * 128 * 128 * 4);
        self.push_k(
            KernelId::BGdnConvSilu,
            [32, 1, 1],
            [256, 1, 1],
            &PBGdnConvSilu {
                qkv: sb + scratch::B_QKV,
                conv_w: wb + l.attn[4],
                conv_state: layer_conv_va,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::BGdnDeltaRule,
            [32, 1, 1],
            [512, 1, 1],
            &PBGdnDeltaRule {
                out: sb + scratch::B_ATTN_MID,
                qkv: sb + scratch::B_QKV,
                z: sb + scratch::B_Z_BUF,
                a_in: sb + scratch::B_A_BUF,
                b_in: sb + scratch::B_B_BUF,
                a_log: wb + l.attn[5],
                dt_bias: wb + l.attn[6],
                norm_w: wb + l.attn[7],
                state_s: layer_s_va,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::BBf16GemmHcCombine,
            [64, 1, 1],
            [128, 1, 1],
            &PBBf16GemmHcCombine {
                res_hc: sb + scratch::B_RES_HC,
                w: wb + l.attn[8],
                x: sb + scratch::B_ATTN_MID,
                inject: sb + scratch::B_HC_INJECT,
                k: 4096,
                _pad: 0,
                batch_ptr: bp,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_b_qsa_attn(&mut self, l: &LayerOffsets, qsa_idx: u64) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let max_seq = self.max_seq_len;
        let kv_layer_stride = 2u64 * (max_seq as u64) * 256 * 2;
        let layer_k_va = self.k_cache_va + qsa_idx * kv_layer_stride;
        let layer_v_va = self.v_cache_va + qsa_idx * kv_layer_stride;

        self.push_k(
            KernelId::BQsaQkvProj,
            [288, 1, 1],
            [128, 1, 1],
            &PBQsaQkvProj {
                out_q: sb + scratch::B_QKV,
                out_k: sb + scratch::B_QSA_K_RAW,
                out_v: sb + scratch::B_QSA_V_RAW,
                w_q: wb + l.attn[0],
                w_k: wb + l.attn[1],
                w_v: wb + l.attn[2],
                x: sb + scratch::B_CUR,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::BQsaQkRopeCache,
            [18, PREFILL_MAX_BATCH as u32, 1],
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
                _pad: 0,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::BQsaGqaPrefill,
            [16, PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PBQsaGqaPrefill {
                attn_out: sb + scratch::B_ATTN_MID,
                q: sb + scratch::B_Z_BUF,
                gate: sb + scratch::B_QSA_GATE,
                k_cache: layer_k_va,
                v_cache: layer_v_va,
                pos_ptr: sb + scratch::SCALAR_POS,
                max_seq_len: max_seq,
                _pad: 0,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::BBf16GemmHcCombine,
            [64, 1, 1],
            [128, 1, 1],
            &PBBf16GemmHcCombine {
                res_hc: sb + scratch::B_RES_HC,
                w: wb + l.attn[3],
                x: sb + scratch::B_ATTN_MID,
                inject: sb + scratch::B_HC_INJECT,
                k: 4096,
                _pad: 0,
                batch_ptr: bp,
            },
            true,
        )?;
        Ok(4)
    }

    fn record_b_moe_block(&mut self, l: &LayerOffsets) -> Result<usize, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;

        self.push_b_gemm(sb + scratch::B_ROUTER_LOGITS, wb + l.router, sb + scratch::B_CUR, 256, 2048, 1.0, 0, false)?;
        self.push_k(
            KernelId::BSharedGateUpSilu,
            [17, 1, 1],
            [128, 1, 1],
            &PBSharedGateUpSilu {
                out_mid: sb + scratch::B_SH_MID,
                out_scalar: sb + scratch::B_SH_SCALAR,
                w_gate: wb + l.shared_gate_proj,
                w_up: wb + l.shared_up_proj,
                w_sh_gate: wb + l.shared_expert_gate,
                x: sb + scratch::B_CUR,
                batch_ptr: bp,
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
            },
            false,
        )?;
        self.push_b_gemm(sb + scratch::B_SH_OUT, wb + l.shared_down_proj, sb + scratch::B_SH_MID, 2048, 512, 1.0, 0, true)?;
        self.push_k(
            KernelId::BMoeNvfp4GateUp,
            [64, (PREFILL_MAX_BATCH * 8) as u32, 1],
            [256, 1, 1],
            &PBMoeNvfp4GateUp {
                act_out: sb + scratch::B_MOE_ACT,
                gate_base: wb + l.exp_gate_base,
                up_base: wb + l.exp_up_base,
                x: sb + scratch::B_CUR,
                top_ids: sb + scratch::B_TOP_IDS,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::BMoeNvfp4DownHc,
            [512, PREFILL_MAX_BATCH as u32, 1],
            [128, 1, 1],
            &PBMoeNvfp4DownHc {
                res_hc: sb + scratch::B_RES_HC,
                down_base: wb + l.exp_down_base,
                act_in: sb + scratch::B_MOE_ACT,
                top_ids: sb + scratch::B_TOP_IDS,
                top_weights: sb + scratch::B_TOP_WEIGHTS,
                sh_out: sb + scratch::B_SH_OUT,
                sh_scalar: sb + scratch::B_SH_SCALAR,
                inject: sb + scratch::B_HC_INJECT,
                batch_ptr: bp,
            },
            true,
        )?;
        Ok(6)
    }

    /// Handle `MsgType::ModelFinalize`: pre-record `decode_body` + `decode_head` into GDDR7 VRAM.
    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let wb = self.weights_va;
        let sb = self.scratch_va;

        self.rt.begin_compute_batch();
        let mut qmd_count = 0usize;

        // --- Slice 1: `decode_body` (40 layers, runs on every prefill & decode token) ---
        let body_start = self.rt.begin_graph_slice();
        self.push_k(
            KernelId::InitResHc,
            [8, 1, 1],
            [256, 1, 1],
            &PInitResHc {
                res_hc: sb + scratch::RES_HC,
                embed_bf16: sb + scratch::EMBED_BF16,
            },
            true,
        )?;
        qmd_count += 1;

        let mut gdn_idx = 0u64;
        let mut qsa_idx = 0u64;

        for li in 0..NUM_LAYERS {
            let l = &hdr.layers[li];

            if li as u32 == hdr.ple_layer_idx {
                self.push_k(
                    KernelId::Bf16ToF32,
                    [8, 1, 1],
                    [256, 1, 1],
                    &PBf16ToF32 {
                        dst: sb + scratch::PLE_EMB,
                        src: sb + scratch::PLE_BF16,
                        n: 2048,
                    },
                    true,
                )?;
                self.push_matvec(sb + scratch::PLE_K_RAW, wb + hdr.ple_key_proj, sb + scratch::PLE_EMB, 8192, 2048, 1.0, 0, false)?;
                self.push_matvec(sb + scratch::PLE_V, wb + hdr.ple_value_proj, sb + scratch::PLE_EMB, 2048, 2048, 1.0, 0, true)?;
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
                    },
                    true,
                )?;
                qmd_count += 4;
            }

            qmd_count += self.record_hc_block(
                wb + l.attn_hc_norm,
                wb + l.attn_hc_down,
                wb + l.attn_hc_up,
                Some(wb + l.attn_hc_inject),
            )?;
            if !hdr.is_full_attn(li) {
                qmd_count += self.record_gdn_attn(l, gdn_idx)?;
                gdn_idx += 1;
            } else {
                qmd_count += self.record_qsa_attn(l, qsa_idx)?;
                qsa_idx += 1;
            }

            qmd_count += self.record_hc_block(
                wb + l.mlp_hc_norm,
                wb + l.mlp_hc_down,
                wb + l.mlp_hc_up,
                Some(wb + l.mlp_hc_inject),
            )?;
            qmd_count += self.record_moe_block(l)?;
        }
        self.decode_body = self.rt.end_graph_slice(body_start);

        // --- Slice 2: `decode_head` (final HC + lm_head + sampler; skipped on non-final prefill!) ---
        let head_start = self.rt.begin_graph_slice();
        qmd_count += self.record_hc_block(
            wb + hdr.final_hc_norm,
            wb + hdr.final_hc_down,
            wb + hdr.final_hc_up,
            None,
        )?;
        self.push_matvec(sb + scratch::LOGITS, wb + hdr.lm_head, sb + scratch::CUR, hdr.vocab_size, 2048, 1.0, 0, true)?;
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
        self.decode_head = self.rt.end_graph_slice(head_start);

        // --- Slice 3: `prefill_batch` (40-layer dynamic B=1..16 batched prefill!) ---
        let prefill_start = self.rt.begin_graph_slice();
        let bp = sb + scratch::SCALAR_BATCH;
        self.push_k(
            KernelId::BInitResHc,
            [8, PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PBInitResHc {
                res_hc: sb + scratch::B_RES_HC,
                ple_emb: sb + scratch::B_PLE_EMB,
                pairs_bf16: sb + scratch::B_PAIRS_BF16,
                batch_ptr: bp,
            },
            true,
        )?;
        qmd_count += 1;

        let mut b_gdn_idx = 0u64;
        let mut b_qsa_idx = 0u64;

        for li in 0..NUM_LAYERS {
            let l = &hdr.layers[li];

            if li as u32 == hdr.ple_layer_idx {
                self.push_b_gemm(sb + scratch::B_PLE_K_RAW, wb + hdr.ple_key_proj, sb + scratch::B_PLE_EMB, 8192, 2048, 1.0, 0, false)?;
                self.push_b_gemm(sb + scratch::B_PLE_V, wb + hdr.ple_value_proj, sb + scratch::B_PLE_EMB, 2048, 2048, 1.0, 0, true)?;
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
                    },
                    true,
                )?;
                qmd_count += 3;
            }

            qmd_count += self.record_b_hc_block(
                wb + l.attn_hc_norm,
                wb + l.attn_hc_down,
                wb + l.attn_hc_up,
                wb + l.attn_hc_inject,
            )?;
            if !hdr.is_full_attn(li) {
                qmd_count += self.record_b_gdn_attn(l, b_gdn_idx)?;
                b_gdn_idx += 1;
            } else {
                qmd_count += self.record_b_qsa_attn(l, b_qsa_idx)?;
                b_qsa_idx += 1;
            }

            qmd_count += self.record_b_hc_block(
                wb + l.mlp_hc_norm,
                wb + l.mlp_hc_down,
                wb + l.mlp_hc_up,
                wb + l.mlp_hc_inject,
            )?;
            qmd_count += self.record_b_moe_block(l)?;
        }
        self.prefill_batch = self.rt.end_graph_slice(prefill_start);

        // Sync all QMD + CB0 descriptors ONCE into GDDR7 VRAM!
        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;
        kprintln!(
            "[q4]   pre-recorded 40-layer Qwen4 graphs: {} sm_120a QMDs (body={}B head={}B prefill16={}B)",
            qmd_count,
            self.decode_body.pb_bytes,
            self.decode_head.pb_bytes,
            self.prefill_batch.pb_bytes,
        );
        Ok(qmd_count)
    }

    /// Handle `MsgType::SessionReset`: zero GDN + PLE recurrent states and set sampling params.
    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        temp: f32,
        seed: u64,
    ) -> Result<(), ExecError> {
        if !self.graph_ready {
            return Err(ExecError::MissingStaticInfo);
        }
        self.pos = 0;
        self.inv_temp = if temp > 1e-5 { 1.0 / temp } else { 0.0 };
        self.rng_seed = seed.max(1);
        self.rt.memset_vram_dma(bar0, bar1, self.gdn_s_va, self.gdn_s_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, self.gdn_conv_va, self.gdn_conv_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, self.ple_conv_va, self.ple_conv_bytes, 0)?;
        Ok(())
    }

    /// Execute one or more tokens from the bulk `(embed_bf16[4096 B], ple_bf16[4096 B])` array.
    /// Uses dynamic batched prefill (`prefill_batch`, B <= 16) for multi-token prompts so dense
    /// weights are read ONCE per 16 tokens, and chains `[decode_body, decode_head]` on the final
    /// sampled token.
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
        let pair_sz = 8192usize;
        let total = token_count as usize;
        if pairs_bytes.len() < total * pair_sz {
            return Err(ExecError::DmaOutOfMemory);
        }
        if self.pos.saturating_add(token_count) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }

        let mut total_gpu_ns = 0u64;
        let mut scalar_pkt = [0u8; 24];

        // Number of non-final prefill tokens that can run in batched chunks (B <= 16).
        let prefill_end = if want_sample { total - 1 } else { total };
        let mut idx = 0usize;

        while idx < prefill_end {
            let rem = prefill_end - idx;
            if rem >= 2 {
                let batch = rem.min(PREFILL_MAX_BATCH);
                let chunk = &pairs_bytes[idx * pair_sz..(idx + batch) * pair_sz];
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::B_PAIRS_BF16, chunk)?;

                scalar_pkt[0..4].copy_from_slice(&self.pos.to_le_bytes());
                scalar_pkt[4..8].copy_from_slice(&self.inv_temp.to_le_bytes());
                scalar_pkt[8..16].copy_from_slice(&0u64.to_le_bytes());
                scalar_pkt[16..20].copy_from_slice(&0u32.to_le_bytes());
                scalar_pkt[20..24].copy_from_slice(&(batch as u32).to_le_bytes());
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &scalar_pkt)?;

                let dt = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.prefill_batch],
                    2_000_000_000,
                )?;
                total_gpu_ns = total_gpu_ns.saturating_add(dt);
                self.pos += batch as u32;
                idx += batch;
            } else {
                let pair = &pairs_bytes[idx * pair_sz..(idx + 1) * pair_sz];
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::EMBED_BF16, pair)?;

                scalar_pkt[0..4].copy_from_slice(&self.pos.to_le_bytes());
                scalar_pkt[4..8].copy_from_slice(&self.inv_temp.to_le_bytes());
                scalar_pkt[8..16].copy_from_slice(&0u64.to_le_bytes());
                scalar_pkt[16..20].copy_from_slice(&0u32.to_le_bytes());
                scalar_pkt[20..24].copy_from_slice(&1u32.to_le_bytes());
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &scalar_pkt)?;

                let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[self.decode_body], 500_000_000)?;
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
            scalar_pkt[0..4].copy_from_slice(&self.pos.to_le_bytes());
            scalar_pkt[4..8].copy_from_slice(&self.inv_temp.to_le_bytes());
            scalar_pkt[8..16].copy_from_slice(&step_seed.to_le_bytes());
            scalar_pkt[16..20].copy_from_slice(&0u32.to_le_bytes());
            scalar_pkt[20..24].copy_from_slice(&1u32.to_le_bytes());
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &scalar_pkt)?;

            let dt = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.decode_body, self.decode_head],
                500_000_000,
            )?;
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
        Ok((out_tok, total_gpu_ns))
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}
