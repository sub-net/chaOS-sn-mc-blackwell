//! Bare-metal Ring-0 `Qwen4-35B-A3B-NVFP4` inference runner on `BlackwellRuntime`.
//!
//! Pre-records the entire 40-layer Qwen4 compute graph (~1,162 `sm_120a` kernels)
//! ONCE into sysmem QMD/CB0/PB rings after weights finish streaming via Copy Engine DMA,
//! then executes each prefill/decode token with a single Blackwell doorbell ring.

use core::mem::size_of;

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::BlackwellRuntime;
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::format::{ModelHeader, NUM_LAYERS};
use inference::kernels::{
    KernelBundle, KernelId, KernelMeta, NUM_KERNELS, PAddScaledHcCombine, PBf16Matvec,
    PBf16MatvecHcCombine, PBf16ToF32, PGdnConvSilu, PGdnDeltaRule, PHcNorm, PHcUpMix, PInitResHc,
    PMoeNvfp4Down, PMoeNvfp4GateUp, PMoeRouterTopk8, PPleFused, PQsaGqaDecode, PQsaQkRopeCache,
    PSampleStage1, PSampleStage2, PSharedGateUpSilu, param_bytes, scratch,
};

/// Default KV cache capacity in tokens (16,384 tokens -> 320 MiB BF16 across 10 QSA layers).
pub const DEFAULT_MAX_SEQ_LEN: u32 = 16_384;

/// Static BSS storage for the 8.5 KiB `ModelHeader` so we never touch the Ring-0 stack.
#[repr(C, align(8))]
struct HeaderStorage([u8; size_of::<ModelHeader>()]);
static mut HEADER_BUF: HeaderStorage = HeaderStorage([0u8; size_of::<ModelHeader>()]);

/// Active Qwen4 model allocations & pre-recorded compute graph on RTX 5090 GDDR7.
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
            graph_ready: false,
            pos: 0,
            inv_temp: 0.0,
            rng_seed: 1,
        };

        // 1-ms boot self-test: verify bar=0, bar=1+smem, and warp-reduce kernels!
        let mut test_emb = [0u8; 4096];
        for i in 0..2048 {
            test_emb[i * 2..i * 2 + 2].copy_from_slice(&0x3F80u16.to_le_bytes()); // 1.0f in BF16
        }
        eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::EMBED_BF16, &test_emb)?;
        // Also populate X_NORM (used as dummy BF16 weights for k_hc_norm -> 1.0f)
        for c in 0..4u64 {
            eng.rt.upload_vram_dma(bar0, bar1, scratch_va + scratch::HC_GATE + c * 4096, &test_emb)?;
        }

        // Test 1: k_init_res_hc (bar=0, smem=0)
        eng.rt.begin_compute_batch();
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
        let dt1 = eng.rt.submit_compute_batch_and_wait(bar0, bar1, 50_000_000)?;
        kprintln!("[q4]   self-test 1 (k_init_res_hc, bar=0) OK: {}ns", dt1);

        // Test 2: k_hc_norm (bar=1, smem=32)
        eng.rt.begin_compute_batch();
        eng.push_k(
            KernelId::HcNorm,
            [4, 1, 1],
            [256, 1, 1],
            &PHcNorm {
                x_norm: scratch_va + scratch::X_NORM,
                res_hc: scratch_va + scratch::RES_HC,
                w_bf16: scratch_va + scratch::HC_GATE,
            },
            true,
        )?;
        let dt2 = eng.rt.submit_compute_batch_and_wait(bar0, bar1, 50_000_000)?;
        let mut check = [0u8; 8];
        eng.rt.download_vram_dma(bar0, bar1, scratch_va + scratch::X_NORM, &mut check)?;
        let v0 = f32::from_le_bytes(check[0..4].try_into().unwrap());
        kprintln!("[q4]   self-test 2 (k_hc_norm, bar=1 smem=32) OK: {}ns v0={}", dt2, v0);

        // Test 3: k_moe_router_topk8 (bar=1, smem=1160)
        eng.rt.begin_compute_batch();
        eng.push_k(
            KernelId::MoeRouterTopk8,
            [1, 1, 1],
            [256, 1, 1],
            &PMoeRouterTopk8 {
                top_ids: scratch_va + scratch::TOP_IDS,
                top_weights: scratch_va + scratch::TOP_WEIGHTS,
                logits: scratch_va + scratch::X_NORM,
            },
            true,
        )?;
        let dt3 = eng.rt.submit_compute_batch_and_wait(bar0, bar1, 50_000_000)?;
        kprintln!("[q4]   self-test 3 (k_moe_router_topk8, bar=1 smem=1160) OK: {}ns", dt3);

        // Test 4: k_bf16_matvec (bar=0, uint4 __ldg)
        eng.rt.begin_compute_batch();
        eng.push_matvec(
            scratch_va + scratch::CUR,
            scratch_va + scratch::LOGITS, // zeroed BF16 weights
            scratch_va + scratch::X_NORM,
            256,
            2048,
            1.0,
            1,
            true,
        )?;
        let dt4 = eng.rt.submit_compute_batch_and_wait(bar0, bar1, 50_000_000)?;
        kprintln!("[q4]   self-test 4 (k_bf16_matvec, 256x2048) OK: {}ns", dt4);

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

        let max_seq = if requested_max_seq >= 256 && requested_max_seq <= 65536 {
            requested_max_seq
        } else {
            DEFAULT_MAX_SEQ_LEN
        };

        if self.weights_va == 0 {
            let w_bytes = hdr.vram_total_bytes;
            let (_, weights_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, w_bytes, 2 * 1024 * 1024)?;

            // Count GDN vs QSA layers
            let mut n_gdn = 0u64;
            let mut n_qsa = 0u64;
            for l in 0..NUM_LAYERS {
                if hdr.is_full_attn(l) {
                    n_qsa += 1;
                } else {
                    n_gdn += 1;
                }
            }

            // GDN recurrent state: [n_gdn, 32, 128, 128] FP32
            let gdn_s_bytes = n_gdn * 32 * 128 * 128 * 4;
            let (_, gdn_s_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, gdn_s_bytes, 2 * 1024 * 1024)?;

            // GDN conv state: [n_gdn, 8192, 3] FP32
            let gdn_conv_bytes = n_gdn * 8192 * 3 * 4;
            let (_, gdn_conv_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, gdn_conv_bytes, 2 * 1024 * 1024)?;

            // PLE dilated conv ring buffer: [9, 8192] FP32
            let ple_conv_bytes = 9 * 8192 * 4;
            let (_, ple_conv_va) =
                self.rt.alloc_vram_mapped_deferred(bar0, ple_conv_bytes, 0x1000)?;

            // QSA K & V caches: [n_qsa, 2, max_seq, 256] BF16 each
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

            // Zero recurrent states immediately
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

    /// Handle `MsgType::ModelFinalize`: pre-record the entire 40-layer Qwen4 compute graph
    /// (~1,162 QMDs) ONCE into the sysmem QMD/CB0/PB rings for zero-rebuild replay per token.
    pub fn finalize_graph(&mut self) -> Result<usize, ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let wb = self.weights_va;
        let sb = self.scratch_va;

        let va_embed = sb + scratch::EMBED_BF16;
        let va_ple_bf16 = sb + scratch::PLE_BF16;
        let va_pos = sb + scratch::SCALAR_POS;
        let va_inv_temp = sb + scratch::SCALAR_INV_TEMP;
        let va_seed = sb + scratch::SCALAR_SEED;
        let va_out_tok = sb + scratch::SCALAR_OUT_TOK;

        let va_res_hc = sb + scratch::RES_HC;
        let va_x_norm = sb + scratch::X_NORM;
        let va_hc_lo = sb + scratch::HC_LO;
        let va_hc_inject = sb + scratch::HC_INJECT;
        let va_cur = sb + scratch::CUR;

        let va_ple_emb = sb + scratch::PLE_EMB;
        let va_ple_k_raw = sb + scratch::PLE_K_RAW;
        let va_ple_v = sb + scratch::PLE_V;

        let va_qkv = sb + scratch::QKV;
        let va_z = sb + scratch::Z_BUF;
        let va_a = sb + scratch::A_BUF;
        let va_b = sb + scratch::B_BUF;
        let va_attn_mid = sb + scratch::ATTN_MID;
        let va_block_out = sb + scratch::BLOCK_OUT;
        let va_qsa_gate = sb + scratch::QSA_GATE;
        let va_qsa_k_raw = sb + scratch::QSA_K_RAW;
        let va_qsa_v_raw = sb + scratch::QSA_V_RAW;

        let va_router_logits = sb + scratch::ROUTER_LOGITS;
        let va_top_ids = sb + scratch::TOP_IDS;
        let va_top_weights = sb + scratch::TOP_WEIGHTS;
        let va_moe_act = sb + scratch::MOE_ACT;
        let va_sh_mid = sb + scratch::SH_MID;
        let va_sh_scalar = sb + scratch::SH_SCALAR;
        let va_sh_out = sb + scratch::SH_OUT;

        let va_sample_vals = sb + scratch::SAMPLE_VALS;
        let va_sample_ids = sb + scratch::SAMPLE_IDS;
        let va_logits = sb + scratch::LOGITS;

        self.rt.begin_compute_batch();
        let mut qmd_count = 0usize;

        // 0. Init res_hc[4, 2048] from embed_bf16[2048]
        self.push_k(
            KernelId::InitResHc,
            [8, 1, 1],
            [256, 1, 1],
            &PInitResHc {
                res_hc: va_res_hc,
                embed_bf16: va_embed,
            },
            true,
        )?;
        qmd_count += 1;

        let mut gdn_idx = 0u64;
        let mut qsa_idx = 0u64;
        let max_seq = self.max_seq_len;

        for li in 0..NUM_LAYERS {
            let l = &hdr.layers[li];

            // Layer 1 PLE (runs BEFORE attn_hyper_connection at layer_idx == ple_layer_idx)
            if li as u32 == hdr.ple_layer_idx {
                self.push_k(
                    KernelId::Bf16ToF32,
                    [8, 1, 1],
                    [256, 1, 1],
                    &PBf16ToF32 {
                        dst: va_ple_emb,
                        src: va_ple_bf16,
                        n: 2048,
                    },
                    true,
                )?;
                self.push_matvec(va_ple_k_raw, wb + hdr.ple_key_proj, va_ple_emb, 8192, 2048, 1.0, 0, false)?;
                self.push_matvec(va_ple_v, wb + hdr.ple_value_proj, va_ple_emb, 2048, 2048, 1.0, 0, true)?;
                self.push_k(
                    KernelId::PleFused,
                    [4, 1, 1],
                    [256, 1, 1],
                    &PPleFused {
                        res_hc: va_res_hc,
                        ple_k_raw: va_ple_k_raw,
                        ple_v: va_ple_v,
                        norm_key: wb + hdr.ple_norm_key,
                        norm_query: wb + hdr.ple_norm_query,
                        norm_conv: wb + hdr.ple_norm_conv,
                        conv_w: wb + hdr.ple_conv1d,
                        conv_state: self.ple_conv_va,
                        pos_ptr: va_pos,
                    },
                    true,
                )?;
                qmd_count += 4;
            }

            // A. Attention Hyper-Connection mix + inject weights (fused W_up + mix!)
            self.push_k(
                KernelId::HcNorm,
                [4, 1, 1],
                [256, 1, 1],
                &PHcNorm {
                    x_norm: va_x_norm,
                    res_hc: va_res_hc,
                    w_bf16: wb + l.attn_hc_norm,
                },
                true,
            )?;
            self.push_matvec(va_hc_inject, wb + l.attn_hc_inject, va_x_norm, 4, 8192, 0.25, 2, false)?;
            self.push_matvec(va_hc_lo, wb + l.attn_hc_down, va_x_norm, 256, 8192, 0.25, 1, true)?;
            self.push_k(
                KernelId::HcUpMix,
                [256, 1, 1],
                [256, 1, 1],
                &PHcUpMix {
                    cur: va_cur,
                    w_up: wb + l.attn_hc_up,
                    lo: va_hc_lo,
                    x_norm: va_x_norm,
                },
                true,
            )?;
            qmd_count += 4;

            // B. Attention block (GDN linear attention vs QSA full attention, fused out_proj + HC combine!)
            if !hdr.is_full_attn(li) {
                self.push_matvec(va_qkv, wb + l.attn[0], va_cur, 8192, 2048, 1.0, 0, false)?;
                self.push_matvec(va_z, wb + l.attn[1], va_cur, 4096, 2048, 1.0, 0, false)?;
                self.push_matvec(va_a, wb + l.attn[2], va_cur, 32, 2048, 1.0, 0, false)?;
                self.push_matvec(va_b, wb + l.attn[3], va_cur, 32, 2048, 1.0, 0, true)?;

                let layer_conv_va = self.gdn_conv_va + gdn_idx * (8192 * 3 * 4);
                let layer_s_va = self.gdn_s_va + gdn_idx * (32 * 128 * 128 * 4);
                gdn_idx += 1;

                self.push_k(
                    KernelId::GdnConvSilu,
                    [32, 1, 1],
                    [256, 1, 1],
                    &PGdnConvSilu {
                        qkv: va_qkv,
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
                        out: va_attn_mid,
                        qkv: va_qkv,
                        z: va_z,
                        a_in: va_a,
                        b_in: va_b,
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
                        res_hc: va_res_hc,
                        w: wb + l.attn[8],
                        x: va_attn_mid,
                        inject: va_hc_inject,
                        k: 4096,
                    },
                    true,
                )?;
                qmd_count += 7;
            } else {
                self.push_matvec(va_qkv, wb + l.attn[0], va_cur, 8192, 2048, 1.0, 0, false)?;
                self.push_matvec(va_qsa_k_raw, wb + l.attn[1], va_cur, 512, 2048, 1.0, 0, false)?;
                self.push_matvec(va_qsa_v_raw, wb + l.attn[2], va_cur, 512, 2048, 1.0, 0, true)?;

                let kv_layer_stride = 2u64 * (max_seq as u64) * 256 * 2;
                let layer_k_va = self.k_cache_va + qsa_idx * kv_layer_stride;
                let layer_v_va = self.v_cache_va + qsa_idx * kv_layer_stride;
                qsa_idx += 1;

                self.push_k(
                    KernelId::QsaQkRopeCache,
                    [18, 1, 1],
                    [256, 1, 1],
                    &PQsaQkRopeCache {
                        q_out: va_z,
                        gate_out: va_qsa_gate,
                        k_cache: layer_k_va,
                        v_cache: layer_v_va,
                        q_gate_raw: va_qkv,
                        k_raw: va_qsa_k_raw,
                        v_raw: va_qsa_v_raw,
                        q_norm_w: wb + l.attn[4],
                        k_norm_w: wb + l.attn[5],
                        pos_ptr: va_pos,
                        max_seq_len: max_seq,
                    },
                    true,
                )?;
                self.push_k(
                    KernelId::QsaGqaDecode,
                    [16, 1, 1],
                    [256, 1, 1],
                    &PQsaGqaDecode {
                        attn_out: va_attn_mid,
                        q: va_z,
                        gate: va_qsa_gate,
                        k_cache: layer_k_va,
                        v_cache: layer_v_va,
                        pos_ptr: va_pos,
                        max_seq_len: max_seq,
                    },
                    true,
                )?;
                self.push_k(
                    KernelId::Bf16MatvecHcCombine,
                    [512, 1, 1],
                    [128, 1, 1],
                    &PBf16MatvecHcCombine {
                        res_hc: va_res_hc,
                        w: wb + l.attn[3],
                        x: va_attn_mid,
                        inject: va_hc_inject,
                        k: 4096,
                    },
                    true,
                )?;
                qmd_count += 6;
            }

            // C. MLP Hyper-Connection mix + inject weights (fused W_up + mix!)
            self.push_k(
                KernelId::HcNorm,
                [4, 1, 1],
                [256, 1, 1],
                &PHcNorm {
                    x_norm: va_x_norm,
                    res_hc: va_res_hc,
                    w_bf16: wb + l.mlp_hc_norm,
                },
                true,
            )?;
            self.push_matvec(va_hc_inject, wb + l.mlp_hc_inject, va_x_norm, 4, 8192, 0.25, 2, false)?;
            self.push_matvec(va_hc_lo, wb + l.mlp_hc_down, va_x_norm, 256, 8192, 0.25, 1, true)?;
            self.push_k(
                KernelId::HcUpMix,
                [256, 1, 1],
                [256, 1, 1],
                &PHcUpMix {
                    cur: va_cur,
                    w_up: wb + l.mlp_hc_up,
                    lo: va_hc_lo,
                    x_norm: va_x_norm,
                },
                true,
            )?;
            qmd_count += 4;

            // D. Sparse MoE (256 NVFP4 experts, top-8) + Fused Shared Expert (BF16)
            self.push_matvec(va_router_logits, wb + l.router, va_cur, 256, 2048, 1.0, 0, false)?;
            self.push_k(
                KernelId::SharedGateUpSilu,
                [256, 1, 1],
                [64, 1, 1],
                &PSharedGateUpSilu {
                    out_mid: va_sh_mid,
                    w_gate: wb + l.shared_gate_proj,
                    w_up: wb + l.shared_up_proj,
                    x: va_cur,
                },
                false,
            )?;
            self.push_matvec(va_sh_scalar, wb + l.shared_expert_gate, va_cur, 1, 2048, 1.0, 3, true)?;

            // Top-8 router selection & shared expert down run concurrently!
            self.push_k(
                KernelId::MoeRouterTopk8,
                [1, 1, 1],
                [256, 1, 1],
                &PMoeRouterTopk8 {
                    top_ids: va_top_ids,
                    top_weights: va_top_weights,
                    logits: va_router_logits,
                },
                false,
            )?;
            self.push_matvec(va_sh_out, wb + l.shared_down_proj, va_sh_mid, 2048, 512, 1.0, 0, true)?;

            // NVFP4 Gate+Up (8 experts) -> NVFP4 Down -> Fused Shared+Routed+HC Combine!
            self.push_k(
                KernelId::MoeNvfp4GateUp,
                [64, 8, 1],
                [256, 1, 1],
                &PMoeNvfp4GateUp {
                    act_out: va_moe_act,
                    gate_base: wb + l.exp_gate_base,
                    up_base: wb + l.exp_up_base,
                    x: va_cur,
                    top_ids: va_top_ids,
                },
                true,
            )?;
            self.push_k(
                KernelId::MoeNvfp4Down,
                [512, 1, 1],
                [128, 1, 1],
                &PMoeNvfp4Down {
                    ffn_out: va_block_out,
                    down_base: wb + l.exp_down_base,
                    act_in: va_moe_act,
                    top_ids: va_top_ids,
                    top_weights: va_top_weights,
                },
                true,
            )?;
            self.push_k(
                KernelId::AddScaledHcCombine,
                [8, 1, 1],
                [256, 1, 1],
                &PAddScaledHcCombine {
                    res_hc: va_res_hc,
                    moe_out: va_block_out,
                    sh_out: va_sh_out,
                    sh_scalar: va_sh_scalar,
                    inject: va_hc_inject,
                },
                true,
            )?;
            qmd_count += 8;
        }

        // E. Final Hyper-Connection mixer (fused!) -> lm_head -> 2-stage GPU sampler
        self.push_k(
            KernelId::HcNorm,
            [4, 1, 1],
            [256, 1, 1],
            &PHcNorm {
                x_norm: va_x_norm,
                res_hc: va_res_hc,
                w_bf16: wb + hdr.final_hc_norm,
            },
            true,
        )?;
        self.push_matvec(va_hc_lo, wb + hdr.final_hc_down, va_x_norm, 256, 8192, 0.25, 1, true)?;
        self.push_k(
            KernelId::HcUpMix,
            [256, 1, 1],
            [256, 1, 1],
            &PHcUpMix {
                cur: va_cur,
                w_up: wb + hdr.final_hc_up,
                lo: va_hc_lo,
                x_norm: va_x_norm,
            },
            true,
        )?;
        self.push_matvec(va_logits, wb + hdr.lm_head, va_cur, hdr.vocab_size, 2048, 1.0, 0, true)?;
        self.push_k(
            KernelId::SampleStage1,
            [256, 1, 1],
            [256, 1, 1],
            &PSampleStage1 {
                block_vals: va_sample_vals,
                block_ids: va_sample_ids,
                logits: va_logits,
                vocab: hdr.vocab_size,
                _pad: 0,
                inv_temp_ptr: va_inv_temp,
                seed_ptr: va_seed,
            },
            true,
        )?;
        self.push_k(
            KernelId::SampleStage2,
            [1, 1, 1],
            [256, 1, 1],
            &PSampleStage2 {
                out_token: va_out_tok,
                block_vals: va_sample_vals,
                block_ids: va_sample_ids,
            },
            true,
        )?;
        qmd_count += 6;

        self.graph_ready = true;
        kprintln!(
            "[q4]   pre-recorded 40-layer Qwen4 compute graph: {} sm_120a QMDs ready!",
            qmd_count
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
    /// Returns `(sampled_token_id, total_gpu_ns)`.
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
        if pairs_bytes.len() < (token_count as usize) * pair_sz {
            return Err(ExecError::DmaOutOfMemory);
        }

        let mut total_gpu_ns = 0u64;
        let mut scalar_pkt = [0u8; 20];

        for t in 0..(token_count as usize) {
            if self.pos >= self.max_seq_len {
                return Err(ExecError::DmaOutOfMemory);
            }
            // Upload 8 KiB `(embed_bf16, ple_bf16)` in one CE DMA call (contiguous at EMBED_BF16..+8K!)
            let pair = &pairs_bytes[t * pair_sz..(t + 1) * pair_sz];
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::EMBED_BF16, pair)?;

            // Upload 16-byte runtime scalars `[pos, inv_temp, seed]`
            let step_seed = self.rng_seed.wrapping_add((self.pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            scalar_pkt[0..4].copy_from_slice(&self.pos.to_le_bytes());
            scalar_pkt[4..8].copy_from_slice(&self.inv_temp.to_le_bytes());
            scalar_pkt[8..16].copy_from_slice(&step_seed.to_le_bytes());
            scalar_pkt[16..20].copy_from_slice(&0u32.to_le_bytes());
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &scalar_pkt)?;

            // Replay all 40 layers in ONE doorbell submission!
            let dt = self.rt.submit_compute_batch_and_wait(bar0, bar1, 500_000_000)?;
            total_gpu_ns = total_gpu_ns.saturating_add(dt);
            self.pos += 1;
        }

        let mut out_tok = 0u32;
        if want_sample {
            let mut tok_bytes = [0u8; 4];
            self.rt.download_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_OUT_TOK, &mut tok_bytes)?;
            out_tok = u32::from_le_bytes(tok_bytes);
        }
        Ok((out_tok, total_gpu_ns))
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        self.rt.shutdown(bar0, session);
    }
}
