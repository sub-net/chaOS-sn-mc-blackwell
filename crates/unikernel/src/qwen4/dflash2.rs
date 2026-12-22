//! DFlash2 speculative drafting, verification, KV-ring commit, and runtime steps for [`Qwen4Engine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::ipc::{MAX_BATCH_SLOTS, PREFILL_MAX_BATCH};
use inference::qwen4::format::{DF2_NUM_LAYERS, ModelHeader};
use inference::qwen4::kernels::{
    DF2_BASE_VOCAB_N, DF2_CTX_RING_N, DF2_CTX_RING_OFFSET, DF2_DRAFT_VOCAB_N, DF2_SPEC_VOCAB_N,
    DF2_SPEC_VOCAB_START, KernelId, PBArgmaxS1, PBArgmaxS2, PBI8Gemm1WMapped, PDfCheckAccept,
    PDfConv2PostAdd, PDfConv2PreQuant, PDfInitBlock, PDfPairScores, PDfQkRopeRing, PDfRmsNormQuant,
    PDfSelectWalk, PDfSwigluQuant, PDfTop16Stage1Mapped, PDfTop16Stage2, PDfWindowGqa,
    PGdnCommitConvAll, PGdnCommitSAll, PMbDfCheckAccept, PMbDfInitBlock, PMbDfQkRopeRing,
    PMbDfSelectPath, PMbDfWindowGqa, PMbGdnCommitConvAll, PMbGdnCommitSAll, PMbPleCommitConv,
    PPleCommitConv, PQ4DfCompactCtx, PQ4LmHeadRescoreI8, PQ4LmHeadScreen1Q2, PQ4Q2QuantX,
    PQ4QsaCommitKvAll, PQ4QuantI8ToQ2, Q4_LM_HEAD_GRID, df, scratch,
};

use super::{DF_ROW_IDS_BUF, Qwen4Engine, ln_f32};

/// Precomputed DFlash2 draft-head dimensions derived once from [`ModelHeader`].
#[derive(Clone, Copy)]
pub(super) struct DfConfig {
    pub(super) h: u32,
    pub(super) inter: u32,
    pub(super) q_heads: u32,
    pub(super) kv_heads: u32,
    pub(super) q_dim: u32,
    pub(super) kv_dim: u32,
    pub(super) dyn_dim: u32,
    pub(super) taps_dim: u32,
    pub(super) rope_inv_step: f32,
    pub(super) is_causal: u32,
    pub(super) kv_buf_stride: u64,
}

impl DfConfig {
    pub(super) fn from_header(hdr: &ModelHeader) -> Self {
        let dfh = &hdr.dflash2;
        let h = if dfh.hidden_size != 0 { dfh.hidden_size } else { hdr.hidden_size };
        let inter = if dfh.intermediate_size != 0 { dfh.intermediate_size } else { 6144 };
        let q_heads = if dfh.num_q_heads != 0 { dfh.num_q_heads } else { 16 };
        let kv_heads = if dfh.num_kv_heads != 0 { dfh.num_kv_heads } else { 2 };
        let hd = if dfh.head_dim != 0 { dfh.head_dim } else { 128 };
        let q_dim = q_heads * hd;
        let kv_dim = kv_heads * hd;
        let dyn_dim = (h / 16) * 4;
        let taps_dim = h * 5;
        let rope_theta = if dfh.rope_theta > 1.0 { dfh.rope_theta } else { 10_000_000.0 };
        let rope_inv_step = ln_f32(rope_theta) / (hd as f32);
        let is_causal = if (dfh.flags & inference::qwen4::format::DF2_FLAG_NON_CAUSAL) == 0 { 1 } else { 0 };
        let kv_buf_stride = (PREFILL_MAX_BATCH as u64) * (kv_dim as u64) * 4;
        Self {
            h,
            inter,
            q_heads,
            kv_heads,
            q_dim,
            kv_dim,
            dyn_dim,
            taps_dim,
            rope_inv_step,
            is_causal,
            kv_buf_stride,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum DfDraftMode {
    Single,
    MultiBatch { k_blk: u32 },
}

impl Qwen4Engine {
    /// Initialize DFlash2 draft-vocab row-ID map (used by MultiBatch fallback) while keeping all
    /// 25 BF16-trained DFlash2 projections (`q/o/gate/up/down`) in exact row-wise INT8 (no lossy NVFP4 rounding).
    pub(super) fn init_df2_vocab_and_nvfp4(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        hdr: &ModelHeader,
        _df: DfConfig,
    ) -> Result<(), ExecError> {
        let db = self.df_va;
        let row_ids_bytes: &[u8] = unsafe {
            let ptr = (&raw mut DF_ROW_IDS_BUF).cast::<u32>();
            let buf = core::slice::from_raw_parts_mut(ptr, DF2_DRAFT_VOCAB_N);
            for i in 0..DF2_BASE_VOCAB_N {
                buf[i] = if (i as u32) < hdr.vocab_size { i as u32 } else { 0xFFFF_FFFF };
            }
            for i in 0..DF2_SPEC_VOCAB_N {
                let tid = DF2_SPEC_VOCAB_START + (i as u32);
                buf[DF2_BASE_VOCAB_N + i] = if tid < hdr.vocab_size { tid } else { 0xFFFF_FFFF };
            }
            for i in DF2_CTX_RING_OFFSET..DF2_DRAFT_VOCAB_N {
                buf[i] = 0xFFFF_FFFF;
            }
            core::slice::from_raw_parts(ptr as *const u8, DF2_DRAFT_VOCAB_N * 4)
        };
        self.df_ctx_ring_head = 0;
        self.rt.upload_vram_dma(bar0, bar1, db + df::DRAFT_ROW_IDS, row_ids_bytes)?;
        if !self.df_nvfp4_converted {
            self.df_nvfp4_converted = true;
            kprintln!(
                "[q4]   DFlash2 Exact: 25 projections kept INT8 (0 NVFP4 loss) | FP16 KV ring"
            );
        }
        Ok(())
    }

    /// Build the Basalt 2-bit Q2 LM-head proxy (`wq` + `sc`) in-place on GPU from INT8 `lm_head` (~2.5 ms).
    pub(super) fn init_lm_head_q2(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        hdr: &ModelHeader,
    ) -> Result<(), ExecError> {
        if self.lm_q2_wq_va == 0 || self.lm_q2_sc_va == 0 || self.lm_q2_built {
            return Ok(());
        }
        let num_tiles = hdr.vocab_size.div_ceil(32);
        let t0 = chaos::time::now_ns();
        self.rt.begin_compute_batch();
        let s = self.rt.begin_graph_slice();
        self.push_k(
            KernelId::Q4QuantI8ToQ2,
            [num_tiles, 1, 1],
            [256, 1, 1],
            &PQ4QuantI8ToQ2 {
                wq_out: self.lm_q2_wq_va,
                sc_out: self.lm_q2_sc_va,
                w_i8: self.weights_va + hdr.lm_head,
                vocab_size: hdr.vocab_size,
                hidden_size: hdr.hidden_size,
            },
            true,
        )?;
        let slice = self.rt.end_graph_slice(s);
        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[slice], 500_000_000)?;
        self.lm_q2_built = true;
        let dt_us = chaos::time::now_ns().saturating_sub(t0) / 1_000;
        kprintln!(
            "[q4]   Basalt Q2 LM head: {} tiles (V={}, H={}) packed in {}us",
            num_tiles,
            hdr.vocab_size,
            hdr.hidden_size,
            dt_us
        );
        Ok(())
    }

    /// Queue a dynamic context-ring token update in RAM; flushed inside the next coalesced CE batch
    /// (`step_draft` / `step_verify`) so post-verify acceptance does 0 extra CE DMA round-trips.
    pub(super) fn queue_df_ctx_token(&mut self, tok: u32) {
        let Some(hdr) = self.header else {
            return;
        };
        if !self.df_enabled || tok < (DF2_BASE_VOCAB_N as u32) || tok >= hdr.vocab_size {
            return;
        }
        if tok >= DF2_SPEC_VOCAB_START && tok < DF2_SPEC_VOCAB_START + (DF2_SPEC_VOCAB_N as u32) {
            return;
        }
        let slot = unsafe {
            let ptr = (&raw mut DF_ROW_IDS_BUF).cast::<u32>();
            let ring = core::slice::from_raw_parts_mut(ptr.add(DF2_CTX_RING_OFFSET), DF2_CTX_RING_N);
            if ring.contains(&tok) {
                return;
            }
            let s = self.df_ctx_ring_head;
            ring[s] = tok;
            self.df_ctx_ring_head = (s + 1) & (DF2_CTX_RING_N - 1);
            s
        };
        let va = self.df_va + df::DRAFT_ROW_IDS + ((DF2_CTX_RING_OFFSET + slot) * 4) as u64;
        if self.df_ctx_pending_len < self.df_ctx_pending.len() {
            self.df_ctx_pending[self.df_ctx_pending_len] = (va, tok.to_le_bytes());
            self.df_ctx_pending_len += 1;
        }
    }

    /// Record `verify_head` (batched final HC + `lm_head || fc` + `BArgmaxS1 || DfRmsNormQuant` + `BArgmaxS2`, PDL ON).
    pub(super) fn record_verify_head(&mut self, hdr: &ModelHeader, df: DfConfig) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let h = hdr.hidden_size;
        let dfh = &hdr.dflash2;

        // Zero added critical-path stages: `fc` runs in `lm_head`'s ~400us shadow, `DfRmsNormQuant` runs in
        // `BArgmaxS1`'s shadow, and the 10 k/v GEMMs run inside `GdnCommitSAll`'s ~125us shadow in `verify_commit`.
        let vh_start = self.begin_pdl_slice();
        self.record_b_hc_block(
            hdr,
            wb + hdr.final_hc_norm,
            wb + hdr.final_hc_down,
            wb + hdr.final_hc_up,
            None,
            0,
        )?;
        if self.lm_q2_built {
            self.push_b_quant_i8_bp(sb + scratch::B_CUR_I8, sb + scratch::B_CUR_SC, sb + scratch::B_CUR, h, bp, 16, false)?;
            self.push_b_quant_i8_bp(db + df::TAPS_I8, db + df::TAPS_SC, db + df::TAPS, df.taps_dim, bp, 16, false)?;
            self.push_k(
                KernelId::Q4Q2QuantX,
                [16, 1, 1],
                [256, 1, 1],
                &PQ4Q2QuantX {
                    q2_xi: db + df::Q2_XI,
                    q2_xd: db + df::Q2_XD,
                    q2_xs: db + df::Q2_XS,
                    q2_bad: db + df::Q2_BAD,
                    x_f32: sb + scratch::B_CUR,
                    batch_ptr: bp,
                    fixed_cnt: 0,
                    hidden_size: h,
                },
                true,
            )?;
            // Launch Basalt Q2 screen alongside DFlash2 `fc` (~55us `fc` hidden inside ~108us Q2 screen!).
            self.push_k(
                KernelId::Q4LmHeadScreen1Q2,
                [Q4_LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PQ4LmHeadScreen1Q2 {
                    cand_vals: db + df::Q2_CAND_VALS,
                    cand_ids: db + df::Q2_CAND_IDS,
                    q2_xi: db + df::Q2_XI,
                    q2_xd: db + df::Q2_XD,
                    q2_xs: db + df::Q2_XS,
                    wq: self.lm_q2_wq_va,
                    sc: self.lm_q2_sc_va,
                    batch_ptr: bp,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    fixed_cnt: 0,
                    mode: 0,
                    vocab_size: hdr.vocab_size,
                    hidden_size: h,
                    num_tiles: hdr.vocab_size.div_ceil(32),
                    grid_x: Q4_LM_HEAD_GRID,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                },
                false,
            )?;
            self.push_b_i8_gemm_bp(db + df::CTX_F32, wb + dfh.fc, db + df::TAPS_I8, db + df::TAPS_SC, df.h, df.taps_dim, 1.0, 0, bp, true)?;
            // Launch exact INT8 top-64 rescore alongside `DfRmsNormQuant`.
            self.push_k(
                KernelId::Q4LmHeadRescoreI8,
                [16, 1, 1],
                [512, 1, 1],
                &PQ4LmHeadRescoreI8 {
                    out_a: db + df::OUT_ARGMAX,
                    out_b: 0,
                    out_argmax: db + df::OUT_ARGMAX,
                    cand_vals: db + df::Q2_CAND_VALS,
                    cand_ids: db + df::Q2_CAND_IDS,
                    x_i8: sb + scratch::B_CUR_I8,
                    x_sc: sb + scratch::B_CUR_SC,
                    w_i8: wb + hdr.lm_head,
                    q2_bad: db + df::Q2_BAD,
                    batch_ptr: bp,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                    flags_grid: Q4_LM_HEAD_GRID << 20, // fixed_cnt=0, mode=0
                    vocab_size: hdr.vocab_size,
                    hidden_size: h,
                    _pad: 0,
                },
                false,
            )?;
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
                    hidden_size: df.h,
                    batch_ptr: bp,
                },
                true,
            )?;
        } else {
            self.push_b_quant_i8_bp(sb + scratch::B_CUR_I8, sb + scratch::B_CUR_SC, sb + scratch::B_CUR, h, bp, 16, false)?;
            self.push_b_quant_i8_bp(db + df::TAPS_I8, db + df::TAPS_SC, db + df::TAPS, df.taps_dim, bp, 16, true)?;
            // Launch lm_head alongside DFlash2 `fc` (hides ~60us `fc` completely inside `lm_head`!).
            self.push_tc_i8(
                db + df::LOGITS_B8,
                0,
                0,
                wb + hdr.lm_head,
                sb + scratch::B_CUR_I8,
                sb + scratch::B_CUR_SC,
                hdr.vocab_size,
                h,
                h,
                0,
                0,
                1.0,
                PREFILL_MAX_BATCH as u32,
                false,
            )?;
            self.push_b_i8_gemm_bp(db + df::CTX_F32, wb + dfh.fc, db + df::TAPS_I8, db + df::TAPS_SC, df.h, df.taps_dim, 1.0, 0, bp, true)?;
            // Launch BArgmaxS1 alongside DFlash2 `DfRmsNormQuant`.
            self.push_k(
                KernelId::BArgmaxS1,
                [64, 16, 1],
                [256, 1, 1],
                &PBArgmaxS1 {
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    logits: db + df::LOGITS_B8,
                    batch_ptr: bp,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                },
                false,
            )?;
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
                    hidden_size: df.h,
                    batch_ptr: bp,
                },
                true,
            )?;
            self.push_k(
                KernelId::BArgmaxS2,
                [16, 1, 1],
                [64, 1, 1],
                &PBArgmaxS2 {
                    out_argmax: db + df::OUT_ARGMAX,
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    batch_ptr: bp,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    desc_ptr: 0,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                },
                true,
            )?;
        }
        self.end_pdl_slice(vh_start)
    }

    fn record_df_taps_to_ctx(
        &mut self,
        hdr: &ModelHeader,
        df: DfConfig,
        batch_ptr: u64,
        max_b: u32,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let db = self.df_va;
        let dfh = &hdr.dflash2;
        self.push_b_quant_i8_bp(db + df::TAPS_I8, db + df::TAPS_SC, db + df::TAPS, df.taps_dim, batch_ptr, max_b, true)?;
        self.push_b_i8_gemm_bp(db + df::CTX_F32, wb + dfh.fc, db + df::TAPS_I8, db + df::TAPS_SC, df.h, df.taps_dim, 1.0, 0, batch_ptr, true)?;
        self.push_k(
            KernelId::DfRmsNormQuant,
            [max_b, 1, 1],
            [256, 1, 1],
            &PDfRmsNormQuant {
                y_f32: 0,
                y_i8: db + df::CTX_I8,
                y_sc: db + df::CTX_SC,
                src: db + df::CTX_F32,
                w_bf16: wb + dfh.hidden_norm,
                row_offset: 0,
                hidden_size: df.h,
                batch_ptr,
            },
            true,
        )
    }

    fn record_df_kv_commit_parallel(
        &mut self,
        hdr: &ModelHeader,
        df: DfConfig,
        batch_ptr: u64,
        max_b: u32,
        mb_desc: Option<u64>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let dfh = &hdr.dflash2;
        let kv_scratch = sb + scratch::QSA_SPLIT_PARTIAL;

        for dl in 0..DF2_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let k_buf = kv_scratch + (dl as u64 * 2) * df.kv_buf_stride;
            let v_buf = kv_scratch + (dl as u64 * 2 + 1) * df.kv_buf_stride;
            self.push_b_i8_gemm_bp(k_buf, wb + dlo.k_proj, db + df::CTX_I8, db + df::CTX_SC, df.kv_dim, df.h, 1.0, 0, batch_ptr, false)?;
            self.push_b_i8_gemm_bp(v_buf, wb + dlo.v_proj, db + df::CTX_I8, db + df::CTX_SC, df.kv_dim, df.h, 1.0, 0, batch_ptr, dl + 1 == DF2_NUM_LAYERS)?;
        }
        for dl in 0..DF2_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let k_buf = kv_scratch + (dl as u64 * 2) * df.kv_buf_stride;
            let v_buf = kv_scratch + (dl as u64 * 2 + 1) * df.kv_buf_stride;
            let wait = dl + 1 == DF2_NUM_LAYERS;
            if let Some(desc) = mb_desc {
                let layer_off = (dl as u64) * self.df_ring_layer_stride;
                self.push_k(
                    KernelId::MbDfQkRopeRing,
                    [df.kv_heads, max_b, 1],
                    [128, 1, 1],
                    &PMbDfQkRopeRing {
                        q_out: 0,
                        q_in: 0,
                        k_in: k_buf,
                        v_in: v_buf,
                        q_norm_w: wb + dlo.q_norm,
                        k_norm_w: wb + dlo.k_norm,
                        desc,
                        ring_layer_off: layer_off,
                        has_q: 0,
                        commit_only: 1,
                        df_q_heads: df.q_heads,
                        df_kv_heads: df.kv_heads,
                        rope_inv_step: df.rope_inv_step,
                    },
                    wait,
                )?;
            } else {
                let kr = self.df_k_ring_va + (dl as u64) * self.df_ring_layer_stride;
                let vr = self.df_v_ring_va + (dl as u64) * self.df_ring_layer_stride;
                self.push_k(
                    KernelId::DfQkRopeRing,
                    [df.kv_heads, max_b, 1],
                    [128, 1, 1],
                    &PDfQkRopeRing {
                        q_out: 0,
                        k_ring: kr,
                        v_ring: vr,
                        q_in: 0,
                        k_in: k_buf,
                        v_in: v_buf,
                        q_norm_w: wb + dlo.q_norm,
                        k_norm_w: wb + dlo.k_norm,
                        pos_ptr: sb + scratch::SCALAR_POS,
                        batch_ptr,
                        has_q: 0,
                        df_q_heads: df.q_heads,
                        df_kv_heads: df.kv_heads,
                        rope_inv_step: df.rope_inv_step,
                        desc: 0,
                        df_layer_idx: 0,
                        df_ring_layer_stride: 0,
                    },
                    wait,
                )?;
            }
        }
        Ok(())
    }

    /// Record `verify_commit` / `verify_commit_t1` (on-GPU acceptance check + parallel GDN/PLE + 10 DF2 k/v + 5 DfQkRopeRing, PDL OFF).
    pub(super) fn record_verify_commit(
        &mut self,
        hdr: &ModelHeader,
        df: DfConfig,
        is_t1: bool,
    ) -> Result<GraphSlice, ExecError> {
        let sb = self.scratch_va;
        let db = self.df_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let acc_p = sb + scratch::SCALAR_ACCEPT_LEN;
        let df_bp = sb + scratch::SCALAR_DF_BATCH;
        let h = hdr.hidden_size;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let n_gdn_y = if is_t1 { self.n_gdn_t1 } else { self.n_gdn_active };
        let n_qsa_y = if is_t1 && self.has_dual_t1 { self.n_qsa_t1 } else { self.n_qsa_total };
        let gdn_param_ptrs = db + if is_t1 { df::GDN_PARAM_PTRS_T1 } else { df::GDN_PARAM_PTRS };

        let vc_start = self.rt.begin_chained_graph_slice();
        self.push_k(
            KernelId::DfCheckAccept,
            [1, 1, 1],
            [32, 1, 1],
            &PDfCheckAccept {
                accept_len_out: acc_p,
                df_batch_out: df_bp,
                out_argmax: db + df::OUT_ARGMAX,
                draft_ids: db + df::DRAFT_IDS,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::Q4DfCompactCtx,
            [1, 1, 1],
            [256, 1, 1],
            &PQ4DfCompactCtx {
                ctx_i8: db + df::CTX_I8,
                ctx_sc: db + df::CTX_SC,
                accept_len_ptr: acc_p,
                df_h: df.h,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            KernelId::Q4QsaCommitKvAll,
            [hdr.num_kv_heads, n_qsa_y, 1],
            [256, 1, 1],
            &PQ4QsaCommitKvAll {
                kv_pool: self.kv_pool_va,
                block_table_base: self.active_slots[0].block_table_va,
                pos_ptr: sb + scratch::SCALAR_POS,
                accept_len_ptr: acc_p,
                max_blocks: self.kv_max_blocks,
                kv_heads: hdr.num_kv_heads,
            },
            false,
        )?;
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
            false,
        )?;
        self.push_k(
            KernelId::GdnCommitSAll,
            [gdn_v_heads, n_gdn_y, 1],
            [512, 1, 1],
            &PGdnCommitSAll {
                gdn_s_base: self.gdn_s_va,
                save_qkv_base: db + df::GDN_SAVE_QKV,
                save_ab_base: db + df::GDN_SAVE_AB,
                gdn_param_ptrs,
                accept_len_ptr: acc_p,
                gdn_qkv,
                gdn_k_heads,
                gdn_v_heads,
            },
            false,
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
            false,
        )?;
        self.record_df_kv_commit_parallel(hdr, df, df_bp, 16, None)?;
        self.rt.end_chained_graph_slice(vc_start)
    }

    /// Record `mb_verify_commit` / `mb_verify_commit_t1` (on-GPU per-lane check_accept + parallel GDN/PLE, PDL OFF).
    pub(super) fn record_mb_verify_commit(
        &mut self,
        hdr: &ModelHeader,
        is_t1: bool,
    ) -> Result<GraphSlice, ExecError> {
        let sb = self.scratch_va;
        let db = self.df_va;
        let desc = sb + scratch::MB_DESC;
        let h = hdr.hidden_size;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let n_gdn_y = if is_t1 { self.n_gdn_t1 } else { self.n_gdn_active };
        let gdn_param_ptrs = db + if is_t1 { df::GDN_PARAM_PTRS_T1 } else { df::GDN_PARAM_PTRS };

        let mvc_start = self.rt.begin_chained_graph_slice();
        self.push_k(
            KernelId::MbDfCheckAccept,
            [1, 1, 1],
            [32, 1, 1],
            &PMbDfCheckAccept {
                desc,
                out_argmax: db + df::OUT_ARGMAX,
                draft_ids: db + df::DRAFT_IDS,
            },
            true,
        )?;
        self.push_k(
            KernelId::MbGdnCommitConvAll,
            [gdn_qkv.div_ceil(256), n_gdn_y, MAX_BATCH_SLOTS as u32],
            [256, 1, 1],
            &PMbGdnCommitConvAll {
                save_conv_in_base: db + df::GDN_SAVE_CONV_IN,
                desc,
                gdn_qkv,
            },
            false,
        )?;
        self.push_k(
            KernelId::MbGdnCommitSAll,
            [gdn_v_heads, n_gdn_y, MAX_BATCH_SLOTS as u32],
            [512, 1, 1],
            &PMbGdnCommitSAll {
                save_qkv_base: db + df::GDN_SAVE_QKV,
                save_ab_base: db + df::GDN_SAVE_AB,
                gdn_param_ptrs,
                desc,
                gdn_qkv,
                gdn_k_heads,
                gdn_v_heads,
            },
            false,
        )?;
        self.push_k(
            KernelId::MbPleCommitConv,
            [4, MAX_BATCH_SLOTS as u32, 1],
            [256, 1, 1],
            &PMbPleCommitConv {
                conv_backup: db + df::PLE_BACKUP,
                ple_gvn_save: db + df::PLE_GVN_SAVE,
                desc,
                hidden_size: h,
            },
            true,
        )?;
        self.rt.end_chained_graph_slice(mvc_start)
    }

    /// Record `df_commit` (`mb_desc = None`) or `mb_df_commit` (`mb_desc = Some(desc)`), PDL ON.
    pub(super) fn record_df_commit(
        &mut self,
        hdr: &ModelHeader,
        df: DfConfig,
        mb_desc: Option<u64>,
    ) -> Result<GraphSlice, ExecError> {
        let sb = self.scratch_va;
        let batch_ptr = if mb_desc.is_some() {
            sb + scratch::SCALAR_BATCH
        } else {
            sb + scratch::SCALAR_DF_BATCH
        };
        let max_b = PREFILL_MAX_BATCH as u32;
        let start = self.begin_pdl_slice();
        self.record_df_taps_to_ctx(hdr, df, batch_ptr, max_b)?;
        self.record_df_kv_commit_parallel(hdr, df, batch_ptr, max_b, mb_desc)?;
        self.end_pdl_slice(start)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_df_conv2_pre(
        &mut self,
        df: DfConfig,
        conv_proj_w: u64,
        conv_base_w: u64,
        batch_ptr: u64,
        max_b: u32,
        block_size: u32,
    ) -> Result<(), ExecError> {
        let db = self.df_va;
        self.push_b_i8_gemm_bp(db + df::DYN, conv_proj_w, db + df::XN_I8, db + df::XN_SC, df.dyn_dim, df.h, 1.0, 0, batch_ptr, true)?;
        self.push_k(
            KernelId::DfConv2PreQuant,
            [max_b, 1, 1],
            [256, 1, 1],
            &PDfConv2PreQuant {
                y_i8: db + df::CONV_I8,
                y_sc: db + df::CONV_SC,
                z: db + df::XN,
                dyn_in: db + df::DYN,
                base_k: conv_base_w,
                hidden_size: df.h,
                block_size,
                batch_ptr,
            },
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_df_conv2_post_norm(
        &mut self,
        df: DfConfig,
        conv_base_w: u64,
        next_norm_w: u64,
        norm_row_offset: u32,
        batch_ptr: u64,
        max_b: u32,
        block_size: u32,
    ) -> Result<(), ExecError> {
        let db = self.df_va;
        self.push_k(
            KernelId::DfConv2PostAdd,
            [max_b, 1, 1],
            [256, 1, 1],
            &PDfConv2PostAdd {
                x: db + df::X,
                z: db + df::TMP,
                dyn_in: db + df::DYN,
                base_k: conv_base_w,
                hidden_size: df.h,
                block_size,
                batch_ptr,
                y_f32: db + df::XN,
                y_i8: db + df::XN_I8,
                y_sc: db + df::XN_SC,
                norm_w: next_norm_w,
                norm_row_offset,
                _pad: 0,
            },
            true,
        )
    }

    /// Unified 5-layer sliding-window DFlash2 block drafter for `df_draft` (`Single`) and
    /// `mb_df_draft_b4` / `mb_df_draft_b8` (`MultiBatch { k_blk }`), PDL ON.
    pub(super) fn record_df_draft(
        &mut self,
        hdr: &ModelHeader,
        df: DfConfig,
        mode: DfDraftMode,
    ) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let dfh = &hdr.dflash2;
        let desc = sb + scratch::MB_DESC;

        let (bp, max_b, block_size, is_mb) = match mode {
            DfDraftMode::Single => (sb + scratch::SCALAR_DF_BATCH_8, 8u32, 8u32, false),
            DfDraftMode::MultiBatch { k_blk } => (sb + scratch::SCALAR_BATCH, PREFILL_MAX_BATCH as u32, k_blk, true),
        };

        let start = self.begin_pdl_slice();
        if is_mb {
            self.push_k(
                KernelId::MbDfInitBlock,
                [max_b, 1, 1],
                [256, 1, 1],
                &PMbDfInitBlock {
                    x_out: db + df::X,
                    anchors_bf16: db + df::ANCHOR_BF16,
                    mask_bf16: db + df::MASK_BF16,
                    desc,
                    hidden_size: df.h,
                },
                true,
            )?;
        } else {
            self.push_k(
                KernelId::DfInitBlock,
                [8, 1, 1],
                [256, 1, 1],
                &PDfInitBlock {
                    x_out: db + df::X,
                    anchor_bf16: db + df::ANCHOR_BF16,
                    mask_bf16: db + df::MASK_BF16,
                    hidden_size: df.h,
                },
                true,
            )?;
        }

        let (tail_bp, tail_max_b, tail_row_off) = if is_mb {
            (bp, max_b, 0u32)
        } else {
            (sb + scratch::SCALAR_DF_BATCH_7, 7u32, 1u32)
        };
        // Initial layer-0 RMSNorm+Quant; every subsequent norm (all 10) fuses into the preceding DfConv2PostAdd.
        self.push_k(
            KernelId::DfRmsNormQuant,
            [max_b, 1, 1],
            [256, 1, 1],
            &PDfRmsNormQuant {
                y_f32: db + df::XN,
                y_i8: db + df::XN_I8,
                y_sc: db + df::XN_SC,
                src: db + df::X,
                w_bf16: wb + dfh.layers[0].input_layernorm,
                row_offset: 0,
                hidden_size: df.h,
                batch_ptr: bp,
            },
            true,
        )?;

        let df_q_per_kv = df.q_heads / df.kv_heads;
        for dl in 0..DF2_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let layer_off = (dl as u64) * self.df_ring_layer_stride;

            // Attention sublayer wrapped in 2-tap group-16 dynamic conv
            self.record_df_conv2_pre(
                df,
                wb + dlo.attn_conv_proj,
                wb + dlo.attn_conv_base,
                bp,
                max_b,
                block_size,
            )?;
            if is_mb {
                self.push_tc_i8(db + df::Q_RAW, 0, 0, wb + dlo.q_proj, db + df::CONV_I8, db + df::CONV_SC, df.q_dim, df.h, df.h, 0, 0, 1.0, max_b, false)?;
            } else {
                self.push_b_i8_gemm_bp(db + df::Q_RAW, wb + dlo.q_proj, db + df::CONV_I8, db + df::CONV_SC, df.q_dim, df.h, 1.0, 0, bp, false)?;
            }
            self.push_b_i8_gemm_bp(db + df::K_RAW, wb + dlo.k_proj, db + df::CONV_I8, db + df::CONV_SC, df.kv_dim, df.h, 1.0, 0, bp, false)?;
            self.push_b_i8_gemm_bp(db + df::V_RAW, wb + dlo.v_proj, db + df::CONV_I8, db + df::CONV_SC, df.kv_dim, df.h, 1.0, 0, bp, true)?;

            if is_mb {
                self.push_k(
                    KernelId::MbDfQkRopeRing,
                    [df.q_heads + df.kv_heads, max_b, 1],
                    [128, 1, 1],
                    &PMbDfQkRopeRing {
                        q_out: db + df::Q_ROT,
                        q_in: db + df::Q_RAW,
                        k_in: db + df::K_RAW,
                        v_in: db + df::V_RAW,
                        q_norm_w: wb + dlo.q_norm,
                        k_norm_w: wb + dlo.k_norm,
                        desc,
                        ring_layer_off: layer_off,
                        has_q: 1,
                        commit_only: 0,
                        df_q_heads: df.q_heads,
                        df_kv_heads: df.kv_heads,
                        rope_inv_step: df.rope_inv_step,
                    },
                    true,
                )?;
                let mb_df_q_tiles = (max_b * df_q_per_kv).div_ceil(64) + (MAX_BATCH_SLOTS as u32);
                let mb_df_gqa_p = PMbDfWindowGqa {
                    attn_out: db + df::ATTN_OUT,
                    partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                    q: db + df::Q_ROT,
                    desc,
                    ring_layer_off: layer_off,
                    df_q_heads: df.q_heads,
                    df_kv_heads: df.kv_heads,
                    is_causal: df.is_causal,
                };
                self.push_k(KernelId::MbDfWindowGqa, [df.kv_heads, mb_df_q_tiles, 36], [128, 1, 1], &mb_df_gqa_p, true)?;
                self.push_k(KernelId::MbDfWindowGqa, [df.q_heads, max_b, 1], [128, 1, 1], &mb_df_gqa_p, true)?;
            } else {
                let kr = self.df_k_ring_va + layer_off;
                let vr = self.df_v_ring_va + layer_off;
                self.push_k(
                    KernelId::DfQkRopeRing,
                    [df.q_heads + df.kv_heads, 8, 1],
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
                        batch_ptr: bp,
                        has_q: 1,
                        df_q_heads: df.q_heads,
                        df_kv_heads: df.kv_heads,
                        rope_inv_step: df.rope_inv_step,
                        desc: 0,
                        df_layer_idx: 0,
                        df_ring_layer_stride: 0,
                    },
                    true,
                )?;
                let df_gqa_p = PDfWindowGqa {
                    attn_out: db + df::ATTN_OUT,
                    partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                    q: db + df::Q_ROT,
                    k_ring: kr,
                    v_ring: vr,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    df_q_heads: df.q_heads,
                    df_kv_heads: df.kv_heads,
                    is_causal: df.is_causal,
                    block_size: 8,
                };
                // Stage 1: Split-K GQA HMMA.16816.F16 over 2048-tok FP8 E4M3 ring (grid.z = 36)
                self.push_k(
                    KernelId::DfWindowGqa,
                    [df.kv_heads, (8 * df_q_per_kv).div_ceil(64), 36],
                    [128, 1, 1],
                    &df_gqa_p,
                    true,
                )?;
                // Stage 2: Parallel [df_q_heads, 8, 1] Split-K reduction -> ATTN_OUT + PDL BQuantI8
                self.push_k(KernelId::DfWindowGqa, [df.q_heads, 8, 1], [128, 1, 1], &df_gqa_p, true)?;
            }

            self.push_b_quant_i8_bp(db + df::CONV_I8, db + df::CONV_SC, db + df::ATTN_OUT, df.q_dim, bp, max_b, true)?;
            if is_mb {
                self.push_tc_i8(db + df::TMP, 0, 0, wb + dlo.o_proj, db + df::CONV_I8, db + df::CONV_SC, df.h, df.q_dim, df.q_dim, 0, 0, 1.0, max_b, true)?;
            } else {
                self.push_b_i8_gemm_bp(db + df::TMP, wb + dlo.o_proj, db + df::CONV_I8, db + df::CONV_SC, df.h, df.q_dim, 1.0, 0, bp, true)?;
            }
            self.record_df_conv2_post_norm(
                df,
                wb + dlo.attn_conv_base,
                wb + dlo.post_attention_layernorm,
                0,
                bp,
                max_b,
                block_size,
            )?;

            // MLP sublayer wrapped in 2-tap group-16 dynamic conv (exact INT8 gate||up -> DfSwigluQuant -> down)
            self.record_df_conv2_pre(
                df,
                wb + dlo.mlp_conv_proj,
                wb + dlo.mlp_conv_base,
                bp,
                max_b,
                block_size,
            )?;
            if is_mb {
                self.push_tc_i8(db + df::GATE, 0, 0, wb + dlo.gate_proj, db + df::CONV_I8, db + df::CONV_SC, df.inter, df.h, df.h, 0, 0, 1.0, max_b, false)?;
                self.push_tc_i8(db + df::LOGITS_B8, 0, 0, wb + dlo.up_proj, db + df::CONV_I8, db + df::CONV_SC, df.inter, df.h, df.h, 0, 0, 1.0, max_b, true)?;
                self.push_k(
                    KernelId::DfSwigluQuant,
                    [max_b, 1, 1],
                    [256, 1, 1],
                    &PDfSwigluQuant {
                        h_i8: db + df::H_I8,
                        h_sc: db + df::H_SC,
                        gate: db + df::GATE,
                        up: db + df::LOGITS_B8,
                        df_inter: df.inter,
                        _pad: 0,
                        batch_ptr: bp,
                    },
                    true,
                )?;
                self.push_tc_i8(db + df::TMP, 0, 0, wb + dlo.down_proj, db + df::H_I8, db + df::H_SC, df.h, df.inter, df.inter, 0, 0, 1.0, max_b, true)?;
            } else {
                self.push_b_i8_gemm_bp(db + df::GATE, wb + dlo.gate_proj, db + df::CONV_I8, db + df::CONV_SC, df.inter, df.h, 1.0, 0, bp, false)?;
                self.push_b_i8_gemm_bp(db + df::LOGITS_B8, wb + dlo.up_proj, db + df::CONV_I8, db + df::CONV_SC, df.inter, df.h, 1.0, 0, bp, true)?;
                self.push_k(
                    KernelId::DfSwigluQuant,
                    [max_b, 1, 1],
                    [256, 1, 1],
                    &PDfSwigluQuant {
                        h_i8: db + df::H_I8,
                        h_sc: db + df::H_SC,
                        gate: db + df::GATE,
                        up: db + df::LOGITS_B8,
                        df_inter: df.inter,
                        _pad: 0,
                        batch_ptr: bp,
                    },
                    true,
                )?;
                self.push_b_i8_gemm_bp(db + df::TMP, wb + dlo.down_proj, db + df::H_I8, db + df::H_SC, df.h, df.inter, 1.0, 0, bp, true)?;
            }
            let (next_norm_w, next_row_off) = if dl + 1 < DF2_NUM_LAYERS {
                (wb + dfh.layers[dl + 1].input_layernorm, 0u32)
            } else {
                (wb + dfh.norm, tail_row_off)
            };
            self.record_df_conv2_post_norm(
                df,
                wb + dlo.mlp_conv_base,
                next_norm_w,
                next_row_off,
                bp,
                max_b,
                block_size,
            )?;
        }

        // Tail: full 248,320-vocab Basalt Q2 screen + exact INT8 top-128 rescore (Single)
        // or mapped 42,048-row draft lm_head (MultiBatch / fallback) -> Top-16 -> path selection
        if !is_mb && self.lm_q2_built {
            self.push_b_gemm_bp(db + df::SEL_G, wb + dfh.sel_hidden_proj, db + df::XN, 256, df.h, 1.0, 0, tail_bp, false)?;
            self.push_k(
                KernelId::Q4Q2QuantX,
                [7, 1, 1],
                [256, 1, 1],
                &PQ4Q2QuantX {
                    q2_xi: db + df::Q2_XI,
                    q2_xd: db + df::Q2_XD,
                    q2_xs: db + df::Q2_XS,
                    q2_bad: db + df::Q2_BAD,
                    x_f32: db + df::XN,
                    batch_ptr: tail_bp,
                    fixed_cnt: 7,
                    hidden_size: df.h,
                },
                true,
            )?;
            self.push_k(
                KernelId::Q4LmHeadScreen1Q2,
                [Q4_LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PQ4LmHeadScreen1Q2 {
                    cand_vals: db + df::Q2_CAND_VALS,
                    cand_ids: db + df::Q2_CAND_IDS,
                    q2_xi: db + df::Q2_XI,
                    q2_xd: db + df::Q2_XD,
                    q2_xs: db + df::Q2_XS,
                    wq: self.lm_q2_wq_va,
                    sc: self.lm_q2_sc_va,
                    batch_ptr: tail_bp,
                    inv_temp_ptr: 0,
                    seed_ptr: 0,
                    pos_ptr: 0,
                    fixed_cnt: 7,
                    mode: 2,
                    vocab_size: hdr.vocab_size,
                    hidden_size: df.h,
                    num_tiles: hdr.vocab_size.div_ceil(32),
                    grid_x: Q4_LM_HEAD_GRID,
                    samp_cfg_ptr: 0,
                },
                true,
            )?;
            self.push_k(
                KernelId::Q4LmHeadRescoreI8,
                [7, 1, 1],
                [512, 1, 1],
                &PQ4LmHeadRescoreI8 {
                    out_a: db + df::CAND_VALS,
                    out_b: db + df::CAND_IDS,
                    out_argmax: db + df::OUT_ARGMAX,
                    cand_vals: db + df::Q2_CAND_VALS,
                    cand_ids: db + df::Q2_CAND_IDS,
                    x_i8: db + df::XN_I8,
                    x_sc: db + df::XN_SC,
                    w_i8: wb + hdr.lm_head,
                    q2_bad: db + df::Q2_BAD,
                    batch_ptr: tail_bp,
                    inv_temp_ptr: 0,
                    seed_ptr: 0,
                    pos_ptr: 0,
                    samp_cfg_ptr: 0,
                    flags_grid: 7u32 | (2u32 << 16) | (Q4_LM_HEAD_GRID << 20),
                    vocab_size: hdr.vocab_size,
                    hidden_size: df.h,
                    _pad: 0,
                },
                true,
            )?;
        } else {
            self.push_b_gemm_bp(db + df::SEL_G, wb + dfh.sel_hidden_proj, db + df::XN, 256, df.h, 1.0, 0, tail_bp, false)?;
            let mapped_id = if is_mb {
                KernelId::TcI8GemmMapped
            } else {
                KernelId::BI8Gemm1WMapped
            };
            self.push_k(
                mapped_id,
                [(DF2_DRAFT_VOCAB_N as u32).div_ceil(64), 1, 1],
                [128, 1, 1],
                &PBI8Gemm1WMapped {
                    out: db + df::LOGITS_B8,
                    w: wb + hdr.lm_head,
                    row_ids: db + df::DRAFT_ROW_IDS,
                    x_i8: db + df::XN_I8,
                    x_sc: db + df::XN_SC,
                    m_mapped: DF2_DRAFT_VOCAB_N as u32,
                    m_full: hdr.vocab_size,
                    k: df.h,
                    scale: 1.0,
                    batch_ptr: tail_bp,
                },
                true,
            )?;
            self.push_k(
                KernelId::DfTop16Stage1Mapped,
                [64, tail_max_b, 1],
                [256, 1, 1],
                &PDfTop16Stage1Mapped {
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    logits: db + df::LOGITS_B8,
                    row_ids: db + df::DRAFT_ROW_IDS,
                    batch_ptr: tail_bp,
                },
                true,
            )?;
            self.push_k(
                KernelId::DfTop16Stage2,
                [tail_max_b, 1, 1],
                [256, 1, 1],
                &PDfTop16Stage2 {
                    cand_vals: db + df::CAND_VALS,
                    cand_ids: db + df::CAND_IDS,
                    out_argmax: db + df::OUT_ARGMAX,
                    part_vals: db + df::PART_VALS,
                    part_ids: db + df::PART_IDS,
                    batch_ptr: tail_bp,
                },
                true,
            )?;
        }
        if is_mb {
            self.push_k(
                KernelId::MbDfSelectPath,
                [MAX_BATCH_SLOTS as u32, 1, 1],
                [512, 1, 1],
                &PMbDfSelectPath {
                    draft_ids: db + df::DRAFT_IDS,
                    desc,
                    cand_vals: db + df::CAND_VALS,
                    cand_ids: db + df::CAND_IDS,
                    sel_g: db + df::SEL_G,
                    pred_cb: wb + dfh.sel_pred_codebook,
                    succ_cb: wb + dfh.sel_succ_codebook,
                },
                true,
            )?;
        } else {
            self.push_k(
                KernelId::DfPairScores,
                [16, 7, 1],
                [512, 1, 1],
                &PDfPairScores {
                    pair_dots: db + df::PAIR_DOTS,
                    anchor_id_ptr: sb + scratch::SCALAR_DF_ANCHOR_ID,
                    cand_ids: db + df::CAND_IDS,
                    sel_g: db + df::SEL_G,
                    pred_cb: wb + dfh.sel_pred_codebook,
                    succ_cb: wb + dfh.sel_succ_codebook,
                },
                true,
            )?;
            self.push_k(
                KernelId::DfSelectWalk,
                [1, 1, 1],
                [32, 1, 1],
                &PDfSelectWalk {
                    draft_ids: db + df::DRAFT_IDS,
                    cand_vals: db + df::CAND_VALS,
                    cand_ids: db + df::CAND_IDS,
                    pair_dots: db + df::PAIR_DOTS,
                    anchor_id_ptr: sb + scratch::SCALAR_DF_ANCHOR_ID,
                    tree_desc: sb + scratch::TREE_DESC,
                },
                true,
            )?;
        }
        self.end_pdl_slice(start)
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

    /// Draft 7 candidate tokens from `anchor_id` (`anchor_bf16`, `hidden_size * 2` B) at `self.pos`,
    /// returning `(draft_ids[0..7], conf_u8[0..7], gpu_ns)`.
    pub fn step_draft(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_id: u32,
        anchor_bf16: &[u8],
    ) -> Result<([u32; 7], [u8; 7], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let emb_bytes = hdr.embed_bytes();
        if !self.graph_ready || !self.df_enabled || anchor_bf16.len() < emb_bytes {
            return Err(ExecError::MissingStaticInfo);
        }
        self.queue_df_ctx_token(anchor_id);
        let pkt = Self::make_scalar_pkt(self.pos, self.inv_temp, self.rng_seed, 8, 0, 0, 8, anchor_id);
        let mut ops: [(u64, &[u8]); 34] = [(0, &[]); 34];
        let mut n_ops = 0usize;
        for i in 0..self.df_ctx_pending_len {
            ops[n_ops] = (self.df_ctx_pending[i].0, &self.df_ctx_pending[i].1);
            n_ops += 1;
        }
        ops[n_ops] = (self.df_va + df::ANCHOR_BF16, &anchor_bf16[..emb_bytes]);
        n_ops += 1;
        ops[n_ops] = (self.scratch_va + scratch::SCALARS, &pkt);
        n_ops += 1;
        self.rt.upload_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        self.df_ctx_pending_len = 0;

        let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[self.df_draft], 500_000_000)?;
        let mut raw = [0u8; 60];
        self.rt.download_vram_dma(bar0, bar1, self.df_va + df::DRAFT_IDS, &mut raw)?;
        let mut ids = [0u32; 7];
        let mut confs = [0u8; 7];
        for i in 0..7 {
            ids[i] = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            let c_f32 = f32::from_le_bytes(raw[(8 + i) * 4..(8 + i) * 4 + 4].try_into().unwrap());
            let q = if c_f32.is_finite() {
                (c_f32.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            } else {
                0
            };
            confs[i] = q;
        }
        Ok((ids, confs, dt))
    }

    /// Verify a block of `batch` tokens (`[anchor, draft_0..draft_{batch-2}]`, `2 <= batch <= 16`),
    /// accept matching prefix + 1 bonus token, commit exact target + DFlash2 states, and return
    /// `(accept_len, out_tokens[0..16], total_gpu_ns)`.
    pub fn step_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        batch: u32,
        draft_ids: &[u32; 15],
    ) -> Result<(u32, [u32; 16], [u32; 26], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        if !self.graph_ready || !self.df_enabled || batch < 2 || batch > 16 {
            return Err(ExecError::MissingStaticInfo);
        }
        let byte_len = (batch as usize) * hdr.pair_bytes();
        if pairs_bytes.len() < byte_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        if self.pos.saturating_add(batch) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.ensure_slot_kv_writable(bar0, bar1, 0, self.pos, batch, self.active_use_t1)?;

        // Fused single-submit Verify + On-GPU CheckAccept + Commit + DF2 Ring Update!
        // Coalesce all pending ctx-ring tokens + B_PAIRS_BF16 + DRAFT_IDS + SCALARS into 1 CE DMA.
        let mut draft_bytes = [0u8; 60];
        for (i, &id) in draft_ids.iter().enumerate() {
            draft_bytes[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        let pkt = Self::make_scalar_pkt_rope(
            self.pos,
            self.inv_temp,
            self.rng_seed,
            batch,
            1,
            0,
            batch,
            0,
            self.rope_delta,
            0,
        );
        let samp_cfg = self.active_slots[0].encode_samp_cfg(self.pen_counts_va, self.pen_slot_stride, 0);
        let mut ops: [(u64, &[u8]); 36] = [(0, &[]); 36];
        let mut n_ops = 0usize;
        for i in 0..self.df_ctx_pending_len {
            ops[n_ops] = (self.df_ctx_pending[i].0, &self.df_ctx_pending[i].1);
            n_ops += 1;
        }
        ops[n_ops] = (self.scratch_va + scratch::B_PAIRS_BF16, &pairs_bytes[..byte_len]);
        n_ops += 1;
        ops[n_ops] = (self.df_va + df::DRAFT_IDS, &draft_bytes);
        n_ops += 1;
        ops[n_ops] = (self.scratch_va + scratch::SCALARS, &pkt);
        n_ops += 1;
        ops[n_ops] = (self.scratch_va + scratch::SCALAR_SAMP_CFG, &samp_cfg);
        n_ops += 1;
        self.rt.upload_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        self.df_ctx_pending_len = 0;
        let prefill_s = self.active_prefill_batch();
        let vc_s = self.active_verify_commit();
        let dt_total = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[prefill_s, self.verify_head, vc_s],
            2_000_000_000,
        )?;

        let mut raw = [0u8; 64];
        self.rt.download_vram_dma(bar0, bar1, self.df_va + df::OUT_ARGMAX, &mut raw)?;
        let mut hidraft_sel = [0u32; 26];
        if self.pos >= 2048 {
            let mut hraw = [0u8; 26 * 4];
            self.rt.download_vram_dma(bar0, bar1, self.df_va + df::HIDRAFT_SEL, &mut hraw)?;
            for i in 0..26 {
                hidraft_sel[i] = u32::from_le_bytes(hraw[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        let mut target_toks = [0u32; 16];
        for i in 0..16 {
            let raw_tok = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            target_toks[i] = self.sanitize_gpu_tok(raw_tok, "verify");
        }

        let mut accept_len = 1u32;
        while accept_len < batch {
            let idx = (accept_len - 1) as usize;
            if target_toks[idx] == draft_ids[idx] {
                accept_len += 1;
            } else {
                break;
            }
        }
        self.pos += accept_len;
        self.active_slots[0].pos = self.pos;
        let acc_slice = &target_toks[..(accept_len as usize).min(16)];
        for &tok in acc_slice {
            self.queue_df_ctx_token(tok);
        }
        self.inc_pen_tokens(bar0, bar1, 0, acc_slice)?;
        Ok((accept_len, target_toks, hidraft_sel, dt_total))
    }

    /// Run DFlash-2 draft at `self.pos + pos_offset` and return the full 320 B `Q4TreeDesc`
    /// (`tree_tok[16]`, `tree_parent[16]`, `tree_depth[16]`, `tree_anc_mask[16]`, `prob_f32[16]`).
    pub fn step_tree_draft(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_id: u32,
        pos_offset: u32,
        anchor_bf16: &[u8],
    ) -> Result<([u8; 320], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let emb_bytes = hdr.embed_bytes();
        if !self.graph_ready || !self.df_enabled || anchor_bf16.len() < emb_bytes {
            return Err(ExecError::MissingStaticInfo);
        }
        if pos_offset == 0 {
            self.queue_df_ctx_token(anchor_id);
        }
        let draft_pos = self.pos.saturating_add(pos_offset);
        let pkt = Self::make_scalar_pkt(draft_pos, self.inv_temp, self.rng_seed, 8, 0, 0, 8, anchor_id);
        let mut ops: [(u64, &[u8]); 34] = [(0, &[]); 34];
        let mut n_ops = 0usize;
        if pos_offset == 0 {
            for i in 0..self.df_ctx_pending_len {
                ops[n_ops] = (self.df_ctx_pending[i].0, &self.df_ctx_pending[i].1);
                n_ops += 1;
            }
            self.df_ctx_pending_len = 0;
        }
        ops[n_ops] = (self.df_va + df::ANCHOR_BF16, &anchor_bf16[..emb_bytes]);
        n_ops += 1;
        ops[n_ops] = (self.scratch_va + scratch::SCALARS, &pkt);
        n_ops += 1;
        self.rt.upload_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;

        let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[self.df_draft], 500_000_000)?;
        let mut tree_raw = [0u8; 320];
        self.rt.download_vram_dma(bar0, bar1, self.scratch_va + scratch::TREE_DESC, &mut tree_raw)?;
        Ok((tree_raw, dt))
    }

    /// Verify a `B`-node Bilinear Lattice Draft Tree (`2 <= batch <= 16`, `verify_mode = 2`) in a
    /// single chained GPU submit: Tree-PLE + Tree-GDN (Sherman-Morrison) + Tree-QSA + Basalt Q2
    /// verify_head + on-GPU tree accept + Tree-GDN/PLE/QSA/DFlash2 commit!
    pub fn step_tree_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        batch: u32,
        tree_desc_256: &[u8; 256],
    ) -> Result<(u32, [u32; 16], [u32; 26], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        if !self.graph_ready || !self.df_enabled || batch < 2 || batch > 16 {
            return Err(ExecError::MissingStaticInfo);
        }
        let byte_len = (batch as usize) * hdr.pair_bytes();
        if pairs_bytes.len() < byte_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        if self.pos.saturating_add(batch) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.ensure_slot_kv_writable(bar0, bar1, 0, self.pos, batch, self.active_use_t1)?;

        let pkt = Self::make_scalar_pkt_rope(
            self.pos,
            self.inv_temp,
            self.rng_seed,
            batch,
            2, // verify_mode = 2 (Tree-PLE + Tree-GDN + Tree-QSA + Tree-Commit)
            0,
            batch,
            0,
            self.rope_delta,
            0,
        );
        let samp_cfg = self.active_slots[0].encode_samp_cfg(self.pen_counts_va, self.pen_slot_stride, 0);
        let mut ops: [(u64, &[u8]); 36] = [(0, &[]); 36];
        let mut n_ops = 0usize;
        for i in 0..self.df_ctx_pending_len {
            ops[n_ops] = (self.df_ctx_pending[i].0, &self.df_ctx_pending[i].1);
            n_ops += 1;
        }
        ops[n_ops] = (self.scratch_va + scratch::B_PAIRS_BF16, &pairs_bytes[..byte_len]);
        n_ops += 1;
        ops[n_ops] = (self.scratch_va + scratch::TREE_DESC, tree_desc_256);
        n_ops += 1;
        ops[n_ops] = (self.scratch_va + scratch::SCALARS, &pkt);
        n_ops += 1;
        ops[n_ops] = (self.scratch_va + scratch::SCALAR_SAMP_CFG, &samp_cfg);
        n_ops += 1;
        self.rt.upload_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        self.df_ctx_pending_len = 0;

        let prefill_s = self.active_prefill_batch();
        let vc_s = self.active_verify_commit();
        let dt_total = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[prefill_s, self.verify_head, vc_s],
            2_000_000_000,
        )?;

        let mut acc_raw = [0u8; 4];
        self.rt.download_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_ACCEPT_LEN, &mut acc_raw)?;
        let accept_len = u32::from_le_bytes(acc_raw).clamp(1, batch);

        let mut raw = [0u8; 64];
        self.rt.download_vram_dma(bar0, bar1, self.df_va + df::OUT_ARGMAX, &mut raw)?;
        let mut hidraft_sel = [0u32; 26];
        if self.pos >= 2048 {
            let mut hraw = [0u8; 26 * 4];
            self.rt.download_vram_dma(bar0, bar1, self.df_va + df::HIDRAFT_SEL, &mut hraw)?;
            for i in 0..26 {
                hidraft_sel[i] = u32::from_le_bytes(hraw[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        let mut target_toks = [0u32; 16];
        for i in 0..(accept_len as usize) {
            let raw_tok = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            target_toks[i] = self.sanitize_gpu_tok(raw_tok, "tree_verify");
        }

        self.pos += accept_len;
        self.active_slots[0].pos = self.pos;
        let acc_slice = &target_toks[..(accept_len as usize).min(16)];
        for &tok in acc_slice {
            self.queue_df_ctx_token(tok);
        }
        self.inc_pen_tokens(bar0, bar1, 0, acc_slice)?;
        Ok((accept_len, target_toks, hidraft_sel, dt_total))
    }
}
