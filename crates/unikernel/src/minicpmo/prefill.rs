//! Tensor Core batched prefill arena, graph recording, and execution for [`MiniCpmOEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::pci::MmioRegion;
use inference::minicpmo::format::*;
use inference::minicpmo::kernels::*;

use super::{GDN_QKV, GDN_VDIM, H, MROPE_BUF, MiniCpmOEngine};

pub(super) const PF_CAP: u32 = 512;

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PfArena {
    pub(super) cap: u32,
    pub(super) total_bytes: u64,
    pub(super) base_va: u64,
    pub(super) scalars: u64,      // u32[4]: batch, pos0, rope_delta_bits, mrope_count, then McSampleCfg
    pub(super) pairs_bf16: u64,   // bf16[B, 2048]
    pub(super) res: u64,          // f32[B, 2048]
    pub(super) norm_f32: u64,     // f32[B, 2048]
    pub(super) norm_i8: u64,      // i8[B, 2048]
    pub(super) norm_sc: u64,      // f32[B, 16] (block-128 scales)
    pub(super) qkv: u64,          // f32[B, 8192] (GDN qkv / QSA q_gate)
    pub(super) z_buf: u64,        // f32[B, 4096] (GDN z / QSA q_out)
    pub(super) a_buf: u64,        // f32[B, 512]  (GDN a / QSA k_raw / sh_gate)
    pub(super) b_buf: u64,        // f32[B, 512]  (GDN b / QSA v_raw / sh_up)
    pub(super) qsa_gate: u64,     // f32[B, 4096] (QSA gate / GDN raw o_f32)
    pub(super) attn_i8: u64,      // i8[B, 4096]  (GDN/QSA attn_i8 / sh_i8)
    pub(super) attn_sc: u64,      // f32[B, 32]   (GDN/QSA attn_sc / sh_sc)
    pub(super) router_logits: u64,// f32[B, 256]
    pub(super) top_ids: u64,      // u32[B, 8]
    pub(super) top_w: u64,        // f32[B, 8]
    pub(super) sh_scalar: u64,    // f32[B]
    pub(super) sh_out: u64,       // f32[B, 2048]
    pub(super) moe_x_fp4: u64,    // u8[B, 1152]
    pub(super) moe_act_fp4: u64,  // u8[B*8, 288]
    pub(super) moe_acc: u64,      // f32[B, 2048]
    pub(super) exp_offsets: u64,  // u32[1024]
    pub(super) active_ids: u64,   // u32[1024]
    pub(super) active_cnt: u64,   // u32[16]
    pub(super) exp_pairs: u64,    // u32[B * 8]
    pub(super) mrope_pos: u64,    // u32[B * 3]
}

impl PfArena {
    pub(super) fn layout(cap: u32, base_va: u64) -> Self {
        let a4k = |x: u64| (x + 0xFFF) & !0xFFF;
        let b = cap as u64;
        let h = HIDDEN as u64;
        let mut cur = 0u64;
        let mut alloc = |sz: u64| -> u64 {
            let va = base_va + cur;
            cur += a4k(sz);
            va
        };
        let scalars = alloc(256);
        let pairs_bf16 = alloc(b * h * 2);
        let res = alloc(b * h * 4);
        let norm_f32 = alloc(b * h * 4);
        let norm_i8 = alloc(b * h);
        let norm_sc = alloc(b * 32 * 4);
        let qkv = alloc(b * (GDN_QKV as u64) * 4);
        let z_buf = alloc(b * (GDN_VDIM as u64) * 4);
        let a_buf = alloc(b * 512 * 4);
        let b_buf = alloc(b * 512 * 4);
        let qsa_gate = alloc(b * (GDN_VDIM as u64) * 4);
        let attn_i8 = alloc(b * (GDN_VDIM as u64));
        let attn_sc = alloc(b * 32 * 4);
        let router_logits = alloc(b * (NUM_EXPERTS as u64) * 4);
        let top_ids = alloc(b * (TOP_K as u64) * 4);
        let top_w = alloc(b * (TOP_K as u64) * 4);
        let sh_scalar = alloc(b * 4);
        let sh_out = alloc(b * h * 4);
        let moe_x_fp4 = alloc(b * ((h >> 1) + (h >> 4)));
        let act_row = (((MOE_INTER as u64) >> 1) + ((MOE_INTER as u64) >> 4) + 15) & !15;
        let moe_act_fp4 = alloc(b * (TOP_K as u64) * act_row);
        let moe_acc = alloc(b * h * 4);
        let exp_offsets = alloc(1024 * 4);
        let active_ids = alloc(1024 * 4);
        let active_cnt = alloc(64);
        let exp_pairs = alloc(b * (TOP_K as u64) * 4);
        let mrope_pos = alloc(b * 12);
        Self {
            cap,
            total_bytes: cur,
            base_va,
            scalars,
            pairs_bf16,
            res,
            norm_f32,
            norm_i8,
            norm_sc,
            qkv,
            z_buf,
            a_buf,
            b_buf,
            qsa_gate,
            attn_i8,
            attn_sc,
            router_logits,
            top_ids,
            top_w,
            sh_scalar,
            sh_out,
            moe_x_fp4,
            moe_act_fp4,
            moe_acc,
            exp_offsets,
            active_ids,
            active_cnt,
            exp_pairs,
            mrope_pos,
        }
    }

    pub(super) fn required_bytes(cap: u32) -> u64 {
        Self::layout(cap, 0).total_bytes
    }
}

impl MiniCpmOEngine {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_pf_tc_i8(
        &mut self,
        out: u64,
        w: u64,
        x: u64,
        x_sc: u64,
        m: u32,
        k: u32,
        sc_block: u32,
        add_res: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let cap = self.pf.cap;
        self.push_k_w(
            McKernelId::TcI8Gemm,
            [m.div_ceil(128), cap.div_ceil(64), 1],
            [256, 1, 1],
            &PMcTcI8Gemm {
                out,
                w,
                x,
                x_sc,
                batch_ptr: self.pf.scalars,
                m,
                k,
                sc_block,
                add_res,
            },
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_pf_tc_bf16(
        &mut self,
        out: u64,
        w: u64,
        x: u64,
        m: u32,
        k: u32,
        act_mode: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let cap = self.pf.cap;
        self.push_k_w(
            McKernelId::VitTcGemm,
            [m.div_ceil(64), cap.div_ceil(64), 1],
            [256, 1, 1],
            &PMcVitTcGemm {
                out,
                w,
                bias: 0,
                x,
                batch_ptr: self.pf.scalars,
                m,
                k,
                act_mode,
                add_res: 0,
            },
            wait_after,
        )
    }

    pub(super) fn record_pf_body(&mut self) -> Result<GraphSlice, ExecError> {
        let pf = self.pf;
        let cap = pf.cap;
        let bp = pf.scalars;
        let start = self.rt.begin_chained_graph_slice();

        // 0. Unpack pairs_bf16[B, 2048] -> pf.res[B, 2048] f32
        self.push_k_w(
            McKernelId::VitBf16ToF32,
            [cap, 1, 1],
            [256, 1, 1],
            &PMcVitBf16ToF32 {
                out: pf.res,
                in_bf16: pf.pairs_bf16,
                n_rows_ptr: bp,
                dim: H,
                _pad: 0,
            },
            true,
        )?;

        let mut gdn_i = 0u64;
        let mut qsa_i = 0u64;
        for li in 0..NUM_LAYERS {
            let w = self.layers[li];

            // 1. Pre-attention RMSNorm + block-128 INT8 quant
            self.push_k_w(
                McKernelId::PfRmsNormQuant,
                [cap, 1, 1],
                [256, 1, 1],
                &PMcPfRmsNormQuant {
                    out_f32: pf.norm_f32,
                    out_i8: pf.norm_i8,
                    out_sc: pf.norm_sc,
                    out_fp4: 0,
                    x: pf.res,
                    w_bf16: w.input_norm,
                    batch_ptr: bp,
                    h: H,
                    eps: 1e-6,
                },
                true,
            )?;

            if is_qsa_layer(li) {
                // Q, K, V projections (concurrent!)
                self.push_pf_tc_i8(pf.qkv, w.q_w, pf.norm_i8, pf.norm_sc, 16 * 512, H, 128, 0, false)?;
                self.push_pf_tc_i8(pf.a_buf, w.k_w, pf.norm_i8, pf.norm_sc, 512, H, 128, 0, false)?;
                self.push_pf_tc_i8(pf.b_buf, w.v_w, pf.norm_i8, pf.norm_sc, 512, H, 128, 0, true)?;

                let kv_stride = (KV_HEADS as u64) * (self.max_seq as u64) * (HEAD_DIM as u64) * 2;
                let k_va = self.kv_k_va + qsa_i * kv_stride;
                let v_va = self.kv_v_va + qsa_i * kv_stride;

                self.push_k_w(
                    McKernelId::PfQsaRopeCache,
                    [18, cap, 1],
                    [256, 1, 1],
                    &PMcPfQsaRopeCache {
                        q_out: pf.z_buf,
                        gate_out: pf.qsa_gate,
                        k_cache: k_va,
                        v_cache: v_va,
                        q_gate: pf.qkv,
                        k_raw: pf.a_buf,
                        v_raw: pf.b_buf,
                        q_norm: w.q_norm,
                        k_norm: w.k_norm,
                        mrope_pos: pf.mrope_pos,
                        scalars_ptr: bp,
                        max_seq: self.max_seq,
                        q_heads: Q_HEADS as u32,
                    },
                    true,
                )?;

                let q_per_kv = (Q_HEADS / KV_HEADS) as u32;
                self.push_k_w(
                    McKernelId::PfQsaGqa,
                    [KV_HEADS as u32, (cap * q_per_kv).div_ceil(32), 1],
                    [128, 1, 1],
                    &PMcPfQsaGqa {
                        out_i8: pf.attn_i8,
                        out_sc: pf.attn_sc,
                        q: pf.z_buf,
                        gate: pf.qsa_gate,
                        k_cache: k_va,
                        v_cache: v_va,
                        scalars_ptr: bp,
                        max_seq: self.max_seq,
                        q_heads: Q_HEADS as u32,
                        kv_heads: KV_HEADS as u32,
                        _pad: 0,
                    },
                    true,
                )?;

                // o_proj + residual add directly into pf.res
                self.push_pf_tc_i8(pf.res, w.o_w, pf.attn_i8, pf.attn_sc, H, 4096, 256, 1, true)?;
                qsa_i += 1;
            } else {
                // GDN in-projections: a, b (BF16 TC) + qkv, z (INT8 TC) concurrently
                self.push_pf_tc_bf16(pf.a_buf, w.gdn_a, pf.norm_f32, GDN_V_HEADS as u32, H, 0, false)?;
                self.push_pf_tc_bf16(pf.b_buf, w.gdn_b, pf.norm_f32, GDN_V_HEADS as u32, H, 0, false)?;
                self.push_pf_tc_i8(pf.qkv, w.gdn_qkv, pf.norm_i8, pf.norm_sc, GDN_QKV, H, 128, 0, false)?;
                self.push_pf_tc_i8(pf.z_buf, w.gdn_z, pf.norm_i8, pf.norm_sc, GDN_VDIM, H, 128, 0, true)?;

                let conv_stride = (GDN_QKV as u64) * 3 * 4;
                self.push_k_w(
                    McKernelId::PfGdnConvNorm,
                    [GDN_QKV / 128, 1, 1],
                    [128, 1, 1],
                    &PMcPfGdnConvNorm {
                        qkv: pf.qkv,
                        conv_w: w.gdn_conv,
                        conv_state: self.gdn_conv_va + gdn_i * conv_stride,
                        batch_ptr: bp,
                        gdn_qkv: GDN_QKV,
                        k_heads: GDN_K_HEADS as u32,
                    },
                    true,
                )?;

                let s_stride = (GDN_V_HEADS as u64) * 128 * 128 * 4;
                self.push_k_w(
                    McKernelId::PfGdnDeltaSilu,
                    [GDN_V_HEADS as u32, 4, 1],
                    [256, 1, 1],
                    &PMcPfGdnDeltaSilu {
                        out_f32: pf.qsa_gate,
                        qkv: pf.qkv,
                        a_in: pf.a_buf,
                        b_in: pf.b_buf,
                        a_log: w.gdn_alog,
                        dt_bias: w.gdn_dt,
                        state_s: self.gdn_s_va + gdn_i * s_stride,
                        batch_ptr: bp,
                        k_heads: GDN_K_HEADS as u32,
                        v_heads: GDN_V_HEADS as u32,
                    },
                    true,
                )?;

                self.push_k_w(
                    McKernelId::PfGdnNormGateQuant,
                    [GDN_V_HEADS as u32, cap.div_ceil(4), 1],
                    [128, 1, 1],
                    &PMcPfGdnNormGateQuant {
                        out_i8: pf.attn_i8,
                        out_sc: pf.attn_sc,
                        o_f32: pf.qsa_gate,
                        z: pf.z_buf,
                        norm_w: w.gdn_norm,
                        batch_ptr: bp,
                        v_heads: GDN_V_HEADS as u32,
                        _pad: 0,
                    },
                    true,
                )?;

                // gdn_out + residual add directly into pf.res
                self.push_pf_tc_i8(pf.res, w.gdn_out, pf.attn_i8, pf.attn_sc, H, GDN_VDIM, 128, 1, true)?;
                gdn_i += 1;
            }

            // 2. Post-attention RMSNorm + block-128 INT8 quant + NVFP4 MoE activation pack
            self.push_k_w(
                McKernelId::PfRmsNormQuant,
                [cap, 1, 1],
                [256, 1, 1],
                &PMcPfRmsNormQuant {
                    out_f32: pf.norm_f32,
                    out_i8: pf.norm_i8,
                    out_sc: pf.norm_sc,
                    out_fp4: pf.moe_x_fp4,
                    x: pf.res,
                    w_bf16: w.post_norm,
                    batch_ptr: bp,
                    h: H,
                    eps: 1e-6,
                },
                true,
            )?;

            // 3. Router logits + Shared scalar + Shared gate & up concurrently
            self.push_pf_tc_bf16(pf.router_logits, w.moe_gate, pf.norm_f32, NUM_EXPERTS as u32, H, 0, false)?;
            self.push_pf_tc_bf16(pf.sh_scalar, w.sh_scalar, pf.norm_f32, 1, H, 3, false)?;
            self.push_pf_tc_i8(pf.a_buf, w.sh_gate, pf.norm_i8, pf.norm_sc, SHARED_INTER as u32, H, 128, 0, false)?;
            self.push_pf_tc_i8(pf.b_buf, w.sh_up, pf.norm_i8, pf.norm_sc, SHARED_INTER as u32, H, 128, 0, true)?;

            // 4. Router top-k + Shared SwiGLU quant concurrently
            self.push_k_w(
                McKernelId::PfMoeRouter,
                [cap, 1, 1],
                [256, 1, 1],
                &PMcPfMoeRouter {
                    top_ids: pf.top_ids,
                    top_w: pf.top_w,
                    logits: pf.router_logits,
                    batch_ptr: bp,
                    num_experts: NUM_EXPERTS as u32,
                    top_k: TOP_K as u32,
                },
                false,
            )?;
            self.push_k_w(
                McKernelId::PfSwigluQuant,
                [cap, 1, 1],
                [128, 1, 1],
                &PMcPfSwigluQuant {
                    out_i8: pf.attn_i8,
                    out_sc: pf.attn_sc,
                    gate: pf.a_buf,
                    up: pf.b_buf,
                    batch_ptr: bp,
                    inter: SHARED_INTER as u32,
                    _pad: 0,
                },
                true,
            )?;

            // 5. CSR expert grouping + Shared down proj concurrently
            self.push_k_w(
                McKernelId::PfMoeGroupCsr,
                [1, 1, 1],
                [512, 1, 1],
                &PMcPfMoeGroupCsr {
                    exp_offsets: pf.exp_offsets,
                    active_ids: pf.active_ids,
                    active_cnt: pf.active_cnt,
                    exp_pairs: pf.exp_pairs,
                    top_ids: pf.top_ids,
                    batch_ptr: bp,
                    num_experts: NUM_EXPERTS as u32,
                    top_k: TOP_K as u32,
                },
                false,
            )?;
            self.push_pf_tc_i8(pf.sh_out, w.sh_down, pf.attn_i8, pf.attn_sc, H, SHARED_INTER as u32, 128, 0, true)?;

            // 6. Native NVFP4 Tensor Core MoE Gate+Up+SiLU
            self.push_k_w(
                McKernelId::PfMoeGateUp,
                [(MOE_INTER as u32) / 64, 256, 1],
                [128, 1, 1],
                &PMcPfMoeGateUp {
                    act_out_fp4: pf.moe_act_fp4,
                    gate_base: w.exp_gate,
                    up_base: w.exp_up,
                    x_fp4: pf.moe_x_fp4,
                    tile_offsets: pf.exp_offsets,
                    tile_meta: pf.active_ids,
                    tile_cnt_ptr: pf.active_cnt,
                    exp_pairs: pf.exp_pairs,
                    h: H,
                    moe_inter: MOE_INTER as u32,
                    num_experts: NUM_EXPERTS as u32,
                    top_k: TOP_K as u32,
                },
                true,
            )?;

            // 7. Native NVFP4 Tensor Core MoE Down + weighted atomicAdd
            self.push_k_w(
                McKernelId::PfMoeDownAcc,
                [H / 64, 256, 1],
                [128, 1, 1],
                &PMcPfMoeDownAcc {
                    moe_acc: pf.moe_acc,
                    down_base: w.exp_down,
                    act_in_fp4: pf.moe_act_fp4,
                    top_weights: pf.top_w,
                    tile_offsets: pf.exp_offsets,
                    tile_meta: pf.active_ids,
                    tile_cnt_ptr: pf.active_cnt,
                    exp_pairs: pf.exp_pairs,
                    h: H,
                    moe_inter: MOE_INTER as u32,
                    num_experts: NUM_EXPERTS as u32,
                    top_k: TOP_K as u32,
                },
                true,
            )?;

            // 8. Add MoE + Shared to residual and zero moe_acc for next layer
            self.push_k_w(
                McKernelId::PfMoeAddRes,
                [H.div_ceil(256), cap, 1],
                [256, 1, 1],
                &PMcPfMoeAddRes {
                    res: pf.res,
                    moe_acc: pf.moe_acc,
                    sh_out: pf.sh_out,
                    sh_scalar: pf.sh_scalar,
                    batch_ptr: bp,
                    h: H,
                    _pad: 0,
                },
                true,
            )?;
        }

        self.rt.end_chained_graph_slice(start)
    }

    pub(super) fn record_pf_last_to_res(&mut self) -> Result<GraphSlice, ExecError> {
        let start = self.rt.begin_chained_graph_slice();
        self.push_k_w(
            McKernelId::PfCopyLast,
            [H.div_ceil(256), 1, 1],
            [256, 1, 1],
            &PMcPfCopyLast {
                dst_res: self.scratch_va + scratch::RES,
                pf_res: self.pf.res,
                batch_ptr: self.pf.scalars,
                h: H,
                _pad: 0,
            },
            true,
        )?;
        self.rt.end_chained_graph_slice(start)
    }

    fn upload_pf_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
    ) -> Result<(), ExecError> {
        let mut mrope_cnt = 0u32;
        if self.mrope_active && self.mrope_cursor < self.mrope_len {
            let avail = (self.mrope_len - self.mrope_cursor).min(tok_count as usize);
            if avail > 0 {
                let slice = unsafe {
                    let ptr = (core::ptr::addr_of!(MROPE_BUF) as *const [u32; 3])
                        .add(self.mrope_cursor) as *const u8;
                    core::slice::from_raw_parts(ptr, avail * 12)
                };
                self.rt
                    .upload_vram_dma(bar0, bar1, self.pf.mrope_pos, slice)?;
                self.mrope_cursor += avail;
                mrope_cnt = avail as u32;
            }
        }
        let mut pkt = [0u8; 28];
        pkt[0..4].copy_from_slice(&tok_count.to_le_bytes());
        pkt[4..8].copy_from_slice(&self.pos.to_le_bytes());
        pkt[8..12].copy_from_slice(&(self.rope_delta as u32).to_le_bytes());
        pkt[12..16].copy_from_slice(&mrope_cnt.to_le_bytes());
        self.write_sample_cfg(&mut pkt[16..], false);
        self.rt
            .upload_vram_dma(bar0, bar1, self.pf.scalars, &pkt)
    }

    pub fn stage_pf_pairs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_off: u32,
        tok_count: u32,
        pairs_bytes: &[u8],
    ) -> Result<(), ExecError> {
        if !self.graph_ready
            || self.pf.cap == 0
            || tok_off.saturating_add(tok_count) > self.pf.cap
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pb = self.pair_bytes();
        let byte_len = (tok_count as usize).saturating_mul(pb);
        if pairs_bytes.len() < byte_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        let dst = self.pf.pairs_bf16 + (tok_off as u64) * (pb as u64);
        self.rt
            .upload_vram_dma(bar0, bar1, dst, &pairs_bytes[..byte_len])
    }

    pub fn exec_pf_large(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        _skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<u64, ExecError> {
        if !self.graph_ready
            || self.pf.cap == 0
            || slot_id != 0
            || tok_count == 0
            || tok_count > self.pf.cap
        {
            return Err(ExecError::MissingStaticInfo);
        }
        if self.pos.saturating_add(tok_count) > self.max_seq {
            return Err(ExecError::InvalidArgument);
        }
        self.upload_pf_scalars(bar0, bar1, tok_count)?;
        let ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.g_pf_body], 4_000_000_000)?;
        self.pos = self.pos.saturating_add(tok_count);
        Ok(ns)
    }

    pub fn exec_pf_large_sample(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        _skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        if !self.graph_ready
            || self.pf.cap == 0
            || slot_id != 0
            || tok_count == 0
            || tok_count > self.pf.cap
        {
            return Err(ExecError::MissingStaticInfo);
        }
        if self.pos.saturating_add(tok_count) > self.max_seq {
            return Err(ExecError::InvalidArgument);
        }
        self.upload_pf_scalars(bar0, bar1, tok_count)?;
        let ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.g_pf_body, self.g_pf_last_to_res, self.g_head],
            4_000_000_000,
        )?;
        self.pos = self.pos.saturating_add(tok_count.saturating_sub(1));
        let step = self.finish_step(bar0, bar1, false, ns)?;
        Ok((step.sampled, step.gpu_ns))
    }

    pub(super) fn step_tokens_batched(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let pb = self.pair_bytes();
        let cap = self.pf.cap as usize;
        let total = token_count as usize;
        let mut off = 0usize;
        let mut sampled = 0u32;
        let mut total_ns = 0u64;
        while off < total {
            let chunk = (total - off).min(cap);
            let is_last = off + chunk == total;
            let bytes = &pairs_bytes[off * pb..(off + chunk) * pb];
            self.rt
                .upload_vram_dma(bar0, bar1, self.pf.pairs_bf16, bytes)?;
            if want_sample && is_last {
                let (tok, ns) =
                    self.exec_pf_large_sample(bar0, bar1, chunk as u32, true, 0)?;
                sampled = tok;
                total_ns = total_ns.saturating_add(ns);
            } else {
                let ns = self.exec_pf_large(bar0, bar1, chunk as u32, true, 0)?;
                total_ns = total_ns.saturating_add(ns);
            }
            off += chunk;
        }
        Ok((sampled, total_ns))
    }
}
