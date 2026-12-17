//! Large-batch Tensor Core prefill arena, graph recording, and execution for [`Qwen4Engine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::pci::MmioRegion;
use inference::qwen4::format::{DF2_NUM_LAYERS, LayerOffsets, LoopLayerLoraOffsets, ModelHeader};
use inference::qwen4::kernels::{
    KernelId, MbBatchDesc, PBGdnConvSilu, PBHcNorm, PBInitResHc, PBMoeRouterTopk8, PBQsaQkRopeCache,
    PDfQkRopeRing, PDfRmsNormQuant, PDfSwigluQuant, PLoopEntryFinish, PLoopEntryPrep,
    PLoopMixerFinish, PMbPleFused, PPGdnChunk64Out, PPGdnChunk64Prep, PPGdnChunk64Recur,
    PPHcMixQuant, PPMoeAddHc, PPMoeGroupCsr, PPMoeNvfp4DownAcc, PPMoeNvfp4GateUp, PPQsaGqaPrefill,
    PPQsaGqaPrefillReduce, PPfNvfp4Gemm, PTcBf16Gemm, PTcBf16SplitKReduce, PTcI8Gemm, scratch,
};

use super::dflash2::DfConfig;
use super::{Qwen4Engine, inv_sqrt_f32, param_bytes};

/// Dynamically sized GDDR7 Tensor Core prefill arena (`cap` up to 4096 on 96 GiB, 512 on 32 GiB).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PfArena {
    pub(super) cap: u32,
    pub(super) total_bytes: u64,
    pub(super) pairs_bf16: u64,
    pub(super) res_hc: u64,
    pub(super) x_norm: u64,
    pub(super) x_norm_bytes: u64,
    pub(super) x_norm_i8: u64,
    pub(super) x_norm_sc: u64,
    pub(super) hc_lo: u64,
    pub(super) hc_lo_i8: u64,
    pub(super) hc_lo_sc: u64,
    pub(super) hc_inject: u64,
    pub(super) cur: u64,
    pub(super) cur_i8: u64,
    pub(super) cur_sc: u64,
    pub(super) ple_emb: u64,
    pub(super) qkv: u64,
    pub(super) qkv_bytes: u64,
    pub(super) z_buf: u64,
    pub(super) qsa_gate: u64,
    pub(super) qsa_gate_bytes: u64,
    pub(super) a_buf: u64,
    pub(super) b_buf: u64,
    pub(super) attn_mid_i8: u64,
    pub(super) attn_mid_sc: u64,
    pub(super) router_logits: u64,
    pub(super) router_logits_bytes: u64,
    pub(super) top_ids: u64,
    pub(super) top_weights: u64,
    pub(super) moe_x_h16: u64,
    pub(super) moe_act: u64,
    pub(super) moe_act_bytes: u64,
    pub(super) moe_acc: u64,
    pub(super) moe_acc_bytes: u64,
    pub(super) sh_out: u64,
    pub(super) exp_offsets: u64,
    pub(super) active_ids: u64,
    pub(super) active_cnt: u64,
    pub(super) exp_pairs: u64,
    pub(super) df_taps: u64,
    pub(super) loop_anchor: u64,
    pub(super) loop_s_prev: u64,
    pub(super) loop_cat: u64,
    pub(super) lora_z: u64,
}

impl PfArena {
    pub(super) fn layout(hdr: &ModelHeader, cap: u32, base_va: u64) -> Self {
        let a4k = |x: u64| (x + 0xFFF) & !0xFFF;
        let b = cap as u64;
        let h = hdr.hidden_size as u64;
        let hc_dim = h * 4;
        let hc_lo = hdr.hc_lowrank as u64;
        let qkv_max = (hdr.gdn_qkv_dim() as u64)
            .max((hdr.qsa_q_dim() as u64) * 2)
            .max(hc_dim)
            .max(h * 5);
        let mid_max = (hdr.gdn_v_dim() as u64)
            .max(hdr.qsa_q_dim() as u64)
            .max(hdr.shared_intermediate_size as u64)
            .max(h);
        let top_k = hdr.num_experts_per_tok as u64;
        let moe_inter = hdr.moe_intermediate_size as u64;
        let num_experts = hdr.num_experts as u64;

        let mut cur_off = 0u64;
        let mut alloc = |sz: u64| -> u64 {
            let va = base_va + cur_off;
            cur_off += a4k(sz);
            va
        };

        let pairs_bf16 = alloc(b * h * 4);
        let res_hc = alloc(b * hc_dim * 4);
        let x_norm_bytes = a4k(b * (hc_dim * 4).max((hdr.gdn_qkv_dim() as u64) * 2));
        let x_norm = alloc(x_norm_bytes);
        let x_norm_i8 = alloc(b * hc_dim);
        let x_norm_sc = alloc(b * 4 * 4);
        let hc_lo_va = alloc(b * hc_lo * 4);
        let hc_lo_i8 = alloc(b * hc_lo);
        let hc_lo_sc = alloc(b * 4);
        let hc_inject = alloc(b * 4 * 4);
        let cur = alloc(b * h * 4);
        let cur_i8 = alloc(b * h);
        let cur_sc = alloc(b * 4);
        let ple_emb = alloc(b * h * 4);
        let qkv_bytes = a4k(b * qkv_max * 4);
        let qkv = alloc(qkv_bytes);
        let z_buf = alloc(b * mid_max * 4);
        let qsa_gate_bytes = a4k(b * mid_max * 4);
        let qsa_gate = alloc(qsa_gate_bytes);
        let a_buf = alloc(b * 1024 * 4);
        let b_buf = alloc(b * 1024 * 4);
        let attn_mid_i8 = alloc(b * mid_max);
        let attn_mid_sc = alloc(b * 64 * 4);
        let router_logits_bytes = a4k(b * num_experts * 4);
        let router_logits = alloc(router_logits_bytes);
        let top_ids = alloc(b * 16 * 4);
        let top_weights = alloc(b * 16 * 4);
        let moe_x_h16 = alloc(b * h * 2);
        let moe_act_bytes = a4k(b * (top_k * moe_inter).max(hdr.gdn_v_dim() as u64) * 2);
        let moe_act = alloc(moe_act_bytes);
        let moe_acc_bytes = a4k(b * h * 4);
        let moe_acc = alloc(moe_acc_bytes);
        let sh_out = alloc(b * h * 4);
        let exp_offsets = alloc(2048 * 4);
        let active_ids = alloc(2048 * 4);
        let active_cnt = alloc(64);
        let exp_pairs = alloc(b * top_k * 4);
        let df_taps = if hdr.dflash2.present != 0 {
            alloc(b * h * 5 * 4)
        } else {
            0
        };
        let (loop_anchor, loop_s_prev, loop_cat) = if hdr.loop_adapter.present != 0 {
            (
                alloc(b * hc_dim * 4),
                alloc(b * hc_dim * 4),
                alloc(b * hc_dim * 2 * 4),
            )
        } else {
            (0, 0, 0)
        };
        let lora_z = if hdr.loop_adapter.lora_rank != 0 {
            alloc(4 * b * 16 * 4)
        } else {
            0
        };

        Self {
            cap,
            total_bytes: cur_off,
            pairs_bf16,
            res_hc,
            x_norm,
            x_norm_bytes,
            x_norm_i8,
            x_norm_sc,
            hc_lo: hc_lo_va,
            hc_lo_i8,
            hc_lo_sc,
            hc_inject,
            cur,
            cur_i8,
            cur_sc,
            ple_emb,
            qkv,
            qkv_bytes,
            z_buf,
            qsa_gate,
            qsa_gate_bytes,
            a_buf,
            b_buf,
            attn_mid_i8,
            attn_mid_sc,
            router_logits,
            router_logits_bytes,
            top_ids,
            top_weights,
            moe_x_h16,
            moe_act,
            moe_act_bytes,
            moe_acc,
            moe_acc_bytes,
            sh_out,
            exp_offsets,
            active_ids,
            active_cnt,
            exp_pairs,
            df_taps,
            loop_anchor,
            loop_s_prev,
            loop_cat,
            lora_z,
        }
    }
}

impl Qwen4Engine {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_pf_nvfp4(
        &mut self,
        out: u64,
        res_hc: u64,
        inject: u64,
        w: u64,
        x_fp4: u64,
        m: u32,
        k: u32,
        hc_combine: u32,
        scale: f32,
        cap: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let bp = self.scratch_va + scratch::SCALAR_BATCH;
        self.push_k(
            KernelId::PfNvfp4Gemm,
            [m.div_ceil(128), cap.div_ceil(64), 1],
            [256, 1, 1],
            &PPfNvfp4Gemm {
                out,
                res_hc,
                inject,
                w,
                x_fp4,
                batch_ptr: bp,
                m,
                k,
                hc_combine,
                scale,
            },
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_tc_i8(
        &mut self,
        out: u64,
        res_hc: u64,
        inject: u64,
        w: u64,
        x: u64,
        x_sc: u64,
        m: u32,
        k: u32,
        sc_block: u32,
        act_mode: u32,
        hc_combine: u32,
        scale: f32,
        cap: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let bp = self.scratch_va + scratch::SCALAR_BATCH;
        self.push_k(
            KernelId::TcI8Gemm,
            [m.div_ceil(128), cap.div_ceil(64), 1],
            [256, 1, 1],
            &PTcI8Gemm {
                out,
                res_hc,
                inject,
                w,
                x,
                x_sc,
                batch_ptr: bp,
                m,
                k,
                sc_block,
                act_mode,
                hc_combine,
                scale,
            },
            wait_after,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_tc_bf16(
        &mut self,
        out: u64,
        w: u64,
        x: u64,
        m: u32,
        k: u32,
        act_mode: u32,
        scale: f32,
        cap: u32,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        self.push_tc_bf16_ext(out, w, x, 0, m, k, act_mode, scale, cap, false, wait_after)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_tc_bf16_ext(
        &mut self,
        out: u64,
        w: u64,
        x: u64,
        x_scale_vec: u64,
        m: u32,
        k: u32,
        act_mode: u32,
        scale: f32,
        cap: u32,
        allow_split_k: bool,
        wait_after: bool,
    ) -> Result<(), ExecError> {
        let bp = self.scratch_va + scratch::SCALAR_BATCH;
        let split_k: u32 = if allow_split_k && m <= 128 && k >= 4096 {
            let sk = if k >= 16384 { 8 } else { 4 };
            let need = (sk as u64) * (cap as u64) * (m as u64) * 4;
            assert!(need <= self.pf.qkv_bytes, "pf.qkv too small for Split-K partials");
            sk
        } else {
            1
        };
        if split_k > 1 {
            let partials = self.pf.qkv;
            self.push_k(
                KernelId::TcBf16Gemm,
                [m.div_ceil(64), cap.div_ceil(64), split_k],
                [256, 1, 1],
                &PTcBf16Gemm {
                    out: partials,
                    w,
                    x,
                    batch_ptr: bp,
                    m,
                    k,
                    act_mode: 0,
                    scale: 1.0,
                    x_scale_vec,
                },
                true,
            )?;
            self.push_k(
                KernelId::TcBf16SplitKReduce,
                [m.div_ceil(32), cap.div_ceil(8), 1],
                [256, 1, 1],
                &PTcBf16SplitKReduce {
                    out,
                    partials,
                    batch_ptr: bp,
                    m,
                    split_k,
                    act_mode,
                    scale,
                    dst_bf16: 0,
                },
                wait_after,
            )
        } else {
            self.push_k(
                KernelId::TcBf16Gemm,
                [m.div_ceil(64), cap.div_ceil(64), 1],
                [256, 1, 1],
                &PTcBf16Gemm {
                    out,
                    w,
                    x,
                    batch_ptr: bp,
                    m,
                    k,
                    act_mode,
                    scale,
                    x_scale_vec,
                },
                wait_after,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_pf_large_hc(
        &mut self,
        hdr: &ModelHeader,
        w_norm: u64,
        w_down: u64,
        w_up: u64,
        w_inject: u64,
        moe_x_h16: u64,
    ) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let hc_lo = hdr.hc_lowrank;
        self.push_k(
            KernelId::BHcNorm,
            [4, cap, 1],
            [512, 1, 1],
            &PBHcNorm {
                x_norm: pf.x_norm,
                x_norm_i8: pf.x_norm_i8,
                x_norm_sc: pf.x_norm_sc,
                res_hc: pf.res_hc,
                w_bf16: w_norm,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )?;
        self.push_tc_i8(pf.hc_lo, 0, 0, w_down, pf.x_norm_i8, pf.x_norm_sc, hc_lo, hc_dim, h, 1, 0, 0.25, cap, false)?;
        self.push_tc_bf16_ext(pf.hc_inject, w_inject, pf.x_norm, 0, 4, hc_dim, 2, 0.25, cap, true, true)?;
        self.push_b_quant_i8_bp(pf.hc_lo_i8, pf.hc_lo_sc, pf.hc_lo, hc_lo, bp, cap, true)?;
        self.push_tc_i8(pf.qkv, 0, 0, w_up, pf.hc_lo_i8, pf.hc_lo_sc, hc_dim, hc_lo, hc_lo, 0, 0, 1.0, cap, true)?;
        self.push_k(
            KernelId::PHcMixQuant,
            [cap, 1, 1],
            [256, 1, 1],
            &PPHcMixQuant {
                cur: pf.cur,
                cur_i8: pf.cur_i8,
                cur_sc: pf.cur_sc,
                moe_x_h16,
                gate: pf.qkv,
                x_norm: pf.x_norm,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn push_pf_lora_down_r16(
        &mut self,
        x_ptr: u64,
        x_sc: u64,
        k: u32,
        sc_group_size: u32,
        specs: &[(u64, u64, u64, u32, u32, u64)],
        wait_after: bool,
    ) -> Result<bool, ExecError> {
        let pf = self.pf;
        let bp = self.scratch_va + scratch::SCALAR_BATCH;
        let z_slot_stride = (pf.cap as u64) * 16 * 4;
        self.push_lora_down_multi_r16_at(
            pf.lora_z,
            z_slot_stride,
            x_ptr,
            x_sc,
            k,
            sc_group_size,
            bp,
            pf.cap,
            specs,
            wait_after,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn push_pf_lora_up_r16(
        &mut self,
        specs: &[(u64, u64, u64, u32, u32, u64)],
        wait_after: bool,
    ) -> Result<bool, ExecError> {
        let pf = self.pf;
        let bp = self.scratch_va + scratch::SCALAR_BATCH;
        let z_slot_stride = (pf.cap as u64) * 16 * 4;
        self.push_lora_up_multi_r16_at(pf.lora_z, z_slot_stride, bp, pf.cap, specs, wait_after)
    }

    fn record_pf_large_workspace_entry(
        &mut self,
        hdr: &ModelHeader,
        extra_pass: usize,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let bp = self.scratch_va + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let la = &hdr.loop_adapter;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let rank = la.rank;
        // Reuse dead-between-layers arena slots: x_norm (s_hat), qkv (delta), a_buf (mid), b_buf (anchor_rms).
        self.push_k(
            KernelId::LoopEntryPrep,
            [4, cap, 1],
            [128, 1, 1],
            &PLoopEntryPrep {
                cat_out: pf.loop_cat,
                s_hat_out: pf.x_norm,
                anchor_rms_out: pf.b_buf,
                anchor: pf.loop_anchor,
                s_prev: pf.loop_s_prev,
                norm_a_1p: wb + la.norm_a_1p,
                norm_s_1p: wb + la.norm_s_1p,
                batch_ptr: bp,
                hidden_size: h,
                flags: la.flags,
            },
            true,
        )?;
        self.push_tc_bf16_ext(pf.a_buf, wb + la.entry_a, pf.loop_cat, 0, rank, hc_dim * 2, 0, 1.0, cap, true, true)?;
        self.push_tc_bf16(pf.qkv, wb + la.entry_b, pf.a_buf, hc_dim, rank, 0, 1.0, cap, true)?;
        self.push_k(
            KernelId::LoopEntryFinish,
            [4, cap, 1],
            [128, 1, 1],
            &PLoopEntryFinish {
                res_hc: pf.res_hc,
                anchor: pf.loop_anchor,
                s_hat: pf.x_norm,
                delta: pf.qkv,
                anchor_rms: pf.b_buf,
                gs_tanh: wb + la.gs_tanh[extra_pass],
                gm_tanh: wb + la.gm_tanh[extra_pass],
                batch_ptr: bp,
                hidden_size: h,
                flags: la.flags,
            },
            true,
        )
    }

    pub(super) fn record_pf_large_mixer(
        &mut self,
        hdr: &ModelHeader,
        extra_pass: usize,
        m_idx: usize,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let bp = self.scratch_va + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let la = &hdr.loop_adapter;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let rank = la.rank;
        // `pf.loop_s_prev` is pre-normalized to unit RMS by `k_loop_copy_norm_hc`, and `mix_norm_1p`
        // is fused directly into `k_tc_bf16_gemm` (`x_scale_vec`), eliminating `LoopMixerPrep` entirely!
        // Reuse dead-between-layers arena slots: a_buf (mid), qkv (Split-K partials then delta).
        self.push_tc_bf16_ext(
            pf.a_buf,
            wb + la.mix_a[m_idx],
            pf.loop_s_prev,
            wb + la.mix_norm_1p[m_idx],
            rank,
            hc_dim,
            0,
            1.0,
            cap,
            true,
            true,
        )?;
        self.push_tc_bf16(pf.qkv, wb + la.mix_b[m_idx], pf.a_buf, hc_dim, rank, 0, 1.0, cap, true)?;
        self.push_k(
            KernelId::LoopMixerFinish,
            [4, cap, 1],
            [128, 1, 1],
            &PLoopMixerFinish {
                res_hc: pf.res_hc,
                delta: pf.qkv,
                gamma_tanh: wb + la.gamma_tanh[extra_pass][m_idx],
                one_plus_dkappa_tanh: wb + la.one_plus_dkappa_tanh[extra_pass][m_idx],
                batch_ptr: bp,
                hidden_size: h,
                flags: la.flags,
            },
            true,
        )
    }

    pub(super) fn record_pf_large_gdn_in_proj(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let pf = self.pf;
        let cap = pf.cap;
        let h = hdr.hidden_size;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_v_dim = hdr.gdn_v_dim();
        let gdn_v_heads = hdr.linear_num_v_heads;
        let in_specs = lora.map(|lo| [
            (lo.a[0], lo.b[0], pf.qkv, gdn_qkv, 0u32, 0u64),
            (lo.a[1], lo.b[1], pf.z_buf, gdn_v_dim, 0, 0),
            (lo.a[2], lo.b[2], pf.a_buf, gdn_v_heads, 0, 0),
            (lo.a[3], lo.b[3], pf.b_buf, gdn_v_heads, 0, 0),
        ]);
        let has_in_lora = in_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        // Launch tiny a/b projections first so they fill SMs alongside the big qkv/z GEMMs.
        self.push_tc_bf16(pf.a_buf, wb + l.attn[2], pf.cur, gdn_v_heads, h, 0, 1.0, cap, false)?;
        self.push_tc_bf16(pf.b_buf, wb + l.attn[3], pf.cur, gdn_v_heads, h, 0, 1.0, cap, false)?;
        if self.gdn_nvfp4_enabled {
            self.push_pf_nvfp4(pf.qkv, 0, 0, wb + l.attn[0], pf.moe_x_h16, gdn_qkv, h, 0, 4.0, cap, false)?;
            self.push_pf_nvfp4(pf.z_buf, 0, 0, wb + l.attn[1], pf.moe_x_h16, gdn_v_dim, h, 0, 4.0, cap, !has_in_lora)?;
        } else {
            self.push_tc_i8(pf.qkv, 0, 0, wb + l.attn[0], pf.cur_i8, pf.cur_sc, gdn_qkv, h, h, 0, 0, 1.0, cap, false)?;
            self.push_tc_i8(pf.z_buf, 0, 0, wb + l.attn[1], pf.cur_i8, pf.cur_sc, gdn_v_dim, h, h, 0, 0, 1.0, cap, !has_in_lora)?;
        }
        if let Some(ref specs) = in_specs && has_in_lora {
            self.push_pf_lora_down_r16(pf.cur, 0, h, 0, specs, true)?;
            self.push_pf_lora_up_r16(specs, true)?;
        }
        Ok(())
    }

    pub(super) fn record_pf_large_gdn_conv(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        gi: u64,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let qkv_hm_need = (cap as u64) * (gdn_qkv as u64) * 2;
        assert!(pf.x_norm_bytes >= qkv_hm_need, "pf.x_norm too small for head-major BF16 qkv_hm");
        // Fast 2-pass parallel conv1d across all 64-token tiles (pf.cap is always >= 256).
        // Pass B fuses Q/K L2-norm + head-major BF16 pack directly into dead `pf.x_norm`!
        let conv_p = PBGdnConvSilu {
            qkv: pf.qkv,
            conv_w: wb + l.attn[4],
            conv_state: self.gdn_conv_va + gi * self.gdn_layer_conv_bytes,
            batch_ptr: bp,
            verify_mode_ptr: sb + scratch::SCALAR_VERIFY_MODE,
            save_conv_in: pf.qsa_gate,
            save_qkv: pf.x_norm,
            gdn_qkv,
            gdn_idx: gi as u32,
            desc: sb + scratch::MB_DESC,
            gdn_k_heads,
            _pad: 0,
        };
        self.push_k(KernelId::BGdnConvSilu, [gdn_qkv.div_ceil(256), 2, 1], [256, 1, 1], &conv_p, true)?;
        self.push_k(KernelId::BGdnConvSilu, [gdn_qkv.div_ceil(256), cap.div_ceil(64), 1], [256, 1, 1], &conv_p, true)
    }

    pub(super) fn record_pf_large_gdn_prep(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let wu_half = (cap as u64) * (gdn_v_heads as u64) * 256;
        let g_cum_need = (cap as u64) * (gdn_v_heads as u64) * 4;
        assert!(pf.qsa_gate_bytes >= wu_half * 2, "pf.qsa_gate too small for head-major BF16 W+U");
        assert!(pf.router_logits_bytes >= g_cum_need, "pf.router_logits too small for head-major g_cum");
        let w_out = pf.qsa_gate;
        let u_out = pf.qsa_gate + wu_half;
        self.push_k(
            KernelId::PGdnChunk64Prep,
            [gdn_v_heads, cap.div_ceil(64), 1],
            [128, 1, 1],
            &PPGdnChunk64Prep {
                w_out,
                u_out,
                g_cum: pf.router_logits,
                qkv: pf.x_norm,
                a_in: pf.a_buf,
                b_in: pf.b_buf,
                a_log: wb + l.attn[5],
                dt_bias: wb + l.attn[6],
                batch_ptr: bp,
                gdn_qkv,
                gdn_k_heads,
                gdn_v_heads,
            },
            true,
        )
    }

    pub(super) fn record_pf_large_gdn_recur(
        &mut self,
        hdr: &ModelHeader,
        gi: u64,
    ) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let wu_half = (cap as u64) * (gdn_v_heads as u64) * 256;
        assert!(pf.moe_act_bytes >= wu_half, "pf.moe_act too small for head-major BF16 O_inter");
        let w_out = pf.qsa_gate;
        let u_out = pf.qsa_gate + wu_half;
        let (recur_kid, recur_grid) = if gdn_v_heads <= 32 {
            (KernelId::PGdnChunk64Recur, [gdn_v_heads, 4, 1])
        } else {
            (KernelId::PGdnChunk64RecurV48, [gdn_v_heads, 3, 1])
        };
        self.push_k(
            recur_kid,
            recur_grid,
            [256, 1, 1],
            &PPGdnChunk64Recur {
                state_s: self.gdn_s_va + gi * self.gdn_layer_s_bytes,
                u_vnew: u_out,
                o_inter: pf.moe_act,
                w_in: w_out,
                qkv: pf.x_norm,
                g_cum: pf.router_logits,
                batch_ptr: bp,
                gdn_qkv,
                gdn_k_heads,
                gdn_v_heads,
                gdn_idx: gi as u32,
                desc: sb + scratch::MB_DESC,
            },
            true,
        )
    }

    pub(super) fn record_pf_large_gdn_out(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        need_i8: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let u_out = pf.qsa_gate + (cap as u64) * (gdn_v_heads as u64) * 256;
        let write_i8 = need_i8 || !self.gdn_nvfp4_enabled;
        self.push_k(
            KernelId::PGdnChunk64Out,
            [gdn_v_heads, cap.div_ceil(64), 1],
            [128, 1, 1],
            &PPGdnChunk64Out {
                out_i8: if write_i8 { pf.attn_mid_i8 } else { 0 },
                out_sc: if write_i8 { pf.attn_mid_sc } else { 0 },
                out_fp4: if self.gdn_nvfp4_enabled { pf.qkv } else { 0 },
                qkv: pf.x_norm,
                z: pf.z_buf,
                v_new: u_out,
                o_inter: pf.moe_act,
                g_cum: pf.router_logits,
                norm_w: wb + l.attn[7],
                batch_ptr: bp,
                gdn_qkv,
                gdn_k_heads,
                gdn_v_heads,
            },
            true,
        )
    }

    pub(super) fn record_pf_large_gdn_out_proj(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let pf = self.pf;
        let cap = pf.cap;
        let h = hdr.hidden_size;
        let gdn_v_dim = hdr.gdn_v_dim();
        let out_specs = lora.map(|lo| [(lo.a[4], lo.b[4], pf.res_hc, h, 2u32, pf.hc_inject)]);
        let has_out_lora = out_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        if self.gdn_nvfp4_enabled {
            self.push_pf_nvfp4(0, pf.res_hc, pf.hc_inject, wb + l.attn[8], pf.qkv, h, gdn_v_dim, 1, 4.0, cap, !has_out_lora)?;
        } else {
            self.push_tc_i8(0, pf.res_hc, pf.hc_inject, wb + l.attn[8], pf.attn_mid_i8, pf.attn_mid_sc, h, gdn_v_dim, 128, 0, 1, 1.0, cap, !has_out_lora)?;
        }
        if let Some(ref specs) = out_specs && has_out_lora {
            self.push_pf_lora_down_r16(pf.attn_mid_i8, pf.attn_mid_sc, gdn_v_dim, 128, specs, true)?;
            self.push_pf_lora_up_r16(specs, true)?;
        }
        Ok(())
    }

    pub(super) fn record_pf_large_gdn(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        gi: u64,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        self.record_pf_large_gdn_in_proj(hdr, l, lora)?;
        self.record_pf_large_gdn_conv(hdr, l, gi)?;
        self.record_pf_large_gdn_prep(hdr, l)?;
        self.record_pf_large_gdn_recur(hdr, gi)?;
        let need_i8 = lora.is_some_and(|lo| lo.a[4] != 0 && lo.b[4] != 0);
        self.record_pf_large_gdn_out(hdr, l, need_i8)?;
        self.record_pf_large_gdn_out_proj(hdr, l, lora)
    }

    pub(super) fn record_pf_large_qsa_qkv(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let pf = self.pf;
        let cap = pf.cap;
        let h = hdr.hidden_size;
        let q_dim = hdr.qsa_q_dim();
        let q_rows = q_dim * 2;
        let kv_rows = hdr.qsa_kv_dim();
        let qkv_specs = lora.map(|lo| [
            (lo.a[0], lo.b[0], pf.qkv, q_rows, 0u32, 0u64),
            (lo.a[1], lo.b[1], pf.a_buf, kv_rows, 0, 0),
            (lo.a[2], lo.b[2], pf.b_buf, kv_rows, 0, 0),
        ]);
        let has_qkv_lora = qkv_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        self.push_tc_i8(pf.qkv, 0, 0, wb + l.attn[0], pf.cur_i8, pf.cur_sc, q_rows, h, h, 0, 0, 1.0, cap, false)?;
        self.push_tc_i8(pf.a_buf, 0, 0, wb + l.attn[1], pf.cur_i8, pf.cur_sc, kv_rows, h, h, 0, 0, 1.0, cap, false)?;
        self.push_tc_i8(pf.b_buf, 0, 0, wb + l.attn[2], pf.cur_i8, pf.cur_sc, kv_rows, h, h, 0, 0, 1.0, cap, !has_qkv_lora)?;
        if let Some(ref specs) = qkv_specs && has_qkv_lora {
            self.push_pf_lora_down_r16(pf.cur, 0, h, 0, specs, true)?;
            self.push_pf_lora_up_r16(specs, true)?;
        }
        Ok(())
    }

    pub(super) fn record_pf_large_qsa_rope_kv(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        qi: u64,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let q_heads = hdr.num_attn_heads;
        let kv_heads = hdr.num_kv_heads;
        let max_blocks = self.kv_max_blocks;
        let layer_bt_va = self.active_slots[0].block_table_va
            + qi * (kv_heads as u64) * (max_blocks as u64) * 4;
        // Pass gate_out=0 to skip the 100.6 MB gate copy; PQsaGqaPrefill reads gate directly from pf.qkv!
        self.push_k(
            KernelId::BQsaQkRopeCache,
            [q_heads + kv_heads, cap, 1],
            [256, 1, 1],
            &PBQsaQkRopeCache {
                q_out: pf.z_buf,
                gate_out: 0,
                q_gate_raw: pf.qkv,
                k_raw: pf.a_buf,
                v_raw: pf.b_buf,
                q_norm_w: wb + l.attn[4],
                k_norm_w: wb + l.attn[5],
                kv_pool: self.kv_pool_va,
                block_table: layer_bt_va,
                pos_ptr: sb + scratch::SCALAR_POS,
                max_blocks,
                q_heads: q_heads | ((qi as u32) << 8),
                batch_ptr: bp,
                rope_delta_ptr: sb + scratch::SCALAR_ROPE_DELTA,
                mrope_pos: sb + scratch::MROPE_POS,
                mrope_mode_ptr: sb + scratch::SCALAR_MROPE_MODE,
                desc: sb + scratch::MB_DESC,
            },
            true,
        )
    }

    pub(super) fn record_pf_large_qsa_flash(
        &mut self,
        hdr: &ModelHeader,
        qi: u64,
    ) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let q_heads = hdr.num_attn_heads;
        let kv_heads = hdr.num_kv_heads;
        let max_blocks = self.kv_max_blocks;
        let layer_bt_va = self.active_slots[0].block_table_va
            + qi * (kv_heads as u64) * (max_blocks as u64) * 4;
        let q_per_kv = hdr.qsa_q_per_kv();
        let q_total = cap * q_per_kv;
        // Reuse dead `pf.qsa_gate` (`gate_out=0`, gate is read directly from `pf.qkv`) as the
        // Split-K partial buffer: `partial_slots * 1024 B` O + `partial_slots * 8 B` (m, l).
        let max_splits_cap: u32 = 16;
        let partial_slots: u32 = (pf.qsa_gate_bytes / 1032).min(u32::MAX as u64) as u32;
        self.push_k(
            KernelId::PQsaGqaPrefill,
            [kv_heads, q_total.div_ceil(64), max_splits_cap],
            [256, 1, 1],
            &PPQsaGqaPrefill {
                attn_out_i8: pf.attn_mid_i8,
                attn_out_sc: pf.attn_mid_sc,
                q: pf.z_buf,
                gate: pf.qkv,
                kv_pool: self.kv_pool_va,
                block_table: layer_bt_va,
                pos_ptr: sb + scratch::SCALAR_POS,
                batch_ptr: bp,
                max_blocks,
                q_heads,
                q_per_kv,
                qsa_idx: qi as u32,
                desc: sb + scratch::MB_DESC,
                kv_token_bytes: self.kv_token_bytes,
                gate_interleaved: 1,
                partial_buf: pf.qsa_gate,
                partial_slots,
                max_splits_cap,
            },
            true,
        )?;
        self.push_k(
            KernelId::PQsaGqaPrefillReduce,
            [q_heads, cap, 1],
            [256, 1, 1],
            &PPQsaGqaPrefillReduce {
                attn_out_i8: pf.attn_mid_i8,
                attn_out_sc: pf.attn_mid_sc,
                partial_buf: pf.qsa_gate,
                gate: pf.qkv,
                pos_ptr: sb + scratch::SCALAR_POS,
                batch_ptr: bp,
                q_heads,
                q_per_kv,
                partial_slots,
                max_splits_cap,
                gate_interleaved: 1,
                _pad: 0,
            },
            true,
        )
    }

    pub(super) fn record_pf_large_qsa_o(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let pf = self.pf;
        let cap = pf.cap;
        let h = hdr.hidden_size;
        let q_dim = hdr.qsa_q_dim();
        let o_specs = lora.map(|lo| [(lo.a[4], lo.b[4], pf.res_hc, h, 2u32, pf.hc_inject)]);
        let has_o_lora = o_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        self.push_tc_i8(0, pf.res_hc, pf.hc_inject, wb + l.attn[3], pf.attn_mid_i8, pf.attn_mid_sc, h, q_dim, 256, 0, 1, 1.0, cap, !has_o_lora)?;
        if let Some(ref specs) = o_specs && has_o_lora {
            self.push_pf_lora_down_r16(pf.attn_mid_i8, pf.attn_mid_sc, q_dim, 256, specs, true)?;
            self.push_pf_lora_up_r16(specs, true)?;
        }
        Ok(())
    }

    pub(super) fn record_pf_large_qsa(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        qi: u64,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        self.record_pf_large_qsa_qkv(hdr, l, lora)?;
        self.record_pf_large_qsa_rope_kv(hdr, l, qi)?;
        self.record_pf_large_qsa_flash(hdr, qi)?;
        self.record_pf_large_qsa_o(hdr, l, lora)
    }

    pub(super) fn record_pf_large_moe(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let h = hdr.hidden_size;
        let num_experts = hdr.num_experts;
        let top_k = hdr.num_experts_per_tok;
        let moe_inter = hdr.moe_intermediate_size;
        let shared_inter = hdr.shared_intermediate_size;
        let moe_in_specs = lora.map(|lo| [
            (lo.a[5], lo.b[5], pf.router_logits, num_experts, 0u32, 0u64),
            (lo.a[6], lo.b[6], pf.z_buf, shared_inter, 0, 0),
            (lo.a[7], lo.b[7], pf.qsa_gate, shared_inter, 0, 0),
        ]);
        let has_moe_in_lora = moe_in_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        self.push_tc_bf16(pf.router_logits, wb + l.router, pf.cur, num_experts, h, 0, 1.0, cap, false)?;
        self.push_tc_i8(pf.z_buf, 0, 0, wb + l.shared_gate_proj, pf.cur_i8, pf.cur_sc, shared_inter, h, h, 0, 0, 1.0, cap, false)?;
        self.push_tc_i8(pf.qsa_gate, 0, 0, wb + l.shared_up_proj, pf.cur_i8, pf.cur_sc, shared_inter, h, h, 0, 0, 1.0, cap, false)?;
        self.push_tc_bf16(pf.attn_mid_sc, wb + l.shared_expert_gate, pf.cur, 1, h, 3, 1.0, cap, !has_moe_in_lora)?;
        if let Some(ref specs) = moe_in_specs && has_moe_in_lora {
            self.push_pf_lora_down_r16(pf.cur, 0, h, 0, specs, true)?;
            self.push_pf_lora_up_r16(specs, true)?;
        }
        self.push_k(
            KernelId::BMoeRouterTopk8,
            [cap, 1, 1],
            [256, 1, 1],
            &PBMoeRouterTopk8 {
                top_ids: pf.top_ids,
                top_weights: pf.top_weights,
                logits: pf.router_logits,
                batch_ptr: bp,
                num_experts,
                top_k,
            },
            false,
        )?;
        self.push_k(
            KernelId::DfSwigluQuant,
            [cap, 1, 1],
            [256, 1, 1],
            &PDfSwigluQuant {
                h_i8: pf.attn_mid_i8,
                h_sc: pf.a_buf,
                gate: pf.z_buf,
                up: pf.qsa_gate,
                df_inter: shared_inter,
                _pad: 0,
                batch_ptr: bp,
            },
            true,
        )?;
        self.push_k(
            KernelId::PMoeGroupCsr,
            [1, 1, 1],
            [512, 1, 1],
            &PPMoeGroupCsr {
                exp_offsets: pf.exp_offsets,
                active_ids: pf.active_ids,
                active_cnt: pf.active_cnt,
                exp_pairs: pf.exp_pairs,
                top_ids: pf.top_ids,
                batch_ptr: bp,
                num_experts,
                top_k,
            },
            false,
        )?;
        let sh_down_specs = lora.map(|lo| [(lo.a[8], lo.b[8], pf.sh_out, h, 0u32, 0u64)]);
        let has_sh_down_lora = sh_down_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        self.push_tc_i8(pf.sh_out, 0, 0, wb + l.shared_down_proj, pf.attn_mid_i8, pf.a_buf, h, shared_inter, shared_inter, 0, 0, 1.0, cap, !has_sh_down_lora)?;
        if let Some(ref specs) = sh_down_specs && has_sh_down_lora {
            self.push_pf_lora_down_r16(pf.attn_mid_i8, pf.a_buf, shared_inter, shared_inter, specs, true)?;
            self.push_pf_lora_up_r16(specs, true)?;
        }
        self.push_k(
            KernelId::PMoeNvfp4GateUp,
            [moe_inter / 64, 256, 1],
            [128, 1, 1],
            &PPMoeNvfp4GateUp {
                act_out_h16: pf.moe_act,
                gate_base: wb + l.exp_gate_base,
                up_base: wb + l.exp_up_base,
                x_h16: pf.moe_x_h16,
                exp_offsets: pf.exp_offsets,
                active_ids: pf.active_ids,
                active_cnt: pf.active_cnt,
                exp_pairs: pf.exp_pairs,
                hidden_size: h,
                moe_inter,
                num_experts,
                top_k,
            },
            true,
        )?;
        self.push_k(
            KernelId::PMoeNvfp4DownAcc,
            [h / 64, 256, 1],
            [128, 1, 1],
            &PPMoeNvfp4DownAcc {
                moe_acc: pf.moe_acc,
                down_base: wb + l.exp_down_base,
                act_in_h16: pf.moe_act,
                top_weights: pf.top_weights,
                exp_offsets: pf.exp_offsets,
                active_ids: pf.active_ids,
                active_cnt: pf.active_cnt,
                exp_pairs: pf.exp_pairs,
                hidden_size: h,
                moe_inter,
                num_experts,
                top_k,
            },
            true,
        )?;
        self.push_k(
            KernelId::PMoeAddHc,
            [h.div_ceil(256), cap, 1],
            [256, 1, 1],
            &PPMoeAddHc {
                res_hc: pf.res_hc,
                moe_acc: pf.moe_acc,
                sh_out: pf.sh_out,
                sh_scalar: pf.attn_mid_sc,
                inject: pf.hc_inject,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_pf_large_layer(
        &mut self,
        hdr: &ModelHeader,
        li: usize,
        is_final_pass: bool,
        lora: Option<&LoopLayerLoraOffsets>,
        gdn_idx: &mut u64,
        qsa_idx: &mut u64,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let inv_sqrt_h = inv_sqrt_f32(h as f32);
        let l = &hdr.layers[li];

        if li as u32 == hdr.ple_layer_idx {
            self.push_tc_bf16(pf.qkv, wb + hdr.ple_key_proj, pf.ple_emb, hc_dim, h, 0, 1.0, cap, false)?;
            self.push_tc_bf16(pf.cur, wb + hdr.ple_value_proj, pf.ple_emb, h, h, 0, 1.0, cap, true)?;
            self.push_k(
                KernelId::MbPleFused,
                [4, 1, 1],
                [256, 1, 1],
                &PMbPleFused {
                    res_hc: pf.res_hc,
                    ple_k_raw: pf.qkv,
                    ple_v: pf.cur,
                    norm_key: wb + hdr.ple_norm_key,
                    norm_query: wb + hdr.ple_norm_query,
                    norm_conv: wb + hdr.ple_norm_conv,
                    conv_w: wb + hdr.ple_conv1d,
                    desc: sb + scratch::MB_DESC,
                    conv_backup: 0,
                    ple_gvn_save: 0,
                    hidden_size: h,
                    inv_sqrt_h,
                },
                true,
            )?;
        }

        self.record_pf_large_hc(
            hdr,
            wb + l.attn_hc_norm,
            wb + l.attn_hc_down,
            wb + l.attn_hc_up,
            wb + l.attn_hc_inject,
            if !hdr.is_full_attn(li) && self.gdn_nvfp4_enabled { pf.moe_x_h16 } else { 0 },
        )?;
        self.maybe_record_tap(hdr, li, is_final_pass, false, pf.df_taps, pf.cur, bp, cap)?;

        if !hdr.is_full_attn(li) {
            let gi = *gdn_idx;
            *gdn_idx += 1;
            self.record_pf_large_gdn(hdr, l, gi, lora)?;
        } else {
            let qi = *qsa_idx;
            *qsa_idx += 1;
            self.record_pf_large_qsa(hdr, l, qi, lora)?;
        }

        // MLP HC + MoE + Shared Expert
        self.record_pf_large_hc(
            hdr,
            wb + l.mlp_hc_norm,
            wb + l.mlp_hc_down,
            wb + l.mlp_hc_up,
            wb + l.mlp_hc_inject,
            pf.moe_x_h16,
        )?;
        self.record_pf_large_moe(hdr, l, lora)?;

        self.maybe_record_tap(hdr, li, is_final_pass, true, pf.df_taps, pf.res_hc, bp, cap)
    }

    fn record_pf_large_body(&mut self, hdr: &ModelHeader, depth: usize) -> Result<GraphSlice, ExecError> {
        let bp = self.scratch_va + scratch::SCALAR_BATCH;
        let h = hdr.hidden_size;
        let num_layers = hdr.num_layers as usize;
        let pf = self.pf;
        let cap = pf.cap;
        let core_start = if depth > 1 { hdr.loop_adapter.core_start as usize } else { 0 };
        let core_end = if depth > 1 {
            (hdr.loop_adapter.core_end as usize).min(num_layers)
        } else {
            num_layers
        };

        let pf_start = self.begin_pdl_slice();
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
        let mut pg = 0u64;
        let mut pq = 0u64;
        for li in 0..core_start {
            self.record_pf_large_layer(hdr, li, true, None, &mut pg, &mut pq)?;
        }
        if depth > 1 {
            self.record_loop_copy_hc(hdr, pf.loop_anchor, pf.res_hc, bp, cap)?;
        }
        for pass in 0..depth {
            if pass > 0 {
                self.record_pf_large_workspace_entry(hdr, pass - 1)?;
            }
            let is_final = pass + 1 == depth;
            for li in core_start..core_end {
                if pass > 0
                    && let Some(m_idx) = Self::mixer_slot_for_layer(hdr, li)
                {
                    self.record_pf_large_mixer(hdr, pass - 1, m_idx)?;
                }
                let lora = if pass > 0 { Self::lora_for_core(hdr, li) } else { None };
                self.record_pf_large_layer(hdr, li, is_final, lora, &mut pg, &mut pq)?;
            }
            if pass + 1 < depth {
                self.record_loop_copy_norm_hc(hdr, pf.loop_s_prev, pf.res_hc, bp, cap)?;
            }
        }
        for li in core_end..num_layers {
            let lora = if depth > 1 { Self::lora_for_coda(hdr, li) } else { None };
            self.record_pf_large_layer(hdr, li, true, lora, &mut pg, &mut pq)?;
        }
        self.end_pdl_slice(pf_start)
    }

    /// Record `pf_large_body` (looped or T=1, PDL ON), optional `pf_large_body_t1` (dual T=1, PDL ON),
    /// and optional `pf_large_df_commit` (PDL OFF).
    pub(super) fn record_pf_large_graphs(
        &mut self,
        hdr: &ModelHeader,
        df: DfConfig,
        loop_depth: usize,
        dual_t1: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let pf = self.pf;
        let cap = pf.cap;

        self.pf_large_body = self.record_pf_large_body(hdr, loop_depth)?;
        if dual_t1 {
            self.pf_large_body_t1 = self.record_pf_large_body(hdr, 1)?;
        }

        if self.df_enabled {
            let dfh = &hdr.dflash2;
            let pdc_start = self.rt.begin_chained_graph_slice();
            // Reuse pf.qkv as taps_i8, pf.a_buf as taps_sc, pf.z_buf as ctx_f32, pf.qsa_gate as ctx_i8, pf.b_buf as ctx_sc
            self.push_b_quant_i8_bp(pf.qkv, pf.a_buf, pf.df_taps, df.taps_dim, bp, cap, true)?;
            self.push_tc_i8(pf.z_buf, 0, 0, wb + dfh.fc, pf.qkv, pf.a_buf, df.h, df.taps_dim, df.taps_dim, 0, 0, 1.0, cap, true)?;
            self.push_k(
                KernelId::DfRmsNormQuant,
                [cap, 1, 1],
                [256, 1, 1],
                &PDfRmsNormQuant {
                    y_f32: 0,
                    y_i8: pf.qsa_gate,
                    y_sc: pf.b_buf,
                    src: pf.z_buf,
                    w_bf16: wb + dfh.hidden_norm,
                    row_offset: 0,
                    hidden_size: df.h,
                    batch_ptr: bp,
                },
                true,
            )?;
            for dl in 0..DF2_NUM_LAYERS {
                let dlo = &dfh.layers[dl];
                let kr = self.df_k_ring_va + (dl as u64) * self.df_ring_layer_stride;
                let vr = self.df_v_ring_va + (dl as u64) * self.df_ring_layer_stride;
                // Reuse pf.x_norm as k_raw, pf.res_hc as v_raw (all layers done!)
                self.push_tc_i8(pf.x_norm, 0, 0, wb + dlo.k_proj, pf.qsa_gate, pf.b_buf, df.kv_dim, df.h, df.h, 0, 0, 1.0, cap, false)?;
                self.push_tc_i8(pf.res_hc, 0, 0, wb + dlo.v_proj, pf.qsa_gate, pf.b_buf, df.kv_dim, df.h, df.h, 0, 0, 1.0, cap, true)?;
                self.push_k(
                    KernelId::DfQkRopeRing,
                    [df.kv_heads, cap, 1],
                    [128, 1, 1],
                    &PDfQkRopeRing {
                        q_out: 0,
                        k_ring: kr,
                        v_ring: vr,
                        q_in: 0,
                        k_in: pf.x_norm,
                        v_in: pf.res_hc,
                        q_norm_w: wb + dlo.q_norm,
                        k_norm_w: wb + dlo.k_norm,
                        pos_ptr: sb + scratch::SCALAR_POS,
                        batch_ptr: bp,
                        has_q: 0,
                        df_q_heads: df.q_heads,
                        df_kv_heads: df.kv_heads,
                        rope_inv_step: df.rope_inv_step,
                        desc: sb + scratch::MB_DESC,
                        df_layer_idx: dl as u32,
                        df_ring_layer_stride: self.df_ring_layer_stride as u32,
                    },
                    true,
                )?;
            }
            self.pf_large_df_commit = self.rt.end_chained_graph_slice(pdc_start)?;
        }
        Ok(())
    }

    /// Stage a slice of `(embed, ple)` BF16 token pairs into the large Tensor Core prefill arena.
    pub fn stage_pf_pairs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_off: u32,
        tok_count: u32,
        pairs_bytes: &[u8],
    ) -> Result<(), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        if !self.graph_ready || self.pf.cap == 0 || tok_off.saturating_add(tok_count) > self.pf.cap {
            return Err(ExecError::MissingStaticInfo);
        }
        let pair_sz = hdr.pair_bytes();
        let byte_len = (tok_count as usize) * pair_sz;
        if pairs_bytes.len() < byte_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        let dst = self.pf.pairs_bf16 + (tok_off as u64) * (pair_sz as u64);
        self.rt.upload_vram_dma(bar0, bar1, dst, &pairs_bytes[..byte_len])
    }

    /// Execute one large-batch (`<= pf.cap`) Tensor Core prefill pass + optional DFlash2 ring commit
    /// on any active batch slot `slot_id` (`0..num_active_slots`).
    pub fn exec_pf_large(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<u64, ExecError> {
        let sid = slot_id as usize;
        let mrope_active = if sid == 0 {
            core::mem::take(&mut self.mrope_active)
        } else {
            false
        };
        if !self.graph_ready
            || self.pf.cap == 0
            || tok_count == 0
            || tok_count > self.pf.cap
            || sid >= self.num_active_slots
            || !self.active_slots[sid].allocated
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let sl = self.active_slots[sid];
        let sl_pos = if sid == 0 { self.pos } else { sl.pos };
        let sl_rope_delta = if sid == 0 { self.rope_delta } else { sl.rope_delta };
        let sl_inv_temp = if sid == 0 { self.inv_temp } else { sl.inv_temp };
        let sl_use_t1 = if sid == 0 { self.active_use_t1 } else { sl.use_t1 };
        if sl_pos.saturating_add(tok_count) > sl.max_seq {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.ensure_slot_kv_writable(bar0, bar1, sid, sl_pos, tok_count, sl_use_t1)?;
        let mut desc = MbBatchDesc {
            batch_size: 1,
            tokens_per_lane: tok_count,
            verify_mode: 0,
            ..Default::default()
        };
        let mut sl_desc = sl;
        sl_desc.pos = sl_pos;
        sl_desc.rope_delta = sl_rope_delta;
        sl_desc.fill_mb_lane(&mut desc, 0, tok_count, self.kv_pool_va);

        let mrope_mode = if mrope_active { 1u32 } else { 0u32 };
        let pkt = Self::make_scalar_pkt_rope(
            sl_pos,
            sl_inv_temp,
            0,
            tok_count,
            0,
            0,
            tok_count,
            0,
            sl_rope_delta,
            mrope_mode,
        );
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::MB_DESC, param_bytes(&desc)),
            ],
        )?;
        let body = if self.has_dual_t1 && sl_use_t1 {
            self.pf_large_body_t1
        } else {
            self.pf_large_body
        };
        let dt = if self.df_enabled && !skip_df_commit {
            self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[body, self.pf_large_df_commit],
                4_000_000_000,
            )?
        } else {
            self.rt.submit_slices_and_wait(bar0, bar1, &[body], 4_000_000_000)?
        };
        self.active_slots[sid].pos = sl_pos + tok_count;
        if sid == 0 {
            self.pos = sl_pos + tok_count;
        }
        Ok(dt)
    }
}
