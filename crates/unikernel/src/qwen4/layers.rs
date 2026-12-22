//! Transformer layer, loop-adapter, body-slice, and head graph recording for [`Qwen4Engine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use inference::ipc::{MAX_BATCH_SLOTS, PREFILL_MAX_BATCH};
use inference::qwen4::format::{
    LOOP_MAX_LORA_SLOTS, LayerOffsets, LoopLayerLoraOffsets, ModelHeader,
};
use inference::qwen4::kernels::{
    KernelId, PBArgmaxS2, PBBf16GemmHcCombine, PBGdnConvSilu, PBGdnDeltaRule, PBGdnInProj,
    PBHcDownInject, PBHcNorm, PBHcUpMix, PBInitResHc, PBMoeNvfp4DownHc, PBMoeNvfp4GateUp,
    PBMoeRouterTopk8, PBPleFused, PBQsaGqaPrefill, PBQsaQkRopeCache, PBQsaQkvProj,
    PBSharedGateUpSilu, PBTapCopy, PBf16MatvecHcCombine, PBf16ToF32, PGdnConvSilu, PGdnDeltaRule,
    PGdnInProj, PHcDownInject, PHcNorm, PHcUpMix, PHiDraftTopk24, PInitResHc, PLoopCopyHc,
    PLoopEntryFinish, PLoopEntryPrep, PLoopMixerFinish, PLoopMixerStage1, PLoopMixerStage2,
    PLoraDownR16, PLoraUpAddR16, PMbArgmaxS1, PMbGdnConvSilu, PMbGdnDeltaRule, PMbPleFused,
    PMbQsaGqaDecode, PMbQsaQkRopeCache, PMoeNvfp4DownHc, PMoeNvfp4GateUp, PMoeRouterTopk8,
    PPMoeAddHc, PPMoeGroupCsr, PPleFused, PQsaGqaDecode, PQsaHiDraftScore, PQsaQkRopeCache,
    PQsaQkvProj, PSampleStage1, PSampleStage2, PSharedGateUpSilu, df, scratch,
};

use super::{Qwen4Engine, inv_sqrt_f32};

#[derive(Clone, Copy)]
pub(super) enum BodyKind {
    Decode,
    Prefill,
    MultiBatch,
}

#[derive(Clone, Copy)]
pub(super) enum BatchLayerKind {
    Prefill,
    MultiBatch,
}

impl Qwen4Engine {
    pub(super) fn record_hc_block(
        &mut self,
        hdr: &ModelHeader,
        w_norm: u64,
        w_down: u64,
        w_up: u64,
        w_inject: Option<u64>,
    ) -> Result<(), ExecError> {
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
        )
    }

    #[inline]
    pub(super) fn has_any_lora(specs: &[(u64, u64, u64, u32, u32, u64)]) -> bool {
        specs.iter().any(|&(wa, wb_off, _, _, _, _)| wa != 0 && wb_off != 0)
    }

    /// Dispatch a single fused multi-target rank-16 BF16 LoRA down-projection QMD for up to 4
    /// adapters sharing `(x_ptr, x_sc, k, sc_group_size)`. Returns `true` if a QMD was emitted.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_lora_down_multi_r16_at(
        &mut self,
        z_base: u64,
        z_slot_stride: u64,
        x_ptr: u64,
        x_sc: u64,
        k: u32,
        sc_group_size: u32,
        batch_ptr: u64,
        max_b: u32,
        specs: &[(u64, u64, u64, u32, u32, u64)],
        wait_after: bool,
    ) -> Result<bool, ExecError> {
        let wb = self.weights_va;
        let mut w_a = [0u64; 4];
        let mut cnt = 0usize;
        for &(wa, wb_off, _, _, _, _) in specs {
            if wa != 0 && wb_off != 0 {
                w_a[cnt] = wb + wa;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return Ok(false);
        }
        let (kid, grid) = if max_b >= 64 {
            (KernelId::TcLoraDownR16, [1, max_b.div_ceil(64), 1])
        } else {
            (KernelId::LoraDownR16, [16, max_b, 1])
        };
        self.push_k(
            kid,
            grid,
            [256, 1, 1],
            &PLoraDownR16 {
                z_base,
                x_ptr,
                x_sc,
                w_a,
                batch_ptr,
                z_slot_stride,
                k,
                sc_group_size,
                count: cnt as u32,
                _pad: 0,
            },
            wait_after,
        )?;
        Ok(true)
    }

    /// Dispatch a single fused multi-target rank-16 BF16 LoRA up-projection QMD for up to 4
    /// adapters sharing `mode` and `hc_inj`. Returns `true` if a QMD was emitted.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_lora_up_multi_r16_at(
        &mut self,
        z_base: u64,
        z_slot_stride: u64,
        batch_ptr: u64,
        max_b: u32,
        specs: &[(u64, u64, u64, u32, u32, u64)],
        wait_after: bool,
    ) -> Result<bool, ExecError> {
        let wb = self.weights_va;
        let mut out = [0u64; 4];
        let mut w_b = [0u64; 4];
        let mut n = [0u32; 4];
        let mut mode = 0u32;
        let mut hc_inj = 0u64;
        let mut total_tiles = 0u32;
        let mut cnt = 0usize;
        let use_tc = max_b >= 64;
        for &(wa, wb_off, out_va, rows, m, inj) in specs {
            if wa != 0 && wb_off != 0 {
                out[cnt] = out_va;
                w_b[cnt] = wb + wb_off;
                n[cnt] = rows;
                mode = m;
                hc_inj = inj;
                total_tiles += if use_tc { rows.div_ceil(64) } else { rows.div_ceil(256) };
                cnt += 1;
            }
        }
        if cnt == 0 {
            return Ok(false);
        }
        let (kid, grid) = if use_tc {
            (KernelId::TcLoraUpAddR16, [total_tiles, max_b.div_ceil(64), 1])
        } else {
            (KernelId::LoraUpAddR16, [total_tiles, max_b, 1])
        };
        self.push_k(
            kid,
            grid,
            [256, 1, 1],
            &PLoraUpAddR16 {
                out,
                w_b,
                z_base,
                hc_inj,
                batch_ptr,
                z_slot_stride,
                n,
                mode,
                count: cnt as u32,
            },
            wait_after,
        )?;
        Ok(true)
    }

    /// Dispatch a fused multi-target rank-16 BF16 LoRA down + up pair (2 QMDs total for up to 4 adapters).
    #[allow(clippy::too_many_arguments)]
    fn push_lora_group_r16(
        &mut self,
        x_ptr: u64,
        x_sc: u64,
        k: u32,
        sc_group_size: u32,
        batch_ptr: u64,
        max_b: u32,
        specs: &[(u64, u64, u64, u32, u32, u64)],
    ) -> Result<(), ExecError> {
        let z_base = self.scratch_va + scratch::LORA_Z;
        if self.push_lora_down_multi_r16_at(z_base, 2048, x_ptr, x_sc, k, sc_group_size, batch_ptr, max_b, specs, true)? {
            self.push_lora_up_multi_r16_at(z_base, 2048, batch_ptr, max_b, specs, true)?;
        }
        Ok(())
    }

    fn record_gdn_attn(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        gdn_idx: u64,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let h = hdr.hidden_size;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_v_dim = hdr.gdn_v_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;
        let total_in_rows = gdn_qkv + gdn_v_dim + 2 * gdn_v_heads;
        let in_specs = lora.map(|lo| [
            (lo.a[0], lo.b[0], sb + scratch::QKV, gdn_qkv, 0u32, 0u64),
            (lo.a[1], lo.b[1], sb + scratch::Z_BUF, gdn_v_dim, 0, 0),
            (lo.a[2], lo.b[2], sb + scratch::A_BUF, gdn_v_heads, 0, 0),
            (lo.a[3], lo.b[3], sb + scratch::B_BUF, gdn_v_heads, 0, 0),
        ]);
        let has_in_lora = in_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        self.push_k(
            if self.gdn_nvfp4_enabled { KernelId::GdnInProjNvfp4 } else { KernelId::GdnInProj },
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
            !has_in_lora,
        )?;
        if let Some(ref specs) = in_specs && has_in_lora {
            self.push_lora_down_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::CUR, 0, h, 0, sb + scratch::SCALAR_ONE, 1, specs, true)?;
            self.push_lora_up_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::SCALAR_ONE, 1, specs, true)?;
        }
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
        let out_specs = lora.map(|lo| [(lo.a[4], lo.b[4], sb + scratch::RES_HC, h, 2u32, sb + scratch::HC_INJECT)]);
        let has_out_lora = out_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        self.push_k(
            if self.gdn_nvfp4_enabled { KernelId::GdnOutProjNvfp4Hc } else { KernelId::Bf16MatvecHcCombine },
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
            !has_out_lora,
        )?;
        if let Some(ref specs) = out_specs && has_out_lora {
            self.push_lora_down_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::ATTN_MID_I8, sb + scratch::ATTN_MID_SC, gdn_v_dim, 128, sb + scratch::SCALAR_ONE, 1, specs, true)?;
            self.push_lora_up_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::SCALAR_ONE, 1, specs, true)?;
        }
        Ok(())
    }

    fn record_qsa_attn(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        qsa_idx: u64,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let h = hdr.hidden_size;
        let q_heads = hdr.num_attn_heads;
        let kv_heads = hdr.num_kv_heads;
        let q_dim = hdr.qsa_q_dim();
        let q_rows = q_dim * 2;
        let kv_rows = hdr.qsa_kv_dim();
        let max_blocks = self.kv_max_blocks;
        let layer_bt_va = self.active_slots[0].block_table_va
            + qsa_idx * (kv_heads as u64) * (max_blocks as u64) * 4;

        let qkv_specs = lora.map(|lo| [
            (lo.a[0], lo.b[0], sb + scratch::QKV, q_rows, 0u32, 0u64),
            (lo.a[1], lo.b[1], sb + scratch::QSA_K_RAW, kv_rows, 0, 0),
            (lo.a[2], lo.b[2], sb + scratch::QSA_V_RAW, kv_rows, 0, 0),
        ]);
        let has_qkv_lora = qkv_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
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
            !has_qkv_lora,
        )?;
        if let Some(ref specs) = qkv_specs && has_qkv_lora {
            self.push_lora_down_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::CUR, 0, h, 0, sb + scratch::SCALAR_ONE, 1, specs, true)?;
            self.push_lora_up_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::SCALAR_ONE, 1, specs, true)?;
        }
        self.push_k(
            KernelId::QsaQkRopeCache,
            [q_heads + kv_heads, 1, 1],
            [256, 1, 1],
            &PQsaQkRopeCache {
                q_out: sb + scratch::Z_BUF,
                gate_out: sb + scratch::QSA_GATE,
                kv_pool: self.kv_pool_va,
                block_table: layer_bt_va,
                q_gate_raw: sb + scratch::QKV,
                k_raw: sb + scratch::QSA_K_RAW,
                v_raw: sb + scratch::QSA_V_RAW,
                q_norm_w: wb + l.attn[4],
                k_norm_w: wb + l.attn[5],
                pos_ptr: sb + scratch::SCALAR_POS,
                max_blocks,
                q_heads,
                rope_delta_ptr: sb + scratch::SCALAR_ROPE_DELTA,
            },
            true,
        )?;
        self.push_k(
            KernelId::BQsaGqaPrefill,
            [kv_heads, 1, 96],
            [256, 1, 1],
            &PBQsaGqaPrefill {
                partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                q: sb + scratch::Z_BUF,
                kv_pool: self.kv_pool_va,
                block_table: layer_bt_va,
                pos_ptr: sb + scratch::SCALAR_POS,
                batch_ptr: sb + scratch::SCALAR_ONE,
                max_blocks,
                q_heads,
                q_per_kv: hdr.qsa_q_per_kv(),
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
                partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                gate: sb + scratch::QSA_GATE,
                pos_ptr: sb + scratch::SCALAR_POS,
                batch_ptr: sb + scratch::SCALAR_ONE,
                q_heads,
            },
            true,
        )?;
        let o_specs = lora.map(|lo| [(lo.a[4], lo.b[4], sb + scratch::RES_HC, h, 2u32, sb + scratch::HC_INJECT)]);
        let has_o_lora = o_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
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
            !has_o_lora,
        )?;
        if let Some(ref specs) = o_specs && has_o_lora {
            self.push_lora_down_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::ATTN_MID_I8, sb + scratch::ATTN_MID_SC, q_dim, 256, sb + scratch::SCALAR_ONE, 1, specs, true)?;
            self.push_lora_up_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::SCALAR_ONE, 1, specs, true)?;
        }
        Ok(())
    }

    fn record_moe_block(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let h = hdr.hidden_size;
        let num_experts = hdr.num_experts;
        let top_k = hdr.num_experts_per_tok;
        let moe_inter = hdr.moe_intermediate_size;
        let shared_inter = hdr.shared_intermediate_size;

        let mut lora_sh_gate = 0u64;
        let mut lora_sh_up = 0u64;
        if let Some(lo) = lora {
            if lo.a[6] != 0 && lo.b[6] != 0 {
                lora_sh_gate = sb + scratch::LORA_SH_GATE;
            }
            if lo.a[7] != 0 && lo.b[7] != 0 {
                lora_sh_up = sb + scratch::LORA_SH_UP;
            }
            self.push_lora_group_r16(
                sb + scratch::CUR,
                0,
                h,
                0,
                sb + scratch::SCALAR_ONE,
                1,
                &[
                    (lo.a[6], lo.b[6], sb + scratch::LORA_SH_GATE, shared_inter, 1, 0),
                    (lo.a[7], lo.b[7], sb + scratch::LORA_SH_UP, shared_inter, 1, 0),
                ],
            )?;
        }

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
                lora_gate: lora_sh_gate,
                lora_up: lora_sh_up,
            },
            true,
        )?;
        if let Some(lo) = lora {
            self.push_lora_group_r16(
                sb + scratch::CUR,
                0,
                h,
                0,
                sb + scratch::SCALAR_ONE,
                1,
                &[(lo.a[5], lo.b[5], sb + scratch::ROUTER_LOGITS, num_experts, 0, 0)],
            )?;
        }

        // 2. Top-K router selection, shared INT8 down projection & sh_down LoRA down run concurrently!
        let sh_down_specs = lora.map(|lo| [(lo.a[8], lo.b[8], sb + scratch::SH_OUT, h, 0u32, 0u64)]);
        let has_sh_down_lora = sh_down_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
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
            !has_sh_down_lora,
        )?;
        if let Some(ref specs) = sh_down_specs && has_sh_down_lora {
            self.push_lora_down_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::SH_MID_I8, sb + scratch::SH_MID_SC, shared_inter, 16, sb + scratch::SCALAR_ONE, 1, specs, true)?;
            self.push_lora_up_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::SCALAR_ONE, 1, specs, true)?;
        }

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
        )
    }

    pub(super) fn record_b_hc_block(
        &mut self,
        hdr: &ModelHeader,
        w_norm: u64,
        w_down: u64,
        w_up: u64,
        w_inject: Option<u64>,
        moe_x_fp4: u64,
    ) -> Result<(), ExecError> {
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
                moe_x_fp4,
            },
            true,
        )
    }

    fn push_b_gdn_in_proj(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_v_dim = hdr.gdn_v_dim();
        let gdn_v_heads = hdr.linear_num_v_heads;
        let total_in_rows = gdn_qkv + gdn_v_dim + 2 * gdn_v_heads;
        let in_specs = lora.map(|lo| [
            (lo.a[0], lo.b[0], sb + scratch::B_QKV, gdn_qkv, 0u32, 0u64),
            (lo.a[1], lo.b[1], sb + scratch::B_Z_BUF, gdn_v_dim, 0, 0),
            (lo.a[2], lo.b[2], sb + scratch::B_A_BUF, gdn_v_heads, 0, 0),
            (lo.a[3], lo.b[3], sb + scratch::B_B_BUF, gdn_v_heads, 0, 0),
        ]);
        let has_in_lora = in_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        let grid_x = if self.gdn_nvfp4_enabled {
            (gdn_v_heads * 2).div_ceil(4) + (gdn_qkv + gdn_v_dim).div_ceil(16)
        } else {
            total_in_rows.div_ceil(4)
        };
        self.push_k(
            if self.gdn_nvfp4_enabled { KernelId::BGdnInProjNvfp4 } else { KernelId::BGdnInProj },
            [grid_x, 1, 1],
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
                batch_ptr: sb + scratch::SCALAR_BATCH,
                hidden_size: hdr.hidden_size,
                gdn_qkv,
                gdn_v_dim,
                gdn_v_heads,
            },
            !has_in_lora,
        )?;
        if let Some(ref specs) = in_specs && has_in_lora {
            self.push_lora_down_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::B_CUR, 0, hdr.hidden_size, 0, sb + scratch::SCALAR_BATCH, PREFILL_MAX_BATCH as u32, specs, true)?;
            self.push_lora_up_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::SCALAR_BATCH, PREFILL_MAX_BATCH as u32, specs, true)?;
        }
        Ok(())
    }

    fn push_b_qsa_qkv_proj(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let q_rows = hdr.qsa_q_dim() * 2;
        let kv_rows = hdr.qsa_kv_dim();
        let qkv_specs = lora.map(|lo| [
            (lo.a[0], lo.b[0], sb + scratch::B_QKV, q_rows, 0u32, 0u64),
            (lo.a[1], lo.b[1], sb + scratch::B_QSA_K_RAW, kv_rows, 0, 0),
            (lo.a[2], lo.b[2], sb + scratch::B_QSA_V_RAW, kv_rows, 0, 0),
        ]);
        let has_qkv_lora = qkv_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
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
                batch_ptr: sb + scratch::SCALAR_BATCH,
                hidden_size: hdr.hidden_size,
                q_rows,
                kv_rows,
            },
            !has_qkv_lora,
        )?;
        if let Some(ref specs) = qkv_specs && has_qkv_lora {
            self.push_lora_down_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::B_CUR, 0, hdr.hidden_size, 0, sb + scratch::SCALAR_BATCH, PREFILL_MAX_BATCH as u32, specs, true)?;
            self.push_lora_up_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::SCALAR_BATCH, PREFILL_MAX_BATCH as u32, specs, true)?;
        }
        Ok(())
    }

    fn push_b_gemm_hc_combine(
        &mut self,
        hdr: &ModelHeader,
        w_va: u64,
        k: u32,
        head_shift: u32,
        use_nvfp4: bool,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let h = hdr.hidden_size;
        let out_specs = lora.map(|lo| [(lo.a[4], lo.b[4], sb + scratch::B_RES_HC, h, 2u32, sb + scratch::B_HC_INJECT)]);
        let has_out_lora = out_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
        self.push_k(
            if use_nvfp4 { KernelId::BGdnOutProjNvfp4Hc } else { KernelId::BBf16GemmHcCombine },
            [if use_nvfp4 { h.div_ceil(16) } else { h / 4 }, 1, 1],
            [128, 1, 1],
            &PBBf16GemmHcCombine {
                res_hc: sb + scratch::B_RES_HC,
                w: w_va,
                x_i8: sb + scratch::B_ATTN_MID_I8,
                x_sc: sb + scratch::B_ATTN_MID_SC,
                inject: sb + scratch::B_HC_INJECT,
                k,
                head_shift,
                batch_ptr: sb + scratch::SCALAR_BATCH,
                hidden_size: h,
            },
            !has_out_lora,
        )?;
        if let Some(ref specs) = out_specs && has_out_lora {
            self.push_lora_down_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::B_ATTN_MID_I8, sb + scratch::B_ATTN_MID_SC, k, 1u32 << head_shift, sb + scratch::SCALAR_BATCH, PREFILL_MAX_BATCH as u32, specs, true)?;
            self.push_lora_up_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::SCALAR_BATCH, PREFILL_MAX_BATCH as u32, specs, true)?;
        }
        Ok(())
    }

    pub(super) fn record_b_gdn_attn(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        gdn_idx: u64,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let vmp = sb + scratch::SCALAR_VERIFY_MODE;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_v_dim = hdr.gdn_v_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;

        self.push_b_gdn_in_proj(hdr, l, lora)?;
        let layer_conv_va = self.gdn_conv_va + gdn_idx * self.gdn_layer_conv_bytes;
        let layer_s_va = self.gdn_s_va + gdn_idx * self.gdn_layer_s_bytes;
        let save_layer_qkv_bytes = 16u64 * (gdn_qkv as u64) * 4;
        let save_layer_ab_bytes = 16u64 * (2 * gdn_v_heads as u64) * 4;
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
                gdn_idx: 0,
                desc: 0,
                gdn_k_heads: 0,
                _pad: 0,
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
        self.push_b_gemm_hc_combine(hdr, wb + l.attn[8], gdn_v_dim, 7, self.gdn_nvfp4_enabled, lora)
    }

    pub(super) fn record_b_qsa_attn(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        qsa_idx: u64,
        lora: Option<&LoopLayerLoraOffsets>,
        score_hidraft: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let q_heads = hdr.num_attn_heads;
        let kv_heads = hdr.num_kv_heads;
        let q_dim = hdr.qsa_q_dim();
        let max_blocks = self.kv_max_blocks;
        let layer_bt_va = self.active_slots[0].block_table_va
            + qsa_idx * (kv_heads as u64) * (max_blocks as u64) * 4;

        self.push_b_qsa_qkv_proj(hdr, l, lora)?;
        self.push_k(
            KernelId::BQsaQkRopeCache,
            [q_heads + kv_heads, PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PBQsaQkRopeCache {
                q_out: sb + scratch::B_Z_BUF,
                gate_out: sb + scratch::B_QSA_GATE,
                kv_pool: self.kv_pool_va,
                block_table: layer_bt_va,
                q_gate_raw: sb + scratch::B_QKV,
                k_raw: sb + scratch::B_QSA_K_RAW,
                v_raw: sb + scratch::B_QSA_V_RAW,
                q_norm_w: wb + l.attn[4],
                k_norm_w: wb + l.attn[5],
                pos_ptr: sb + scratch::SCALAR_POS,
                max_blocks,
                q_heads,
                batch_ptr: bp,
                rope_delta_ptr: sb + scratch::SCALAR_ROPE_DELTA,
                mrope_pos: sb + scratch::MROPE_POS,
                mrope_mode_ptr: sb + scratch::SCALAR_MROPE_MODE,
                desc: 0,
            },
            true,
        )?;
        let q_per_kv = hdr.qsa_q_per_kv();
        let q_tiles = ((PREFILL_MAX_BATCH as u32) * q_per_kv).div_ceil(64);
        self.push_k(
            KernelId::BQsaGqaPrefill,
            [kv_heads, q_tiles, 96],
            [256, 1, 1],
            &PBQsaGqaPrefill {
                partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                q: sb + scratch::B_Z_BUF,
                kv_pool: self.kv_pool_va,
                block_table: layer_bt_va,
                pos_ptr: sb + scratch::SCALAR_POS,
                batch_ptr: bp,
                max_blocks,
                q_heads,
                q_per_kv,
            },
            true,
        )?;
        self.push_k(
            KernelId::QsaGqaDecode,
            [q_heads, PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PQsaGqaDecode {
                attn_out_i8: sb + scratch::B_ATTN_MID_I8,
                attn_out_sc: sb + scratch::B_ATTN_MID_SC,
                partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                gate: sb + scratch::B_QSA_GATE,
                pos_ptr: sb + scratch::SCALAR_POS,
                batch_ptr: bp,
                q_heads,
            },
            true,
        )?;
        if score_hidraft {
            self.push_k(
                KernelId::QsaHiDraftScore,
                [128, 1, 1],
                [256, 1, 1],
                &PQsaHiDraftScore {
                    partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                    q: sb + scratch::B_Z_BUF,
                    kv_pool: self.kv_pool_va,
                    block_table: layer_bt_va,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    batch_ptr: bp,
                    verify_mode_ptr: sb + scratch::SCALAR_VERIFY_MODE,
                    desc: 0,
                    qsa_idx: qsa_idx as u32,
                    max_blocks,
                    q_heads,
                    q_per_kv,
                },
                true,
            )?;
            self.push_k(
                KernelId::HiDraftTopk24,
                [1, 1, 1],
                [256, 1, 1],
                &PHiDraftTopk24 {
                    sel_out: self.df_va + df::HIDRAFT_SEL,
                    partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                    pos_ptr: sb + scratch::SCALAR_POS,
                    verify_mode_ptr: sb + scratch::SCALAR_VERIFY_MODE,
                    desc: 0,
                },
                true,
            )?;
        }
        self.push_b_gemm_hc_combine(hdr, wb + l.attn[3], q_dim, 8, false, lora)
    }

    pub(super) fn record_b_moe_block(
        &mut self,
        hdr: &ModelHeader,
        kind: BatchLayerKind,
        l: &LayerOffsets,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let h = hdr.hidden_size;
        let num_experts = hdr.num_experts;
        let top_k = hdr.num_experts_per_tok;
        let moe_inter = hdr.moe_intermediate_size;
        let shared_inter = hdr.shared_intermediate_size;

        let mut lora_sh_gate = 0u64;
        let mut lora_sh_up = 0u64;
        if let Some(lo) = lora {
            if lo.a[6] != 0 && lo.b[6] != 0 {
                lora_sh_gate = sb + scratch::LORA_SH_GATE;
            }
            if lo.a[7] != 0 && lo.b[7] != 0 {
                lora_sh_up = sb + scratch::LORA_SH_UP;
            }
            self.push_lora_group_r16(
                sb + scratch::B_CUR,
                0,
                h,
                0,
                bp,
                PREFILL_MAX_BATCH as u32,
                &[
                    (lo.a[6], lo.b[6], sb + scratch::LORA_SH_GATE, shared_inter, 1, 0),
                    (lo.a[7], lo.b[7], sb + scratch::LORA_SH_UP, shared_inter, 1, 0),
                ],
            )?;
        }

        self.push_b_gemm(sb + scratch::B_ROUTER_LOGITS, wb + l.router, sb + scratch::B_CUR, num_experts, h, 1.0, 0, false)?;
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
                lora_gate: lora_sh_gate,
                lora_up: lora_sh_up,
            },
            true,
        )?;
        if let Some(lo) = lora {
            self.push_lora_group_r16(
                sb + scratch::B_CUR,
                0,
                h,
                0,
                bp,
                PREFILL_MAX_BATCH as u32,
                &[(lo.a[5], lo.b[5], sb + scratch::B_ROUTER_LOGITS, num_experts, 0, 0)],
            )?;
        }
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
        let sh_down_specs = lora.map(|lo| [(lo.a[8], lo.b[8], sb + scratch::B_SH_OUT, h, 0u32, 0u64)]);
        let has_sh_down_lora = sh_down_specs.as_ref().is_some_and(|s| Self::has_any_lora(s));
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
            KernelId::PMoeGroupCsr,
            [1, 1, 1],
            [512, 1, 1],
            &PPMoeGroupCsr {
                exp_offsets: sb + scratch::B_MOE_EXP_IDS,
                active_ids: sb + scratch::B_MOE_EXP_COUNTS,
                active_cnt: sb + scratch::B_MOE_ACTIVE_CNT,
                exp_pairs: sb + scratch::B_MOE_EXP_PAIRS,
                top_ids: sb + scratch::B_TOP_IDS,
                batch_ptr: bp,
                num_experts,
                top_k,
            },
            !has_sh_down_lora,
        )?;
        if let Some(ref specs) = sh_down_specs && has_sh_down_lora {
            self.push_lora_down_multi_r16_at(sb + scratch::LORA_Z, 2048, sb + scratch::B_SH_MID, 0, shared_inter, 0, bp, PREFILL_MAX_BATCH as u32, specs, true)?;
            self.push_lora_up_multi_r16_at(sb + scratch::LORA_Z, 2048, bp, PREFILL_MAX_BATCH as u32, specs, true)?;
        }
        let (gate_up_k, down_hc_k) = match kind {
            BatchLayerKind::Prefill => (KernelId::B8MoeNvfp4GateUp, KernelId::B8MoeNvfp4DownHc),
            BatchLayerKind::MultiBatch => (KernelId::BMoeNvfp4GateUp, KernelId::BMoeNvfp4DownHc),
        };
        self.push_k(
            gate_up_k,
            [moe_inter / 32, 256, 1],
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
            down_hc_k,
            [h / 64, 256, 1],
            [128, 1, 1],
            &PBMoeNvfp4DownHc {
                partial_out: sb + scratch::B_MOE_PARTIAL,
                down_base: wb + l.exp_down_base,
                act_in_h16: sb + scratch::B_MOE_ACT,
                exp_ids: sb + scratch::B_MOE_EXP_IDS,
                exp_counts: sb + scratch::B_MOE_EXP_COUNTS,
                exp_pairs: sb + scratch::B_MOE_EXP_PAIRS,
                active_cnt: sb + scratch::B_MOE_ACTIVE_CNT,
                top_weights: sb + scratch::B_TOP_WEIGHTS,
                hidden_size: h,
                moe_inter,
                num_experts,
                top_k,
            },
            true,
        )?;
        self.push_k(
            KernelId::PMoeAddHc,
            [h.div_ceil(256), PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PPMoeAddHc {
                res_hc: sb + scratch::B_RES_HC,
                moe_acc: sb + scratch::B_MOE_PARTIAL,
                sh_out: sb + scratch::B_SH_OUT,
                sh_scalar: sb + scratch::B_SH_SCALAR,
                inject: sb + scratch::B_HC_INJECT,
                batch_ptr: bp,
                hidden_size: h,
            },
            true,
        )
    }

    fn record_mb_gdn_attn(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        gdn_idx: u32,
        lora: Option<&LoopLayerLoraOffsets>,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let desc = sb + scratch::MB_DESC;
        let gdn_qkv = hdr.gdn_qkv_dim();
        let gdn_v_dim = hdr.gdn_v_dim();
        let gdn_k_heads = hdr.linear_num_k_heads;
        let gdn_v_heads = hdr.linear_num_v_heads;

        self.push_b_gdn_in_proj(hdr, l, lora)?;
        let gdn_qkv_stride_mb = (gdn_qkv as u64) * (PREFILL_MAX_BATCH as u64) * 4;
        let gdn_ab_stride_mb = (gdn_v_heads as u64) * 2 * (PREFILL_MAX_BATCH as u64) * 4;
        self.push_k(
            KernelId::MbGdnConvSilu,
            [gdn_qkv.div_ceil(256), MAX_BATCH_SLOTS as u32, 1],
            [256, 1, 1],
            &PMbGdnConvSilu {
                qkv: sb + scratch::B_QKV,
                conv_w: wb + l.attn[4],
                desc,
                save_conv_in: db + df::GDN_SAVE_CONV_IN + (gdn_idx as u64) * gdn_qkv_stride_mb,
                save_qkv: db + df::GDN_SAVE_QKV + (gdn_idx as u64) * gdn_qkv_stride_mb,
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
                save_ab: db + df::GDN_SAVE_AB + (gdn_idx as u64) * gdn_ab_stride_mb,
                gdn_idx,
                gdn_qkv,
                gdn_k_heads,
                gdn_v_heads,
            },
            true,
        )?;
        self.push_b_gemm_hc_combine(hdr, wb + l.attn[8], gdn_v_dim, 7, self.gdn_nvfp4_enabled, lora)
    }

    fn record_mb_qsa_attn(
        &mut self,
        hdr: &ModelHeader,
        l: &LayerOffsets,
        qsa_idx: u32,
        lora: Option<&LoopLayerLoraOffsets>,
        score_hidraft: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let desc = sb + scratch::MB_DESC;
        let q_heads = hdr.num_attn_heads;
        let kv_heads = hdr.num_kv_heads;
        let q_dim = hdr.qsa_q_dim();

        self.push_b_qsa_qkv_proj(hdr, l, lora)?;
        self.push_k(
            KernelId::MbQsaQkRopeCache,
            [q_heads + kv_heads, PREFILL_MAX_BATCH as u32, 1],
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
        let q_per_kv = hdr.qsa_q_per_kv();
        let mb_q_tiles_cap =
            ((PREFILL_MAX_BATCH as u32) * q_per_kv).div_ceil(64) + (MAX_BATCH_SLOTS as u32);
        let mb_gqa_params = PMbQsaGqaDecode {
            attn_out_i8: sb + scratch::B_ATTN_MID_I8,
            attn_out_sc: sb + scratch::B_ATTN_MID_SC,
            partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
            q: sb + scratch::B_Z_BUF,
            gate: sb + scratch::B_QSA_GATE,
            desc,
            qsa_idx,
            q_heads,
            q_per_kv,
        };
        // Stage 1: Split-K GQA NVFP4 Tensor Core FlashDecoding (grid.z = 96 > 1)
        self.push_k(
            KernelId::MbQsaGqaDecode,
            [kv_heads, mb_q_tiles_cap, 96],
            [256, 1, 1],
            &mb_gqa_params,
            true,
        )?;
        // Stage 2: Split-K reduction + sigmoid gate + per-head int8 quant (grid.z = 1)
        self.push_k(
            KernelId::MbQsaGqaDecode,
            [q_heads, PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &mb_gqa_params,
            true,
        )?;
        if score_hidraft {
            self.push_k(
                KernelId::QsaHiDraftScore,
                [128, MAX_BATCH_SLOTS as u32, 1],
                [256, 1, 1],
                &PQsaHiDraftScore {
                    partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                    q: sb + scratch::B_Z_BUF,
                    kv_pool: 0,
                    block_table: 0,
                    pos_ptr: 0,
                    batch_ptr: 0,
                    verify_mode_ptr: 0,
                    desc,
                    qsa_idx,
                    max_blocks: 0,
                    q_heads,
                    q_per_kv,
                },
                true,
            )?;
            self.push_k(
                KernelId::HiDraftTopk24,
                [MAX_BATCH_SLOTS as u32, 1, 1],
                [256, 1, 1],
                &PHiDraftTopk24 {
                    sel_out: self.df_va + df::HIDRAFT_SEL,
                    partial_buf: sb + scratch::QSA_SPLIT_PARTIAL,
                    pos_ptr: 0,
                    verify_mode_ptr: 0,
                    desc,
                },
                true,
            )?;
        }
        self.push_b_gemm_hc_combine(hdr, wb + l.attn[3], q_dim, 8, false, lora)
    }

    pub(super) fn record_loop_copy_hc(
        &mut self,
        hdr: &ModelHeader,
        dst: u64,
        src: u64,
        batch_ptr: u64,
        max_b: u32,
    ) -> Result<(), ExecError> {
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
        )
    }

    pub(super) fn record_loop_copy_norm_hc(
        &mut self,
        hdr: &ModelHeader,
        dst: u64,
        src: u64,
        batch_ptr: u64,
        max_b: u32,
    ) -> Result<(), ExecError> {
        let h = hdr.hidden_size;
        self.push_k(
            KernelId::LoopCopyNormHc,
            [4, max_b, 1],
            [128, 1, 1],
            &PLoopCopyHc {
                dst,
                src,
                batch_ptr,
                hidden_size: h,
            },
            true,
        )
    }

    fn record_loop_workspace_entry(
        &mut self,
        hdr: &ModelHeader,
        extra_pass: usize,
        res_hc: u64,
        batched: bool,
    ) -> Result<(), ExecError> {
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
            [128, 1, 1],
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
                flags: la.flags,
            },
            true,
        )?;
        let split_k = (512u32 / rank).clamp(1, 8);
        self.push_k(
            KernelId::LoopMixerStage1,
            [rank, split_k, 1],
            [128, 1, 1],
            &PLoopMixerStage1 {
                partials: sb + scratch::LOOP_MID,
                w_a: wb + la.entry_a,
                x: sb + scratch::LOOP_CAT,
                x_scale_vec: 0,
                batch_ptr: bp,
                rank,
                k: hc_dim * 2,
            },
            true,
        )?;
        self.push_k(
            KernelId::LoopMixerStage2,
            [hc_dim.div_ceil(16), 1, 1],
            [128, 1, 1],
            &PLoopMixerStage2 {
                dst: sb + scratch::LOOP_DELTA,
                w_b: wb + la.entry_b,
                partials: sb + scratch::LOOP_MID,
                gamma_tanh: 0,
                one_plus_dkappa_tanh: 0,
                batch_ptr: bp,
                hc_dim,
                rank,
                split_k,
                fuse_finish: 0,
            },
            true,
        )?;
        self.push_k(
            KernelId::LoopEntryFinish,
            [4, max_b, 1],
            [128, 1, 1],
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
                flags: la.flags,
            },
            true,
        )
    }

    pub(super) fn record_loop_mixer(
        &mut self,
        hdr: &ModelHeader,
        extra_pass: usize,
        m_idx: usize,
        res_hc: u64,
        batched: bool,
    ) -> Result<(), ExecError> {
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
        let split_k = (512u32 / rank).clamp(1, 8);
        let fuse_finish = u32::from((la.flags & 2) == 0);
        // `LOOP_S_PREV` is pre-normalized to unit RMS by `k_loop_copy_norm_hc`.
        self.push_k(
            KernelId::LoopMixerStage1,
            [rank, split_k, 1],
            [128, 1, 1],
            &PLoopMixerStage1 {
                partials: sb + scratch::LOOP_MID,
                w_a: wb + la.mix_a[m_idx],
                x: sb + scratch::LOOP_S_PREV,
                x_scale_vec: wb + la.mix_norm_1p[m_idx],
                batch_ptr: bp,
                rank,
                k: hc_dim,
            },
            true,
        )?;
        self.push_k(
            KernelId::LoopMixerStage2,
            [hc_dim.div_ceil(16), 1, 1],
            [128, 1, 1],
            &PLoopMixerStage2 {
                dst: if fuse_finish != 0 { res_hc } else { sb + scratch::LOOP_DELTA },
                w_b: wb + la.mix_b[m_idx],
                partials: sb + scratch::LOOP_MID,
                gamma_tanh: if fuse_finish != 0 { wb + la.gamma_tanh[extra_pass][m_idx] } else { 0 },
                one_plus_dkappa_tanh: if fuse_finish != 0 {
                    wb + la.one_plus_dkappa_tanh[extra_pass][m_idx]
                } else {
                    0
                },
                batch_ptr: bp,
                hc_dim,
                rank,
                split_k,
                fuse_finish,
            },
            true,
        )?;
        if fuse_finish == 0 {
            self.push_k(
                KernelId::LoopMixerFinish,
                [4, max_b, 1],
                [128, 1, 1],
                &PLoopMixerFinish {
                    res_hc,
                    delta: sb + scratch::LOOP_DELTA,
                    gamma_tanh: wb + la.gamma_tanh[extra_pass][m_idx],
                    one_plus_dkappa_tanh: wb + la.one_plus_dkappa_tanh[extra_pass][m_idx],
                    batch_ptr: bp,
                    hidden_size: h,
                    flags: la.flags,
                },
                true,
            )?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn lora_for_core(hdr: &ModelHeader, li: usize) -> Option<&LoopLayerLoraOffsets> {
        let la = &hdr.loop_adapter;
        if la.lora_rank == 0 {
            return None;
        }
        let slot = la.lora_slot_core[li] as usize;
        (slot < LOOP_MAX_LORA_SLOTS).then(|| &la.lora_slots[slot])
    }

    #[inline]
    pub(super) fn lora_for_coda(hdr: &ModelHeader, li: usize) -> Option<&LoopLayerLoraOffsets> {
        let la = &hdr.loop_adapter;
        if la.lora_rank == 0 {
            return None;
        }
        let slot = la.lora_slot_coda[li] as usize;
        (slot < LOOP_MAX_LORA_SLOTS).then(|| &la.lora_slots[slot])
    }

    #[inline]
    pub(super) fn mixer_slot_for_layer(hdr: &ModelHeader, li: usize) -> Option<usize> {
        let la = &hdr.loop_adapter;
        let cnt = (la.num_mixers as usize).min(la.mixer_layers.len());
        for m in 0..cnt {
            if la.mixer_layers[m] as usize == li {
                return Some(m);
            }
        }
        None
    }

    #[inline]
    fn tap_slot_for_layer(hdr: &ModelHeader, li: usize, tap_hc_mean: bool) -> Option<u32> {
        for (slot, &tl) in hdr.dflash2.target_layers.iter().enumerate() {
            let want = if tap_hc_mean { tl as usize } else { (tl as usize) + 1 };
            if want == li {
                return Some(slot as u32);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn maybe_record_tap(
        &mut self,
        hdr: &ModelHeader,
        li: usize,
        is_final_pass: bool,
        post_mlp: bool,
        df_taps: u64,
        src: u64,
        batch_ptr: u64,
        max_b: u32,
    ) -> Result<(), ExecError> {
        let tap_hc_mean = (hdr.dflash2.flags & inference::qwen4::format::DF2_FLAG_TAP_HC_MEAN) != 0;
        if self.df_enabled
            && is_final_pass
            && tap_hc_mean == post_mlp
            && let Some(slot) = Self::tap_slot_for_layer(hdr, li, post_mlp)
        {
            let h = hdr.hidden_size;
            self.push_k(
                KernelId::BTapCopy,
                [h.div_ceil(256), max_b, 1],
                [256, 1, 1],
                &PBTapCopy {
                    df_taps,
                    src,
                    slot,
                    hidden_size: h,
                    batch_ptr,
                    tap_hc_mean: u32::from(post_mlp),
                },
                true,
            )?;
        }
        Ok(())
    }

    fn record_decode_layer(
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
        let db = self.df_va;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let inv_sqrt_h = inv_sqrt_f32(h as f32);
        let l = &hdr.layers[li];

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
        }

        self.record_hc_block(
            hdr,
            wb + l.attn_hc_norm,
            wb + l.attn_hc_down,
            wb + l.attn_hc_up,
            Some(wb + l.attn_hc_inject),
        )?;
        self.maybe_record_tap(
            hdr,
            li,
            is_final_pass,
            false,
            db + df::TAPS,
            sb + scratch::CUR,
            sb + scratch::SCALAR_ONE,
            1,
        )?;
        if !hdr.is_full_attn(li) {
            self.record_gdn_attn(hdr, l, *gdn_idx, lora)?;
            *gdn_idx += 1;
        } else {
            self.record_qsa_attn(hdr, l, *qsa_idx, lora)?;
            *qsa_idx += 1;
        }

        self.record_hc_block(
            hdr,
            wb + l.mlp_hc_norm,
            wb + l.mlp_hc_down,
            wb + l.mlp_hc_up,
            Some(wb + l.mlp_hc_inject),
        )?;
        self.record_moe_block(hdr, l, lora)?;
        self.maybe_record_tap(
            hdr,
            li,
            is_final_pass,
            true,
            db + df::TAPS,
            sb + scratch::RES_HC,
            sb + scratch::SCALAR_ONE,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_batch_layer(
        &mut self,
        hdr: &ModelHeader,
        kind: BatchLayerKind,
        li: usize,
        is_final_pass: bool,
        lora: Option<&LoopLayerLoraOffsets>,
        gdn_idx: &mut u64,
        qsa_idx: &mut u64,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let h = hdr.hidden_size;
        let hc_dim = hdr.hc_dim();
        let inv_sqrt_h = inv_sqrt_f32(h as f32);
        let l = &hdr.layers[li];

        if li as u32 == hdr.ple_layer_idx {
            self.push_b_gemm(sb + scratch::B_PLE_K_RAW, wb + hdr.ple_key_proj, sb + scratch::B_PLE_EMB, hc_dim, h, 1.0, 0, false)?;
            self.push_b_gemm(sb + scratch::B_PLE_V, wb + hdr.ple_value_proj, sb + scratch::B_PLE_EMB, h, h, 1.0, 0, true)?;
            match kind {
                BatchLayerKind::Prefill => {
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
                            verify_mode_ptr: sb + scratch::SCALAR_VERIFY_MODE,
                            conv_backup: db + df::PLE_BACKUP,
                            ple_gvn_save: db + df::PLE_GVN_SAVE,
                            hidden_size: h,
                            inv_sqrt_h,
                        },
                        true,
                    )?;
                }
                BatchLayerKind::MultiBatch => {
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
                            desc: sb + scratch::MB_DESC,
                            conv_backup: db + df::PLE_BACKUP,
                            ple_gvn_save: db + df::PLE_GVN_SAVE,
                            hidden_size: h,
                            inv_sqrt_h,
                        },
                        true,
                    )?;
                }
            }
        }

        self.record_b_hc_block(
            hdr,
            wb + l.attn_hc_norm,
            wb + l.attn_hc_down,
            wb + l.attn_hc_up,
            Some(wb + l.attn_hc_inject),
            0,
        )?;
        self.maybe_record_tap(
            hdr,
            li,
            is_final_pass,
            false,
            db + df::TAPS,
            sb + scratch::B_CUR,
            bp,
            PREFILL_MAX_BATCH as u32,
        )?;
        if !hdr.is_full_attn(li) {
            match kind {
                BatchLayerKind::Prefill => self.record_b_gdn_attn(hdr, l, *gdn_idx, lora)?,
                BatchLayerKind::MultiBatch => self.record_mb_gdn_attn(hdr, l, *gdn_idx as u32, lora)?,
            }
            *gdn_idx += 1;
        } else {
            let score_hidraft = self.df_enabled && is_final_pass && li == self.mid_qsa_layer;
            match kind {
                BatchLayerKind::Prefill => self.record_b_qsa_attn(hdr, l, *qsa_idx, lora, score_hidraft)?,
                BatchLayerKind::MultiBatch => self.record_mb_qsa_attn(hdr, l, *qsa_idx as u32, lora, score_hidraft)?,
            }
            *qsa_idx += 1;
        }

        self.record_b_hc_block(
            hdr,
            wb + l.mlp_hc_norm,
            wb + l.mlp_hc_down,
            wb + l.mlp_hc_up,
            Some(wb + l.mlp_hc_inject),
            sb + scratch::B_MOE_X_H16,
        )?;
        self.record_b_moe_block(hdr, kind, l, lora)?;
        self.maybe_record_tap(
            hdr,
            li,
            is_final_pass,
            true,
            db + df::TAPS,
            sb + scratch::B_RES_HC,
            bp,
            PREFILL_MAX_BATCH as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_body_layer(
        &mut self,
        hdr: &ModelHeader,
        kind: BodyKind,
        li: usize,
        is_final_pass: bool,
        lora: Option<&LoopLayerLoraOffsets>,
        gdn_idx: &mut u64,
        qsa_idx: &mut u64,
    ) -> Result<(), ExecError> {
        match kind {
            BodyKind::Decode => self.record_decode_layer(hdr, li, is_final_pass, lora, gdn_idx, qsa_idx),
            BodyKind::Prefill => {
                self.record_batch_layer(hdr, BatchLayerKind::Prefill, li, is_final_pass, lora, gdn_idx, qsa_idx)
            }
            BodyKind::MultiBatch => {
                self.record_batch_layer(hdr, BatchLayerKind::MultiBatch, li, is_final_pass, lora, gdn_idx, qsa_idx)
            }
        }
    }

    /// Unified body-slice recorder for all 6 backbone slices (`decode_body`/`_t1`,
    /// `prefill_batch`/`_t1`, `mb_decode`/`_t1`), preserving PDL OFF for `Decode`
    /// and PDL ON for `Prefill`/`MultiBatch`.
    pub(super) fn record_body_slice(
        &mut self,
        hdr: &ModelHeader,
        kind: BodyKind,
        depth: usize,
    ) -> Result<GraphSlice, ExecError> {
        let sb = self.scratch_va;
        let h = hdr.hidden_size;
        let num_layers = hdr.num_layers as usize;
        let core_start = if depth > 1 { hdr.loop_adapter.core_start as usize } else { 0 };
        let core_end = if depth > 1 {
            (hdr.loop_adapter.core_end as usize).min(num_layers)
        } else {
            num_layers
        };

        let (start, res_hc, loop_bp, loop_max_b, batched) = match kind {
            BodyKind::Decode => {
                let s = self.rt.begin_chained_graph_slice();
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
                (s, sb + scratch::RES_HC, sb + scratch::SCALAR_ONE, 1u32, false)
            }
            BodyKind::Prefill | BodyKind::MultiBatch => {
                let s = self.begin_pdl_slice();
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
                (s, sb + scratch::B_RES_HC, bp, PREFILL_MAX_BATCH as u32, true)
            }
        };

        let mut gdn_idx = 0u64;
        let mut qsa_idx = 0u64;

        for li in 0..core_start {
            self.record_body_layer(hdr, kind, li, true, None, &mut gdn_idx, &mut qsa_idx)?;
        }
        if depth > 1 {
            self.record_loop_copy_hc(hdr, sb + scratch::LOOP_ANCHOR, res_hc, loop_bp, loop_max_b)?;
        }
        for pass in 0..depth {
            if pass > 0 {
                self.record_loop_workspace_entry(hdr, pass - 1, res_hc, batched)?;
            }
            let is_final = pass + 1 == depth;
            for li in core_start..core_end {
                if pass > 0
                    && let Some(m_idx) = Self::mixer_slot_for_layer(hdr, li)
                {
                    self.record_loop_mixer(hdr, pass - 1, m_idx, res_hc, batched)?;
                }
                let lora = if pass > 0 { Self::lora_for_core(hdr, li) } else { None };
                self.record_body_layer(hdr, kind, li, is_final, lora, &mut gdn_idx, &mut qsa_idx)?;
            }
            if pass + 1 < depth {
                self.record_loop_copy_norm_hc(hdr, sb + scratch::LOOP_S_PREV, res_hc, loop_bp, loop_max_b)?;
            }
        }
        for li in core_end..num_layers {
            let lora = if depth > 1 { Self::lora_for_coda(hdr, li) } else { None };
            self.record_body_layer(hdr, kind, li, true, lora, &mut gdn_idx, &mut qsa_idx)?;
        }

        match kind {
            BodyKind::Decode => self.rt.end_chained_graph_slice(start),
            BodyKind::Prefill | BodyKind::MultiBatch => self.end_pdl_slice(start),
        }
    }

    /// Record `decode_head` (final HC + lm_head + sampler, PDL OFF).
    pub(super) fn record_decode_head(&mut self, hdr: &ModelHeader) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let h = hdr.hidden_size;

        let head_start = self.rt.begin_chained_graph_slice();
        self.record_hc_block(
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
                samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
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
                inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_SEED,
                samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )?;
        self.rt.end_chained_graph_slice(head_start)
    }

    /// Record `mb_head` (batched final HC + quant + TC lm_head + MbArgmaxS1/BArgmaxS2, PDL OFF).
    pub(super) fn record_mb_head(&mut self, hdr: &ModelHeader) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let db = self.df_va;
        let bp = sb + scratch::SCALAR_BATCH;
        let h = hdr.hidden_size;

        let mh_start = self.rt.begin_chained_graph_slice();
        self.record_b_hc_block(
            hdr,
            wb + hdr.final_hc_norm,
            wb + hdr.final_hc_down,
            wb + hdr.final_hc_up,
            None,
            0,
        )?;
        self.push_b_quant_i8_bp(
            sb + scratch::B_CUR_I8,
            sb + scratch::B_CUR_SC,
            sb + scratch::B_CUR,
            h,
            bp,
            PREFILL_MAX_BATCH as u32,
            true,
        )?;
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
            true,
        )?;
        self.push_k(
            KernelId::MbArgmaxS1,
            [64, PREFILL_MAX_BATCH as u32, 1],
            [256, 1, 1],
            &PMbArgmaxS1 {
                part_vals: db + df::PART_VALS,
                part_ids: db + df::PART_IDS,
                logits: db + df::LOGITS_B8,
                desc: sb + scratch::MB_DESC,
                samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG,
            },
            true,
        )?;
        self.push_k(
            KernelId::BArgmaxS2,
            [PREFILL_MAX_BATCH as u32, 1, 1],
            [64, 1, 1],
            &PBArgmaxS2 {
                out_argmax: db + df::OUT_ARGMAX,
                part_vals: db + df::PART_VALS,
                part_ids: db + df::PART_IDS,
                batch_ptr: bp,
                inv_temp_ptr: 0,
                seed_ptr: 0,
                pos_ptr: 0,
                desc_ptr: sb + scratch::MB_DESC,
                samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG,
            },
            true,
        )?;
        self.rt.end_chained_graph_slice(mh_start)
    }
}
