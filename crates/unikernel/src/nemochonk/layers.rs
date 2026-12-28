//! Transformer block and body graph recording for [`NemoChonkEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use inference::nemochonk::{
    DENSE_INTER, DF_TARGET_LAYERS, DSA_IDX_KW_DIM, DSA_QKV_DIM, EXPERT_INTER, EXPERT_LATENT, FFN_DENSE, FFN_MOE, GDP_BETA_DECAY_DIM, GDP_LAYER_STATE_BYTES, GDP_QKVGBD_DIM, GDP_QKV_GATE_DIM, GDP_STATE_S_OFF, GDP_TOTAL_STATE_BYTES, HIDDEN_SIZE, MIXER_DSA, MIXER_GDP, MOE_ROUTER_DOWN_DIM, NUM_BLOCKS, NUM_EXPERTS, NcKernelId, NemoChonkHeader, PNcBf16TailStrided, PNcDfTapCopy, PNcDsaIndexScoreBatch, PNcDsaIndexTopkFused, PNcDsaMqaGroupPf, PNcDsaMqaReduce, PNcDsaMqaSplitk, PNcDsaStoreFp8, PNcDsaTopk2048Batch, PNcGdpConvSiluPar, PNcGdpGatedNorm, PNcGdpHistCommit, PNcGdpRecur, PNcGdpRecurSnap, PNcGdpWyPrep, PNcGdpWyRecur, PNcGdpWyRecurTap, PNcInitWide, PNcLayerNorm, PNcMbDsaIndexScore, PNcMbDsaMqaSplitk, PNcMbDsaStoreFp8, PNcMbDsaTopk2048, PNcMbGdpRecur, PNcMbGdpRecurSnap, PNcMoeGroupTiles, PNcMoeMixNormBatch, PNcMoeMxcodeDown, PNcMoeMxcodeUp, PNcMoeMxfp4Decode, PNcMoeMxfp4DownTc, PNcMoeMxfp4UpTc, PNcMoeRcoDown, PNcMoeRcoUp, PNcMoeRouter, PNcMxfp4Gemm, PNcQuantMxfp4, PNcQuantMxfp8, PNcWideReadNorm, PNcWideReadNormDual, PNcWideWrite, PNcWideWriteReadNorm, TEACHER_DF_TAPS_SNAP_OFF, mxcode_cfg, scratch,
};
use inference::ipc::TEACHER_GDP_LAYERS;

use super::{
    NemoChonkEngine, LinearMode, MQA_SPLITS_DECODE, MQA_SPLITS_MB, MQA_SPLITS_PREFILL, MQA_SPLITS_VERIFY, NC_MTP_SLOTS, PostWriteRead,
};

impl NemoChonkEngine {
    #[allow(clippy::too_many_arguments)]
    fn push_block_end_write(
        &mut self,
        hdr: &NemoChonkHeader,
        write_logit: u64,
        retention_logit: u64,
        extra: u64,
        post_write: PostWriteRead,
        max_b: u32,
        batched: bool,
    ) -> Result<(), ExecError> {
        let w = self.weights_va;
        let s = self.scratch_va;
        match post_write {
            PostWriteRead::None => self.push_k(
                NcKernelId::WideWrite,
                [3, max_b, 1],
                [256, 1, 1],
                &PNcWideWrite {
                    streams: s + scratch::STREAMS,
                    write_logit: w + write_logit,
                    retention_logit: w + retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                },
                true,
            ),
            PostWriteRead::NextBlock(next_bi) => {
                let nb = &hdr.blocks[next_bi];
                let dual = nb.ffn_kind == FFN_MOE;
                self.push_k(
                    NcKernelId::WideWriteReadNorm,
                    [max_b, 1, 1],
                    [256, 1, 1],
                    &PNcWideWriteReadNorm {
                        streams: s + scratch::STREAMS,
                        write_logit: w + write_logit,
                        retention_logit: w + retention_logit,
                        y: s + scratch::UPDATE_BUF,
                        extra,
                        out_x0: s + scratch::X_BUF,
                        read_logit0: w + nb.mixer_read_logit,
                        norm_w0: w + nb.mixer_norm,
                        out_x1_or_raw: if dual { s + scratch::SKIP_BUF } else { 0 },
                        read_logit1: if dual { w + nb.sc_read_logit } else { 0 },
                        norm_w1: if dual { w + nb.sc_norm } else { 0 },
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        mode: if dual { 1 } else { 0 },
                        q0_sc_off: (scratch::X_MXFP4_SCALES - scratch::X_MXFP4_DATA) as u32,
                        out_q0_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q1_data: if batched && dual { s + scratch::SKIP_MXFP4_DATA } else { 0 },
                    },
                    true,
                )
            }
            PostWriteRead::FinalReadout { save_raw } => self.push_k(
                NcKernelId::WideWriteReadNorm,
                [max_b, 1, 1],
                [256, 1, 1],
                &PNcWideWriteReadNorm {
                    streams: s + scratch::STREAMS,
                    write_logit: w + write_logit,
                    retention_logit: w + retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra,
                    out_x0: s + scratch::X_BUF,
                    read_logit0: w + hdr.readout_logit_off,
                    norm_w0: w + hdr.final_norm_off,
                    out_x1_or_raw: if save_raw { s + scratch::H_RAW_BUF } else { 0 },
                    read_logit1: 0,
                    norm_w1: 0,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    mode: if save_raw { 2 } else { 0 },
                    q0_sc_off: 0,
                    out_q0_data: 0,
                    out_q1_data: 0,
                },
                true,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_block(
        &mut self,
        hdr: &NemoChonkHeader,
        bi: usize,
        lin_mode: LinearMode,
        multi_slot: bool,
        snap_gdp: bool,
        capture_taps: bool,
        max_b: u32,
        skip_entry_read: bool,
        post_write: PostWriteRead,
    ) -> Result<(), ExecError> {
        let batched = lin_mode != LinearMode::Decode1;
        let b = &hdr.blocks[bi];
        let w = self.weights_va;
        let s = self.scratch_va;

        // 1. Read wide residual for mixer (fused with shortcut MoE read when FFN_MOE + inline NVFP4 when batched).
        //    For `bi > 0` in `record_body`, block `bi - 1`'s fused `WideWriteReadNorm` already produced `X_BUF` (+ `SKIP_BUF` + NVFP4).
        if !skip_entry_read {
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
                        out_q0_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q0_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                        out_q1_data: if batched { s + scratch::SKIP_MXFP4_DATA } else { 0 },
                        out_q1_scales: if batched { s + scratch::SKIP_MXFP4_SCALES } else { 0 },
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
                        out_q_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                    },
                    true,
                )?;
            }
        }

        // Capture DFlash-2 `block_readout` tap for completed target block `bi - 1` (`[0, 10, 19, 29]` -> `bi in [1, 11, 20, 30]`)
        if capture_taps && bi > 0 {
            if self.df_enabled {
                for (slot_idx, &tl) in hdr.dflash2.target_layers.iter().enumerate() {
                    if tl + 1 == bi as u32 {
                        self.push_k(
                            NcKernelId::DfTapCopy,
                            [3, max_b, 1],
                            [256, 1, 1],
                            &PNcDfTapCopy {
                                taps_out: self.df_taps_va,
                                x_in: s + scratch::X_BUF,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                tap_idx: slot_idx as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
            } else if self.gdp_snap_va != 0
                && lin_mode == LinearMode::Gemm
                && !multi_slot
                && !snap_gdp
            {
                // Prefill-only zero-overhead teacher `DF_TAPS` capture (`SCALAR_TEACHER_DF_TAPS == 0` on 100% of normal serving!)
                for (slot_idx, &tl) in DF_TARGET_LAYERS.iter().enumerate() {
                    if tl + 1 == bi as u32 {
                        self.push_k(
                            NcKernelId::DfTapCopy,
                            [3, max_b, 1],
                            [256, 1, 1],
                            &PNcDfTapCopy {
                                taps_out: self.gdp_snap_va + TEACHER_DF_TAPS_SNAP_OFF,
                                x_in: s + scratch::X_BUF,
                                batch_ptr: s + scratch::SCALAR_TEACHER_DF_TAPS,
                                tap_idx: slot_idx as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
            }
        }

        // 2. Mixer
        if b.mixer_kind == MIXER_GDP {
            let st_base = self.gdp_slots_va + (b.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
            let tail_w = w + b.wq + (GDP_QKV_GATE_DIM as u64) * (HIDDEN_SIZE as u64) * 2;
            if lin_mode == LinearMode::Decode1 {
                // Solo B=1: overlap 12-CTA exact BF16 Beta/Decay tail with NVFP4 matvec!
                self.push_k(
                    NcKernelId::Bf16TailStrided,
                    [(GDP_BETA_DECAY_DIM as u32).div_ceil(8), max_b, 1],
                    [256, 1, 1],
                    &PNcBf16TailStrided {
                        out: s + scratch::MIX_QKVGBD,
                        x: s + scratch::X_BUF,
                        w: tail_w,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: GDP_BETA_DECAY_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        out_stride: GDP_QKVGBD_DIM as u32,
                        out_col_off: GDP_QKV_GATE_DIM as u32,
                    },
                    false,
                )?;
                self.push_nvfp4_linear(
                    lin_mode,
                    max_b,
                    s + scratch::MIX_QKVGBD,
                    s + scratch::X_BUF,
                    self.block_wq_nvfp4[bi],
                    GDP_QKV_GATE_DIM as u32,
                    HIDDEN_SIZE as u32,
                    GDP_QKVGBD_DIM as u32,
                    false,
                    true,
                )?;
            } else if lin_mode == LinearMode::Multi4 {
                // Multi4 (B<=8): X_MXFP4 is already ready from fused WideWriteReadNorm!
                // Overlap 256T Bf16TailStrided (48/96 CTAs, 0.56 MiB weight L2-resident) behind Nvfp4Gemm(wq)!
                self.push_k(
                    NcKernelId::Bf16TailStrided,
                    [(GDP_BETA_DECAY_DIM as u32).div_ceil(8), max_b, 1],
                    [256, 1, 1],
                    &PNcBf16TailStrided {
                        out: s + scratch::MIX_QKVGBD,
                        x: s + scratch::X_BUF,
                        w: tail_w,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: GDP_BETA_DECAY_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        out_stride: GDP_QKVGBD_DIM as u32,
                        out_col_off: GDP_QKV_GATE_DIM as u32,
                    },
                    false,
                )?;
                self.push_nvfp4_linear(
                    lin_mode,
                    max_b,
                    s + scratch::MIX_QKVGBD,
                    s + scratch::X_BUF,
                    self.block_wq_nvfp4[bi],
                    GDP_QKV_GATE_DIM as u32,
                    HIDDEN_SIZE as u32,
                    GDP_QKVGBD_DIM as u32,
                    false,
                    true,
                )?;
            } else {
                // Gemm (prefill): X_MXFP4 is already ready from fused WideWriteReadNorm!
                // Overlap 256T 4-token exact FP32 Bf16TailM4 directly with Nvfp4GemmPf128(wq) (disjoint columns, -32 barriers!).
                self.push_k(
                    NcKernelId::Bf16TailM4,
                    [(GDP_BETA_DECAY_DIM as u32).div_ceil(8), max_b.div_ceil(4), 1],
                    [256, 1, 1],
                    &PNcBf16TailStrided {
                        out: s + scratch::MIX_QKVGBD,
                        x: s + scratch::X_BUF,
                        w: tail_w,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: GDP_BETA_DECAY_DIM as u32,
                        k_in: HIDDEN_SIZE as u32,
                        out_stride: GDP_QKVGBD_DIM as u32,
                        out_col_off: GDP_QKV_GATE_DIM as u32,
                    },
                    false,
                )?;
                self.push_nvfp4_linear(
                    lin_mode,
                    max_b,
                    s + scratch::MIX_QKVGBD,
                    s + scratch::X_BUF,
                    self.block_wq_nvfp4[bi],
                    GDP_QKV_GATE_DIM as u32,
                    HIDDEN_SIZE as u32,
                    GDP_QKVGBD_DIM as u32,
                    false,
                    true,
                )?;
            }
            if multi_slot && snap_gdp {
                // Fused multi-slot depth-2/3/4 Conv1D + SiLU + L2-norm + beta/g + Twig rank-3 recurrence
                // (eliminates 32 MbGdpConvSiluSnap launches, snap_hist read-backs, and qkvgbd round-trips!)
                let snap_base = self.gdp_snap_va + (b.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
                self.push_k(
                    NcKernelId::MbGdpRecurSnap,
                    [8, 24, NC_MTP_SLOTS as u32],
                    [256, 1, 1],
                    &PNcMbGdpRecurSnap {
                        y: s + scratch::MIX_Y,
                        qkvgbd: s + scratch::MIX_QKVGBD,
                        conv_q_w: w + b.q_conv1d,
                        conv_k_w: w + b.k_conv1d,
                        conv_v_w: w + b.v_conv1d,
                        a_log: w + b.a_log,
                        dt_bias: w + b.dt_bias,
                        state_base: st_base,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        snap_base,
                        snap_stride: GDP_TOTAL_STATE_BYTES,
                        slot_ids_ptr: s + scratch::SCALAR_SLOT_IDS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    true,
                )?;
            } else if multi_slot {
                // Fused multi-slot 1-tok/slot Conv1D + SiLU + L2-norm + beta/g + float4 rank-3 recurrence (-32 barriers!)
                self.push_k(
                    NcKernelId::MbGdpRecur,
                    [8, 24, max_b],
                    [256, 1, 1],
                    &PNcMbGdpRecur {
                        y: s + scratch::MIX_Y,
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
            } else if snap_gdp {
                // Fused split-dv Conv1D + SiLU + L2-norm + beta/g + Tree checkpoint rank-3 Householder recurrence
                // (1 launch for all B=1..8 linear ver4/ver8 AND arbitrary 8-node trees via SCALAR_TREE_PARENT ->
                //  eliminates 32 ConvSiluSnap launches & avoids +830 us 2-launch GdpTreeWyVerify overhead on ver8!)
                let snap_base = self.gdp_snap_va + (b.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
                self.push_k(
                    NcKernelId::GdpRecurSnap,
                    [8, 24, 1],
                    [256, 1, 1],
                    &PNcGdpRecurSnap {
                        y: s + scratch::MIX_Y,
                        qkvgbd: s + scratch::MIX_QKVGBD,
                        conv_q_w: w + b.q_conv1d,
                        conv_k_w: w + b.k_conv1d,
                        conv_v_w: w + b.v_conv1d,
                        a_log: w + b.a_log,
                        dt_bias: w + b.dt_bias,
                        state_base: st_base,
                        snap_base,
                        snap_stride: GDP_TOTAL_STATE_BYTES,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        tree_parent_ptr: s + scratch::SCALAR_TREE_PARENT,
                    },
                    true,
                )?;
            } else if lin_mode == LinearMode::Gemm {
                // Prefill: 100% token-parallel conv1d (MIX_QKVGBD -> IDX_SCORES)
                // followed by parallel GdpHistCommit // 192-CTA GdpWyRecur!
                self.push_k(
                    NcKernelId::GdpConvSiluPar,
                    [168, max_b.div_ceil(8), 1],
                    [32, 1, 1],
                    &PNcGdpConvSiluPar {
                        out_qkvgbd: s + scratch::IDX_SCORES,
                        in_qkvgbd: s + scratch::MIX_QKVGBD,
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
                    NcKernelId::GdpHistCommit,
                    [42, 1, 1],
                    [128, 1, 1],
                    &PNcGdpHistCommit {
                        in_qkvgbd: s + scratch::MIX_QKVGBD,
                        state_base: st_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    false,
                )?;
                self.push_k(
                    NcKernelId::GdpWyPrep,
                    [max_b.div_ceil(16), 24, 1],
                    [256, 1, 1],
                    &PNcGdpWyPrep {
                        wy_buf: s + scratch::WY_SCRATCH,
                        qkvgbd: s + scratch::IDX_SCORES,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                    },
                    true,
                )?;
                if let Some(tap_idx) = (self.gdp_snap_va != 0)
                    .then(|| {
                        TEACHER_GDP_LAYERS
                            .iter()
                            .position(|&l| l as u32 == b.mixer_idx)
                    })
                    .flatten()
                {
                    self.push_k(
                        NcKernelId::GdpWyRecurTap,
                        [4, 24, 1],
                        [128, 1, 1],
                        &PNcGdpWyRecurTap {
                            y: s + scratch::MIX_Y,
                            wy_buf: s + scratch::WY_SCRATCH,
                            state_s: st_base + GDP_STATE_S_OFF,
                            active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                            slot_stride: GDP_TOTAL_STATE_BYTES,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            snap_out: self.gdp_snap_va,
                            snap_mask_ptr: s + scratch::SCALAR_TEACHER_GDP_MASK,
                            tap_layer_idx: tap_idx as u32,
                            _pad: 0,
                        },
                        true,
                    )?;
                } else {
                    self.push_k(
                        NcKernelId::GdpWyRecur,
                        [4, 24, 1],
                        [128, 1, 1],
                        &PNcGdpWyRecur {
                            y: s + scratch::MIX_Y,
                            wy_buf: s + scratch::WY_SCRATCH,
                            state_s: st_base + GDP_STATE_S_OFF,
                            active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                            slot_stride: GDP_TOTAL_STATE_BYTES,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                        },
                        true,
                    )?;
                }
            } else {
                // Fused split-dv Conv1D + SiLU + L2-norm + beta/g + float4 rank-3 Householder recurrence (-32 launches on dec1!)
                self.push_k(
                    NcKernelId::GdpRecur,
                    [8, 24, 1],
                    [256, 1, 1],
                    &PNcGdpRecur {
                        y: s + scratch::MIX_Y,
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
            }
            self.push_k(
                NcKernelId::GdpGatedNorm,
                [24, max_b, 1],
                [32, 1, 1],
                &PNcGdpGatedNorm {
                    y: s + scratch::MIX_Y,
                    o_norm: w + b.o_norm,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    out_q_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                    out_q_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                },
                true,
            )?;
            self.push_nvfp4_linear(
                lin_mode,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::MIX_Y,
                self.block_wo_nvfp4[bi],
                HIDDEN_SIZE as u32,
                1536,
                0,
                false,
                true,
            )?;
        } else {
            debug_assert_eq!(b.mixer_kind, MIXER_DSA);
            let (kv_base, ik_base, ik_sc_base) = self.dsa_layer_bases_slot0(b.mixer_idx);
            if lin_mode == LinearMode::Gemm {
                // Wave A1 (2-way parallel; X_MXFP4 is already ready from fused WideWriteReadNorm!):
                // idx_wk(X_BUF->IDX_KW) // idx_q_norm(X_BUF->IDX_TMP)
                self.push_bf16_linear_w(
                    lin_mode,
                    max_b,
                    s + scratch::IDX_KW,
                    s + scratch::X_BUF,
                    w + b.idx_wk,
                    DSA_IDX_KW_DIM as u32,
                    HIDDEN_SIZE as u32,
                    false,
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
                // Wave A2 (2-way parallel): Nvfp4Gemm(w_qkv) // idx_k_norm(IDX_KW->IDX_IK)
                self.push_nvfp4_linear(
                    lin_mode,
                    max_b,
                    s + scratch::MIX_QKVGBD,
                    s + scratch::X_BUF,
                    self.block_wq_nvfp4[bi],
                    DSA_QKV_DIM as u32,
                    HIDDEN_SIZE as u32,
                    0,
                    false,
                    false,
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
                // Wave A3 (2-way parallel): DsaStoreFp8 // QuantMxfp8(IDX_TMP)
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
                        false,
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
                            aux_zero_buf: if max_b < 64 {
                                s + scratch::IDX_SCORES + 0x0200_0000
                            } else {
                                (s + scratch::IDX_SCORES) | 1
                            },
                        },
                        false,
                    )?;
                }
                self.push_k(
                    NcKernelId::QuantMxfp8,
                    [(HIDDEN_SIZE as u32).div_ceil(128), max_b, 1],
                    [128, 1, 1],
                    &PNcQuantMxfp8 {
                        out_data: s + scratch::X_MXFP8_DATA,
                        out_scales: s + scratch::X_MXFP8_SCALES,
                        x: s + scratch::IDX_TMP,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        k_in: HIDDEN_SIZE as u32,
                        x_stride: HIDDEN_SIZE as u32,
                        x_col_off: 0,
                        _pad: 0,
                    },
                    true,
                )?;
                self.push_mxfp8_linear(
                    lin_mode,
                    max_b,
                    s + scratch::IDX_IQ,
                    s + scratch::IDX_TMP,
                    w + b.idx_wq_b,
                    512,
                    HIDDEN_SIZE as u32,
                    false,
                )?;
            } else {
                // Decode1 / Multi4: 5 serial pre-attention kernels -> 2 parallel waves (NVFP4 w_qkv)!
                if lin_mode == LinearMode::Decode1 {
                    // Wave A: idx_wk(X_BUF->IDX_KW) // idx_q_norm(X_BUF->IDX_TMP) // w_qkv(NVFP4)
                    self.push_bf16_linear_w(
                        lin_mode,
                        max_b,
                        s + scratch::IDX_KW,
                        s + scratch::X_BUF,
                        w + b.idx_wk,
                        DSA_IDX_KW_DIM as u32,
                        HIDDEN_SIZE as u32,
                        false,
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
                        false,
                    )?;
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::MIX_QKVGBD,
                        s + scratch::X_BUF,
                        self.block_wq_nvfp4[bi],
                        DSA_QKV_DIM as u32,
                        HIDDEN_SIZE as u32,
                        0,
                        false,
                        true,
                    )?;
                    // Wave B: idx_k_norm(IDX_KW->IDX_IK) // idx_wq_b(IDX_TMP->IDX_IQ)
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
                        false,
                    )?;
                    self.push_mxfp8_linear(
                        lin_mode,
                        max_b,
                        s + scratch::IDX_IQ,
                        s + scratch::IDX_TMP,
                        w + b.idx_wq_b,
                        512,
                        HIDDEN_SIZE as u32,
                        false,
                    )?;
                } else {
                    // Multi4: Wave A1 = idx_wk // idx_q_norm (X_MXFP4 is already ready from fused WideWriteReadNorm!)
                    self.push_bf16_linear_w(
                        lin_mode,
                        max_b,
                        s + scratch::IDX_KW,
                        s + scratch::X_BUF,
                        w + b.idx_wk,
                        DSA_IDX_KW_DIM as u32,
                        HIDDEN_SIZE as u32,
                        false,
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
                    // Wave A2: Nvfp4GemmN32(w_qkv) // idx_k_norm // idx_wq_b
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::MIX_QKVGBD,
                        s + scratch::X_BUF,
                        self.block_wq_nvfp4[bi],
                        DSA_QKV_DIM as u32,
                        HIDDEN_SIZE as u32,
                        0,
                        false,
                        false,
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
                        false,
                    )?;
                    self.push_mxfp8_linear(
                        lin_mode,
                        max_b,
                        s + scratch::IDX_IQ,
                        s + scratch::IDX_TMP,
                        w + b.idx_wq_b,
                        512,
                        HIDDEN_SIZE as u32,
                        false,
                    )?;
                }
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
                            aux_zero_buf: if max_b < 64 {
                                s + scratch::IDX_SCORES + 0x0200_0000
                            } else {
                                (s + scratch::IDX_SCORES) | 1
                            },
                        },
                        true,
                    )?;
                }
            }
            let n_splits = if multi_slot {
                MQA_SPLITS_MB
            } else if snap_gdp {
                MQA_SPLITS_VERIFY
            } else if batched {
                MQA_SPLITS_PREFILL
            } else {
                MQA_SPLITS_DECODE
            };
            if multi_slot {
                self.push_k(
                    NcKernelId::MbDsaIndexScore,
                    [188, max_b, 1],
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
            } else if max_b >= 64 {
                // 32-Query-Per-CTA x 1-Wave K-Split FP8 TC Exact 1-Pass Prof-K Top-2048:
                // - Fit strictly in 1 wave at 2 CTAs/SM on 188-SM GB202 (376 CTAs/wave -> avoids 384>376 2-wave cliff!):
                //   B=1024 -> 11x32 = 352 CTAs (1 wave); B=512 -> 23x16 = 368 CTAs (1 wave).
                // - Pass 1 (`DsaIndexTopkFused`): O(1) 8,192-key stratified sample histogram (~20 us/L, 0 kv_len slope!)
                // - Pass 2 (`DsaIndexPfEmit`): the ONLY full kv_len FP8 TC scan (25.1 KiB SMEM, 1-compare FP32 filter,
                //   exact 0.0f cap at 2048, 64-entry coalesced SMEM flush -> ~100x fewer global atomics!)
                // - Pass 3 (`DsaIndexPfTies`): exact 2-level 16-bit radix select on L2-hot candidates + exact fallback!
                let q_blocks = max_b.div_ceil(32);
                let k_splits = (376u32 / q_blocks.max(1)).clamp(1, 24);
                let idx_params = PNcDsaIndexTopkFused {
                    topk_ids_out: s + scratch::IDX_TOPK_IDS,
                    cand_buf: s + scratch::IDX_SCORES,
                    iq: s + scratch::IDX_IQ,
                    idx_kw: s + scratch::IDX_KW,
                    ik_layer_base: ik_base,
                    ik_sc_layer_base: ik_sc_base,
                    active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                    slot_stride: self.dsa_slot_bytes,
                    pos_ptr: s + scratch::SCALAR_POS,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                };
                self.push_k(
                    NcKernelId::DsaIndexTopkFused,
                    [k_splits, q_blocks, 1],
                    [256, 1, 1],
                    &idx_params,
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaIndexPfEmit,
                    [k_splits, q_blocks, 1],
                    [256, 1, 1],
                    &idx_params,
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaIndexPfTies,
                    [max_b, 1, 1],
                    [256, 1, 1],
                    &idx_params,
                    true,
                )?;
                self.push_k(
                    NcKernelId::DsaMqaGroupPf,
                    [max_b.div_ceil(2), 1, 1],
                    [128, 1, 1],
                    &PNcDsaMqaGroupPf {
                        y_out: s + scratch::MIX_Y,
                        qkv: s + scratch::MIX_QKVGBD,
                        kv_layer_base: kv_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        slot_stride: self.dsa_slot_bytes,
                        topk_ids: s + scratch::IDX_TOPK_IDS,
                        union_scratch: s + scratch::IDX_SCORES,
                        pos_ptr: s + scratch::SCALAR_POS,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        out_q_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                    },
                    true,
                )?;
            } else {
                let tree_anc = if snap_gdp {
                    s + scratch::SCALAR_TREE_ANC_MASK
                } else {
                    0
                };
                // All-188-SM FP8 Tensor Core single-pass indexer (reads IK ONCE for all B <= 16)
                // + multi-CTA L2-hot 2-stage exact Top-2048!
                self.push_k(
                    NcKernelId::DsaIndexScoreBatch,
                    [376, 1, 1],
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
                        tree_anc_ptr: tree_anc,
                    },
                    true,
                )?;
                let topk_n_blk = if max_b <= 4 { 48u32 } else { 16u32 };
                self.push_k(
                    NcKernelId::DsaTopk2048Batch,
                    [topk_n_blk, max_b, 1],
                    [256, 1, 1],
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
                    NcKernelId::DsaTopk2048Ties,
                    [max_b, 1, 1],
                    [256, 1, 1],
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
                        tree_anc_ptr: tree_anc,
                        n_splits,
                        _pad: 0,
                    },
                    true,
                )?;
            }
            if multi_slot || max_b < 64 {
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
                        out_q_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                        out_q_scales: if batched { s + scratch::X_MXFP4_SCALES } else { 0 },
                    },
                    true,
                )?;
            }
            self.push_nvfp4_linear(
                lin_mode,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::MIX_Y,
                self.block_wo_nvfp4[bi],
                HIDDEN_SIZE as u32,
                4096,
                0,
                false,
                true,
            )?;
        }

        // Write mixer output into 3-stream wide residual, fused with FFN read (+ inline NVFP4 when batched)
        // or next block's mixer(+shortcut) / final readout (when FFN_NONE).
        if b.ffn_kind == FFN_DENSE || b.ffn_kind == FFN_MOE {
            self.push_k(
                NcKernelId::WideWriteReadNorm,
                [max_b, 1, 1],
                [256, 1, 1],
                &PNcWideWriteReadNorm {
                    streams: s + scratch::STREAMS,
                    write_logit: w + b.mixer_write_logit,
                    retention_logit: w + b.mixer_retention_logit,
                    y: s + scratch::UPDATE_BUF,
                    extra: 0,
                    out_x0: s + scratch::X_BUF,
                    read_logit0: w + b.ffn_read_logit,
                    norm_w0: w + b.ffn_norm,
                    out_x1_or_raw: 0,
                    read_logit1: 0,
                    norm_w1: 0,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    mode: 0,
                    q0_sc_off: (scratch::X_MXFP4_SCALES - scratch::X_MXFP4_DATA) as u32,
                    out_q0_data: if batched { s + scratch::X_MXFP4_DATA } else { 0 },
                    out_q1_data: 0,
                },
                true,
            )?;
        } else {
            self.push_block_end_write(
                hdr,
                b.mixer_write_logit,
                b.mixer_retention_logit,
                0,
                post_write,
                max_b,
                batched,
            )?;
        }

        // 3. FFN (Dense NVFP4 or Shared NVFP4 + Shortcut MXFP4 MoE; X_BUF + X_MXFP4 are already ready!)
        if b.ffn_kind == FFN_DENSE {
            self.push_nvfp4_linear_act(
                lin_mode,
                max_b,
                s + scratch::FFN_HIDDEN,
                s + scratch::X_BUF,
                self.block_ffn_w1_nvfp4[bi],
                DENSE_INTER as u32,
                HIDDEN_SIZE as u32,
                DENSE_INTER as u32,
                false,
                true,
                true,
            )?;
            self.push_nvfp4_linear(
                lin_mode,
                max_b,
                s + scratch::UPDATE_BUF,
                s + scratch::FFN_HIDDEN,
                self.block_ffn_w2_nvfp4[bi],
                HIDDEN_SIZE as u32,
                DENSE_INTER as u32,
                HIDDEN_SIZE as u32,
                true,
                true,
            )?;
            self.push_block_end_write(
                hdr,
                b.ffn_write_logit,
                b.ffn_retention_logit,
                0,
                post_write,
                max_b,
                batched,
            )?;
        } else if b.ffn_kind == FFN_MOE {
            // Shortcut MoE (reads pre-mixer SKIP_BUF) is 100% data-independent from Shared FFN
            // (reads post-mixer X_BUF, already produced by fused mixer WideWriteReadNorm!) until final WideWrite.
            match lin_mode {
                LinearMode::Decode1 => {
                    // Wave 1 (160 CTAs = 1 wave): exact BF16 router(512) // NVFP4 down_proj(768)
                    self.push_k(
                        NcKernelId::Bf16TailStrided,
                        [(NUM_EXPERTS as u32).div_ceil(8), max_b, 1],
                        [256, 1, 1],
                        &PNcBf16TailStrided {
                            out: s + scratch::ROUTER_DOWN,
                            x: s + scratch::SKIP_BUF,
                            w: w + b.router_w,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out: NUM_EXPERTS as u32,
                            k_in: HIDDEN_SIZE as u32,
                            out_stride: MOE_ROUTER_DOWN_DIM as u32,
                            out_col_off: 0,
                        },
                        false,
                    )?;
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTER_DOWN + ((NUM_EXPERTS as u64) * 4),
                        s + scratch::SKIP_BUF,
                        self.block_down_nvfp4[bi],
                        EXPERT_LATENT as u32,
                        HIDDEN_SIZE as u32,
                        MOE_ROUTER_DOWN_DIM as u32,
                        false,
                        true,
                    )?;
                    // Wave 2: MoeRouterTopk10(1 CTA) // shared ffn_w1(NVFP4 + fused relu2)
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
                            gsp_layer: self.block_ace_gsp[bi],
                            ace_thresh_ptr: s + scratch::SCALAR_ACE_THRESH,
                        },
                        false,
                    )?;
                    if hdr.has_mxcode_experts() {
                        self.push_k(
                            NcKernelId::QuantMxfp4,
                            [(EXPERT_LATENT as u32).div_ceil(128), max_b, 1],
                            [128, 1, 1],
                            &PNcQuantMxfp4 {
                                out_data: s + scratch::MOE_X_MXFP4_DATA,
                                out_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                x: s + scratch::ROUTER_DOWN,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                k_in: EXPERT_LATENT as u32,
                                x_stride: MOE_ROUTER_DOWN_DIM as u32,
                                x_col_off: NUM_EXPERTS as u32,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::FFN_HIDDEN,
                        s + scratch::X_BUF,
                        self.block_ffn_w1_nvfp4[bi],
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        false,
                        true,
                        true,
                    )?;
                    // Wave 3: shared ffn_w2(NVFP4) // MoeMxfp4UpDecode (320 CTAs, 1.6 KiB smem, 6 CTAs/SM!)
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::UPDATE_BUF,
                        s + scratch::FFN_HIDDEN,
                        self.block_ffn_w2_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        false,
                        false,
                        false,
                    )?;
                    if hdr.has_rco_experts() {
                        let up_k = NcKernelId::moe_rco_up_m8(b.w1_rco_qtype())
                            .ok_or(ExecError::MissingStaticInfo)?;
                        let dn_k = NcKernelId::moe_rco_down_m8(b.w2_rco_qtype())
                            .ok_or(ExecError::MissingStaticInfo)?;
                        let exp_stride = b.rco_expert_stride();
                        let tables_va = w + hdr.rco_tables_off();
                        self.push_k(
                            up_k,
                            [32, 10, 1],
                            [128, 1, 1],
                            &PNcMoeRcoUp {
                                mid_bf16: s + scratch::MOE_MID_BF16,
                                x_in: s + scratch::ROUTER_DOWN,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_tok: s + scratch::TOP_IDS,
                                csr_dst: 0,
                                tile_meta: 0,
                                tile_off: 0,
                                num_tiles: 0,
                                expert_stride: exp_stride,
                                x_stride: MOE_ROUTER_DOWN_DIM as u32,
                                x_col_off: NUM_EXPERTS as u32,
                                qtype: b.w1_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            dn_k,
                            [24, 10, 1],
                            [128, 1, 1],
                            &PNcMoeRcoDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_bf16: s + scratch::MOE_MID_BF16,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_dst: s + scratch::TOP_IDS,
                                tile_meta: 0,
                                tile_off: 0,
                                num_tiles: 0,
                                expert_stride: exp_stride,
                                w2_off: b.rco_w1_bytes(),
                                qtype: b.w2_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else if hdr.has_mxcode_experts() {
                        if !mxcode_cfg::is_valid(b.w1_mxcode_cfg()) || !mxcode_cfg::is_valid(b.w2_mxcode_cfg()) {
                            return Err(ExecError::MissingStaticInfo);
                        }
                        let exp_stride = b.mxcode_expert_stride();
                        self.push_k(
                            NcKernelId::MoeMxcodeUpTcM8,
                            [(EXPERT_INTER as u32) / 64, 10, 1],
                            [128, 1, 1],
                            &PNcMoeMxcodeUp {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::TOP_IDS,
                                csr_dst: 0,
                                tile_meta: 0,
                                tile_off: 0,
                                num_tiles: 0,
                                expert_stride: exp_stride,
                                cfg: b.w1_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            NcKernelId::MoeMxcodeDownTcM8,
                            [(EXPERT_LATENT as u32) / 32, 10, 1],
                            [64, 1, 1],
                            &PNcMoeMxcodeDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_data: s + scratch::MOE_MID_MXFP4,
                                mid_scales: s + scratch::MOE_MID_SCALES,
                                experts_base: w + b.experts_off,
                                csr_dst: s + scratch::TOP_IDS,
                                tile_meta: 0,
                                tile_off: 0,
                                num_tiles: 0,
                                expert_stride: exp_stride,
                                w2_off: b.mxcode_w1_bytes(),
                                cfg: b.w2_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else {
                        self.push_k(
                            NcKernelId::MoeMxfp4UpDecode,
                            [32, 10, 1],
                            [256, 1, 1],
                            &PNcMoeMxfp4Decode {
                                out: s + scratch::MOE_MID_BF16,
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
                            [48, 10, 1],
                            [128, 1, 1],
                            &PNcMoeMxfp4Decode {
                                out: s + scratch::MOE_PARTIAL,
                                x: s + scratch::MOE_MID_BF16,
                                experts_base: w + b.experts_off,
                                top_ids: s + scratch::TOP_IDS,
                                x_col_off: 0,
                                _pad: 0,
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
                            out_q_data: 0,
                            out_q_scales: 0,
                        },
                        true,
                    )?;
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTED_BUF,
                        s + scratch::NORMED_BUF,
                        self.block_up_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_LATENT as u32,
                        0,
                        false,
                        true,
                    )?;
                }
                LinearMode::Multi4 => {
                    // Both SKIP_BUF (+ SKIP_MXFP4) and X_BUF (+ X_MXFP4) are ALREADY ready from fused WideWriteReadNorm!
                    // Wave 1 (3-way parallel): router(BF16) // down_proj(N16) // shared_w1(N16 + relu2) (-1 serial barrier/layer!)
                    self.push_k(
                        NcKernelId::Bf16TailStrided,
                        [(NUM_EXPERTS as u32).div_ceil(8), max_b, 1],
                        [256, 1, 1],
                        &PNcBf16TailStrided {
                            out: s + scratch::ROUTER_DOWN,
                            x: s + scratch::SKIP_BUF,
                            w: w + b.router_w,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            n_out: NUM_EXPERTS as u32,
                            k_in: HIDDEN_SIZE as u32,
                            out_stride: MOE_ROUTER_DOWN_DIM as u32,
                            out_col_off: 0,
                        },
                        false,
                    )?;
                    {
                        let down_w = self.block_down_nvfp4[bi];
                        let down_scales =
                            down_w + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
                        self.push_k(
                            NcKernelId::Nvfp4GemmN16,
                            [(EXPERT_LATENT as u32).div_ceil(16), 1, 1],
                            [64, 1, 1],
                            &PNcMxfp4Gemm {
                                out: s + scratch::ROUTER_DOWN + ((NUM_EXPERTS as u64) * 4),
                                x_data: s + scratch::SKIP_MXFP4_DATA,
                                x_scales: s + scratch::SKIP_MXFP4_SCALES,
                                w_data: down_w,
                                w_scales: down_scales,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                n_out: EXPERT_LATENT as u32,
                                k_in: HIDDEN_SIZE as u32,
                                out_stride: MOE_ROUTER_DOWN_DIM as u32,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::FFN_HIDDEN,
                        s + scratch::X_BUF,
                        self.block_ffn_w1_nvfp4[bi],
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        false,
                        true,
                        true,
                    )?;
                    // Wave 2 (3-way parallel): MoeRouterTopk10 // QuantMxfp4 // QuantNvfp4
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
                            gsp_layer: self.block_ace_gsp[bi],
                            ace_thresh_ptr: s + scratch::SCALAR_ACE_THRESH,
                        },
                        false,
                    )?;
                    if !hdr.has_rco_experts() {
                        self.push_k(
                            NcKernelId::QuantMxfp4,
                            [(EXPERT_LATENT as u32).div_ceil(128), max_b, 1],
                            [128, 1, 1],
                            &PNcQuantMxfp4 {
                                out_data: s + scratch::MOE_X_MXFP4_DATA,
                                out_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                x: s + scratch::ROUTER_DOWN,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                k_in: EXPERT_LATENT as u32,
                                x_stride: MOE_ROUTER_DOWN_DIM as u32,
                                x_col_off: NUM_EXPERTS as u32,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_k(
                        NcKernelId::QuantNvfp4,
                        [(EXPERT_INTER as u32).div_ceil(128), max_b, 1],
                        [128, 1, 1],
                        &PNcQuantMxfp4 {
                            out_data: s + scratch::X_MXFP4_DATA,
                            out_scales: s + scratch::X_MXFP4_SCALES,
                            x: s + scratch::FFN_HIDDEN,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            k_in: EXPERT_INTER as u32,
                            x_stride: EXPERT_INTER as u32,
                            x_col_off: 0,
                            _pad: 0,
                        },
                        true,
                    )?;
                    // Wave 3 (2-way parallel): MoeGroupTiles (+ CoPrune) // shared_w2(N16)
                    // (hides 100% of single-CTA MoeGroupTiles latency behind shared_w2 & frees MoeUp from contention!)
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
                            top_weights: s + scratch::TOP_WEIGHTS,
                            coprune_cfg_ptr: if snap_gdp { s + scratch::SCALAR_COPRUNE_CFG } else { 0 },
                            anchor_mask: if multi_slot { u32::MAX } else { 0x01 },
                            _pad: 0,
                        },
                        false,
                    )?;
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::UPDATE_BUF,
                        s + scratch::FFN_HIDDEN,
                        self.block_ffn_w2_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        false,
                        false,
                        true,
                    )?;
                    // Wave 4: MoeUp (RCO or 6-CTA/SM MXFP4) solo on full GDDR7 BW!
                    let max_tiles: u32 = ((max_b * 10).min(NUM_EXPERTS as u32)) + (max_b * 10).div_ceil(32);
                    if hdr.has_rco_experts() {
                        let up_k = NcKernelId::moe_rco_up_m8(b.w1_rco_qtype())
                            .ok_or(ExecError::MissingStaticInfo)?;
                        let dn_k = NcKernelId::moe_rco_down_m8(b.w2_rco_qtype())
                            .ok_or(ExecError::MissingStaticInfo)?;
                        let exp_stride = b.rco_expert_stride();
                        let tables_va = w + hdr.rco_tables_off();
                        self.push_k(
                            up_k,
                            [32, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeRcoUp {
                                mid_bf16: s + scratch::MOE_MID_BF16,
                                x_in: s + scratch::ROUTER_DOWN,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                x_stride: MOE_ROUTER_DOWN_DIM as u32,
                                x_col_off: NUM_EXPERTS as u32,
                                qtype: b.w1_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            dn_k,
                            [24, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeRcoDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_bf16: s + scratch::MOE_MID_BF16,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                w2_off: b.rco_w1_bytes(),
                                qtype: b.w2_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else if hdr.has_mxcode_experts() {
                        if !mxcode_cfg::is_valid(b.w1_mxcode_cfg()) || !mxcode_cfg::is_valid(b.w2_mxcode_cfg()) {
                            return Err(ExecError::MissingStaticInfo);
                        }
                        let exp_stride = b.mxcode_expert_stride();
                        self.push_k(
                            NcKernelId::MoeMxcodeUpTcM8,
                            [(EXPERT_INTER as u32) / 64, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeMxcodeUp {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                cfg: b.w1_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            NcKernelId::MoeMxcodeDownTcM8,
                            [(EXPERT_LATENT as u32) / 32, max_tiles, 1],
                            [64, 1, 1],
                            &PNcMoeMxcodeDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_data: s + scratch::MOE_MID_MXFP4,
                                mid_scales: s + scratch::MOE_MID_SCALES,
                                experts_base: w + b.experts_off,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                w2_off: b.mxcode_w1_bytes(),
                                cfg: b.w2_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else {
                        self.push_k(
                            NcKernelId::MoeMxfp4UpTcM8,
                            [(EXPERT_INTER as u32) / 64, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeMxfp4UpTc {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                            },
                            true,
                        )?;
                        // Wave 4: MoeMxfp4DownTcM8
                        self.push_k(
                            NcKernelId::MoeMxfp4DownTcM8,
                            [(EXPERT_LATENT as u32) / 32, max_tiles, 1],
                            [64, 1, 1],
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
                    // Wave 5: MoeMixNormBatch with fused inline NVFP4 quant -> X_MXFP4 (-28 barriers!)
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
                            out_q_data: s + scratch::X_MXFP4_DATA,
                            out_q_scales: s + scratch::X_MXFP4_SCALES,
                        },
                        true,
                    )?;
                    // Wave 6: NVFP4 up_proj (3072 x 768, X_MXFP4 already ready!)
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTED_BUF,
                        s + scratch::NORMED_BUF,
                        self.block_up_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_LATENT as u32,
                        0,
                        false,
                        true,
                    )?;
                }
                LinearMode::Gemm => {
                    // Both MOE_X_MXFP4 (SKIP_BUF) and X_MXFP4 (X_BUF) are ALREADY ready from fused WideWriteReadNorm!
                    // Wave 1 (3-way parallel): exact BF16 router(512) // NVFP4 down_proj(768) // shared ffn_w1(+relu2)
                    self.push_bf16_linear_w(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTER_DOWN,
                        s + scratch::SKIP_BUF,
                        w + b.router_w,
                        NUM_EXPERTS as u32,
                        HIDDEN_SIZE as u32,
                        false,
                    )?;
                    {
                        let down_w = self.block_down_nvfp4[bi];
                        let down_scales =
                            down_w + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
                        self.push_k(
                            NcKernelId::Nvfp4Gemm,
                            [(EXPERT_LATENT as u32).div_ceil(64), max_b.div_ceil(32), 1],
                            [128, 1, 1],
                            &PNcMxfp4Gemm {
                                out: s + scratch::NORMED_BUF,
                                x_data: s + scratch::SKIP_MXFP4_DATA,
                                x_scales: s + scratch::SKIP_MXFP4_SCALES,
                                w_data: down_w,
                                w_scales: down_scales,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                n_out: EXPERT_LATENT as u32,
                                k_in: HIDDEN_SIZE as u32,
                                out_stride: EXPERT_LATENT as u32,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::FFN_HIDDEN,
                        s + scratch::X_BUF,
                        self.block_ffn_w1_nvfp4[bi],
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        false,
                        true,
                        true,
                    )?;
                    // Wave 2 (3-way parallel): MoeRouterTopk10(stride=512) // QuantMxfp4(NORMED_BUF->MOE_X_MXFP4) // QuantNvfp4(FFN_HIDDEN->X_MXFP4)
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
                            _pad: NUM_EXPERTS as u32,
                            gsp_layer: self.block_ace_gsp[bi],
                            ace_thresh_ptr: s + scratch::SCALAR_ACE_THRESH,
                        },
                        false,
                    )?;
                    if !hdr.has_rco_experts() {
                        self.push_k(
                            NcKernelId::QuantMxfp4,
                            [(EXPERT_LATENT as u32).div_ceil(128), max_b, 1],
                            [128, 1, 1],
                            &PNcQuantMxfp4 {
                                out_data: s + scratch::MOE_X_MXFP4_DATA,
                                out_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                x: s + scratch::NORMED_BUF,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                k_in: EXPERT_LATENT as u32,
                                x_stride: EXPERT_LATENT as u32,
                                x_col_off: 0,
                                _pad: 0,
                            },
                            false,
                        )?;
                    }
                    self.push_k(
                        NcKernelId::QuantNvfp4,
                        [(EXPERT_INTER as u32).div_ceil(128), max_b, 1],
                        [128, 1, 1],
                        &PNcQuantMxfp4 {
                            out_data: s + scratch::X_MXFP4_DATA,
                            out_scales: s + scratch::X_MXFP4_SCALES,
                            x: s + scratch::FFN_HIDDEN,
                            batch_ptr: s + scratch::SCALAR_BATCH,
                            k_in: EXPERT_INTER as u32,
                            x_stride: EXPERT_INTER as u32,
                            x_col_off: 0,
                            _pad: 0,
                        },
                        true,
                    )?;
                    // Wave 3 (2-way parallel): MoeGroupTiles // shared ffn_w2(Nvfp4GemmPf)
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
                            top_weights: if snap_gdp { s + scratch::TOP_WEIGHTS } else { 0 },
                            coprune_cfg_ptr: if snap_gdp { s + scratch::SCALAR_COPRUNE_CFG } else { 0 },
                            anchor_mask: if multi_slot { u32::MAX } else if snap_gdp { 0x01 } else { 0 },
                            _pad: 0,
                        },
                        false,
                    )?;
                    self.push_nvfp4_linear_act(
                        lin_mode,
                        max_b,
                        s + scratch::UPDATE_BUF,
                        s + scratch::FFN_HIDDEN,
                        self.block_ffn_w2_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_INTER as u32,
                        HIDDEN_SIZE as u32,
                        false,
                        false,
                        true,
                    )?;
                    // Wave 4 & 5: MoE Up + Down (CHNC3RCO BF16 TC or MXFP4 TC)
                    let max_tiles: u32 = ((max_b * 10).min(NUM_EXPERTS as u32)) + (max_b * 10).div_ceil(32);
                    if hdr.has_rco_experts() {
                        let exp_stride = b.rco_expert_stride();
                        let tables_va = w + hdr.rco_tables_off();
                        // IDX_SCORES (256 MiB) is 100% dead during FFN/MoE -> holds [10240, 4096] BF16 (80 MiB)!
                        self.push_k(
                            NcKernelId::MoeRcoUpPf,
                            [(EXPERT_INTER as u32) / 64, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeRcoUp {
                                mid_bf16: s + scratch::IDX_SCORES,
                                x_in: s + scratch::NORMED_BUF,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                x_stride: EXPERT_LATENT as u32,
                                x_col_off: 0,
                                qtype: b.w1_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            NcKernelId::MoeRcoDownPf,
                            [(EXPERT_LATENT as u32) / 64, max_tiles, 1],
                            [128, 1, 1],
                            &PNcMoeRcoDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_bf16: s + scratch::IDX_SCORES,
                                experts_base: w + b.experts_off,
                                tables_fp16: tables_va,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                w2_off: b.rco_w1_bytes(),
                                qtype: b.w2_rco_qtype() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else if hdr.has_mxcode_experts() {
                        if !mxcode_cfg::is_valid(b.w1_mxcode_cfg()) || !mxcode_cfg::is_valid(b.w2_mxcode_cfg()) {
                            return Err(ExecError::MissingStaticInfo);
                        }
                        let exp_stride = b.mxcode_expert_stride();
                        self.push_k(
                            NcKernelId::MoeMxcodeUpTc,
                            [(EXPERT_INTER as u32) / 128, max_tiles, 1],
                            [256, 1, 1],
                            &PNcMoeMxcodeUp {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                cfg: b.w1_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                        self.push_k(
                            NcKernelId::MoeMxcodeDownTc,
                            [(EXPERT_LATENT as u32) / 128, max_tiles, 1],
                            [256, 1, 1],
                            &PNcMoeMxcodeDown {
                                partial_out: s + scratch::MOE_PARTIAL,
                                mid_data: s + scratch::MOE_MID_MXFP4,
                                mid_scales: s + scratch::MOE_MID_SCALES,
                                experts_base: w + b.experts_off,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                                expert_stride: exp_stride,
                                w2_off: b.mxcode_w1_bytes(),
                                cfg: b.w2_mxcode_cfg() as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else {
                        self.push_k(
                            NcKernelId::MoeMxfp4UpTc,
                            [(EXPERT_INTER as u32) / 128, max_tiles, 1],
                            [256, 1, 1],
                            &PNcMoeMxfp4UpTc {
                                out_data: s + scratch::MOE_MID_MXFP4,
                                out_scales: s + scratch::MOE_MID_SCALES,
                                x_data: s + scratch::MOE_X_MXFP4_DATA,
                                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                                experts_base: w + b.experts_off,
                                csr_tok: s + scratch::CSR_TOK,
                                csr_dst: s + scratch::CSR_DST,
                                tile_meta: s + scratch::CSR_TILE_META,
                                tile_off: s + scratch::CSR_TILE_OFF,
                                num_tiles: s + scratch::CSR_NUM_TILES,
                            },
                            true,
                        )?;
                        // Wave 5: MoeMxfp4DownTc (BN=128)
                        self.push_k(
                            NcKernelId::MoeMxfp4DownTc,
                            [(EXPERT_LATENT as u32) / 128, max_tiles, 1],
                            [256, 1, 1],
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
                    // Wave 6: MoeMixNormBatch with fused inline NVFP4 quant -> X_MXFP4 (-28 barriers!)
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
                            out_q_data: s + scratch::X_MXFP4_DATA,
                            out_q_scales: s + scratch::X_MXFP4_SCALES,
                        },
                        true,
                    )?;
                    // Wave 7: NVFP4 up_proj (X_MXFP4 already ready!)
                    self.push_nvfp4_linear(
                        lin_mode,
                        max_b,
                        s + scratch::ROUTED_BUF,
                        s + scratch::NORMED_BUF,
                        self.block_up_nvfp4[bi],
                        HIDDEN_SIZE as u32,
                        EXPERT_LATENT as u32,
                        0,
                        false,
                        true,
                    )?;
                }
            }
            self.push_block_end_write(
                hdr,
                b.ffn_write_logit,
                b.ffn_retention_logit,
                s + scratch::ROUTED_BUF,
                post_write,
                max_b,
                batched,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_body(
        &mut self,
        hdr: &NemoChonkHeader,
        lin_mode: LinearMode,
        multi_slot: bool,
        snap_gdp: bool,
        capture_taps: bool,
        max_b: u32,
    ) -> Result<GraphSlice, ExecError> {
        let s = self.scratch_va;
        let save_raw = (!multi_slot || snap_gdp) && self.mtp_enabled;
        let slice = self.begin_pdl_slice();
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
            let post_write = if bi + 1 < NUM_BLOCKS {
                PostWriteRead::NextBlock(bi + 1)
            } else {
                PostWriteRead::FinalReadout { save_raw }
            };
            self.record_block(
                hdr,
                bi,
                lin_mode,
                multi_slot,
                snap_gdp,
                capture_taps,
                max_b,
                bi > 0,
                post_write,
            )?;
        }
        // Final block_readout tap (`tl == 39` -> `h_final` in `X_BUF`, already written by block 39's fused FinalReadout!)
        if capture_taps {
            if self.df_enabled {
                for (slot_idx, &tl) in hdr.dflash2.target_layers.iter().enumerate() {
                    if tl as usize == NUM_BLOCKS - 1 {
                        self.push_k(
                            NcKernelId::DfTapCopy,
                            [3, max_b, 1],
                            [256, 1, 1],
                            &PNcDfTapCopy {
                                taps_out: self.df_taps_va,
                                x_in: s + scratch::X_BUF,
                                batch_ptr: s + scratch::SCALAR_BATCH,
                                tap_idx: slot_idx as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
            } else if self.gdp_snap_va != 0
                && lin_mode == LinearMode::Gemm
                && !multi_slot
                && !snap_gdp
            {
                for (slot_idx, &tl) in DF_TARGET_LAYERS.iter().enumerate() {
                    if tl as usize == NUM_BLOCKS - 1 {
                        self.push_k(
                            NcKernelId::DfTapCopy,
                            [3, max_b, 1],
                            [256, 1, 1],
                            &PNcDfTapCopy {
                                taps_out: self.gdp_snap_va + TEACHER_DF_TAPS_SNAP_OFF,
                                x_in: s + scratch::X_BUF,
                                batch_ptr: s + scratch::SCALAR_TEACHER_DF_TAPS,
                                tap_idx: slot_idx as u32,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
            }
        }
        self.end_pdl_slice(slice)
    }
}
