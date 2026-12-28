//! DFlash-2, DASH, and Windowed-MTP speculative graph recording for [`NemoChonkEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use inference::nemochonk::{
    DASH_FLAG_DFLY2_DSA, DASH_FLAG_GDP_READER, DASH_GDP_OUT_DIM, DF_BLOCK_SIZE, DF_CONV_PROJ_DIM, DF_INTER, DF_KV_DIM, DF_NUM_DRAFTS, DF_NUM_LAYERS, DF_NUM_TAPS, DF_Q_DIM, DF_Q_HEADS, DF_QKV_DIM, DF_RING_LAYER_OFFS, DF_RING_SLOT_BYTES, DF_RMS_NORM_EPS, DF_SEL_RANK, DSA_QKV_DIM, DSA_TOPK, EXPERT_INTER, EXPERT_LATENT, GDP_LAYER_STATE_BYTES, GDP_STATE_S_OFF, GDP_TOTAL_STATE_BYTES, HIDDEN_SIZE, LM_HEAD_GRID, MOE_ROUTER_DOWN_DIM, MTP_WIN_SLOT_BYTES, NUM_DSA_LAYERS, NUM_EXPERTS, NUM_GDP_LAYERS, NcKernelId, NemoChonkHeader, PNcAddResidualNorm, PNcBf16Linear, PNcBf16TailStrided, PNcDashDfly2Attn, PNcDashDmtpInit, PNcDashGdpRead, PNcDashSlimLmHead, PNcDfCheckAccept, PNcDfConv4PostAddNorm, PNcDfConv4Pre, PNcDfInitBlock, PNcDfLmHeadTop32I8, PNcDfQkNormRopeKv, PNcDfRmsNorm, PNcDfSelectWalk, PNcDfSwiglu, PNcDfWindowGqa, PNcDsaMqaReduce, PNcGdpCommitFactors, PNcLmHeadSample1I8, PNcLmHeadSample2, PNcMoeGroupTiles, PNcMoeMixNormBatch, PNcMoeMxfp4Decode, PNcMoeMxfp4DownTc, PNcMoeMxfp4UpTc, PNcMoeRouter, PNcMtpCombine, PNcMtpDsaMqaWin, PNcMtpDsaStoreWin, PNcMxfp4Gemm, PNcMxfp8Gemm, PNcQuantMxfp4, PNcQuantMxfp8, PNcQuantXToQ2, PNcRmsNormDual, VOCAB_SIZE, scratch,
};

use super::{
    NemoChonkEngine, LinearMode, MQA_SPLITS_DECODE, NC_MTP_SLOTS,
};

impl NemoChonkEngine {
    pub(super) fn record_df_commit(
        &mut self,
        hdr: &NemoChonkHeader,
        max_b: u32,
        use_n32: bool,
    ) -> Result<GraphSlice, ExecError> {
        let dfh = &hdr.dflash2;
        let w = self.weights_va;
        let s = self.scratch_va;
        let taps_k = (DF_NUM_TAPS * HIDDEN_SIZE) as u32; // 15,360
        let h = HIDDEN_SIZE as u32;
        let kv_out = (2 * DF_KV_DIM) as u32; // 2,048

        let slice = self.begin_pdl_slice();
        // 1. Quantize DF_TAPS[0..B, 15360] -> MXFP8
        self.push_k(
            NcKernelId::QuantMxfp8,
            [taps_k.div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp8 {
                out_data: s + scratch::DF_FC_X_DATA,
                out_scales: s + scratch::DF_FC_X_SCALES,
                x: self.df_taps_va,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: taps_k,
                x_stride: taps_k,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // 2. fc [3072, 15360] MXFP8 -> DF_HCTX
        let fc_d = w + dfh.fc;
        let fc_sc = fc_d + (HIDDEN_SIZE * DF_NUM_TAPS * HIDDEN_SIZE) as u64;
        if use_n32 {
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [h.div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_HCTX,
                    x_data: s + scratch::DF_FC_X_DATA,
                    x_scales: s + scratch::DF_FC_X_SCALES,
                    w_data: fc_d,
                    w_scales: fc_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out: h,
                    k_in: taps_k,
                },
                true,
            )?;
        } else {
            self.push_k(
                NcKernelId::Mxfp8Gemm,
                [h.div_ceil(64), max_b.div_ceil(32), 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_HCTX,
                    x_data: s + scratch::DF_FC_X_DATA,
                    x_scales: s + scratch::DF_FC_X_SCALES,
                    w_data: fc_d,
                    w_scales: fc_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out: h,
                    k_in: taps_k,
                },
                true,
            )?;
        }
        // 3. hidden_norm -> DF_HCTX_NORM + quantize once for all 5 layers' KV projections
        self.push_k(
            NcKernelId::DfRmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcDfRmsNorm {
                out_f32: s + scratch::DF_HCTX_NORM,
                x_f32: s + scratch::DF_HCTX,
                norm_w: w + dfh.hidden_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
                eps: DF_RMS_NORM_EPS,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::QuantMxfp8,
            [h.div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp8 {
                out_data: s + scratch::X_MXFP8_DATA,
                out_scales: s + scratch::X_MXFP8_SCALES,
                x: s + scratch::DF_HCTX_NORM,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: h,
                x_stride: h,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // 4. For each of 5 DFlash-2 layers: KV slice of fused w_qkv -> k_norm + optional RoPE + FP8 ring
        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let kv_w_d = w + dlo.w_qkv + (DF_Q_DIM * HIDDEN_SIZE) as u64;
            let kv_w_sc = w
                + dlo.w_qkv
                + (DF_QKV_DIM * HIDDEN_SIZE) as u64
                + (DF_Q_DIM * (HIDDEN_SIZE / 32)) as u64;
            if use_n32 {
                self.push_k(
                    NcKernelId::Mxfp8GemmN32,
                    [kv_out.div_ceil(32), 1, 1],
                    [128, 1, 1],
                    &PNcMxfp8Gemm {
                        out: s + scratch::DF_KV_OUT,
                        x_data: s + scratch::X_MXFP8_DATA,
                        x_scales: s + scratch::X_MXFP8_SCALES,
                        w_data: kv_w_d,
                        w_scales: kv_w_sc,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: kv_out,
                        k_in: h,
                    },
                    true,
                )?;
            } else {
                self.push_k(
                    NcKernelId::Mxfp8Gemm,
                    [kv_out.div_ceil(64), max_b.div_ceil(32), 1],
                    [128, 1, 1],
                    &PNcMxfp8Gemm {
                        out: s + scratch::DF_KV_OUT,
                        x_data: s + scratch::X_MXFP8_DATA,
                        x_scales: s + scratch::X_MXFP8_SCALES,
                        w_data: kv_w_d,
                        w_scales: kv_w_sc,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        n_out: kv_out,
                        k_in: h,
                    },
                    true,
                )?;
            }
            self.push_k(
                NcKernelId::DfQkNormRopeKv,
                [8, max_b, 1],
                [32, 1, 1],
                &PNcDfQkNormRopeKv {
                    qkv_in: s + scratch::DF_KV_OUT,
                    q_norm: w + dlo.q_norm,
                    k_norm: w + dlo.k_norm,
                    q_rot_out: 0,
                    k_or_ring: self.df_rings_va + DF_RING_LAYER_OFFS[dl],
                    v_blk_out: 0,
                    pos_ptr: s + scratch::SCALAR_POS,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    ring_len: dlo.window_len,
                    use_rope: dlo.use_rope,
                    mode: 0,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;
        }
        self.end_pdl_slice(slice)
    }

    pub(super) fn record_df_draft(&mut self, hdr: &NemoChonkHeader) -> Result<GraphSlice, ExecError> {
        let dfh = &hdr.dflash2;
        let w = self.weights_va;
        let s = self.scratch_va;
        let h = HIDDEN_SIZE as u32;
        let bs = DF_BLOCK_SIZE as u32;
        let slots = DF_NUM_DRAFTS as u32;
        let lm_head_i8 = w + hdr.lm_head_off;
        let lm_head_scales = lm_head_i8 + (VOCAB_SIZE * HIDDEN_SIZE) as u64;

        let slice = self.begin_pdl_slice();
        // 1. Init DF_X[0..15] from anchor + mask_token_id & write SCALAR_DF_DRAFT_IDS[0] = anchor
        self.push_k(
            NcKernelId::DfInitBlock,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfInitBlock {
                out_buf: s + scratch::DF_X,
                embed_table: self.embed_va,
                ids_or_anchor: s + scratch::SCALAR_DF_ANCHOR,
                draft_ids_out: s + scratch::SCALAR_DF_DRAFT_IDS,
                mask_token_id: dfh.mask_token_id,
                mode: 0,
            },
            true,
        )?;
        // 2. Layer-0 input RMSNorm -> DF_XN
        self.push_k(
            NcKernelId::DfRmsNorm,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfRmsNorm {
                out_f32: s + scratch::DF_XN,
                x_f32: s + scratch::DF_X,
                norm_w: w + dfh.layers[0].in_norm,
                batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                eps: DF_RMS_NORM_EPS,
                _pad: 0,
            },
            true,
        )?;

        // 3. Five DFlash-2 layers (4-tap dynamic convs + MXFP8 QMMA.SF + bidirectional SWA/Global GQA)
        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            // Attention conv pre
            self.push_k(
                NcKernelId::Bf16Gemm,
                [(DF_CONV_PROJ_DIM as u32).div_ceil(64), 1, 1],
                [128, 1, 1],
                &PNcBf16Linear {
                    out: s + scratch::DF_DYN,
                    x: s + scratch::DF_XN,
                    w: w + dlo.attn_conv_proj,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: DF_CONV_PROJ_DIM as u32,
                    k_in: h,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DfConv4Pre,
                [12, bs, 1],
                [256, 1, 1],
                &PNcDfConv4Pre {
                    conv_out: s + scratch::DF_CONV,
                    x_in: s + scratch::DF_XN,
                    dyn_in: s + scratch::DF_DYN,
                    base_bf16: w + dlo.attn_conv_base,
                    block_size: bs,
                    _pad: 0,
                },
                true,
            )?;
            // QKV MXFP8
            self.push_k(
                NcKernelId::QuantMxfp8,
                [h.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp8 {
                    out_data: s + scratch::X_MXFP8_DATA,
                    out_scales: s + scratch::X_MXFP8_SCALES,
                    x: s + scratch::DF_CONV,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let qkv_d = w + dlo.w_qkv;
            let qkv_sc = qkv_d + (DF_QKV_DIM * HIDDEN_SIZE) as u64;
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [(DF_QKV_DIM as u32).div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_QKV,
                    x_data: s + scratch::X_MXFP8_DATA,
                    x_scales: s + scratch::X_MXFP8_SCALES,
                    w_data: qkv_d,
                    w_scales: qkv_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: DF_QKV_DIM as u32,
                    k_in: h,
                },
                true,
            )?;
            // QK-norm + optional RoPE
            self.push_k(
                NcKernelId::DfQkNormRopeKv,
                [32, bs, 1],
                [32, 1, 1],
                &PNcDfQkNormRopeKv {
                    qkv_in: s + scratch::DF_QKV,
                    q_norm: w + dlo.q_norm,
                    k_norm: w + dlo.k_norm,
                    q_rot_out: s + scratch::DF_Q_ROT,
                    k_or_ring: s + scratch::DF_K_BLK,
                    v_blk_out: s + scratch::DF_V_BLK,
                    pos_ptr: s + scratch::SCALAR_DF_CTX_LEN,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    active_slot_ptr: 0,
                    ring_slot_stride: 0,
                    ring_len: dlo.window_len,
                    use_rope: dlo.use_rope,
                    mode: 1,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;
            // Bidirectional Window/Global GQA (24 Q / 8 KV)
            self.push_k(
                NcKernelId::DfWindowGqa,
                [DF_Q_HEADS as u32, 1, 1],
                [256, 1, 1],
                &PNcDfWindowGqa {
                    attn_out: s + scratch::DF_ATTN_OUT,
                    q_rot: s + scratch::DF_Q_ROT,
                    k_blk: s + scratch::DF_K_BLK,
                    v_blk: s + scratch::DF_V_BLK,
                    ring_layer: self.df_rings_va + DF_RING_LAYER_OFFS[dl],
                    ctx_len_ptr: s + scratch::SCALAR_DF_CTX_LEN,
                    active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    window_len: dlo.window_len,
                    ring_len: dlo.window_len,
                    block_size: bs,
                    _pad: 0,
                },
                true,
            )?;
            // o_proj MXFP8
            self.push_k(
                NcKernelId::QuantMxfp8,
                [(DF_Q_DIM as u32).div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp8 {
                    out_data: s + scratch::X_MXFP8_DATA,
                    out_scales: s + scratch::X_MXFP8_SCALES,
                    x: s + scratch::DF_ATTN_OUT,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: DF_Q_DIM as u32,
                    x_stride: DF_Q_DIM as u32,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let o_d = w + dlo.w_o;
            let o_sc = o_d + (HIDDEN_SIZE * DF_Q_DIM) as u64;
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [h.div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_SUB_OUT,
                    x_data: s + scratch::X_MXFP8_DATA,
                    x_scales: s + scratch::X_MXFP8_SCALES,
                    w_data: o_d,
                    w_scales: o_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: h,
                    k_in: DF_Q_DIM as u32,
                },
                true,
            )?;
            // Attention conv post + residual add + post_attn_norm
            self.push_k(
                NcKernelId::DfConv4PostAddNorm,
                [bs, 1, 1],
                [256, 1, 1],
                &PNcDfConv4PostAddNorm {
                    res_inout: s + scratch::DF_X,
                    h_out: s + scratch::DF_XN,
                    sub_in: s + scratch::DF_SUB_OUT,
                    dyn_in: s + scratch::DF_DYN,
                    base_bf16: w + dlo.attn_conv_base,
                    norm_w: w + dlo.post_attn_norm,
                    block_size: bs,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;

            // MLP conv pre
            self.push_k(
                NcKernelId::Bf16Gemm,
                [(DF_CONV_PROJ_DIM as u32).div_ceil(64), 1, 1],
                [128, 1, 1],
                &PNcBf16Linear {
                    out: s + scratch::DF_DYN,
                    x: s + scratch::DF_XN,
                    w: w + dlo.mlp_conv_proj,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: DF_CONV_PROJ_DIM as u32,
                    k_in: h,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DfConv4Pre,
                [12, bs, 1],
                [256, 1, 1],
                &PNcDfConv4Pre {
                    conv_out: s + scratch::DF_CONV,
                    x_in: s + scratch::DF_XN,
                    dyn_in: s + scratch::DF_DYN,
                    base_bf16: w + dlo.mlp_conv_base,
                    block_size: bs,
                    _pad: 0,
                },
                true,
            )?;
            // Gate+Up MXFP8
            self.push_k(
                NcKernelId::QuantMxfp8,
                [h.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp8 {
                    out_data: s + scratch::X_MXFP8_DATA,
                    out_scales: s + scratch::X_MXFP8_SCALES,
                    x: s + scratch::DF_CONV,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let gu_d = w + dlo.w_gu;
            let gu_sc = gu_d + (2 * DF_INTER * HIDDEN_SIZE) as u64;
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [((2 * DF_INTER) as u32).div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_MLP_GU,
                    x_data: s + scratch::X_MXFP8_DATA,
                    x_scales: s + scratch::X_MXFP8_SCALES,
                    w_data: gu_d,
                    w_scales: gu_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: (2 * DF_INTER) as u32,
                    k_in: h,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DfSwiglu,
                [(DF_INTER as u32) / 256, bs, 1],
                [256, 1, 1],
                &PNcDfSwiglu {
                    out_f32: s + scratch::DF_MLP_ACT,
                    gu_f32: s + scratch::DF_MLP_GU,
                    block_size: bs,
                    _pad: 0,
                },
                true,
            )?;
            // Down MXFP8
            self.push_k(
                NcKernelId::QuantMxfp8,
                [(DF_INTER as u32).div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp8 {
                    out_data: s + scratch::X_MXFP8_DATA,
                    out_scales: s + scratch::X_MXFP8_SCALES,
                    x: s + scratch::DF_MLP_ACT,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: DF_INTER as u32,
                    x_stride: DF_INTER as u32,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let dn_d = w + dlo.w_down;
            let dn_sc = dn_d + (HIDDEN_SIZE * DF_INTER) as u64;
            self.push_k(
                NcKernelId::Mxfp8GemmN32,
                [h.div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp8Gemm {
                    out: s + scratch::DF_SUB_OUT,
                    x_data: s + scratch::X_MXFP8_DATA,
                    x_scales: s + scratch::X_MXFP8_SCALES,
                    w_data: dn_d,
                    w_scales: dn_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: h,
                    k_in: DF_INTER as u32,
                },
                true,
            )?;
            // MLP conv post + residual add + next layer in_norm (or final_norm)
            let next_norm = if dl + 1 < DF_NUM_LAYERS {
                w + dfh.layers[dl + 1].in_norm
            } else {
                w + dfh.final_norm
            };
            self.push_k(
                NcKernelId::DfConv4PostAddNorm,
                [bs, 1, 1],
                [256, 1, 1],
                &PNcDfConv4PostAddNorm {
                    res_inout: s + scratch::DF_X,
                    h_out: s + scratch::DF_XN,
                    sub_in: s + scratch::DF_SUB_OUT,
                    dyn_in: s + scratch::DF_DYN,
                    base_bf16: w + dlo.mlp_conv_base,
                    norm_w: next_norm,
                    block_size: bs,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;
        }

        // 4. Basalt Q2 LM head screen + exact INT8 top-32 on DF_XN[1..15] (15 draft slots)
        let x_draft_rows = s + scratch::DF_XN + (HIDDEN_SIZE * 4) as u64;
        self.push_k(
            NcKernelId::QuantXToQ2,
            [slots.div_ceil(8) * 8, 1, 1],
            [128, 1, 1],
            &PNcQuantXToQ2 {
                q2_xi: s + scratch::SCREEN_Q2_XI,
                q2_xd: s + scratch::SCREEN_Q2_XD,
                q2_xs: s + scratch::SCREEN_Q2_XS,
                q2_bad: s + scratch::SCREEN_Q2_BAD,
                x_final: x_draft_rows,
                batch_ptr: s + scratch::SCALAR_DF_SLOTS15,
                sample_cnt_ptr: s + scratch::SCALAR_DF_SLOTS15,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadScreen1Q2Multi,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PNcLmHeadSample1I8 {
                vals_out: s + scratch::SCREEN_CAND_VALS,
                ids_out: s + scratch::SCREEN_CAND_IDS,
                x_final: s + scratch::SCREEN_Q2_XI,
                lm_head_i8: self.lm_head_q2_va,
                lm_head_scales: self.lm_head_q2_scales_va,
                batch_ptr: s + scratch::SCALAR_DF_SLOTS15,
                sample_cnt_ptr: s + scratch::SCALAR_DF_SLOTS15,
                inv_temp_arr: s + scratch::SCALAR_DF_ZEROS,
                seed_arr: s + scratch::SCALAR_DF_ZEROS,
                pos_arr: s + scratch::SCALAR_DF_ZEROS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                q2_perm: self.lm_head_q2_perm_va,
                n_tiles_ptr: s + scratch::SCALAR_DRAFT_Q2_TILES,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::DfLmHeadTop32I8,
            [slots, 1, 1],
            [512, 1, 1],
            &PNcDfLmHeadTop32I8 {
                vals_out: s + scratch::DF_TOP32_VALS,
                ids_out: s + scratch::DF_TOP32_IDS,
                cand_vals: s + scratch::SCREEN_CAND_VALS,
                cand_ids: s + scratch::SCREEN_CAND_IDS,
                x_final: x_draft_rows,
                lm_head_i8,
                lm_head_scales,
                num_slots: slots,
                _pad: 0,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )?;
        // 5. CandidateSelector hidden_projection [256, 3072] + 32-warp greedy/ZE walk
        self.push_k(
            NcKernelId::Bf16Gemm,
            [(DF_SEL_RANK as u32).div_ceil(64), 1, 1],
            [128, 1, 1],
            &PNcBf16Linear {
                out: s + scratch::DF_SEL_H,
                x: x_draft_rows,
                w: w + dfh.sel_h_proj,
                batch_ptr: s + scratch::SCALAR_DF_SLOTS15,
                n_out: DF_SEL_RANK as u32,
                k_in: h,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::DfSelectWalk,
            [1, 1, 1],
            [1024, 1, 1],
            &PNcDfSelectWalk {
                draft_ids_out: s + scratch::SCALAR_DF_DRAFT_IDS,
                cand_vals: s + scratch::DF_TOP32_VALS,
                cand_ids: s + scratch::DF_TOP32_IDS,
                sel_h: s + scratch::DF_SEL_H,
                pred_cb: w + dfh.sel_pred_cb,
                succ_cb: w + dfh.sel_succ_cb,
                num_slots: slots,
                _pad: 0,
                inv_temp_ptr: s + scratch::SCALAR_INV_TEMP,
                seed_ptr: s + scratch::SCALAR_SEED,
                pos_ptr: s + scratch::SCALAR_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )?;
        // 6. Stage EMBED_BF16[0..verify_b-1] from VRAM embed_va for zero-host-roundtrip target verify!
        self.push_k(
            NcKernelId::DfInitBlock,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfInitBlock {
                out_buf: s + scratch::EMBED_BF16,
                embed_table: self.embed_va,
                ids_or_anchor: s + scratch::SCALAR_DF_DRAFT_IDS,
                draft_ids_out: s + scratch::SCALAR_DF_VERIFY_B,
                mask_token_id: dfh.mask_token_id,
                mode: 1,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    /// Record single-submit DASH + DMTP + DFly2 + SlimSpec (`r=384`) hybrid block drafter slice.
    /// Zero drafter KV cache: reads target GDP states in-place (`DashGdpRead`) and target DSA
    /// top-2048 FP8 KV latents (`DashDfly2Attn`), and runs full-262K NVFP4 SlimSpec head (`DashSlimLmHead`).
    pub(super) fn record_dash_draft(&mut self, hdr: &NemoChonkHeader) -> Result<GraphSlice, ExecError> {
        let dh = &hdr.dash;
        let w = self.weights_va;
        let s = self.scratch_va;
        let h = HIDDEN_SIZE as u32;
        let bs = DF_BLOCK_SIZE as u32;
        let inter = dh.inter_size;
        let use_dmtp = hdr.has_dash_dmtp() && self.mtp_enabled;
        let use_slim = hdr.has_dash_slimspec();
        let eps_bits = DF_RMS_NORM_EPS.to_bits();

        let slice = self.begin_pdl_slice();

        // 1. Optional DMTP T1 zero-init rank-256 bottleneck residual from frozen native MTP `MTP_H_CUR`
        let delta_va = if use_dmtp {
            let dr = dh.dmtp_rank;
            self.push_k(
                NcKernelId::DfRmsNorm,
                [1, 1, 1],
                [256, 1, 1],
                &PNcDfRmsNorm {
                    out_f32: s + scratch::DF_XN,
                    x_f32: s + scratch::MTP_H_CUR,
                    norm_w: w + dh.dmtp_norm,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    eps: DF_RMS_NORM_EPS,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::QuantNvfp4,
                [h.div_ceil(128), 1, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_XN,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let dn_d = w + dh.dmtp_w_down;
            let dn_sc = dn_d + ((dr as u64) * (h as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [dr.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_DMTP_MID,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: dn_d,
                    w_scales: dn_sc,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    n_out: dr,
                    k_in: h,
                    out_stride: dr,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DashDmtpInit,
                [1, 1, 1],
                [256, 1, 1],
                &PNcDashDmtpInit {
                    out_buf: s + scratch::DF_DMTP_MID,
                    aux_in: 0,
                    sub_or_delta: 0,
                    norm_or_ids: 0,
                    t1_or_extra: 0,
                    draft_ids_out: 0,
                    param0: dr,
                    param1: 1,
                    mode: 1, // in-place SiLU
                    eps_bits,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::QuantNvfp4,
                [dr.div_ceil(128), 1, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_DMTP_MID,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    k_in: dr,
                    x_stride: dr,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let up_d = w + dh.dmtp_w_up;
            let up_sc = up_d + ((h as u64) * (dr as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [h.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_DMTP_DELTA,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: up_d,
                    w_scales: up_sc,
                    batch_ptr: s + scratch::SCALAR_DF_ONE,
                    n_out: h,
                    k_in: dr,
                    out_stride: h,
                    _pad: 0,
                },
                true,
            )?;
            s + scratch::DF_DMTP_DELTA
        } else {
            0
        };

        // 2. Dual-anchor block init: [E(A), E(T1)+Delta, E(MASK)..] (or [E(A), E(MASK)..])
        self.push_k(
            NcKernelId::DashDmtpInit,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDashDmtpInit {
                out_buf: s + scratch::DF_X,
                aux_in: self.embed_va,
                sub_or_delta: delta_va,
                norm_or_ids: s + scratch::SCALAR_DF_ANCHOR,
                t1_or_extra: if use_dmtp {
                    s + scratch::SCALAR_DF_DRAFT_IDS + 4
                } else {
                    0
                },
                draft_ids_out: s + scratch::SCALAR_DF_DRAFT_IDS,
                param0: dh.mask_token_id,
                param1: bs,
                mode: 0,
                eps_bits,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::DfRmsNorm,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfRmsNorm {
                out_f32: s + scratch::DF_XN,
                x_f32: s + scratch::DF_X,
                norm_w: w + dh.layers[0].in_norm,
                batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                eps: DF_RMS_NORM_EPS,
                _pad: 0,
            },
            true,
        )?;

        // 3. Compact NVFP4 hybrid draft layers: DFly2 Shared-DSA Attn -> DASH GDP State Reader -> SwiGLU MLP
        let n_layers = dh.num_layers as usize;
        for dl in 0..n_layers {
            let l = &dh.layers[dl];
            // QKV NVFP4
            self.push_k(
                NcKernelId::QuantNvfp4,
                [h.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_XN,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let qkv_d = w + l.w_qkv;
            let qkv_sc = qkv_d + ((DF_QKV_DIM * HIDDEN_SIZE) / 2) as u64;
            self.push_k(
                NcKernelId::Nvfp4Gemm,
                [(DF_QKV_DIM as u32).div_ceil(64), 1, 1],
                [128, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_QKV,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: qkv_d,
                    w_scales: qkv_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: DF_QKV_DIM as u32,
                    k_in: h,
                    out_stride: DF_QKV_DIM as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DfQkNormRopeKv,
                [32, bs, 1],
                [32, 1, 1],
                &PNcDfQkNormRopeKv {
                    qkv_in: s + scratch::DF_QKV,
                    q_norm: w + l.q_norm,
                    k_norm: w + l.k_norm,
                    q_rot_out: s + scratch::DF_Q_ROT,
                    k_or_ring: s + scratch::DF_K_BLK,
                    v_blk_out: s + scratch::DF_V_BLK,
                    pos_ptr: s + scratch::SCALAR_DF_CTX_LEN,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    active_slot_ptr: 0,
                    ring_slot_stride: 0,
                    ring_len: 0,
                    use_rope: l.use_rope,
                    mode: 1,
                    eps: DF_RMS_NORM_EPS,
                },
                true,
            )?;
            // DFly2 shared target DSA top-2048 + bidirectional block GQA (0 drafter KV cache!)
            let dsa_kv_va = if (dh.flags & DASH_FLAG_DFLY2_DSA) != 0
                && (l.dsa_layer_idx as usize) < NUM_DSA_LAYERS
                && l.dsa_k_up != 0
                && l.dsa_v_up != 0
            {
                self.dsa_slots_va + (l.dsa_layer_idx as u64) * self.dsa_layer_stride
            } else {
                0
            };
            let use_live_topk =
                dsa_kv_va != 0 && l.dsa_layer_idx == (NUM_DSA_LAYERS as u32 - 1);
            self.push_k(
                NcKernelId::DashDfly2Attn,
                [DF_Q_HEADS as u32, bs, 1],
                [256, 1, 1],
                &PNcDashDfly2Attn {
                    attn_out: s + scratch::DF_ATTN_OUT,
                    q_rot: s + scratch::DF_Q_ROT,
                    k_blk: s + scratch::DF_K_BLK,
                    v_blk: s + scratch::DF_V_BLK,
                    dsa_kv_layer: dsa_kv_va,
                    topk_ids: if use_live_topk {
                        s + scratch::IDX_TOPK_IDS
                    } else {
                        0
                    },
                    dsa_k_up: if dsa_kv_va != 0 { w + l.dsa_k_up } else { 0 },
                    dsa_v_up: if dsa_kv_va != 0 { w + l.dsa_v_up } else { 0 },
                    ctx_len_ptr: s + scratch::SCALAR_DF_CTX_LEN,
                    active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                    dsa_slot_stride: self.dsa_slot_bytes,
                    block_size: bs,
                    topk_cap: DSA_TOPK as u32,
                },
                true,
            )?;
            // o_proj NVFP4
            self.push_k(
                NcKernelId::QuantNvfp4,
                [(DF_Q_DIM as u32).div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_ATTN_OUT,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: DF_Q_DIM as u32,
                    x_stride: DF_Q_DIM as u32,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let o_d = w + l.w_o;
            let o_sc = o_d + ((HIDDEN_SIZE * DF_Q_DIM) / 2) as u64;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [h.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_SUB_OUT,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: o_d,
                    w_scales: o_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: h,
                    k_in: DF_Q_DIM as u32,
                    out_stride: h,
                    _pad: 0,
                },
                true,
            )?;

            // Optional DASH in-place target GDP recurrent state reader
            let use_gdp = (dh.flags & DASH_FLAG_GDP_READER) != 0
                && (l.gdp_layer_idx as usize) < NUM_GDP_LAYERS
                && l.gdp_wq != 0
                && l.gdp_wo != 0;
            self.push_k(
                NcKernelId::DashDmtpInit,
                [bs, 1, 1],
                [256, 1, 1],
                &PNcDashDmtpInit {
                    out_buf: s + scratch::DF_XN,
                    aux_in: s + scratch::DF_X,
                    sub_or_delta: s + scratch::DF_SUB_OUT,
                    norm_or_ids: if use_gdp {
                        w + l.gdp_in_norm
                    } else {
                        w + l.post_attn_norm
                    },
                    t1_or_extra: 0,
                    draft_ids_out: 0,
                    param0: h,
                    param1: bs,
                    mode: 2, // residual add + RMSNorm
                    eps_bits,
                },
                true,
            )?;

            if use_gdp {
                self.push_k(
                    NcKernelId::QuantNvfp4,
                    [h.div_ceil(128), bs, 1],
                    [128, 1, 1],
                    &PNcQuantMxfp4 {
                        out_data: s + scratch::X_MXFP4_DATA,
                        out_scales: s + scratch::X_MXFP4_SCALES,
                        x: s + scratch::DF_XN,
                        batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                        k_in: h,
                        x_stride: h,
                        x_col_off: 0,
                        _pad: 0,
                    },
                    true,
                )?;
                let gq_d = w + l.gdp_wq;
                let gq_sc = gq_d + ((HIDDEN_SIZE * HIDDEN_SIZE) / 2) as u64;
                self.push_k(
                    NcKernelId::Nvfp4GemmN16,
                    [h.div_ceil(16), 1, 1],
                    [64, 1, 1],
                    &PNcMxfp4Gemm {
                        out: s + scratch::DF_GDP_Q,
                        x_data: s + scratch::X_MXFP4_DATA,
                        x_scales: s + scratch::X_MXFP4_SCALES,
                        w_data: gq_d,
                        w_scales: gq_sc,
                        batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                        n_out: h,
                        k_in: h,
                        out_stride: h,
                        _pad: 0,
                    },
                    true,
                )?;
                let gdp_s_base = self.gdp_slots_va
                    + (l.gdp_layer_idx as u64) * GDP_LAYER_STATE_BYTES
                    + GDP_STATE_S_OFF;
                self.push_k(
                    NcKernelId::DashGdpRead,
                    [24, bs, 1],
                    [128, 1, 1],
                    &PNcDashGdpRead {
                        o_out: s + scratch::DF_GDP_O,
                        q_in: s + scratch::DF_GDP_Q,
                        gdp_state_base: gdp_s_base,
                        active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                        gdp_slot_stride: GDP_TOTAL_STATE_BYTES,
                        block_size: bs,
                        _pad: 0,
                    },
                    true,
                )?;
                // Normalize 1536-dim GDP output into non-aliasing DF_XN -> quant -> gdp_wo -> add+post_attn_norm
                self.push_k(
                    NcKernelId::DashDmtpInit,
                    [bs, 1, 1],
                    [256, 1, 1],
                    &PNcDashDmtpInit {
                        out_buf: s + scratch::DF_XN,
                        aux_in: s + scratch::DF_GDP_O,
                        sub_or_delta: 0,
                        norm_or_ids: w + l.gdp_o_norm,
                        t1_or_extra: 0,
                        draft_ids_out: 0,
                        param0: DASH_GDP_OUT_DIM as u32,
                        param1: bs,
                        mode: 2,
                        eps_bits,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::QuantNvfp4,
                    [(DASH_GDP_OUT_DIM as u32).div_ceil(128), bs, 1],
                    [128, 1, 1],
                    &PNcQuantMxfp4 {
                        out_data: s + scratch::X_MXFP4_DATA,
                        out_scales: s + scratch::X_MXFP4_SCALES,
                        x: s + scratch::DF_XN,
                        batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                        k_in: DASH_GDP_OUT_DIM as u32,
                        x_stride: DASH_GDP_OUT_DIM as u32,
                        x_col_off: 0,
                        _pad: 0,
                    },
                    true,
                )?;
                let go_d = w + l.gdp_wo;
                let go_sc = go_d + ((HIDDEN_SIZE * DASH_GDP_OUT_DIM) / 2) as u64;
                self.push_k(
                    NcKernelId::Nvfp4GemmN16,
                    [h.div_ceil(16), 1, 1],
                    [64, 1, 1],
                    &PNcMxfp4Gemm {
                        out: s + scratch::DF_SUB_OUT,
                        x_data: s + scratch::X_MXFP4_DATA,
                        x_scales: s + scratch::X_MXFP4_SCALES,
                        w_data: go_d,
                        w_scales: go_sc,
                        batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                        n_out: h,
                        k_in: DASH_GDP_OUT_DIM as u32,
                        out_stride: h,
                        _pad: 0,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::DashDmtpInit,
                    [bs, 1, 1],
                    [256, 1, 1],
                    &PNcDashDmtpInit {
                        out_buf: s + scratch::DF_XN,
                        aux_in: s + scratch::DF_X,
                        sub_or_delta: s + scratch::DF_SUB_OUT,
                        norm_or_ids: w + l.post_attn_norm,
                        t1_or_extra: 0,
                        draft_ids_out: 0,
                        param0: h,
                        param1: bs,
                        mode: 2,
                        eps_bits,
                    },
                    true,
                )?;
            }

            // SwiGLU MLP (variable `inter_size`: 4096 for compact3 or 12288 for warmstart-df2)
            self.push_k(
                NcKernelId::QuantNvfp4,
                [h.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_XN,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let gu_dim = 2 * inter;
            let gu_d = w + l.w_gu;
            let gu_sc = gu_d + ((gu_dim as u64) * (h as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4Gemm,
                [gu_dim.div_ceil(64), 1, 1],
                [128, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_MLP_GU,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: gu_d,
                    w_scales: gu_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: gu_dim,
                    k_in: h,
                    out_stride: gu_dim,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::DashDmtpInit,
                [inter.div_ceil(256), bs, 1],
                [256, 1, 1],
                &PNcDashDmtpInit {
                    out_buf: s + scratch::DF_MLP_ACT,
                    aux_in: s + scratch::DF_MLP_GU,
                    sub_or_delta: 0,
                    norm_or_ids: 0,
                    t1_or_extra: 0,
                    draft_ids_out: 0,
                    param0: inter,
                    param1: bs,
                    mode: 3, // variable-inter SwiGLU
                    eps_bits,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::QuantNvfp4,
                [inter.div_ceil(128), bs, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::DF_MLP_ACT,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    k_in: inter,
                    x_stride: inter,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let dn_d = w + l.w_down;
            let dn_sc = dn_d + ((h as u64) * (inter as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [h.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_SUB_OUT,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: dn_d,
                    w_scales: dn_sc,
                    batch_ptr: s + scratch::SCALAR_DF_BATCH16,
                    n_out: h,
                    k_in: inter,
                    out_stride: h,
                    _pad: 0,
                },
                true,
            )?;
            let next_norm = if dl + 1 < n_layers {
                w + dh.layers[dl + 1].in_norm
            } else {
                w + dh.final_norm
            };
            self.push_k(
                NcKernelId::DashDmtpInit,
                [bs, 1, 1],
                [256, 1, 1],
                &PNcDashDmtpInit {
                    out_buf: s + scratch::DF_XN,
                    aux_in: s + scratch::DF_X,
                    sub_or_delta: s + scratch::DF_SUB_OUT,
                    norm_or_ids: next_norm,
                    t1_or_extra: 0,
                    draft_ids_out: 0,
                    param0: h,
                    param1: bs,
                    mode: 2,
                    eps_bits,
                },
                true,
            )?;
        }

        // 4. SlimSpec r=384 full-262K NVFP4 draft LM head -> LmHeadSample2 -> SCALAR_DF_DRAFT_IDS
        let (draft_row_off, slots_cnt, slots_ptr, dst_ids_off) = if use_dmtp {
            // DMTP already fixed slot 0=A and slot 1=T1; predict T2..T15 from DF_XN[1..14] -> draft_ids[2..15]
            ((HIDDEN_SIZE * 4) as u64, 14u32, s + scratch::SCALAR_DF_SLOTS14, 8u64)
        } else {
            // Predict T1..T15 from DF_XN[1..15] -> draft_ids[1..15]
            ((HIDDEN_SIZE * 4) as u64, 15u32, s + scratch::SCALAR_DF_SLOTS15, 4u64)
        };
        let x_draft_rows = s + scratch::DF_XN + draft_row_off;
        if use_slim {
            let sr = dh.slim_rank;
            self.push_k(
                NcKernelId::QuantNvfp4,
                [h.div_ceil(128), slots_cnt, 1],
                [128, 1, 1],
                &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA,
                    out_scales: s + scratch::X_MXFP4_SCALES,
                    x: x_draft_rows,
                    batch_ptr: slots_ptr,
                    k_in: h,
                    x_stride: h,
                    x_col_off: 0,
                    _pad: 0,
                },
                true,
            )?;
            let sd_d = w + dh.slim_w_down;
            let sd_sc = sd_d + ((sr as u64) * (h as u64)) / 2;
            self.push_k(
                NcKernelId::Nvfp4GemmN16,
                [sr.div_ceil(16), 1, 1],
                [64, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::DF_SLIM_Z,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: sd_d,
                    w_scales: sd_sc,
                    batch_ptr: slots_ptr,
                    n_out: sr,
                    k_in: h,
                    out_stride: sr,
                    _pad: 0,
                },
                true,
            )?;
            let su_d = w + dh.slim_w_up;
            let su_sc = su_d + ((VOCAB_SIZE as u64) * (sr as u64)) / 2;
            self.push_k(
                NcKernelId::DashSlimLmHead,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PNcDashSlimLmHead {
                    vals_out: s + scratch::SAMPLE_VALS,
                    ids_out: s + scratch::SAMPLE_IDS,
                    z_in: s + scratch::DF_SLIM_Z,
                    w_up_data: su_d,
                    w_up_scales: su_sc,
                    num_slots_ptr: slots_ptr,
                    slim_rank: sr,
                    vocab_size: VOCAB_SIZE as u32,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadSample2,
                [slots_cnt, 1, 1],
                [256, 1, 1],
                &PNcLmHeadSample2 {
                    out_toks_ptr: s + scratch::SCALAR_DF_DRAFT_IDS + dst_ids_off,
                    vals_in: s + scratch::SAMPLE_VALS,
                    ids_in: s + scratch::SAMPLE_IDS,
                    sample_cnt_ptr: slots_ptr,
                },
                true,
            )?;
        }

        // 5. Stage EMBED_BF16[0..verify_b-1] from VRAM embed_va for zero-host-roundtrip target verify!
        self.push_k(
            NcKernelId::DfInitBlock,
            [bs, 1, 1],
            [256, 1, 1],
            &PNcDfInitBlock {
                out_buf: s + scratch::EMBED_BF16,
                embed_table: self.embed_va,
                ids_or_anchor: s + scratch::SCALAR_DF_DRAFT_IDS,
                draft_ids_out: s + scratch::SCALAR_DF_VERIFY_B,
                mask_token_id: dh.mask_token_id,
                mode: 1,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    pub(super) fn record_df_post(&mut self) -> Result<GraphSlice, ExecError> {
        let s = self.scratch_va;
        let slice = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::DfCheckAccept,
            [1, 1, 1],
            [32, 1, 1],
            &PNcDfCheckAccept {
                scalars_base: s + scratch::SCALARS,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::GdpCommitFactors,
            [8, 24, NUM_GDP_LAYERS as u32],
            [256, 1, 1],
            &PNcGdpCommitFactors {
                state_base: self.active_gdp_va(0),
                snap_base: self.gdp_snap_va,
                accept_ptr: s + scratch::SCALAR_DF_ACCEPT,
                layer_stride: GDP_LAYER_STATE_BYTES,
                snap_stride: GDP_TOTAL_STATE_BYTES,
                win_path_ptr: 0,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    pub(super) fn record_mtp_draft(&mut self, hdr: &NemoChonkHeader) -> Result<GraphSlice, ExecError> {
        let mtp = &hdr.mtp;
        let w = self.weights_va;
        let s = self.scratch_va;
        let kv_base = self.mtp_dsa_va;

        let slice = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::MtpCombine,
            [1, 1, 1],
            [256, 1, 1],
            &PNcMtpCombine {
                out_z: s + scratch::MTP_Z,
                h_cur: s + scratch::MTP_H_CUR,
                h_last: s + scratch::MTP_H_LAST,
                h_raw_batch: s + scratch::H_RAW_BUF,
                embed_bf16: s + scratch::MTP_EMBED_IN,
                norm_h_w: w + mtp.mtp_norm_h,
                norm_e_w: w + mtp.mtp_norm_e,
                mode_ptr: s + scratch::SCALAR_MTP_MODE,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::MTP_H_CUR,
            s + scratch::MTP_Z,
            self.mtp_linear_nvfp4,
            HIDDEN_SIZE as u32,
            (2 * HIDDEN_SIZE) as u32,
            0,
            false,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::RmsNormDual,
            [1, 1, 1],
            [256, 1, 1],
            &PNcRmsNormDual {
                out_x0: s + scratch::X_BUF,
                out_x1: s + scratch::SKIP_BUF,
                x_in: s + scratch::MTP_H_CUR,
                norm_w0: w + mtp.attn_norm,
                norm_w1: w + mtp.sc_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        // Windowed-MTP (arXiv:2607.21535): O(1) StreamingLLM ring-buffer MQA (64 sinks + 1,984 recent)!
        // Eliminates ALL 6 DSA indexer/top-k kernels from MTP draft + shrinks MTP KV 158x (1.04 MiB/slot)!
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::MIX_QKVGBD,
            s + scratch::X_BUF,
            self.mtp_wqkv_nvfp4,
            DSA_QKV_DIM as u32,
            HIDDEN_SIZE as u32,
            0,
            false,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaStoreWin,
            [1, 1, 1],
            [128, 1, 1],
            &PNcMtpDsaStoreWin {
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_MTP_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                multi_slot: 0,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaMqaWin,
            [MQA_SPLITS_DECODE, 1, 1],
            [512, 1, 1],
            &PNcMtpDsaMqaWin {
                split_out: s + scratch::MQA_SPLIT,
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_MTP_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_splits: MQA_SPLITS_DECODE,
                multi_slot: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::DsaMqaReduce,
            [16, 1, 1],
            [256, 1, 1],
            &PNcDsaMqaReduce {
                y_out: s + scratch::MIX_Y,
                split_in: s + scratch::MQA_SPLIT,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_splits: MQA_SPLITS_DECODE,
                _pad: 0,
                out_q_data: 0,
                out_q_scales: 0,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::UPDATE_BUF,
            s + scratch::MIX_Y,
            self.mtp_wo_nvfp4,
            HIDDEN_SIZE as u32,
            4096,
            0,
            false,
            false,
            true,
        )?;
        // Residual + FFN norm overlapped with Shortcut MoE router_down (reads pre-attn SKIP_BUF!)
        self.push_k(
            NcKernelId::AddResidualNorm,
            [1, 1, 1],
            [256, 1, 1],
            &PNcAddResidualNorm {
                resid_io: s + scratch::MTP_H_CUR,
                out_norm: s + scratch::X_BUF,
                y: s + scratch::UPDATE_BUF,
                extra: 0,
                norm_w: w + mtp.ffn_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            false,
        )?;
        self.push_k(
            NcKernelId::Bf16TailStrided,
            [(NUM_EXPERTS as u32).div_ceil(8), 1, 1],
            [256, 1, 1],
            &PNcBf16TailStrided {
                out: s + scratch::ROUTER_DOWN,
                x: s + scratch::SKIP_BUF,
                w: w + mtp.w_router_down,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_out: NUM_EXPERTS as u32,
                k_in: HIDDEN_SIZE as u32,
                out_stride: MOE_ROUTER_DOWN_DIM as u32,
                out_col_off: 0,
            },
            false,
        )?;
        self.push_nvfp4_linear(
            LinearMode::Decode1,
            1,
            s + scratch::ROUTER_DOWN + ((NUM_EXPERTS as u64) * 4),
            s + scratch::SKIP_BUF,
            self.mtp_down_nvfp4,
            EXPERT_LATENT as u32,
            HIDDEN_SIZE as u32,
            MOE_ROUTER_DOWN_DIM as u32,
            false,
            true,
        )?;
        // Wave 2: MoeRouterTopk10 // shared_w1
        self.push_k(
            NcKernelId::MoeRouterTopk10,
            [1, 1, 1],
            [32, 1, 1],
            &PNcMoeRouter {
                router_down: s + scratch::ROUTER_DOWN,
                bias: w + mtp.router_bias,
                ids_out: s + scratch::TOP_IDS,
                weights_out: s + scratch::TOP_WEIGHTS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                routed_scale: hdr.routed_scale,
                _pad: 0,
                gsp_layer: 0,
                ace_thresh_ptr: 0,
            },
            false,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::FFN_HIDDEN,
            s + scratch::X_BUF,
            self.mtp_w1_nvfp4,
            EXPERT_INTER as u32,
            HIDDEN_SIZE as u32,
            0,
            false,
            true,
            true,
        )?;
        // Wave 3: shared_w2 (NVFP4) // MoeMxfp4UpDecode (320 CTAs, 6 CTAs/SM!)
        self.push_nvfp4_linear_act(
            LinearMode::Decode1,
            1,
            s + scratch::UPDATE_BUF,
            s + scratch::FFN_HIDDEN,
            self.mtp_w2_nvfp4,
            HIDDEN_SIZE as u32,
            EXPERT_INTER as u32,
            0,
            false,
            false,
            false,
        )?;
        self.push_k(
            NcKernelId::MoeMxfp4UpDecode,
            [32, 10, 1],
            [256, 1, 1],
            &PNcMoeMxfp4Decode {
                out: s + scratch::MOE_MID_BF16,
                x: s + scratch::ROUTER_DOWN,
                experts_base: w + mtp.experts_off,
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
                experts_base: w + mtp.experts_off,
                top_ids: s + scratch::TOP_IDS,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::MoeMixNormBatch,
            [1, 1, 1],
            [256, 1, 1],
            &PNcMoeMixNormBatch {
                out_normed: s + scratch::NORMED_BUF,
                partial: s + scratch::MOE_PARTIAL,
                top_weights: s + scratch::TOP_WEIGHTS,
                latent_norm: w + mtp.latent_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
                out_q_data: 0,
                out_q_scales: 0,
            },
            true,
        )?;
        self.push_nvfp4_linear(
            LinearMode::Decode1,
            1,
            s + scratch::ROUTED_BUF,
            s + scratch::NORMED_BUF,
            self.mtp_up_nvfp4,
            HIDDEN_SIZE as u32,
            EXPERT_LATENT as u32,
            0,
            false,
            true,
        )?;
        // Final residual update (keeps MTP_H_CUR ready for next step) + mtp_norm -> X_BUF for lm_head
        self.push_k(
            NcKernelId::AddResidualNorm,
            [1, 1, 1],
            [256, 1, 1],
            &PNcAddResidualNorm {
                resid_io: s + scratch::MTP_H_CUR,
                out_norm: s + scratch::X_BUF,
                y: s + scratch::UPDATE_BUF,
                extra: s + scratch::ROUTED_BUF,
                norm_w: w + mtp.mtp_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    /// Batched L-lane MTP draft body (`B <= NC_MTP_SLOTS = 8`, `LinearMode::Multi4`):
    /// reads all 8 dense MTP matrices ONCE + runs grouped Tensor Core MoE (`K=10` exact, `sub <= 8`),
    /// keeping `MTP_H_CUR[0..L]` and `X_BUF[0..L]` live in place across draft steps `d = 0..D-2`!
    pub(super) fn record_mb_mtp_draft(&mut self, hdr: &NemoChonkHeader) -> Result<GraphSlice, ExecError> {
        let mtp = &hdr.mtp;
        let w = self.weights_va;
        let s = self.scratch_va;
        let kv_base = self.mtp_dsa_va;
        let max_b: u32 = NC_MTP_SLOTS as u32;

        let slice = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::MtpCombine,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcMtpCombine {
                out_z: s + scratch::MTP_Z,
                h_cur: s + scratch::MTP_H_CUR,
                h_last: s + scratch::MTP_H_LAST,
                h_raw_batch: s + scratch::H_RAW_BUF,
                embed_bf16: s + scratch::MTP_EMBED_IN,
                norm_h_w: w + mtp.mtp_norm_h,
                norm_e_w: w + mtp.mtp_norm_e,
                mode_ptr: s + scratch::SCALAR_MTP_MODE,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::MTP_H_CUR,
            s + scratch::MTP_Z,
            self.mtp_linear_nvfp4,
            HIDDEN_SIZE as u32,
            (2 * HIDDEN_SIZE) as u32,
            0,
            true,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::RmsNormDual,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcRmsNormDual {
                out_x0: s + scratch::X_BUF,
                out_x1: s + scratch::SKIP_BUF,
                x_in: s + scratch::MTP_H_CUR,
                norm_w0: w + mtp.attn_norm,
                norm_w1: w + mtp.sc_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::MIX_QKVGBD,
            s + scratch::X_BUF,
            self.mtp_wqkv_nvfp4,
            DSA_QKV_DIM as u32,
            HIDDEN_SIZE as u32,
            0,
            true,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaStoreWin,
            [max_b, 1, 1],
            [128, 1, 1],
            &PNcMtpDsaStoreWin {
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_SLOT_IDS,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_SLOT_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                multi_slot: 1,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaMqaWin,
            [MQA_SPLITS_DECODE, max_b, 1],
            [512, 1, 1],
            &PNcMtpDsaMqaWin {
                split_out: s + scratch::MQA_SPLIT,
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_SLOT_IDS,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_SLOT_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_splits: MQA_SPLITS_DECODE,
                multi_slot: 1,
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
                n_splits: MQA_SPLITS_DECODE,
                _pad: 0,
                out_q_data: s + scratch::X_MXFP4_DATA,
                out_q_scales: s + scratch::X_MXFP4_SCALES,
            },
            true,
        )?;
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::UPDATE_BUF,
            s + scratch::MIX_Y,
            self.mtp_wo_nvfp4,
            HIDDEN_SIZE as u32,
            4096,
            0,
            false,
            false,
            true,
        )?;
        // Wave 1 (3-way parallel): AddResidualNorm(->X_BUF) // Bf16TailStrided(router) // QuantNvfp4(SKIP_BUF->SKIP_MXFP4)
        self.push_k(
            NcKernelId::AddResidualNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcAddResidualNorm {
                resid_io: s + scratch::MTP_H_CUR,
                out_norm: s + scratch::X_BUF,
                y: s + scratch::UPDATE_BUF,
                extra: 0,
                norm_w: w + mtp.ffn_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            false,
        )?;
        self.push_k(
            NcKernelId::Bf16TailStrided,
            [(NUM_EXPERTS as u32).div_ceil(8), max_b, 1],
            [256, 1, 1],
            &PNcBf16TailStrided {
                out: s + scratch::ROUTER_DOWN,
                x: s + scratch::SKIP_BUF,
                w: w + mtp.w_router_down,
                batch_ptr: s + scratch::SCALAR_BATCH,
                n_out: NUM_EXPERTS as u32,
                k_in: HIDDEN_SIZE as u32,
                out_stride: MOE_ROUTER_DOWN_DIM as u32,
                out_col_off: 0,
            },
            false,
        )?;
        self.push_k(
            NcKernelId::QuantNvfp4,
            [(HIDDEN_SIZE as u32).div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp4 {
                out_data: s + scratch::SKIP_MXFP4_DATA,
                out_scales: s + scratch::SKIP_MXFP4_SCALES,
                x: s + scratch::SKIP_BUF,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: HIDDEN_SIZE as u32,
                x_stride: HIDDEN_SIZE as u32,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // Wave 2 (3-way parallel): MoeRouterTopk10 // mtp_down(N16, SKIP_MXFP4) // QuantNvfp4(X_BUF->X_MXFP4)
        self.push_k(
            NcKernelId::MoeRouterTopk10,
            [max_b, 1, 1],
            [32, 1, 1],
            &PNcMoeRouter {
                router_down: s + scratch::ROUTER_DOWN,
                bias: w + mtp.router_bias,
                ids_out: s + scratch::TOP_IDS,
                weights_out: s + scratch::TOP_WEIGHTS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                routed_scale: hdr.routed_scale,
                _pad: 0,
                gsp_layer: 0,
                ace_thresh_ptr: 0,
            },
            false,
        )?;
        {
            let down_w = self.mtp_down_nvfp4;
            let down_scales = down_w + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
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
        self.push_k(
            NcKernelId::QuantNvfp4,
            [(HIDDEN_SIZE as u32).div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp4 {
                out_data: s + scratch::X_MXFP4_DATA,
                out_scales: s + scratch::X_MXFP4_SCALES,
                x: s + scratch::X_BUF,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: HIDDEN_SIZE as u32,
                x_stride: HIDDEN_SIZE as u32,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // Wave 3 (3-way parallel): mtp_w1(N16 + relu2) // MoeGroupTiles(exact K=10) // QuantMxfp4(ROUTER_DOWN->MOE_X_MXFP4)
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::FFN_HIDDEN,
            s + scratch::X_BUF,
            self.mtp_w1_nvfp4,
            EXPERT_INTER as u32,
            HIDDEN_SIZE as u32,
            0,
            false,
            true,
            false,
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
                top_weights: s + scratch::TOP_WEIGHTS,
                coprune_cfg_ptr: 0,
                anchor_mask: 0,
                _pad: 0,
            },
            false,
        )?;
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
            true,
        )?;
        // Wave 4 (2-way parallel): QuantNvfp4(FFN_HIDDEN->X_MXFP4) // MoeMxfp4UpTcM8(B=2, max_tiles=21)
        let max_tiles: u32 = (max_b * 10) + (max_b * 10).div_ceil(32);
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
            false,
        )?;
        self.push_k(
            NcKernelId::MoeMxfp4UpTcM8,
            [(EXPERT_INTER as u32) / 64, max_tiles, 1],
            [128, 1, 1],
            &PNcMoeMxfp4UpTc {
                out_data: s + scratch::MOE_MID_MXFP4,
                out_scales: s + scratch::MOE_MID_SCALES,
                x_data: s + scratch::MOE_X_MXFP4_DATA,
                x_scales: s + scratch::MOE_X_MXFP4_SCALES,
                experts_base: w + mtp.experts_off,
                csr_tok: s + scratch::CSR_TOK,
                csr_dst: s + scratch::CSR_DST,
                tile_meta: s + scratch::CSR_TILE_META,
                tile_off: s + scratch::CSR_TILE_OFF,
                num_tiles: s + scratch::CSR_NUM_TILES,
            },
            true,
        )?;
        // Wave 5 (2-way parallel): mtp_w2(N16) // MoeMxfp4DownTcM8
        self.push_nvfp4_linear_act(
            LinearMode::Multi4,
            max_b,
            s + scratch::UPDATE_BUF,
            s + scratch::FFN_HIDDEN,
            self.mtp_w2_nvfp4,
            HIDDEN_SIZE as u32,
            EXPERT_INTER as u32,
            0,
            false,
            false,
            false,
        )?;
        self.push_k(
            NcKernelId::MoeMxfp4DownTcM8,
            [(EXPERT_LATENT as u32) / 32, max_tiles, 1],
            [64, 1, 1],
            &PNcMoeMxfp4DownTc {
                partial_out: s + scratch::MOE_PARTIAL,
                mid_data: s + scratch::MOE_MID_MXFP4,
                mid_scales: s + scratch::MOE_MID_SCALES,
                experts_base: w + mtp.experts_off,
                csr_dst: s + scratch::CSR_DST,
                tile_meta: s + scratch::CSR_TILE_META,
                tile_off: s + scratch::CSR_TILE_OFF,
                num_tiles: s + scratch::CSR_NUM_TILES,
            },
            true,
        )?;
        // Wave 6: MoeMixNormBatch (inline NVFP4 -> X_MXFP4)
        self.push_k(
            NcKernelId::MoeMixNormBatch,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcMoeMixNormBatch {
                out_normed: s + scratch::NORMED_BUF,
                partial: s + scratch::MOE_PARTIAL,
                top_weights: s + scratch::TOP_WEIGHTS,
                latent_norm: w + mtp.latent_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
                out_q_data: s + scratch::X_MXFP4_DATA,
                out_q_scales: s + scratch::X_MXFP4_SCALES,
            },
            true,
        )?;
        // Wave 7: mtp_up(N16, X_MXFP4 ready!)
        self.push_nvfp4_linear(
            LinearMode::Multi4,
            max_b,
            s + scratch::ROUTED_BUF,
            s + scratch::NORMED_BUF,
            self.mtp_up_nvfp4,
            HIDDEN_SIZE as u32,
            EXPERT_LATENT as u32,
            0,
            false,
            true,
        )?;
        // Wave 8: Final residual update (MTP_H_CUR[0..2] live for next step!) + mtp_norm -> X_BUF[0..2]
        self.push_k(
            NcKernelId::AddResidualNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcAddResidualNorm {
                resid_io: s + scratch::MTP_H_CUR,
                out_norm: s + scratch::X_BUF,
                y: s + scratch::UPDATE_BUF,
                extra: s + scratch::ROUTED_BUF,
                norm_w: w + mtp.mtp_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }

    /// Fast KV-only batched sync of MTP layer 0 (`B <= pf_max_batch`).
    /// Since `n_layers == 1`, prefill and verify commits only need to store exact K/V/IK into `mtp_dsa_va`.
    pub(super) fn record_mtp_sync(
        &mut self,
        hdr: &NemoChonkHeader,
        max_b: u32,
    ) -> Result<GraphSlice, ExecError> {
        let mtp = &hdr.mtp;
        let w = self.weights_va;
        let s = self.scratch_va;
        let kv_base = self.mtp_dsa_va;

        let slice = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::MtpCombine,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcMtpCombine {
                out_z: s + scratch::MTP_Z,
                h_cur: s + scratch::MTP_H_CUR,
                h_last: s + scratch::MTP_H_LAST,
                h_raw_batch: s + scratch::H_RAW_BUF,
                embed_bf16: s + scratch::EMBED_BF16,
                norm_h_w: w + mtp.mtp_norm_h,
                norm_e_w: w + mtp.mtp_norm_e,
                mode_ptr: s + scratch::SCALAR_MTP_MODE,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_mxfp8_linear(
            LinearMode::Gemm,
            max_b,
            s + scratch::MTP_H_CUR,
            s + scratch::MTP_Z,
            w + mtp.mtp_linear,
            HIDDEN_SIZE as u32,
            (2 * HIDDEN_SIZE) as u32,
            true,
        )?;
        self.push_k(
            NcKernelId::RmsNormDual,
            [max_b, 1, 1],
            [256, 1, 1],
            &PNcRmsNormDual {
                out_x0: s + scratch::X_BUF,
                out_x1: s + scratch::SKIP_BUF,
                x_in: s + scratch::MTP_H_CUR,
                norm_w0: w + mtp.attn_norm,
                norm_w1: w + mtp.sc_norm,
                batch_ptr: s + scratch::SCALAR_BATCH,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::QuantMxfp8,
            [(HIDDEN_SIZE as u32).div_ceil(128), max_b, 1],
            [128, 1, 1],
            &PNcQuantMxfp8 {
                out_data: s + scratch::X_MXFP8_DATA,
                out_scales: s + scratch::X_MXFP8_SCALES,
                x: s + scratch::X_BUF,
                batch_ptr: s + scratch::SCALAR_BATCH,
                k_in: HIDDEN_SIZE as u32,
                x_stride: HIDDEN_SIZE as u32,
                x_col_off: 0,
                _pad: 0,
            },
            true,
        )?;
        // Windowed-MTP sync: skips idx_wk + idx_k_norm, writes KV directly into the 1.04 MiB ring buffer!
        self.push_mxfp8_linear_act_w(
            LinearMode::Gemm,
            max_b,
            s + scratch::MIX_QKVGBD,
            s + scratch::X_BUF,
            w + mtp.w_qkv,
            DSA_QKV_DIM as u32,
            HIDDEN_SIZE as u32,
            false,
            false,
            true,
        )?;
        self.push_k(
            NcKernelId::MtpDsaStoreWin,
            [max_b, 1, 1],
            [128, 1, 1],
            &PNcMtpDsaStoreWin {
                qkv: s + scratch::MIX_QKVGBD,
                kv_layer_base: kv_base,
                active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                slot_stride: MTP_WIN_SLOT_BYTES,
                pos_ptr: s + scratch::SCALAR_MTP_POS,
                batch_ptr: s + scratch::SCALAR_BATCH,
                multi_slot: 0,
                _pad: 0,
            },
            true,
        )?;
        self.end_pdl_slice(slice)
    }
}
