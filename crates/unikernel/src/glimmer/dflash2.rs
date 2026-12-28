//! DFlash-2 single-slot and multi-batch speculative graph recording for [`GlimmerEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use inference::glimmer::{
    DF_BLOCK_SIZE, DF_CONV_GROUPS, DF_KV_DIM, DF_NUM_DRAFTS, DF_NUM_LAYERS, DF_Q_DIM, DF_Q_HEADS, DF_QKV_DIM, DF_RING_SLOT_BYTES, DF_SEL_RANK, GATE_UP_DIM, GL_Q2_TILES, GlKernelId, GlimmerHeader, HIDDEN_SIZE, INTERMEDIATE_SIZE, LM_HEAD_GRID, LOGIT_SOFTCAP, OUTPUT_MULTIPLIER, PGlDfCheckAccept, PGlDfConv2Apply, PGlDfConv2PostAddNorm, PGlDfConv2ProjPre, PGlDfHiddenProjBf16, PGlDfInitBlock, PGlDfPairScores, PGlDfQkRopeRing, PGlDfSelectWalk, PGlDfTop16Stage1, PGlDfTop16Stage2, PGlDfTreeAccept, PGlDfTreeBuild, PGlDfWindowGqa, PGlEmbedLookupNvfp4, PGlKvCopy, PGlLmHeadRescoreNvfp4, PGlLmHeadScreen1Q2, PGlMbDfAcceptPack, PGlNvfp4Gemm, PGlNvfp4W4a16GemmB16, PGlQ2QuantX, PGlQuantNvfp4, PGlRmsNorm, PGlSwigluQuantNvfp4, PGlTreeKvCompact, RMS_NORM_EPS, VOCAB_SIZE, pack_gl_rescore_flags, scratch,
};

use super::{
    GlimmerEngine, BodyKind, GL_MB_DF16_MAX_LANES, ROPE_INV_STEP_500K,
};

impl GlimmerEngine {
    /// Record DFlash-2 context projection (`DF_TAPS -> fc -> hidden_norm -> 5L k/v -> FP8 ring`).
    pub(super) fn record_df_commit_ops(
        &mut self,
        hdr: &GlimmerHeader,
        batch_ptr: u64,
        pos_ptr: u64,
        max_b: u32,
        use_pf_gemm: bool,
    ) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        self.record_df_commit_ops_at(
            hdr,
            sb + scratch::DF_TAPS,
            sb + scratch::SCALAR_ACTIVE_SLOT,
            batch_ptr,
            pos_ptr,
            max_b,
            use_pf_gemm,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_df_commit_ops_at(
        &mut self,
        hdr: &GlimmerHeader,
        taps_va: u64,
        active_slot_ptr: u64,
        batch_ptr: u64,
        pos_ptr: u64,
        max_b: u32,
        use_pf_gemm: bool,
        first_pdl_wait: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let taps_k = (HIDDEN_SIZE * 5) as u32;

        self.push_k(
            GlKernelId::QuantNvfp4,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlQuantNvfp4 {
                out_data: sb + scratch::ACT_NVFP4_DATA,
                out_scales: sb + scratch::ACT_NVFP4_SC,
                out_s2: sb + scratch::ACT_NVFP4_S2,
                x_f32: taps_va,
                batch_ptr,
                k_in: taps_k,
                x_stride: taps_k,
                src_idx_ptr: 0,
            },
            first_pdl_wait,
        )?;
        if use_pf_gemm {
            self.push_k(
                GlKernelId::Nvfp4GemmPf,
                [(HIDDEN_SIZE as u32).div_ceil(128), max_b.div_ceil(128), 1],
                [256, 1, 1],
                &PGlNvfp4Gemm {
                    out_f32: sb + scratch::DF_CTX,
                    x_data: sb + scratch::ACT_NVFP4_DATA,
                    x_scales: sb + scratch::ACT_NVFP4_SC,
                    x_s2: sb + scratch::ACT_NVFP4_S2,
                    w_data: wb + dfh.fc_data,
                    w_scales: wb + dfh.fc_scale,
                    batch_ptr,
                    n_out: HIDDEN_SIZE as u32,
                    k_in: taps_k,
                    w_s2: dfh.fc_s2,
                    out_stride: HIDDEN_SIZE as u32,
                },
                true,
            )?;
        } else {
            // Split-K=5 (`104 * 5 = 520` CTAs, exact 13 BK=512 blocks/CTA on 124.6 MB fc -> 93us!)
            self.push_k(
                GlKernelId::Nvfp4GemmN64,
                [(HIDDEN_SIZE as u32).div_ceil(64), 5, 1],
                [256, 1, 1],
                &PGlNvfp4Gemm {
                    out_f32: sb + scratch::DF_CTX,
                    x_data: sb + scratch::ACT_NVFP4_DATA,
                    x_scales: sb + scratch::ACT_NVFP4_SC,
                    x_s2: sb + scratch::ACT_NVFP4_S2,
                    w_data: wb + dfh.fc_data,
                    w_scales: wb + dfh.fc_scale,
                    batch_ptr,
                    n_out: HIDDEN_SIZE as u32,
                    k_in: taps_k,
                    w_s2: dfh.fc_s2,
                    out_stride: HIDDEN_SIZE as u32,
                },
                true,
            )?;
        }

        // In-place hidden_norm on DF_CTX (+ fused Split-K=5 reduction when !use_pf_gemm!)
        self.push_k(
            GlKernelId::RmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: sb + scratch::DF_CTX,
                x_f32: sb + scratch::DF_CTX,
                w_f32: wb + dfh.hidden_norm,
                batch_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: if use_pf_gemm { 1 } else { 5 },
                split_k_stride: if use_pf_gemm { 0 } else { (32 * HIDDEN_SIZE) as u32 },
            },
            true,
        )?;

        if use_pf_gemm {
            self.push_k(
                GlKernelId::QuantNvfp4,
                [max_b, 1, 1],
                [256, 1, 1],
                &PGlQuantNvfp4 {
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    x_f32: sb + scratch::DF_CTX,
                    batch_ptr,
                    k_in: HIDDEN_SIZE as u32,
                    x_stride: HIDDEN_SIZE as u32,
                    src_idx_ptr: 0,
                },
                true,
            )?;
        }

        // For each of 5 DFlash-2 layers: project K|V (rows 4096..6144 of w_qkv) and commit to FP8 ring
        let kv_row_data_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
        let kv_row_scale_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 16) as u64);
        let kv_out = (2 * DF_KV_DIM) as u32; // 2048

        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let ring_va = self.df_ring_va + (dl as u64) * self.df_ring_layer_bytes;
            if use_pf_gemm {
                self.push_k(
                    GlKernelId::Nvfp4GemmPf,
                    [kv_out.div_ceil(128), max_b.div_ceil(128), 1],
                    [256, 1, 1],
                    &PGlNvfp4Gemm {
                        out_f32: sb + scratch::DF_QKV,
                        x_data: sb + scratch::ACT_NVFP4_DATA,
                        x_scales: sb + scratch::ACT_NVFP4_SC,
                        x_s2: sb + scratch::ACT_NVFP4_S2,
                        w_data: wb + dlo.w_qkv_data + kv_row_data_off,
                        w_scales: wb + dlo.w_qkv_scale + kv_row_scale_off,
                        batch_ptr,
                        n_out: kv_out,
                        k_in: HIDDEN_SIZE as u32,
                        w_s2: dlo.w_qkv_s2,
                        out_stride: kv_out,
                    },
                    true,
                )?;
            } else {
                // Keep DFlash-2 KV ring commit exact W4A16 (supports B <= 64 in 1x weight read!)
                // for maximum acceptance length!
                self.push_k(
                    GlKernelId::Nvfp4W4a16GemmB16,
                    [kv_out.div_ceil(64), 1, 1],
                    [256, 1, 1],
                    &PGlNvfp4W4a16GemmB16 {
                        out_f32: sb + scratch::DF_QKV,
                        x_f32: sb + scratch::DF_CTX,
                        w_data: wb + dlo.w_qkv_data + kv_row_data_off,
                        w_scales: wb + dlo.w_qkv_scale + kv_row_scale_off,
                        batch_ptr,
                        n_out: kv_out,
                        k_in: HIDDEN_SIZE as u32,
                        w_s2: dlo.w_qkv_s2,
                        out_stride: kv_out,
                    },
                    true,
                )?;
            }
            self.push_k(
                GlKernelId::DfQkRopeRing,
                [40, max_b, 1],
                [128, 1, 1],
                &PGlDfQkRopeRing {
                    q_rot_out: sb + scratch::DF_Q_ROT,
                    k_blk_out: sb + scratch::DF_K_BLK,
                    v_blk_out: sb + scratch::DF_V_BLK,
                    ring_layer: ring_va,
                    qkv_in: sb + scratch::DF_QKV,
                    q_norm_w: wb + dlo.q_norm,
                    k_norm_w: wb + dlo.k_norm,
                    pos_ptr,
                    batch_ptr,
                    active_slot_ptr,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    commit_only: 1,
                    qkv_stride: kv_out,
                    rope_inv_step: ROPE_INV_STEP_500K,
                    eps: RMS_NORM_EPS,
                },
                true,
            )?;
        }
        Ok(())
    }

    /// Record the 5-layer DFlash-2 draft body (`DF_X` -> `DF_XN[0..16]`) using caller-supplied
    /// per-lane scalar pointers so multi-batch Phase 1 can chain all lanes in one GPU submit.
    #[allow(clippy::too_many_arguments)]
    fn record_df16_body_ops_at(
        &mut self,
        hdr: &GlimmerHeader,
        anchor_ptr: u64,
        pos_ptr: u64,
        ctx_len_ptr: u64,
        active_slot_ptr: u64,
        first_pdl_wait: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let b16_ptr = sb + scratch::SCALAR_DF_BATCH_16;

        // 1. Initialize DF_X[0..15] from raw un-normed GPU NVFP4 embed_tokens
        self.push_k(
            GlKernelId::DfInitBlock,
            [DF_BLOCK_SIZE as u32, 1, 1],
            [256, 1, 1],
            &PGlDfInitBlock {
                x_out: sb + scratch::DF_X,
                anchor_ptr,
                embed_data: wb + hdr.embed_data_off,
                embed_scales: wb + hdr.embed_scale_off,
                embed_s2: hdr.embed_s2,
                mask_token_id: dfh.mask_token_id,
                hidden_size: HIDDEN_SIZE as u32,
                block_size: DF_BLOCK_SIZE as u32,
            },
            first_pdl_wait,
        )?;

        // Initial layer-0 RMSNorm
        self.push_k(
            GlKernelId::RmsNorm,
            [DF_BLOCK_SIZE as u32, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: sb + scratch::DF_XN,
                x_f32: sb + scratch::DF_X,
                w_f32: wb + dfh.layers[0].in_norm,
                batch_ptr: b16_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: 1,
                split_k_stride: 0,
            },
            true,
        )?;

        // 2. Five DFlash-2 layers (BF16 HMMA dynamic convs + OMMA.SF.16864 NVFP4 + bidirectional window GQA)
        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let ring_va = self.df_ring_va + (dl as u64) * self.df_ring_layer_bytes;

            // Attention sublayer (keep DFlash-2 attention W4A16 for maximum acceptance length!)
            self.push_k(
                GlKernelId::DfConv2ProjPre,
                [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1],
                [256, 1, 1],
                &PGlDfConv2ProjPre {
                    coeff_part: sb + scratch::DF_CONV_PART,
                    x_in: sb + scratch::DF_XN,
                    proj_bf16: wb + dlo.attn_conv_proj,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: DF_BLOCK_SIZE as u32,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2Apply,
                [DF_BLOCK_SIZE as u32, 1, 1],
                [512, 1, 1],
                &PGlDfConv2Apply {
                    conv_out: sb + scratch::DF_CONV_OUT,
                    coeff_out: sb + scratch::DF_CONV_COEFF,
                    coeff_part: sb + scratch::DF_CONV_PART,
                    x_in: sb + scratch::DF_XN,
                    base_bf16: wb + dlo.attn_conv_base,
                    out_data: 0,
                    out_scales: 0,
                    out_s2: 0,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: DF_BLOCK_SIZE as u32,
                    split_k_cnt: 2,
                    write_nvfp4: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::Nvfp4W4a16GemmB16,
                [(DF_QKV_DIM as u32).div_ceil(64), 1, 1],
                [256, 1, 1],
                &PGlNvfp4W4a16GemmB16 {
                    out_f32: sb + scratch::DF_QKV,
                    x_f32: sb + scratch::DF_CONV_OUT,
                    w_data: wb + dlo.w_qkv_data,
                    w_scales: wb + dlo.w_qkv_scale,
                    batch_ptr: b16_ptr,
                    n_out: DF_QKV_DIM as u32,
                    k_in: HIDDEN_SIZE as u32,
                    w_s2: dlo.w_qkv_s2,
                    out_stride: DF_QKV_DIM as u32,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfQkRopeRing,
                [40, DF_BLOCK_SIZE as u32, 1],
                [128, 1, 1],
                &PGlDfQkRopeRing {
                    q_rot_out: sb + scratch::DF_Q_ROT,
                    k_blk_out: sb + scratch::DF_K_BLK,
                    v_blk_out: sb + scratch::DF_V_BLK,
                    ring_layer: ring_va,
                    qkv_in: sb + scratch::DF_QKV,
                    q_norm_w: wb + dlo.q_norm,
                    k_norm_w: wb + dlo.k_norm,
                    pos_ptr,
                    batch_ptr: b16_ptr,
                    active_slot_ptr,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    commit_only: 0,
                    qkv_stride: DF_QKV_DIM as u32,
                    rope_inv_step: ROPE_INV_STEP_500K,
                    eps: RMS_NORM_EPS,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfWindowGqa,
                [DF_Q_HEADS as u32, 1, 1],
                [256, 1, 1],
                &PGlDfWindowGqa {
                    attn_out: sb + scratch::DF_ATTN_OUT,
                    q_rot: sb + scratch::DF_Q_ROT,
                    k_blk: sb + scratch::DF_K_BLK,
                    v_blk: sb + scratch::DF_V_BLK,
                    ring_layer: ring_va,
                    ctx_len_ptr,
                    active_slot_ptr,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    block_size: DF_BLOCK_SIZE as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::Nvfp4W4a16GemmB16,
                [(HIDDEN_SIZE as u32).div_ceil(64), 2, 1],
                [256, 1, 1],
                &PGlNvfp4W4a16GemmB16 {
                    out_f32: sb + scratch::DELTA,
                    x_f32: sb + scratch::DF_ATTN_OUT,
                    w_data: wb + dlo.w_o_data,
                    w_scales: wb + dlo.w_o_scale,
                    batch_ptr: b16_ptr,
                    n_out: HIDDEN_SIZE as u32,
                    k_in: DF_Q_DIM as u32,
                    w_s2: dlo.w_o_s2,
                    out_stride: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2PostAddNorm,
                [DF_BLOCK_SIZE as u32, 1, 1],
                [512, 1, 1],
                &PGlDfConv2PostAddNorm {
                    res_inout: sb + scratch::DF_X,
                    h_out: sb + scratch::DF_XN,
                    sub_in: sb + scratch::DELTA,
                    coeff_in: sb + scratch::DF_CONV_COEFF,
                    base_bf16: wb + dlo.attn_conv_base,
                    norm_w: wb + dlo.post_attn_norm,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: DF_BLOCK_SIZE as u32,
                    eps: RMS_NORM_EPS,
                    write_h_out: 1,
                    split_k_cnt: 2,
                    split_k_stride: (DF_BLOCK_SIZE * HIDDEN_SIZE) as u32,
                },
                true,
            )?;

            // MLP sublayer
            self.push_k(
                GlKernelId::DfConv2ProjPre,
                [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1],
                [256, 1, 1],
                &PGlDfConv2ProjPre {
                    coeff_part: sb + scratch::DF_CONV_PART,
                    x_in: sb + scratch::DF_XN,
                    proj_bf16: wb + dlo.mlp_conv_proj,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: DF_BLOCK_SIZE as u32,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2Apply,
                [DF_BLOCK_SIZE as u32, 1, 1],
                [512, 1, 1],
                &PGlDfConv2Apply {
                    conv_out: sb + scratch::DF_CONV_OUT,
                    coeff_out: sb + scratch::DF_CONV_COEFF,
                    coeff_part: sb + scratch::DF_CONV_PART,
                    x_in: sb + scratch::DF_XN,
                    base_bf16: wb + dlo.mlp_conv_base,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: DF_BLOCK_SIZE as u32,
                    split_k_cnt: 2,
                    write_nvfp4: 1,
                },
                true,
            )?;
            // DFlash-2 MLP via native Blackwell OMMA.SF.16864 W4A4 (`Nvfp4GemmN64`: 100us gu + 57us down!)
            self.push_k(
                GlKernelId::Nvfp4GemmN64,
                [(GATE_UP_DIM as u32).div_ceil(64), 1, 1],
                [256, 1, 1],
                &PGlNvfp4Gemm {
                    out_f32: sb + scratch::DF_GATE_UP,
                    x_data: sb + scratch::ACT_NVFP4_DATA,
                    x_scales: sb + scratch::ACT_NVFP4_SC,
                    x_s2: sb + scratch::ACT_NVFP4_S2,
                    w_data: wb + dlo.w_gu_data,
                    w_scales: wb + dlo.w_gu_scale,
                    batch_ptr: b16_ptr,
                    n_out: GATE_UP_DIM as u32,
                    k_in: HIDDEN_SIZE as u32,
                    w_s2: dlo.w_gu_s2,
                    out_stride: GATE_UP_DIM as u32,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::SwigluQuantNvfp4,
                [DF_BLOCK_SIZE as u32, 13, 1],
                [256, 1, 1],
                &PGlSwigluQuantNvfp4 {
                    out_f32: sb + scratch::DF_FFN_ACT,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    gate_up_f32: sb + scratch::DF_GATE_UP,
                    batch_ptr: b16_ptr,
                    inter_size: INTERMEDIATE_SIZE as u32,
                    write_nvfp4: 1,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::Nvfp4GemmN64,
                [(HIDDEN_SIZE as u32).div_ceil(64), 3, 1],
                [256, 1, 1],
                &PGlNvfp4Gemm {
                    out_f32: sb + scratch::DELTA,
                    x_data: sb + scratch::ACT_NVFP4_DATA,
                    x_scales: sb + scratch::ACT_NVFP4_SC,
                    x_s2: sb + scratch::ACT_NVFP4_S2,
                    w_data: wb + dlo.w_down_data,
                    w_scales: wb + dlo.w_down_scale,
                    batch_ptr: b16_ptr,
                    n_out: HIDDEN_SIZE as u32,
                    k_in: INTERMEDIATE_SIZE as u32,
                    w_s2: dlo.w_down_s2,
                    out_stride: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            let next_norm = if dl + 1 < DF_NUM_LAYERS {
                wb + dfh.layers[dl + 1].in_norm
            } else {
                wb + dfh.final_norm
            };
            self.push_k(
                GlKernelId::DfConv2PostAddNorm,
                [DF_BLOCK_SIZE as u32, 1, 1],
                [512, 1, 1],
                &PGlDfConv2PostAddNorm {
                    res_inout: sb + scratch::DF_X,
                    h_out: sb + scratch::DF_XN,
                    sub_in: sb + scratch::DELTA,
                    coeff_in: sb + scratch::DF_CONV_COEFF,
                    base_bf16: wb + dlo.mlp_conv_base,
                    norm_w: next_norm,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: DF_BLOCK_SIZE as u32,
                    eps: RMS_NORM_EPS,
                    write_h_out: 1,
                    split_k_cnt: 3,
                    split_k_stride: (32 * HIDDEN_SIZE) as u32,
                },
                true,
            )?;
        }
        Ok(())
    }

    /// Record the 5-layer DFlash-2 draft + Q2 top-16 + CandidateSelector walk (`SCALAR_DRAFT_IDS[0..16]`)
    /// or calibrated N-node tree (`tree_size` = 16 or 32; 0 = linear walk).
    fn record_df16_draft_ops(&mut self, hdr: &GlimmerHeader, tree_size: u32) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        self.record_df16_body_ops_at(
            hdr,
            sb + scratch::SCALAR_DF_ANCHOR,
            sb + scratch::SCALAR_POS,
            sb + scratch::SCALAR_DF_CTX_LEN,
            sb + scratch::SCALAR_ACTIVE_SLOT,
            true,
        )?;

        // 3. Full-vocab top-16 (Basalt Q2 proxy + 100% exact NVFP4 rescore when VRAM fits) + CandidateSelector walk
        let df_xn_slots = sb + scratch::DF_XN + (HIDDEN_SIZE as u64) * 4;
        if self.lm_head_q2_va != 0 {
            self.push_k(
                GlKernelId::Q2QuantX,
                [DF_NUM_DRAFTS as u32, 1, 1],
                [256, 1, 1],
                &PGlQ2QuantX {
                    q2_xi: sb + scratch::Q2_X_I8,
                    q2_xd: sb + scratch::Q2_X_D,
                    q2_xs: sb + scratch::Q2_X_SUM,
                    q2_bad: sb + scratch::Q2_X_BAD,
                    x_f32: df_xn_slots,
                    batch_ptr: 0,
                    sample_cnt_ptr: 0,
                    fixed_cnt: DF_NUM_DRAFTS as u32,
                    is_tail: 0,
                    hidden_size: HIDDEN_SIZE as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::LmHeadScreen1Q2_16,
                [LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PGlLmHeadScreen1Q2 {
                    cand_vals: sb + scratch::Q2_CAND_VAL,
                    cand_ids: sb + scratch::Q2_CAND_ID,
                    q2_xi: sb + scratch::Q2_X_I8,
                    q2_xd: sb + scratch::Q2_X_D,
                    q2_xs: sb + scratch::Q2_X_SUM,
                    wq: self.lm_head_q2_va,
                    sc: self.lm_head_q2_sc_va,
                    sample_cnt_ptr: 0,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    // DFlash-2 norm.weight (rms=0.50) already folds target OUTPUT_MULTIPLIER (3.04*0.196=0.60).
                    out_mult: 1.0,
                    softcap: 0.0,
                    fixed_cnt: DF_NUM_DRAFTS as u32,
                    mode: 2,
                    num_tiles: GL_Q2_TILES as u32,
                    grid_x: LM_HEAD_GRID,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::LmHeadRescoreNvfp4,
                [DF_NUM_DRAFTS as u32, 1, 1],
                [512, 1, 1],
                &PGlLmHeadRescoreNvfp4 {
                    out_a: sb + scratch::DF_CAND_VAL,
                    out_b: sb + scratch::DF_CAND_ID,
                    cand_vals: sb + scratch::Q2_CAND_VAL,
                    cand_ids: sb + scratch::Q2_CAND_ID,
                    x_f32: df_xn_slots,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    q2_bad: sb + scratch::Q2_X_BAD,
                    batch_ptr: 0,
                    sample_cnt_ptr: 0,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    w_s2: hdr.lm_head_s2,
                    out_mult: 1.0,
                    softcap: 0.0,
                    flags_grid: pack_gl_rescore_flags(DF_NUM_DRAFTS as u32, 0, 2, LM_HEAD_GRID),
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                },
                true,
            )?;
        } else {
            self.push_k(
                GlKernelId::DfTop16Stage1Nvfp4,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PGlDfTop16Stage1 {
                    out_vals: sb + scratch::DF_TOP16_STAGE1_VAL,
                    out_ids: sb + scratch::DF_TOP16_STAGE1_ID,
                    x_f32: df_xn_slots,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    w_s2: hdr.lm_head_s2,
                    out_mult: 1.0,
                    softcap: 0.0,
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    num_slots: DF_NUM_DRAFTS as u32,
                    grid_x: LM_HEAD_GRID,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfTop16Stage2,
                [DF_NUM_DRAFTS as u32, 1, 1],
                [256, 1, 1],
                &PGlDfTop16Stage2 {
                    out_vals: sb + scratch::DF_CAND_VAL,
                    out_ids: sb + scratch::DF_CAND_ID,
                    in_vals: sb + scratch::DF_TOP16_STAGE1_VAL,
                    in_ids: sb + scratch::DF_TOP16_STAGE1_ID,
                    num_slots: DF_NUM_DRAFTS as u32,
                    grid_x: LM_HEAD_GRID,
                },
                true,
            )?;
        }
        self.push_k(
            GlKernelId::DfHiddenProjBf16,
            [(DF_SEL_RANK as u32).div_ceil(8), 1, 1],
            [256, 1, 1],
            &PGlDfHiddenProjBf16 {
                out_f32: sb + scratch::DF_SEL_H,
                x_f32: df_xn_slots,
                w_bf16: wb + dfh.sel_hidden_proj,
                num_slots: DF_NUM_DRAFTS as u32,
                hidden_size: HIDDEN_SIZE as u32,
                rank: DF_SEL_RANK as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::DfPairScores,
            [DF_NUM_DRAFTS as u32, 16, 1],
            [256, 1, 1],
            &PGlDfPairScores {
                scores_out: sb + scratch::DF_PAIR_SCORES,
                cand_vals: sb + scratch::DF_CAND_VAL,
                cand_ids: sb + scratch::DF_CAND_ID,
                sel_h: sb + scratch::DF_SEL_H,
                pred_cb_bf16: wb + dfh.sel_pred_codebook,
                succ_cb_bf16: wb + dfh.sel_succ_codebook,
                anchor_ptr: sb + scratch::SCALAR_DF_ANCHOR,
                num_slots: DF_NUM_DRAFTS as u32,
                rank: DF_SEL_RANK as u32,
            },
            true,
        )?;
        if tree_size > 0 {
            self.push_k(
                GlKernelId::DfTreeBuild,
                [1, 1, 1],
                [32, 1, 1],
                &PGlDfTreeBuild {
                    tree_tok: sb + scratch::SCALAR_TREE_TOK,
                    tree_parent: sb + scratch::SCALAR_TREE_PARENT,
                    tree_depth: sb + scratch::SCALAR_TREE_DEPTH,
                    tree_anc_mask: sb + scratch::SCALAR_TREE_ANC_MASK,
                    tree_seed: sb + scratch::SCALAR_TREE_SEED,
                    tree_inv_temp: sb + scratch::SCALAR_TREE_INV_TEMP,
                    scores_in: sb + scratch::DF_PAIR_SCORES,
                    cand_ids: sb + scratch::DF_CAND_ID,
                    anchor_ptr: sb + scratch::SCALAR_DF_ANCHOR,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    out_mult: 1.0,
                    softcap: 0.0,
                    num_slots: DF_NUM_DRAFTS as u32,
                    tree_size,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                    suffix_ptr: sb + scratch::SCALAR_DF_SUFFIX,
                },
                true,
            )?;
        } else {
            self.push_k(
                GlKernelId::DfSelectWalk,
                [1, 1, 1],
                [32, 1, 1],
                &PGlDfSelectWalk {
                    draft_ids_out: sb + scratch::SCALAR_DRAFT_IDS,
                    scores_in: sb + scratch::DF_PAIR_SCORES,
                    cand_ids: sb + scratch::DF_CAND_ID,
                    anchor_ptr: sb + scratch::SCALAR_DF_ANCHOR,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    out_mult: 1.0,
                    softcap: 0.0,
                    num_slots: DF_NUM_DRAFTS as u32,
                    _pad: 0,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                },
                true,
            )?;
        }
        Ok(())
    }

    /// Record the post-verify LM-head sampling (16 tokens at NORM_OUT[0..16]) + on-GPU accept + DFlash-2 ring commit.
    fn record_df16_tail_ops(&mut self, hdr: &GlimmerHeader) -> Result<(), ExecError> {
        let sb = self.scratch_va;
        let b16_ptr = sb + scratch::SCALAR_DF_BATCH_16;
        self.record_lm_head_sample(hdr, b16_ptr, DF_BLOCK_SIZE as u32, false)?;
        self.push_k(
            GlKernelId::DfCheckAccept,
            [1, 1, 1],
            [32, 1, 1],
            &PGlDfCheckAccept {
                draft_ids: sb + scratch::SCALAR_DRAFT_IDS,
                target_out_tok: sb + scratch::SCALAR_OUT_TOK,
                pos_ptr: sb + scratch::SCALAR_POS,
                accept_out: sb + scratch::SCALAR_DF_ACCEPT,
                anchor_out: sb + scratch::SCALAR_DF_ANCHOR,
                commit_b_out: sb + scratch::SCALAR_DF_COMMIT_B,
                commit_pos_out: sb + scratch::SCALAR_DF_COMMIT_POS,
                ctx_len_inout: sb + scratch::SCALAR_DF_CTX_LEN,
                block_size: DF_BLOCK_SIZE as u32,
                _pad: 0,
            },
            true,
        )?;
        self.record_df_commit_ops(
            hdr,
            sb + scratch::SCALAR_DF_COMMIT_B,
            sb + scratch::SCALAR_DF_COMMIT_POS,
            DF_BLOCK_SIZE as u32,
            false,
        )
    }

    /// Record a single-submit DFlash-2 spec graph for `mode`:
    /// - `0`: B=32 calibrated tree (`tree_size = 32`, optional post-depth-15 suffix continuation)
    /// - `1`: B=16 calibrated adaptive tree (`tree_size = 16`, half verify compute/attn/head!)
    /// - `2`: B=16 pure linear DFlash-2 (zero TreeKvCompact, zero tree_kv indirection!)
    pub(super) fn record_df16_spec_graph_mode(&mut self, hdr: &GlimmerHeader, mode: u8) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let pos_ptr = sb + scratch::SCALAR_POS;
        let can_tree = self.lm_head_q2_va != 0 && self.swa_tree_kv_va != 0;
        let eff_mode = if can_tree { mode } else { 2 };
        let start = self.begin_pdl_slice();

        if eff_mode == 0 {
            let b32_ptr = sb + scratch::SCALAR_DF_BATCH_32;
            self.record_df16_draft_ops(hdr, 32)?;

            // 4. Target B=32 tree verification directly from on-GPU SCALAR_TREE_TOK[0..31]
            self.push_k(
                GlKernelId::EmbedLookupNvfp4,
                [32, 1, 1],
                [256, 1, 1],
                &PGlEmbedLookupNvfp4 {
                    out_f32: sb + scratch::RES,
                    tok_ids: sb + scratch::SCALAR_TREE_TOK,
                    w_data: wb + hdr.embed_data_off,
                    w_scales: wb + hdr.embed_scale_off,
                    batch_ptr: b32_ptr,
                    w_s2: hdr.embed_s2,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                    vocab_size: VOCAB_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Verify32, 32, b32_ptr, pos_ptr, true)?;
            self.record_lm_head_sample_tree32(hdr)?;
            self.push_k(
                GlKernelId::DfTreeAccept,
                [1, 1, 1],
                [32, 1, 1],
                &PGlDfTreeAccept {
                    tree_tok: sb + scratch::SCALAR_TREE_TOK,
                    tree_parent: sb + scratch::SCALAR_TREE_PARENT,
                    target_out_tok: sb + scratch::SCALAR_TREE_OUT_TOK,
                    out_tok_emit: sb + scratch::SCALAR_TREE_EMIT_TOK,
                    accept_path: sb + scratch::SCALAR_TREE_ACCEPT_PATH_32,
                    pos_ptr,
                    accept_out: sb + scratch::SCALAR_DF_ACCEPT,
                    anchor_out: sb + scratch::SCALAR_DF_ANCHOR,
                    commit_b_out: sb + scratch::SCALAR_DF_COMMIT_B,
                    commit_pos_out: sb + scratch::SCALAR_DF_COMMIT_POS,
                    ctx_len_inout: sb + scratch::SCALAR_DF_CTX_LEN,
                    tree_size: 32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::TreeKvCompact,
                [57, 32, 1],
                [256, 1, 1],
                &PGlTreeKvCompact {
                    swa_slots: self.swa_slots_va,
                    swa_tree_kv: self.swa_tree_kv_va,
                    glb_slots: self.global_slots_va,
                    glb_tree_kv: self.glb_tree_kv_va,
                    df_taps_dst: sb + scratch::DF_TAPS,
                    df_taps_src: sb + scratch::DF_TAPS + (32 * 5 * HIDDEN_SIZE * 4) as u64,
                    accept_path: sb + scratch::SCALAR_TREE_ACCEPT_PATH_32,
                    accept_out: sb + scratch::SCALAR_DF_ACCEPT,
                    commit_pos_ptr: sb + scratch::SCALAR_DF_COMMIT_POS,
                    active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                    glb_slot_stride: self.global_slot_bytes,
                    glb_layer_stride: self.global_layer_bytes,
                },
                true,
            )?;
            self.record_df_commit_ops(
                hdr,
                sb + scratch::SCALAR_DF_COMMIT_B,
                sb + scratch::SCALAR_DF_COMMIT_POS,
                32,
                false,
            )?;
        } else if eff_mode == 1 {
            let b16_ptr = sb + scratch::SCALAR_DF_BATCH_16;
            self.record_df16_draft_ops(hdr, 16)?;

            // 4. Target B=16 calibrated adaptive tree verification (`LmHeadScreen1Q2_16`, half attn/norm/gemm!)
            self.push_k(
                GlKernelId::EmbedLookupNvfp4,
                [16, 1, 1],
                [256, 1, 1],
                &PGlEmbedLookupNvfp4 {
                    out_f32: sb + scratch::RES,
                    tok_ids: sb + scratch::SCALAR_TREE_TOK,
                    w_data: wb + hdr.embed_data_off,
                    w_scales: wb + hdr.embed_scale_off,
                    batch_ptr: b16_ptr,
                    w_s2: hdr.embed_s2,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                    vocab_size: VOCAB_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Verify16Tree, 16, b16_ptr, pos_ptr, true)?;
            self.record_lm_head_sample_tree16(hdr)?;
            self.push_k(
                GlKernelId::DfTreeAccept,
                [1, 1, 1],
                [32, 1, 1],
                &PGlDfTreeAccept {
                    tree_tok: sb + scratch::SCALAR_TREE_TOK,
                    tree_parent: sb + scratch::SCALAR_TREE_PARENT,
                    target_out_tok: sb + scratch::SCALAR_TREE_OUT_TOK,
                    out_tok_emit: sb + scratch::SCALAR_TREE_EMIT_TOK,
                    accept_path: sb + scratch::SCALAR_TREE_ACCEPT_PATH_32,
                    pos_ptr,
                    accept_out: sb + scratch::SCALAR_DF_ACCEPT,
                    anchor_out: sb + scratch::SCALAR_DF_ANCHOR,
                    commit_b_out: sb + scratch::SCALAR_DF_COMMIT_B,
                    commit_pos_out: sb + scratch::SCALAR_DF_COMMIT_POS,
                    ctx_len_inout: sb + scratch::SCALAR_DF_CTX_LEN,
                    tree_size: 16,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::TreeKvCompact,
                [57, 16, 1],
                [256, 1, 1],
                &PGlTreeKvCompact {
                    swa_slots: self.swa_slots_va,
                    swa_tree_kv: self.swa_tree_kv_va,
                    glb_slots: self.global_slots_va,
                    glb_tree_kv: self.glb_tree_kv_va,
                    df_taps_dst: sb + scratch::DF_TAPS,
                    df_taps_src: sb + scratch::DF_TAPS + (32 * 5 * HIDDEN_SIZE * 4) as u64,
                    accept_path: sb + scratch::SCALAR_TREE_ACCEPT_PATH_32,
                    accept_out: sb + scratch::SCALAR_DF_ACCEPT,
                    commit_pos_ptr: sb + scratch::SCALAR_DF_COMMIT_POS,
                    active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                    glb_slot_stride: self.global_slot_bytes,
                    glb_layer_stride: self.global_layer_bytes,
                },
                true,
            )?;
            self.record_df_commit_ops(
                hdr,
                sb + scratch::SCALAR_DF_COMMIT_B,
                sb + scratch::SCALAR_DF_COMMIT_POS,
                16,
                false,
            )?;
        } else {
            let b16_ptr = sb + scratch::SCALAR_DF_BATCH_16;
            self.record_df16_draft_ops(hdr, 0)?;

            // 4. Target B=16 linear verification directly from on-GPU SCALAR_DRAFT_IDS[0..15] (0 TreeKvCompact!)
            self.push_k(
                GlKernelId::EmbedLookupNvfp4,
                [DF_BLOCK_SIZE as u32, 1, 1],
                [256, 1, 1],
                &PGlEmbedLookupNvfp4 {
                    out_f32: sb + scratch::RES,
                    tok_ids: sb + scratch::SCALAR_DRAFT_IDS,
                    w_data: wb + hdr.embed_data_off,
                    w_scales: wb + hdr.embed_scale_off,
                    batch_ptr: b16_ptr,
                    w_s2: hdr.embed_s2,
                    apply_norm: 1,
                    hidden_size: HIDDEN_SIZE as u32,
                    vocab_size: VOCAB_SIZE as u32,
                },
                true,
            )?;
            self.record_target_layers(hdr, BodyKind::Verify16, DF_BLOCK_SIZE as u32, b16_ptr, pos_ptr, true)?;
            self.record_df16_tail_ops(hdr)?;
        }

        self.end_pdl_slice(start)
    }

    /// Standalone 5-layer DFlash-2 draft graph (used per lane before batched 52L multi-slot verify).
    pub(super) fn record_df16_draft_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let start = self.begin_pdl_slice();
        self.record_df16_draft_ops(hdr, 0)?;
        self.end_pdl_slice(start)
    }

    /// Batched 52-layer target verification across `B = L*16` tokens (`L = 2` via `MbVerify16B32`
    /// `gridDim.z = 1`, or `L = 3..4` via `MbVerify16` `gridDim.z = 2` `Nvfp4GemmN32`/`N64` +
    /// per-lane `GqaVerSplitk` + `GqaReduceGate`). Reads `SCALAR_MB_DRAFT_IDS` directly so
    /// Phase 1 -> Phase 2 -> Phase 3a chain in 1 GPU submit.
    pub(super) fn record_mb_verify16_graph(
        &mut self,
        hdr: &GlimmerHeader,
        b32_only: bool,
    ) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let b_ptr = sb + scratch::SCALAR_BATCH;
        let pos_ptr = sb + scratch::SCALAR_POS;
        let max_b = if b32_only {
            (2 * DF_BLOCK_SIZE) as u32
        } else {
            (GL_MB_DF16_MAX_LANES * DF_BLOCK_SIZE) as u32
        };
        let body_kind = if b32_only {
            BodyKind::MbVerify16B32
        } else {
            BodyKind::MbVerify16
        };
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::EmbedLookupNvfp4,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlEmbedLookupNvfp4 {
                out_f32: sb + scratch::RES,
                tok_ids: sb + scratch::SCALAR_MB_DRAFT_IDS,
                w_data: wb + hdr.embed_data_off,
                w_scales: wb + hdr.embed_scale_off,
                batch_ptr: b_ptr,
                w_s2: hdr.embed_s2,
                apply_norm: 1,
                hidden_size: HIDDEN_SIZE as u32,
                vocab_size: VOCAB_SIZE as u32,
            },
            true,
        )?;
        self.record_target_layers(hdr, body_kind, max_b, b_ptr, pos_ptr, true)?;
        self.end_pdl_slice(start)
    }

    /// Standalone post-verify tail graph: LM-head sampling + DfCheckAccept + DFlash-2 ring commit on `NORM_OUT[0..16]` & `DF_TAPS[0..16]`.
    pub(super) fn record_df16_tail_commit_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let start = self.begin_pdl_slice();
        self.record_df16_tail_ops(hdr)?;
        self.end_pdl_slice(start)
    }

    /// GPU-to-GPU copy of lane `lane_idx` (`1..=3`) slices of `NORM_OUT` (416 KiB) and `DF_TAPS` (2.03 MiB) to offset 0.
    pub(super) fn record_mb_lane_copy_graph(&mut self, lane_idx: usize) -> Result<GraphSlice, ExecError> {
        let sb = self.scratch_va;
        let norm_u32 = (DF_BLOCK_SIZE * HIDDEN_SIZE) as u64;
        let norm_bytes = norm_u32 * 4;
        let taps_u32 = (DF_BLOCK_SIZE * 5 * HIDDEN_SIZE) as u64;
        let taps_bytes = taps_u32 * 4;
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::KvCopy,
            [(norm_u32.div_ceil(1024) as u32).min(1024), 1, 1],
            [256, 1, 1],
            &PGlKvCopy {
                dst: sb + scratch::NORM_OUT,
                src: sb + scratch::NORM_OUT + (lane_idx as u64) * norm_bytes,
                num_u32: norm_u32,
            },
            false,
        )?;
        self.push_k(
            GlKernelId::KvCopy,
            [(taps_u32.div_ceil(1024) as u32).min(1024), 1, 1],
            [256, 1, 1],
            &PGlKvCopy {
                dst: sb + scratch::DF_TAPS,
                src: sb + scratch::DF_TAPS + (lane_idx as u64) * taps_bytes,
                num_u32: taps_u32,
            },
            false,
        )?;
        self.end_pdl_slice(start)
    }

    /// Single-pass 64-row Basalt Q2 LM-head + exact NVFP4 rescore for all L=2..4 MB-DF16 lanes
    /// (`32`, `48`, or `64` verified tokens), reading the 420 MiB Q2 matrix ONCE (`mode = 4`).
    pub(super) fn record_mb_lm_all_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let scnt_ptr = sb + scratch::SCALAR_BATCH;
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::Q2QuantX,
            [64, 1, 1],
            [256, 1, 1],
            &PGlQ2QuantX {
                q2_xi: sb + scratch::Q2_X64_I8,
                q2_xd: sb + scratch::Q2_X64_D,
                q2_xs: sb + scratch::Q2_X64_SUM,
                q2_bad: sb + scratch::Q2_X64_BAD,
                x_f32: sb + scratch::NORM_OUT,
                batch_ptr: 0,
                sample_cnt_ptr: scnt_ptr,
                fixed_cnt: 0,
                is_tail: 0,
                hidden_size: HIDDEN_SIZE as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadScreen1Q2,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PGlLmHeadScreen1Q2 {
                cand_vals: sb + scratch::Q2_CAND64_VAL,
                cand_ids: sb + scratch::Q2_CAND64_ID,
                q2_xi: sb + scratch::Q2_X64_I8,
                q2_xd: sb + scratch::Q2_X64_D,
                q2_xs: sb + scratch::Q2_X64_SUM,
                wq: self.lm_head_q2_va,
                sc: self.lm_head_q2_sc_va,
                sample_cnt_ptr: scnt_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_SLOT_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_SLOT_SEED,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                fixed_cnt: 0,
                mode: 4,
                num_tiles: GL_Q2_TILES as u32,
                grid_x: LM_HEAD_GRID,
                samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadRescoreNvfp4,
            [64, 1, 1],
            [512, 1, 1],
            &PGlLmHeadRescoreNvfp4 {
                out_a: sb + scratch::SCALAR_MB_OUT_TOK,
                out_b: 0,
                cand_vals: sb + scratch::Q2_CAND64_VAL,
                cand_ids: sb + scratch::Q2_CAND64_ID,
                x_f32: sb + scratch::NORM_OUT,
                w_data: wb + hdr.lm_head_data_off,
                w_scales: wb + hdr.lm_head_scale_off,
                q2_bad: sb + scratch::Q2_X64_BAD,
                batch_ptr: 0,
                sample_cnt_ptr: scnt_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_SLOT_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_SLOT_SEED,
                w_s2: hdr.lm_head_s2,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                flags_grid: pack_gl_rescore_flags(0, 0, 4, LM_HEAD_GRID),
                vocab_size: VOCAB_SIZE as u32,
                hidden_size: HIDDEN_SIZE as u32,
                samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG,
            },
            true,
        )?;
        self.end_pdl_slice(start)
    }

    /// Direct per-lane DFlash-2 commit slice reading `DF_TAPS[lane_idx]` in-place (zero `KvCopy`)
    /// so all active MB-DF16 lanes commit in a single chained GPU submit.
    pub(super) fn record_mb_df_commit_graph(
        &mut self,
        hdr: &GlimmerHeader,
        lane_idx: usize,
    ) -> Result<GraphSlice, ExecError> {
        let sb = self.scratch_va;
        let taps_bytes = (DF_BLOCK_SIZE * 5 * HIDDEN_SIZE * 4) as u64;
        let off = (lane_idx as u64) * 4;
        let start = self.begin_pdl_slice();
        self.record_df_commit_ops_at(
            hdr,
            sb + scratch::DF_TAPS + (lane_idx as u64) * taps_bytes,
            sb + scratch::SCALAR_MB_COMMIT_SLOT + off,
            sb + scratch::SCALAR_MB_COMMIT_B + off,
            sb + scratch::SCALAR_MB_COMMIT_POS + off,
            DF_BLOCK_SIZE as u32,
            false,
            true,
        )?;
        self.end_pdl_slice(start)
    }

    /// Batched 5L DFlash-2 draft body for `n_lanes` (`2` -> `B=32`, `4` -> `B=48..64`), reading
    /// the 1.28 GiB 5L draft MLP weights ONCE across all lanes and compacting the `15 * n_lanes`
    /// final-normed draft hidden states contiguously into `RES[0..15*n_lanes]` for 1 Q2 sweep.
    pub(super) fn record_mb_df_body_batched_graph(
        &mut self,
        hdr: &GlimmerHeader,
        n_lanes: usize,
    ) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let max_b = (n_lanes * DF_BLOCK_SIZE) as u32;
        let batch_ptr = sb + scratch::SCALAR_BATCH;
        let x_buf = sb + scratch::RES;
        let xn_buf = sb + scratch::NORM_OUT;
        let mlp_gemm = if n_lanes <= 2 {
            GlKernelId::Nvfp4GemmN64
        } else {
            GlKernelId::Nvfp4GemmM64N64
        };

        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::DfInitBlock,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlDfInitBlock {
                x_out: x_buf,
                anchor_ptr: sb + scratch::SCALAR_MB_DF_ANCHOR,
                embed_data: wb + hdr.embed_data_off,
                embed_scales: wb + hdr.embed_scale_off,
                embed_s2: hdr.embed_s2,
                mask_token_id: dfh.mask_token_id,
                hidden_size: HIDDEN_SIZE as u32,
                block_size: max_b,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::RmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: xn_buf,
                x_f32: x_buf,
                w_f32: wb + dfh.layers[0].in_norm,
                batch_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: 1,
                split_k_stride: 0,
            },
            true,
        )?;

        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let ring_va = self.df_ring_va + (dl as u64) * self.df_ring_layer_bytes;

            // Attention sublayer: single-pass 1x weight reads across all L=2..4 lanes (W4A16 preserves bit-exact acceptance)
            self.push_k(
                GlKernelId::DfConv2ProjPre,
                [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1],
                [256, 1, 1],
                &PGlDfConv2ProjPre {
                    coeff_part: sb + scratch::MB_DF_CONV_PART,
                    x_in: xn_buf,
                    proj_bf16: wb + dlo.attn_conv_proj,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2Apply,
                [max_b, 1, 1],
                [512, 1, 1],
                &PGlDfConv2Apply {
                    conv_out: sb + scratch::MB_DF_CONV_OUT,
                    coeff_out: sb + scratch::MB_DF_CONV_COEFF,
                    coeff_part: sb + scratch::MB_DF_CONV_PART,
                    x_in: xn_buf,
                    base_bf16: wb + dlo.attn_conv_base,
                    out_data: 0,
                    out_scales: 0,
                    out_s2: 0,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                    split_k_cnt: 2,
                    write_nvfp4: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::Nvfp4W4a16GemmB16,
                [(DF_QKV_DIM as u32).div_ceil(64), 1, 1],
                [256, 1, 1],
                &PGlNvfp4W4a16GemmB16 {
                    out_f32: sb + scratch::DF_QKV,
                    x_f32: sb + scratch::MB_DF_CONV_OUT,
                    w_data: wb + dlo.w_qkv_data,
                    w_scales: wb + dlo.w_qkv_scale,
                    batch_ptr,
                    n_out: DF_QKV_DIM as u32,
                    k_in: HIDDEN_SIZE as u32,
                    w_s2: dlo.w_qkv_s2,
                    out_stride: DF_QKV_DIM as u32,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfQkRopeRing,
                [40, max_b, 1],
                [128, 1, 1],
                &PGlDfQkRopeRing {
                    q_rot_out: sb + scratch::Q_ROT,
                    k_blk_out: sb + scratch::MB_DF_K_BLK,
                    v_blk_out: sb + scratch::MB_DF_V_BLK,
                    ring_layer: ring_va,
                    qkv_in: sb + scratch::DF_QKV,
                    q_norm_w: wb + dlo.q_norm,
                    k_norm_w: wb + dlo.k_norm,
                    pos_ptr: sb + scratch::SCALAR_MB_DF_POS,
                    batch_ptr,
                    active_slot_ptr: sb + scratch::SCALAR_MB_DF_SLOT,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    commit_only: 0,
                    qkv_stride: DF_QKV_DIM as u32,
                    rope_inv_step: ROPE_INV_STEP_500K,
                    eps: RMS_NORM_EPS,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfWindowGqa,
                [DF_Q_HEADS as u32, n_lanes as u32, 1],
                [256, 1, 1],
                &PGlDfWindowGqa {
                    attn_out: sb + scratch::ATTN_OUT,
                    q_rot: sb + scratch::Q_ROT,
                    k_blk: sb + scratch::MB_DF_K_BLK,
                    v_blk: sb + scratch::MB_DF_V_BLK,
                    ring_layer: ring_va,
                    ctx_len_ptr: sb + scratch::SCALAR_MB_DF_POS,
                    active_slot_ptr: sb + scratch::SCALAR_MB_DF_SLOT,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    block_size: DF_BLOCK_SIZE as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::Nvfp4W4a16GemmB16,
                [(HIDDEN_SIZE as u32).div_ceil(64), 2, 1],
                [256, 1, 1],
                &PGlNvfp4W4a16GemmB16 {
                    out_f32: sb + scratch::DELTA,
                    x_f32: sb + scratch::ATTN_OUT,
                    w_data: wb + dlo.w_o_data,
                    w_scales: wb + dlo.w_o_scale,
                    batch_ptr,
                    n_out: HIDDEN_SIZE as u32,
                    k_in: DF_Q_DIM as u32,
                    w_s2: dlo.w_o_s2,
                    out_stride: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2PostAddNorm,
                [max_b, 1, 1],
                [512, 1, 1],
                &PGlDfConv2PostAddNorm {
                    res_inout: x_buf,
                    h_out: xn_buf,
                    sub_in: sb + scratch::DELTA,
                    coeff_in: sb + scratch::MB_DF_CONV_COEFF,
                    base_bf16: wb + dlo.attn_conv_base,
                    norm_w: wb + dlo.post_attn_norm,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                    eps: RMS_NORM_EPS,
                    write_h_out: 1,
                    split_k_cnt: 2,
                    split_k_stride: max_b * (HIDDEN_SIZE as u32),
                },
                true,
            )?;

            // MLP sublayer: 1x GDDR7 weight read across all lanes (w_gu 149.5 MiB + w_down 74.8 MiB)
            self.push_k(
                GlKernelId::DfConv2ProjPre,
                [(DF_CONV_GROUPS as u32 * 4).div_ceil(16), 2, 1],
                [256, 1, 1],
                &PGlDfConv2ProjPre {
                    coeff_part: sb + scratch::MB_DF_CONV_PART,
                    x_in: xn_buf,
                    proj_bf16: wb + dlo.mlp_conv_proj,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfConv2Apply,
                [max_b, 1, 1],
                [512, 1, 1],
                &PGlDfConv2Apply {
                    conv_out: sb + scratch::MB_DF_CONV_OUT,
                    coeff_out: sb + scratch::MB_DF_CONV_COEFF,
                    coeff_part: sb + scratch::MB_DF_CONV_PART,
                    x_in: xn_buf,
                    base_bf16: wb + dlo.mlp_conv_base,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                    split_k_cnt: 2,
                    write_nvfp4: 1,
                },
                true,
            )?;
            self.push_k(
                mlp_gemm,
                [(GATE_UP_DIM as u32).div_ceil(64), 1, 1],
                [256, 1, 1],
                &PGlNvfp4Gemm {
                    out_f32: sb + scratch::GATE_UP_OUT,
                    x_data: sb + scratch::ACT_NVFP4_DATA,
                    x_scales: sb + scratch::ACT_NVFP4_SC,
                    x_s2: sb + scratch::ACT_NVFP4_S2,
                    w_data: wb + dlo.w_gu_data,
                    w_scales: wb + dlo.w_gu_scale,
                    batch_ptr,
                    n_out: GATE_UP_DIM as u32,
                    k_in: HIDDEN_SIZE as u32,
                    w_s2: dlo.w_gu_s2,
                    out_stride: GATE_UP_DIM as u32,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::SwigluQuantNvfp4,
                [max_b, 4, 1],
                [256, 1, 1],
                &PGlSwigluQuantNvfp4 {
                    out_f32: sb + scratch::FFN_ACT,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    gate_up_f32: sb + scratch::GATE_UP_OUT,
                    batch_ptr,
                    inter_size: INTERMEDIATE_SIZE as u32,
                    write_nvfp4: 1,
                },
                true,
            )?;
            let df_dn_sk = if n_lanes <= 2 { 6u32 } else { 5u32 };
            self.push_k(
                mlp_gemm,
                [(HIDDEN_SIZE as u32).div_ceil(64), df_dn_sk, 1],
                [256, 1, 1],
                &PGlNvfp4Gemm {
                    out_f32: sb + scratch::DELTA,
                    x_data: sb + scratch::ACT_NVFP4_DATA,
                    x_scales: sb + scratch::ACT_NVFP4_SC,
                    x_s2: sb + scratch::ACT_NVFP4_S2,
                    w_data: wb + dlo.w_down_data,
                    w_scales: wb + dlo.w_down_scale,
                    batch_ptr,
                    n_out: HIDDEN_SIZE as u32,
                    k_in: INTERMEDIATE_SIZE as u32,
                    w_s2: dlo.w_down_s2,
                    out_stride: HIDDEN_SIZE as u32,
                },
                true,
            )?;
            let next_norm = if dl + 1 < DF_NUM_LAYERS {
                wb + dfh.layers[dl + 1].in_norm
            } else {
                wb + dfh.final_norm
            };
            self.push_k(
                GlKernelId::DfConv2PostAddNorm,
                [max_b, 1, 1],
                [512, 1, 1],
                &PGlDfConv2PostAddNorm {
                    res_inout: x_buf,
                    h_out: xn_buf,
                    sub_in: sb + scratch::DELTA,
                    coeff_in: sb + scratch::MB_DF_CONV_COEFF,
                    base_bf16: wb + dlo.mlp_conv_base,
                    norm_w: next_norm,
                    hidden_size: HIDDEN_SIZE as u32,
                    block_size: max_b,
                    eps: RMS_NORM_EPS,
                    write_h_out: 1,
                    split_k_cnt: df_dn_sk,
                    split_k_stride: max_b * (HIDDEN_SIZE as u32),
                },
                true,
            )?;
        }

        // Compact the 15 draft rows per lane (skipping anchor row 0) from NORM_OUT into RES[0..15*n_lanes]
        let num_u32 = (DF_NUM_DRAFTS * HIDDEN_SIZE) as u64;
        let dst_lane_bytes = num_u32 * 4;
        let src_lane_bytes = (DF_BLOCK_SIZE * HIDDEN_SIZE * 4) as u64;
        for li in 0..n_lanes {
            self.push_k(
                GlKernelId::KvCopy,
                [(num_u32.div_ceil(1024) as u32).min(1024), 1, 1],
                [256, 1, 1],
                &PGlKvCopy {
                    dst: x_buf + (li as u64) * dst_lane_bytes,
                    src: xn_buf + (li as u64) * src_lane_bytes + ((HIDDEN_SIZE * 4) as u64),
                    num_u32,
                },
                true,
            )?;
        }
        self.end_pdl_slice(start)
    }

    /// Single-submit on-GPU multi-lane accept + batched DFlash-2 context commit across all L=2..4 lanes:
    /// packs all accepted tap rows (`total <= 64`) via indirect gather in `QuantNvfp4`, reads `124.6 MiB`
    /// `dfh.fc` ONCE (`Nvfp4GemmM64N64` Split-K=5) and `5x 7.67 MiB` `w_qkv[4096..6144]` ONCE (W4A16),
    /// then commits every token directly to its own slot's FP8 ring (`commit_only = 3`).
    pub(super) fn record_mb_df_commit_all_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let taps_k = (HIDDEN_SIZE * 5) as u32;
        let total_b_ptr = sb + scratch::SCALAR_MB_COMMIT_TOTAL;
        let max_b = (GL_MB_DF16_MAX_LANES * DF_BLOCK_SIZE) as u32;
        let kv_row_data_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
        let kv_row_scale_off = (DF_Q_DIM as u64) * ((HIDDEN_SIZE / 16) as u64);
        let kv_out = (2 * DF_KV_DIM) as u32;

        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::MbDfAcceptPack,
            [1, 1, 1],
            [32, 1, 1],
            &PGlMbDfAcceptPack {
                mb_draft_ids: sb + scratch::SCALAR_MB_DRAFT_IDS,
                mb_out_tok: sb + scratch::SCALAR_MB_OUT_TOK,
                mb_df_slot: sb + scratch::SCALAR_MB_DF_SLOT,
                mb_df_pos: sb + scratch::SCALAR_MB_DF_POS,
                batch_ptr: sb + scratch::SCALAR_BATCH,
                mb_accept_out: sb + scratch::SCALAR_MB_COMMIT_B,
                total_commit_b_out: total_b_ptr,
                commit_src_row_out: sb + scratch::SCALAR_MB_COMMIT_SRC_ROW,
                commit_slot_out: sb + scratch::SCALAR_MB_COMMIT_SLOT_ROW,
                commit_pos_out: sb + scratch::SCALAR_MB_COMMIT_POS_ROW,
                slot0_ctx_len_inout: sb + scratch::SCALAR_DF_CTX_LEN,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::QuantNvfp4,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlQuantNvfp4 {
                out_data: sb + scratch::ACT_NVFP4_DATA,
                out_scales: sb + scratch::ACT_NVFP4_SC,
                out_s2: sb + scratch::ACT_NVFP4_S2,
                x_f32: sb + scratch::DF_TAPS,
                batch_ptr: total_b_ptr,
                k_in: taps_k,
                x_stride: taps_k,
                src_idx_ptr: sb + scratch::SCALAR_MB_COMMIT_SRC_ROW,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::Nvfp4GemmM64N64,
            [(HIDDEN_SIZE as u32).div_ceil(64), 5, 1],
            [256, 1, 1],
            &PGlNvfp4Gemm {
                out_f32: sb + scratch::DF_CTX,
                x_data: sb + scratch::ACT_NVFP4_DATA,
                x_scales: sb + scratch::ACT_NVFP4_SC,
                x_s2: sb + scratch::ACT_NVFP4_S2,
                w_data: wb + dfh.fc_data,
                w_scales: wb + dfh.fc_scale,
                batch_ptr: total_b_ptr,
                n_out: HIDDEN_SIZE as u32,
                k_in: taps_k,
                w_s2: dfh.fc_s2,
                out_stride: HIDDEN_SIZE as u32,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::RmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: sb + scratch::DF_CTX,
                x_f32: sb + scratch::DF_CTX,
                w_f32: wb + dfh.hidden_norm,
                batch_ptr: total_b_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: 5,
                split_k_stride: max_b * (HIDDEN_SIZE as u32),
            },
            true,
        )?;
        for dl in 0..DF_NUM_LAYERS {
            let dlo = &dfh.layers[dl];
            let ring_va = self.df_ring_va + (dl as u64) * self.df_ring_layer_bytes;
            self.push_k(
                GlKernelId::Nvfp4W4a16GemmB16,
                [kv_out.div_ceil(64), 1, 1],
                [256, 1, 1],
                &PGlNvfp4W4a16GemmB16 {
                    out_f32: sb + scratch::DF_QKV,
                    x_f32: sb + scratch::DF_CTX,
                    w_data: wb + dlo.w_qkv_data + kv_row_data_off,
                    w_scales: wb + dlo.w_qkv_scale + kv_row_scale_off,
                    batch_ptr: total_b_ptr,
                    n_out: kv_out,
                    k_in: HIDDEN_SIZE as u32,
                    w_s2: dlo.w_qkv_s2,
                    out_stride: kv_out,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::DfQkRopeRing,
                [40, max_b, 1],
                [128, 1, 1],
                &PGlDfQkRopeRing {
                    q_rot_out: sb + scratch::DF_Q_ROT,
                    k_blk_out: sb + scratch::DF_K_BLK,
                    v_blk_out: sb + scratch::DF_V_BLK,
                    ring_layer: ring_va,
                    qkv_in: sb + scratch::DF_QKV,
                    q_norm_w: wb + dlo.q_norm,
                    k_norm_w: wb + dlo.k_norm,
                    pos_ptr: sb + scratch::SCALAR_MB_COMMIT_POS_ROW,
                    batch_ptr: total_b_ptr,
                    active_slot_ptr: sb + scratch::SCALAR_MB_COMMIT_SLOT_ROW,
                    ring_slot_stride: DF_RING_SLOT_BYTES,
                    commit_only: 3,
                    qkv_stride: kv_out,
                    rope_inv_step: ROPE_INV_STEP_500K,
                    eps: RMS_NORM_EPS,
                },
                true,
            )?;
        }
        self.end_pdl_slice(start)
    }

    /// Single-pass 60-row Basalt Q2 LM-head top-16 (`mode = 2`) for all L=2..4 MB-DF16 draft lanes
    /// (`30`, `45`, or `60` tokens), reading the 420 MiB Q2 matrix ONCE and writing `MB_DF_CAND_{VAL,ID}`.
    pub(super) fn record_mb_df_q2_all_graph(&mut self, hdr: &GlimmerHeader) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let scnt_ptr = sb + scratch::SCALAR_MB_DF_Q2_CNT;
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::Q2QuantX,
            [60, 1, 1],
            [256, 1, 1],
            &PGlQ2QuantX {
                q2_xi: sb + scratch::Q2_X64_I8,
                q2_xd: sb + scratch::Q2_X64_D,
                q2_xs: sb + scratch::Q2_X64_SUM,
                q2_bad: sb + scratch::Q2_X64_BAD,
                x_f32: sb + scratch::RES,
                batch_ptr: 0,
                sample_cnt_ptr: scnt_ptr,
                fixed_cnt: 0,
                is_tail: 0,
                hidden_size: HIDDEN_SIZE as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadScreen1Q2,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PGlLmHeadScreen1Q2 {
                cand_vals: sb + scratch::Q2_CAND64_VAL,
                cand_ids: sb + scratch::Q2_CAND64_ID,
                q2_xi: sb + scratch::Q2_X64_I8,
                q2_xd: sb + scratch::Q2_X64_D,
                q2_xs: sb + scratch::Q2_X64_SUM,
                wq: self.lm_head_q2_va,
                sc: self.lm_head_q2_sc_va,
                sample_cnt_ptr: scnt_ptr,
                inv_temp_ptr: 0,
                seed_ptr: 0,
                out_mult: 1.0,
                softcap: 0.0,
                fixed_cnt: 0,
                mode: 2,
                num_tiles: GL_Q2_TILES as u32,
                grid_x: LM_HEAD_GRID,
                samp_cfg_ptr: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadRescoreNvfp4,
            [60, 1, 1],
            [512, 1, 1],
            &PGlLmHeadRescoreNvfp4 {
                out_a: sb + scratch::MB_DF_CAND_VAL,
                out_b: sb + scratch::MB_DF_CAND_ID,
                cand_vals: sb + scratch::Q2_CAND64_VAL,
                cand_ids: sb + scratch::Q2_CAND64_ID,
                x_f32: sb + scratch::RES,
                w_data: wb + hdr.lm_head_data_off,
                w_scales: wb + hdr.lm_head_scale_off,
                q2_bad: sb + scratch::Q2_X64_BAD,
                batch_ptr: 0,
                sample_cnt_ptr: scnt_ptr,
                inv_temp_ptr: 0,
                seed_ptr: 0,
                w_s2: hdr.lm_head_s2,
                out_mult: 1.0,
                softcap: 0.0,
                flags_grid: pack_gl_rescore_flags(0, 0, 2, LM_HEAD_GRID),
                vocab_size: VOCAB_SIZE as u32,
                hidden_size: HIDDEN_SIZE as u32,
                samp_cfg_ptr: 0,
            },
            true,
        )?;
        self.end_pdl_slice(start)
    }

    /// Per-lane DFlash-2 CandidateSelector + Zero-Entropy walk reading `MB_DF_CAND_{VAL,ID}`
    /// and writing `SCALAR_MB_DRAFT_IDS[lane_idx * 16 .. (lane_idx + 1) * 16]`.
    pub(super) fn record_mb_df_sel_graph(
        &mut self,
        hdr: &GlimmerHeader,
        lane_idx: usize,
    ) -> Result<GraphSlice, ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let dfh = &hdr.dflash2;
        let x_ptr = sb + scratch::RES + ((lane_idx * DF_NUM_DRAFTS * HIDDEN_SIZE) as u64) * 4;
        let cand_off = (lane_idx * DF_NUM_DRAFTS * 16 * 4) as u64;
        let cand_val_ptr = sb + scratch::MB_DF_CAND_VAL + cand_off;
        let cand_id_ptr = sb + scratch::MB_DF_CAND_ID + cand_off;
        let off4 = (lane_idx as u64) * 4;
        let start = self.begin_pdl_slice();
        self.push_k(
            GlKernelId::DfHiddenProjBf16,
            [(DF_SEL_RANK as u32).div_ceil(8), 1, 1],
            [256, 1, 1],
            &PGlDfHiddenProjBf16 {
                out_f32: sb + scratch::DF_SEL_H,
                x_f32: x_ptr,
                w_bf16: wb + dfh.sel_hidden_proj,
                num_slots: DF_NUM_DRAFTS as u32,
                hidden_size: HIDDEN_SIZE as u32,
                rank: DF_SEL_RANK as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::DfPairScores,
            [DF_NUM_DRAFTS as u32, 16, 1],
            [256, 1, 1],
            &PGlDfPairScores {
                scores_out: sb + scratch::DF_PAIR_SCORES,
                cand_vals: cand_val_ptr,
                cand_ids: cand_id_ptr,
                sel_h: sb + scratch::DF_SEL_H,
                pred_cb_bf16: wb + dfh.sel_pred_codebook,
                succ_cb_bf16: wb + dfh.sel_succ_codebook,
                anchor_ptr: sb + scratch::SCALAR_MB_DF_ANCHOR + off4,
                num_slots: DF_NUM_DRAFTS as u32,
                rank: DF_SEL_RANK as u32,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::DfSelectWalk,
            [1, 1, 1],
            [32, 1, 1],
            &PGlDfSelectWalk {
                draft_ids_out: sb + scratch::SCALAR_MB_DRAFT_IDS + ((lane_idx * DF_BLOCK_SIZE * 4) as u64),
                scores_in: sb + scratch::DF_PAIR_SCORES,
                cand_ids: cand_id_ptr,
                anchor_ptr: sb + scratch::SCALAR_MB_DF_ANCHOR + off4,
                inv_temp_ptr: sb + scratch::SCALAR_SLOT_INV_TEMP + off4,
                seed_ptr: sb + scratch::SCALAR_SLOT_SEED + (lane_idx as u64) * 8,
                out_mult: 1.0,
                softcap: 0.0,
                num_slots: DF_NUM_DRAFTS as u32,
                _pad: 0,
                samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG + (lane_idx as u64) * 32,
            },
            true,
        )?;
        self.end_pdl_slice(start)
    }
}
