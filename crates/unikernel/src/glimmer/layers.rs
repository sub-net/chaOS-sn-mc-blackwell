//! Target transformer layer and LM-head graph recording for [`GlimmerEngine`].

use chaos::gb202::exec::ExecError;
use inference::glimmer::{
    GATE_UP_DIM, GL_Q2_TILES, GLOBAL_KV_ROW_BYTES, GlKernelId, GlimmerHeader, HIDDEN_SIZE, INTERMEDIATE_SIZE, KV_HEADS, KV_ROW_BYTES, LAYER_KIND_GLOBAL, LAYER_KIND_SWA, LM_HEAD_GRID, LOGIT_SOFTCAP, NUM_LAYERS, OUTPUT_MULTIPLIER, PGlGqaDecodeSplitk, PGlGqaPrefill, PGlGqaReduceGate, PGlGqaVerSplitk, PGlLmHeadRescoreNvfp4, PGlLmHeadSample1, PGlLmHeadSample2, PGlLmHeadScreen1Q2, PGlMbGqaDecode, PGlMbLmHeadSample1, PGlMbQkNormRopeCache, PGlNvfp4Gemm, PGlNvfp4Matvec, PGlPostNormAddPreNorm, PGlQ2QuantX, PGlQkNormRopeCache, PGlQuantNvfp4, PGlRmsNorm, PGlSwigluQuantNvfp4, PGlTapCopy, POST_NORM_EPS, Q_DIM, Q_HEADS, QK_ATTN_SCALE, QKVG_DIM, RMS_NORM_EPS, SWA_SLOT_KV_BYTES, SWA_WINDOW, VOCAB_SIZE, pack_gl_rescore_flags, scratch,
};

use super::{
    GlimmerEngine, BodyKind, GQA_SPLITS_DECODE, ROPE_INV_STEP_500K, sm_aligned_matvec_grid,
};

impl GlimmerEngine {
    // -----------------------------------------------------------------------
    // Graph recording helpers
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_target_layers(
        &mut self,
        hdr: &GlimmerHeader,
        kind: BodyKind,
        max_b: u32,
        batch_ptr: u64,
        pos_ptr: u64,
        capture_taps: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;

        // Initial layer-0 input_layernorm (pre-centered +1.0)
        self.push_k(
            GlKernelId::RmsNorm,
            [max_b, 1, 1],
            [256, 1, 1],
            &PGlRmsNorm {
                out_f32: sb + scratch::NORM_OUT,
                x_f32: sb + scratch::RES,
                w_f32: wb + hdr.layers[0].in_norm,
                batch_ptr,
                hidden_size: HIDDEN_SIZE as u32,
                eps: RMS_NORM_EPS,
                split_k_cnt: 1,
                split_k_stride: 0,
            },
            true,
        )?;
        if kind != BodyKind::Decode1 {
            // Quantize layer-0 input once; layers 1..51 fuse QuantNvfp4 inside previous PostNormAddPreNorm!
            self.push_k(
                GlKernelId::QuantNvfp4,
                [max_b, 1, 1],
                [256, 1, 1],
                &PGlQuantNvfp4 {
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    x_f32: sb + scratch::NORM_OUT,
                    batch_ptr,
                    k_in: HIDDEN_SIZE as u32,
                    x_stride: HIDDEN_SIZE as u32,
                    src_idx_ptr: 0,
                },
                true,
            )?;
        }

        for li in 0..NUM_LAYERS {
            let l = &hdr.layers[li];
            let is_swa = u32::from(l.layer_kind == LAYER_KIND_SWA);
            let (kv_va, slot_kv_stride) = if l.layer_kind == LAYER_KIND_SWA {
                (self.swa_layer_va(0, l.kv_layer_idx), SWA_SLOT_KV_BYTES)
            } else {
                debug_assert_eq!(l.layer_kind, LAYER_KIND_GLOBAL);
                (self.global_layer_va(0, l.kv_layer_idx), self.global_slot_bytes)
            };

            // 1. Attention QKVG projection [8704, 6656]
            match kind {
                BodyKind::Decode1 => {
                    self.push_k(
                        GlKernelId::Nvfp4Matvec,
                        [sm_aligned_matvec_grid(QKVG_DIM as u32), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Matvec {
                            out_f32: sb + scratch::QKVG_OUT,
                            x_f32: sb + scratch::NORM_OUT,
                            w_data: wb + l.w_qkvg_data,
                            w_scales: wb + l.w_qkvg_scale,
                            batch_ptr,
                            n_out: QKVG_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_qkvg_s2,
                            out_stride: QKVG_DIM as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::Verify16
                | BodyKind::Verify16Tree
                | BodyKind::Verify32
                | BodyKind::MbVerify16B32
                | BodyKind::MultiBatch => {
                    // 4-CTA/SM OMMA.SF.16864 QAT W4A4 (`Nvfp4GemmN32`) with PDL early-start + K-rotation!
                    self.push_k(
                        GlKernelId::Nvfp4GemmN32,
                        [(QKVG_DIM as u32).div_ceil(32), 1, 1],
                        [128, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::QKVG_OUT,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_qkvg_data,
                            w_scales: wb + l.w_qkvg_scale,
                            batch_ptr,
                            n_out: QKVG_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_qkvg_s2,
                            out_stride: QKVG_DIM as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::MbVerify16 => {
                    // Single-pass BM=64 x BN=32 x BK=128 (`Nvfp4GemmM64N32`): 272 CTAs (1.60 waves, 0 idle SMs, 1x weight read!)
                    self.push_k(
                        GlKernelId::Nvfp4GemmM64N32,
                        [(QKVG_DIM as u32).div_ceil(32), 1, 1],
                        [128, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::QKVG_OUT,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_qkvg_data,
                            w_scales: wb + l.w_qkvg_scale,
                            batch_ptr,
                            n_out: QKVG_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_qkvg_s2,
                            out_stride: QKVG_DIM as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::Prefill => {
                    self.push_k(
                        GlKernelId::Nvfp4GemmPf,
                        [(QKVG_DIM as u32).div_ceil(128), max_b.div_ceil(128), 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::QKVG_OUT,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_qkvg_data,
                            w_scales: wb + l.w_qkvg_scale,
                            batch_ptr,
                            n_out: QKVG_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_qkvg_s2,
                            out_stride: QKVG_DIM as u32,
                        },
                        true,
                    )?;
                }
            }

            // 2. QK RMSNorm + optional RoPE (SWA only) + BF16 KV store + GQA + sigmoid(Gate)
            match kind {
                BodyKind::Decode1 => {
                    let splits = GQA_SPLITS_DECODE;
                    self.push_k(
                        GlKernelId::QkNormRopeCache,
                        [34, max_b, 1],
                        [128, 1, 1],
                        &PGlQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            pos_ptr,
                            batch_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                            slot_kv_stride,
                            tree_depth_ptr: 0,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::GqaDecodeSplitk,
                        [Q_HEADS as u32, splits, max_b],
                        [128, 1, 1],
                        &PGlGqaDecodeSplitk {
                            partial_out: sb + scratch::SPLITK_PARTIAL,
                            q_rot: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            pos_ptr,
                            batch_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                            slot_kv_stride,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            num_splits: splits,
                            attn_scale: QK_ATTN_SCALE,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::GqaReduceGate,
                        [Q_HEADS as u32, max_b, 1],
                        [128, 1, 1],
                        &PGlGqaReduceGate {
                            attn_out: sb + scratch::ATTN_OUT,
                            partial_in: sb + scratch::SPLITK_PARTIAL,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            batch_ptr,
                            out_data: 0,
                            out_scales: 0,
                            out_s2: 0,
                            num_splits: splits,
                            _pad: 0,
                        },
                        true,
                    )?;
                }
                BodyKind::Verify16 | BodyKind::Verify16Tree | BodyKind::Verify32 | BodyKind::Prefill => {
                    // Native sm_120a TC GQA-16 FlashAttention + fused sigmoid(Gate) + inline NVFP4 quant:
                    // - Verify16/Verify16Tree/Verify32: Q_TILE=8 Shared-KV FlashDecoding Split-K across ALL 52 layers!
                    //   In Verify16Tree/Verify32 tree mode, KV writes go to dedicated tree_kv_va (zero SWA/Global corruption)
                    //   and attention masks tree self-attention via SCALAR_TREE_ANC_MASK.
                    let tree_mode = matches!(kind, BodyKind::Verify16Tree | BodyKind::Verify32);
                    let tree_kv_va = if tree_mode {
                        if l.layer_kind == LAYER_KIND_SWA {
                            self.swa_tree_kv_va + (l.kv_layer_idx as u64) * ((32 * KV_ROW_BYTES) as u64)
                        } else {
                            self.glb_tree_kv_va + (l.kv_layer_idx as u64) * ((32 * GLOBAL_KV_ROW_BYTES) as u64)
                        }
                    } else {
                        0
                    };
                    self.push_k(
                        GlKernelId::QkNormRopeCache,
                        [34, max_b, 1],
                        [128, 1, 1],
                        &PGlQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: if tree_mode { tree_kv_va } else { kv_va },
                            qkvg_in: sb + scratch::QKVG_OUT,
                            pos_ptr,
                            batch_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                            slot_kv_stride: if tree_mode { 0 } else { slot_kv_stride },
                            tree_depth_ptr: if tree_mode { sb + scratch::SCALAR_TREE_DEPTH } else { 0 },
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    if matches!(kind, BodyKind::Verify16 | BodyKind::Verify16Tree | BodyKind::Verify32) {
                        // Q_TILE=8 Shared-KV FlashDecoding Split-K for ALL 52 layers:
                        // Verify16: SWA 16 splits (64 CTAs), Global 32 splits (128 CTAs).
                        // Verify32: 16 splits for BOTH SWA & Global (128 CTAs, 8.125 MiB < 16 MiB SPLITK_PARTIAL).
                        let ver_splits: u32 = if tree_mode || is_swa != 0 { 16 } else { 32 };
                        self.push_k(
                            GlKernelId::GqaVerSplitk,
                            [KV_HEADS as u32, max_b.div_ceil(8), ver_splits],
                            [256, 1, 1],
                            &PGlGqaVerSplitk {
                                partial_out: sb + scratch::SPLITK_PARTIAL,
                                q_rot: sb + scratch::Q_ROT,
                                kv_cache_layer: kv_va,
                                pos_ptr,
                                batch_ptr,
                                active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                                slot_kv_stride,
                                tree_kv_layer: tree_kv_va,
                                tree_anc_ptr: if tree_mode { sb + scratch::SCALAR_TREE_ANC_MASK } else { 0 },
                                num_splits: ver_splits,
                                is_swa,
                                swa_window: SWA_WINDOW as u32,
                                attn_scale: QK_ATTN_SCALE,
                            },
                            true,
                        )?;
                        self.push_k(
                            GlKernelId::GqaReduceGate,
                            [Q_HEADS as u32, max_b, 1],
                            [128, 1, 1],
                            &PGlGqaReduceGate {
                                attn_out: sb + scratch::ATTN_OUT,
                                partial_in: sb + scratch::SPLITK_PARTIAL,
                                qkvg_in: sb + scratch::QKVG_OUT,
                                batch_ptr,
                                out_data: sb + scratch::ACT_NVFP4_DATA,
                                out_scales: sb + scratch::ACT_NVFP4_SC,
                                out_s2: sb + scratch::ACT_NVFP4_S2,
                                num_splits: ver_splits,
                                _pad: 0,
                            },
                            true,
                        )?;
                    } else {
                        self.push_k(
                            GlKernelId::GqaPrefill,
                            [KV_HEADS as u32, max_b.div_ceil(4), 1],
                            [128, 1, 1],
                            &PGlGqaPrefill {
                                attn_out: sb + scratch::ATTN_OUT,
                                q_rot: sb + scratch::Q_ROT,
                                kv_cache_layer: kv_va,
                                qkvg_in: sb + scratch::QKVG_OUT,
                                pos_ptr,
                                batch_ptr,
                                active_slot_ptr: sb + scratch::SCALAR_ACTIVE_SLOT,
                                slot_kv_stride,
                                out_data: sb + scratch::ACT_NVFP4_DATA,
                                out_scales: sb + scratch::ACT_NVFP4_SC,
                                out_s2: sb + scratch::ACT_NVFP4_S2,
                                is_swa,
                                swa_window: SWA_WINDOW as u32,
                                attn_scale: QK_ATTN_SCALE,
                                _pad: 0,
                            },
                            true,
                        )?;
                    }
                }
                BodyKind::MbVerify16 | BodyKind::MbVerify16B32 => {
                    self.push_k(
                        GlKernelId::MbQkNormRopeCache,
                        [34, max_b, 1],
                        [128, 1, 1],
                        &PGlMbQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            slot_ids_ptr: sb + scratch::SCALAR_MB_VER_SLOTS,
                            slot_pos_ptr: sb + scratch::SCALAR_MB_VER_POS,
                            batch_ptr,
                            slot_kv_stride,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    // Fused multi-lane Q_TILE=8 Shared-KV FlashDecoding Split-K (replaces 4x sequential lane loops):
                    // collapses 416 -> 104 attention launches/step (-312 WFI barriers) while fitting inside
                    // the existing 16 MiB SPLITK_PARTIAL (L=2: 30 Global splits = 15.23 MiB; L=3..4: 15 splits = 15.23 MiB).
                    let ver_splits: u32 = if kind == BodyKind::MbVerify16B32 {
                        if is_swa != 0 { 16 } else { 30 }
                    } else {
                        if is_swa != 0 { 12 } else { 15 }
                    };
                    self.push_k(
                        GlKernelId::GqaVerSplitk,
                        [KV_HEADS as u32, max_b.div_ceil(8), ver_splits],
                        [256, 1, 1],
                        &PGlGqaVerSplitk {
                            partial_out: sb + scratch::SPLITK_PARTIAL,
                            q_rot: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            pos_ptr: sb + scratch::SCALAR_MB_DF_POS,
                            batch_ptr,
                            active_slot_ptr: sb + scratch::SCALAR_MB_DF_SLOT,
                            slot_kv_stride,
                            tree_kv_layer: 0,
                            tree_anc_ptr: 0,
                            num_splits: ver_splits,
                            is_swa: is_swa | 2,
                            swa_window: SWA_WINDOW as u32,
                            attn_scale: QK_ATTN_SCALE,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::GqaReduceGate,
                        [Q_HEADS as u32, max_b, 1],
                        [128, 1, 1],
                        &PGlGqaReduceGate {
                            attn_out: sb + scratch::ATTN_OUT,
                            partial_in: sb + scratch::SPLITK_PARTIAL,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            batch_ptr,
                            out_data: sb + scratch::ACT_NVFP4_DATA,
                            out_scales: sb + scratch::ACT_NVFP4_SC,
                            out_s2: sb + scratch::ACT_NVFP4_S2,
                            num_splits: ver_splits,
                            _pad: 0,
                        },
                        true,
                    )?;
                }
                BodyKind::MultiBatch => {
                    self.push_k(
                        GlKernelId::MbQkNormRopeCache,
                        [34, max_b, 1],
                        [128, 1, 1],
                        &PGlMbQkNormRopeCache {
                            q_rot_out: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            slot_ids_ptr: sb + scratch::SCALAR_SLOT_IDS,
                            slot_pos_ptr: sb + scratch::SCALAR_SLOT_POS,
                            batch_ptr,
                            slot_kv_stride,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            rope_inv_step: ROPE_INV_STEP_500K,
                            eps: RMS_NORM_EPS,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::MbGqaDecode,
                        [Q_HEADS as u32, max_b, 1],
                        [128, 1, 1],
                        &PGlMbGqaDecode {
                            attn_out: sb + scratch::ATTN_OUT,
                            q_rot: sb + scratch::Q_ROT,
                            kv_cache_layer: kv_va,
                            qkvg_in: sb + scratch::QKVG_OUT,
                            slot_ids_ptr: sb + scratch::SCALAR_SLOT_IDS,
                            slot_pos_ptr: sb + scratch::SCALAR_SLOT_POS,
                            batch_ptr,
                            slot_kv_stride,
                            is_swa,
                            swa_window: SWA_WINDOW as u32,
                            attn_scale: QK_ATTN_SCALE,
                            _pad: 0,
                        },
                        true,
                    )?;
                }
            }

            // 3. o_proj [6656, 4096]
            match kind {
                BodyKind::Decode1 => {
                    self.push_k(
                        GlKernelId::Nvfp4Matvec,
                        [sm_aligned_matvec_grid(HIDDEN_SIZE as u32), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Matvec {
                            out_f32: sb + scratch::DELTA,
                            x_f32: sb + scratch::ATTN_OUT,
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::Verify16 | BodyKind::Verify16Tree => {
                    // 5-CTA/SM Swap-AB Nvfp4GemmN16 (19us, 0 global Split-K writes, 1x postn read!)
                    self.push_k(
                        GlKernelId::Nvfp4GemmN16,
                        [(HIDDEN_SIZE as u32).div_ceil(16), 1, 1],
                        [128, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::Verify32 | BodyKind::MbVerify16B32 => {
                    // 3-CTA/SM Nvfp4GemmN64 Split-K=2 with PDL early-start (20us, half postn reads vs sk=4!)
                    self.push_k(
                        GlKernelId::Nvfp4GemmN64,
                        [(HIDDEN_SIZE as u32).div_ceil(64), 2, 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::MbVerify16 => {
                    // Single-pass BM=64 x BN=64 x BK=256 + Split-K=4 -> 416 CTAs (2.45 waves, 6.5 MiB L2 partials!)
                    self.push_k(
                        GlKernelId::Nvfp4GemmM64N64,
                        [(HIDDEN_SIZE as u32).div_ceil(64), 4, 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::MultiBatch => {
                    self.push_k(
                        GlKernelId::QuantNvfp4,
                        [max_b, 1, 1],
                        [256, 1, 1],
                        &PGlQuantNvfp4 {
                            out_data: sb + scratch::ACT_NVFP4_DATA,
                            out_scales: sb + scratch::ACT_NVFP4_SC,
                            out_s2: sb + scratch::ACT_NVFP4_S2,
                            x_f32: sb + scratch::ATTN_OUT,
                            batch_ptr,
                            k_in: Q_DIM as u32,
                            x_stride: Q_DIM as u32,
                            src_idx_ptr: 0,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::Nvfp4GemmN16,
                        [(HIDDEN_SIZE as u32).div_ceil(16), 1, 1],
                        [128, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::Prefill => {
                    // ACT_NVFP4_* fused directly inside GqaPrefill epilogue!
                    self.push_k(
                        GlKernelId::Nvfp4GemmPf,
                        [(HIDDEN_SIZE as u32).div_ceil(128), max_b.div_ceil(128), 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_o_data,
                            w_scales: wb + l.w_o_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: Q_DIM as u32,
                            w_s2: l.w_o_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
            }

            // 4. Fused post_attention_layernorm (eps=1e-8) + residual add + pre_feedforward_layernorm (eps=1e-5)
            //    (+ fused dynamic NVFP4 quantization for Verify16/Verify32/MultiBatch/Prefill — saves 52 launches/step!)
            let fuse_ffn_quant = kind != BodyKind::Decode1;
            let o_sk_cnt = match kind {
                BodyKind::Verify32 | BodyKind::MbVerify16B32 => 2u32,
                BodyKind::MbVerify16 => 4u32,
                _ => 1u32,
            };
            let o_sk_stride = match kind {
                BodyKind::Verify32 | BodyKind::MbVerify16B32 => (32 * HIDDEN_SIZE) as u32,
                BodyKind::MbVerify16 => (64 * HIDDEN_SIZE) as u32,
                _ => 0u32,
            };
            self.push_k(
                GlKernelId::PostNormAddPreNorm,
                [max_b, 1, 1],
                [1024, 1, 1],
                &PGlPostNormAddPreNorm {
                    res_inout: sb + scratch::RES,
                    h_out: sb + scratch::NORM_OUT,
                    delta_in: sb + scratch::DELTA,
                    w_post: wb + l.post_attn_norm,
                    w_pre: wb + l.pre_ffn_norm,
                    batch_ptr,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    hidden_size: HIDDEN_SIZE as u32,
                    eps_post: POST_NORM_EPS,
                    eps_pre: RMS_NORM_EPS,
                    write_h_out: if fuse_ffn_quant { 2 } else { 1 },
                    split_k_cnt: o_sk_cnt,
                    split_k_stride: o_sk_stride,
                    _pad: 0,
                },
                true,
            )?;

            // 5. MLP gate_up [39936, 6656] + SwiGLU + down [6656, 19968]
            match kind {
                BodyKind::Decode1 => {
                    self.push_k(
                        GlKernelId::Nvfp4Matvec,
                        [sm_aligned_matvec_grid(GATE_UP_DIM as u32), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Matvec {
                            out_f32: sb + scratch::GATE_UP_OUT,
                            x_f32: sb + scratch::NORM_OUT,
                            w_data: wb + l.w_gu_data,
                            w_scales: wb + l.w_gu_scale,
                            batch_ptr,
                            n_out: GATE_UP_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_gu_s2,
                            out_stride: GATE_UP_DIM as u32,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::SwigluQuantNvfp4,
                        [1, 1, 1],
                        [256, 1, 1],
                        &PGlSwigluQuantNvfp4 {
                            out_f32: sb + scratch::FFN_ACT,
                            out_data: sb + scratch::ACT_NVFP4_DATA,
                            out_scales: sb + scratch::ACT_NVFP4_SC,
                            out_s2: sb + scratch::ACT_NVFP4_S2,
                            gate_up_f32: sb + scratch::GATE_UP_OUT,
                            batch_ptr,
                            inter_size: INTERMEDIATE_SIZE as u32,
                            write_nvfp4: 0,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::Nvfp4Matvec,
                        [sm_aligned_matvec_grid(HIDDEN_SIZE as u32), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Matvec {
                            out_f32: sb + scratch::DELTA,
                            x_f32: sb + scratch::FFN_ACT,
                            w_data: wb + l.w_down_data,
                            w_scales: wb + l.w_down_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: INTERMEDIATE_SIZE as u32,
                            w_s2: l.w_down_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::Verify16 | BodyKind::Verify16Tree | BodyKind::Verify32 => {
                    // w_gu: 3-CTA/SM Nvfp4GemmN64 (101us); w_down: Swap-AB Nvfp4GemmN16 (57us, sk=1) for B<=16,
                    // Nvfp4GemmN64 Split-K=3 (58us) for Verify32!
                    let swiglu_gy = if kind == BodyKind::Verify32 { 11u32 } else { 13u32 };
                    self.push_k(
                        GlKernelId::Nvfp4GemmN64,
                        [(GATE_UP_DIM as u32).div_ceil(64), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::GATE_UP_OUT,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_gu_data,
                            w_scales: wb + l.w_gu_scale,
                            batch_ptr,
                            n_out: GATE_UP_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_gu_s2,
                            out_stride: GATE_UP_DIM as u32,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::SwigluQuantNvfp4,
                        [max_b, swiglu_gy, 1],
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
                    if kind == BodyKind::Verify32 {
                        self.push_k(
                            GlKernelId::Nvfp4GemmN64,
                            [(HIDDEN_SIZE as u32).div_ceil(64), 3, 1],
                            [256, 1, 1],
                            &PGlNvfp4Gemm {
                                out_f32: sb + scratch::DELTA,
                                x_data: sb + scratch::ACT_NVFP4_DATA,
                                x_scales: sb + scratch::ACT_NVFP4_SC,
                                x_s2: sb + scratch::ACT_NVFP4_S2,
                                w_data: wb + l.w_down_data,
                                w_scales: wb + l.w_down_scale,
                                batch_ptr,
                                n_out: HIDDEN_SIZE as u32,
                                k_in: INTERMEDIATE_SIZE as u32,
                                w_s2: l.w_down_s2,
                                out_stride: HIDDEN_SIZE as u32,
                            },
                            true,
                        )?;
                    } else {
                        self.push_k(
                            GlKernelId::Nvfp4GemmN16,
                            [(HIDDEN_SIZE as u32).div_ceil(16), 1, 1],
                            [128, 1, 1],
                            &PGlNvfp4Gemm {
                                out_f32: sb + scratch::DELTA,
                                x_data: sb + scratch::ACT_NVFP4_DATA,
                                x_scales: sb + scratch::ACT_NVFP4_SC,
                                x_s2: sb + scratch::ACT_NVFP4_S2,
                                w_data: wb + l.w_down_data,
                                w_scales: wb + l.w_down_scale,
                                batch_ptr,
                                n_out: HIDDEN_SIZE as u32,
                                k_in: INTERMEDIATE_SIZE as u32,
                                w_s2: l.w_down_s2,
                                out_stride: HIDDEN_SIZE as u32,
                            },
                            true,
                        )?;
                    }
                }
                BodyKind::MultiBatch => {
                    // Exact QAT W4A4 NVFP4 Tensor Cores (OMMA.SF.16864.UE4M3) for all 52 MLPs!
                    // ACT_NVFP4_* already produced by fused PostNormAddPreNorm (write_h_out=2)!
                    // w_gu: BN=64 (624 CTAs, 2x less sm_a traffic); w_down: BN=16 (416 CTAs, intra-CTA 2-warp Split-K)
                    self.push_k(
                        GlKernelId::Nvfp4GemmN64,
                        [(GATE_UP_DIM as u32).div_ceil(64), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::GATE_UP_OUT,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_gu_data,
                            w_scales: wb + l.w_gu_scale,
                            batch_ptr,
                            n_out: GATE_UP_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_gu_s2,
                            out_stride: GATE_UP_DIM as u32,
                        },
                        true,
                    )?;
                    self.push_k(
                        GlKernelId::SwigluQuantNvfp4,
                        [max_b, 13, 1],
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
                    self.push_k(
                        GlKernelId::Nvfp4GemmN16,
                        [(HIDDEN_SIZE as u32).div_ceil(16), 1, 1],
                        [128, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_down_data,
                            w_scales: wb + l.w_down_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: INTERMEDIATE_SIZE as u32,
                            w_s2: l.w_down_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::MbVerify16B32 | BodyKind::MbVerify16 => {
                    let gemm_id = if kind == BodyKind::MbVerify16 {
                        GlKernelId::Nvfp4GemmM64N64
                    } else {
                        GlKernelId::Nvfp4GemmN64
                    };
                    self.push_k(
                        gemm_id,
                        [(GATE_UP_DIM as u32).div_ceil(64), 1, 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::GATE_UP_OUT,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_gu_data,
                            w_scales: wb + l.w_gu_scale,
                            batch_ptr,
                            n_out: GATE_UP_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_gu_s2,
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
                    let dn_sk = if kind == BodyKind::MbVerify16 { 5u32 } else { 3u32 };
                    self.push_k(
                        gemm_id,
                        [(HIDDEN_SIZE as u32).div_ceil(64), dn_sk, 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_down_data,
                            w_scales: wb + l.w_down_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: INTERMEDIATE_SIZE as u32,
                            w_s2: l.w_down_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
                BodyKind::Prefill => {
                    self.push_k(
                        GlKernelId::Nvfp4GemmPf,
                        [(GATE_UP_DIM as u32).div_ceil(128), max_b.div_ceil(128), 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::GATE_UP_OUT,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_gu_data,
                            w_scales: wb + l.w_gu_scale,
                            batch_ptr,
                            n_out: GATE_UP_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                            w_s2: l.w_gu_s2,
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
                    self.push_k(
                        GlKernelId::Nvfp4GemmPf,
                        [(HIDDEN_SIZE as u32).div_ceil(128), max_b.div_ceil(128), 1],
                        [256, 1, 1],
                        &PGlNvfp4Gemm {
                            out_f32: sb + scratch::DELTA,
                            x_data: sb + scratch::ACT_NVFP4_DATA,
                            x_scales: sb + scratch::ACT_NVFP4_SC,
                            x_s2: sb + scratch::ACT_NVFP4_S2,
                            w_data: wb + l.w_down_data,
                            w_scales: wb + l.w_down_scale,
                            batch_ptr,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: INTERMEDIATE_SIZE as u32,
                            w_s2: l.w_down_s2,
                            out_stride: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                }
            }

            // 6. Fused post_feedforward_layernorm (eps=1e-8) + residual add + next input_layernorm (or final norm!)
            //    (+ fused NVFP4 quant for next layer's w_qkvg!)
            let next_norm_va = if li + 1 < NUM_LAYERS {
                wb + hdr.layers[li + 1].in_norm
            } else {
                wb + hdr.final_norm_off
            };
            let fuse_next_qkv_quant = kind != BodyKind::Decode1 && (li + 1 < NUM_LAYERS);
            let dn_sk_cnt = match kind {
                BodyKind::Verify32 | BodyKind::MbVerify16B32 => 3u32,
                BodyKind::MbVerify16 => 5u32,
                _ => 1u32,
            };
            let dn_sk_stride = match kind {
                BodyKind::Verify32 | BodyKind::MbVerify16B32 => (32 * HIDDEN_SIZE) as u32,
                BodyKind::MbVerify16 => (64 * HIDDEN_SIZE) as u32,
                _ => 0u32,
            };
            self.push_k(
                GlKernelId::PostNormAddPreNorm,
                [max_b, 1, 1],
                [1024, 1, 1],
                &PGlPostNormAddPreNorm {
                    res_inout: sb + scratch::RES,
                    h_out: sb + scratch::NORM_OUT,
                    delta_in: sb + scratch::DELTA,
                    w_post: wb + l.post_ffn_norm,
                    w_pre: next_norm_va,
                    batch_ptr,
                    out_data: sb + scratch::ACT_NVFP4_DATA,
                    out_scales: sb + scratch::ACT_NVFP4_SC,
                    out_s2: sb + scratch::ACT_NVFP4_S2,
                    hidden_size: HIDDEN_SIZE as u32,
                    eps_post: POST_NORM_EPS,
                    eps_pre: RMS_NORM_EPS,
                    write_h_out: if fuse_next_qkv_quant { 2 } else { 1 },
                    split_k_cnt: dn_sk_cnt,
                    split_k_stride: dn_sk_stride,
                    _pad: 0,
                },
                true,
            )?;

            // 7. Capture DFlash-2 tap right after completed target layer `li in [1, 13, 25, 37, 49]`
            //    In Verify32 tree mode, stage all 32 node taps at DF_TAPS[32..63] so TreeKvCompact
            //    can copy the accepted path (acc <= 16) into DF_TAPS[0..15] with zero aliasing!
            if capture_taps && self.df_enabled {
                let taps_dst = if matches!(kind, BodyKind::Verify16Tree | BodyKind::Verify32) {
                    sb + scratch::DF_TAPS + (32 * 5 * HIDDEN_SIZE * 4) as u64
                } else {
                    sb + scratch::DF_TAPS
                };
                for (slot_idx, &tl) in hdr.dflash2.target_layers.iter().enumerate() {
                    if li as u32 == tl {
                        self.push_k(
                            GlKernelId::TapCopy,
                            [max_b, 1, 1],
                            [256, 1, 1],
                            &PGlTapCopy {
                                taps_out: taps_dst,
                                res_in: sb + scratch::RES,
                                batch_ptr,
                                slot_idx: slot_idx as u32,
                                hidden_size: HIDDEN_SIZE as u32,
                            },
                            true,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn record_lm_head_sample(
        &mut self,
        hdr: &GlimmerHeader,
        batch_ptr: u64,
        max_sample_cnt: u32,
        is_mb: bool,
    ) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        if self.lm_head_q2_va != 0 {
            let mode = if is_mb { 1u32 } else { 0u32 };
            let is_tail = if is_mb { 0u32 } else { 1u32 };
            let sample_cnt_ptr = if is_mb { batch_ptr } else { sb + scratch::SCALAR_SAMPLE_CNT };
            let inv_temp_ptr = if is_mb {
                sb + scratch::SCALAR_SLOT_INV_TEMP
            } else {
                sb + scratch::SCALAR_INV_TEMP
            };
            let seed_ptr = if is_mb {
                sb + scratch::SCALAR_SLOT_SEED
            } else {
                sb + scratch::SCALAR_SEED
            };
            self.push_k(
                GlKernelId::Q2QuantX,
                [max_sample_cnt, 1, 1],
                [256, 1, 1],
                &PGlQ2QuantX {
                    q2_xi: sb + scratch::Q2_X_I8,
                    q2_xd: sb + scratch::Q2_X_D,
                    q2_xs: sb + scratch::Q2_X_SUM,
                    q2_bad: sb + scratch::Q2_X_BAD,
                    x_f32: sb + scratch::NORM_OUT,
                    batch_ptr,
                    sample_cnt_ptr,
                    fixed_cnt: 0,
                    is_tail,
                    hidden_size: HIDDEN_SIZE as u32,
                    _pad: 0,
                },
                true,
            )?;
            let samp_cfg_ptr = sb
                + if is_mb {
                    scratch::SCALAR_SLOT_SAMP_CFG
                } else {
                    scratch::SCALAR_SAMP_CFG
                };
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
                    sample_cnt_ptr,
                    inv_temp_ptr,
                    seed_ptr,
                    out_mult: OUTPUT_MULTIPLIER,
                    softcap: LOGIT_SOFTCAP,
                    fixed_cnt: 0,
                    mode,
                    num_tiles: GL_Q2_TILES as u32,
                    grid_x: LM_HEAD_GRID,
                    samp_cfg_ptr,
                },
                true,
            )?;
            return self.push_k(
                GlKernelId::LmHeadRescoreNvfp4,
                [max_sample_cnt, 1, 1],
                [512, 1, 1],
                &PGlLmHeadRescoreNvfp4 {
                    out_a: sb + scratch::SCALAR_OUT_TOK,
                    out_b: 0,
                    cand_vals: sb + scratch::Q2_CAND_VAL,
                    cand_ids: sb + scratch::Q2_CAND_ID,
                    x_f32: sb + scratch::NORM_OUT,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    q2_bad: sb + scratch::Q2_X_BAD,
                    batch_ptr,
                    sample_cnt_ptr,
                    inv_temp_ptr,
                    seed_ptr,
                    w_s2: hdr.lm_head_s2,
                    out_mult: OUTPUT_MULTIPLIER,
                    softcap: LOGIT_SOFTCAP,
                    flags_grid: pack_gl_rescore_flags(0, is_tail, mode, LM_HEAD_GRID),
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    samp_cfg_ptr,
                },
                true,
            );
        }
        if is_mb {
            self.push_k(
                GlKernelId::MbLmHeadSample1Nvfp4,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PGlMbLmHeadSample1 {
                    out_vals: sb + scratch::SAMPLE_VALS,
                    out_ids: sb + scratch::SAMPLE_IDS,
                    x_f32: sb + scratch::NORM_OUT,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    batch_ptr,
                    inv_temp_arr: sb + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_arr: sb + scratch::SCALAR_SLOT_SEED,
                    w_s2: hdr.lm_head_s2,
                    out_mult: OUTPUT_MULTIPLIER,
                    softcap: LOGIT_SOFTCAP,
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    grid_x: LM_HEAD_GRID,
                    samp_cfg_ptr: sb + scratch::SCALAR_SLOT_SAMP_CFG,
                },
                true,
            )?;
        } else {
            self.push_k(
                GlKernelId::LmHeadSample1Nvfp4,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PGlLmHeadSample1 {
                    out_vals: sb + scratch::SAMPLE_VALS,
                    out_ids: sb + scratch::SAMPLE_IDS,
                    x_f32: sb + scratch::NORM_OUT,
                    w_data: wb + hdr.lm_head_data_off,
                    w_scales: wb + hdr.lm_head_scale_off,
                    batch_ptr,
                    sample_cnt_ptr: sb + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: sb + scratch::SCALAR_INV_TEMP,
                    seed_ptr: sb + scratch::SCALAR_SEED,
                    w_s2: hdr.lm_head_s2,
                    out_mult: OUTPUT_MULTIPLIER,
                    softcap: LOGIT_SOFTCAP,
                    vocab_size: VOCAB_SIZE as u32,
                    hidden_size: HIDDEN_SIZE as u32,
                    grid_x: LM_HEAD_GRID,
                    samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
                },
                true,
            )?;
        }
        self.push_k(
            GlKernelId::LmHeadSample2,
            [max_sample_cnt, 1, 1],
            [256, 1, 1],
            &PGlLmHeadSample2 {
                out_tok: sb + scratch::SCALAR_OUT_TOK,
                in_vals: sb + scratch::SAMPLE_VALS,
                in_ids: sb + scratch::SAMPLE_IDS,
                sample_cnt_ptr: if is_mb { batch_ptr } else { sb + scratch::SCALAR_SAMPLE_CNT },
                inv_temp_ptr: sb
                    + if is_mb {
                        scratch::SCALAR_SLOT_INV_TEMP
                    } else {
                        scratch::SCALAR_INV_TEMP
                    },
                seed_ptr: sb
                    + if is_mb {
                        scratch::SCALAR_SLOT_SEED
                    } else {
                        scratch::SCALAR_SEED
                    },
                samp_cfg_ptr: sb
                    + if is_mb {
                        scratch::SCALAR_SLOT_SAMP_CFG
                    } else {
                        scratch::SCALAR_SAMP_CFG
                    },
                grid_x: LM_HEAD_GRID,
                is_mb: u32::from(is_mb),
            },
            true,
        )
    }

    /// Basalt Q2 32-node LM-head sampling + exact NVFP4 rescore for B=32 Bilinear Lattice Draft Tree.
    /// Reads the 400.8 MiB Q2 proxy ONCE for all 32 tree nodes, using per-node ZE seeds (`SCALAR_TREE_SEED`)
    /// and writes exact target tokens to `SCALAR_TREE_OUT_TOK[0..31]`.
    pub(super) fn record_lm_head_sample_tree32(&mut self, hdr: &GlimmerHeader) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let b32_ptr = sb + scratch::SCALAR_DF_BATCH_32;
        self.push_k(
            GlKernelId::Q2QuantX,
            [32, 1, 1],
            [256, 1, 1],
            &PGlQ2QuantX {
                q2_xi: sb + scratch::Q2_X32_I8,
                q2_xd: sb + scratch::Q2_X32_D,
                q2_xs: sb + scratch::Q2_X32_SUM,
                q2_bad: sb + scratch::Q2_X32_BAD,
                x_f32: sb + scratch::NORM_OUT,
                batch_ptr: b32_ptr,
                sample_cnt_ptr: b32_ptr,
                fixed_cnt: 32,
                is_tail: 0,
                hidden_size: HIDDEN_SIZE as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadScreen1Q2_32,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PGlLmHeadScreen1Q2 {
                cand_vals: sb + scratch::Q2_CAND32_VAL,
                cand_ids: sb + scratch::Q2_CAND32_ID,
                q2_xi: sb + scratch::Q2_X32_I8,
                q2_xd: sb + scratch::Q2_X32_D,
                q2_xs: sb + scratch::Q2_X32_SUM,
                wq: self.lm_head_q2_va,
                sc: self.lm_head_q2_sc_va,
                sample_cnt_ptr: b32_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_TREE_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_TREE_SEED,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                fixed_cnt: 32,
                mode: 3,
                num_tiles: GL_Q2_TILES as u32,
                grid_x: LM_HEAD_GRID,
                samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadRescoreNvfp4,
            [32, 1, 1],
            [512, 1, 1],
            &PGlLmHeadRescoreNvfp4 {
                out_a: sb + scratch::SCALAR_TREE_OUT_TOK,
                out_b: 0,
                cand_vals: sb + scratch::Q2_CAND32_VAL,
                cand_ids: sb + scratch::Q2_CAND32_ID,
                x_f32: sb + scratch::NORM_OUT,
                w_data: wb + hdr.lm_head_data_off,
                w_scales: wb + hdr.lm_head_scale_off,
                q2_bad: sb + scratch::Q2_X32_BAD,
                batch_ptr: b32_ptr,
                sample_cnt_ptr: b32_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_TREE_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_TREE_SEED,
                w_s2: hdr.lm_head_s2,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                flags_grid: pack_gl_rescore_flags(32, 0, 3, LM_HEAD_GRID),
                vocab_size: VOCAB_SIZE as u32,
                hidden_size: HIDDEN_SIZE as u32,
                samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )
    }

    /// Basalt Q2 16-node LM-head sampling + exact NVFP4 rescore for B=16 Adaptive Tree (`LmHeadScreen1Q2_16`).
    pub(super) fn record_lm_head_sample_tree16(&mut self, hdr: &GlimmerHeader) -> Result<(), ExecError> {
        let wb = self.weights_va;
        let sb = self.scratch_va;
        let b16_ptr = sb + scratch::SCALAR_DF_BATCH_16;
        self.push_k(
            GlKernelId::Q2QuantX,
            [16, 1, 1],
            [256, 1, 1],
            &PGlQ2QuantX {
                q2_xi: sb + scratch::Q2_X_I8,
                q2_xd: sb + scratch::Q2_X_D,
                q2_xs: sb + scratch::Q2_X_SUM,
                q2_bad: sb + scratch::Q2_X_BAD,
                x_f32: sb + scratch::NORM_OUT,
                batch_ptr: b16_ptr,
                sample_cnt_ptr: b16_ptr,
                fixed_cnt: 16,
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
                sample_cnt_ptr: b16_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_TREE_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_TREE_SEED,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                fixed_cnt: 16,
                mode: 3,
                num_tiles: GL_Q2_TILES as u32,
                grid_x: LM_HEAD_GRID,
                samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::LmHeadRescoreNvfp4,
            [16, 1, 1],
            [512, 1, 1],
            &PGlLmHeadRescoreNvfp4 {
                out_a: sb + scratch::SCALAR_TREE_OUT_TOK,
                out_b: 0,
                cand_vals: sb + scratch::Q2_CAND_VAL,
                cand_ids: sb + scratch::Q2_CAND_ID,
                x_f32: sb + scratch::NORM_OUT,
                w_data: wb + hdr.lm_head_data_off,
                w_scales: wb + hdr.lm_head_scale_off,
                q2_bad: sb + scratch::Q2_X_BAD,
                batch_ptr: b16_ptr,
                sample_cnt_ptr: b16_ptr,
                inv_temp_ptr: sb + scratch::SCALAR_TREE_INV_TEMP,
                seed_ptr: sb + scratch::SCALAR_TREE_SEED,
                w_s2: hdr.lm_head_s2,
                out_mult: OUTPUT_MULTIPLIER,
                softcap: LOGIT_SOFTCAP,
                flags_grid: pack_gl_rescore_flags(16, 0, 3, LM_HEAD_GRID),
                vocab_size: VOCAB_SIZE as u32,
                hidden_size: HIDDEN_SIZE as u32,
                samp_cfg_ptr: sb + scratch::SCALAR_SAMP_CFG,
            },
            true,
        )
    }
}
