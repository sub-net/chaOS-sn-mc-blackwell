//! Ring-0 Muse-Glimmer 50-layer ViT upload, graph recording, and execution for [`GlimmerEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::pci::MmioRegion;
use inference::glimmer::{
    GlKernelId, PGlVisBf16Gemm, PGlVisInitMeta, PGlVisLayerNormQuant, PGlVisMha, PGlVisMxfp8Gemm, PGlVisPosLnPrePerm, PGlVisPostOps, PGlVisQuantMxfp8, PGlVisRope2d, PGlVisW4a16Gemm, gl_vis,
};

use super::GlimmerEngine;

impl GlimmerEngine {
    pub fn upload_vis_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        if self.vis_weights_va == 0
            || vram_off.saturating_add(data.len() as u64) > gl_vis::WEIGHTS_TOTAL_BYTES
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt
            .upload_vram_dma(bar0, bar1, self.vis_weights_va + vram_off, data)
    }

    pub fn stage_vis_patches(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u32,
        data: &[u8],
    ) -> Result<(), ExecError> {
        let cap = gl_vis::MAX_PATCHES * gl_vis::PATCH_DIM_PAD * 2;
        if self.vis_weights_va == 0 || (byte_off as usize).saturating_add(data.len()) > cap {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + gl_vis::S_PATCHES_BF16 + (byte_off as u64),
            data,
        )
    }

    pub(super) fn record_vis_encode(&mut self) -> Result<GraphSlice, ExecError> {
        let w = self.vis_weights_va;
        let s = self.scratch_va;
        let np = gl_vis::MAX_PATCHES as u32;
        let nm = gl_vis::MAX_MERGED as u32;
        let sc = s + gl_vis::S_SCALARS;
        let np_ptr = s + gl_vis::S_SCALAR_NPATCHES;
        let nm_ptr = s + gl_vis::S_SCALAR_NMERGED;

        let slice = self.begin_pdl_slice();

        // 0. Build window_index, reverse_index, per-patch window bounds, and 2D RoPE positions
        self.push_k(
            GlKernelId::VisInitMeta,
            [1, 1, 1],
            [256, 1, 1],
            &PGlVisInitMeta {
                win_idx: s + gl_vis::S_WIN_IDX,
                rev_idx: s + gl_vis::S_REV_IDX,
                win_bounds: s + gl_vis::S_WIN_BOUNDS,
                rope_pos: s + gl_vis::S_ROPE_POS,
                scalars: sc,
            },
            true,
        )?;

        // 1. Unpack BF16 patches -> FP32 [N, 1216], run patch_embedding [N, 1536],
        //    add bilinear 2D pos_emb + ln_pre + permute into 32x32 window order -> S_X
        self.push_k(
            GlKernelId::VisPostOps,
            [(gl_vis::PATCH_DIM_PAD as u32).div_ceil(256), np, 1],
            [256, 1, 1],
            &PGlVisPostOps {
                dst: s + gl_vis::S_PATCHES_F32,
                src: s + gl_vis::S_PATCHES_BF16,
                scalars: sc,
                mode: 2,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisBf16Gemm,
            [(gl_vis::HIDDEN as u32).div_ceil(64), np.div_ceil(32), 1],
            [128, 1, 1],
            &PGlVisBf16Gemm {
                out: s + gl_vis::S_X_ALT,
                x: s + gl_vis::S_PATCHES_F32,
                w: w + gl_vis::W_PATCH_W,
                batch_ptr: np_ptr,
                n_out: gl_vis::HIDDEN as u32,
                k_in: gl_vis::PATCH_DIM_PAD as u32,
                flags: 0,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisPosLnPrePerm,
            [np, 1, 1],
            [256, 1, 1],
            &PGlVisPosLnPrePerm {
                out_x: s + gl_vis::S_X,
                patch_out: s + gl_vis::S_X_ALT,
                pos_table: w + gl_vis::W_POS_TABLE,
                ln_w: w + gl_vis::W_LN_PRE_W,
                ln_b: w + gl_vis::W_LN_PRE_B,
                win_idx: s + gl_vis::S_WIN_IDX,
                scalars: sc,
            },
            true,
        )?;

        // 2. 50 Muse-Glimmer ViT layers (37 window_attention + 13 full_attention; MXFP8 + W4A16_NVFP4)
        for li in 0..gl_vis::DEPTH {
            let bb = w + gl_vis::W_BLOCKS_BASE + (li as u64) * gl_vis::BLK_STRIDE;
            let use_window = u32::from(!gl_vis::is_full_attn_layer(li));

            // 2a. norm1 -> fused MXFP8 quant -> S_ACT_FP8/SC
            self.push_k(
                GlKernelId::VisLayerNormQuant,
                [np, 1, 1],
                [256, 1, 1],
                &PGlVisLayerNormQuant {
                    out_a: s + gl_vis::S_ACT_FP8,
                    out_sc: s + gl_vis::S_ACT_SC,
                    x_in: s + gl_vis::S_X,
                    ln_w: bb + gl_vis::BLK_NORM1_W,
                    ln_b: bb + gl_vis::BLK_NORM1_B,
                    gather_idx: 0,
                    rows_ptr: np_ptr,
                    mode: 1,
                    _pad: 0,
                },
                true,
            )?;

            // 2b. Fused Q|K|V MXFP8 GEMM + bias -> S_QKV [N, 4608] (8-warp BM=64 BN=64 + L2 swizzle)
            self.push_k(
                GlKernelId::VisMxfp8Gemm,
                [(3 * gl_vis::HIDDEN as u32).div_ceil(64), np.div_ceil(64), 1],
                [256, 1, 1],
                &PGlVisMxfp8Gemm {
                    out: s + gl_vis::S_QKV,
                    x_data: s + gl_vis::S_ACT_FP8,
                    x_scales: s + gl_vis::S_ACT_SC,
                    w_data: bb + gl_vis::BLK_QKV_DATA,
                    w_scales: bb + gl_vis::BLK_QKV_SC,
                    bias: bb + gl_vis::BLK_QKV_BIAS,
                    batch_ptr: np_ptr,
                    n_out: (3 * gl_vis::HIDDEN) as u32,
                    k_in_flags: gl_vis::HIDDEN as u32,
                },
                true,
            )?;

            // 2c. 2D axial RoPE (head_dim=96) in-place on Q and K
            self.push_k(
                GlKernelId::VisRope2d,
                [np, 1, 1],
                [256, 1, 1],
                &PGlVisRope2d {
                    qkv: s + gl_vis::S_QKV,
                    rope_pos: s + gl_vis::S_ROPE_POS,
                    n_patches_ptr: np_ptr,
                },
                true,
            )?;

            // 2d. Bidirectional window/full BF16 TC FlashAttention (16 heads x 96 dim, 64 Q/CTA)
            self.push_k(
                GlKernelId::VisMha,
                [gl_vis::HEADS as u32, np.div_ceil(64), 1],
                [128, 1, 1],
                &PGlVisMha {
                    out: s + gl_vis::S_ATTN_OUT,
                    qkv: s + gl_vis::S_QKV,
                    win_bounds: s + gl_vis::S_WIN_BOUNDS,
                    n_patches_ptr: np_ptr,
                    use_window,
                    _pad: 0,
                },
                true,
            )?;

            // 2e. Quantize S_ATTN_OUT -> MXFP8 + proj GEMM with fused bias + residual add into S_X
            self.push_k(
                GlKernelId::VisQuantMxfp8,
                [(gl_vis::HIDDEN as u32).div_ceil(128), np, 1],
                [128, 1, 1],
                &PGlVisQuantMxfp8 {
                    out_data: s + gl_vis::S_ACT_FP8,
                    out_scales: s + gl_vis::S_ACT_SC,
                    x: s + gl_vis::S_ATTN_OUT,
                    batch_ptr: np_ptr,
                    k_in: gl_vis::HIDDEN as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::VisMxfp8Gemm,
                [(gl_vis::HIDDEN as u32).div_ceil(64), np.div_ceil(64), 1],
                [256, 1, 1],
                &PGlVisMxfp8Gemm {
                    out: s + gl_vis::S_X,
                    x_data: s + gl_vis::S_ACT_FP8,
                    x_scales: s + gl_vis::S_ACT_SC,
                    w_data: bb + gl_vis::BLK_PROJ_DATA,
                    w_scales: bb + gl_vis::BLK_PROJ_SC,
                    bias: bb + gl_vis::BLK_PROJ_BIAS,
                    batch_ptr: np_ptr,
                    n_out: gl_vis::HIDDEN as u32,
                    k_in_flags: (gl_vis::HIDDEN as u32) | 0x8000_0000,
                },
                true,
            )?;

            // 2f. norm2 -> FP32 S_X_ALT -> exact W4A16_NVFP4 fc1 + bias + GELU -> S_FFN_MID
            self.push_k(
                GlKernelId::VisLayerNormQuant,
                [np, 1, 1],
                [256, 1, 1],
                &PGlVisLayerNormQuant {
                    out_a: s + gl_vis::S_X_ALT,
                    out_sc: 0,
                    x_in: s + gl_vis::S_X,
                    ln_w: bb + gl_vis::BLK_NORM2_W,
                    ln_b: bb + gl_vis::BLK_NORM2_B,
                    gather_idx: 0,
                    rows_ptr: np_ptr,
                    mode: 0,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::VisW4a16Gemm,
                [(gl_vis::INTER as u32).div_ceil(64), np.div_ceil(64), 1],
                [256, 1, 1],
                &PGlVisW4a16Gemm {
                    out: s + gl_vis::S_FFN_MID,
                    x: s + gl_vis::S_X_ALT,
                    w_data: bb + gl_vis::BLK_FC1_DATA,
                    w_scales: bb + gl_vis::BLK_FC1_SC,
                    bias: bb + gl_vis::BLK_FC1_BIAS,
                    s2_ptr: w + gl_vis::W_FC1_S2 + (li as u64) * 4,
                    batch_ptr: np_ptr,
                    n_out: gl_vis::INTER as u32,
                    k_in_flags: (gl_vis::HIDDEN as u32) | 0x8000_0000,
                },
                true,
            )?;

            // 2g. Quantize S_FFN_MID -> MXFP8 + fc2 GEMM with fused bias + residual add into S_X
            self.push_k(
                GlKernelId::VisQuantMxfp8,
                [(gl_vis::INTER as u32).div_ceil(128), np, 1],
                [128, 1, 1],
                &PGlVisQuantMxfp8 {
                    out_data: s + gl_vis::S_ACT_FP8,
                    out_scales: s + gl_vis::S_ACT_SC,
                    x: s + gl_vis::S_FFN_MID,
                    batch_ptr: np_ptr,
                    k_in: gl_vis::INTER as u32,
                    _pad: 0,
                },
                true,
            )?;
            self.push_k(
                GlKernelId::VisMxfp8Gemm,
                [(gl_vis::HIDDEN as u32).div_ceil(64), np.div_ceil(64), 1],
                [256, 1, 1],
                &PGlVisMxfp8Gemm {
                    out: s + gl_vis::S_X,
                    x_data: s + gl_vis::S_ACT_FP8,
                    x_scales: s + gl_vis::S_ACT_SC,
                    w_data: bb + gl_vis::BLK_FC2_DATA,
                    w_scales: bb + gl_vis::BLK_FC2_SC,
                    bias: bb + gl_vis::BLK_FC2_BIAS,
                    batch_ptr: np_ptr,
                    n_out: gl_vis::HIDDEN as u32,
                    k_in_flags: (gl_vis::INTER as u32) | 0x8000_0000,
                },
                true,
            )?;
        }

        // 3. Un-permute window order via rev_idx + ln_post -> S_X_ALT (raster order)
        self.push_k(
            GlKernelId::VisLayerNormQuant,
            [np, 1, 1],
            [256, 1, 1],
            &PGlVisLayerNormQuant {
                out_a: s + gl_vis::S_X_ALT,
                out_sc: 0,
                x_in: s + gl_vis::S_X,
                ln_w: w + gl_vis::W_LN_POST_W,
                ln_b: w + gl_vis::W_LN_POST_B,
                gather_idx: s + gl_vis::S_REV_IDX,
                rows_ptr: np_ptr,
                mode: 2,
                _pad: 0,
            },
            true,
        )?;

        // 4. Channel-outer 2x2 pixel_shuffle [N, 1536] -> S_MERGED [NM, 6144]
        self.push_k(
            GlKernelId::VisPostOps,
            [nm, 1, 1],
            [256, 1, 1],
            &PGlVisPostOps {
                dst: s + gl_vis::S_MERGED,
                src: s + gl_vis::S_X_ALT,
                scalars: sc,
                mode: 0,
                _pad: 0,
            },
            true,
        )?;

        // 5. vision_adapter: GELU(fc2(GELU(fc1(x)))) -> vision_projection -> perception_emb_norm -> BF16
        self.push_k(
            GlKernelId::VisBf16Gemm,
            [(gl_vis::ADAPTER_HIDDEN as u32).div_ceil(64), nm.div_ceil(32), 1],
            [128, 1, 1],
            &PGlVisBf16Gemm {
                out: s + gl_vis::S_ADAPT1,
                x: s + gl_vis::S_MERGED,
                w: w + gl_vis::W_ADAPTER_FC1,
                batch_ptr: nm_ptr,
                n_out: gl_vis::ADAPTER_HIDDEN as u32,
                k_in: gl_vis::MERGER_IN as u32,
                flags: 1,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisBf16Gemm,
            [(gl_vis::ADAPTER_HIDDEN as u32).div_ceil(64), nm.div_ceil(32), 1],
            [128, 1, 1],
            &PGlVisBf16Gemm {
                out: s + gl_vis::S_ADAPT2,
                x: s + gl_vis::S_ADAPT1,
                w: w + gl_vis::W_ADAPTER_FC2,
                batch_ptr: nm_ptr,
                n_out: gl_vis::ADAPTER_HIDDEN as u32,
                k_in: gl_vis::ADAPTER_HIDDEN as u32,
                flags: 1,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisBf16Gemm,
            [(gl_vis::OUT_HIDDEN as u32).div_ceil(64), nm.div_ceil(32), 1],
            [128, 1, 1],
            &PGlVisBf16Gemm {
                out: s + gl_vis::S_PROJ_F32,
                x: s + gl_vis::S_ADAPT2,
                w: w + gl_vis::W_VISION_PROJ,
                batch_ptr: nm_ptr,
                n_out: gl_vis::OUT_HIDDEN as u32,
                k_in: gl_vis::ADAPTER_HIDDEN as u32,
                flags: 0,
                _pad: 0,
            },
            true,
        )?;
        self.push_k(
            GlKernelId::VisPostOps,
            [nm, 1, 1],
            [256, 1, 1],
            &PGlVisPostOps {
                dst: s + gl_vis::S_OUT_BF16,
                src: s + gl_vis::S_PROJ_F32,
                scalars: sc,
                mode: 1,
                _pad: 0,
            },
            true,
        )?;

        self.end_pdl_slice(slice)
    }

    pub fn exec_vis_encode(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        grid_h: u32,
        grid_w: u32,
        out_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        if self.vis_weights_va == 0 || self.recorded_qmds == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let n_patches = grid_h.saturating_mul(grid_w);
        if n_patches == 0
            || (n_patches as usize) > gl_vis::MAX_PATCHES
            || !grid_h.is_multiple_of(2)
            || !grid_w.is_multiple_of(2)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let n_merged = n_patches / 4;
        let out_bytes = (n_merged as usize) * gl_vis::OUT_HIDDEN * 2;
        if out_buf.len() < out_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }

        let mut sc = [0u8; 16];
        sc[0..4].copy_from_slice(&n_patches.to_le_bytes());
        sc[4..8].copy_from_slice(&grid_h.to_le_bytes());
        sc[8..12].copy_from_slice(&grid_w.to_le_bytes());
        sc[12..16].copy_from_slice(&n_merged.to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.scratch_va + gl_vis::S_SCALARS, &sc)?;

        let dt = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.g_vis_encode], 3_000_000_000)?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + gl_vis::S_OUT_BF16,
            &mut out_buf[..out_bytes],
        )?;
        Ok((n_merged, dt))
    }
}
