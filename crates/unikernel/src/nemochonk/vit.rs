//! Ring-0 Pixtral-1540 ViT upload, graph recording, and execution for [`NemoChonkEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::pci::MmioRegion;
use inference::nemochonk::{
    NcKernelId, PNcBf16Linear, PNcBf16ToF32, PNcVisActOrCast, PNcVisMha, PNcVisPatchMerge, PNcVisRmsNorm, PNcVisRope2d, PNcVisSwiglu, nc_vis,
};

use super::NemoChonkEngine;

impl NemoChonkEngine {
    pub fn upload_vis_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        if self.vis_weights_va == 0
            || vram_off.saturating_add(data.len() as u64) > nc_vis::WEIGHTS_TOTAL_BYTES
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
        let cap = nc_vis::MAX_PATCHES * nc_vis::PATCH_DIM_PAD * 2;
        if self.vis_scratch_va == 0 || (byte_off as usize).saturating_add(data.len()) > cap {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + nc_vis::S_PATCHES_BF16 + (byte_off as u64),
            data,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn push_vis_gemm(
        &mut self,
        out: u64,
        x: u64,
        w: u64,
        batch_ptr: u64,
        max_b: u32,
        n_out: u32,
        k_in: u32,
    ) -> Result<(), ExecError> {
        self.push_k(
            NcKernelId::Bf16Gemm,
            [n_out.div_ceil(64), max_b.div_ceil(32), 1],
            [128, 1, 1],
            &PNcBf16Linear {
                out,
                x,
                w,
                batch_ptr,
                n_out,
                k_in,
            },
            true,
        )
    }

    pub(super) fn record_vis_encode(&mut self) -> Result<GraphSlice, ExecError> {
        let w = self.vis_weights_va;
        let s = self.vis_scratch_va;
        let np = nc_vis::MAX_PATCHES as u32;
        let nm = nc_vis::MAX_MERGED as u32;
        let np_ptr = s + nc_vis::S_SCALAR_NPATCHES;
        let gw_ptr = s + nc_vis::S_SCALAR_GRID_W;
        let nm_ptr = s + nc_vis::S_SCALAR_NMERGED;

        let slice = self.begin_pdl_slice();
        // 1. BF16 patches -> FP32 + patch_conv + ln_pre
        self.push_k(
            NcKernelId::Bf16ToF32,
            [(nc_vis::PATCH_DIM_PAD as u32).div_ceil(256), np, 1],
            [256, 1, 1],
            &PNcBf16ToF32 {
                out_f32: s + nc_vis::S_PATCHES_F32,
                in_bf16: s + nc_vis::S_PATCHES_BF16,
                rows_ptr: np_ptr,
                row_len: nc_vis::PATCH_DIM_PAD as u32,
                _pad: 0,
            },
            true,
        )?;
        self.push_vis_gemm(
            s + nc_vis::S_X,
            s + nc_vis::S_PATCHES_F32,
            w + nc_vis::W_PATCH_W,
            np_ptr,
            np,
            nc_vis::HIDDEN as u32,
            nc_vis::PATCH_DIM_PAD as u32,
        )?;
        self.push_k(
            NcKernelId::VisRmsNorm,
            [np, 1, 1],
            [256, 1, 1],
            &PNcVisRmsNorm {
                resid_io: s + nc_vis::S_X,
                out_norm: s + nc_vis::S_X,
                y: 0,
                norm_w: w + nc_vis::W_LN_PRE,
                rows_ptr: np_ptr,
            },
            true,
        )?;
        // 2. 30 Pixtral ViT transformer layers (2D RoPE + bidirectional MHA + SwiGLU)
        for li in 0..nc_vis::DEPTH {
            let bb = w + nc_vis::W_BLOCKS_BASE + (li as u64) * nc_vis::BLK_STRIDE;
            self.push_k(
                NcKernelId::VisRmsNorm,
                [np, 1, 1],
                [256, 1, 1],
                &PNcVisRmsNorm {
                    resid_io: s + nc_vis::S_X,
                    out_norm: s + nc_vis::S_NORM,
                    y: 0,
                    norm_w: bb + nc_vis::BLK_ATTN_NORM,
                    rows_ptr: np_ptr,
                },
                true,
            )?;
            self.push_vis_gemm(
                s + nc_vis::S_QKV,
                s + nc_vis::S_NORM,
                bb + nc_vis::BLK_QKV_W,
                np_ptr,
                np,
                (3 * nc_vis::HIDDEN) as u32,
                nc_vis::HIDDEN as u32,
            )?;
            self.push_k(
                NcKernelId::VisRope2d,
                [np, 1, 1],
                [256, 1, 1],
                &PNcVisRope2d {
                    qkv: s + nc_vis::S_QKV,
                    n_patches_ptr: np_ptr,
                    grid_w_ptr: gw_ptr,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::VisMha,
                [nc_vis::HEADS as u32, np.div_ceil(8), 1],
                [256, 1, 1],
                &PNcVisMha {
                    out: s + nc_vis::S_ATTN_OUT,
                    qkv: s + nc_vis::S_QKV,
                    n_patches_ptr: np_ptr,
                },
                true,
            )?;
            self.push_vis_gemm(
                s + nc_vis::S_NORM,
                s + nc_vis::S_ATTN_OUT,
                bb + nc_vis::BLK_WO_W,
                np_ptr,
                np,
                nc_vis::HIDDEN as u32,
                nc_vis::HIDDEN as u32,
            )?;
            self.push_k(
                NcKernelId::VisRmsNorm,
                [np, 1, 1],
                [256, 1, 1],
                &PNcVisRmsNorm {
                    resid_io: s + nc_vis::S_X,
                    out_norm: s + nc_vis::S_NORM,
                    y: s + nc_vis::S_NORM,
                    norm_w: bb + nc_vis::BLK_FFN_NORM,
                    rows_ptr: np_ptr,
                },
                true,
            )?;
            self.push_vis_gemm(
                s + nc_vis::S_FFN_13,
                s + nc_vis::S_NORM,
                bb + nc_vis::BLK_W13_W,
                np_ptr,
                np,
                (2 * nc_vis::INTER) as u32,
                nc_vis::HIDDEN as u32,
            )?;
            self.push_k(
                NcKernelId::VisSwiglu,
                [(nc_vis::INTER as u32).div_ceil(256), np, 1],
                [256, 1, 1],
                &PNcVisSwiglu {
                    out: s + nc_vis::S_FFN_ACT,
                    in13: s + nc_vis::S_FFN_13,
                    n_patches_ptr: np_ptr,
                },
                true,
            )?;
            self.push_vis_gemm(
                s + nc_vis::S_NORM,
                s + nc_vis::S_FFN_ACT,
                bb + nc_vis::BLK_W2_W,
                np_ptr,
                np,
                nc_vis::HIDDEN as u32,
                nc_vis::INTER as u32,
            )?;
            self.push_k(
                NcKernelId::VisRmsNorm,
                [np, 1, 1],
                [256, 1, 1],
                &PNcVisRmsNorm {
                    resid_io: s + nc_vis::S_X,
                    out_norm: 0,
                    y: s + nc_vis::S_NORM,
                    norm_w: 0,
                    rows_ptr: np_ptr,
                },
                true,
            )?;
        }
        // 3. pre_mm_projector_norm -> 2x2 channel-outer patch_merger -> vision_language_adapter
        self.push_k(
            NcKernelId::VisRmsNorm,
            [np, 1, 1],
            [256, 1, 1],
            &PNcVisRmsNorm {
                resid_io: s + nc_vis::S_X,
                out_norm: s + nc_vis::S_NORM,
                y: 0,
                norm_w: w + nc_vis::W_PRE_PROJ_NORM,
                rows_ptr: np_ptr,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::VisPatchMerge,
            [nm, 1, 1],
            [256, 1, 1],
            &PNcVisPatchMerge {
                out: s + nc_vis::S_ATTN_OUT,
                x: s + nc_vis::S_NORM,
                n_merged_ptr: nm_ptr,
                grid_w_ptr: gw_ptr,
            },
            true,
        )?;
        self.push_vis_gemm(
            s + nc_vis::S_X,
            s + nc_vis::S_ATTN_OUT,
            w + nc_vis::W_MERGER_W,
            nm_ptr,
            nm,
            nc_vis::HIDDEN as u32,
            nc_vis::MERGER_IN as u32,
        )?;
        self.push_vis_gemm(
            s + nc_vis::S_ATTN_OUT,
            s + nc_vis::S_X,
            w + nc_vis::W_ADAPTER_IN,
            nm_ptr,
            nm,
            nc_vis::OUT_HIDDEN as u32,
            nc_vis::HIDDEN as u32,
        )?;
        self.push_k(
            NcKernelId::VisActOrCast,
            [(nc_vis::OUT_HIDDEN as u32).div_ceil(256), nm, 1],
            [256, 1, 1],
            &PNcVisActOrCast {
                dst: s + nc_vis::S_ATTN_OUT,
                src: s + nc_vis::S_ATTN_OUT,
                rows_ptr: nm_ptr,
                row_len: nc_vis::OUT_HIDDEN as u32,
                mode: 0, // gelu_tanh
            },
            true,
        )?;
        self.push_vis_gemm(
            s + nc_vis::S_X,
            s + nc_vis::S_ATTN_OUT,
            w + nc_vis::W_ADAPTER_OUT,
            nm_ptr,
            nm,
            nc_vis::OUT_HIDDEN as u32,
            nc_vis::OUT_HIDDEN as u32,
        )?;
        self.push_k(
            NcKernelId::VisActOrCast,
            [(nc_vis::OUT_HIDDEN as u32).div_ceil(256), nm, 1],
            [256, 1, 1],
            &PNcVisActOrCast {
                dst: s + nc_vis::S_OUT_BF16,
                src: s + nc_vis::S_X,
                rows_ptr: nm_ptr,
                row_len: nc_vis::OUT_HIDDEN as u32,
                mode: 1, // FP32 -> BF16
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
        if !self.graph_ready
            || self.vis_weights_va == 0
            || grid_h == 0
            || grid_w == 0
            || (grid_h & 1) != 0
            || (grid_w & 1) != 0
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let n_patches = grid_h.saturating_mul(grid_w);
        let n_merged = n_patches / 4;
        let out_bytes = (n_merged as usize) * nc_vis::OUT_HIDDEN * 2;
        if n_patches == 0 || n_patches > nc_vis::MAX_PATCHES as u32 || out_buf.len() < out_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }
        let mut pkt = [0u8; 16];
        pkt[0..4].copy_from_slice(&n_patches.to_le_bytes());
        pkt[4..8].copy_from_slice(&grid_h.to_le_bytes());
        pkt[8..12].copy_from_slice(&grid_w.to_le_bytes());
        pkt[12..16].copy_from_slice(&n_merged.to_le_bytes());
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + nc_vis::S_SCALARS,
            &pkt,
        )?;
        let dt_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.vis_encode_body], 4_000_000_000)?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + nc_vis::S_OUT_BF16,
            &mut out_buf[..out_bytes],
        )?;
        Ok((n_merged, dt_ns))
    }

}
