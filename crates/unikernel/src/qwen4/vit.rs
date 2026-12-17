//! Ring-0 Qwen4-VL Vision Encoder (`Qwen3VLVisionModel`) graph recording and execution for [`Qwen4Engine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::pci::MmioRegion;
use inference::qwen4::kernels::{
    KernelId, PVitBf16ToF32, PVitF32ToBf16, PVitFlashAttn, PVitLayerNorm, PVitPosAdd, PVitTcGemm,
    vis,
};

use super::Qwen4Engine;

impl Qwen4Engine {
    #[inline]
    fn push_vit_ln(&mut self, w_va: u64, b_va: u64) -> Result<(), ExecError> {
        let vs = self.vis_scratch_va;
        self.push_k(
            KernelId::VitLayerNorm,
            [vis::MAX_PATCHES, 1, 1],
            [256, 1, 1],
            &PVitLayerNorm {
                out: vs + vis::NORM,
                x: vs + vis::X,
                w: w_va,
                b: b_va,
                n_patches_ptr: vs + vis::SCALAR_N_PATCHES,
                dim: vis::HIDDEN as u32,
            },
            true,
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_vit_gemm(
        &mut self,
        out: u64,
        w: u64,
        bias: u64,
        x: u64,
        batch_ptr: u64,
        batch_tiles: u32,
        m: u32,
        k: u32,
        act_mode: u32,
        add_res: u32,
    ) -> Result<(), ExecError> {
        self.push_k(
            KernelId::VitTcGemm,
            [m.div_ceil(64), batch_tiles, 1],
            [256, 1, 1],
            &PVitTcGemm {
                out,
                w,
                bias,
                x,
                batch_ptr,
                m,
                k,
                act_mode,
                add_res,
            },
            true,
        )
    }

    /// Pre-record the full 27-layer Qwen4-VL Vision Encoder (`vit_body`, 196 SKED-chained QMDs, PDL ON).
    pub(super) fn record_vit_body(&mut self) -> Result<GraphSlice, ExecError> {
        let vw = self.vis_weights_va;
        let vs = self.vis_scratch_va;
        let np_ptr = vs + vis::SCALAR_N_PATCHES;
        let nm_ptr = vs + vis::SCALAR_N_MERGED;
        let p_tiles = vis::MAX_PATCHES.div_ceil(64);
        let m_tiles = vis::MAX_MERGED.div_ceil(64);

        let v_start = self.begin_pdl_slice();
        // 1. Unpack BF16 image patches [N, 1536] -> F32 in BIG
        self.push_k(
            KernelId::VitBf16ToF32,
            [vis::MAX_PATCHES, 1, 1],
            [256, 1, 1],
            &PVitBf16ToF32 {
                out: vs + vis::BIG,
                in_bf16: vs + vis::PATCHES_BF16,
                n_patches_ptr: np_ptr,
                dim: vis::PATCH_DIM as u32,
            },
            true,
        )?;
        // 2. PatchEmbed: BIG[N, 1536] @ W_PATCH_W^T + W_PATCH_B -> X[N, 1152]
        self.push_vit_gemm(
            vs + vis::X,
            vw + vis::W_PATCH_W,
            vw + vis::W_PATCH_B,
            vs + vis::BIG,
            np_ptr,
            p_tiles,
            vis::HIDDEN as u32,
            vis::PATCH_DIM as u32,
            0,
            0,
        )?;
        // 3. Bilinear pos_embed add + precompute 2D axial vision RoPE cos/sin
        self.push_k(
            KernelId::VitPosAdd,
            [vis::MAX_PATCHES, 1, 1],
            [256, 1, 1],
            &PVitPosAdd {
                x: vs + vis::X,
                rope_cos: vs + vis::ROPE_COS,
                rope_sin: vs + vis::ROPE_SIN,
                pos_embed: vw + vis::W_POS_EMBED,
                scalars_ptr: vs + vis::SCALARS,
            },
            true,
        )?;

        // 4. 27 ViT Transformer Blocks
        for li in 0..vis::DEPTH {
            let bb = vw + vis::W_BLOCKS_BASE + (li as u64) * vis::BLK_STRIDE;
            self.push_vit_ln(bb + vis::BLK_NORM1_W, bb + vis::BLK_NORM1_B)?;
            self.push_vit_gemm(
                vs + vis::BIG,
                bb + vis::BLK_QKV_W,
                bb + vis::BLK_QKV_B,
                vs + vis::NORM,
                np_ptr,
                p_tiles,
                (vis::HIDDEN * 3) as u32,
                vis::HIDDEN as u32,
                0,
                0,
            )?;
            self.push_k(
                KernelId::VitFlashAttn,
                [vis::MAX_PATCHES.div_ceil(64), vis::HEADS as u32, 1],
                [128, 1, 1],
                &PVitFlashAttn {
                    out: vs + vis::ATTN_OUT,
                    qkv: vs + vis::BIG,
                    rope_cos: vs + vis::ROPE_COS,
                    rope_sin: vs + vis::ROPE_SIN,
                    n_patches_ptr: np_ptr,
                },
                true,
            )?;
            self.push_vit_gemm(
                vs + vis::X,
                bb + vis::BLK_PROJ_W,
                bb + vis::BLK_PROJ_B,
                vs + vis::ATTN_OUT,
                np_ptr,
                p_tiles,
                vis::HIDDEN as u32,
                vis::HIDDEN as u32,
                0,
                1,
            )?;
            self.push_vit_ln(bb + vis::BLK_NORM2_W, bb + vis::BLK_NORM2_B)?;
            self.push_vit_gemm(
                vs + vis::BIG,
                bb + vis::BLK_FC1_W,
                bb + vis::BLK_FC1_B,
                vs + vis::NORM,
                np_ptr,
                p_tiles,
                vis::INTER as u32,
                vis::HIDDEN as u32,
                1, // gelu_pytorch_tanh
                0,
            )?;
            self.push_vit_gemm(
                vs + vis::X,
                bb + vis::BLK_FC2_W,
                bb + vis::BLK_FC2_B,
                vs + vis::BIG,
                np_ptr,
                p_tiles,
                vis::HIDDEN as u32,
                vis::INTER as u32,
                0,
                1,
            )?;
        }

        // 5. PatchMerger: norm([N, 1152]) -> view([N/4, 4608]) -> fc1(exact GELU) -> fc2 -> BF16
        self.push_vit_ln(vw + vis::W_MERGER_NORM_W, vw + vis::W_MERGER_NORM_B)?;
        self.push_vit_gemm(
            vs + vis::BIG,
            vw + vis::W_MERGER_FC1_W,
            vw + vis::W_MERGER_FC1_B,
            vs + vis::NORM,
            nm_ptr,
            m_tiles,
            vis::MERGER_DIM as u32,
            vis::MERGER_DIM as u32,
            2, // exact erf GELU
            0,
        )?;
        let vis_out = self.vis_out_hidden;
        self.push_vit_gemm(
            vs + vis::ATTN_OUT,
            vw + vis::W_MERGER_FC2_W,
            vw + vis::w_merger_fc2_b(vis_out),
            vs + vis::BIG,
            nm_ptr,
            m_tiles,
            vis_out as u32,
            vis::MERGER_DIM as u32,
            0,
            0,
        )?;
        self.push_k(
            KernelId::VitF32ToBf16,
            [vis::MAX_MERGED, 1, 1],
            [256, 1, 1],
            &PVitF32ToBf16 {
                out_bf16: vs + vis::OUT_BF16,
                in_f32: vs + vis::ATTN_OUT,
                n_rows_ptr: nm_ptr,
                dim: vis_out as u32,
            },
            true,
        )?;
        self.end_pdl_slice(v_start)
    }

    pub fn vis_out_hidden(&self) -> usize {
        self.vis_out_hidden
    }

    /// Stream one chunk of BF16 vision weights into GDDR7 VRAM (`vis_weights_va + vram_off`).
    pub fn upload_vis_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        let total = vis::weights_total_bytes(self.vis_out_hidden);
        if !self.vis_enabled || vram_off.saturating_add(data.len() as u64) > total {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt
            .upload_vram_dma(bar0, bar1, self.vis_weights_va + vram_off, data)
    }

    /// Stage one chunk of BF16 image patches into `vis_scratch_va + vis::PATCHES_BF16 + byte_off`.
    pub fn stage_vis_patches(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u32,
        data: &[u8],
    ) -> Result<(), ExecError> {
        let max_bytes = (vis::MAX_PATCHES as usize) * vis::PATCH_DIM * 2;
        if !self.graph_ready
            || !self.vis_enabled
            || (byte_off as usize).saturating_add(data.len()) > max_bytes
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + vis::PATCHES_BF16 + (byte_off as u64),
            data,
        )
    }

    /// Execute the Ring-0 27-layer Blackwell Tensor Core ViT + PatchMerger in one SKED pass
    /// and download `[n_merged, 2048]` BF16 vision embeddings into `out_buf`.
    pub fn exec_vis_encode(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        grid_h: u32,
        grid_w: u32,
        out_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        if !self.graph_ready
            || !self.vis_enabled
            || grid_h == 0
            || grid_w == 0
            || (grid_h & 1) != 0
            || (grid_w & 1) != 0
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let n_patches = grid_h.saturating_mul(grid_w);
        if n_patches == 0 || n_patches > vis::MAX_PATCHES {
            return Err(ExecError::DmaOutOfMemory);
        }
        let n_merged = n_patches / 4;
        let out_bytes = (n_merged as usize) * self.vis_out_hidden * 2;
        if out_buf.len() < out_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }
        let mut sc = [0u8; 16];
        sc[0..4].copy_from_slice(&n_patches.to_le_bytes());
        sc[4..8].copy_from_slice(&n_merged.to_le_bytes());
        sc[8..12].copy_from_slice(&grid_h.to_le_bytes());
        sc[12..16].copy_from_slice(&grid_w.to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.vis_scratch_va + vis::SCALARS, &sc)?;
        let dt_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.vit_body], 4_000_000_000)?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + vis::OUT_BF16,
            &mut out_buf[..out_bytes],
        )?;
        Ok((n_merged, dt_ns))
    }
}
