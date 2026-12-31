//! Ring-0 MiniCPM-o 5.5 Vision Encoder (`MiniCPMV4_7VisionModel` + `vit_merger` + `resampler.mlp.0`)
//! graph recording and execution for [`MiniCpmOEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::pci::MmioRegion;
use inference::minicpmo::kernels::{
    McKernelId, PMcVitBf16ToF32, PMcVitF32ToBf16, PMcVitFlashAttn, PMcVitGather2x2,
    PMcVitLayerNorm, PMcVitMean4, PMcVitPosAdd, PMcVitTcGemm, PMcVitWin4Attn, mc_vis,
};

use super::MiniCpmOEngine;

impl MiniCpmOEngine {
    #[inline]
    fn push_vit_ln(
        &mut self,
        out: u64,
        x: u64,
        w_va: u64,
        b_va: u64,
        n_rows_ptr: u64,
        max_rows: u32,
        dim: u32,
    ) -> Result<(), ExecError> {
        self.push_k(
            McKernelId::VitLayerNorm,
            [max_rows, 1, 1],
            [256, 1, 1],
            &PMcVitLayerNorm {
                out,
                x,
                w: w_va,
                b: b_va,
                n_rows_ptr,
                dim,
                eps: 1e-6,
            },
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
            McKernelId::VitTcGemm,
            [m.div_ceil(64), batch_tiles, 1],
            [256, 1, 1],
            &PMcVitTcGemm {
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
        )
    }

    /// Pre-record the 27-layer MiniCPM-o 5.5 SigLIP Vision Encoder with `vpm.vit_merger`
    /// inserted after layer 6 (`N0 -> N1 = N0/4`) and `resampler.mlp.0` (`N1 -> N2 = N0/16`).
    pub(super) fn record_vit_body(&mut self) -> Result<GraphSlice, ExecError> {
        let vw = self.vis_weights_va;
        let vs = self.vis_scratch_va;
        let n0_ptr = vs + mc_vis::SCALAR_N0;
        let n1_ptr = vs + mc_vis::SCALAR_N1;
        let n2_ptr = vs + mc_vis::SCALAR_N2;
        let t0 = mc_vis::MAX_PATCHES.div_ceil(64);
        let t1 = mc_vis::MAX_MERGED1.div_ceil(64);
        let t2 = mc_vis::MAX_MERGED2.div_ceil(64);

        let v_start = self.rt.begin_chained_graph_slice();

        // 1. Unpack BF16 patches [N0, 640] -> F32 in BIG
        self.push_k(
            McKernelId::VitBf16ToF32,
            [mc_vis::MAX_PATCHES, 1, 1],
            [256, 1, 1],
            &PMcVitBf16ToF32 {
                out: vs + mc_vis::BIG,
                in_bf16: vs + mc_vis::PATCHES_BF16,
                n_rows_ptr: n0_ptr,
                dim: mc_vis::PATCH_DIM_PAD as u32,
                _pad: 0,
            },
        )?;

        // 2. PatchEmbed: BIG[N0, 640] @ W_PATCH_W^T + W_PATCH_B -> X[N0, 1152]
        self.push_vit_gemm(
            vs + mc_vis::X,
            vw + mc_vis::W_PATCH_W,
            vw + mc_vis::W_PATCH_B,
            vs + mc_vis::BIG,
            n0_ptr,
            t0,
            mc_vis::HIDDEN as u32,
            mc_vis::PATCH_DIM_PAD as u32,
            0,
            0,
        )?;

        // 3. Nearest-neighbor 70x70 position embedding add
        self.push_k(
            McKernelId::VitPosAdd,
            [mc_vis::MAX_PATCHES, 1, 1],
            [256, 1, 1],
            &PMcVitPosAdd {
                x: vs + mc_vis::X,
                pos_embed: vw + mc_vis::W_POS_EMBED,
                scalars_ptr: vs + mc_vis::SCALARS,
            },
        )?;

        // 4. 27 ViT Transformer Blocks with `vpm.vit_merger` right after layer 6
        for li in 0..mc_vis::DEPTH {
            let after_merger = li > mc_vis::INSERT_LAYER_ID;
            let (n_ptr, max_toks, tiles) = if after_merger {
                (n1_ptr, mc_vis::MAX_MERGED1, t1)
            } else {
                (n0_ptr, mc_vis::MAX_PATCHES, t0)
            };
            let bb = vw + mc_vis::W_BLOCKS_BASE + (li as u64) * mc_vis::BLK_STRIDE;

            self.push_vit_ln(
                vs + mc_vis::NORM,
                vs + mc_vis::X,
                bb + mc_vis::BLK_NORM1_W,
                bb + mc_vis::BLK_NORM1_B,
                n_ptr,
                max_toks,
                mc_vis::HIDDEN as u32,
            )?;
            self.push_vit_gemm(
                vs + mc_vis::BIG,
                bb + mc_vis::BLK_QKV_W,
                bb + mc_vis::BLK_QKV_B,
                vs + mc_vis::NORM,
                n_ptr,
                tiles,
                (mc_vis::HIDDEN * 3) as u32,
                mc_vis::HIDDEN as u32,
                0,
                0,
            )?;
            self.push_k(
                McKernelId::VitFlashAttn,
                [tiles, mc_vis::HEADS as u32, 1],
                [128, 1, 1],
                &PMcVitFlashAttn {
                    out: vs + mc_vis::ATTN_OUT,
                    qkv: vs + mc_vis::BIG,
                    n_patches_ptr: n_ptr,
                },
            )?;
            self.push_vit_gemm(
                vs + mc_vis::X,
                bb + mc_vis::BLK_PROJ_W,
                bb + mc_vis::BLK_PROJ_B,
                vs + mc_vis::ATTN_OUT,
                n_ptr,
                tiles,
                mc_vis::HIDDEN as u32,
                mc_vis::HIDDEN as u32,
                0,
                1,
            )?;
            self.push_vit_ln(
                vs + mc_vis::NORM,
                vs + mc_vis::X,
                bb + mc_vis::BLK_NORM2_W,
                bb + mc_vis::BLK_NORM2_B,
                n_ptr,
                max_toks,
                mc_vis::HIDDEN as u32,
            )?;
            self.push_vit_gemm(
                vs + mc_vis::BIG,
                bb + mc_vis::BLK_FC1_W,
                bb + mc_vis::BLK_FC1_B,
                vs + mc_vis::NORM,
                n_ptr,
                tiles,
                mc_vis::INTER as u32,
                mc_vis::HIDDEN as u32,
                1, // gelu_pytorch_tanh
                0,
            )?;
            self.push_vit_gemm(
                vs + mc_vis::X,
                bb + mc_vis::BLK_FC2_W,
                bb + mc_vis::BLK_FC2_B,
                vs + mc_vis::BIG,
                n_ptr,
                tiles,
                mc_vis::HIDDEN as u32,
                mc_vis::INTER as u32,
                0,
                1,
            )?;

            // Early 2x2 window-attention merger right after layer 6 (`N0 -> N1 = N0/4`)
            if li == mc_vis::INSERT_LAYER_ID {
                // Gather X[gh0, gw0, 1152] -> X_WIN[N1 * 4, 1152] in 2x2 spatial window order
                self.push_k(
                    McKernelId::VitGather2x2,
                    [mc_vis::MAX_MERGED1, 1, 1],
                    [256, 1, 1],
                    &PMcVitGather2x2 {
                        dst: vs + mc_vis::X_WIN,
                        src: vs + mc_vis::X,
                        gh_ptr: vs + mc_vis::SCALAR_GH0,
                        gw_ptr: vs + mc_vis::SCALAR_GW0,
                        dim: mc_vis::HIDDEN as u32,
                        _pad: 0,
                    },
                )?;
                // LN1(X_WIN) -> NORM -> QKV -> 4-token window attention -> out_proj + X_WIN
                self.push_vit_ln(
                    vs + mc_vis::NORM,
                    vs + mc_vis::X_WIN,
                    vw + mc_vis::W_VM_NORM1_W,
                    vw + mc_vis::W_VM_NORM1_B,
                    n0_ptr,
                    mc_vis::MAX_PATCHES,
                    mc_vis::HIDDEN as u32,
                )?;
                self.push_vit_gemm(
                    vs + mc_vis::BIG,
                    vw + mc_vis::W_VM_QKV_W,
                    vw + mc_vis::W_VM_QKV_B,
                    vs + mc_vis::NORM,
                    n0_ptr,
                    t0,
                    (mc_vis::HIDDEN * 3) as u32,
                    mc_vis::HIDDEN as u32,
                    0,
                    0,
                )?;
                self.push_k(
                    McKernelId::VitWin4Attn,
                    [mc_vis::MAX_MERGED1, mc_vis::HEADS as u32, 1],
                    [128, 1, 1],
                    &PMcVitWin4Attn {
                        out: vs + mc_vis::ATTN_OUT,
                        qkv: vs + mc_vis::BIG,
                        n_win_ptr: n1_ptr,
                    },
                )?;
                self.push_vit_gemm(
                    vs + mc_vis::X_WIN,
                    vw + mc_vis::W_VM_PROJ_W,
                    vw + mc_vis::W_VM_PROJ_B,
                    vs + mc_vis::ATTN_OUT,
                    n0_ptr,
                    t0,
                    mc_vis::HIDDEN as u32,
                    mc_vis::HIDDEN as u32,
                    0,
                    1,
                )?;
                // patch_residual = mean over 4 window tokens -> X[N1, 1152]
                self.push_k(
                    McKernelId::VitMean4,
                    [mc_vis::MAX_MERGED1, 1, 1],
                    [256, 1, 1],
                    &PMcVitMean4 {
                        out_mean: vs + mc_vis::X,
                        in_win: vs + mc_vis::X_WIN,
                        n_win_ptr: n1_ptr,
                        dim: mc_vis::HIDDEN as u32,
                        _pad: 0,
                    },
                )?;
                // pre_norm(X_WIN[N1, 4608]) -> linear_1(17216, gelu_tanh) -> linear_2(1152) + X
                self.push_vit_ln(
                    vs + mc_vis::NORM,
                    vs + mc_vis::X_WIN,
                    vw + mc_vis::W_VM_PRENORM_W,
                    vw + mc_vis::W_VM_PRENORM_B,
                    n1_ptr,
                    mc_vis::MAX_MERGED1,
                    mc_vis::WIN_HIDDEN as u32,
                )?;
                self.push_vit_gemm(
                    vs + mc_vis::BIG,
                    vw + mc_vis::W_VM_LIN1_W,
                    vw + mc_vis::W_VM_LIN1_B,
                    vs + mc_vis::NORM,
                    n1_ptr,
                    t1,
                    mc_vis::WIN_INTER as u32,
                    mc_vis::WIN_HIDDEN as u32,
                    1, // gelu_pytorch_tanh
                    0,
                )?;
                self.push_vit_gemm(
                    vs + mc_vis::X,
                    vw + mc_vis::W_VM_LIN2_W,
                    vw + mc_vis::W_VM_LIN2_B,
                    vs + mc_vis::BIG,
                    n1_ptr,
                    t1,
                    mc_vis::HIDDEN as u32,
                    mc_vis::WIN_INTER as u32,
                    0,
                    1, // + patch_residual in X
                )?;
            }
        }

        // 5. vpm.post_layernorm([N1, 1152]) -> NORM
        self.push_vit_ln(
            vs + mc_vis::NORM,
            vs + mc_vis::X,
            vw + mc_vis::W_POST_LN_W,
            vw + mc_vis::W_POST_LN_B,
            n1_ptr,
            mc_vis::MAX_MERGED1,
            mc_vis::HIDDEN as u32,
        )?;

        // 6. resampler.mlp.0: 2x2 gather([gh1, gw1, 1152] -> [N2, 4608]) -> pre_norm -> lin1(exact GELU) -> lin2(2048) -> BF16
        self.push_k(
            McKernelId::VitGather2x2,
            [mc_vis::MAX_MERGED2, 1, 1],
            [256, 1, 1],
            &PMcVitGather2x2 {
                dst: vs + mc_vis::X_WIN,
                src: vs + mc_vis::NORM,
                gh_ptr: vs + mc_vis::SCALAR_GH1,
                gw_ptr: vs + mc_vis::SCALAR_GW1,
                dim: mc_vis::HIDDEN as u32,
                _pad: 0,
            },
        )?;
        self.push_vit_ln(
            vs + mc_vis::NORM,
            vs + mc_vis::X_WIN,
            vw + mc_vis::W_RES_PRENORM_W,
            vw + mc_vis::W_RES_PRENORM_B,
            n2_ptr,
            mc_vis::MAX_MERGED2,
            mc_vis::WIN_HIDDEN as u32,
        )?;
        self.push_vit_gemm(
            vs + mc_vis::BIG,
            vw + mc_vis::W_RES_LIN1_W,
            vw + mc_vis::W_RES_LIN1_B,
            vs + mc_vis::NORM,
            n2_ptr,
            t2,
            mc_vis::WIN_HIDDEN as u32,
            mc_vis::WIN_HIDDEN as u32,
            2, // exact erf GELU
            0,
        )?;
        self.push_vit_gemm(
            vs + mc_vis::ATTN_OUT,
            vw + mc_vis::W_RES_LIN2_W,
            vw + mc_vis::W_RES_LIN2_B,
            vs + mc_vis::BIG,
            n2_ptr,
            t2,
            mc_vis::OUT_HIDDEN as u32,
            mc_vis::WIN_HIDDEN as u32,
            0,
            0,
        )?;
        self.push_k(
            McKernelId::VitF32ToBf16,
            [mc_vis::MAX_MERGED2, 1, 1],
            [256, 1, 1],
            &PMcVitF32ToBf16 {
                out_bf16: vs + mc_vis::OUT_BF16,
                in_f32: vs + mc_vis::ATTN_OUT,
                n_rows_ptr: n2_ptr,
                dim: mc_vis::OUT_HIDDEN as u32,
                _pad: 0,
            },
        )?;

        self.rt.end_chained_graph_slice(v_start)
    }

    pub fn upload_vis_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        if !self.vis_enabled
            || self.vis_weights_va == 0
            || vram_off.saturating_add(data.len() as u64) > mc_vis::WEIGHTS_TOTAL_BYTES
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
        let max_bytes = (mc_vis::MAX_PATCHES as usize) * mc_vis::PATCH_DIM_PAD * 2;
        if !self.graph_ready
            || !self.vis_enabled
            || (byte_off as usize).saturating_add(data.len()) > max_bytes
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + mc_vis::PATCHES_BF16 + (byte_off as u64),
            data,
        )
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
            || !self.vis_enabled
            || grid_h == 0
            || grid_w == 0
            || (grid_h & 3) != 0
            || (grid_w & 3) != 0
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let n0 = grid_h.saturating_mul(grid_w);
        if n0 == 0 || n0 > mc_vis::MAX_PATCHES {
            return Err(ExecError::DmaOutOfMemory);
        }
        let n1 = n0 / 4;
        let n2 = n0 / 16;
        let gh1 = grid_h / 2;
        let gw1 = grid_w / 2;
        let out_bytes = (n2 as usize) * mc_vis::OUT_HIDDEN * 2;
        if out_buf.len() < out_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }
        let mut sc = [0u8; 32];
        sc[0..4].copy_from_slice(&n0.to_le_bytes());
        sc[4..8].copy_from_slice(&n1.to_le_bytes());
        sc[8..12].copy_from_slice(&grid_h.to_le_bytes());
        sc[12..16].copy_from_slice(&grid_w.to_le_bytes());
        sc[16..20].copy_from_slice(&n2.to_le_bytes());
        sc[20..24].copy_from_slice(&gh1.to_le_bytes());
        sc[24..28].copy_from_slice(&gw1.to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.vis_scratch_va + mc_vis::SCALARS, &sc)?;
        let dt_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.vit_body], 4_000_000_000)?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + mc_vis::OUT_BF16,
            &mut out_buf[..out_bytes],
        )?;
        Ok((n2, dt_ns))
    }
}
