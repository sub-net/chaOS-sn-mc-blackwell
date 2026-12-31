//! Ring-0 MiniCPM-o 5.5 Audio Encoder (`apm` Whisper-medium + `audio_projection_layer` + `AvgPool1d(5)`)
//! graph recording and execution for [`MiniCpmOEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::pci::MmioRegion;
use inference::minicpmo::kernels::{
    McKernelId, PMcApmAvgPool5Bf16, PMcApmFlashAttn, PMcApmIm2Col1d, PMcApmPosAdd,
    PMcVitBf16ToF32, PMcVitLayerNorm, PMcVitTcGemm, mc_aud,
};

use super::MiniCpmOEngine;

impl MiniCpmOEngine {
    #[inline]
    fn push_apm_ln(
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
                eps: 1e-5, // Whisper nn.LayerNorm default eps
            },
        )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_apm_gemm(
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

    /// Pre-record the 24-layer Whisper-medium Audio Encoder (`apm`) + `audio_projection_layer`
    /// (`Linear(1024->2048) + ReLU + Linear(2048->2048)`) + `AvgPool1d(5, stride=5)` into
    /// `[T_out, 2048]` BF16 tokens, aliasing `vis_scratch_va` (0 MiB extra scratch VRAM).
    pub(super) fn record_apm_body(&mut self) -> Result<GraphSlice, ExecError> {
        let aw = self.aud_weights_va;
        let ascr = self.vis_scratch_va;
        let tmel_ptr = ascr + mc_aud::SCALAR_TMEL;
        let tcnn_ptr = ascr + mc_aud::SCALAR_TCNN;
        let tout_ptr = ascr + mc_aud::SCALAR_TOUT;
        let tiles_mel = mc_aud::MAX_MEL.div_ceil(64);
        let tiles_cnn = mc_aud::MAX_CNN.div_ceil(64);

        let a_start = self.rt.begin_chained_graph_slice();

        // 1. Unpack BF16 log-mel [T_mel, 80] -> F32 in MEL_F32
        self.push_k(
            McKernelId::VitBf16ToF32,
            [mc_aud::MAX_MEL, 1, 1],
            [256, 1, 1],
            &PMcVitBf16ToF32 {
                out: ascr + mc_aud::MEL_F32,
                in_bf16: ascr + mc_aud::MEL_BF16,
                n_rows_ptr: tmel_ptr,
                dim: mc_aud::N_MELS as u32,
                _pad: 0,
            },
        )?;

        // 2. Conv1d(80 -> 1024, k=3, s=1, pad=1) + exact erf GELU
        self.push_k(
            McKernelId::ApmIm2Col1d,
            [mc_aud::MAX_MEL, 1, 1],
            [256, 1, 1],
            &PMcApmIm2Col1d {
                out: ascr + mc_aud::IM2COL1,
                src: ascr + mc_aud::MEL_F32,
                t_in_ptr: tmel_ptr,
                t_out_ptr: tmel_ptr,
                in_ch: mc_aud::N_MELS as u32,
                out_dim: mc_aud::CONV1_K_PAD as u32,
                stride_t: 1,
                _pad: 0,
            },
        )?;
        self.push_apm_gemm(
            ascr + mc_aud::CONV1_OUT,
            aw + mc_aud::W_CONV1_W,
            aw + mc_aud::W_CONV1_B,
            ascr + mc_aud::IM2COL1,
            tmel_ptr,
            tiles_mel,
            mc_aud::HIDDEN as u32,
            mc_aud::CONV1_K_PAD as u32,
            2, // exact erf GELU
            0,
        )?;

        // 3. Conv1d(1024 -> 1024, k=3, s=2, pad=1) + exact erf GELU -> X[T_cnn, 1024]
        self.push_k(
            McKernelId::ApmIm2Col1d,
            [mc_aud::MAX_CNN, 1, 1],
            [256, 1, 1],
            &PMcApmIm2Col1d {
                out: ascr + mc_aud::IM2COL2,
                src: ascr + mc_aud::CONV1_OUT,
                t_in_ptr: tmel_ptr,
                t_out_ptr: tcnn_ptr,
                in_ch: mc_aud::HIDDEN as u32,
                out_dim: mc_aud::CONV2_K as u32,
                stride_t: 2,
                _pad: 0,
            },
        )?;
        self.push_apm_gemm(
            ascr + mc_aud::X,
            aw + mc_aud::W_CONV2_W,
            aw + mc_aud::W_CONV2_B,
            ascr + mc_aud::IM2COL2,
            tcnn_ptr,
            tiles_cnn,
            mc_aud::HIDDEN as u32,
            mc_aud::CONV2_K as u32,
            2, // exact erf GELU
            0,
        )?;

        // 4. Add Whisper sinusoidal/learned 1D embed_positions[:T_cnn]
        self.push_k(
            McKernelId::ApmPosAdd,
            [mc_aud::MAX_CNN, 1, 1],
            [256, 1, 1],
            &PMcApmPosAdd {
                x: ascr + mc_aud::X,
                pos_embed: aw + mc_aud::W_POS_EMBED,
                t_cnn_ptr: tcnn_ptr,
                dim: mc_aud::HIDDEN as u32,
                _pad: 0,
            },
        )?;

        // 5. 24 Whisper-medium Encoder Layers (d=1024, 16 heads x 64, ffn=4096, exact erf GELU, 50-frame block-causal)
        for li in 0..mc_aud::DEPTH {
            let bb = aw + mc_aud::W_BLOCKS_BASE + (li as u64) * mc_aud::BLK_STRIDE;

            self.push_apm_ln(
                ascr + mc_aud::NORM,
                ascr + mc_aud::X,
                bb + mc_aud::BLK_NORM1_W,
                bb + mc_aud::BLK_NORM1_B,
                tcnn_ptr,
                mc_aud::MAX_CNN,
                mc_aud::HIDDEN as u32,
            )?;
            self.push_apm_gemm(
                ascr + mc_aud::BIG,
                bb + mc_aud::BLK_QKV_W,
                bb + mc_aud::BLK_QKV_B,
                ascr + mc_aud::NORM,
                tcnn_ptr,
                tiles_cnn,
                (mc_aud::HIDDEN * 3) as u32,
                mc_aud::HIDDEN as u32,
                0,
                0,
            )?;
            self.push_k(
                McKernelId::ApmFlashAttn,
                [tiles_cnn, mc_aud::HEADS as u32, 1],
                [128, 1, 1],
                &PMcApmFlashAttn {
                    out: ascr + mc_aud::ATTN_OUT,
                    qkv: ascr + mc_aud::BIG,
                    t_cnn_ptr: tcnn_ptr,
                    chunk_size: mc_aud::CHUNK_FRAMES,
                    _pad: 0,
                },
            )?;
            self.push_apm_gemm(
                ascr + mc_aud::X,
                bb + mc_aud::BLK_PROJ_W,
                bb + mc_aud::BLK_PROJ_B,
                ascr + mc_aud::ATTN_OUT,
                tcnn_ptr,
                tiles_cnn,
                mc_aud::HIDDEN as u32,
                mc_aud::HIDDEN as u32,
                0,
                1,
            )?;
            self.push_apm_ln(
                ascr + mc_aud::NORM,
                ascr + mc_aud::X,
                bb + mc_aud::BLK_NORM2_W,
                bb + mc_aud::BLK_NORM2_B,
                tcnn_ptr,
                mc_aud::MAX_CNN,
                mc_aud::HIDDEN as u32,
            )?;
            self.push_apm_gemm(
                ascr + mc_aud::BIG,
                bb + mc_aud::BLK_FC1_W,
                bb + mc_aud::BLK_FC1_B,
                ascr + mc_aud::NORM,
                tcnn_ptr,
                tiles_cnn,
                mc_aud::INTER as u32,
                mc_aud::HIDDEN as u32,
                2, // exact erf GELU
                0,
            )?;
            self.push_apm_gemm(
                ascr + mc_aud::X,
                bb + mc_aud::BLK_FC2_W,
                bb + mc_aud::BLK_FC2_B,
                ascr + mc_aud::BIG,
                tcnn_ptr,
                tiles_cnn,
                mc_aud::HIDDEN as u32,
                mc_aud::INTER as u32,
                0,
                1,
            )?;
        }

        // 6. Final apm.layer_norm(1024, eps=1e-5) -> NORM
        self.push_apm_ln(
            ascr + mc_aud::NORM,
            ascr + mc_aud::X,
            aw + mc_aud::W_FINAL_LN_W,
            aw + mc_aud::W_FINAL_LN_B,
            tcnn_ptr,
            mc_aud::MAX_CNN,
            mc_aud::HIDDEN as u32,
        )?;

        // 7. FIRST audio_projection_layer: Linear(1024->2048) + ReLU -> Linear(2048->2048)
        //    (MUST precede AvgPool1d because ReLU is nonlinear!)
        self.push_apm_gemm(
            ascr + mc_aud::BIG,
            aw + mc_aud::W_PROJ1_W,
            aw + mc_aud::W_PROJ1_B,
            ascr + mc_aud::NORM,
            tcnn_ptr,
            tiles_cnn,
            mc_aud::OUT_HIDDEN as u32,
            mc_aud::HIDDEN as u32,
            4, // ReLU
            0,
        )?;
        // Reuse CONV1_OUT (16 MiB >= 1500 * 2048 * 4 = 12.29 MiB) for proj2 output
        self.push_apm_gemm(
            ascr + mc_aud::CONV1_OUT,
            aw + mc_aud::W_PROJ2_W,
            aw + mc_aud::W_PROJ2_B,
            ascr + mc_aud::BIG,
            tcnn_ptr,
            tiles_cnn,
            mc_aud::OUT_HIDDEN as u32,
            mc_aud::OUT_HIDDEN as u32,
            0,
            0,
        )?;

        // 8. THEN AvgPool1d(kernel=5, stride=5) + F32 -> BF16 pack -> OUT_BF16[T_out, 2048]
        self.push_k(
            McKernelId::ApmAvgPool5Bf16,
            [mc_aud::MAX_OUT, 1, 1],
            [256, 1, 1],
            &PMcApmAvgPool5Bf16 {
                out_bf16: ascr + mc_aud::OUT_BF16,
                in_f32: ascr + mc_aud::CONV1_OUT,
                t_out_ptr: tout_ptr,
                dim: mc_aud::OUT_HIDDEN as u32,
                _pad: 0,
            },
        )?;

        self.rt.end_chained_graph_slice(a_start)
    }

    pub fn upload_aud_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        if !self.aud_enabled
            || self.aud_weights_va == 0
            || vram_off.saturating_add(data.len() as u64) > mc_aud::WEIGHTS_TOTAL_BYTES
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt
            .upload_vram_dma(bar0, bar1, self.aud_weights_va + vram_off, data)
    }

    pub fn stage_aud_mel(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u32,
        data: &[u8],
    ) -> Result<(), ExecError> {
        let max_bytes = (mc_aud::MAX_MEL as usize) * mc_aud::N_MELS * 2;
        if !self.graph_ready
            || !self.aud_enabled
            || (byte_off as usize).saturating_add(data.len()) > max_bytes
        {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + mc_aud::MEL_BF16 + (byte_off as u64),
            data,
        )
    }

    pub fn exec_aud_encode(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        t_mel: u32,
        out_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        if !self.graph_ready || !self.aud_enabled || t_mel < 9 || t_mel > mc_aud::MAX_MEL {
            return Err(ExecError::MissingStaticInfo);
        }
        let t_cnn = (t_mel - 1) / 2 + 1;
        if t_cnn < mc_aud::POOL_STEP || t_cnn > mc_aud::MAX_CNN {
            return Err(ExecError::InvalidArgument);
        }
        let t_out = (t_cnn - mc_aud::POOL_STEP) / mc_aud::POOL_STEP + 1;
        let out_bytes = (t_out as usize) * mc_aud::OUT_HIDDEN * 2;
        if out_buf.len() < out_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }
        let mut sc = [0u8; 16];
        sc[0..4].copy_from_slice(&t_mel.to_le_bytes());
        sc[4..8].copy_from_slice(&t_cnn.to_le_bytes());
        sc[8..12].copy_from_slice(&t_out.to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.vis_scratch_va + mc_aud::SCALARS, &sc)?;
        let dt_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.apm_body], 4_000_000_000)?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.vis_scratch_va + mc_aud::OUT_BF16,
            &mut out_buf[..out_bytes],
        )?;
        Ok((t_out, dt_ns))
    }
}
