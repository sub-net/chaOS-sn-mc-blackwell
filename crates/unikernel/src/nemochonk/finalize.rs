//! Boot quantization, graph compilation, and boot micro-profiling for [`NemoChonkEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::nemochonk::{
    DENSE_INTER, DF_BLOCK_SIZE, DF_NUM_DRAFTS, DSA_QKV_DIM, EXPERT_INTER, EXPERT_LATENT, FFN_DENSE, FFN_MOE, GDP_LAYER_STATE_BYTES, GDP_QKVGBD_DIM, GDP_QKV_GATE_DIM, GDP_STATE_S_OFF, GDP_TOTAL_STATE_BYTES, HIDDEN_SIZE, KERNEL_VERSION, LM_HEAD_GRID, MIXER_DSA, MIXER_GDP, MOE_ROUTER_DOWN_DIM, NC_MAX_ACTIVE_SLOTS, NC_MAX_VERIFY_BATCH, NUM_BLOCKS, NUM_EXPERTS, NUM_GDP_LAYERS, NcDriftGuardCfg, NcKernelId, PNcBootAceGsp, PNcBootDampMask, PNcEmbedLookup, PNcGdpCommitFactors, PNcGdpConvSiluPar, PNcGdpGatedNorm, PNcGdpRecurSnap, PNcGdpRollback, PNcGdpStatePack, PNcGdpWyPrep, PNcGdpWyRecur, PNcLmHeadSample1I8, PNcLmHeadScreen2I8, PNcLmHeadScreen2Top64, PNcMbGdpCommitFactors, PNcMbMtpCtrl, PNcMoeGroupTiles, PNcMoeMxcodeDown, PNcMoeMxcodeUp, PNcMoeMxfp4DownMulti, PNcMoeMxfp4DownTc, PNcMoeMxfp4UpMulti, PNcMoeMxfp4UpTc, PNcMoeRcoDown, PNcMoeRcoUp, PNcMtpCheckAccept, PNcMtpStepCtrl, PNcMxfp4Gemm, PNcPenUpdate, PNcQuantBf16ToMxfp8, PNcQuantI8ToQ2, PNcQuantMxfp4, PNcQuantMxfp8ToNvfp4, PNcQuantXToQ2, PNcTreeCommitAux, VOCAB_SIZE, scratch,
};
use inference::ipc::TEACHER_NUM_SLOTS;

use super::{
    NemoChonkEngine, LinearMode, MTP_H_BYTES, NC_MTP_SLOTS, NcActiveSlot, PostWriteRead,
};

impl NemoChonkEngine {
    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        self.rt.flush_ce()?;
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let w = self.weights_va;
        let s = self.scratch_va;

        // 0. One-shot boot quantization on GPU (<10 ms):
        //    - BF16 32 GDP Q/K/V/Gate (18432 rows) + wo (3072x1536) -> NVFP4 (block-16 UE4M3;
        //      96 Beta/Decay rows stay exact BF16; saves 934 MiB/step & 934 MiB VRAM vs MXFP8!)
        //    - BF16 28 MoE up_proj -> MXFP8
        //    - INT8 lm_head -> MXFP4 draft copy (428 MiB, lossless MTP speedup!)
        {
            self.rt.begin_compute_batch();
            let s_q = self.rt.begin_chained_graph_slice();
            for bi in 0..NUM_BLOCKS {
                let b = &hdr.blocks[bi];
                if b.mixer_kind == MIXER_GDP {
                    let wq_out = self.block_wq_nvfp4[bi];
                    let wq_sc = wq_out + (GDP_QKV_GATE_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
                    self.push_k(
                        NcKernelId::QuantBf16ToNvfp4,
                        [(GDP_QKV_GATE_DIM as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantBf16ToMxfp8 {
                            out_data: wq_out,
                            out_scales: wq_sc,
                            w_bf16: w + b.wq,
                            n_out: GDP_QKV_GATE_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let wo_out = self.block_wo_nvfp4[bi];
                    let wo_sc = wo_out + (HIDDEN_SIZE as u64) * (1536 / 2);
                    self.push_k(
                        NcKernelId::QuantBf16ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantBf16ToMxfp8 {
                            out_data: wo_out,
                            out_scales: wo_sc,
                            w_bf16: w + b.wo,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: 1536,
                        },
                        true,
                    )?;
                } else if b.mixer_kind == MIXER_DSA {
                    let wq_out = self.block_wq_nvfp4[bi];
                    let wq_sc = wq_out + (DSA_QKV_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
                    let wq_src = w + b.wq;
                    let wq_src_sc = wq_src + (DSA_QKV_DIM as u64) * (HIDDEN_SIZE as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(DSA_QKV_DIM as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: wq_out,
                            out_scales: wq_sc,
                            w_mxfp8_data: wq_src,
                            w_mxfp8_scales: wq_src_sc,
                            n_out: DSA_QKV_DIM as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let wo_out = self.block_wo_nvfp4[bi];
                    let wo_sc = wo_out + (HIDDEN_SIZE as u64) * (4096 / 2);
                    let wo_src = w + b.wo;
                    let wo_src_sc = wo_src + (HIDDEN_SIZE as u64) * 4096;
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: wo_out,
                            out_scales: wo_sc,
                            w_mxfp8_data: wo_src,
                            w_mxfp8_scales: wo_src_sc,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: 4096,
                        },
                        true,
                    )?;
                }
                if b.ffn_kind == FFN_DENSE {
                    let w1_out = self.block_ffn_w1_nvfp4[bi];
                    let w1_sc = w1_out + (DENSE_INTER as u64) * ((HIDDEN_SIZE / 2) as u64);
                    let w1_src = w + b.ffn_w1;
                    let w1_src_sc = w1_src + (DENSE_INTER as u64) * (HIDDEN_SIZE as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(DENSE_INTER as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: w1_out,
                            out_scales: w1_sc,
                            w_mxfp8_data: w1_src,
                            w_mxfp8_scales: w1_src_sc,
                            n_out: DENSE_INTER as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let w2_out = self.block_ffn_w2_nvfp4[bi];
                    let w2_sc = w2_out + (HIDDEN_SIZE as u64) * ((DENSE_INTER / 2) as u64);
                    let w2_src = w + b.ffn_w2;
                    let w2_src_sc = w2_src + (HIDDEN_SIZE as u64) * (DENSE_INTER as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: w2_out,
                            out_scales: w2_sc,
                            w_mxfp8_data: w2_src,
                            w_mxfp8_scales: w2_src_sc,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: DENSE_INTER as u32,
                        },
                        true,
                    )?;
                } else if b.ffn_kind == FFN_MOE {
                    let w1_out = self.block_ffn_w1_nvfp4[bi];
                    let w1_sc = w1_out + (EXPERT_INTER as u64) * ((HIDDEN_SIZE / 2) as u64);
                    let w1_src = w + b.ffn_w1;
                    let w1_src_sc = w1_src + (EXPERT_INTER as u64) * (HIDDEN_SIZE as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(EXPERT_INTER as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: w1_out,
                            out_scales: w1_sc,
                            w_mxfp8_data: w1_src,
                            w_mxfp8_scales: w1_src_sc,
                            n_out: EXPERT_INTER as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let w2_out = self.block_ffn_w2_nvfp4[bi];
                    let w2_sc = w2_out + (HIDDEN_SIZE as u64) * ((EXPERT_INTER / 2) as u64);
                    let w2_src = w + b.ffn_w2;
                    let w2_src_sc = w2_src + (HIDDEN_SIZE as u64) * (EXPERT_INTER as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: w2_out,
                            out_scales: w2_sc,
                            w_mxfp8_data: w2_src,
                            w_mxfp8_scales: w2_src_sc,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: EXPERT_INTER as u32,
                        },
                        true,
                    )?;
                    let down_out = self.block_down_nvfp4[bi];
                    let down_sc = down_out + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
                    let down_src = w + b.router_w + (NUM_EXPERTS as u64) * (HIDDEN_SIZE as u64) * 2;
                    self.push_k(
                        NcKernelId::QuantBf16ToNvfp4,
                        [(EXPERT_LATENT as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantBf16ToMxfp8 {
                            out_data: down_out,
                            out_scales: down_sc,
                            w_bf16: down_src,
                            n_out: EXPERT_LATENT as u32,
                            k_in: HIDDEN_SIZE as u32,
                        },
                        true,
                    )?;
                    let up_out = self.block_up_nvfp4[bi];
                    let up_sc = up_out + (HIDDEN_SIZE as u64) * ((EXPERT_LATENT / 2) as u64);
                    self.push_k(
                        NcKernelId::QuantBf16ToNvfp4,
                        [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantBf16ToMxfp8 {
                            out_data: up_out,
                            out_scales: up_sc,
                            w_bf16: w + b.up_proj,
                            n_out: HIDDEN_SIZE as u32,
                            k_in: EXPERT_LATENT as u32,
                        },
                        true,
                    )?;
                }
            }
            if self.mtp_enabled {
                let mtp = &hdr.mtp;
                let mtp_specs: [(u64, u64, u32, u32); 5] = [
                    (self.mtp_linear_nvfp4, w + mtp.mtp_linear, HIDDEN_SIZE as u32, (2 * HIDDEN_SIZE) as u32),
                    (self.mtp_wqkv_nvfp4, w + mtp.w_qkv, DSA_QKV_DIM as u32, HIDDEN_SIZE as u32),
                    (self.mtp_wo_nvfp4, w + mtp.wo, HIDDEN_SIZE as u32, 4096),
                    (self.mtp_w1_nvfp4, w + mtp.shared_w1, EXPERT_INTER as u32, HIDDEN_SIZE as u32),
                    (self.mtp_w2_nvfp4, w + mtp.shared_w2, HIDDEN_SIZE as u32, EXPERT_INTER as u32),
                ];
                for &(dst, src, n_out, k_in) in &mtp_specs {
                    let dst_sc = dst + (n_out as u64) * ((k_in / 2) as u64);
                    let src_sc = src + (n_out as u64) * (k_in as u64);
                    self.push_k(
                        NcKernelId::QuantMxfp8ToNvfp4,
                        [n_out.div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                        [256, 1, 1],
                        &PNcQuantMxfp8ToNvfp4 {
                            out_data: dst,
                            out_scales: dst_sc,
                            w_mxfp8_data: src,
                            w_mxfp8_scales: src_sc,
                            n_out,
                            k_in,
                        },
                        true,
                    )?;
                }
                let mtp_down_sc = self.mtp_down_nvfp4 + (EXPERT_LATENT as u64) * ((HIDDEN_SIZE / 2) as u64);
                let mtp_down_src = w + mtp.w_router_down + (NUM_EXPERTS as u64) * (HIDDEN_SIZE as u64) * 2;
                self.push_k(
                    NcKernelId::QuantBf16ToNvfp4,
                    [(EXPERT_LATENT as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                    [256, 1, 1],
                    &PNcQuantBf16ToMxfp8 {
                        out_data: self.mtp_down_nvfp4,
                        out_scales: mtp_down_sc,
                        w_bf16: mtp_down_src,
                        n_out: EXPERT_LATENT as u32,
                        k_in: HIDDEN_SIZE as u32,
                    },
                    true,
                )?;
                let mtp_up_sc = self.mtp_up_nvfp4 + (HIDDEN_SIZE as u64) * ((EXPERT_LATENT / 2) as u64);
                self.push_k(
                    NcKernelId::QuantBf16ToNvfp4,
                    [(HIDDEN_SIZE as u32).div_ceil(8).min(LM_HEAD_GRID), 1, 1],
                    [256, 1, 1],
                    &PNcQuantBf16ToMxfp8 {
                        out_data: self.mtp_up_nvfp4,
                        out_scales: mtp_up_sc,
                        w_bf16: w + mtp.up_proj,
                        n_out: HIDDEN_SIZE as u32,
                        k_in: EXPERT_LATENT as u32,
                    },
                    true,
                )?;
            }
            if self.lm_head_q2_va != 0 {
                let lm_head_i8 = w + hdr.lm_head_off;
                let lm_head_scales = lm_head_i8 + ((VOCAB_SIZE as u64) * (HIDDEN_SIZE as u64));
                self.push_k(
                    NcKernelId::QuantI8ToQ2,
                    [4096, 1, 1],
                    [192, 1, 1],
                    &PNcQuantI8ToQ2 {
                        wq_out: self.lm_head_q2_va,
                        sc_out: self.lm_head_q2_scales_va,
                        lm_head_i8,
                        lm_head_scales,
                        q2_perm: self.lm_head_q2_perm_va,
                        init_ident: 1,
                        _pad: 0,
                    },
                    true,
                )?;
            }
            // Calibration-free ACE Global Spectral Proxy (28 MoE) + DAMP Decay Head Mask (32 GDP)
            let mut moe_idx = 0usize;
            for bi in 0..NUM_BLOCKS {
                let b = &hdr.blocks[bi];
                if b.ffn_kind == FFN_MOE && !hdr.has_rco_experts() && !hdr.has_mxcode_experts() {
                    let gsp_va = self.scratch_va + scratch::ACE_GSP_TABLE + (moe_idx as u64) * 2048;
                    self.block_ace_gsp[bi] = gsp_va;
                    moe_idx += 1;
                    self.push_k(
                        NcKernelId::BootAceGsp,
                        [NUM_EXPERTS as u32, 1, 1],
                        [128, 1, 1],
                        &PNcBootAceGsp {
                            gsp_out: gsp_va,
                            experts_base: w + b.experts_off,
                        },
                        true,
                    )?;
                }
                if b.mixer_kind == MIXER_GDP {
                    self.push_k(
                        NcKernelId::BootDampMask,
                        [1, 1, 1],
                        [32, 1, 1],
                        &PNcBootDampMask {
                            damp_slot_out: self.scratch_va + scratch::DAMP_SLOT_TABLE,
                            a_log: w + b.a_log,
                            dt_bias: w + b.dt_bias,
                            layer_idx: b.mixer_idx,
                            _pad: 0,
                        },
                        true,
                    )?;
                }
            }
            let q_slice = self.rt.end_chained_graph_slice(s_q)?;
            self.rt.sync_graphs_to_vram(bar0, bar1)?;
            let q_ns = self
                .rt
                .submit_slices_and_wait(bar0, bar1, &[q_slice], 4_000_000_000)?;
            // Initialize HybridSpec/ACE/TreeWY control scalars (exact K=10 & default linear chain)
            self.rt.memset_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_MTP_CONF,
                404,
                0,
            )?;
            let mut tree_init = [0u8; 96];
            for i in 0..8usize {
                let par: i32 = if i == 0 { -1 } else { (i - 1) as i32 };
                let anc: u32 = (1u32 << (i + 1)) - 1;
                let wp: u32 = i as u32;
                tree_init[i * 4..i * 4 + 4].copy_from_slice(&par.to_le_bytes());
                tree_init[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&anc.to_le_bytes());
                tree_init[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&wp.to_le_bytes());
            }
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_TREE_PARENT,
                &tree_init,
            )?;
            kprintln!(
                "[nc]   boot-quant NVFP4 (32 GDP + 12 Dense + 28 MoE shared + 5 MTP) + MXFP8 (28 MoE up) + Q2 (lm_head proxy) + ACE GSP ({} MoE) + DAMP (32 GDP) in {}us",
                moe_idx,
                q_ns / 1000
            );
        }

        // 0b. Zero-permanent-QMD boot sub-stage micro-profiler (1 GDP+Dense, 1 GDP+MoE, 1 DSA+MoE block)
        {
            let bi_gdp_dense = (0..NUM_BLOCKS)
                .find(|&i| hdr.blocks[i].mixer_kind == MIXER_GDP && hdr.blocks[i].ffn_kind == FFN_DENSE)
                .unwrap_or(0);
            let bi_gdp_moe = (0..NUM_BLOCKS)
                .find(|&i| hdr.blocks[i].mixer_kind == MIXER_GDP && hdr.blocks[i].ffn_kind == FFN_MOE)
                .unwrap_or(4);
            let bi_dsa_moe = (0..NUM_BLOCKS)
                .find(|&i| hdr.blocks[i].mixer_kind == MIXER_DSA && hdr.blocks[i].ffn_kind == FFN_MOE)
                .unwrap_or(7);
            let pf_b = (self.pf_max_batch as u32).min(1024);
            self.rt.begin_compute_batch();
            let s0 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_gdp_dense, LinearMode::Decode1, false, false, false, 1, false, PostWriteRead::None)?;
            let p_d1_gd = self.end_pdl_slice(s0)?;
            let s1 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_gdp_moe, LinearMode::Decode1, false, false, false, 1, false, PostWriteRead::None)?;
            let p_d1_gm = self.end_pdl_slice(s1)?;
            let s2 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_dsa_moe, LinearMode::Decode1, false, false, false, 1, false, PostWriteRead::None)?;
            let p_d1_dm = self.end_pdl_slice(s2)?;
            let s3 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_gdp_moe, LinearMode::Multi4, false, self.mtp_enabled, false, 4, false, PostWriteRead::None)?;
            let p_v4_gm = self.end_pdl_slice(s3)?;
            let s4 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_dsa_moe, LinearMode::Multi4, false, self.mtp_enabled, false, 4, false, PostWriteRead::None)?;
            let p_v4_dm = self.end_pdl_slice(s4)?;
            let s5 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_gdp_moe, LinearMode::Gemm, false, false, false, pf_b, false, PostWriteRead::None)?;
            let p_pf_gm = self.end_pdl_slice(s5)?;
            let s6 = self.begin_pdl_slice();
            self.record_block(&hdr, bi_dsa_moe, LinearMode::Gemm, false, false, false, pf_b, false, PostWriteRead::None)?;
            let p_pf_dm = self.end_pdl_slice(s6)?;
            let b_gm = &hdr.blocks[bi_gdp_moe];
            let st_gm = self.gdp_slots_va + (b_gm.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
            let sn_gm = self.gdp_snap_va + (b_gm.mixer_idx as u64) * GDP_LAYER_STATE_BYTES;
            // Sub-kernel micro-breakdown for ver4 (B=4) and pf128 (B=128) on bi_gdp_moe:
            // Time `wq_m4` (actual Multi4 dispatch = Nvfp4Gemm BN=64) BEFORE `wq_n32` (legacy Nvfp4GemmN32)
            // so `wq_m4` has zero L2 warm-up advantage over `wq_n32`!
            let k0 = self.begin_pdl_slice();
            self.push_nvfp4_linear(LinearMode::Multi4, 4, s + scratch::MIX_QKVGBD, s + scratch::X_BUF, self.block_wq_nvfp4[bi_gdp_moe], GDP_QKV_GATE_DIM as u32, HIDDEN_SIZE as u32, GDP_QKVGBD_DIM as u32, true, true)?;
            let p_v4_wq_m4 = self.end_pdl_slice(k0)?;
            let k1 = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantNvfp4,
                [(HIDDEN_SIZE as u32).div_ceil(128), 4, 1],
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
            let wq_base = self.block_wq_nvfp4[bi_gdp_moe];
            let wq_scales = wq_base + (GDP_QKV_GATE_DIM as u64) * ((HIDDEN_SIZE / 2) as u64);
            self.push_k(
                NcKernelId::Nvfp4GemmN32,
                [(GDP_QKV_GATE_DIM as u32).div_ceil(32), 1, 1],
                [128, 1, 1],
                &PNcMxfp4Gemm {
                    out: s + scratch::MIX_QKVGBD,
                    x_data: s + scratch::X_MXFP4_DATA,
                    x_scales: s + scratch::X_MXFP4_SCALES,
                    w_data: wq_base,
                    w_scales: wq_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    n_out: GDP_QKV_GATE_DIM as u32,
                    k_in: HIDDEN_SIZE as u32,
                    out_stride: GDP_QKVGBD_DIM as u32,
                    _pad: 0,
                },
                true,
            )?;
            let p_v4_wq_n32 = self.end_pdl_slice(k1)?;
            let k2 = self.begin_pdl_slice();
            self.push_k(NcKernelId::GdpRecurSnap, [8, 24, 1], [256, 1, 1], &PNcGdpRecurSnap {
                y: s + scratch::MIX_Y, qkvgbd: s + scratch::MIX_QKVGBD,
                conv_q_w: w + b_gm.q_conv1d, conv_k_w: w + b_gm.k_conv1d, conv_v_w: w + b_gm.v_conv1d,
                a_log: w + b_gm.a_log, dt_bias: w + b_gm.dt_bias,
                state_base: st_gm, snap_base: sn_gm, snap_stride: GDP_TOTAL_STATE_BYTES,
                batch_ptr: s + scratch::SCALAR_BATCH, tree_parent_ptr: 0,
            }, true)?;
            self.push_k(NcKernelId::GdpGatedNorm, [24, 4, 1], [32, 1, 1], &PNcGdpGatedNorm {
                y: s + scratch::MIX_Y, o_norm: w + b_gm.o_norm, batch_ptr: s + scratch::SCALAR_BATCH,
                out_q_data: 0, out_q_scales: 0,
            }, true)?;
            let p_v4_gdp = self.end_pdl_slice(k2)?;
            let k3 = self.begin_pdl_slice();
            let max_t4: u32 = 42;
            if hdr.has_rco_experts() {
                let up_k = NcKernelId::moe_rco_up_m8(b_gm.w1_rco_qtype()).unwrap_or(NcKernelId::MoeRcoUpM8Iq3Xxs);
                let dn_k = NcKernelId::moe_rco_down_m8(b_gm.w2_rco_qtype()).unwrap_or(NcKernelId::MoeRcoDownM8Iq3Xxs);
                self.push_k(NcKernelId::MoeGroupTiles, [1, 1, 1], [512, 1, 1], &PNcMoeGroupTiles {
                    top_ids: s + scratch::TOP_IDS, csr_offsets: s + scratch::CSR_OFFSETS, csr_tok: s + scratch::CSR_TOK,
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, batch_ptr: s + scratch::SCALAR_BATCH,
                    top_weights: 0, coprune_cfg_ptr: 0, anchor_mask: 0, _pad: 0,
                }, true)?;
                self.push_k(up_k, [32, max_t4, 1], [128, 1, 1], &PNcMoeRcoUp {
                    mid_bf16: s + scratch::MOE_MID_BF16, x_in: s + scratch::ROUTER_DOWN,
                    experts_base: w + b_gm.experts_off, tables_fp16: w + hdr.rco_tables_off(),
                    csr_tok: s + scratch::CSR_TOK, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, expert_stride: b_gm.rco_expert_stride(),
                    x_stride: MOE_ROUTER_DOWN_DIM as u32, x_col_off: NUM_EXPERTS as u32,
                    qtype: b_gm.w1_rco_qtype() as u32, _pad: 0,
                }, true)?;
                self.push_k(dn_k, [24, max_t4, 1], [128, 1, 1], &PNcMoeRcoDown {
                    partial_out: s + scratch::MOE_PARTIAL, mid_bf16: s + scratch::MOE_MID_BF16,
                    experts_base: w + b_gm.experts_off, tables_fp16: w + hdr.rco_tables_off(),
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META,
                    tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                    expert_stride: b_gm.rco_expert_stride(), w2_off: b_gm.rco_w1_bytes(),
                    qtype: b_gm.w2_rco_qtype() as u32, _pad: 0,
                }, true)?;
            } else if hdr.has_mxcode_experts() {
                let exp_stride = b_gm.mxcode_expert_stride();
                self.push_k(NcKernelId::QuantMxfp4, [(EXPERT_LATENT as u32).div_ceil(128), 4, 1], [128, 1, 1], &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA, out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::ROUTER_DOWN, batch_ptr: s + scratch::SCALAR_BATCH,
                    k_in: EXPERT_LATENT as u32, x_stride: MOE_ROUTER_DOWN_DIM as u32, x_col_off: NUM_EXPERTS as u32, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeGroupTiles, [1, 1, 1], [512, 1, 1], &PNcMoeGroupTiles {
                    top_ids: s + scratch::TOP_IDS, csr_offsets: s + scratch::CSR_OFFSETS, csr_tok: s + scratch::CSR_TOK,
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, batch_ptr: s + scratch::SCALAR_BATCH,
                    top_weights: 0, coprune_cfg_ptr: 0, anchor_mask: 0, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeMxcodeUpTcM8, [(EXPERT_INTER as u32) / 64, max_t4, 1], [128, 1, 1], &PNcMoeMxcodeUp {
                    out_data: s + scratch::MOE_MID_MXFP4, out_scales: s + scratch::MOE_MID_SCALES,
                    x_data: s + scratch::X_MXFP4_DATA, x_scales: s + scratch::X_MXFP4_SCALES,
                    experts_base: w + b_gm.experts_off, csr_tok: s + scratch::CSR_TOK, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                    expert_stride: exp_stride, cfg: b_gm.w1_mxcode_cfg() as u32, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeMxcodeDownTcM8, [(EXPERT_LATENT as u32) / 32, max_t4, 1], [64, 1, 1], &PNcMoeMxcodeDown {
                    partial_out: s + scratch::MOE_PARTIAL, mid_data: s + scratch::MOE_MID_MXFP4, mid_scales: s + scratch::MOE_MID_SCALES,
                    experts_base: w + b_gm.experts_off, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                    expert_stride: exp_stride, w2_off: b_gm.mxcode_w1_bytes(), cfg: b_gm.w2_mxcode_cfg() as u32, _pad: 0,
                }, true)?;
            } else {
                self.push_k(NcKernelId::QuantMxfp4, [(EXPERT_LATENT as u32).div_ceil(128), 4, 1], [128, 1, 1], &PNcQuantMxfp4 {
                    out_data: s + scratch::X_MXFP4_DATA, out_scales: s + scratch::X_MXFP4_SCALES,
                    x: s + scratch::ROUTER_DOWN, batch_ptr: s + scratch::SCALAR_BATCH,
                    k_in: EXPERT_LATENT as u32, x_stride: MOE_ROUTER_DOWN_DIM as u32, x_col_off: NUM_EXPERTS as u32, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeGroupTiles, [1, 1, 1], [512, 1, 1], &PNcMoeGroupTiles {
                    top_ids: s + scratch::TOP_IDS, csr_offsets: s + scratch::CSR_OFFSETS, csr_tok: s + scratch::CSR_TOK,
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, batch_ptr: s + scratch::SCALAR_BATCH,
                    top_weights: 0, coprune_cfg_ptr: 0, anchor_mask: 0, _pad: 0,
                }, true)?;
                self.push_k(NcKernelId::MoeMxfp4UpTcM8, [(EXPERT_INTER as u32) / 64, max_t4, 1], [128, 1, 1], &PNcMoeMxfp4UpTc {
                    out_data: s + scratch::MOE_MID_MXFP4, out_scales: s + scratch::MOE_MID_SCALES,
                    x_data: s + scratch::X_MXFP4_DATA, x_scales: s + scratch::X_MXFP4_SCALES,
                    experts_base: w + b_gm.experts_off, csr_tok: s + scratch::CSR_TOK, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                }, true)?;
                self.push_k(NcKernelId::MoeMxfp4DownTcM8, [(EXPERT_LATENT as u32) / 32, max_t4, 1], [64, 1, 1], &PNcMoeMxfp4DownTc {
                    partial_out: s + scratch::MOE_PARTIAL, mid_data: s + scratch::MOE_MID_MXFP4, mid_scales: s + scratch::MOE_MID_SCALES,
                    experts_base: w + b_gm.experts_off, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                }, true)?;
            }
            let p_v4_moe_tc = self.end_pdl_slice(k3)?;
            let k4 = self.begin_pdl_slice();
            self.push_k(NcKernelId::MoeGroupTiles, [1, 1, 1], [512, 1, 1], &PNcMoeGroupTiles {
                top_ids: s + scratch::TOP_IDS, csr_offsets: s + scratch::CSR_OFFSETS, csr_tok: s + scratch::CSR_TOK,
                csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                num_tiles: s + scratch::CSR_NUM_TILES, batch_ptr: s + scratch::SCALAR_BATCH,
                top_weights: 0, coprune_cfg_ptr: 0, anchor_mask: 0, _pad: 0,
            }, true)?;
            if !hdr.has_rco_experts() && !hdr.has_mxcode_experts() {
                self.push_k(NcKernelId::MoeMxfp4UpMulti, [16, max_t4, 1], [256, 1, 1], &PNcMoeMxfp4UpMulti {
                    mid_bf16: s + scratch::MOE_MID_BF16, x_in: s + scratch::ROUTER_DOWN,
                    experts_base: w + b_gm.experts_off, top_ids: s + scratch::TOP_IDS,
                    csr_tok: s + scratch::CSR_TOK, csr_dst: s + scratch::CSR_DST,
                    tile_meta: s + scratch::CSR_TILE_META, tile_off: s + scratch::CSR_TILE_OFF,
                    num_tiles: s + scratch::CSR_NUM_TILES, x_stride: MOE_ROUTER_DOWN_DIM as u32, x_col_off: NUM_EXPERTS as u32,
                }, true)?;
                self.push_k(NcKernelId::MoeMxfp4DownMulti, [12, max_t4, 1], [256, 1, 1], &PNcMoeMxfp4DownMulti {
                    partial_out: s + scratch::MOE_PARTIAL, mid_bf16: s + scratch::MOE_MID_BF16,
                    experts_base: w + b_gm.experts_off, top_ids: s + scratch::TOP_IDS,
                    csr_dst: s + scratch::CSR_DST, tile_meta: s + scratch::CSR_TILE_META,
                    tile_off: s + scratch::CSR_TILE_OFF, num_tiles: s + scratch::CSR_NUM_TILES,
                }, true)?;
            }
            let p_v4_moe_mu = self.end_pdl_slice(k4)?;
            let k5 = self.begin_pdl_slice();
            self.push_nvfp4_linear(LinearMode::Gemm, pf_b, s + scratch::MIX_QKVGBD, s + scratch::X_BUF, self.block_wq_nvfp4[bi_gdp_moe], GDP_QKV_GATE_DIM as u32, HIDDEN_SIZE as u32, GDP_QKVGBD_DIM as u32, true, true)?;
            let p_pf_wq = self.end_pdl_slice(k5)?;
            let k6 = self.begin_pdl_slice();
            self.push_k(NcKernelId::GdpConvSiluPar, [168, pf_b.div_ceil(8), 1], [32, 1, 1], &PNcGdpConvSiluPar {
                out_qkvgbd: s + scratch::IDX_SCORES, in_qkvgbd: s + scratch::MIX_QKVGBD,
                conv_q_w: w + b_gm.q_conv1d, conv_k_w: w + b_gm.k_conv1d, conv_v_w: w + b_gm.v_conv1d,
                a_log: w + b_gm.a_log, dt_bias: w + b_gm.dt_bias,
                state_base: st_gm, active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT,
                slot_stride: GDP_TOTAL_STATE_BYTES, batch_ptr: s + scratch::SCALAR_BATCH,
            }, true)?;
            let p_pf_conv = self.end_pdl_slice(k6)?;
            let k7 = self.begin_pdl_slice();
            self.push_k(NcKernelId::GdpWyPrep, [pf_b.div_ceil(16), 24, 1], [256, 1, 1], &PNcGdpWyPrep {
                wy_buf: s + scratch::WY_SCRATCH, qkvgbd: s + scratch::IDX_SCORES,
                batch_ptr: s + scratch::SCALAR_BATCH,
            }, true)?;
            self.push_k(NcKernelId::GdpWyRecur, [4, 24, 1], [128, 1, 1], &PNcGdpWyRecur {
                y: s + scratch::MIX_Y, wy_buf: s + scratch::WY_SCRATCH, state_s: st_gm + GDP_STATE_S_OFF,
                active_slot_ptr: s + scratch::SCALAR_ACTIVE_SLOT, slot_stride: GDP_TOTAL_STATE_BYTES,
                batch_ptr: s + scratch::SCALAR_BATCH,
            }, true)?;
            let p_pf_rec = self.end_pdl_slice(k7)?;
            self.rt.sync_graphs_to_vram(bar0, bar1)?;
            self.write_solo_scalars(bar0, bar1, 0, 0, 1)?;
            let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[p_d1_gm], 1_000_000_000)?;
            let d1_gd = self.rt.submit_slices_and_wait(bar0, bar1, &[p_d1_gd], 1_000_000_000)? / 1000;
            let d1_gm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_d1_gm], 1_000_000_000)? / 1000;
            let d1_dm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_d1_dm], 1_000_000_000)? / 1000;
            self.write_ver_scalars(bar0, bar1, 0, 4)?;
            let v4_gm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_gm], 1_000_000_000)? / 1000;
            let v4_dm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_dm], 1_000_000_000)? / 1000;
            let v4_wq_m4 = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_wq_m4], 1_000_000_000)? / 1000;
            let v4_wq_n32 = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_wq_n32], 1_000_000_000)? / 1000;
            let v4_gdp = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_gdp], 1_000_000_000)? / 1000;
            let v4_moe_tc = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_moe_tc], 1_000_000_000)? / 1000;
            let v4_moe_mu = self.rt.submit_slices_and_wait(bar0, bar1, &[p_v4_moe_mu], 1_000_000_000)? / 1000;
            self.write_solo_scalars(bar0, bar1, 0, 0, pf_b)?;
            let pf_gm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_gm], 1_000_000_000)? / 1000;
            let pf_dm = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_dm], 1_000_000_000)? / 1000;
            let pf_wq = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_wq], 1_000_000_000)? / 1000;
            let pf_conv = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_conv], 1_000_000_000)? / 1000;
            let pf_rec = self.rt.submit_slices_and_wait(bar0, bar1, &[p_pf_rec], 1_000_000_000)? / 1000;
            kprintln!(
                "[nc]   stage-profile (1 blk): dec1[gdp+dense={}us gdp+moe={}us dsa+moe={}us] | ver4[gdp+moe={}us dsa+moe={}us] | pf{}[gdp+moe={}us dsa+moe={}us]",
                d1_gd, d1_gm, d1_dm, v4_gm, v4_dm, pf_b, pf_gm, pf_dm
            );
            kprintln!(
                "[nc]   micro-profile (gdp+moe): ver4[wq_m4={}us wq_n32={}us gdp={}us moe_tc={}us moe_multi={}us] | pf{}[wq={}us conv={}us recur={}us]",
                v4_wq_m4, v4_wq_n32, v4_gdp, v4_moe_tc, v4_moe_mu, pf_b, pf_wq, pf_conv, pf_rec
            );
        }

        self.rt.begin_compute_batch();
        self.recorded_qmds = 0;

        // 1. Solo decode body (B = 1, any active slot; persistent matvecs)
        self.decode_body = self.record_body(hdr, LinearMode::Decode1, false, false, true, 1)?;

        // 2. Unified dense + sparse batched prefill body (B <= pf_max_batch, Tensor Core GEMM)
        self.prefill_body = self.record_body(
            hdr,
            LinearMode::Gemm,
            false,
            false,
            true,
            self.pf_max_batch as u32,
        )?;

        // 3. Multi-slot continuous-batching decode bodies:
        //    - `mb_decode_body` (`Multi4`, B <= 4): 4-token-shared persistent matvecs
        //    - `mb_decode_gemm_body` (`Gemm`, B = 5..8): Tensor Core QMMA/OMMA reads weights ONCE!
        let mb_max = self.num_active_slots as u32;
        self.mb_decode_body = self.record_body(hdr, LinearMode::Multi4, true, false, false, mb_max)?;
        if mb_max >= 5 {
            self.mb_decode_gemm_body =
                self.record_body(hdr, LinearMode::Gemm, true, false, false, mb_max)?;
        }

        // 3b. Indirect-pointer DAMP mixed-precision (FP16+FP8) GDP prefix state pack / unpack slices
        {
            let sp = self.rt.begin_chained_graph_slice();
            self.push_k(
                NcKernelId::GdpStatePackFp8,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PNcGdpStatePack {
                    dst_va_ptr: s + scratch::SCALAR_GDP_PACK_DST,
                    src_va_ptr: s + scratch::SCALAR_GDP_PACK_SRC,
                    damp_slot_ptr: s + scratch::DAMP_SLOT_TABLE,
                },
                true,
            )?;
            self.gdp_pack_fp8_slice = self.rt.end_chained_graph_slice(sp)?;

            let su = self.rt.begin_chained_graph_slice();
            self.push_k(
                NcKernelId::GdpStateUnpackFp8,
                [LM_HEAD_GRID, 1, 1],
                [256, 1, 1],
                &PNcGdpStatePack {
                    dst_va_ptr: s + scratch::SCALAR_GDP_PACK_DST,
                    src_va_ptr: s + scratch::SCALAR_GDP_PACK_SRC,
                    damp_slot_ptr: s + scratch::DAMP_SLOT_TABLE,
                },
                true,
            )?;
            self.gdp_unpack_fp8_slice = self.rt.end_chained_graph_slice(su)?;
        }

        // 4. Speculative verify bodies:
        //    - `verify4_body` (`B <= 4`): 4-token-shared persistent matvecs (hot path for MTP depth-3!)
        //    - `verify_body` (`B <= 16`): Tensor Core GEMM (for DFlash-2 & host suffix/grammar drafts)
        if self.mtp_enabled || self.df_enabled || self.dash_enabled {
            self.verify_body = self.record_body(
                hdr,
                LinearMode::Gemm,
                false,
                true,
                true,
                NC_MAX_VERIFY_BATCH as u32,
            )?;
        }
        if self.df_enabled {
            self.df_commit_pf_slice =
                self.record_df_commit(hdr, self.pf_max_batch as u32, false)?;
            self.df_commit_ver_slice =
                self.record_df_commit(hdr, NC_MAX_VERIFY_BATCH as u32, true)?;
            if self.embed_va != 0 {
                self.df_draft_slice = self.record_df_draft(hdr)?;
                self.df_post_slice = self.record_df_post()?;
            }
        }
        if self.dash_enabled && self.embed_va != 0 {
            self.dash_draft_slice = self.record_dash_draft(hdr)?;
            if self.df_post_slice.pb_bytes == 0 {
                self.df_post_slice = self.record_df_post()?;
            }
        }
        if self.mtp_enabled {
            self.verify4_body = self.record_body(hdr, LinearMode::Multi4, false, true, false, 4)?;
            self.verify8_body = self.record_body(hdr, LinearMode::Multi4, false, true, false, 8)?;
            self.mb_verify_body =
                self.record_body(hdr, LinearMode::Multi4, true, true, false, 8)?;
            self.mb_verify16_body = self.record_body(
                hdr,
                LinearMode::Gemm,
                true,
                true,
                false,
                NC_MAX_VERIFY_BATCH as u32,
            )?;
            self.mtp_draft_body = self.record_mtp_draft(hdr)?;
            self.mb_mtp_draft_body = self.record_mb_mtp_draft(hdr)?;
            self.mtp_sync_body = self.record_mtp_sync(hdr, self.pf_max_batch as u32)?;
            self.mtp_sync_small = self.record_mtp_sync(hdr, 8)?;

            if self.embed_va != 0 {
                let eb = (HIDDEN_SIZE * 2) as u64;
                // prep0: EmbedLookup(DRAFT_IDS[0] -> MTP_EMBED_IN, EMBED_BF16[0])
                let sp0 = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::EmbedLookup,
                    [3, 1, 1],
                    [256, 1, 1],
                    &PNcEmbedLookup {
                        dst0: s + scratch::MTP_EMBED_IN,
                        dst1: s + scratch::EMBED_BF16,
                        embed_table: self.embed_va,
                        tok_id_ptr: s + scratch::SCALAR_DRAFT_IDS,
                        vocab_size: VOCAB_SIZE as u32,
                        _pad: 0,
                    },
                    true,
                )?;
                self.mtp_prep0 = self.end_pdl_slice(sp0)?;

                // pld_embed_stage4 / pld_embed_stage8: parallel EmbedLookup(DRAFT_IDS[0..k] -> EMBED_BF16[0..k])
                for &(cnt, is8) in &[(4usize, false), (8usize, true)] {
                    let sp = self.begin_pdl_slice();
                    for r in 0..cnt {
                        self.push_k(
                            NcKernelId::EmbedLookup,
                            [3, 1, 1],
                            [256, 1, 1],
                            &PNcEmbedLookup {
                                dst0: s + scratch::EMBED_BF16 + (r as u64) * eb,
                                dst1: 0,
                                embed_table: self.embed_va,
                                tok_id_ptr: s + scratch::SCALAR_DRAFT_IDS + (r as u64) * 4,
                                vocab_size: VOCAB_SIZE as u32,
                                _pad: 0,
                            },
                            r + 1 == cnt,
                        )?;
                    }
                    let sl = self.end_pdl_slice(sp)?;
                    if is8 {
                        self.pld_embed_stage8 = sl;
                    } else {
                        self.pld_embed_stage4 = sl;
                    }
                }

                // prep_cont[s] (s = 0..6): MtpStepCtrl(s, 0) -> EmbedLookup(DRAFT_IDS[s+1] -> MTP_EMBED_IN, EMBED_BF16[s+1])
                for s_idx in 0..6usize {
                    let sp = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MtpStepCtrl,
                        [1, 1, 1],
                        [32, 1, 1],
                        &PNcMtpStepCtrl {
                            scalars_base: s + scratch::SCALARS,
                            step_idx: s_idx as u32,
                            target_depth: 0,
                        },
                        true,
                    )?;
                    self.push_k(
                        NcKernelId::EmbedLookup,
                        [3, 1, 1],
                        [256, 1, 1],
                        &PNcEmbedLookup {
                            dst0: s + scratch::MTP_EMBED_IN,
                            dst1: s + scratch::EMBED_BF16 + ((s_idx as u64) + 1) * eb,
                            embed_table: self.embed_va,
                            tok_id_ptr: s + scratch::SCALAR_DRAFT_IDS + ((s_idx as u64) + 1) * 4,
                            vocab_size: VOCAB_SIZE as u32,
                            _pad: 0,
                        },
                        true,
                    )?;
                    self.mtp_prep_cont[s_idx] = self.end_pdl_slice(sp)?;
                }

                // prep_fin[di] & post_check[di] for depths [3, 4, 6, 8]:
                let depths: [u32; 4] = [3, 4, 6, 8];
                for (di, &depth) in depths.iter().enumerate() {
                    let last_step = depth - 2;
                    let spf = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MtpStepCtrl,
                        [1, 1, 1],
                        [32, 1, 1],
                        &PNcMtpStepCtrl {
                            scalars_base: s + scratch::SCALARS,
                            step_idx: last_step,
                            target_depth: depth,
                        },
                        true,
                    )?;
                    // Re-gather EMBED_BF16[2..depth] in parallel so Multi-Leaf Free TreeWY
                    // replacements on any slot >= 2 always have exact embeddings (< 1 us)!
                    for r in 2..(depth as usize) {
                        self.push_k(
                            NcKernelId::EmbedLookup,
                            [3, 1, 1],
                            [256, 1, 1],
                            &PNcEmbedLookup {
                                dst0: s + scratch::EMBED_BF16 + (r as u64) * eb,
                                dst1: 0,
                                embed_table: self.embed_va,
                                tok_id_ptr: s + scratch::SCALAR_DRAFT_IDS + (r as u64) * 4,
                                vocab_size: VOCAB_SIZE as u32,
                                _pad: 0,
                            },
                            r + 1 == (depth as usize),
                        )?;
                    }
                    self.mtp_prep_fin[di] = self.end_pdl_slice(spf)?;

                    let spc = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MtpCheckAccept,
                        [1, 1, 1],
                        [32, 1, 1],
                        &PNcMtpCheckAccept {
                            scalars_base: s + scratch::SCALARS,
                            target_depth: depth,
                            _pad: 0,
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
                            accept_ptr: s + scratch::SCALAR_ACCEPT,
                            layer_stride: GDP_LAYER_STATE_BYTES,
                            snap_stride: GDP_TOTAL_STATE_BYTES,
                            win_path_ptr: s + scratch::SCALAR_WIN_PATH,
                        },
                        true,
                    )?;
                    self.push_k(
                        NcKernelId::TreeCommitAux,
                        [1, 1, 1],
                        [256, 1, 1],
                        &PNcTreeCommitAux {
                            dsa_slot0_base: self.active_dsa_va(0),
                            dsa_layer_stride: self.dsa_layer_stride,
                            dsa_layer_kv_bytes: self.dsa_layer_kv_bytes,
                            dsa_layer_ik_bytes: self.dsa_layer_ik_bytes,
                            embed_bf16: s + scratch::EMBED_BF16,
                            h_raw_buf: s + scratch::H_RAW_BUF,
                            pos_ptr: s + scratch::SCALAR_POS,
                            accept_ptr: s + scratch::SCALAR_ACCEPT,
                            win_path_ptr: s + scratch::SCALAR_WIN_PATH,
                        },
                        true,
                    )?;
                    self.mtp_post_check[di] = self.end_pdl_slice(spc)?;
                }

                // Standalone 1-launch 32-layer Twig/HybridSpec commit slice (for host `step_verify`)
                let sgc = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::GdpCommitFactors,
                    [8, 24, NUM_GDP_LAYERS as u32],
                    [256, 1, 1],
                    &PNcGdpCommitFactors {
                        state_base: self.active_gdp_va(0),
                        snap_base: self.gdp_snap_va,
                        accept_ptr: s + scratch::SCALAR_ACCEPT,
                        layer_stride: GDP_LAYER_STATE_BYTES,
                        snap_stride: GDP_TOTAL_STATE_BYTES,
                        win_path_ptr: 0,
                    },
                    true,
                )?;
                self.gdp_commit_slice = self.end_pdl_slice(sgc)?;

                // post_commit: copy H_RAW_BUF[accept - 1] -> MTP_H_LAST AFTER mtp_sync_body!
                let spm = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::GdpRollback,
                    [1, 1, 1],
                    [256, 1, 1],
                    &PNcGdpRollback {
                        dst_base: s + scratch::MTP_H_LAST,
                        src_base: s + scratch::H_RAW_BUF,
                        idx_ptr: s + scratch::SCALAR_ACCEPT,
                        stride_bytes: MTP_H_BYTES,
                        n_u4: (MTP_H_BYTES / 16) as u32,
                        mode: 1,
                    },
                    true,
                )?;
                self.mtp_post_commit = self.end_pdl_slice(spm)?;

                // GPU-chained 2-lane depth-4 MB-MTP controller + Twig GDP commit slices!
                let mb_ctl_va = s + scratch::PF_STAGE_BF16 + 0x7_0000;
                let embed_va = self.embed_va;
                let make_mb_ctl = |mode: u32, step_d: u32, lane_idx: u32| PNcMbMtpCtrl {
                    scalars_base: s + scratch::SCALARS,
                    mb_ctl_base: mb_ctl_va,
                    pf_stage_base: s + scratch::PF_STAGE_BF16,
                    embed_table: embed_va,
                    embed_bf16: s + scratch::EMBED_BF16,
                    mtp_embed_in: s + scratch::MTP_EMBED_IN,
                    mtp_h_cur: s + scratch::MTP_H_CUR,
                    mtp_h_last: s + scratch::MTP_H_LAST,
                    x_buf: s + scratch::X_BUF,
                    h_raw_buf: s + scratch::H_RAW_BUF,
                    mode,
                    step_d,
                    lane_idx,
                    vocab_size: VOCAB_SIZE as u32,
                };
                for d in 0..3usize {
                    for li in 0..2usize {
                        let st = self.begin_pdl_slice();
                        self.push_k(
                            NcKernelId::MbMtpCtrl,
                            [1, 1, 1],
                            [256, 1, 1],
                            &make_mb_ctl(0, d as u32, li as u32),
                            true,
                        )?;
                        self.mb_mtp_prep[d][li] = self.end_pdl_slice(st)?;
                    }
                    let st2 = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(8, d as u32, 0),
                        true,
                    )?;
                    self.mb_mtp_prep2[d] = self.end_pdl_slice(st2)?;

                    let shp = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(2, d as u32, 0),
                        true,
                    )?;
                    self.mb_mtp_head_prep[d] = self.end_pdl_slice(shp)?;

                    let shp2 = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(9, d as u32, 0),
                        true,
                    )?;
                    self.mb_mtp_head_prep2[d] = self.end_pdl_slice(shp2)?;

                    let shs = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(3, d as u32, 0),
                        true,
                    )?;
                    self.mb_mtp_head_save[d] = self.end_pdl_slice(shs)?;
                }
                for li in 0..2usize {
                    let ss = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(1, 0, li as u32),
                        true,
                    )?;
                    self.mb_mtp_save[li] = self.end_pdl_slice(ss)?;
                }
                let smc_acc = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::MbMtpCtrl,
                    [1, 1, 1],
                    [256, 1, 1],
                    &make_mb_ctl(7, 0, 0),
                    true,
                )?;
                self.mb_mtp_accept_check = self.end_pdl_slice(smc_acc)?;
                let smc = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::MbGdpCommitFactors,
                    [8, 24, (NUM_GDP_LAYERS * NC_MTP_SLOTS) as u32],
                    [256, 1, 1],
                    &PNcMbGdpCommitFactors {
                        state_base: self.gdp_slots_va,
                        snap_base: self.gdp_snap_va,
                        mb_ctl_base: mb_ctl_va,
                        slot_stride: GDP_TOTAL_STATE_BYTES,
                        layer_stride: GDP_LAYER_STATE_BYTES,
                        snap_stride: GDP_TOTAL_STATE_BYTES,
                    },
                    true,
                )?;
                self.mb_gdp_commit = self.end_pdl_slice(smc)?;
                for li in 0..NC_MTP_SLOTS {
                    let ssp = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::MbMtpCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(4, 0, li as u32),
                        true,
                    )?;
                    self.mb_mtp_sync_prep[li] = self.end_pdl_slice(ssp)?;
                }
                let ssd = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::MbMtpCtrl,
                    [1, 1, 1],
                    [256, 1, 1],
                    &make_mb_ctl(6, 0, 0),
                    true,
                )?;
                self.mb_mtp_sync_done = self.end_pdl_slice(ssd)?;

                // Solo 3-step 8-node Confidence-Triggered EVICT Tree-MTP controller slices (`mode=0`, `mode=1`)
                for d in 0..3usize {
                    let st = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::GdpTreeWyCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(0, d as u32, 0),
                        true,
                    )?;
                    self.tree_ctrl[d] = self.end_pdl_slice(st)?;
                }
                for d in 0..2usize {
                    let sh = self.begin_pdl_slice();
                    self.push_k(
                        NcKernelId::GdpTreeWyCtrl,
                        [1, 1, 1],
                        [256, 1, 1],
                        &make_mb_ctl(1, (d + 1) as u32, 0),
                        true,
                    )?;
                    self.tree_head_prep[d] = self.end_pdl_slice(sh)?;
                }
            }
        }

        // 4b. Pixtral 30-layer Ring-0 ViT encode slice
        if self.vis_weights_va != 0 {
            self.vis_encode_body = self.record_vis_encode()?;
        }

        // 5. Per-row INT8 LM head slices:
        //    - solo (`sample_cnt=1`)
        //    - multi-batch (`sample_cnt<=8`, 4-token shared weight read!)
        //    - verify (`sample_cnt<=16`, 4-token shared weight read!)
        // Basalt 2-bit proxy screening + exact INT8 top-128 rescore across ALL 5 head slices!
        let lm_head_i8 = w + hdr.lm_head_off;
        let lm_head_scales = lm_head_i8 + ((VOCAB_SIZE as u64) * (HIDDEN_SIZE as u64));
        let lm_head_q2 = self.lm_head_q2_va;
        let lm_head_q2_sc = self.lm_head_q2_scales_va;
        let lm_head_q2_perm = self.lm_head_q2_perm_va;

        if lm_head_q2 != 0 {
            let s_repack = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantI8ToQ2,
                [4096, 1, 1],
                [192, 1, 1],
                &PNcQuantI8ToQ2 {
                    wq_out: lm_head_q2,
                    sc_out: lm_head_q2_sc,
                    lm_head_i8,
                    lm_head_scales,
                    q2_perm: lm_head_q2_perm,
                    init_ident: 0,
                    _pad: 0,
                },
                true,
            )?;
            self.lm_head_q2_repack = self.end_pdl_slice(s_repack)?;
        }

        let s_head = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::LmHeadScreen1Q2,
            [LM_HEAD_GRID, 1, 1],
            [128, 1, 1],
            &PNcLmHeadSample1I8 {
                vals_out: s + scratch::SCREEN_CAND_VALS,
                ids_out: s + scratch::SCREEN_CAND_IDS,
                x_final: s + scratch::X_BUF,
                lm_head_i8: lm_head_q2,
                lm_head_scales: lm_head_q2_sc,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_arr: s + scratch::SCALAR_INV_TEMP,
                seed_arr: s + scratch::SCALAR_SEED,
                pos_arr: s + scratch::SCALAR_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                q2_perm: lm_head_q2_perm,
                n_tiles_ptr: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadScreen2I8,
            [1, 1, 1],
            [512, 1, 1],
            &PNcLmHeadScreen2I8 {
                out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                cand_vals: s + scratch::SCREEN_CAND_VALS,
                cand_ids: s + scratch::SCREEN_CAND_IDS,
                x_final: s + scratch::X_BUF,
                lm_head_i8,
                lm_head_scales,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_ptr: s + scratch::SCALAR_INV_TEMP,
                seed_ptr: s + scratch::SCALAR_SEED,
                pos_ptr: s + scratch::SCALAR_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                dg_mode: 0,
                _dg_pad: 0,
            },
            true,
        )?;
        self.lm_head_sample = self.end_pdl_slice(s_head)?;

        let s_head_mb = self.begin_pdl_slice();
        self.push_k(
            NcKernelId::QuantXToQ2,
            [mb_max.div_ceil(8) * 8, 1, 1],
            [128, 1, 1],
            &PNcQuantXToQ2 {
                q2_xi: s + scratch::SCREEN_Q2_XI,
                q2_xd: s + scratch::SCREEN_Q2_XD,
                q2_xs: s + scratch::SCREEN_Q2_XS,
                q2_bad: s + scratch::SCREEN_Q2_BAD,
                x_final: s + scratch::X_BUF,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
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
                lm_head_i8: lm_head_q2,
                lm_head_scales: lm_head_q2_sc,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                seed_arr: s + scratch::SCALAR_SLOT_SEED,
                pos_arr: s + scratch::SCALAR_SLOT_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                q2_perm: lm_head_q2_perm,
                n_tiles_ptr: 0,
            },
            true,
        )?;
        self.push_k(
            NcKernelId::LmHeadScreen2I8,
            [mb_max, 1, 1],
            [512, 1, 1],
            &PNcLmHeadScreen2I8 {
                out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                cand_vals: s + scratch::SCREEN_CAND_VALS,
                cand_ids: s + scratch::SCREEN_CAND_IDS,
                x_final: s + scratch::X_BUF,
                lm_head_i8,
                lm_head_scales,
                batch_ptr: s + scratch::SCALAR_BATCH,
                sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                pos_ptr: s + scratch::SCALAR_SLOT_POS,
                samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                dg_mode: 0,
                _dg_pad: 0,
            },
            true,
        )?;
        self.lm_head_sample_mb = self.end_pdl_slice(s_head_mb)?;

        if self.mtp_enabled || self.df_enabled || self.dash_enabled {
            let s_head_ver = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantXToQ2,
                [(NC_MAX_VERIFY_BATCH as u32).div_ceil(8) * 8, 1, 1],
                [128, 1, 1],
                &PNcQuantXToQ2 {
                    q2_xi: s + scratch::SCREEN_Q2_XI,
                    q2_xd: s + scratch::SCREEN_Q2_XD,
                    q2_xs: s + scratch::SCREEN_Q2_XS,
                    q2_bad: s + scratch::SCREEN_Q2_BAD,
                    x_final: s + scratch::X_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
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
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_arr: s + scratch::SCALAR_SLOT_SEED,
                    pos_arr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2I8,
                [NC_MAX_VERIFY_BATCH as u32, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2I8 {
                    out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                    pos_ptr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    dg_mode: 0,
                    _dg_pad: 0,
                },
                true,
            )?;
            self.lm_head_sample_ver = self.end_pdl_slice(s_head_ver)?;
        }

        if self.mtp_enabled {
            let s_head_ver4 = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantXToQ2,
                [8, 1, 1],
                [128, 1, 1],
                &PNcQuantXToQ2 {
                    q2_xi: s + scratch::SCREEN_Q2_XI,
                    q2_xd: s + scratch::SCREEN_Q2_XD,
                    q2_xs: s + scratch::SCREEN_Q2_XS,
                    q2_bad: s + scratch::SCREEN_Q2_BAD,
                    x_final: s + scratch::X_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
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
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_arr: s + scratch::SCALAR_SLOT_SEED,
                    pos_arr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2I8,
                [4, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2I8 {
                    out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                    pos_ptr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    dg_mode: 1,
                    _dg_pad: 0,
                },
                true,
            )?;
            self.lm_head_sample_ver4 = self.end_pdl_slice(s_head_ver4)?;

            // Dedicated verify heads with DriftGuard top-64 probe emission (0 overhead when off!):
            // - ver8 (grid=8, dg_mode=1) for solo spec6/spec8, tree8, and PLD>4
            // - mb_ver8 (grid=8, dg_mode=2) & mb_ver16 (grid=16, dg_mode=2) for MB spec
            for &(grid_n, dg_mode, slot_id) in &[(8u32, 1u32, 0usize), (8u32, 2u32, 1usize), (16u32, 2u32, 2usize)] {
                let shv = self.begin_pdl_slice();
                self.push_k(
                    NcKernelId::QuantXToQ2,
                    [grid_n.div_ceil(8) * 8, 1, 1],
                    [128, 1, 1],
                    &PNcQuantXToQ2 {
                        q2_xi: s + scratch::SCREEN_Q2_XI,
                        q2_xd: s + scratch::SCREEN_Q2_XD,
                        q2_xs: s + scratch::SCREEN_Q2_XS,
                        q2_bad: s + scratch::SCREEN_Q2_BAD,
                        x_final: s + scratch::X_BUF,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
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
                        lm_head_i8: lm_head_q2,
                        lm_head_scales: lm_head_q2_sc,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                        inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                        seed_arr: s + scratch::SCALAR_SLOT_SEED,
                        pos_arr: s + scratch::SCALAR_SLOT_POS,
                        samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                        q2_perm: lm_head_q2_perm,
                        n_tiles_ptr: 0,
                    },
                    true,
                )?;
                self.push_k(
                    NcKernelId::LmHeadScreen2I8,
                    [grid_n, 1, 1],
                    [512, 1, 1],
                    &PNcLmHeadScreen2I8 {
                        out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                        cand_vals: s + scratch::SCREEN_CAND_VALS,
                        cand_ids: s + scratch::SCREEN_CAND_IDS,
                        x_final: s + scratch::X_BUF,
                        lm_head_i8,
                        lm_head_scales,
                        batch_ptr: s + scratch::SCALAR_BATCH,
                        sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                        inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                        seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                        pos_ptr: s + scratch::SCALAR_SLOT_POS,
                        samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                        dg_mode,
                        _dg_pad: 0,
                    },
                    true,
                )?;
                let sl = self.end_pdl_slice(shv)?;
                match slot_id {
                    0 => self.lm_head_sample_ver8 = sl,
                    1 => self.lm_head_sample_mb_ver8 = sl,
                    _ => self.lm_head_sample_mb_ver16 = sl,
                }
            }

            // Shared L-lane (L=1..8) FR-Spec Q2 MTP draft head for `step_nc_mb_spec4` (tile-capped!)
            let s_head_mb_mtp = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantXToQ2,
                [8, 1, 1],
                [128, 1, 1],
                &PNcQuantXToQ2 {
                    q2_xi: s + scratch::SCREEN_Q2_XI,
                    q2_xd: s + scratch::SCREEN_Q2_XD,
                    q2_xs: s + scratch::SCREEN_Q2_XS,
                    q2_bad: s + scratch::SCREEN_Q2_BAD,
                    x_final: s + scratch::X_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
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
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_arr: s + scratch::SCALAR_SLOT_SEED,
                    pos_arr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: s + scratch::SCALAR_DRAFT_Q2_TILES,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2I8,
                [NC_MTP_SLOTS as u32, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2I8 {
                    out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: s + scratch::SCALAR_SLOT_INV_TEMP,
                    seed_ptr: s + scratch::SCALAR_SLOT_SEED,
                    pos_ptr: s + scratch::SCALAR_SLOT_POS,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    dg_mode: 0,
                    _dg_pad: 0,
                },
                true,
            )?;
            self.lm_head_sample_mb_mtp = self.end_pdl_slice(s_head_mb_mtp)?;

            // Exact two-stage INT8 draft LM head for MTP with Zero Entropy Spec + lossless FR-Spec tile cap!
            let s_head_mtp = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::LmHeadScreen1Q2,
                [LM_HEAD_GRID, 1, 1],
                [128, 1, 1],
                &PNcLmHeadSample1I8 {
                    vals_out: s + scratch::SCREEN_CAND_VALS,
                    ids_out: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_INV_TEMP,
                    seed_arr: s + scratch::SCALAR_SEED,
                    pos_arr: s + scratch::SCALAR_MTP_POS_PLUS1,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: s + scratch::SCALAR_DRAFT_Q2_TILES,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2I8,
                [1, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2I8 {
                    out_toks_ptr: s + scratch::SCALAR_OUT_TOK,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_ptr: s + scratch::SCALAR_INV_TEMP,
                    seed_ptr: s + scratch::SCALAR_SEED,
                    pos_ptr: s + scratch::SCALAR_MTP_POS_PLUS1,
                    samp_cfg_ptr: s + scratch::SCALAR_SAMP_CFG,
                    dg_mode: 0,
                    _dg_pad: 0,
                },
                true,
            )?;
            self.lm_head_sample_mtp = self.end_pdl_slice(s_head_mtp)?;

            // Full-262K exact INT8 top-64 logit extraction slice for prefill-speed DASH teacher dumping
            // (zero impact on serving LM heads; runs ONLY on /v1/internal/dash_teacher_dump).
            let s_head_top64 = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::QuantXToQ2,
                [16, 1, 1],
                [128, 1, 1],
                &PNcQuantXToQ2 {
                    q2_xi: s + scratch::SCREEN_Q2_XI,
                    q2_xd: s + scratch::SCREEN_Q2_XD,
                    q2_xs: s + scratch::SCREEN_Q2_XS,
                    q2_bad: s + scratch::SCREEN_Q2_BAD,
                    x_final: s + scratch::X_BUF,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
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
                    lm_head_i8: lm_head_q2,
                    lm_head_scales: lm_head_q2_sc,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                    inv_temp_arr: s + scratch::SCALAR_DF_ZEROS,
                    seed_arr: s + scratch::SCALAR_DF_ZEROS,
                    pos_arr: s + scratch::SCALAR_DF_ZEROS,
                    samp_cfg_ptr: 0,
                    q2_perm: lm_head_q2_perm,
                    n_tiles_ptr: 0,
                },
                true,
            )?;
            self.push_k(
                NcKernelId::LmHeadScreen2Top64,
                [TEACHER_NUM_SLOTS as u32, 1, 1],
                [512, 1, 1],
                &PNcLmHeadScreen2Top64 {
                    out_ids_ptr: s + scratch::TEACHER_TOP64_IDS,
                    out_logits_f16: s + scratch::TEACHER_TOP64_LOGITS,
                    cand_vals: s + scratch::SCREEN_CAND_VALS,
                    cand_ids: s + scratch::SCREEN_CAND_IDS,
                    x_final: s + scratch::X_BUF,
                    lm_head_i8,
                    lm_head_scales,
                    batch_ptr: s + scratch::SCALAR_BATCH,
                    sample_cnt_ptr: s + scratch::SCALAR_SAMPLE_CNT,
                },
                true,
            )?;
            self.lm_head_teacher_top64 = self.end_pdl_slice(s_head_top64)?;
        }

        // 5b. Per-slot GPU u8[VOCAB] penalty table maintenance slice (invoked only when penalty != 0)
        if self.pen_counts_va != 0 {
            let s_pen = self.begin_pdl_slice();
            self.push_k(
                NcKernelId::PenUpdate,
                [64, 1, 1],
                [256, 1, 1],
                &PNcPenUpdate {
                    pen_counts: self.pen_counts_va,
                    mode_ptr: s + scratch::SCALAR_PEN_MODE,
                    slot_ptr: s + scratch::SCALAR_PEN_SLOT,
                    cnt_ptr: s + scratch::SCALAR_PEN_CNT,
                    toks_ptr: s + scratch::SCALAR_PEN_TOKS,
                    vocab_size: VOCAB_SIZE as u32,
                    slot_stride: VOCAB_SIZE as u32,
                },
                true,
            )?;
            self.pen_update_slice = self.end_pdl_slice(s_pen)?;
        }

        self.rt.sync_graphs_to_vram(bar0, bar1)?;
        self.graph_ready = true;
        // Initialize lossless FR-Spec Q2 draft tile cap to full 262K (8192 tiles) before boot profile
        let full_q2_tiles: u32 = (VOCAB_SIZE / 32) as u32;
        let dg_cfg_off = NcDriftGuardCfg::OFF.to_gpu_bytes();
        let dg_init_state = Self::default_dg_state_bytes();
        let dg_zero_lock = 0u32.to_le_bytes();
        let df_zeros = [0u8; 128];
        let teacher_mask_zero = 0u64.to_le_bytes();
        let teacher_taps_zero = 0u32.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (
                    self.scratch_va + scratch::SCALAR_DRAFT_Q2_TILES,
                    &full_q2_tiles.to_le_bytes(),
                ),
                (self.scratch_va + scratch::SCALAR_DG_CFG, &dg_cfg_off),
                (self.scratch_va + scratch::SCALAR_DG_STATE, &dg_init_state),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &dg_zero_lock),
                (self.scratch_va + scratch::SCALAR_DF_ZEROS, &df_zeros),
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_GDP_MASK,
                    &teacher_mask_zero,
                ),
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_DF_TAPS,
                    &teacher_taps_zero,
                ),
            ],
        )?;

        // Boot profile: dec1, pf128, mb4, mtp1, ver4, then zero state.
        self.write_solo_scalars(bar0, bar1, 0, 0, 1)?;
        let dec_body_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.decode_body], 2_000_000_000)?;
        let head_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.lm_head_sample], 2_000_000_000)?;
        self.write_solo_scalars(bar0, bar1, 0, 0, 1)?;
        let dec_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.lm_head_sample], 2_000_000_000)?;
        let pf_b = (self.pf_max_batch as u32).min(1024);
        self.write_solo_scalars(bar0, bar1, 0, 0, pf_b)?;
        let pf_max_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.prefill_body], 2_000_000_000)?;
        let pf512_ns = if pf_b > 512 {
            self.write_solo_scalars(bar0, bar1, 0, 0, 512)?;
            self.rt
                .submit_slices_and_wait(bar0, bar1, &[self.prefill_body], 2_000_000_000)?
        } else {
            pf_max_ns
        };
        let mb4_ns = if self.num_active_slots >= 4 {
            let slots = [0u32, 1, 2, 3];
            self.write_mb_scalars(bar0, bar1, &slots)?;
            self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mb_decode_body, self.lm_head_sample_mb],
                2_000_000_000,
            )?
        } else {
            0
        };
        let (mb8_m4_ns, mb8_gemm_ns) = if self.num_active_slots >= 8 {
            let slots = [0u32, 1, 2, 3, 4, 5, 6, 7];
            self.write_mb_scalars(bar0, bar1, &slots)?;
            let m4 = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mb_decode_body, self.lm_head_sample_mb],
                2_000_000_000,
            )?;
            let gm = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mb_decode_gemm_body, self.lm_head_sample_mb],
                2_000_000_000,
            )?;
            self.mb_gemm_preferred = gm > 0 && gm < m4;
            (m4, gm)
        } else {
            self.mb_gemm_preferred = false;
            (0, 0)
        };
        let (mtp1_ns, ver4_ns, spec3_ns, spec4_ns, spec6_ns, spec8_ns) = if self.mtp_enabled {
            self.write_mtp_scalars(bar0, bar1, 0, 0, 1, 1)?;
            let m1 = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_draft_body, self.lm_head_sample_mtp],
                2_000_000_000,
            )?;
            self.write_ver_scalars(bar0, bar1, 0, 4)?;
            let v4 = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.verify4_body, self.lm_head_sample_ver4],
                2_000_000_000,
            )?;
            let v4_head = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.lm_head_sample_ver4],
                2_000_000_000,
            )?;
            let v4_gemm = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.verify_body, self.lm_head_sample_ver4],
                2_000_000_000,
            )?;
            let head_ver8 = if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
            self.write_ver_scalars(bar0, bar1, 0, 8)?;
            let v8_m4 = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.verify8_body, head_ver8],
                2_000_000_000,
            )?;
            let v8_head = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[head_ver8],
                2_000_000_000,
            )?;
            self.write_mtp_scalars(bar0, bar1, 0, 0, 1, 1)?;
            let mtp_head = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.lm_head_sample_mtp],
                2_000_000_000,
            )?;
            // Boot-profile multi-slot verify (2 slots x 4 = 8 tokens) & small vs full mtp_sync (B=4)
            let mbv8 = if self.num_active_slots >= 2 {
                self.write_mb_ver_scalars(bar0, bar1, &[0, 1], 4)?;
                self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.mb_verify_body, head_ver8],
                    2_000_000_000,
                )?
            } else {
                0
            };
            self.write_mtp_scalars(bar0, bar1, 0, 0, 4, 2)?;
            let sync4_sm = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_sync_small],
                2_000_000_000,
            )?;
            let sync4_lg = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_sync_body],
                2_000_000_000,
            )?;
            kprintln!(
                "[nc]   head+ver-profile: mtp_head={}us | ver4_head={}us ver4_gemm={}us | ver8_head={}us ver8_m4={}us | mbver8={}us | sync4={}/{}us",
                mtp_head / 1000, v4_head / 1000, v4_gemm / 1000, v8_head / 1000, v8_m4 / 1000, mbv8 / 1000, sync4_sm / 1000, sync4_lg / 1000
            );
            let (sp3, sp4, sp6, sp8) = if self.embed_va != 0 && self.embed_uploaded {
                let mut chain = [GraphSlice::default(); 28];
                self.write_spec_scalars(bar0, bar1, 1, 1, 3, 0)?;
                let n3 = self.build_spec_chain(3, &mut chain);
                let s3 = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n3], 4_000_000_000)?;
                self.write_spec_scalars(bar0, bar1, 1, 1, 4, 0)?;
                let n4 = self.build_spec_chain(4, &mut chain);
                let s4 = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n4], 4_000_000_000)?;
                self.write_spec_scalars(bar0, bar1, 1, 1, 6, 0)?;
                let n6 = self.build_spec_chain(6, &mut chain);
                let s6 = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n6], 4_000_000_000)?;
                self.write_spec_scalars(bar0, bar1, 1, 1, 8, 0)?;
                let n8 = self.build_spec_chain(8, &mut chain);
                let s8 = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n8], 4_000_000_000)?;
                (s3, s4, s6, s8)
            } else {
                (0, 0, 0, 0)
            };
            // Calibrate HybridSpec/EVICT Dinkelbach cost curve C_tgt[0..=8] (us) & arm rho for live serving!
            let d1_f = (dec_ns / 1000) as f32;
            let v4_f = (v4 / 1000) as f32;
            let v8_f = (v8_m4 / 1000) as f32;
            let mut cost_bytes = [0u8; 40]; // rho (4B) + cost_curve[9] (36B)
            // Conservative Dinkelbach rho: 1 token worth ~3,100 us (only truncates genuinely low-prob tails!)
            let rho = 1.0f32 / (d1_f.max(3000.0) * 0.90f32);
            cost_bytes[0..4].copy_from_slice(&rho.to_le_bytes());
            let mut c = [0.0f32; 9];
            c[1] = d1_f;
            c[2] = d1_f + (v4_f - d1_f) * 0.35f32;
            c[3] = d1_f + (v4_f - d1_f) * 0.70f32;
            c[4] = v4_f;
            c[5] = v4_f + (v8_f - v4_f) * 0.25f32;
            c[6] = v4_f + (v8_f - v4_f) * 0.50f32;
            c[7] = v4_f + (v8_f - v4_f) * 0.75f32;
            c[8] = v8_f;
            for i in 0..9 {
                cost_bytes[4 + i * 4..8 + i * 4].copy_from_slice(&c[i].to_le_bytes());
            }
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_HYBRID_RHO,
                &cost_bytes,
            )?;
            (m1, v4, sp3, sp4, sp6, sp8)
        } else {
            (0, 0, 0, 0, 0, 0)
        };
        let total_gdp_bytes = (self.num_active_slots as u64) * GDP_TOTAL_STATE_BYTES;
        if self.df_enabled || self.dash_enabled {
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_BATCH16,
                &(DF_BLOCK_SIZE as u32).to_le_bytes(),
            )?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_SLOTS15,
                &(DF_NUM_DRAFTS as u32).to_le_bytes(),
            )?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_SLOTS14,
                &14u32.to_le_bytes(),
            )?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_ONE,
                &1u32.to_le_bytes(),
            )?;
            self.rt.memset_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_ZEROS,
                128,
                0,
            )?;
            if self.df_enabled && self.embed_va != 0 && self.embed_uploaded {
                // Boot-profile DFlash-2 draft, ver16, commit, and fused B=8 / B=16 steps!
                self.write_df_scalars(bar0, bar1, 1, 1, 16)?;
                let df_dr = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.df_draft_slice],
                    2_000_000_000,
                )?;
                let v16 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.verify_body, self.lm_head_sample_ver],
                    2_000_000_000,
                )?;
                let df_c = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.df_post_slice, self.df_commit_ver_slice],
                    2_000_000_000,
                )?;
                self.write_df_scalars(bar0, bar1, 1, 1, 8)?;
                let df8 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[
                        self.df_draft_slice,
                        self.verify_body,
                        self.lm_head_sample_ver,
                        self.df_post_slice,
                        self.df_commit_ver_slice,
                    ],
                    4_000_000_000,
                )?;
                self.write_df_scalars(bar0, bar1, 1, 1, 16)?;
                let df16 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[
                        self.df_draft_slice,
                        self.verify_body,
                        self.lm_head_sample_ver,
                        self.df_post_slice,
                        self.df_commit_ver_slice,
                    ],
                    4_000_000_000,
                )?;
                kprintln!(
                    "[nc]   dflash2-profile: draft={}us | ver16={}us | post+commit={}us | fused_b8={}us | fused_b16={}us",
                    df_dr / 1000,
                    v16 / 1000,
                    df_c / 1000,
                    df8 / 1000,
                    df16 / 1000
                );
            }
            if self.dash_enabled && self.embed_va != 0 && self.embed_uploaded {
                // Boot-profile DASH+DMTP+DFly2+SlimSpec draft, ver16, post, and fused B=8 / B=16 steps!
                self.write_df_scalars(bar0, bar1, 1, 1, 16)?;
                if self.dash_dmtp_enabled {
                    self.rt.upload_vram_dma(
                        bar0,
                        bar1,
                        self.scratch_va + scratch::SCALAR_DF_DRAFT_IDS + 4,
                        &1u32.to_le_bytes(),
                    )?;
                }
                let dash_dr = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.dash_draft_slice],
                    2_000_000_000,
                )?;
                let v16 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.verify_body, self.lm_head_sample_ver],
                    2_000_000_000,
                )?;
                let dash_post = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.df_post_slice],
                    2_000_000_000,
                )?;
                self.write_df_scalars(bar0, bar1, 1, 1, 8)?;
                if self.dash_dmtp_enabled {
                    self.rt.upload_vram_dma(
                        bar0,
                        bar1,
                        self.scratch_va + scratch::SCALAR_DF_DRAFT_IDS + 4,
                        &1u32.to_le_bytes(),
                    )?;
                }
                let dash8 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[
                        self.dash_draft_slice,
                        self.verify_body,
                        self.lm_head_sample_ver,
                        self.df_post_slice,
                    ],
                    4_000_000_000,
                )?;
                self.write_df_scalars(bar0, bar1, 1, 1, 16)?;
                if self.dash_dmtp_enabled {
                    self.rt.upload_vram_dma(
                        bar0,
                        bar1,
                        self.scratch_va + scratch::SCALAR_DF_DRAFT_IDS + 4,
                        &1u32.to_le_bytes(),
                    )?;
                }
                let dash16 = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[
                        self.dash_draft_slice,
                        self.verify_body,
                        self.lm_head_sample_ver,
                        self.df_post_slice,
                    ],
                    4_000_000_000,
                )?;
                kprintln!(
                    "[nc]   dash-profile: draft={}us | ver16={}us | post={}us | fused_b8={}us | fused_b16={}us",
                    dash_dr / 1000,
                    v16 / 1000,
                    dash_post / 1000,
                    dash8 / 1000,
                    dash16 / 1000
                );
            }
        }
        // Quick boot-time ACE+RScale A/B profile (dec1 at exact K=10 vs ace=0.35 / 0.50), then restore 0.0 (exact K=10)!
        {
            self.write_solo_scalars(bar0, bar1, 0, 0, 1)?;
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_ACE_THRESH, &0.35f32.to_le_bytes())?;
            let d_ace35 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.lm_head_sample], 2_000_000_000)? / 1000;
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_ACE_THRESH, &0.50f32.to_le_bytes())?;
            let d_ace50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.decode_body, self.lm_head_sample], 2_000_000_000)? / 1000;
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_ACE_THRESH, &0.0f32.to_le_bytes())?;
            kprintln!(
                "[nc]   ace-profile: dec1(exact K=10)={}us | dec1(ace=0.35)={}us ({} tok/s) | dec1(ace=0.50)={}us ({} tok/s) [live default=0.0 exact]",
                dec_ns / 1000,
                d_ace35,
                if d_ace35 > 0 { 1_000_000 / d_ace35 } else { 0 },
                d_ace50,
                if d_ace50 > 0 { 1_000_000 / d_ace50 } else { 0 },
            );
            // Boot-time LuckySpec CoPrune A/B profile (ver4 / ver8_m4 / mbver8 at exact K=10 vs k6r2a1 / k5r0a1 / k5r0), then restore 0 (exact K=10)!
            if self.mtp_enabled {
                let head_ver8 = if self.num_active_slots >= 8 {
                    self.lm_head_sample_mb
                } else {
                    self.lm_head_sample_ver
                };
                let cfg_k6r2a1: u32 = 6 | (2 << 8) | (1 << 16);
                let cfg_k5r0a1: u32 = 5 | (1 << 16);
                let cfg_k5r0: u32 = 5;
                let cfg_accept: u32 = inference::nemochonk::COPRUNE_ACCEPTMOE_DEFAULT;
                self.write_ver_scalars(bar0, bar1, 0, 4)?;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k6r2a1.to_le_bytes())?;
                let v4_62a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify4_body, self.lm_head_sample_ver4], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0a1.to_le_bytes())?;
                let v4_50a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify4_body, self.lm_head_sample_ver4], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                let v4_50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify4_body, self.lm_head_sample_ver4], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                let v4_acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify4_body, self.lm_head_sample_ver4], 2_000_000_000)? / 1000;
                self.write_ver_scalars(bar0, bar1, 0, 8)?;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k6r2a1.to_le_bytes())?;
                let v8_62a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify8_body, head_ver8], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0a1.to_le_bytes())?;
                let v8_50a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify8_body, head_ver8], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                let v8_50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify8_body, head_ver8], 2_000_000_000)? / 1000;
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                let v8_acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.verify8_body, head_ver8], 2_000_000_000)? / 1000;
                let (mb_50a, mb_50, mb_acc) = if self.num_active_slots >= 2 {
                    self.write_mb_ver_scalars(bar0, bar1, &[0, 1], 4)?;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0a1.to_le_bytes())?;
                    let c50a = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify_body, head_ver8], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                    let c50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify_body, head_ver8], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                    let acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify_body, head_ver8], 2_000_000_000)? / 1000;
                    (c50a, c50, acc)
                } else {
                    (0, 0, 0)
                };
                let (mb12_ex, mb12_50, mb12_acc) = if self.num_active_slots >= 4 {
                    self.write_mb_ver_scalars(bar0, bar1, &[0, 1, 2, 3], 3)?;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &0u32.to_le_bytes())?;
                    let ex = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                    let c50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                    let acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    (ex, c50, acc)
                } else {
                    (0, 0, 0)
                };
                let (mb16_ex, mb16_50, mb16_acc) = if self.num_active_slots >= 8 {
                    self.write_mb_ver_scalars(bar0, bar1, &[0, 1, 2, 3, 4, 5, 6, 7], 2)?;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &0u32.to_le_bytes())?;
                    let ex = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_k5r0.to_le_bytes())?;
                    let c50 = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_accept.to_le_bytes())?;
                    let acc = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_verify16_body, self.lm_head_sample_ver], 2_000_000_000)? / 1000;
                    (ex, c50, acc)
                } else {
                    (0, 0, 0)
                };
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &0u32.to_le_bytes())?;
                kprintln!(
                    "[nc]   coprune-profile: ver4[exact={}us k6r2a1={}us k5r0a1={}us k5r0={}us accept={}us] | ver8[k6r2a1={}us k5r0a1={}us k5r0={}us accept={}us] | mbver8[k5r0a1={}us k5r0={}us accept={}us] | mbver12[exact={}us k5r0={}us accept={}us] | mbver16[exact={}us k5r0={}us accept={}us] [live default=0 exact]",
                    ver4_ns / 1000, v4_62a, v4_50a, v4_50, v4_acc,
                    v8_62a, v8_50a, v8_50, v8_acc,
                    mb_50a, mb_50, mb_acc,
                    mb12_ex, mb12_50, mb12_acc,
                    mb16_ex, mb16_50, mb16_acc
                );
                // Boot-time lossless FR-Spec Q2 draft LM-head profile (262K / 128K / 96K / 64K), then restore 262K!
                if self.embed_va != 0 && self.embed_uploaded {
                    let mut c4 = [GraphSlice::default(); 28];
                    let n4 = self.build_spec_chain(4, &mut c4);
                    let mut c6 = [GraphSlice::default(); 28];
                    let n6 = self.build_spec_chain(6, &mut c6);
                    let mut c8 = [GraphSlice::default(); 28];
                    let n8 = self.build_spec_chain(8, &mut c8);
                    let mut ct8 = [GraphSlice::default(); 28];
                    let nt8 = self.build_tree8_chain(&mut ct8);
                    let mut mh = [0u64; 4];
                    let mut s4 = [0u64; 4];
                    let mut s6 = [0u64; 4];
                    let mut s8 = [0u64; 4];
                    let mut t8 = [0u64; 4];
                    for (idx, tiles) in [8192u32, 4096, 3072, 2048].iter().enumerate() {
                        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_DRAFT_Q2_TILES, &tiles.to_le_bytes())?;
                        self.write_mtp_scalars(bar0, bar1, 0, 0, 1, 1)?;
                        mh[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &[self.lm_head_sample_mtp], 2_000_000_000)? / 1000;
                        self.write_spec_scalars(bar0, bar1, 1, 1, 4, 0)?;
                        s4[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &c4[..n4], 4_000_000_000)? / 1000;
                        self.write_spec_scalars(bar0, bar1, 1, 1, 6, 0)?;
                        s6[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &c6[..n6], 4_000_000_000)? / 1000;
                        self.write_spec_scalars(bar0, bar1, 1, 1, 8, 0)?;
                        s8[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &c8[..n8], 4_000_000_000)? / 1000;
                        self.write_spec_scalars(bar0, bar1, 1, 1, 8, 0)?;
                        t8[idx] = self.rt.submit_slices_and_wait(bar0, bar1, &ct8[..nt8], 4_000_000_000)? / 1000;
                    }
                    self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_DRAFT_Q2_TILES, &8192u32.to_le_bytes())?;
                    // Boot-profile batched 2-lane, 4-lane, and 8-lane mb_mtp_draft_body vs 2x solo mtp_draft_body
                    self.write_mtp_scalars(bar0, bar1, 0, 0, 1, 1)?;
                    let solo_mtp_body = self.rt.submit_slices_and_wait(bar0, bar1, &[self.mtp_draft_body], 2_000_000_000)? / 1000;
                    let mb2_mtp_body = if self.num_active_slots >= 2 {
                        self.write_mb_ver_scalars(bar0, bar1, &[0, 1], 1)?;
                        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_MTP_MODE, &4u32.to_le_bytes())?;
                        self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_mtp_draft_body], 2_000_000_000)? / 1000
                    } else {
                        0
                    };
                    let mb4_mtp_body = if self.num_active_slots >= 4 {
                        self.write_mb_ver_scalars(bar0, bar1, &[0, 1, 2, 3], 1)?;
                        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_MTP_MODE, &4u32.to_le_bytes())?;
                        self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_mtp_draft_body], 2_000_000_000)? / 1000
                    } else {
                        0
                    };
                    let mb8_mtp_body = if self.num_active_slots >= 8 {
                        self.write_mb_ver_scalars(bar0, bar1, &[0, 1, 2, 3, 4, 5, 6, 7], 1)?;
                        self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_MTP_MODE, &4u32.to_le_bytes())?;
                        self.rt.submit_slices_and_wait(bar0, bar1, &[self.mb_mtp_draft_body], 2_000_000_000)? / 1000
                    } else {
                        0
                    };
                    kprintln!(
                        "[nc]   frspec-profile (lossless): mtp_head[262k={} 128k={} 96k={} 64k={}]us | spec4[{}/{}/{}/{}]us | spec6[{}/{}/{}/{}]us | spec8[{}/{}/{}/{}]us | tree8[{}/{}/{}/{}]us | mtp_body[2x1={}us mb2={}us mb4={}us mb8={}us]",
                        mh[0], mh[1], mh[2], mh[3],
                        s4[0], s4[1], s4[2], s4[3],
                        s6[0], s6[1], s6[2], s6[3],
                        s8[0], s8[1], s8[2], s8[3],
                        t8[0], t8[1], t8[2], t8[3],
                        solo_mtp_body * 2, mb2_mtp_body, mb4_mtp_body, mb8_mtp_body
                    );
                }
            }
        }
        self.rt
            .memset_vram_dma(bar0, bar1, self.gdp_slots_va, total_gdp_bytes, 0)?;
        if self.mtp_enabled {
            self.rt
                .memset_vram_dma(bar0, bar1, self.scratch_va + scratch::MTP_H_LAST, MTP_H_BYTES, 0)?;
        }
        self.active_slots = [NcActiveSlot::default(); NC_MAX_ACTIVE_SLOTS];

        let dec_us = dec_ns / 1000;
        let tps = if dec_us > 0 { 1_000_000 / dec_us } else { 0 };
        let pf_us = pf_max_ns / 1000;
        let pf_tps = if pf_us > 0 { ((pf_b as u64) * 1_000_000) / pf_us } else { 0 };
        let pf512_us = pf512_ns / 1000;
        let pf512_tps = if pf512_us > 0 { 512_000_000 / pf512_us } else { 0 };
        let mb4_us = mb4_ns / 1000;
        let mb4_tps = if mb4_us > 0 { 4_000_000 / mb4_us } else { 0 };
        let mb8_best_us = mb8_m4_ns.min(mb8_gemm_ns) / 1000;
        let mb8_tps = if mb8_best_us > 0 { 8_000_000 / mb8_best_us } else { 0 };
        kprintln!(
            "[nc]   READY v{} ({} QMDs) | dec1={}us ({} tok/s; body={}us head={}us) | pf512={}us ({}) pf{}={}us ({} tok/s) | mb4={}us ({}) mb8={}us/{}us ({} agg, gemm={}) | mtp1={}us ver4={}us spec3/4/6/8={}/{}/{}/{}us",
            KERNEL_VERSION,
            self.recorded_qmds,
            dec_us,
            tps,
            dec_body_ns / 1000,
            head_ns / 1000,
            pf512_us,
            pf512_tps,
            pf_b,
            pf_us,
            pf_tps,
            mb4_us,
            mb4_tps,
            mb8_m4_ns / 1000,
            mb8_gemm_ns / 1000,
            mb8_tps,
            self.mb_gemm_preferred,
            mtp1_ns / 1000,
            ver4_ns / 1000,
            spec3_ns / 1000,
            spec4_ns / 1000,
            spec6_ns / 1000,
            spec8_ns / 1000,
        );
        Ok(self.recorded_qmds)
    }
}
