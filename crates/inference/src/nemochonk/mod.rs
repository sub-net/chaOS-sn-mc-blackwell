//! Mistral 5 NemoChonk (`CHNC4MX4` / `CHNCKERN`) binary format, DriftGuard/AcceptMoE policy, and `sm_120a` kernel ABI.

pub mod driftguard;
pub mod format;
pub mod kernels;

pub use driftguard::*;
pub use format::*;
pub use kernels::*;

#[cfg(test)]
use core::mem::size_of;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_and_expert_layout_alignment() {
        assert_eq!(EXPERT_STRIDE_BYTES, 3_342_336);
        assert_eq!(EXPERT_STRIDE_BYTES % 256, 0);
        assert_eq!(EXPERT_W1_SCALE_OFF % 256, 0);
        assert_eq!(EXPERT_W2_DATA_OFF % 256, 0);
        assert_eq!(EXPERT_W2_SCALE_OFF % 256, 0);
        assert_eq!(DSA_KV_ROW_BYTES % 16, 0);
        assert_eq!(DSA_IK_ROW_BYTES % 128, 0);
        assert_eq!(GDP_LAYER_STATE_BYTES % 4096, 0);
        assert!(NemoChonkHeader::SIZE <= 16_384);
        assert_eq!(size_of::<NemoChonkBlockOffsets>(), 320);
        assert_eq!(size_of::<NemoChonkMtpOffsets>(), 192);
        assert_eq!(size_of::<NemoChonkDfLayerOffsets>(), 112);
        assert_eq!(size_of::<NemoChonkDfHeader>(), 656);
        assert_eq!(size_of::<NemoChonkDashLayerOffsets>(), 128);
        assert_eq!(size_of::<NemoChonkDashHeader>(), 736);
        assert!(size_of::<PNcDashDmtpInit>() <= 128);
        assert!(size_of::<PNcDashGdpRead>() <= 128);
        assert!(size_of::<PNcDashDfly2Attn>() <= 128);
        assert!(size_of::<PNcDashSlimLmHead>() <= 128);
        assert_eq!(size_of::<PNcLmHeadScreen2Top64>(), 72);
        assert!(size_of::<PNcLmHeadScreen2Top64>() <= 128);
        assert_eq!(size_of::<PNcGdpWyRecurTap>(), 72);
        assert!(size_of::<PNcGdpWyRecurTap>() <= 128);
        assert_eq!(size_of::<NemoChonkDashHeader>(), 736);
        assert_eq!(core::mem::offset_of!(NemoChonkHeader, dash), 13_816);
        let mut h_dash: NemoChonkHeader = unsafe { core::mem::zeroed() };
        h_dash.flags = FLAG_HAS_DASH;
        h_dash.dash.enabled = 1;
        h_dash.dash.num_layers = 3;
        h_dash.dash.inter_size = 4096;
        h_dash.dash.slim_rank = DASH_SLIM_RANK as u32;
        h_dash.dash.dmtp_rank = DASH_DMTP_RANK as u32;
        h_dash.dash.flags = DASH_FLAG_DMTP | DASH_FLAG_GDP_READER | DASH_FLAG_DFLY2_DSA | DASH_FLAG_SLIMSPEC;
        h_dash.dash.final_norm = 256;
        h_dash.dash.dmtp_w_down = 512;
        h_dash.dash.dmtp_w_up = 768;
        h_dash.dash.slim_w_down = 1024;
        h_dash.dash.slim_w_up = 2048;
        assert!(h_dash.has_dash());
        assert!(h_dash.has_dash_dmtp());
        assert!(h_dash.has_dash_slimspec());
        // Invalid slim_rank (>384 or non-multiple of 16) or missing SlimSpec must be rejected
        let mut h_bad = h_dash;
        h_bad.dash.slim_rank = 512;
        assert!(!h_bad.has_dash());
        h_bad.dash.slim_rank = 380;
        assert!(!h_bad.has_dash());
        h_bad.dash.slim_rank = 384;
        h_bad.dash.flags &= !DASH_FLAG_SLIMSPEC;
        assert!(!h_bad.has_dash());
        assert!(size_of::<PNcWideWriteReadNorm>() <= 128);
        assert!(size_of::<PNcWideReadNormDual>() <= 128);
        assert!(size_of::<PNcMoeRouteAndGroup>() <= 128);
        assert!(size_of::<PNcMoeGroupTiles>() <= 128);
        assert!(size_of::<PNcMoeRouter>() <= 128);
        assert!(size_of::<PNcDsaIndexTopkFused>() <= 128);
        assert_eq!(size_of::<PNcDsaMqaGroupPf>(), 88);
        assert!(size_of::<PNcDsaMqaGroupPf>() <= 128);
        // Verify prefill DSA IDX_SCORES (256 MiB) sub-allocations fit with headroom:
        // - Indexer (1-Pass Prof-K): 4 MiB hist/cnt header + 1024 * 30,720 * 8 B u64 cand_buf = 244 MiB <= 256 MiB
        // - MQA union scratch: 512 pairs * 4096 * 4 B = 8 MiB <= 256 MiB
        let idx_scores_avail = scratch::ARENA_BYTES - scratch::IDX_SCORES;
        assert_eq!(idx_scores_avail, 256 * 1024 * 1024);
        assert!(0x0040_0000u64 + (NC_MAX_BATCH as u64) * 30_720 * 8 <= idx_scores_avail);
        assert!(((NC_MAX_BATCH / 2) as u64) * 4096 * 4 <= idx_scores_avail);
        // Verify strict monotonicity of `nc_idx_bin8` and zero-false-negative invariant of `nc_idx_bin8_fprev`.
        let score_key16 = |f: f32| -> u32 {
            let u = f.to_bits();
            let mut b = if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
                0x7FC0u32
            } else {
                let l = (u >> 16) & 1;
                ((u.wrapping_add(0x7FFF + l)) >> 16) & 0xFFFF
            };
            if (b & 0x7FFF) == 0 {
                b = 0;
            }
            b ^ if (b & 0x8000) != 0 { 0xFFFF } else { 0x8000 }
        };
        let idx_bin8 = |k: u32| -> u32 {
            if k >= 0xBA80 {
                if k < 0xC780 { 36 + ((k - 0xBA80) >> 4) } else { 244 + ((k - 0xC780) >> 11) }
            } else if k > 0x8000 {
                35
            } else if k == 0x8000 {
                34
            } else if k >= 0x4800 {
                33
            } else if k >= 0x3800 {
                1 + ((k - 0x3800) >> 7)
            } else {
                0
            }
        };
        let idx_bin8_fprev = |bin: u32| -> f32 {
            if bin == 0 {
                return f32::NEG_INFINITY;
            }
            if bin == 34 {
                return f32::from_bits(0x8001_0000);
            }
            let k_min = if bin >= 244 {
                0xC780 + ((bin - 244) << 11)
            } else if bin >= 36 {
                0xBA80 + ((bin - 36) << 4)
            } else if bin == 35 {
                0x8001
            } else if bin == 33 {
                0x4800
            } else {
                0x3800 + ((bin - 1) << 7)
            };
            let k_prev = k_min - 1;
            let bf16 = k_prev ^ if (k_prev & 0x8000) != 0 { 0x8000 } else { 0xFFFF };
            f32::from_bits(bf16 << 16)
        };
        let mut prev_bin = 0u32;
        for k in 0u32..=0xFFFF {
            let b = idx_bin8(k);
            assert!(b < 256);
            assert!(b >= prev_bin, "non-monotonic bin8 at k={k:#x}");
            prev_bin = b;
        }
        for bin in 1u32..=251 {
            let fp = idx_bin8_fprev(bin);
            assert!(idx_bin8(score_key16(fp)) < bin, "fprev mapped >= bin={bin}");
        }
        assert!(size_of::<PNcGdpCommitFactors>() <= 128);
        assert!(size_of::<PNcBootAceGsp>() <= 128);
        assert!(size_of::<PNcMtpDsaStoreWin>() <= 128);
        assert!(size_of::<PNcMtpDsaMqaWin>() <= 128);
        assert!(size_of::<PNcBootDampMask>() <= 128);
        assert!(size_of::<PNcTreeCommitAux>() <= 128);
        assert!(size_of::<PNcPenUpdate>() <= 128);
        assert_eq!(GDP_STATE_S_OFF, 202_752);
        assert_eq!(size_of::<PNcMbGdpRecur>(), 88);
        assert_eq!(size_of::<PNcMbGdpRecurSnap>(), 104);
        assert!(size_of::<PNcMbGdpCommitFactors>() <= 128);
        assert!(size_of::<PNcMbMtpCtrl>() <= 128);
        assert!(size_of::<PNcMoeRcoUp>() <= 128);
        assert!(size_of::<PNcMoeRcoDown>() <= 128);
        assert!(size_of::<PNcMoeMxcodeUp>() <= 128);
        assert!(size_of::<PNcMoeMxcodeDown>() <= 128);
        assert_eq!(size_of::<PNcMoeMxcodeUp>(), 96);
        assert_eq!(size_of::<PNcMoeMxcodeDown>(), 88);
        for qt in 1u8..=5u8 {
            assert_eq!(rco_qtype::expert_mat_bytes(qt) % 256, 0);
            assert!(mxcode_cfg::is_valid(qt));
            assert_eq!(mxcode_cfg::qblock_bytes(qt) % 16, 0);
            assert_eq!(mxcode_cfg::expert_mat_bytes(qt) % 256, 0);
        }
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::PRESCALE_128), 983_040);
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::PRESCALE_64), 1_081_344);
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::PRESCALE_32), 1_277_952);
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::POSTSCALE_128), 887_808);
        assert_eq!(mxcode_cfg::expert_mat_bytes(mxcode_cfg::POSTSCALE_64), 989_184);
        let mut h: NemoChonkHeader = unsafe { core::mem::zeroed() };
        h.flags = FLAG_RCO_EXPERTS;
        h._reserved[0] = 0; // valid Region A offset 0
        assert!(h.has_rco_experts());
        assert!(!h.has_mxcode_experts());
        h.flags = FLAG_MXCODE_EXPERTS;
        assert!(h.has_mxcode_experts());
        assert!(!h.has_rco_experts());
        assert!(size_of::<PNcLmHeadSample1I8>() <= 128);
        assert!(size_of::<PNcLmHeadScreen2I8>() <= 128);
        assert!(size_of::<PNcQuantXToQ2>() <= 128);
        assert!(scratch::SCREEN_CAND_VALS + (NC_MAX_SAMPLE_BATCH as u64) * (LM_HEAD_GRID as u64) * 4 * 4 <= scratch::SCREEN_CAND_IDS);
        assert!(scratch::SCREEN_CAND_IDS + (NC_MAX_SAMPLE_BATCH as u64) * (LM_HEAD_GRID as u64) * 4 * 4 <= scratch::SCREEN_Q2_XI);
        assert_eq!(scratch::SCREEN_Q2_XD - scratch::SCREEN_Q2_XI, 0xC000);
        assert_eq!(scratch::SCREEN_Q2_XS - scratch::SCREEN_Q2_XI, 0xD800);
        assert_eq!(scratch::SCREEN_Q2_BAD - scratch::SCREEN_Q2_XI, 0xF000);
        assert!(size_of::<PNcDfLmHeadTop32I8>() <= 128);
        assert!(size_of::<PNcDfSelectWalk>() <= 128);
        assert!(size_of::<PNcDsaIndexScoreBatch>() <= 128);
        assert!(size_of::<PNcDsaStoreFp8>() <= 128);
        assert!(size_of::<PNcDsaMqaSplitk>() <= 128);
        assert_eq!(GDP_STATE_S_OFF, 202_752);
        assert_eq!(size_of::<PNcGdpRecur>(), 88);
        assert_eq!(size_of::<PNcGdpRecurSnap>(), 96);
        assert!(size_of::<PNcGdpConvSiluSnap>() <= 128);
        assert!(size_of::<PNcGdpRecurSnap>() <= 128);
        assert_eq!(size_of::<PNcGdpTreeWyVerify>(), 56);
        assert_eq!(GDP_PREFIX_LAYER_BYTES % 4096, 0);
        assert_eq!(MTP_WIN_SLOT_BYTES % 4096, 0);
        assert!(scratch::ACE_GSP_TABLE + 28 * 512 * 4 <= scratch::DAMP_SLOT_TABLE);
        assert!(scratch::DAMP_SLOT_TABLE + 32 * 24 <= scratch::EMBED_BF16);
        assert!(scratch::X_MXFP8_DATA + 1024 * 3072 <= scratch::SKIP_MXFP4_DATA);
        assert!(scratch::SKIP_MXFP4_DATA + 1024 * 1536 <= scratch::SKIP_MXFP4_SCALES);
        assert!(scratch::SKIP_MXFP4_SCALES + 1024 * 192 <= scratch::X_MXFP8_SCALES);
        assert_eq!(scratch::SCALAR_MB_ANCHOR_MASK, scratch::SCALAR_COPRUNE_CFG + 8);
        assert_eq!(scratch::SCALAR_ACCEPT_PROB, scratch::SCALAR_COPRUNE_CFG + 12);
        assert!(scratch::SCALAR_ACCEPT_PROB + 32 <= scratch::SCALAR_SAMP_CFG);
        assert_eq!(COPRUNE_ACCEPTMOE_DEFAULT, 0x0101_4832);
        // DriftGuard + AdaptiveSpec ABI & scratch layout invariants
        assert_eq!(KERNEL_VERSION, 43);
        assert_eq!(size_of::<NcDriftGuardCfg>(), 64);
        assert_eq!(size_of::<NcDriftGuardProbe>(), 24);
        assert_eq!(size_of::<PNcLmHeadScreen2I8>(), 104);
        assert!(size_of::<PNcLmHeadScreen2I8>() <= 128);
        assert_eq!(DRIFTGUARD_MASK_BYTES, 32_768);
        assert!(scratch::SCALAR_PEN_TOKS + 64 <= scratch::SCALAR_DG_CFG);
        assert_eq!(scratch::SCALAR_DG_STATE, scratch::SCALAR_DG_CFG + 64);
        assert_eq!(scratch::SCALAR_DG_SPAN_LOCK, scratch::SCALAR_DG_STATE + 128);
        assert!(scratch::SCALAR_DG_DELTA12 + 64 <= scratch::SCALAR_TEACHER_GDP_MASK);
        assert!(scratch::SCALAR_TEACHER_GDP_MASK + 8 <= scratch::SCALAR_TEACHER_DF_TAPS);
        assert!(scratch::SCALAR_TEACHER_DF_TAPS + 4 <= scratch::ACE_GSP_TABLE);
        assert_eq!(scratch::SCALAR_TEACHER_GDP_MASK % 8, 0);
        assert_eq!(scratch::SCALAR_TEACHER_DF_TAPS % 4, 0);
        assert!(
            (crate::ipc::TEACHER_MAX_ANCHORS * crate::ipc::TEACHER_GDP_ANCHOR_BYTES) as u64
                <= TEACHER_DF_TAPS_SNAP_OFF
        );
        assert!(
            TEACHER_DF_TAPS_SNAP_OFF
                + (crate::ipc::TEACHER_MAX_SEQ * crate::ipc::TEACHER_DF_TAPS_ROW_F32_BYTES) as u64
                <= (NC_MAX_VERIFY_BATCH as u64) * GDP_TOTAL_STATE_BYTES
        );
        assert!(scratch::TEACHER_TOP64_LOGITS + 4096 <= scratch::X_BUF);
    }

    #[test]
    fn driftguard_five_gates_ledger_bounds_and_off_invariance() {
        let probe_ok = NcDriftGuardProbe {
            p_y: 0.60,
            p_d: 0.15,
            ratio: 0.25,
            deficit: 1.386,
            rank_d: 3,
            _pad: 0,
        };
        // Exact zero-effect when OFF
        assert_eq!(
            driftguard_eval_gates(&NcDriftGuardCfg::OFF, false, false, false, &probe_ok, 0.0, 0),
            None
        );
        assert!(!driftguard_should_pivot_trunc(&NcDriftGuardCfg::OFF, 3, 0.2, true, true));

        let safe = NcDriftGuardCfg::SAFE;
        // Gate 1: bidirectional red-zone + span lock
        assert_eq!(driftguard_eval_gates(&safe, true, false, false, &probe_ok, 0.0, 0), None);
        assert_eq!(driftguard_eval_gates(&safe, false, true, false, &probe_ok, 0.0, 0), None);
        assert_eq!(driftguard_eval_gates(&safe, false, false, true, &probe_ok, 0.0, 0), None);
        // Gate 2: sharpness p_y >= tau_sharp (0.95)
        let sharp = NcDriftGuardProbe { p_y: 0.95, ..probe_ok };
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &sharp, 0.0, 0), None);
        // Gate 3: rank > R_max (6), ratio < alpha (0.14), p_d < p_min (0.04)
        let bad_rank = NcDriftGuardProbe { rank_d: 7, ..probe_ok };
        let bad_ratio = NcDriftGuardProbe { ratio: 0.139, ..probe_ok };
        let bad_floor = NcDriftGuardProbe { p_d: 0.039, ..probe_ok };
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &bad_rank, 0.0, 0), None);
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &bad_ratio, 0.0, 0), None);
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &bad_floor, 0.0, 0), None);
        // Gate 4: consecutive cap c >= m_consec (2)
        assert_eq!(driftguard_eval_gates(&safe, false, false, false, &probe_ok, 0.0, 2), None);

        // Gate 5: leaky-integrator accumulation, decay, and cap D_max = 3.0
        let l1 = driftguard_eval_gates(&safe, false, false, false, &probe_ok, 0.0, 0).unwrap();
        assert!((l1 - 1.386).abs() < 1e-5);
        let l2 = driftguard_eval_gates(&safe, false, false, false, &probe_ok, l1, 1).unwrap();
        assert!((l2 - (0.82 * 1.386 + 1.386)).abs() < 1e-5);
        assert!(l2 <= safe.d_max);
        // Third step after an exact-match reset (c=0, L *= gamma) would exceed D_max if deficit is large
        let l_decayed = l2 * safe.gamma;
        let big_def = NcDriftGuardProbe { deficit: 1.90, ratio: 0.15, p_d: 0.09, ..probe_ok };
        assert!(safe.gamma * l_decayed + big_def.deficit > safe.d_max);
        assert_eq!(
            driftguard_eval_gates(&safe, false, false, false, &big_def, l_decayed, 0),
            None
        );

        // Theorem 2 asymptotic ledger rate <= (1 - gamma) * D_max over long stream
        let mut ledger = 0.0f32;
        let mut consec = 0u32;
        let mut total_def = 0.0f32;
        let steps = 500usize;
        for step in 0..steps {
            if step % 3 == 2 {
                // exact match or bonus token decays ledger
                consec = 0;
                ledger *= safe.gamma;
            } else if let Some(ln) = driftguard_eval_gates(&safe, false, false, false, &probe_ok, ledger, consec) {
                total_def += probe_ok.deficit;
                ledger = ln;
                consec += 1;
            } else {
                consec = 0;
                ledger *= safe.gamma;
            }
            assert!(ledger <= safe.d_max + 1e-5);
        }
        let asymp_bound = (1.0 - safe.gamma) * safe.d_max + safe.d_max / (steps as f32);
        assert!(total_def / (steps as f32) <= asymp_bound + 1e-3);

        // PivotTrunc fires only when enabled, accept >= 2, delta_12 < tau_piv, and (R or span)
        let strict = NcDriftGuardCfg::STRICT;
        assert!(driftguard_should_pivot_trunc(&strict, 2, 0.8, true, false));
        assert!(driftguard_should_pivot_trunc(&strict, 4, 1.19, false, true));
        assert!(!driftguard_should_pivot_trunc(&strict, 1, 0.2, true, true));
        assert!(!driftguard_should_pivot_trunc(&strict, 3, 1.25, true, true));
        assert!(!driftguard_should_pivot_trunc(&strict, 3, 0.5, false, false));

        // AdaptiveSpec DCS + EMA
        assert!((adaptivespec_dcs_prob(0.40, 0.75) - 0.60).abs() < 1e-6);
        assert!((adaptivespec_dcs_prob(0.80, 0.90) - 1.00).abs() < 1e-6);
        assert!((adaptivespec_update_rar(0.50, 4, 4) - 0.65).abs() < 1e-6);

        // IPC round-trip preserves exact fields & forces OFF cleanly
        let ipc = safe.to_ipc_bytes();
        let rt = NcDriftGuardCfg::from_ipc_bytes(&ipc, 0xDEAD_BEEF);
        assert_eq!(rt.mask_va, 0xDEAD_BEEF);
        assert_eq!(rt.flags, safe.flags);
        assert_eq!(rt.r_max, safe.r_max);
        assert!((rt.d_max - safe.d_max).abs() < 1e-6);
        let off_rt = NcDriftGuardCfg::from_ipc_bytes(&NcDriftGuardCfg::OFF.to_ipc_bytes(), 0x1234);
        assert_eq!(off_rt, NcDriftGuardCfg::OFF);
    }
}
