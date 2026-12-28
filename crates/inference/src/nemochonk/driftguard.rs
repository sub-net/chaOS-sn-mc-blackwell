//! NemoChonk AcceptMoE (`arxiv:2608.02989`), DriftGuard (`arXiv:2612.19204`), and AdaptiveSpec (`arXiv:2609.02897`) ABI.

use super::format::VOCAB_SIZE;

/// Bit 24 flag in `SCALAR_COPRUNE_CFG` selecting AcceptMoE (`arxiv:2608.02989`) self-sizing
/// commitment-weighted eligible expert selection with L2 energy-preserving weight rescaling.
pub const COPRUNE_ACCEPTMOE_FLAG: u32 = 0x0100_0000;

/// Encode AcceptMoE configuration into `SCALAR_COPRUNE_CFG`:
/// - `beta_pct`: `round(beta * 100)` clamped to `0..=200` (default `50` -> `beta = 0.50`)
/// - `p_step_pct`: geometric per-step commitment decay `round(p * 100)` in `20..=99` (default `72`)
/// - `use_anc`: protect root/anchor token top-10 experts exactly (`true` by default)
/// - `k_floor`: optional per-token minimum surviving expert floor `0..=9` (default `0`, pure AcceptMoE)
#[inline]
pub const fn encode_acceptmoe_cfg(
    beta_pct: u32,
    p_step_pct: u32,
    use_anc: bool,
    k_floor: u32,
) -> u32 {
    let b = if beta_pct > 200 { 200 } else { beta_pct };
    let p = if p_step_pct < 20 {
        20
    } else if p_step_pct > 99 {
        99
    } else {
        p_step_pct
    };
    let a = if use_anc { 1u32 } else { 0u32 };
    let kf = if k_floor > 9 { 9 } else { k_floor };
    COPRUNE_ACCEPTMOE_FLAG | b | (p << 8) | (a << 16) | (kf << 17)
}

/// Default AcceptMoE config (`beta=0.50, p_step=0.72, anchor=1, k_floor=0` -> `0x0101_4832`).
pub const COPRUNE_ACCEPTMOE_DEFAULT: u32 = encode_acceptmoe_cfg(50, 72, true, 0);

/// DriftGuard (`arXiv:2612.19204`) + AdaptiveSpec (`arXiv:2609.02897`) flags in `NcDriftGuardCfg.flags`.
pub const DG_FLAG_ENABLED: u32 = 1 << 0;
pub const DG_FLAG_PIVOT_TRUNC: u32 = 1 << 1;
pub const DG_FLAG_ADAPTIVE_SPEC: u32 = 1 << 2;

/// Protected-vocabulary bitmask size in bytes (`VOCAB_SIZE / 8 = 32,768 B = 32 KiB`).
pub const DRIFTGUARD_MASK_BYTES: usize = VOCAB_SIZE / 8;

/// GPU control block for DriftGuard (`arXiv:2612.19204`) + AdaptiveSpec (`arXiv:2609.02897`).
/// Lives at `scratch::SCALAR_DG_CFG` (`64 B`, exact `#[repr(C)]` match with `kernels/nemochonk_sm120a.cu`).
/// `flags == 0` disables all DriftGuard/AdaptiveSpec logic with zero overhead and bit-exact behavior.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NcDriftGuardCfg {
    pub flags: u32,      // +0:  0=off, bit0=enabled, bit1=pivot_trunc, bit2=adaptive_spec
    pub r_max: u32,      // +4:  max 1-indexed draft rank in top-64 (e.g. 6 or 12)
    pub m_consec: u32,   // +8:  max consecutive relaxed accepts (e.g. 2 or 3)
    pub _pad0: u32,      // +12
    pub tau_sharp: f32,  // +16: Gate 2 sharpness threshold (reject if p_y >= tau_sharp)
    pub alpha: f32,      // +20: Gate 3 ratio threshold (reject if p_d / p_mode < alpha)
    pub p_min: f32,      // +24: Gate 3 absolute prob floor (reject if p_d < p_min)
    pub d_max: f32,      // +28: Gate 5 leaky-integrator deficit cap D_max
    pub gamma: f32,      // +32: Gate 5 leaky-integrator decay factor gamma in (0, 1)
    pub tau_piv: f32,    // +36: DriftGuard+ PivotTrunc bonus delta_12 threshold (0.0 = off)
    pub mask_va: u64,    // +40: GPU VA of 32 KiB protected-token bitmask (filled by Ring-0)
    pub _pad1: u64,      // +48
    pub _pad2: u64,      // +56
}

impl NcDriftGuardCfg {
    /// Disabled (100% lossless/exact, 0.0 overhead).
    pub const OFF: Self = Self {
        flags: 0,
        r_max: 0,
        m_consec: 0,
        _pad0: 0,
        tau_sharp: 0.0,
        alpha: 1.0,
        p_min: 1.0,
        d_max: 0.0,
        gamma: 0.0,
        tau_piv: 0.0,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    /// DriftGuard Safe (`arXiv:2612.19204` Table 5, `D_max=3.0`) + AdaptiveSpec.
    pub const SAFE: Self = Self {
        flags: DG_FLAG_ENABLED | DG_FLAG_ADAPTIVE_SPEC,
        r_max: 6,
        m_consec: 2,
        _pad0: 0,
        tau_sharp: 0.95,
        alpha: 0.14,
        p_min: 0.040,
        d_max: 3.0,
        gamma: 0.82,
        tau_piv: 0.0,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    /// DriftGuard Strict (extra-conservative math/code fidelity + PivotTrunc).
    pub const STRICT: Self = Self {
        flags: DG_FLAG_ENABLED | DG_FLAG_PIVOT_TRUNC | DG_FLAG_ADAPTIVE_SPEC,
        r_max: 4,
        m_consec: 1,
        _pad0: 0,
        tau_sharp: 0.90,
        alpha: 0.25,
        p_min: 0.080,
        d_max: 1.8,
        gamma: 0.78,
        tau_piv: 1.2,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    /// DriftGuard Fast / Aggressive (`arXiv:2612.19204` Table 5, `D_max=5.5`) + AdaptiveSpec.
    pub const FAST: Self = Self {
        flags: DG_FLAG_ENABLED | DG_FLAG_ADAPTIVE_SPEC,
        r_max: 12,
        m_consec: 3,
        _pad0: 0,
        tau_sharp: 0.98,
        alpha: 0.06,
        p_min: 0.015,
        d_max: 5.5,
        gamma: 0.85,
        tau_piv: 0.0,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    /// AdaptiveSpec (`arXiv:2609.02897`) ratio margin (`kappa=0.20`) guarded by red-zone + ledger.
    pub const ADAPTIVE: Self = Self {
        flags: DG_FLAG_ENABLED | DG_FLAG_ADAPTIVE_SPEC,
        r_max: 16,
        m_consec: 3,
        _pad0: 0,
        tau_sharp: 0.98,
        alpha: 0.20,
        p_min: 0.0,
        d_max: 4.0,
        gamma: 0.85,
        tau_piv: 0.0,
        mask_va: 0,
        _pad1: 0,
        _pad2: 0,
    };

    #[inline]
    pub const fn is_enabled(self) -> bool {
        (self.flags & DG_FLAG_ENABLED) != 0
    }

    #[inline]
    pub const fn is_adaptive_spec(self) -> bool {
        (self.flags & DG_FLAG_ADAPTIVE_SPEC) != 0
    }

    #[inline]
    pub const fn has_pivot_trunc(self) -> bool {
        (self.flags & DG_FLAG_PIVOT_TRUNC) != 0 && self.tau_piv > 0.0
    }

    /// Serialize the 40-byte IPC payload prefix (`flags..tau_piv`; `mask_va` is filled by Ring-0).
    #[inline]
    pub fn to_ipc_bytes(self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..4].copy_from_slice(&self.flags.to_le_bytes());
        out[4..8].copy_from_slice(&self.r_max.to_le_bytes());
        out[8..12].copy_from_slice(&self.m_consec.to_le_bytes());
        out[12..16].copy_from_slice(&0u32.to_le_bytes());
        out[16..20].copy_from_slice(&self.tau_sharp.to_le_bytes());
        out[20..24].copy_from_slice(&self.alpha.to_le_bytes());
        out[24..28].copy_from_slice(&self.p_min.to_le_bytes());
        out[28..32].copy_from_slice(&self.d_max.to_le_bytes());
        out[32..36].copy_from_slice(&self.gamma.to_le_bytes());
        out[36..40].copy_from_slice(&self.tau_piv.to_le_bytes());
        out
    }

    /// Deserialize the 40-byte IPC payload prefix and attach `mask_va`, clamping invalid floats.
    #[inline]
    pub fn from_ipc_bytes(raw: &[u8; 40], mask_va: u64) -> Self {
        let flags = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if (flags & DG_FLAG_ENABLED) == 0 {
            return Self::OFF;
        }
        let r_max = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]).clamp(1, 64);
        let m_consec = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]).clamp(1, 8);
        let clamp_f = |o: usize, lo: f32, hi: f32, def: f32| -> f32 {
            let v = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
            if v.is_finite() { v.clamp(lo, hi) } else { def }
        };
        let tau_sharp = clamp_f(16, 0.0, 1.0, 0.95);
        let alpha = clamp_f(20, 0.0, 1.0, 0.14);
        let p_min = clamp_f(24, 0.0, 1.0, 0.04);
        let d_max = clamp_f(28, 0.0, 32.0, 3.0);
        let gamma = clamp_f(32, 0.0, 0.999, 0.82);
        let tau_piv = clamp_f(36, 0.0, 16.0, 0.0);
        Self {
            flags,
            r_max,
            m_consec,
            _pad0: 0,
            tau_sharp,
            alpha,
            p_min,
            d_max,
            gamma,
            tau_piv,
            mask_va,
            _pad1: 0,
            _pad2: 0,
        }
    }

    /// Serialize the full 64-byte GPU struct (`SCALAR_DG_CFG`).
    #[inline]
    pub fn to_gpu_bytes(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..40].copy_from_slice(&self.to_ipc_bytes());
        out[40..48].copy_from_slice(&self.mask_va.to_le_bytes());
        out
    }
}

/// Per-row DriftGuard probe emitted by `k_nc_lm_head_screen2_i8` (`24 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NcDriftGuardProbe {
    pub p_y: f32,     // +0
    pub p_d: f32,     // +4
    pub ratio: f32,   // +8
    pub deficit: f32, // +12
    pub rank_d: u32,  // +16
    pub _pad: u32,    // +20
}

/// Reference implementation of DriftGuard (`arXiv:2612.19204` Alg. 1) 5-gate mismatch check,
/// matching `k_nc_mtp_check_accept` and `k_nc_mb_mtp_ctrl` mode 7.
/// Returns `Some(next_ledger)` if all 5 gates accept the relaxed draft token, else `None`.
#[inline]
pub fn driftguard_eval_gates(
    cfg: &NcDriftGuardCfg,
    span_locked: bool,
    tgt_protected: bool,
    draft_protected: bool,
    probe: &NcDriftGuardProbe,
    ledger: f32,
    consec: u32,
) -> Option<f32> {
    if !cfg.is_enabled() {
        return None;
    }
    // Gate 1 (Bidirectional Red-Zone + span lock)
    if span_locked || tgt_protected || draft_protected {
        return None;
    }
    // Gate 4 (Anchor spacing)
    if consec >= cfg.m_consec {
        return None;
    }
    // Gate 2 (Sharpness)
    if !probe.p_y.is_finite() || probe.p_y >= cfg.tau_sharp {
        return None;
    }
    // Gate 3 (Rank & ratio & absolute floor: p_d >= max(p_min, alpha * p_mode))
    if probe.rank_d == 0 || probe.rank_d > cfg.r_max {
        return None;
    }
    if !probe.ratio.is_finite() || probe.ratio < cfg.alpha {
        return None;
    }
    if !probe.p_d.is_finite() || probe.p_d < cfg.p_min {
        return None;
    }
    // Gate 5 (Leaky-integrator deficit ledger)
    if !probe.deficit.is_finite() || probe.deficit < 0.0 {
        return None;
    }
    let l_next = cfg.gamma * ledger + probe.deficit;
    if l_next > cfg.d_max {
        return None;
    }
    Some(l_next)
}

/// Reference implementation of DriftGuard+ PivotTrunc on a pruned bonus row (`a >= 1`).
#[inline]
pub fn driftguard_should_pivot_trunc(
    cfg: &NcDriftGuardCfg,
    accept: u32,
    delta_12: f32,
    bonus_protected: bool,
    span_locked: bool,
) -> bool {
    cfg.is_enabled()
        && cfg.has_pivot_trunc()
        && accept >= 2
        && delta_12.is_finite()
        && delta_12 < cfg.tau_piv
        && (bonus_protected || span_locked)
}

/// Reference implementation of AdaptiveSpec (`arXiv:2609.02897`) Draft Confidence Score
/// `DCS_t = min(1, p_draft(top1_t) * RAR_t / 0.5)` and EMA update (`alpha_ema = 0.3`).
#[inline]
pub fn adaptivespec_dcs_prob(p_draft: f32, rar: f32) -> f32 {
    let eff_rar = if rar < 0.25 { 0.25 } else { rar };
    let v = p_draft * eff_rar * 2.0;
    if v < 0.0 {
        0.0
    } else if v > 1.0 {
        1.0
    } else {
        v
    }
}

#[inline]
pub fn adaptivespec_update_rar(rar: f32, accept: u32, eff_depth: u32) -> f32 {
    let step_rate = if eff_depth > 1 {
        ((accept.saturating_sub(1)) as f32) / ((eff_depth - 1) as f32)
    } else {
        0.0
    };
    (0.7 * rar + 0.3 * step_rate).clamp(0.0, 1.0)
}

