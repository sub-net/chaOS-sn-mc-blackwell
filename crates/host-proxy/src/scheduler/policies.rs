//! Pure scheduling, B0 prefill chunking, speculative depth, CurveK, AcceptMoE, DriftGuard span,
//! and Qwen4 tree-merge policies.

use inference::ipc::MAX_BATCH_SLOTS;

use crate::model_store::Q4TreeDraft;
use crate::suffix_drafter::DraftSource;
use crate::tokenizer::{TEKKEN_ARGS, TEKKEN_TOOL_CALLS};

/// Per-stream 1-bit DriftGuard+ span lock (`arXiv:2612.19204`) that holds exact verification
/// inside active tool-call spans and LaTeX equation / `\boxed{...}` spans.
#[derive(Clone, Debug, Default)]
pub(super) struct DriftGuardSpanTracker {
    pub(super) in_tool_call: bool,
    pub(super) in_display_math: bool,
    pub(super) in_paren_math: bool,
    pub(super) boxed_depth: u32,
    tail: [u8; 24],
    tail_len: usize,
}

impl DriftGuardSpanTracker {
    #[inline]
    pub(super) fn is_locked(&self) -> bool {
        self.in_tool_call || self.in_display_math || self.in_paren_math || self.boxed_depth > 0
    }

    pub(super) fn observe_token(&mut self, tok: u32, bytes: &[u8]) {
        if tok == TEKKEN_TOOL_CALLS || tok == TEKKEN_ARGS {
            self.in_tool_call = true;
            return;
        }
        for &b in bytes {
            if self.tail_len == self.tail.len() {
                self.tail.copy_within(1.., 0);
                self.tail[self.tail.len() - 1] = b;
            } else {
                self.tail[self.tail_len] = b;
                self.tail_len += 1;
            }
            let w = &self.tail[..self.tail_len];
            if w.ends_with(b"[TOOL_CALLS]") || w.ends_with(b"<tool_call>") {
                self.in_tool_call = true;
            } else if w.ends_with(b"</tool_call>") {
                self.in_tool_call = false;
            } else if w.ends_with(b"$$") {
                self.in_display_math = !self.in_display_math;
                // Consume so `$$$` doesn't double-toggle on the next `$`
                self.tail_len = 0;
            } else if w.ends_with(b"\\(") || w.ends_with(b"\\[") {
                self.in_paren_math = true;
            } else if w.ends_with(b"\\)") || w.ends_with(b"\\]") {
                self.in_paren_math = false;
            } else if w.ends_with(b"\\boxed{") {
                self.boxed_depth = self.boxed_depth.saturating_add(1);
            } else if self.boxed_depth > 0 {
                if b == b'{' {
                    self.boxed_depth = self.boxed_depth.saturating_add(1);
                } else if b == b'}' {
                    self.boxed_depth = self.boxed_depth.saturating_sub(1);
                }
            }
        }
    }
}

/// AdaptiveSpec (`arXiv:2609.02897`) per-stream Rolling Acceptance Rate (EMA `alpha_ema = 0.3`,
/// `d = 0.5`) and 5-step zero-accept circuit breaker for outer NemoChonk MTP ladder depth selection.
#[derive(Clone, Copy, Debug)]
pub(super) struct AdaptiveSpecTracker {
    pub(super) rar: f32,
    pub(super) zero_streak: u8,
}

impl Default for AdaptiveSpecTracker {
    fn default() -> Self {
        Self {
            rar: 0.65,
            zero_streak: 0,
        }
    }
}

impl AdaptiveSpecTracker {
    #[inline]
    pub(super) fn observe(&mut self, used_depth: u32, acc: u32) {
        let eff_d = if used_depth == 108 { 4 } else { used_depth.max(2) };
        self.rar = inference::nemochonk::adaptivespec_update_rar(self.rar, acc, eff_d);
        if acc <= 1 {
            self.zero_streak = self.zero_streak.saturating_add(1);
        } else {
            self.zero_streak = 0;
        }
    }

    #[inline]
    pub(super) fn select_depth(
        &self,
        max_d: u32,
        ema: f32,
        host_k: usize,
        host_src: DraftSource,
    ) -> u32 {
        // 5-step zero-accept circuit breaker: clamp immediately to minimum depth 3
        if self.zero_streak >= 5 {
            return 3u32.min(max_d);
        }
        let dcs = (self.rar / 0.5).clamp(0.0, 1.0);
        let mut depth = if dcs >= 0.85 && ema >= 4.0 {
            8
        } else if dcs >= 0.65 && ema >= 2.6 {
            6
        } else if dcs >= 0.35 {
            4
        } else {
            3
        };
        if host_k >= 2 && host_src != DraftSource::None {
            if depth <= 3 {
                depth = 4;
            } else if depth == 4 && ema >= 2.6 {
                depth = 6;
            }
        }
        depth.min(max_d)
    }
}


#[inline]
pub(super) fn nc_should_use_host_pld(
    host_k: usize,
    host_src: DraftSource,
    max_host_k: usize,
    nc_spec_depth: u32,
    nc_spec_ema: f32,
    suffix_cooldown: u8,
) -> bool {
    if host_k < 2 || host_src == DraftSource::None {
        return false;
    }
    match host_src {
        DraftSource::Numeric | DraftSource::Grammar => {
            host_k >= 4
                || (host_k == 3 && nc_spec_ema < 5.0)
                || (host_k == 2 && nc_spec_ema < 3.2)
                || host_k == max_host_k
        }
        DraftSource::Suffix => {
            if host_k >= 8 {
                return true;
            }
            if suffix_cooldown > 0 {
                return false;
            }
            host_k >= 4
                || (host_k == 3 && nc_spec_depth <= 4 && nc_spec_ema < 3.5)
                || host_k == max_host_k
        }
        DraftSource::None => false,
    }
}

/// Route NemoChonk host drafts across the `step_nc_pld` (single-submit on-GPU embed, `k <= 7`,
/// ~5.05 ms) vs `verify_draft_tokens` (3-submit host embed + `Gemm`, `k <= 15`, ~7.8 ms) cliff.
/// Returns `Some(pld_k)` to use single-submit `step_nc_pld`, or `None` to use `verify_draft_tokens`.
#[inline]
pub(super) fn nc_host_pld_rpc_len(host_k: usize) -> Option<usize> {
    if host_k >= 12 {
        None
    } else {
        Some(host_k.min(7))
    }
}

/// Zero-cost host-hint promotion for NemoChonk's MTP depth ladder when MTP runs instead of PLD:
/// a non-preempting suffix/grammar/numeric match signals a locally structured region.
#[inline]
pub(super) fn nc_select_mtp_depth(
    base_depth: u32,
    max_d: u32,
    ema: f32,
    host_k: usize,
    host_src: DraftSource,
) -> u32 {
    let mut depth = base_depth;
    if host_k >= 2 && host_src != DraftSource::None {
        if depth <= 3 {
            depth = 4;
        } else if depth == 4 && ema >= 2.8 {
            depth = 6;
        }
    }
    depth.min(max_d)
}

/// Update NemoChonk's adaptive MTP ladder after an on-GPU MTP speculative round.
#[inline]
pub(super) fn nc_update_after_mtp(
    nc_spec_depth: &mut u32,
    nc_spec_ema: &mut f32,
    suffix_cooldown: &mut u8,
    used_depth: u32,
    acc: u32,
) {
    *suffix_cooldown = suffix_cooldown.saturating_sub(1);
    *nc_spec_ema = 0.65 * *nc_spec_ema + 0.35 * (acc as f32);
    match used_depth {
        3 => {
            if acc >= 3 {
                *nc_spec_depth = 4;
            }
        }
        4 => {
            if acc >= 4 {
                *nc_spec_depth = 6;
            } else if acc <= 1 && *nc_spec_ema < 1.65 {
                *nc_spec_depth = 3;
            }
        }
        6 => {
            if acc >= 6 {
                *nc_spec_depth = 8;
            } else if acc <= 2 || (acc <= 3 && *nc_spec_ema < 3.0) {
                *nc_spec_depth = 4;
            }
        }
        108 => {
            // 3-step 8-node Tree-MTP (max 4 tokens/step on A or B):
            // promote to linear spec6 when confidence rises (`acc >= 4 && ema >= 3.0`)!
            if acc >= 4 && *nc_spec_ema >= 3.0 {
                *nc_spec_depth = 6;
            } else {
                *nc_spec_depth = 4;
            }
        }
        _ => {
            // Avoid sawtooth `8 -> 6 -> 8` on `acc == 6` while EMA is hot (`T(8)/T(6) ~= 1.09x`).
            if acc <= 3 || (acc <= 4 && *nc_spec_ema < 4.5) {
                *nc_spec_depth = 4;
            } else if acc <= 5 || (acc <= 6 && *nc_spec_ema < 5.5) {
                *nc_spec_depth = 6;
            }
        }
    }
}

/// Choose multi-slot NemoChonk MTP speculative depth `D in 2..=4` such that `L * D <= 16`:
/// - `L in 1..=2`: up to `D = 4` (`B = 4..8`, `mb_verify_body`)
/// - `L in 3..=4`: `D = 2` by default (`B = 6..8`, `mb_verify_body` — avoids `mbver12` `+32%` step cost),
///   or up to `D = 3` (`B = 9..12`, `mb_verify16_body`) when `allow_d3` (`CHAOS_NC_MB_D3=1`) is set
/// - `L in 5..=8`: `D = 2` (`B = 10..16`, `mb_verify16_body`, CoPrune/AcceptMoE-enabled)
/// Gracefully downgrades to `D = 2..3` when any lane approaches `max_tokens` or `slot_max_seq`.
#[inline]
pub(super) fn nc_mb_spec_depth(l_cnt: usize, min_rem_head: usize, allow_d3: bool) -> Option<usize> {
    if !(1..=MAX_BATCH_SLOTS).contains(&l_cnt) || min_rem_head < 2 {
        return None;
    }
    let hw_cap = if l_cnt <= 2 {
        4
    } else if l_cnt <= 4 && allow_d3 {
        3
    } else {
        2
    };
    Some(hw_cap.min(min_rem_head))
}

/// Update NemoChonk's suffix cooldown & MTP momentum after a host PLD/grammar/numeric round.
#[inline]
pub(super) fn nc_update_after_host_pld(
    nc_spec_depth: &mut u32,
    nc_spec_ema: &mut f32,
    suffix_cooldown: &mut u8,
    host_src: DraftSource,
    acc: u32,
) {
    if host_src == DraftSource::Suffix {
        if acc <= 1 {
            *suffix_cooldown = 3;
        } else if acc >= 3 {
            *suffix_cooldown = 0;
        }
    }
    if acc >= 4 {
        *nc_spec_ema = 0.65 * *nc_spec_ema + 0.35 * (acc.min(8) as f32);
        if acc >= 6 && *nc_spec_depth < 6 {
            *nc_spec_depth = 6;
        } else if *nc_spec_depth < 4 {
            *nc_spec_depth = 4;
        }
    }
}


/// Target GPU time for an interleaved `B0` prefill chunk while decoders are streaming (90 ms).
pub(super) const B0_TARGET_NS: u64 = 90_000_000;
/// GPU time quantum per extra `Case B` decode round after a heavy `B0` prefill chunk (55 ms).
pub(super) const B0_COOLDOWN_UNIT_NS: u64 = 55_000_000;
/// Maximum remaining tokens for a prefix-hit or short prompt to preempt a long cold prefill.
pub(super) const B0_FAST_HIT_REM_TOK: usize = 512;
/// Maximum remaining tokens for a fast prefix-hit tail eligible for zero-cooldown batch join.
pub(super) const B0_FAST_TAIL_REM_TOK: usize = 64;
/// Maximum GPU step latency (45 ms) for a finished tail prefill to chain another fast tail without
/// waiting for a decode cooldown round.
pub(super) const B0_FAST_TAIL_NS: u64 = 45_000_000;
/// Cap consecutive zero-cooldown fast-tail joins so active decoders stay responsive (< 180 ms).
pub(super) const B0_MAX_FAST_CHAIN: u32 = 4;
/// Maximum consecutive fast-hit preemptions before serving one chunk of the FIFO head.
pub(super) const B0_MAX_FAST_PREEMPTS: u32 = 4;

/// Context-aware `pf_large` chunk budget (TileKV §3.4): scales down as preceding cached KV
/// context `next_idx` grows so deep prefix hits do not blow past the streaming TPOT budget.
#[inline]
pub(super) fn b0_tc_chunk_cap(
    pf_cap: usize,
    next_idx: usize,
    has_active_decoders: bool,
    last_over_budget: bool,
) -> usize {
    if !has_active_decoders {
        return pf_cap;
    }
    let ctx_cap = if next_idx < 8_192 {
        512
    } else if next_idx < 24_576 {
        256
    } else if next_idx < 49_152 {
        192
    } else {
        128
    };
    let cap = if last_over_budget {
        (ctx_cap / 2).max(96)
    } else {
        ctx_cap
    };
    pf_cap.min(cap)
}

/// Number of `Case B` decode rounds to run after a `B0` prefill step that took `dt_ns` while
/// decoders are streaming: `< 110 ms` keeps 1:1 alternation; heavier steps yield 2..=4 rounds.
#[inline]
pub(super) fn b0_cooldown_for_ns(dt_ns: u64) -> u32 {
    ((dt_ns / B0_COOLDOWN_UNIT_NS) as u32).clamp(1, 4)
}

/// Choose the next prefilling slot index from `(index, remaining_tokens)` pairs.
/// Prefers short prefix hits (`remaining <= B0_FAST_HIT_REM_TOK`) to finish and join `Case B`
/// decode quickly, with a hard `B0_MAX_FAST_PREEMPTS` cap so long cold misses never starve.
pub(super) fn select_b0_prefill_candidate(
    candidates: &[(usize, usize)],
    fast_preempts: u32,
) -> Option<(usize, bool)> {
    let &(fifo_idx, _) = candidates.first()?;
    if fast_preempts < B0_MAX_FAST_PREEMPTS
        && let Some(&(best_idx, _)) = candidates
            .iter()
            .filter(|&&(_, rem)| rem <= B0_FAST_HIT_REM_TOK)
            .min_by_key(|&&(idx, rem)| (rem, idx))
        && best_idx != fifo_idx
    {
        return Some((best_idx, true));
    }
    Some((fifo_idx, false))
}

/// Piecewise-linear acceptance probability `q = cal(j, p)` for DFlash2 draft position `j in 0..7`
/// across 11 confidence bins `p = i / 10` (calibrated from QEngine `[q4-dfl-adapt]` on Qwen4-35B-A3B).
pub(super) const DF2_CONF_CAL: [[f32; 11]; 7] = [
    [0.050, 0.062, 0.098, 0.188, 0.290, 0.353, 0.445, 0.535, 0.625, 0.804, 0.919],
    [0.050, 0.060, 0.096, 0.185, 0.252, 0.324, 0.434, 0.532, 0.643, 0.816, 0.935],
    [0.050, 0.060, 0.069, 0.075, 0.202, 0.367, 0.440, 0.497, 0.641, 0.853, 0.950],
    [0.050, 0.060, 0.088, 0.162, 0.256, 0.320, 0.422, 0.539, 0.665, 0.842, 0.936],
    [0.050, 0.060, 0.088, 0.166, 0.260, 0.339, 0.441, 0.539, 0.641, 0.827, 0.953],
    [0.050, 0.060, 0.088, 0.166, 0.260, 0.339, 0.441, 0.539, 0.641, 0.826, 0.950],
    [0.050, 0.060, 0.088, 0.166, 0.260, 0.339, 0.441, 0.539, 0.641, 0.828, 0.954],
];

/// Concave relative step cost `cost[k]` for verifying `k` drafts (`k = 0`: `decode_one`,
/// `k = 1..=7`: `ver(k+1)`). Calibrated to live GB202 `ver8 / dec1 ~= 1.94x` and updated online
/// via per-batch GPU timing EMA inside [`Scheduler`].
pub(super) const DF2_STEP_COSTS: [f32; 8] = [1.00, 1.35, 1.48, 1.59, 1.69, 1.78, 1.86, 1.94];

#[inline]
pub(super) fn df2_calibrated_accept(pos: usize, conf: f32) -> f32 {
    let x = conf.clamp(0.0, 1.0) * 10.0;
    let i = (x as usize).min(9);
    let frac = x - (i as f32);
    let row = &DF2_CONF_CAL[pos.min(6)];
    row[i] + (row[i + 1] - row[i]) * frac
}

/// Pick draft count `k in 0..=max_k` maximizing `E_k / costs[k]`, blending `DF2_CONF_CAL`
/// with per-session right-censored empirical `CurveK` (`arxiv:2612.05252`) acceptance rates.
pub(super) fn pick_adaptive_df2_k_curvek(
    confs: &[f32; 7],
    max_k: usize,
    costs: &[f32; 8],
    emp_acc: &[f32; 7],
    emp_obs: &[u32; 7],
) -> usize {
    let limit = max_k.min(7);
    let mut survival = 1.0f32;
    let mut expected = 1.0f32;
    let mut best_k = 0usize;
    let mut best_rate = 1.0 / costs[0].max(1e-3);
    for j in 0..limit {
        let p_cal = df2_calibrated_accept(j, confs[j]);
        let n = emp_obs[j] as f32;
        let p_eff = if n > 0.0 {
            let w = (n / (n + 10.0)).min(0.55);
            (1.0 - w) * p_cal + w * emp_acc[j]
        } else {
            p_cal
        };
        survival *= p_eff;
        expected += survival;
        let k = j + 1;
        let rate = expected / costs[k].max(1e-3);
        if rate > best_rate {
            best_rate = rate;
            best_k = k;
        }
    }
    best_k
}

#[cfg(test)]
pub(super) fn pick_adaptive_df2_k(confs: &[f32; 7], max_k: usize) -> usize {
    pick_adaptive_df2_k_curvek(confs, max_k, &DF2_STEP_COSTS, &[0.5; 7], &[0; 7])
}

/// Online batched throughput-curve estimator (`CurveK`, arxiv:2612.05252) for `Case B` (`B=2..8`).
/// Estimates right-censored per-position acceptance `pos_accept[0..7]` from verifier depths and
/// per-`(batch_size, k_blk)` GPU step latency EMA, selecting `k_blk in 1..=max_k` maximizing
/// `E[accepted(k_blk)] / T_step(B, k_blk)`.
pub(super) struct CurveKTracker {
    pub(super) pos_accept: [f32; 7],
    pub(super) step_us: [[f32; 8]; MAX_BATCH_SLOTS],
    rounds: u64,
}

impl CurveKTracker {
    pub(super) fn new() -> Self {
        let mut step_us = [[0.0f32; 8]; MAX_BATCH_SLOTS];
        for (bi, row) in step_us.iter_mut().enumerate() {
            let b = (bi + 1) as f32;
            // Base per-step latency prior grows weakly with B (`~7 ms` at B=1, `~10 ms` at B=8),
            // scaled by total verify tokens `(1 + 0.14 * B * (k - 1))` until live EMA calibrates.
            let base = 6800.0 + 380.0 * (b - 1.0);
            for (ki, cell) in row.iter_mut().enumerate() {
                let k = (ki + 1) as f32;
                let draft_overhead = if ki == 0 { 0.0 } else { 700.0 + 90.0 * b };
                *cell = base * (1.0 + 0.13 * (k - 1.0) * (1.0 + 0.18 * (b - 1.0))) + draft_overhead;
            }
        }
        Self {
            pos_accept: [0.74, 0.58, 0.45, 0.35, 0.28, 0.22, 0.18],
            step_us,
            rounds: 0,
        }
    }

    #[inline]
    pub(super) fn expected_tokens(&self, k_blk: usize) -> f32 {
        let mut survival = 1.0f32;
        let mut expected = 1.0f32;
        for &p in self.pos_accept.iter().take(k_blk.saturating_sub(1).min(7)) {
            survival *= p.clamp(0.02, 0.99);
            expected += survival;
        }
        expected
    }

    pub(super) fn pick_k_blk(&mut self, l_cnt: usize, max_k_blk: usize) -> usize {
        let b_idx = l_cnt.saturating_sub(1).min(MAX_BATCH_SLOTS - 1);
        let cap = max_k_blk.clamp(1, 8);
        let mut best_k = 1usize;
        let mut best_rate = 0.0f32;
        for k in 1..=cap {
            let rate = self.expected_tokens(k) / self.step_us[b_idx][k - 1].max(100.0);
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        self.rounds = self.rounds.wrapping_add(1);
        // Periodic right-censor exploration (+1 every 16 rounds) so higher draft depths stay calibrated.
        if (self.rounds & 0xF) == 0 && best_k < cap {
            best_k += 1;
        }
        best_k
    }

    pub(super) fn observe_step_us(&mut self, l_cnt: usize, k_blk: usize, dt_us: f32) {
        if dt_us <= 100.0 || k_blk == 0 || k_blk > 8 {
            return;
        }
        let b_idx = l_cnt.saturating_sub(1).min(MAX_BATCH_SLOTS - 1);
        let slot = &mut self.step_us[b_idx][k_blk - 1];
        *slot = 0.80 * *slot + 0.20 * dt_us;
    }

    pub(super) fn observe_round(&mut self, l_cnt: usize, k_blk: usize, accepted_per_lane: &[usize], dt_us: f32) {
        self.observe_step_us(l_cnt, k_blk, dt_us);
        let n_drafts = k_blk.saturating_sub(1).min(7);
        for &acc in accepted_per_lane {
            for j in 0..n_drafts {
                let obs = if j + 1 < acc {
                    1.0f32
                } else if j + 1 == acc {
                    0.0f32
                } else {
                    break; // right-censored
                };
                self.pos_accept[j] = 0.90 * self.pos_accept[j] + 0.10 * obs;
            }
        }
    }
}

/// Online per-depth commitment probability EMA (`p_d[1..8]`) for AcceptMoE (`arxiv:2608.02989`).
/// Tracks right-censored conditional acceptance `cond_acc[0..7]` across solo and multi-batch
/// NemoChonk speculative rounds, and emits an updated `SCALAR_ACCEPT_PROB` table at most once
/// every `PUSH_INTERVAL_ROUNDS` (64) steps when `max_d |p_d - last_pushed[d]| > PUSH_MIN_DELTA`.
pub(super) struct AcceptMoETracker {
    pub(super) cfg: u32,
    cond_acc: [f32; 7],
    last_pushed: [f32; 8],
    rounds_since_push: u32,
}

impl AcceptMoETracker {
    const PUSH_INTERVAL_ROUNDS: u32 = 64;
    const PUSH_MIN_DELTA: f32 = 0.03;

    pub(super) fn new(cfg: u32) -> Self {
        let p_q8 = (cfg >> 8) & 0xFF;
        let p_step = if (20..=99).contains(&p_q8) {
            (p_q8 as f32) * 0.01
        } else {
            0.72
        };
        let mut last_pushed = [1.0f32; 8];
        let mut surv = 1.0f32;
        for slot in last_pushed.iter_mut().skip(1) {
            surv = (surv * p_step).clamp(0.02, 0.99);
            *slot = surv;
        }
        Self {
            cfg,
            cond_acc: [p_step; 7],
            last_pushed,
            rounds_since_push: 0,
        }
    }

    #[inline]
    pub(super) fn is_active(&self) -> bool {
        (self.cfg & inference::nemochonk::COPRUNE_ACCEPTMOE_FLAG) != 0
    }

    #[inline]
    pub(super) fn current_probs(&self) -> [f32; 8] {
        let mut out = [1.0f32; 8];
        let mut surv = 1.0f32;
        for d in 1..8 {
            surv = (surv * self.cond_acc[d - 1]).clamp(0.02, 0.99);
            out[d] = surv;
        }
        out
    }

    /// Update right-censored per-position acceptance from one GPU step (`1..=8` lanes at `verify_depth`)
    /// and return `Some(probs)` when a periodic `SCALAR_ACCEPT_PROB` refresh should be pushed.
    pub(super) fn observe_batch(&mut self, verify_depth: usize, accepted_per_lane: &[usize]) -> Option<[f32; 8]> {
        if !self.is_active() || verify_depth < 2 || accepted_per_lane.is_empty() {
            return None;
        }
        let n_drafts = verify_depth.saturating_sub(1).min(7);
        for &acc in accepted_per_lane {
            for j in 0..n_drafts {
                let obs = if j + 1 < acc {
                    1.0f32
                } else if j + 1 == acc {
                    0.0f32
                } else {
                    break; // right-censored
                };
                self.cond_acc[j] = (0.94 * self.cond_acc[j] + 0.06 * obs).clamp(0.05, 0.99);
            }
        }
        self.rounds_since_push = self.rounds_since_push.saturating_add(1);
        if self.rounds_since_push < Self::PUSH_INTERVAL_ROUNDS {
            return None;
        }
        self.rounds_since_push = 0;
        let cur = self.current_probs();
        let max_delta = (1..8)
            .map(|d| (cur[d] - self.last_pushed[d]).abs())
            .fold(0.0f32, f32::max);
        if max_delta > Self::PUSH_MIN_DELTA {
            self.last_pushed = cur;
            Some(cur)
        } else {
            None
        }
    }
}


/// - Spine nodes `0..S-1` (`8 <= S <= 15`) come first with `parent[i] = i - 1`.
/// - Off-spine fork nodes `S..batch-1` (`<= 8` nodes) follow in topological order (`parent[i] < i`).
pub(super) fn build_q4_tree(
    t1: &Q4TreeDraft,
    t2: Option<&Q4TreeDraft>,
    max_b: usize,
    min_prob: f32,
) -> (Q4TreeDraft, usize) {
    let max_b = max_b.clamp(8, 16);
    if t2.is_none() {
        let mut batch = 8usize;
        while batch < max_b && t1.prob[batch] >= min_prob {
            batch += 1;
        }
        return (*t1, batch);
    }
    let t2 = t2.unwrap();
    let p_anchor2 = t1.prob[7];
    let extra_budget = max_b - 8;
    let mut take_s2 = 0usize;
    let mut take_f1 = [false; 16];
    let mut taken = 0usize;
    while taken < extra_budget {
        // Best next Stage-2 spine token (`take_s2 + 1`, 1..=7)
        let s2_score = if take_s2 < 7 {
            p_anchor2 * t2.prob[take_s2 + 1]
        } else {
            -1.0f32
        };
        // Best next eligible Stage-1 fork node (parent already taken)
        let mut best_f1_idx = None;
        let mut best_f1_score = -1.0f32;
        for n in 8..16 {
            if take_f1[n] {
                continue;
            }
            let p = t1.parent[n] as usize;
            if p >= 16 {
                continue;
            }
            if p < 8 || take_f1[p] {
                let sc = t1.prob[n];
                if sc > best_f1_score {
                    best_f1_score = sc;
                    best_f1_idx = Some(n);
                }
            }
        }
        if s2_score >= best_f1_score && s2_score >= min_prob && take_s2 < 7 {
            take_s2 += 1;
            taken += 1;
        } else if let Some(n) = best_f1_idx
            && best_f1_score >= min_prob
        {
            take_f1[n] = true;
            taken += 1;
        } else {
            break;
        }
    }

    let mut out = Q4TreeDraft::default();
    let mut old_to_new = [0u32; 16];
    // 1. Stage-1 spine 0..8
    for i in 0..8 {
        out.tok[i] = t1.tok[i];
        out.parent[i] = if i == 0 { u32::MAX } else { (i - 1) as u32 };
        out.depth[i] = i as u32;
        out.anc_mask[i] = (1u32 << (i + 1)) - 1;
        out.prob[i] = t1.prob[i];
        old_to_new[i] = i as u32;
    }
    let mut cur = 8usize;
    // 2. Stage-2 spine extension 8..8+take_s2
    for k in 1..=take_s2 {
        out.tok[cur] = t2.tok[k];
        out.parent[cur] = (cur - 1) as u32;
        out.depth[cur] = cur as u32;
        out.anc_mask[cur] = out.anc_mask[cur - 1] | (1u32 << cur);
        out.prob[cur] = p_anchor2 * t2.prob[k];
        cur += 1;
    }
    // 3. Stage-1 off-spine forks (ascending t1 index preserves topological order)
    for n in 8..16 {
        if !take_f1[n] {
            continue;
        }
        let np = old_to_new[t1.parent[n] as usize];
        out.tok[cur] = t1.tok[n];
        out.parent[cur] = np;
        out.depth[cur] = out.depth[np as usize] + 1;
        out.anc_mask[cur] = out.anc_mask[np as usize] | (1u32 << cur);
        out.prob[cur] = t1.prob[n];
        old_to_new[n] = cur as u32;
        cur += 1;
    }
    (out, cur)
}

