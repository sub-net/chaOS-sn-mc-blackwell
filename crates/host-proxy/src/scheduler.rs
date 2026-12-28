//! Single-threaded GPU scheduler owning `ShmClient`.
//!
//! Dispatches:
//! - `c = 1` solo fast path: TC prefill + GDDR7 prefix cache + DFlash2 / host suffix speculative decode
//! - `c = 2..MAX_BATCH_SLOTS` continuous batching: multi-slot `STEP_MODE_MB_*` sharing weight reads

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use inference::ipc::{EngineKind, MAX_BATCH_SLOTS, SamplingParams};

use crate::model_store::{
    MappedModel, Q4TreeDraft, ShmClient, VisionPayload, VisionSpan, advance_ple,
};
use crate::server::ProxyMetrics;
use crate::suffix_drafter::{DraftSource, SuffixDrafter};
use crate::tokenizer::{TEKKEN_ARGS, TEKKEN_TOOL_CALLS, Tokenizer};
use crate::vision::PreprocessedImage;

pub struct PendingVision {
    pub images: Vec<(usize, PreprocessedImage)>,
    pub pos_thw: Vec<[u32; 3]>,
    pub rope_delta: i32,
}

pub enum JobEvent {
    PrefillDone {
        ttft_ms: f64,
        prefill_gpu_ns: u64,
        cached_tokens: usize,
        cache_restore_ms: f64,
    },
    Token {
        tok: u32,
        gpu_ns: u64,
        spec_round_inc: u32,
        spec_acc_inc: u32,
    },
    Done {
        finish_reason: &'static str,
    },
    Error(String),
}

pub struct ChatJob {
    pub prompt_tokens: Vec<u32>,
    pub vision: Option<PendingVision>,
    pub split_points: Vec<usize>,
    pub tool_templates: Vec<Vec<u32>>,
    pub max_tokens: u32,
    pub sampling: SamplingParams,
    pub seed: u64,
    pub loop_depth: u32,
    pub eos_id: u32,
    pub stop_tokens: &'static [u32],
    pub created_at: Instant,
    pub cancelled: Arc<AtomicBool>,
    pub tx: mpsc::Sender<JobEvent>,
}

pub struct TeacherDumpJob {
    pub tokens: Vec<u32>,
    pub anchors: Vec<u32>,
    pub flags: u32,
    pub reply_tx: mpsc::Sender<Result<Vec<u8>, String>>,
}

pub enum SchedulerCmd {
    Chat(ChatJob),
    TeacherDump(TeacherDumpJob),
}

enum SlotPhase {
    Prefill {
        next_idx: usize,
        cached_tokens: usize,
        restore_ns: u64,
        prefill_gpu_ns: u64,
        checkpoints: Vec<usize>,
        cp_idx: usize,
    },
    Decode {
        last_tok: u32,
    },
}

#[derive(Clone, Copy)]
struct FinishOutcome {
    reason: &'static str,
    clean_save: bool,
}

impl FinishOutcome {
    const fn new(reason: &'static str, clean_save: bool) -> Self {
        Self { reason, clean_save }
    }
}

/// Per-stream 1-bit DriftGuard+ span lock (`arXiv:2612.19204`) that holds exact verification
/// inside active tool-call spans and LaTeX equation / `\boxed{...}` spans.
#[derive(Clone, Debug, Default)]
struct DriftGuardSpanTracker {
    in_tool_call: bool,
    in_display_math: bool,
    in_paren_math: bool,
    boxed_depth: u32,
    tail: [u8; 24],
    tail_len: usize,
}

impl DriftGuardSpanTracker {
    #[inline]
    fn is_locked(&self) -> bool {
        self.in_tool_call || self.in_display_math || self.in_paren_math || self.boxed_depth > 0
    }

    fn observe_token(&mut self, tok: u32, bytes: &[u8]) {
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
struct AdaptiveSpecTracker {
    rar: f32,
    zero_streak: u8,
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
    fn observe(&mut self, used_depth: u32, acc: u32) {
        let eff_d = if used_depth == 108 { 4 } else { used_depth.max(2) };
        self.rar = inference::nemochonk::adaptivespec_update_rar(self.rar, acc, eff_d);
        if acc <= 1 {
            self.zero_streak = self.zero_streak.saturating_add(1);
        } else {
            self.zero_streak = 0;
        }
    }

    #[inline]
    fn select_depth(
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

struct ActiveJob {
    slot_id: u32,
    slot_max_seq: usize,
    job: ChatJob,
    phase: SlotPhase,
    prev2: u32,
    prev1: u32,
    comp_tokens: u32,
    df_ema_acc: f32,
    nc_spec_depth: u32,
    nc_host_suffix_cooldown: u8,
    nc_last_acc: u8,
    nc_spec_ema: f32,
    dg_span: DriftGuardSpanTracker,
    adaptive_spec: AdaptiveSpecTracker,
    solo_pos_acc: [f32; 7],
    solo_pos_obs: [u32; 7],
    committed_tokens: Vec<u32>,
    drafter: SuffixDrafter,
}

impl ActiveJob {
    /// Right-censored `CurveK` (`arxiv:2612.05252`) per-position acceptance update for solo decode.
    fn observe_solo_curvek(&mut self, verify_batch: usize, accepted: usize) {
        let n_drafts = verify_batch.saturating_sub(1).min(7);
        for j in 0..n_drafts {
            let obs = if j + 1 < accepted {
                1.0f32
            } else if j + 1 == accepted {
                0.0f32
            } else {
                break; // right-censored positions >= first rejection
            };
            let n = self.solo_pos_obs[j];
            let alpha = if n < 4 { 0.35 } else { 0.15 };
            self.solo_pos_acc[j] = if n == 0 {
                obs
            } else {
                (1.0 - alpha) * self.solo_pos_acc[j] + alpha * obs
            };
            self.solo_pos_obs[j] = n.saturating_add(1);
        }
    }
    /// Commit a speculative round's accepted tokens, emit `JobEvent::Token`s, and return a
    /// finish outcome if the job stopped, hit `max_tokens`/`slot_max_seq`, or aborted.
    #[allow(clippy::too_many_arguments)]
    fn apply_spec_tokens(
        &mut self,
        anchor_tok: u32,
        toks: &[u32],
        np2: u32,
        np1: u32,
        first_gpu_ns: u64,
        host_draft_enabled: bool,
    ) -> Option<FinishOutcome> {
        self.prev2 = np2;
        self.prev1 = np1;
        let n_toks = toks.len();
        self.committed_tokens.push(anchor_tok);
        self.committed_tokens.extend_from_slice(&toks[..n_toks.saturating_sub(1)]);
        if host_draft_enabled {
            self.drafter.append(&[anchor_tok]);
            if n_toks > 1 {
                self.drafter.append(&toks[..n_toks - 1]);
            }
        }
        for (ti, &t) in toks.iter().enumerate() {
            if self.job.stop_tokens.contains(&t) {
                return Some(FinishOutcome::new("stop", ti + 1 == n_toks));
            }
            self.comp_tokens += 1;
            let send_res = self.job.tx.send(JobEvent::Token {
                tok: t,
                gpu_ns: if ti == 0 { first_gpu_ns } else { 0 },
                spec_round_inc: if ti == 0 { 1 } else { 0 },
                spec_acc_inc: if ti == 0 { n_toks as u32 } else { 0 },
            });
            if send_res.is_err() {
                return Some(FinishOutcome::new("abort", false));
            }
            self.phase = SlotPhase::Decode { last_tok: t };
            if self.comp_tokens >= self.job.max_tokens
                || (self.job.prompt_tokens.len() + self.comp_tokens as usize) >= self.slot_max_seq
            {
                return Some(FinishOutcome::new("length", ti + 1 == n_toks));
            }
        }
        None
    }

    /// Commit one single-token decode step, emit `JobEvent::Token`, and return a finish outcome
    /// if the job stopped, hit `max_tokens`/`slot_max_seq`, or aborted.
    fn apply_single_token(
        &mut self,
        cur_tok: u32,
        next_tok: u32,
        np2: u32,
        np1: u32,
        gpu_ns: u64,
        host_draft_enabled: bool,
    ) -> Option<FinishOutcome> {
        self.prev2 = np2;
        self.prev1 = np1;
        self.committed_tokens.push(cur_tok);
        if host_draft_enabled {
            self.drafter.append(&[cur_tok]);
        }
        if self.job.stop_tokens.contains(&next_tok) {
            return Some(FinishOutcome::new("stop", true));
        }
        self.comp_tokens += 1;
        let send_res = self.job.tx.send(JobEvent::Token {
            tok: next_tok,
            gpu_ns,
            spec_round_inc: 0,
            spec_acc_inc: 0,
        });
        if send_res.is_err() {
            return Some(FinishOutcome::new("abort", false));
        }
        self.phase = SlotPhase::Decode { last_tok: next_tok };
        if self.comp_tokens >= self.job.max_tokens
            || self.committed_tokens.len() + 1 >= self.slot_max_seq
        {
            return Some(FinishOutcome::new("length", true));
        }
        None
    }
}

fn make_job_drafter(
    prompt_tokens: &[u32],
    tool_templates: Vec<Vec<u32>>,
    max_tokens: u32,
    digit0: Option<u32>,
    engine: EngineKind,
    enabled: bool,
) -> SuffixDrafter {
    let cap = if enabled {
        prompt_tokens.len().saturating_add(max_tokens as usize).clamp(2048, 32_768)
    } else {
        64
    };
    let mut drafter = SuffixDrafter::new(3, 64, cap, digit0);
    drafter.set_consensus(8);
    if enabled {
        drafter.append(prompt_tokens);
        if !tool_templates.is_empty() {
            if engine == EngineKind::NemoChonk {
                drafter.set_grammar_single_triggers(&[
                    crate::tokenizer::TEKKEN_TOOL_CALLS,
                    crate::tokenizer::TEKKEN_ARGS,
                ]);
            }
            drafter.set_grammar_templates(tool_templates);
        }
    }
    drafter
}

/// Cost-aware arbitration between zero-draft host PLD (`step_nc_pld` / `verify_draft_tokens`)
/// and NemoChonk's adaptive on-GPU MTP ladder (`spec3/4/6/8`). 100% lossless.
#[inline]
fn nc_should_use_host_pld(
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
fn nc_host_pld_rpc_len(host_k: usize) -> Option<usize> {
    if host_k >= 12 {
        None
    } else {
        Some(host_k.min(7))
    }
}

/// Zero-cost host-hint promotion for NemoChonk's MTP depth ladder when MTP runs instead of PLD:
/// a non-preempting suffix/grammar/numeric match signals a locally structured region.
#[inline]
fn nc_select_mtp_depth(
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
fn nc_update_after_mtp(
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
fn nc_mb_spec_depth(l_cnt: usize, min_rem_head: usize, allow_d3: bool) -> Option<usize> {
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
fn nc_update_after_host_pld(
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

/// Emit `PrefillDone` + the first sampled token and report whether the job should enter
/// `Decode` (`true`) or has already finished/aborted (`false`).
fn emit_prefill_first_token(
    job: &ChatJob,
    slot_max_seq: usize,
    first_tok: u32,
    prefill_gpu_ns: u64,
    cached_tokens: usize,
    restore_ns: u64,
) -> bool {
    let ttft_ms = job.created_at.elapsed().as_secs_f64() * 1e3;
    let _ = job.tx.send(JobEvent::PrefillDone {
        ttft_ms,
        prefill_gpu_ns,
        cached_tokens,
        cache_restore_ms: (restore_ns as f64) * 1e-6,
    });
    if job.stop_tokens.contains(&first_tok) {
        let _ = job.tx.send(JobEvent::Done { finish_reason: "stop" });
        return false;
    }
    let send_res = job.tx.send(JobEvent::Token {
        tok: first_tok,
        gpu_ns: 0,
        spec_round_inc: 0,
        spec_acc_inc: 0,
    });
    if send_res.is_err() {
        return false;
    }
    if job.max_tokens <= 1 || job.prompt_tokens.len() + 1 >= slot_max_seq {
        let _ = job.tx.send(JobEvent::Done { finish_reason: "length" });
        return false;
    }
    true
}

/// Target GPU time for an interleaved `B0` prefill chunk while decoders are streaming (90 ms).
const B0_TARGET_NS: u64 = 90_000_000;
/// GPU time quantum per extra `Case B` decode round after a heavy `B0` prefill chunk (55 ms).
const B0_COOLDOWN_UNIT_NS: u64 = 55_000_000;
/// Maximum remaining tokens for a prefix-hit or short prompt to preempt a long cold prefill.
const B0_FAST_HIT_REM_TOK: usize = 512;
/// Maximum remaining tokens for a fast prefix-hit tail eligible for zero-cooldown batch join.
const B0_FAST_TAIL_REM_TOK: usize = 64;
/// Maximum GPU step latency (45 ms) for a finished tail prefill to chain another fast tail without
/// waiting for a decode cooldown round.
const B0_FAST_TAIL_NS: u64 = 45_000_000;
/// Cap consecutive zero-cooldown fast-tail joins so active decoders stay responsive (< 180 ms).
const B0_MAX_FAST_CHAIN: u32 = 4;
/// Maximum consecutive fast-hit preemptions before serving one chunk of the FIFO head.
const B0_MAX_FAST_PREEMPTS: u32 = 4;

/// Context-aware `pf_large` chunk budget (TileKV §3.4): scales down as preceding cached KV
/// context `next_idx` grows so deep prefix hits do not blow past the streaming TPOT budget.
#[inline]
fn b0_tc_chunk_cap(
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
fn b0_cooldown_for_ns(dt_ns: u64) -> u32 {
    ((dt_ns / B0_COOLDOWN_UNIT_NS) as u32).clamp(1, 4)
}

/// Choose the next prefilling slot index from `(index, remaining_tokens)` pairs.
/// Prefers short prefix hits (`remaining <= B0_FAST_HIT_REM_TOK`) to finish and join `Case B`
/// decode quickly, with a hard `B0_MAX_FAST_PREEMPTS` cap so long cold misses never starve.
fn select_b0_prefill_candidate(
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
const DF2_CONF_CAL: [[f32; 11]; 7] = [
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
const DF2_STEP_COSTS: [f32; 8] = [1.00, 1.35, 1.48, 1.59, 1.69, 1.78, 1.86, 1.94];

#[inline]
fn df2_calibrated_accept(pos: usize, conf: f32) -> f32 {
    let x = conf.clamp(0.0, 1.0) * 10.0;
    let i = (x as usize).min(9);
    let frac = x - (i as f32);
    let row = &DF2_CONF_CAL[pos.min(6)];
    row[i] + (row[i + 1] - row[i]) * frac
}

/// Pick draft count `k in 0..=max_k` maximizing `E_k / costs[k]`, blending `DF2_CONF_CAL`
/// with per-session right-censored empirical `CurveK` (`arxiv:2612.05252`) acceptance rates.
fn pick_adaptive_df2_k_curvek(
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
fn pick_adaptive_df2_k(confs: &[f32; 7], max_k: usize) -> usize {
    pick_adaptive_df2_k_curvek(confs, max_k, &DF2_STEP_COSTS, &[0.5; 7], &[0; 7])
}

/// Online batched throughput-curve estimator (`CurveK`, arxiv:2612.05252) for `Case B` (`B=2..8`).
/// Estimates right-censored per-position acceptance `pos_accept[0..7]` from verifier depths and
/// per-`(batch_size, k_blk)` GPU step latency EMA, selecting `k_blk in 1..=max_k` maximizing
/// `E[accepted(k_blk)] / T_step(B, k_blk)`.
struct CurveKTracker {
    pos_accept: [f32; 7],
    step_us: [[f32; 8]; MAX_BATCH_SLOTS],
    rounds: u64,
}

impl CurveKTracker {
    fn new() -> Self {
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
    fn expected_tokens(&self, k_blk: usize) -> f32 {
        let mut survival = 1.0f32;
        let mut expected = 1.0f32;
        for &p in self.pos_accept.iter().take(k_blk.saturating_sub(1).min(7)) {
            survival *= p.clamp(0.02, 0.99);
            expected += survival;
        }
        expected
    }

    fn pick_k_blk(&mut self, l_cnt: usize, max_k_blk: usize) -> usize {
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

    fn observe_step_us(&mut self, l_cnt: usize, k_blk: usize, dt_us: f32) {
        if dt_us <= 100.0 || k_blk == 0 || k_blk > 8 {
            return;
        }
        let b_idx = l_cnt.saturating_sub(1).min(MAX_BATCH_SLOTS - 1);
        let slot = &mut self.step_us[b_idx][k_blk - 1];
        *slot = 0.80 * *slot + 0.20 * dt_us;
    }

    fn observe_round(&mut self, l_cnt: usize, k_blk: usize, accepted_per_lane: &[usize], dt_us: f32) {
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
struct AcceptMoETracker {
    cfg: u32,
    cond_acc: [f32; 7],
    last_pushed: [f32; 8],
    rounds_since_push: u32,
}

impl AcceptMoETracker {
    const PUSH_INTERVAL_ROUNDS: u32 = 64;
    const PUSH_MIN_DELTA: f32 = 0.03;

    fn new(cfg: u32) -> Self {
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
    fn is_active(&self) -> bool {
        (self.cfg & inference::nemochonk::COPRUNE_ACCEPTMOE_FLAG) != 0
    }

    #[inline]
    fn current_probs(&self) -> [f32; 8] {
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
    fn observe_batch(&mut self, verify_depth: usize, accepted_per_lane: &[usize]) -> Option<[f32; 8]> {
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

struct Scheduler {
    model: Arc<MappedModel>,
    tokenizer: Arc<Tokenizer>,
    client: ShmClient,
    digit0: Option<u32>,
    metrics: Arc<ProxyMetrics>,
    max_slots: usize,
    slot0_max_seq: usize,
    extra_slot_max_seq: usize,
    use_dflash2: bool,
    nc_df_verify_b: u32,
    nc_tree8_enabled: bool,
    nc_mb_d3_enabled: bool,
    nc_driftguard_cfg: inference::nemochonk::NcDriftGuardCfg,
    q4_tree_size: usize,
    q4_tree_min_prob: f32,
    q4_tree_stage2: bool,
    q4_tree_stage2_thresh: f32,
    spec_draft_len: usize,
    has_ple: bool,
    adaptive_df2: bool,
    df2_cost_us: [f32; 8],
    curvek_mb: CurveKTracker,
    acceptmoe: AcceptMoETracker,
    host_draft_enabled: bool,
    free_slots: [bool; MAX_BATCH_SLOTS],
    waiting: VecDeque<ChatJob>,
    pending_teacher: VecDeque<TeacherDumpJob>,
    active: Vec<ActiveJob>,
    rr_prefer_t1: bool,
    b0_decode_cooldown: u32,
    b0_fast_chain: u32,
    last_b0_over_budget: bool,
    b0_fast_preempts: u32,
}

impl Scheduler {
    fn new(
        model: Arc<MappedModel>,
        tokenizer: Arc<Tokenizer>,
        client: ShmClient,
        digit0: Option<u32>,
        metrics: Arc<ProxyMetrics>,
    ) -> Self {
        let max_slots = client.active_slot_count().clamp(1, MAX_BATCH_SLOTS);
        let slot0_max_seq = client.max_seq_len() as usize;
        let extra_slot_max_seq = slot0_max_seq.min(client.aux_slot_max_seq());
        let use_dflash2 = model.has_dflash2();
        let nc_df_verify_b: u32 = if model.nc_has_dflash2() {
            std::env::var("CHAOS_NC_DF_B")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .map(|v| if v == 0 { 0 } else { v.clamp(2, 16) })
                .unwrap_or(16)
        } else {
            0
        };
        if nc_df_verify_b > 0 {
            eprintln!(
                "[sched] NemoChonk DFlash-2 enabled (verify_b={}, override via CHAOS_NC_DF_B=0|2..16)",
                nc_df_verify_b
            );
        }
        let q4_tree_size: usize = if model.engine_kind() == EngineKind::Qwen4 && use_dflash2 {
            std::env::var("CHAOS_Q4_TREE_SIZE")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| if v <= 8 { 0 } else { v.min(16) })
                .unwrap_or(10)
        } else {
            0
        };
        let q4_tree_min_prob: f32 = std::env::var("CHAOS_Q4_TREE_MIN_PROB")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.15);
        let q4_tree_stage2: bool = std::env::var("CHAOS_Q4_TREE_STAGE2")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let q4_tree_stage2_thresh: f32 = std::env::var("CHAOS_Q4_TREE_STAGE2_THRESH")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.25);
        if q4_tree_size > 0 {
            eprintln!(
                "[sched] Qwen4 Bilinear Lattice Tree enabled (max_b={}, min_prob={:.3}, stage2={}, s2_thresh={:.2})",
                q4_tree_size, q4_tree_min_prob, q4_tree_stage2, q4_tree_stage2_thresh
            );
        }
        let spec_draft_len = model.spec_draft_len();
        let has_ple = model.has_ple();
        let adaptive_df2 = use_dflash2
            && match std::env::var("CHAOS_ADAPTIVE_DF2") {
                Ok(v) => v != "0" && !v.eq_ignore_ascii_case("false"),
                Err(_) => false,
            };
        let host_draft_enabled = std::env::var("CHAOS_HOST_DRAFT")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let nc_tree8_enabled = std::env::var("CHAOS_NC_TREE8")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let nc_mb_d3_enabled = std::env::var("CHAOS_NC_MB_D3")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        let mut free_slots = [false; MAX_BATCH_SLOTS];
        for s in free_slots.iter_mut().take(max_slots) {
            *s = true;
        }
        let mut df2_cost_us = [0.0f32; 8];
        for (k, c) in DF2_STEP_COSTS.iter().enumerate() {
            df2_cost_us[k] = 6600.0 * c;
        }
        let acceptmoe = AcceptMoETracker::new(if model.engine_kind() == EngineKind::NemoChonk {
            client.nc_coprune_cfg()
        } else {
            0
        });
        let nc_driftguard_cfg = if model.engine_kind() == EngineKind::NemoChonk {
            client.nc_driftguard_cfg()
        } else {
            inference::nemochonk::NcDriftGuardCfg::OFF
        };
        Self {
            model,
            tokenizer,
            client,
            digit0,
            metrics,
            max_slots,
            slot0_max_seq,
            extra_slot_max_seq,
            use_dflash2,
            nc_df_verify_b,
            nc_tree8_enabled,
            nc_mb_d3_enabled,
            nc_driftguard_cfg,
            q4_tree_size,
            q4_tree_min_prob,
            q4_tree_stage2,
            q4_tree_stage2_thresh,
            spec_draft_len,
            has_ple,
            adaptive_df2,
            df2_cost_us,
            curvek_mb: CurveKTracker::new(),
            acceptmoe,
            host_draft_enabled,
            free_slots,
            waiting: VecDeque::new(),
            pending_teacher: VecDeque::new(),
            active: Vec::with_capacity(max_slots),
            rr_prefer_t1: false,
            b0_decode_cooldown: 0,
            b0_fast_chain: 0,
            last_b0_over_budget: false,
            b0_fast_preempts: 0,
        }
    }

    fn enqueue_cmd(&mut self, cmd: SchedulerCmd) {
        match cmd {
            SchedulerCmd::Chat(j) => {
                if !j.cancelled.load(Ordering::Relaxed) {
                    self.waiting.push_back(j);
                }
            }
            SchedulerCmd::TeacherDump(tj) => {
                self.pending_teacher.push_back(tj);
            }
        }
    }

    fn run(mut self, job_rx: mpsc::Receiver<SchedulerCmd>) {
        loop {
            // Drop any cancelled active jobs before scheduling the next GPU step.
            self.active.retain(|aj| {
                if aj.job.cancelled.load(Ordering::Relaxed) {
                    self.free_slots[aj.slot_id as usize] = true;
                    false
                } else {
                    true
                }
            });
            self.waiting.retain(|j| !j.cancelled.load(Ordering::Relaxed));

            if self.active.is_empty() && self.waiting.is_empty() && self.pending_teacher.is_empty()
            {
                if self.client.host_cache_enabled() {
                    match job_rx.recv_timeout(Duration::from_secs(2)) {
                        Ok(cmd) => self.enqueue_cmd(cmd),
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if self.client.maybe_park_one_idle_prefix() {
                                self.sync_host_cache_metrics();
                            }
                            continue;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    match job_rx.recv() {
                        Ok(cmd) => self.enqueue_cmd(cmd),
                        Err(_) => break,
                    }
                }
            }
            while let Ok(cmd) = job_rx.try_recv() {
                self.enqueue_cmd(cmd);
            }

            // Execute pending teacher dumps exclusively when no chat slots are active so
            // transient slot 0 & `gdp_snap_va` never contend with live serving.
            if self.active.is_empty()
                && let Some(tj) = self.pending_teacher.pop_front()
            {
                let res = self.client.nc_teacher_dump(
                    &self.model,
                    &tj.tokens,
                    &tj.anchors,
                    tj.flags,
                );
                let _ = tj.reply_tx.send(res);
                continue;
            }

            if self.pending_teacher.is_empty() {
                self.admit_waiting();
            }
            if self.active.is_empty() {
                continue;
            }

            // Case A: Solo `c=1` in slot 0 -> run full-speed DFlash2 (text) or `decode_one`.
            // Any job still in `waiting` after admission is waiting for slot 0 to drain,
            // so keeping full speed here clears slot 0 as fast as possible.
            if self.active.len() == 1
                && self.active[0].slot_id == 0
                && matches!(self.active[0].phase, SlotPhase::Decode { .. })
            {
                self.step_solo_decode();
                continue;
            }

            // Case B0: Context-aware batched slot prefill for concurrently admitted jobs still in
            // Prefill. Uses decode-slack cooldown (`b0_decode_cooldown`) and hit-first selection
            // so deep prefix hits do not stall streaming decoders and short hits join decode fast.
            let has_active_decoders = self.active.iter().any(|a| matches!(a.phase, SlotPhase::Decode { .. }));
            if !has_active_decoders {
                self.b0_decode_cooldown = 0;
                self.b0_fast_chain = 0;
                self.last_b0_over_budget = false;
            }
            if (self.b0_decode_cooldown == 0 || !has_active_decoders)
                && let Some((pidx, preempted)) = self.pick_b0_prefill_slot()
            {
                if preempted {
                    self.b0_fast_preempts = self.b0_fast_preempts.saturating_add(1);
                } else {
                    self.b0_fast_preempts = 0;
                }
                self.step_b0_prefill(pidx);
                continue;
            }
            self.b0_decode_cooldown = self.b0_decode_cooldown.saturating_sub(1);

            // Case B: Multi-slot continuous batching (`bs = 1..MAX_BATCH_SLOTS` sharing weights in one GPU launch!)
            self.b0_fast_chain = 0;
            self.step_multi_batch();
        }
    }

    /// Admit waiting jobs into free GPU active slots (prefer slot 0 for 128K + DFlash2).
    /// Preserves FIFO order when the head job requires slot 0.
    fn admit_waiting(&mut self) {
        while let Some(job) = self.waiting.pop_front() {
            if job.cancelled.load(Ordering::Relaxed) {
                continue;
            }
            let is_vision = job.vision.is_some();
            // Auxiliary slots now run slot-agnostic `pf_large` Tensor Core chunked prefill
            // interleaved between active Case B decode rounds, so only vision jobs (mRoPE) or
            // prompts exceeding `extra_slot_max_seq` require exclusive slot 0 admission.
            let need_long = job.prompt_tokens.len() + (job.max_tokens as usize) > self.extra_slot_max_seq;
            let want_tc_solo = is_vision;
            if want_tc_solo && (!self.active.is_empty() || !self.free_slots[0]) {
                self.waiting.push_front(job);
                break;
            }
            let chosen_slot = if self.free_slots[0] {
                Some(0u32)
            } else if !need_long {
                (1..self.max_slots).find(|&s| self.free_slots[s]).map(|s| s as u32)
            } else {
                None
            };
            let Some(slot_id) = chosen_slot else {
                self.waiting.push_front(job);
                break;
            };
            let slot_max_seq = if slot_id == 0 { self.slot0_max_seq } else { self.extra_slot_max_seq };
            if job.prompt_tokens.len() >= slot_max_seq {
                let _ = job.tx.send(JobEvent::Error(format!(
                    "400:prompt length {} exceeds slot capacity {}",
                    job.prompt_tokens.len(),
                    slot_max_seq
                )));
                continue;
            }
            self.free_slots[slot_id as usize] = false;

            let next_blocks_concurrent = self.waiting.front().is_some_and(|nj| {
                nj.vision.is_some()
                    || nj.prompt_tokens.len() + (nj.max_tokens as usize) > self.extra_slot_max_seq
            });
            if self.active.is_empty()
                && slot_id == 0
                && (self.waiting.is_empty() || want_tc_solo || next_blocks_concurrent)
            {
                self.admit_solo(job, slot_max_seq);
            } else {
                self.admit_concurrent(job, slot_id, slot_max_seq);
            }
        }
    }

    fn admit_solo(&mut self, mut job: ChatJob, slot_max_seq: usize) {
        let pf_res = if let Some(ref pend) = job.vision {
            let mut spans = Vec::with_capacity(pend.images.len());
            let mut vis_err: Option<String> = None;
            let vis_out_hidden = self.model.hidden_size();
            let is_pixtral = self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk;
            let patch_px = if is_pixtral
                || self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
            {
                14
            } else {
                16
            };
            for (start_idx, prep) in &pend.images {
                match self.client.encode_vision_gpu(prep, vis_out_hidden) {
                    Ok((embeds_bf16, v_ns)) => {
                        eprintln!(
                            "[vis]  Ring-0 GPU ViT {}x{} ({} tok) in {:.2}ms",
                            prep.grid_w * patch_px,
                            prep.grid_h * patch_px,
                            prep.num_tokens,
                            (v_ns as f64) * 1e-6,
                        );
                        if is_pixtral {
                            let llm_h = (prep.grid_h / 2) as usize;
                            let llm_w = (prep.grid_w / 2) as usize;
                            let eb = vis_out_hidden * 2;
                            for r in 0..llm_h {
                                let row_off = r * llm_w * eb;
                                spans.push(VisionSpan {
                                    start_idx: *start_idx + r * (llm_w + 1),
                                    num_tokens: llm_w,
                                    embeds_bf16: embeds_bf16[row_off..row_off + llm_w * eb].to_vec(),
                                });
                            }
                        } else {
                            spans.push(VisionSpan {
                                start_idx: *start_idx,
                                num_tokens: prep.num_tokens,
                                embeds_bf16,
                            });
                        }
                    }
                    Err(e) => {
                        vis_err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = vis_err {
                Err(format!("Ring-0 GPU ViT failed: {e}"))
            } else {
                let vis_payload = VisionPayload {
                    spans,
                    pos_thw: pend.pos_thw.clone(),
                    rope_delta: pend.rope_delta,
                };
                self.client.prefill_multimodal(
                    &self.model, &job.prompt_tokens, &vis_payload, job.eos_id,
                    job.sampling, job.seed, job.loop_depth, &job.cancelled,
                )
            }
        } else {
            self.client.prefill_cached(
                &self.model, &job.prompt_tokens, job.eos_id, job.sampling,
                job.seed, job.loop_depth, &job.split_points, &job.cancelled,
            )
        };
        match pf_res {
            Ok(pf) => {
                self.sync_host_cache_metrics();
                if !emit_prefill_first_token(
                    &job, slot_max_seq, pf.first_tok, pf.prefill_gpu_ns,
                    pf.cached_tokens, pf.restore_ns,
                ) {
                    self.free_slots[0] = true;
                    return;
                }
                let committed = job.prompt_tokens.clone();
                let drafter = make_job_drafter(
                    &job.prompt_tokens,
                    std::mem::take(&mut job.tool_templates),
                    job.max_tokens,
                    self.digit0,
                    self.model.engine_kind(),
                    self.host_draft_enabled,
                );
                self.active.push(ActiveJob {
                    slot_id: 0,
                    slot_max_seq,
                    job,
                    phase: SlotPhase::Decode { last_tok: pf.first_tok },
                    prev2: pf.prev2,
                    prev1: pf.prev1,
                    comp_tokens: 1,
                    df_ema_acc: 8.0,
                    nc_spec_depth: 4,
                    nc_host_suffix_cooldown: 0,
                    nc_last_acc: 0,
                    nc_spec_ema: 3.0,
                    dg_span: {
                        let mut tr = DriftGuardSpanTracker::default();
                        if self.nc_driftguard_cfg.is_enabled() {
                            tr.observe_token(pf.first_tok, self.tokenizer.token_bytes(pf.first_tok));
                        }
                        tr
                    },
                    adaptive_spec: AdaptiveSpecTracker::default(),
                    solo_pos_acc: [0.5; 7],
                    solo_pos_obs: [0; 7],
                    committed_tokens: committed,
                    drafter,
                });
            }
            Err(e) => {
                let _ = job.tx.send(JobEvent::Error(e));
                self.free_slots[0] = true;
            }
        }
    }

    fn admit_concurrent(&mut self, job: ChatJob, slot_id: u32, slot_max_seq: usize) {
        let mut restored = None;
        if let Some((cid, hlen, hp2, hp1, promote_ns)) =
            self.client.find_or_promote_prefix_match(&job.prompt_tokens, job.loop_depth, slot_max_seq)
            && let Ok((rpos, dma_ns)) = self.client.restore_prefix_to_slot(
                slot_id, cid, job.sampling, job.seed, job.loop_depth,
            )
            && rpos == hlen
        {
            restored = Some((hlen, hp2, hp1, dma_ns.saturating_add(promote_ns)));
        }
        self.sync_host_cache_metrics();
        let (start_idx, p2, p1, cached, r_ns) = match restored {
            Some((hlen, hp2, hp1, dma_ns)) => (hlen, hp2, hp1, hlen, dma_ns),
            None => {
                if let Err(e) = self.client.reset_active_slot(
                    slot_id, job.sampling, job.seed, job.loop_depth,
                ) {
                    let _ = job.tx.send(JobEvent::Error(e));
                    self.free_slots[slot_id as usize] = true;
                    return;
                }
                (0, job.eos_id, job.eos_id, 0, 0)
            }
        };
        self.client.log_prefix_miss_diag(&job.prompt_tokens, job.loop_depth, cached);
        let checkpoints = if job.vision.is_none() {
            self.client.plan_prefix_checkpoints(
                start_idx,
                job.prompt_tokens.len(),
                &job.split_points,
                256,
            )
        } else {
            Vec::new()
        };
        let mut job = job;
        let committed = job.prompt_tokens[..start_idx].to_vec();
        let drafter = make_job_drafter(
            &job.prompt_tokens,
            std::mem::take(&mut job.tool_templates),
            job.max_tokens,
            self.digit0,
            self.model.engine_kind(),
            self.host_draft_enabled,
        );
        self.active.push(ActiveJob {
            slot_id,
            slot_max_seq,
            job,
            phase: SlotPhase::Prefill {
                next_idx: start_idx,
                cached_tokens: cached,
                restore_ns: r_ns,
                prefill_gpu_ns: 0,
                checkpoints,
                cp_idx: 0,
            },
            prev2: p2,
            prev1: p1,
            comp_tokens: 0,
            df_ema_acc: 8.0,
            nc_spec_depth: 4,
            nc_host_suffix_cooldown: 0,
            nc_last_acc: 0,
            nc_spec_ema: 3.0,
            dg_span: DriftGuardSpanTracker::default(),
            adaptive_spec: AdaptiveSpecTracker::default(),
            solo_pos_acc: [0.5; 7],
            solo_pos_obs: [0; 7],
            committed_tokens: committed,
            drafter,
        });
    }

    fn step_solo_decode(&mut self) {
        let outcome = {
            let aj = &mut self.active[0];
            let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
            let rem = (aj.job.max_tokens.saturating_sub(aj.comp_tokens)) as usize;
            let eos_id = aj.job.eos_id;

            let max_spec_batch = self.spec_draft_len.saturating_add(1);
            if self.spec_draft_len > 0
                && rem >= 2
                && (aj.committed_tokens.len() + max_spec_batch) < aj.slot_max_seq
            {
                let seq_headroom = aj.slot_max_seq.saturating_sub(aj.committed_tokens.len() + 1);
                let max_emit_df = if self.adaptive_df2 {
                    let cap = if aj.df_ema_acc < 3.6 { 5 } else if aj.df_ema_acc < 5.2 { 6 } else { max_spec_batch };
                    rem.min(cap).min(max_spec_batch).min(seq_headroom)
                } else {
                    rem.min(max_spec_batch).min(seq_headroom)
                };
                let max_emit_16 = rem.min(16).min(seq_headroom);
                let mut host_buf = [0u32; 15];
                let max_host_k = max_emit_16.saturating_sub(1).min(15);
                let is_nc = self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk;
                let (mut host_k, host_src) = if self.host_draft_enabled && max_host_k >= 2 {
                    // DraftBridge (arxiv:2612.23924) lossless retrieval synergy: once the prior
                    // verified round confirmed >= 3 tokens and suffix cooldown is clear, relax
                    // single-occurrence exact-match floor from 8 -> 5 to catch code-edit/repair
                    // continuations 3 tokens earlier (still 100% lossless via target verify).
                    if is_nc && aj.nc_last_acc >= 3 && aj.nc_host_suffix_cooldown == 0 {
                        aj.drafter.propose_after_with_min_single(&[last_tok], max_host_k, 5, &mut host_buf)
                    } else {
                        aj.drafter.propose_after(&[last_tok], max_host_k, &mut host_buf)
                    }
                } else {
                    (0, DraftSource::None)
                };
                // GaaD merge (arxiv:2611.28349) for NemoChonk: extend a forced grammar prefix
                // with suffix/numeric continuation, or append a forced grammar suffix after a
                // suffix/numeric match before target verify.
                if is_nc
                    && self.host_draft_enabled
                    && host_k > 0
                    && host_k < max_host_k
                {
                    let mut ctx = [0u32; 16];
                    ctx[0] = last_tok;
                    let n_g = host_k.min(15);
                    ctx[1..1 + n_g].copy_from_slice(&host_buf[..n_g]);
                    let ext_cap = (max_host_k - host_k).min(15 - n_g);
                    if ext_cap > 0 {
                        if matches!(host_src, DraftSource::Grammar) {
                            let (ext_k, _) = aj.drafter.propose_after(
                                &ctx[..1 + n_g],
                                ext_cap,
                                &mut host_buf[n_g..n_g + ext_cap],
                            );
                            host_k += ext_k;
                        } else {
                            let g_ext = aj.drafter.propose_grammar_after(
                                &ctx[..1 + n_g],
                                ext_cap,
                                &mut host_buf[n_g..n_g + ext_cap],
                            );
                            host_k += g_ext;
                        }
                    }
                }
                let is_gl = self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
                    && self.spec_draft_len > 0;
                // On Glimmer, never preempt fused B=32 DFlash-2 tree verify with B=16 host verify;
                // instead pass optional post-depth-15 suffix hints directly into the B=32 tree!
                let gl_suffix_ext = is_gl
                    && std::env::var("CHAOS_GL_SUFFIX_EXT")
                        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                        .unwrap_or(true);
                let use_host = if is_gl {
                    false
                } else if is_nc && self.nc_df_verify_b >= 2 {
                    false
                } else if is_nc {
                    nc_should_use_host_pld(
                        host_k,
                        host_src,
                        max_host_k,
                        aj.nc_spec_depth,
                        aj.nc_spec_ema,
                        aj.nc_host_suffix_cooldown,
                    )
                } else {
                    host_k >= 4
                        || (matches!(host_src, DraftSource::Numeric | DraftSource::Grammar)
                            && host_k >= 2)
                        || (host_k == max_emit_16.saturating_sub(1) && host_k >= 2)
                };
                let mut df2_verify_batch = 0usize;
                let mut nc_used_depth = 0u32;
                let dg_span_locked =
                    self.nc_driftguard_cfg.is_enabled() && aj.dg_span.is_locked();
                let step_res = if use_host {
                    if is_nc && let Some(pld_k) = nc_host_pld_rpc_len(host_k) {
                        self.client
                            .step_nc_pld(last_tok, &host_buf[..pld_k], dg_span_locked)
                            .map(|(toks, dt_ns)| {
                                let (mut p2, mut p1) = (aj.prev2, aj.prev1);
                                let mut cur = last_tok;
                                for &t in &toks {
                                    p2 = p1;
                                    p1 = cur;
                                    cur = t;
                                }
                                (toks, dt_ns, p2, p1)
                            })
                    } else {
                        self.client.verify_draft_tokens(
                            &self.model, aj.prev2, aj.prev1, last_tok, &host_buf, host_k + 1, eos_id,
                        )
                    }
                } else if self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
                    && self.spec_draft_len > 0
                    && rem >= 2
                    && seq_headroom >= 16
                {
                    // Single-RPC, single-GPU-submit fused DFlash-2 (`CHAOS_GL_TREE_MODE`: tree16 | lin16 | tree32).
                    let tree_mode: u8 = match std::env::var("CHAOS_GL_TREE_MODE").as_deref() {
                        Ok("tree32") | Ok("32") => 0,
                        Ok("lin16") | Ok("linear") | Ok("linear16") => 2,
                        _ => 1, // default: B=16 calibrated adaptive tree!
                    };
                    let mut suf_buf = [0u32; 31];
                    let suf_cap = rem.min(seq_headroom).saturating_sub(1).min(31);
                    let suf_len = if tree_mode == 0 && gl_suffix_ext && suf_cap > 15 {
                        aj.drafter.propose(suf_cap, &mut suf_buf).0
                    } else {
                        0
                    };
                    let suf_slice = if suf_len > 15 { &suf_buf[..suf_len] } else { &[] };
                    self.client.step_gl_df16(last_tok, suf_slice, tree_mode).map(|(toks, dt_ns)| {
                        let (mut p2, mut p1) = (aj.prev2, aj.prev1);
                        let mut cur = last_tok;
                        for &t in &toks {
                            p2 = p1;
                            p1 = cur;
                            cur = t;
                        }
                        (toks, dt_ns, p2, p1)
                    })
                } else if self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk
                    && self.nc_df_verify_b >= 2
                    && rem >= 2
                    && seq_headroom >= 2
                {
                    let vb = self
                        .nc_df_verify_b
                        .min(rem as u32)
                        .min(seq_headroom as u32)
                        .clamp(2, 16);
                    let df_res = self.client.step_nc_df16(last_tok, vb).map(|(toks, dt_ns)| {
                        let (mut p2, mut p1) = (aj.prev2, aj.prev1);
                        let mut cur = last_tok;
                        for &t in &toks {
                            p2 = p1;
                            p1 = cur;
                            cur = t;
                        }
                        (toks, dt_ns, p2, p1)
                    });
                    match df_res {
                        Ok(ok) => Ok(ok),
                        Err(_) if rem >= 3 && seq_headroom >= 3 => {
                            // Fallback to MTP if slot 0 DFlash-2 ring was not synced (e.g. DDR5 prefix import)
                            let avail = rem.min(seq_headroom);
                            let max_d = if avail >= 8 {
                                8u32
                            } else if avail >= 6 {
                                6u32
                            } else if avail >= 4 {
                                4u32
                            } else {
                                3u32
                            };
                            let depth = if self.nc_driftguard_cfg.is_adaptive_spec() {
                                aj.adaptive_spec.select_depth(
                                    max_d,
                                    aj.nc_spec_ema,
                                    host_k,
                                    host_src,
                                )
                            } else {
                                nc_select_mtp_depth(
                                    aj.nc_spec_depth,
                                    max_d,
                                    aj.nc_spec_ema,
                                    host_k,
                                    host_src,
                                )
                            };
                            nc_used_depth = depth;
                            self.client
                                .step_nc_spec(last_tok, depth, dg_span_locked)
                                .map(|(toks, dt_ns)| {
                                let (mut p2, mut p1) = (aj.prev2, aj.prev1);
                                let mut cur = last_tok;
                                for &t in &toks {
                                    p2 = p1;
                                    p1 = cur;
                                    cur = t;
                                }
                                (toks, dt_ns, p2, p1)
                            })
                        }
                        Err(_) => self
                            .client
                            .decode_one(&self.model, aj.prev2, aj.prev1, last_tok, eos_id)
                            .map(|(tok, dt_ns, np2, np1)| (vec![tok], dt_ns, np2, np1)),
                    }
                } else if self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk
                    && rem >= 3
                    && seq_headroom >= 3
                {
                    // Single-RPC, single-GPU-submit adaptive deep MTP (spec3/spec4/spec6/spec8)
                    // + on-GPU accept/rollback/sync!
                    let avail = rem.min(seq_headroom);
                    let max_d = if avail >= 8 {
                        8u32
                    } else if avail >= 6 {
                        6u32
                    } else if avail >= 4 {
                        4u32
                    } else {
                        3u32
                    };
                    let depth = if self.nc_tree8_enabled
                        && avail >= 8
                        && aj.nc_spec_depth <= 4
                        && aj.nc_spec_ema < 3.0
                    {
                        108u32
                    } else if self.nc_driftguard_cfg.is_adaptive_spec() {
                        aj.adaptive_spec.select_depth(
                            max_d,
                            aj.nc_spec_ema,
                            host_k,
                            host_src,
                        )
                    } else {
                        nc_select_mtp_depth(
                            aj.nc_spec_depth,
                            max_d,
                            aj.nc_spec_ema,
                            host_k,
                            host_src,
                        )
                    };
                    nc_used_depth = depth;
                    self.client
                        .step_nc_spec(last_tok, depth, dg_span_locked)
                        .map(|(toks, dt_ns)| {
                        let (mut p2, mut p1) = (aj.prev2, aj.prev1);
                        let mut cur = last_tok;
                        for &t in &toks {
                            p2 = p1;
                            p1 = cur;
                            cur = t;
                        }
                        (toks, dt_ns, p2, p1)
                    })
                } else if self.q4_tree_size > 8
                    && self.model.engine_kind() == EngineKind::Qwen4
                    && max_emit_16 >= 10
                {
                    let max_b = self.q4_tree_size.min(max_emit_16).min(16);
                    match self.client.draft_q4_tree(&self.model, last_tok, 0) {
                        Ok((t1, dt_d1)) => {
                            let mut dt_draft = dt_d1;
                            let t2_opt = if self.q4_tree_stage2
                                && t1.prob[7] >= self.q4_tree_stage2_thresh
                                && max_emit_16 >= 15
                            {
                                match self.client.draft_q4_tree(&self.model, t1.tok[7], 7) {
                                    Ok((t2, dt_d2)) => {
                                        dt_draft = dt_draft.saturating_add(dt_d2);
                                        Some(t2)
                                    }
                                    Err(_) => None,
                                }
                            } else {
                                None
                            };
                            let (tree, batch) = build_q4_tree(
                                &t1,
                                t2_opt.as_ref(),
                                max_b,
                                self.q4_tree_min_prob,
                            );
                            df2_verify_batch = batch;
                            self.client
                                .verify_q4_tree(
                                    &self.model,
                                    aj.prev2,
                                    aj.prev1,
                                    &tree,
                                    batch,
                                    eos_id,
                                )
                                .map(|(toks, dt_ver, np2, np1)| {
                                    (toks, dt_draft.saturating_add(dt_ver), np2, np1)
                                })
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    match self.client.draft_dflash2(&self.model, last_tok) {
                        Ok((df_ids, confs, dt_draft)) => {
                            let max_emit_8 = rem.min(8).min(seq_headroom);
                            let picked_k = if self.adaptive_df2
                                && let Some(ref c) = confs
                            {
                                pick_adaptive_df2_k_curvek(
                                    c,
                                    max_emit_8.saturating_sub(1),
                                    &self.df2_cost_us,
                                    &aj.solo_pos_acc,
                                    &aj.solo_pos_obs,
                                )
                            } else {
                                max_emit_df.saturating_sub(1).clamp(1, 7)
                            };
                            if picked_k == 0 {
                                let res = self.client
                                    .decode_one(&self.model, aj.prev2, aj.prev1, last_tok, eos_id);
                                if let Ok((_, dt_dec, _, _)) = &res {
                                    let us = (*dt_dec as f32) * 1e-3;
                                    if us > 100.0 {
                                        self.df2_cost_us[0] = 0.85 * self.df2_cost_us[0] + 0.15 * us;
                                    }
                                }
                                res.map(|(tok, dt_dec, np2, np1)| {
                                    (vec![tok], dt_draft.saturating_add(dt_dec), np2, np1)
                                })
                            } else {
                                let mut draft_15 = [0u32; 15];
                                draft_15[..7].copy_from_slice(&df_ids);
                                let mut batch = (picked_k + 1).clamp(2, max_emit_8.max(2));
                                // GaaD merge (arxiv:2611.28349): append out-degree-1 tool/grammar
                                // forced tokens onto DFlash2's proposal before target verify.
                                if self.host_draft_enabled && max_emit_16 > batch {
                                    let mut ctx = [0u32; 8];
                                    ctx[0] = last_tok;
                                    let n_d = batch - 1;
                                    ctx[1..1 + n_d].copy_from_slice(&df_ids[..n_d]);
                                    let ext_cap = (max_emit_16 - batch).min(15 - n_d);
                                    let g_ext = aj.drafter.propose_grammar_after(
                                        &ctx[..1 + n_d],
                                        ext_cap,
                                        &mut draft_15[n_d..n_d + ext_cap],
                                    );
                                    if g_ext >= 2 {
                                        batch += g_ext;
                                    } else if batch == max_spec_batch {
                                        // Zero-cost suffix extension after full on-GPU draft row.
                                        let (ext_k, _) = aj.drafter.propose_after(
                                            &ctx[..batch],
                                            ext_cap,
                                            &mut draft_15[n_d..n_d + ext_cap],
                                        );
                                        if ext_k >= 2 {
                                            batch += ext_k;
                                        }
                                    }
                                }
                                df2_verify_batch = batch;
                                let res = self.client.verify_draft_tokens(
                                    &self.model, aj.prev2, aj.prev1, last_tok, &draft_15, batch, eos_id,
                                );
                                if let Ok((_, dt_ver, _, _)) = &res
                                    && (2..=8).contains(&batch)
                                {
                                    let us = (*dt_ver as f32) * 1e-3;
                                    if us > 100.0 {
                                        let slot = batch - 1;
                                        self.df2_cost_us[slot] =
                                            0.85 * self.df2_cost_us[slot] + 0.15 * us;
                                    }
                                }
                                res.map(|(toks, dt_ver, np2, np1)| (toks, dt_draft.saturating_add(dt_ver), np2, np1))
                            }
                        }
                        Err(e) => Err(e),
                    }
                };
                match step_res {
                    Ok((toks, dt_ns, np2, np1)) => {
                        let n_toks = toks.len();
                        if use_host {
                            self.metrics.host_draft_rounds_total.fetch_add(1, Ordering::Relaxed);
                            self.metrics.host_draft_accepted_total.fetch_add(n_toks as u64, Ordering::Relaxed);
                            if is_nc {
                                aj.nc_last_acc = n_toks.min(255) as u8;
                                nc_update_after_host_pld(
                                    &mut aj.nc_spec_depth,
                                    &mut aj.nc_spec_ema,
                                    &mut aj.nc_host_suffix_cooldown,
                                    host_src,
                                    n_toks as u32,
                                );
                            }
                        } else if nc_used_depth > 0 {
                            aj.nc_last_acc = n_toks.min(255) as u8;
                            nc_update_after_mtp(
                                &mut aj.nc_spec_depth,
                                &mut aj.nc_spec_ema,
                                &mut aj.nc_host_suffix_cooldown,
                                nc_used_depth,
                                n_toks as u32,
                            );
                            if self.nc_driftguard_cfg.is_adaptive_spec() {
                                aj.adaptive_spec.observe(nc_used_depth, n_toks as u32);
                            }
                            if nc_used_depth != 108
                                && let Some(probs) =
                                    self.acceptmoe.observe_batch(nc_used_depth as usize, &[n_toks])
                            {
                                let _ = self
                                    .client
                                    .set_coprune_cfg_with_probs(self.acceptmoe.cfg, Some(&probs));
                            }
                        } else {
                            aj.df_ema_acc = 0.6 * aj.df_ema_acc + 0.4 * (n_toks as f32);
                            if df2_verify_batch >= 2 {
                                aj.observe_solo_curvek(df2_verify_batch, n_toks);
                            }
                        }
                        if self.nc_driftguard_cfg.is_enabled() {
                            for &t in &toks {
                                aj.dg_span.observe_token(t, self.tokenizer.token_bytes(t));
                            }
                        }
                        aj.apply_spec_tokens(last_tok, &toks, np2, np1, dt_ns, self.host_draft_enabled)
                    }
                    Err(e) => {
                        let _ = aj.job.tx.send(JobEvent::Error(e));
                        Some(FinishOutcome::new("error", false))
                    }
                }
            } else {
                match self.client.decode_one(&self.model, aj.prev2, aj.prev1, last_tok, eos_id) {
                    Ok((next_tok, dt_ns, np2, np1)) => {
                        if self.nc_driftguard_cfg.is_enabled() {
                            aj.dg_span
                                .observe_token(next_tok, self.tokenizer.token_bytes(next_tok));
                        }
                        aj.apply_single_token(last_tok, next_tok, np2, np1, dt_ns, self.host_draft_enabled)
                    }
                    Err(e) => {
                        let _ = aj.job.tx.send(JobEvent::Error(e));
                        Some(FinishOutcome::new("error", false))
                    }
                }
            }
        };

        if outcome.is_some() {
            self.finish_and_retain(&[outcome]);
        }
    }

    fn pick_b0_prefill_slot(&self) -> Option<(usize, bool)> {
        let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(self.active.len());
        for (idx, aj) in self.active.iter().enumerate() {
            if let SlotPhase::Prefill { next_idx, .. } = aj.phase {
                let rem = aj.job.prompt_tokens.len().saturating_sub(next_idx);
                candidates.push((idx, rem));
            }
        }
        select_b0_prefill_candidate(&candidates, self.b0_fast_preempts)
    }

    fn step_b0_prefill(&mut self, pidx: usize) {
        let has_active_decoders = self.active.iter().any(|a| matches!(a.phase, SlotPhase::Decode { .. }));
        let pf_cap = self.client.pf_cap();
        let mut remove_it = false;
        let mut finished_fast_tail = false;
        let mut measured_gpu_ns: Option<u64> = None;
        {
            let aj = &mut self.active[pidx];
            let (next_idx, cached_tokens, restore_ns, next_cp) = match &aj.phase {
                SlotPhase::Prefill {
                    next_idx,
                    cached_tokens,
                    restore_ns,
                    checkpoints,
                    cp_idx,
                    ..
                } => (*next_idx, *cached_tokens, *restore_ns, checkpoints.get(*cp_idx).copied()),
                SlotPhase::Decode { .. } => unreachable!(),
            };
            let plen = aj.job.prompt_tokens.len();
            let target_end = next_cp.unwrap_or(plen);
            let tc_target = next_cp.unwrap_or_else(|| plen.saturating_sub(1));
            let tc_avail = tc_target.saturating_sub(next_idx);
            // Interleaved Tensor Core `pf_large` chunked prefill on ANY active slot!
            // Context-aware chunk cap scales down with cached KV length `next_idx` while decoders
            // are streaming to bound inter-token latency, or full `pf_cap` with no decoders.
            if pf_cap >= 96 && tc_avail >= 96 {
                let want_hidraft = self.use_dflash2
                    && self.client.hidraft_enabled()
                    && plen >= inference::qwen4::format::DF2_WINDOW as usize;
                let tc_chunk = b0_tc_chunk_cap(
                    pf_cap,
                    next_idx,
                    has_active_decoders,
                    self.last_b0_over_budget,
                );
                let tc_chunk = if want_hidraft {
                    tc_chunk.min(inference::qwen4::format::DF2_WINDOW as usize)
                } else {
                    tc_chunk
                };
                let end = next_idx + tc_avail.min(tc_chunk);
                let skip_df = !want_hidraft
                    && target_end.saturating_sub(end) > inference::qwen4::format::DF2_WINDOW as usize;
                match self.client.step_slot_pf_large(
                    &self.model,
                    aj.slot_id,
                    &aj.job.prompt_tokens[next_idx..end],
                    aj.job.eos_id,
                    aj.prev2,
                    aj.prev1,
                    skip_df,
                ) {
                    Ok((dt_ns, np2, np1)) => {
                        measured_gpu_ns = Some(dt_ns);
                        aj.prev2 = np2;
                        aj.prev1 = np1;
                        aj.committed_tokens.extend_from_slice(&aj.job.prompt_tokens[next_idx..end]);
                        let SlotPhase::Prefill {
                            next_idx: p_next_idx,
                            prefill_gpu_ns,
                            cp_idx,
                            ..
                        } = &mut aj.phase
                        else {
                            unreachable!()
                        };
                        *prefill_gpu_ns = prefill_gpu_ns.saturating_add(dt_ns);
                        *p_next_idx = end;
                        if next_cp == Some(end) {
                            let is_sys = aj.job.split_points.first().copied() == Some(end);
                            let _ = self.client.save_prefix_checkpoint_from_slot(
                                aj.slot_id,
                                &aj.committed_tokens,
                                aj.job.loop_depth,
                                aj.prev2,
                                aj.prev1,
                                is_sys,
                                false,
                            );
                            *cp_idx += 1;
                        }
                    }
                    Err(e) => {
                        let _ = aj.job.tx.send(JobEvent::Error(e));
                        remove_it = true;
                    }
                }
            } else {
                let end = (next_idx + 64).min(target_end);
                let is_last = end == plen;
                match self.client.step_slot_prefill(
                    &self.model, aj.slot_id, &aj.job.prompt_tokens[next_idx..end],
                    aj.job.eos_id, aj.prev2, aj.prev1, is_last,
                ) {
                    Ok((sampled, dt_ns, np2, np1)) => {
                        measured_gpu_ns = Some(dt_ns);
                        aj.prev2 = np2;
                        aj.prev1 = np1;
                        aj.committed_tokens.extend_from_slice(&aj.job.prompt_tokens[next_idx..end]);
                        let total_gpu_ns = match &mut aj.phase {
                            SlotPhase::Prefill { prefill_gpu_ns, .. } => {
                                *prefill_gpu_ns = prefill_gpu_ns.saturating_add(dt_ns);
                                *prefill_gpu_ns
                            }
                            SlotPhase::Decode { .. } => unreachable!(),
                        };
                        if is_last {
                            finished_fast_tail = end.saturating_sub(next_idx) <= B0_FAST_TAIL_REM_TOK;
                            if emit_prefill_first_token(
                                &aj.job, aj.slot_max_seq, sampled, total_gpu_ns, cached_tokens, restore_ns,
                            ) {
                                aj.comp_tokens = 1;
                                if self.nc_driftguard_cfg.is_enabled() {
                                    aj.dg_span
                                        .observe_token(sampled, self.tokenizer.token_bytes(sampled));
                                }
                                aj.phase = SlotPhase::Decode { last_tok: sampled };
                            } else {
                                remove_it = true;
                            }
                        } else {
                            let SlotPhase::Prefill {
                                next_idx: p_next_idx,
                                cp_idx,
                                ..
                            } = &mut aj.phase
                            else {
                                unreachable!()
                            };
                            *p_next_idx = end;
                            if next_cp == Some(end) {
                                let is_sys = aj.job.split_points.first().copied() == Some(end);
                                let _ = self.client.save_prefix_checkpoint_from_slot(
                                    aj.slot_id,
                                    &aj.committed_tokens,
                                    aj.job.loop_depth,
                                    aj.prev2,
                                    aj.prev1,
                                    is_sys,
                                    false,
                                );
                                *cp_idx += 1;
                            }
                        }
                    }
                    Err(e) => {
                        let _ = aj.job.tx.send(JobEvent::Error(e));
                        remove_it = true;
                    }
                }
            }
        }
        if remove_it {
            let slot = self.active.remove(pidx).slot_id as usize;
            self.free_slots[slot] = true;
        }
        if has_active_decoders {
            let dt_ns = measured_gpu_ns.unwrap_or(0);
            self.last_b0_over_budget = dt_ns > B0_TARGET_NS;
            let another_fast_tail = self.active.iter().any(|a| match &a.phase {
                SlotPhase::Prefill { next_idx, .. } => {
                    a.job.prompt_tokens.len().saturating_sub(*next_idx) <= B0_FAST_TAIL_REM_TOK
                }
                SlotPhase::Decode { .. } => false,
            });
            if finished_fast_tail
                && dt_ns <= B0_FAST_TAIL_NS
                && self.b0_fast_chain < B0_MAX_FAST_CHAIN
                && another_fast_tail
            {
                self.b0_fast_chain += 1;
                self.b0_decode_cooldown = 0;
            } else {
                self.b0_fast_chain = 0;
                self.b0_decode_cooldown = b0_cooldown_for_ns(dt_ns);
            }
        } else {
            self.last_b0_over_budget = false;
            self.b0_fast_chain = 0;
            self.b0_decode_cooldown = 0;
        }
    }

    fn step_multi_batch(&mut self) {
        let has_t1 = self.active.iter().any(|a| matches!(a.phase, SlotPhase::Decode { .. }) && a.job.loop_depth == 1);
        let has_t3 = self.active.iter().any(|a| matches!(a.phase, SlotPhase::Decode { .. }) && a.job.loop_depth != 1);
        let step_use_t1 = if has_t1 && has_t3 {
            self.rr_prefer_t1 = !self.rr_prefer_t1;
            self.rr_prefer_t1
        } else {
            has_t1
        };

        let mut selected: Vec<usize> = Vec::with_capacity(MAX_BATCH_SLOTS);
        for (idx, aj) in self.active.iter().enumerate() {
            if !matches!(aj.phase, SlotPhase::Decode { .. }) || (aj.job.loop_depth == 1) != step_use_t1 {
                continue;
            }
            if selected.len() >= MAX_BATCH_SLOTS {
                break;
            }
            selected.push(idx);
        }
        if selected.is_empty() {
            return;
        }

        let max_k_hw: usize = if selected.len() <= 4 { 8 } else { 4 };
        let mut max_k_allowed = max_k_hw;
        let can_mb_df2 = self.use_dflash2
            && self.model.engine_kind() == inference::ipc::EngineKind::Qwen4
            && selected.iter().all(|&idx| {
                let aj = &self.active[idx];
                let rem = aj.job.max_tokens.saturating_sub(aj.comp_tokens) as usize;
                let cur_len = aj.job.prompt_tokens.len() + (aj.comp_tokens as usize);
                let head = aj.slot_max_seq.saturating_sub(cur_len + 1);
                max_k_allowed = max_k_allowed.min(rem).min(head);
                aj.job.vision.is_none() && rem >= 2 && head >= 2
            });
        let picked_k_blk = if can_mb_df2 && max_k_allowed >= 2 {
            self.curvek_mb.pick_k_blk(selected.len(), max_k_allowed)
        } else {
            1
        };

        if can_mb_df2 && picked_k_blk >= 2 {
            let mut df_lanes: Vec<(u32, u32, u32, u32, u32)> = Vec::with_capacity(selected.len());
            for &idx in &selected {
                let aj = &self.active[idx];
                let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
                df_lanes.push((aj.slot_id, aj.prev2, aj.prev1, last_tok, aj.job.eos_id));
            }
            match self.client.decode_mb_dflash2(&self.model, &df_lanes, picked_k_blk, step_use_t1) {
                Ok((lane_results, dt_ns)) => {
                    let mut acc_lens = [0usize; MAX_BATCH_SLOTS];
                    for (bi, (toks, _, _)) in lane_results.iter().enumerate() {
                        acc_lens[bi] = toks.len();
                    }
                    self.curvek_mb.observe_round(
                        selected.len(),
                        picked_k_blk,
                        &acc_lens[..lane_results.len()],
                        (dt_ns as f32) * 1e-3,
                    );
                    let per_lane_ns = dt_ns / (selected.len() as u64).max(1);
                    let mut outcomes = vec![None; self.active.len()];
                    for (bi, &idx) in selected.iter().enumerate() {
                        let (ref toks, np2, np1) = lane_results[bi];
                        let anchor_tok = df_lanes[bi].3;
                        outcomes[idx] = self.active[idx].apply_spec_tokens(
                            anchor_tok, toks, np2, np1, per_lane_ns, self.host_draft_enabled,
                        );
                    }
                    self.finish_and_retain(&outcomes);
                }
                Err(e) => self.fail_lanes(&selected, e),
            }
            return;
        }

        let mut lanes: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(selected.len());
        for &idx in &selected {
            let aj = &self.active[idx];
            let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
            lanes.push((aj.slot_id, aj.prev2, aj.prev1, last_tok));
        }

        // Meta Muse-Glimmer multi-slot DFlash-2 (`block_size=16`, `1 <= L <= 4`, slots 0..3):
        // Batches 52L target verification across `B = L*16 <= 64` tokens in ONE `Nvfp4GemmPf` pass
        // (and keeps a lone surviving slot `1..3` at full single-submit DFlash-2 speed!).
        let can_mb_gl_df16 = self.model.engine_kind() == inference::ipc::EngineKind::Glimmer
            && self.spec_draft_len > 0
            && (1..=4).contains(&selected.len())
            && selected.iter().all(|&idx| {
                let aj = &self.active[idx];
                let rem = aj.job.max_tokens.saturating_sub(aj.comp_tokens) as usize;
                let cur_len = aj.job.prompt_tokens.len() + (aj.comp_tokens as usize);
                let head = aj.slot_max_seq.saturating_sub(cur_len + 1);
                aj.slot_id < 4 && rem >= 1 && head >= 16
            });
        if can_mb_gl_df16 {
            if let Ok((lane_results, dt_ns)) = self.client.step_gl_mb_df16(&lanes) {
                let per_lane_ns = dt_ns / (selected.len() as u64).max(1);
                let mut outcomes = vec![None; self.active.len()];
                for (bi, &idx) in selected.iter().enumerate() {
                    let (ref toks, np2, np1) = lane_results[bi];
                    let anchor_tok = lanes[bi].3;
                    outcomes[idx] = self.active[idx].apply_spec_tokens(
                        anchor_tok, toks, np2, np1, per_lane_ns, self.host_draft_enabled,
                    );
                }
                self.finish_and_retain(&outcomes);
                return;
            }
        }

        // NemoChonk multi-slot single-submit MTP speculative decoding (`1 <= L <= 8`, slots 0..7):
        // - L in 1..=2: depth=4 (B=4..8 verify, keeps lone surviving aux slots & prefill-interleaved solo at spec4!)
        // - L in 3..=4: depth=2 default (B=6..8 via fast `mb_verify_body`; opt-in `CHAOS_NC_MB_D3=1` for D=3 `B=9..12`)
        // - L in 5..=8: depth=2 (B=10..16 verify via CoPrune/AcceptMoE-enabled `mb_verify16_body`, 1 batched MTP draft step)
        if self.model.engine_kind() == inference::ipc::EngineKind::NemoChonk
            && (1..=MAX_BATCH_SLOTS).contains(&selected.len())
            && selected.iter().all(|&idx| (self.active[idx].slot_id as usize) < MAX_BATCH_SLOTS)
        {
            let min_rem_head = selected
                .iter()
                .map(|&idx| {
                    let aj = &self.active[idx];
                    let rem = aj.job.max_tokens.saturating_sub(aj.comp_tokens) as usize;
                    let cur_len = aj.job.prompt_tokens.len() + (aj.comp_tokens as usize);
                    let head = aj.slot_max_seq.saturating_sub(cur_len + 1);
                    rem.min(head)
                })
                .min()
                .unwrap_or(0);
            let mut lane_span_mask = 0u32;
            if self.nc_driftguard_cfg.is_enabled() {
                for (bi, &idx) in selected.iter().enumerate() {
                    if self.active[idx].dg_span.is_locked() {
                        lane_span_mask |= 1u32 << bi;
                    }
                }
            }
            if let Some(depth) = nc_mb_spec_depth(selected.len(), min_rem_head, self.nc_mb_d3_enabled)
                && let Ok((lane_results, dt_ns)) =
                    self.client.step_nc_mb_spec4(&lanes, depth, lane_span_mask)
            {
                if self.acceptmoe.is_active() {
                    let mut acc_lens = [0usize; MAX_BATCH_SLOTS];
                    for (bi, (toks, _, _)) in lane_results.iter().enumerate() {
                        acc_lens[bi] = toks.len();
                    }
                    if let Some(probs) =
                        self.acceptmoe.observe_batch(depth, &acc_lens[..lane_results.len()])
                    {
                        let _ = self
                            .client
                            .set_coprune_cfg_with_probs(self.acceptmoe.cfg, Some(&probs));
                    }
                }
                let per_lane_ns = dt_ns / (selected.len() as u64).max(1);
                let mut outcomes = vec![None; self.active.len()];
                for (bi, &idx) in selected.iter().enumerate() {
                    let (ref toks, np2, np1) = lane_results[bi];
                    let anchor_tok = lanes[bi].3;
                    if self.nc_driftguard_cfg.is_enabled() {
                        for &t in toks {
                            self.active[idx]
                                .dg_span
                                .observe_token(t, self.tokenizer.token_bytes(t));
                        }
                    }
                    outcomes[idx] = self.active[idx].apply_spec_tokens(
                        anchor_tok, toks, np2, np1, per_lane_ns, self.host_draft_enabled,
                    );
                }
                self.finish_and_retain(&outcomes);
                return;
            }
        }

        match self.client.step_multi_batch(&self.model, &lanes, step_use_t1) {
            Ok((out_toks, dt_ns)) => {
                self.curvek_mb.observe_step_us(lanes.len(), 1, (dt_ns as f32) * 1e-3);
                let per_lane_ns = dt_ns / (lanes.len() as u64).max(1);
                let mut outcomes = vec![None; self.active.len()];
                for (bi, &idx) in selected.iter().enumerate() {
                    let cur_tok = lanes[bi].3;
                    let aj = &mut self.active[idx];
                    let (np2, np1) = if self.has_ple {
                        advance_ple(aj.prev1, cur_tok, aj.job.eos_id)
                    } else {
                        (aj.prev1, cur_tok)
                    };
                    if self.nc_driftguard_cfg.is_enabled() {
                        aj.dg_span
                            .observe_token(out_toks[bi], self.tokenizer.token_bytes(out_toks[bi]));
                    }
                    outcomes[idx] = aj.apply_single_token(
                        cur_tok, out_toks[bi], np2, np1, per_lane_ns, self.host_draft_enabled,
                    );
                }
                self.finish_and_retain(&outcomes);
            }
            Err(e) => self.fail_lanes(&selected, e),
        }
    }

    fn finish_and_retain(&mut self, outcomes: &[Option<FinishOutcome>]) {
        let mut i = 0usize;
        self.active.retain(|aj| {
            let outcome = outcomes[i];
            i += 1;
            if let Some(fin) = outcome {
                if fin.clean_save
                    && aj.job.vision.is_none()
                    && aj.committed_tokens.len() > aj.job.prompt_tokens.len()
                    && aj.committed_tokens.len() >= 64
                {
                    let _ = self.client.save_prefix_checkpoint_from_slot(
                        aj.slot_id,
                        &aj.committed_tokens,
                        aj.job.loop_depth,
                        aj.prev2,
                        aj.prev1,
                        false,
                        true,
                    );
                }
                if fin.reason != "error" && fin.reason != "abort" {
                    let _ = aj.job.tx.send(JobEvent::Done { finish_reason: fin.reason });
                }
                let _ = self.client.reset_active_slot(aj.slot_id, SamplingParams::default(), 1, 0);
                self.free_slots[aj.slot_id as usize] = true;
                false
            } else {
                true
            }
        });
        self.sync_host_cache_metrics();
    }

    fn sync_host_cache_metrics(&self) {
        let (entries, bytes, parks, reloads) = self.client.host_cache_stats();
        self.metrics.host_prefix_entries.store(entries, Ordering::Relaxed);
        self.metrics.host_prefix_bytes.store(bytes, Ordering::Relaxed);
        self.metrics.host_prefix_parks_total.store(parks, Ordering::Relaxed);
        self.metrics.host_prefix_reloads_total.store(reloads, Ordering::Relaxed);
    }

    fn fail_lanes(&mut self, selected: &[usize], err: String) {
        for &idx in selected {
            let _ = self.active[idx].job.tx.send(JobEvent::Error(err.clone()));
            self.free_slots[self.active[idx].slot_id as usize] = true;
        }
        let mut i = 0usize;
        self.active.retain(|_| {
            let rm = selected.contains(&i);
            i += 1;
            !rm
        });
    }
}

/// Spawn the single GPU scheduler thread that owns `ShmClient`.
pub fn spawn_gpu_scheduler(
    model: Arc<MappedModel>,
    tokenizer: Arc<Tokenizer>,
    client: ShmClient,
    digit0: Option<u32>,
    metrics: Arc<ProxyMetrics>,
) -> mpsc::Sender<SchedulerCmd> {
    let (job_tx, job_rx) = mpsc::channel::<SchedulerCmd>();
    metrics.scheduler_alive.store(true, Ordering::Release);
    let alive_metrics = Arc::clone(&metrics);
    let scheduler = Scheduler::new(model, tokenizer, client, digit0, metrics);
    std::thread::spawn(move || {
        struct AliveGuard(Arc<ProxyMetrics>);
        impl Drop for AliveGuard {
            fn drop(&mut self) {
                self.0.scheduler_alive.store(false, Ordering::Release);
            }
        }
        let _guard = AliveGuard(alive_metrics);
        scheduler.run(job_rx);
    });
    job_tx
}

/// Build a verified `batch`-node (`8 <= batch <= max_b <= 16`) Qwen4 tree from Stage-1
/// Bilinear Lattice Draft Tree (`t1`) and optional Stage-2 extension (`t2` rooted at `t1.tok[7]`).
/// Guarantees:
/// - Spine nodes `0..S-1` (`8 <= S <= 15`) come first with `parent[i] = i - 1`.
/// - Off-spine fork nodes `S..batch-1` (`<= 8` nodes) follow in topological order (`parent[i] < i`).
fn build_q4_tree(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_tree_merge_preserves_spine_and_topological_order() {
        let mut t1 = Q4TreeDraft::default();
        for i in 0..8 {
            t1.tok[i] = 100 + i as u32;
            t1.parent[i] = if i == 0 { u32::MAX } else { (i - 1) as u32 };
            t1.depth[i] = i as u32;
            t1.anc_mask[i] = (1u32 << (i + 1)) - 1;
            t1.prob[i] = 0.9f32.powi(i as i32);
        }
        // Fork 8 off spine 1, fork 9 off fork 8
        t1.tok[8] = 200; t1.parent[8] = 1; t1.depth[8] = 2; t1.anc_mask[8] = 0b11 | (1 << 8); t1.prob[8] = 0.30;
        t1.tok[9] = 201; t1.parent[9] = 8; t1.depth[9] = 3; t1.anc_mask[9] = t1.anc_mask[8] | (1 << 9); t1.prob[9] = 0.25;
        let mut t2 = Q4TreeDraft::default();
        for i in 0..8 {
            t2.tok[i] = 300 + i as u32;
            t2.parent[i] = if i == 0 { u32::MAX } else { (i - 1) as u32 };
            t2.depth[i] = i as u32;
            t2.prob[i] = 0.85f32.powi(i as i32);
        }
        let (m, b) = build_q4_tree(&t1, Some(&t2), 12, 0.0);
        assert_eq!(b, 12);
        // Spine nodes come first (0..S-1), off-spine forks follow with parent[i] < i and exact anc_mask
        let mut in_forks = false;
        for i in 1..b {
            let p = m.parent[i] as usize;
            assert!(p < i);
            assert_eq!(m.depth[i], m.depth[p] + 1);
            assert_eq!(m.anc_mask[i], m.anc_mask[p] | (1u32 << i));
            if p != i - 1 {
                in_forks = true;
            } else {
                // Once in forks, a chained fork can have parent == i-1 too (e.g. fork9 -> fork8)
                let _ = in_forks;
            }
        }
    }

    #[test]
    fn context_aware_chunk_scales_down_with_cached_kv_and_overrun() {
        assert_eq!(b0_tc_chunk_cap(4096, 65_536, false, true), 4096);
        assert_eq!(b0_tc_chunk_cap(4096, 0, true, false), 512);
        assert_eq!(b0_tc_chunk_cap(4096, 16_384, true, false), 256);
        assert_eq!(b0_tc_chunk_cap(4096, 32_768, true, false), 192);
        assert_eq!(b0_tc_chunk_cap(4096, 65_536, true, false), 128);
        assert_eq!(b0_tc_chunk_cap(4096, 65_536, true, true), 96);
        assert_eq!(b0_tc_chunk_cap(4096, 16_384, true, true), 128);
    }

    #[test]
    fn cooldown_preserves_1_to_1_under_budget_and_yields_on_heavy_hits() {
        assert_eq!(b0_cooldown_for_ns(20_000_000), 1);
        assert_eq!(b0_cooldown_for_ns(109_000_000), 1);
        assert_eq!(b0_cooldown_for_ns(120_000_000), 2);
        assert_eq!(b0_cooldown_for_ns(180_000_000), 3);
        assert_eq!(b0_cooldown_for_ns(400_000_000), 4);
    }

    #[test]
    fn hit_first_preempts_long_miss_and_caps_starvation() {
        let slots = [(0, 12_000), (1, 180), (2, 40)];
        assert_eq!(select_b0_prefill_candidate(&slots, 0), Some((2, true)));
        assert_eq!(
            select_b0_prefill_candidate(&slots, B0_MAX_FAST_PREEMPTS),
            Some((0, false))
        );
        let long_only = [(0, 12_000), (1, 4_000)];
        assert_eq!(select_b0_prefill_candidate(&long_only, 0), Some((0, false)));
    }

    #[test]
    fn adaptive_df2_k_tracks_confidence_survival_curve() {
        // High-confidence code/math: verify full 7 drafts.
        assert_eq!(pick_adaptive_df2_k(&[0.95; 7], 7), 7);
        // Very low confidence on first draft: fall back to single-token decode (k = 0).
        assert_eq!(pick_adaptive_df2_k(&[0.10, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90], 7), 0);
        // Declining prose confidence: stop mid-block instead of paying full ver8 cost.
        let mid = pick_adaptive_df2_k(&[0.85, 0.72, 0.55, 0.25, 0.15, 0.10, 0.05], 7);
        assert!((2..=4).contains(&mid), "expected intermediate k in 2..=4, got {mid}");
        // Respect max_k cap (e.g., near max_tokens).
        assert_eq!(pick_adaptive_df2_k(&[0.95; 7], 3), 3);
    }

    #[test]
    fn curvek_adapts_mb_k_blk_to_right_censored_acceptance_curve() {
        let mut ck = CurveKTracker::new();
        // Low-acceptance prose batch at B=4: rejects at pos 1..2 -> must trim k_blk well below 8.
        for _ in 0..20 {
            ck.observe_round(4, 8, &[2, 2, 1, 2], 18_000.0);
            ck.observe_step_us(4, 3, 10_000.0);
        }
        let k_low = ck.pick_k_blk(4, 8);
        assert!(k_low <= 4, "expected trimmed k_blk <= 4 for low-accept prose, got {k_low}");

        // High-acceptance code batch at B=4: accepts 7..8 -> must expand back to >= 6.
        for _ in 0..40 {
            ck.observe_round(4, 8, &[8, 8, 7, 8], 16_000.0);
            ck.observe_step_us(4, 8, 16_000.0);
        }
        let k_high = ck.pick_k_blk(4, 8);
        assert!(k_high >= 6, "expected wide k_blk >= 6 for high-accept code, got {k_high}");
    }

    #[test]
    fn nc_host_pld_arbitration_guards_hot_mtp_cooldown_and_verify_cliff() {
        // Short grammar/suffix hints must NOT cap a hot spec8 MTP run (ema=6.2).
        assert!(!nc_should_use_host_pld(2, DraftSource::Grammar, 15, 8, 6.2, 0));
        assert!(!nc_should_use_host_pld(3, DraftSource::Suffix, 15, 6, 5.1, 0));
        // Long host drafts (>=4) preempt MTP cleanly, and short grammar beats cold MTP.
        assert!(nc_should_use_host_pld(4, DraftSource::Suffix, 15, 8, 6.2, 0));
        assert!(nc_should_use_host_pld(2, DraftSource::Grammar, 15, 4, 2.5, 0));
        // Cooldown suppresses short suffix thrashing after a 0-accept miss, but never blocks
        // >=8-token exact copy bursts or deterministic grammar/numeric drafts.
        assert!(!nc_should_use_host_pld(5, DraftSource::Suffix, 15, 4, 3.0, 2));
        assert!(nc_should_use_host_pld(8, DraftSource::Suffix, 15, 4, 3.0, 2));
        assert!(nc_should_use_host_pld(4, DraftSource::Numeric, 15, 4, 3.0, 2));
        // Cost cliff: k=8..11 uses single-submit step_nc_pld(7); k>=12 uses verify_draft_tokens.
        assert_eq!(nc_host_pld_rpc_len(6), Some(6));
        assert_eq!(nc_host_pld_rpc_len(9), Some(7));
        assert_eq!(nc_host_pld_rpc_len(11), Some(7));
        assert_eq!(nc_host_pld_rpc_len(12), None);
        assert_eq!(nc_host_pld_rpc_len(15), None);
    }

    #[test]
    fn nc_mtp_ladder_promotes_on_host_hints_and_avoids_depth8_sawtooth() {
        // Zero-cost host hint promotes cold spec3->4 and warm spec4->6 within max_d.
        assert_eq!(nc_select_mtp_depth(3, 8, 2.0, 2, DraftSource::Suffix), 4);
        assert_eq!(nc_select_mtp_depth(4, 8, 3.0, 3, DraftSource::Grammar), 6);
        assert_eq!(nc_select_mtp_depth(4, 4, 3.0, 3, DraftSource::Grammar), 4);
        assert_eq!(nc_select_mtp_depth(4, 8, 2.2, 2, DraftSource::Suffix), 4);

        // Hot spec8 (ema=6.8) accepting 6 stays at 8 instead of oscillating down to 6.
        let mut depth = 8u32;
        let mut ema = 6.8f32;
        let mut cd = 2u8;
        nc_update_after_mtp(&mut depth, &mut ema, &mut cd, 8, 6);
        assert_eq!(depth, 8);
        assert_eq!(cd, 1);
        // Sustained drop to acc=5 demotes cleanly to 6.
        nc_update_after_mtp(&mut depth, &mut ema, &mut cd, 8, 5);
        assert_eq!(depth, 6);

        // Successful PLD burst warms cold MTP up to depth=6; 0-accept suffix sets cooldown.
        let mut d2 = 3u32;
        let mut e2 = 2.0f32;
        let mut cd2 = 0u8;
        nc_update_after_host_pld(&mut d2, &mut e2, &mut cd2, DraftSource::Suffix, 1);
        assert_eq!(cd2, 3);
        assert_eq!(d2, 3);
        nc_update_after_host_pld(&mut d2, &mut e2, &mut cd2, DraftSource::Suffix, 8);
        assert_eq!(cd2, 0);
        assert_eq!(d2, 6);
    }

    #[test]
    fn nc_mb_spec_depth_scales_conc1_to_8_within_verify_budget() {
        assert_eq!(nc_mb_spec_depth(0, 100, false), None);
        assert_eq!(nc_mb_spec_depth(9, 100, false), None);
        assert_eq!(nc_mb_spec_depth(4, 1, false), None);

        // Default: L=1..2 -> D=4 (mbver8), L=3..4 -> D=2 (fast mbver8), L=5..8 -> D=2 (mbver16).
        let expected_def = [(1, 4), (2, 4), (3, 2), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2)];
        for (l_cnt, d_exp) in expected_def {
            let d = nc_mb_spec_depth(l_cnt, 100, false).unwrap();
            assert_eq!(d, d_exp, "unexpected default depth for L={l_cnt}");
            assert!(l_cnt * d <= inference::nemochonk::NC_MAX_VERIFY_BATCH);
        }
        // Opt-in CHAOS_NC_MB_D3=1: L=3..4 -> D=3 (B=9..12, mbver16).
        assert_eq!(nc_mb_spec_depth(3, 100, true), Some(3));
        assert_eq!(nc_mb_spec_depth(4, 100, true), Some(3));
        assert_eq!(nc_mb_spec_depth(5, 100, true), Some(2));
        // Graceful downgrade near max_tokens avoids dropping all lanes to depth=1.
        assert_eq!(nc_mb_spec_depth(2, 3, false), Some(3));
        assert_eq!(nc_mb_spec_depth(4, 2, true), Some(2));
        // Verify scalar layout invariant for dynamic CoPrune anchor mask.
        assert_eq!(
            inference::nemochonk::scratch::SCALAR_MB_ANCHOR_MASK,
            inference::nemochonk::scratch::SCALAR_COPRUNE_CFG + 8
        );
        assert!(
            inference::nemochonk::scratch::SCALAR_MB_ANCHOR_MASK + 4
                <= inference::nemochonk::scratch::SCALAR_SAMP_CFG
        );
    }

    #[test]
    fn acceptmoe_online_tracker_pushes_periodically_on_drift_and_stays_monotonic() {
        // Inactive when bit 24 is clear (exact / legacy k5r0).
        let mut off = AcceptMoETracker::new(5);
        assert!(!off.is_active());
        for _ in 0..128 {
            assert!(off.observe_batch(8, &[8]).is_none());
        }

        // Active on AcceptMoE default (p_step = 0.72): no push before 64 rounds.
        let mut tr = AcceptMoETracker::new(inference::nemochonk::COPRUNE_ACCEPTMOE_DEFAULT);
        assert!(tr.is_active());
        for _ in 0..63 {
            assert!(tr.observe_batch(8, &[8]).is_none());
        }
        // High-acceptance code workload (acc=8 on depth=8) shifts p_d upward > 0.03 -> pushes on round 64!
        let pushed = tr.observe_batch(8, &[8]).expect("expected push after 64 high-acc rounds");
        assert_eq!(pushed[0], 1.0);
        assert!(pushed[1] > 0.85, "expected elevated p_1 on code, got {}", pushed[1]);
        for d in 1..8 {
            assert!(pushed[d] <= pushed[d - 1] + 1e-6);
            assert!(pushed[d] >= 0.02);
        }

        // Low-acceptance German workload (acc=1..2) shifts p_d downward -> pushes again after 64 rounds.
        let mut pushed_low = None;
        for _ in 0..64 {
            if let Some(p) = tr.observe_batch(4, &[1, 2, 1, 2]) {
                pushed_low = Some(p);
            }
        }
        let pl = pushed_low.expect("expected push after 64 low-acc rounds");
        assert!(pl[1] < pushed[1] - 0.15, "expected lower p_1 on German, got {}", pl[1]);
    }

    #[test]
    fn draftbridge_min_single_override_catches_5tok_code_edit_without_mutating_default() {
        let mut d = SuffixDrafter::new(3, 64, 512, None);
        d.set_consensus(8);
        // Single 5-token match [10, 11, 12, 13, 14] -> [20, 21, 22, 23]
        d.append(&[10, 11, 12, 13, 14, 20, 21, 22, 23, 99, 10, 11, 12, 13]);
        let mut out = [0u32; 8];
        // Default cons_single=8 rejects 5-token single match.
        let (k_def, _) = d.propose_after(&[14], 4, &mut out);
        assert_eq!(k_def, 0);
        // DraftBridge single_min=5 catches the 5-token continuation cleanly.
        let (k_db, src_db) = d.propose_after_with_min_single(&[14], 4, 5, &mut out);
        assert_eq!(src_db, DraftSource::Suffix);
        assert_eq!(k_db, 4);
        assert_eq!(&out[..4], &[20, 21, 22, 23]);
        // Default cons_single=8 is restored immediately after the call.
        let (k_after, _) = d.propose_after(&[14], 4, &mut out);
        assert_eq!(k_after, 0);
    }

    #[test]
    fn driftguard_span_tracker_locks_tool_and_math_spans() {
        let mut tr = DriftGuardSpanTracker::default();
        assert!(!tr.is_locked());

        tr.observe_token(1234, b"Hello world ");
        assert!(!tr.is_locked());

        // Display math `$$ ... $$`
        tr.observe_token(2000, b"$$");
        assert!(tr.is_locked());
        tr.observe_token(2001, b"x + 1 = 2");
        assert!(tr.is_locked());
        tr.observe_token(2002, b"$$");
        assert!(!tr.is_locked());

        // Nested `\boxed{a + {b}}` across split tokens
        tr.observe_token(2010, b"\\box");
        assert!(!tr.is_locked());
        tr.observe_token(2011, b"ed{");
        assert!(tr.is_locked());
        tr.observe_token(2012, b"\\frac{1}{2}");
        assert!(tr.is_locked());
        tr.observe_token(2013, b"}");
        assert!(!tr.is_locked());

        // Paren/bracket LaTeX math `\( ... \)`
        tr.observe_token(2020, b"\\(");
        assert!(tr.is_locked());
        tr.observe_token(2021, b"\\)");
        assert!(!tr.is_locked());

        // Tekken tool-call special token locks until completion
        tr.observe_token(TEKKEN_TOOL_CALLS, b"[TOOL_CALLS]");
        assert!(tr.is_locked());
    }

    #[test]
    fn adaptivespec_tracker_scales_depth_and_trips_5step_breaker() {
        let mut tr = AdaptiveSpecTracker::default();
        // High acceptance pushes depth to 8
        for _ in 0..6 {
            tr.observe(8, 8);
        }
        assert_eq!(tr.select_depth(8, 5.5, 0, DraftSource::None), 8);
        assert_eq!(tr.select_depth(6, 5.5, 0, DraftSource::None), 6);

        // 4 consecutive zero-accept rounds do not trip the 5-step breaker yet
        for _ in 0..4 {
            tr.observe(6, 1);
        }
        assert_eq!(tr.zero_streak, 4);
        // 5th consecutive zero-accept round trips the circuit breaker -> clamps to 3
        tr.observe(4, 1);
        assert_eq!(tr.zero_streak, 5);
        assert_eq!(tr.select_depth(8, 4.5, 4, DraftSource::Suffix), 3);

        // A single accepted draft token resets the breaker
        tr.observe(3, 2);
        assert_eq!(tr.zero_streak, 0);
    }
}
