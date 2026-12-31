//! Single-threaded GPU scheduler owning `ShmClient`.
//!
//! Dispatches:
//! - `c = 1` solo fast path: TC prefill + GDDR7 prefix cache + DFlash2 / host suffix speculative decode
//! - `c = 2..MAX_BATCH_SLOTS` continuous batching: multi-slot `STEP_MODE_MB_*` sharing weight reads

mod policies;
mod step;
#[cfg(test)]
pub(crate) mod tests;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use inference::ipc::{EngineKind, MAX_BATCH_SLOTS, SamplingParams};

use crate::model_store::{MappedModel, ShmClient, VisionPayload, VisionSpan};
use crate::server::ProxyMetrics;
use crate::suffix_drafter::SuffixDrafter;
use crate::tokenizer::Tokenizer;
use crate::vision::PreprocessedImage;

use policies::{AcceptMoETracker, AdaptiveSpecTracker, CurveKTracker, DF2_STEP_COSTS, DriftGuardSpanTracker};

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

/// Only tokenizers with explicit reasoning delimiters support forced closure.
/// Count generated openers just like the HTTP reasoning guard does.
pub struct ThinkingBudget {
    start: u32,
    end: u32,
    in_think: bool,
    remaining: u32,
    reserve: u32,
}

impl ThinkingBudget {
    pub fn new(tokenizer: &Tokenizer, enabled: bool, cap: u32, reserve: u32) -> Option<Self> {
        if !enabled || cap == 0 || reserve == 0 {
            return None;
        }
        Some(Self {
            start: tokenizer.think_start_token_id()?,
            end: tokenizer.think_end_token_id()?,
            in_think: tokenizer.starts_in_think(enabled),
            remaining: cap,
            reserve,
        })
    }

    fn observe(&mut self, tok: u32) {
        if tok == self.end {
            self.in_think = false;
        } else if tok == self.start {
            self.in_think = true;
        }
        if self.in_think {
            self.remaining = self.remaining.saturating_sub(1);
        }
    }
}

pub struct ChatJob {
    pub thinking_budget: Option<ThinkingBudget>,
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

impl ChatJob {
    // A speculative round commits all but its last output to KV. Bound the round
    // before dispatch, even outside a block where a new opener might be sampled.
    fn speculative_room(&self, emitted: u32, slot_max_seq: usize) -> usize {
        let left = self.max_tokens.saturating_sub(emitted) as usize;
        let Some(budget) = &self.thinking_budget else {
            return left;
        };
        let head = slot_max_seq.saturating_sub(self.prompt_tokens.len() + emitted as usize);
        left.min(head)
            .saturating_sub(budget.reserve as usize + 1) // charge the delimiter
            .min(budget.remaining as usize)
    }

    // Only the pending token can be replaced. The next decode must consume
    // exactly the same token we send to the HTTP reader.
    fn select_token(&mut self, tok: u32, emitted: u32, slot_max_seq: usize) -> u32 {
        let at_limit = self.speculative_room(emitted, slot_max_seq) == 0;
        let Some(budget) = &mut self.thinking_budget else {
            return tok;
        };
        // Tekken samples its opener. Even a short request needs the pair in
        // order, so shrink an oversized reserve before dropping that opener.
        let reopening = emitted != 0 && tok == budget.start;
        let selected = if at_limit && (budget.in_think || reopening) {
            budget.end
        } else {
            tok
        };
        budget.observe(selected);
        selected
    }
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
        let n_toks = toks.len();
        if n_toks == 0 {
            return None;
        }
        if self.job.thinking_budget.is_some()
            && n_toks > self.job.speculative_room(self.comp_tokens, self.slot_max_seq)
        {
            let _ = self.job.tx.send(JobEvent::Error("speculation exceeded thinking budget".into()));
            return Some(FinishOutcome::new("error", false));
        }
        self.prev2 = np2;
        self.prev1 = np1;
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
            if let Some(budget) = &mut self.job.thinking_budget {
                budget.observe(t);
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
    #[allow(clippy::too_many_arguments)]
    fn apply_single_token(
        &mut self,
        cur_tok: u32,
        next_tok: u32,
        np2: u32,
        np1: u32,
        gpu_ns: u64,
        host_draft_enabled: bool,
        drift_tokenizer: Option<&Tokenizer>,
    ) -> Option<FinishOutcome> {
        let next_tok = self.job.select_token(next_tok, self.comp_tokens, self.slot_max_seq);
        if let Some(tokenizer) = drift_tokenizer {
            self.dg_span.observe_token(next_tok, tokenizer.token_bytes(next_tok));
        }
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

/// Return the pending decode input only if the job is still active.
fn emit_prefill_first_token(
    job: &mut ChatJob,
    slot_max_seq: usize,
    first_tok: u32,
    prefill_gpu_ns: u64,
    cached_tokens: usize,
    restore_ns: u64,
) -> Option<u32> {
    let first_tok = job.select_token(first_tok, 0, slot_max_seq);
    let ttft_ms = job.created_at.elapsed().as_secs_f64() * 1e3;
    let _ = job.tx.send(JobEvent::PrefillDone {
        ttft_ms,
        prefill_gpu_ns,
        cached_tokens,
        cache_restore_ms: (restore_ns as f64) * 1e-6,
    });
    if job.stop_tokens.contains(&first_tok) {
        let _ = job.tx.send(JobEvent::Done { finish_reason: "stop" });
        return None;
    }
    let send_res = job.tx.send(JobEvent::Token {
        tok: first_tok,
        gpu_ns: 0,
        spec_round_inc: 0,
        spec_acc_inc: 0,
    });
    if send_res.is_err() {
        return None;
    }
    if job.max_tokens <= 1 || job.prompt_tokens.len() + 1 >= slot_max_seq {
        let _ = job.tx.send(JobEvent::Done { finish_reason: "length" });
        return None;
    }
    Some(first_tok)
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
            // Drop any cancelled active jobs before scheduling the next GPU step, resetting their
            // GPU active slot immediately so their KV blocks are not leaked in VRAM.
            let mut cancelled_slots = [u32::MAX; MAX_BATCH_SLOTS];
            let mut n_cancelled = 0usize;
            self.active.retain(|aj| {
                if aj.job.cancelled.load(Ordering::Relaxed) {
                    if n_cancelled < MAX_BATCH_SLOTS {
                        cancelled_slots[n_cancelled] = aj.slot_id;
                        n_cancelled += 1;
                    }
                    false
                } else {
                    true
                }
            });
            for &sid in &cancelled_slots[..n_cancelled] {
                self.release_slot(sid);
            }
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
                let Some(first_tok) = emit_prefill_first_token(
                    &mut job, slot_max_seq, pf.first_tok, pf.prefill_gpu_ns,
                    pf.cached_tokens, pf.restore_ns,
                ) else {
                    self.release_slot(0);
                    return;
                };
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
                    phase: SlotPhase::Decode { last_tok: first_tok },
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
                            tr.observe_token(first_tok, self.tokenizer.token_bytes(first_tok));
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
                self.release_slot(0);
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


    pub(super) fn release_slot(&mut self, slot_id: u32) {
        let _ = self.client.reset_active_slot(slot_id, SamplingParams::default(), 1, 0);
        self.free_slots[slot_id as usize] = true;
    }

    fn finish_and_retain(&mut self, outcomes: &[Option<FinishOutcome>]) {
        let mut released_slots = [u32::MAX; MAX_BATCH_SLOTS];
        let mut n_released = 0usize;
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
                if n_released < MAX_BATCH_SLOTS {
                    released_slots[n_released] = aj.slot_id;
                    n_released += 1;
                }
                false
            } else {
                true
            }
        });
        for &sid in &released_slots[..n_released] {
            self.release_slot(sid);
        }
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
        let mut failed_slots = [u32::MAX; MAX_BATCH_SLOTS];
        let mut n_failed = 0usize;
        for &idx in selected {
            let _ = self.active[idx].job.tx.send(JobEvent::Error(err.clone()));
            if n_failed < MAX_BATCH_SLOTS {
                failed_slots[n_failed] = self.active[idx].slot_id;
                n_failed += 1;
            }
        }
        let mut i = 0usize;
        self.active.retain(|_| {
            let rm = selected.contains(&i);
            i += 1;
            !rm
        });
        for &sid in &failed_slots[..n_failed] {
            self.release_slot(sid);
        }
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
