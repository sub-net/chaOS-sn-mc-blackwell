//! Minimal zero-dependency OpenAI-compatible HTTP/1.1 + SSE server for `host-proxy`.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /metrics` (Prometheus exposition format + Ring-0 GPU telemetry)
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE & non-streaming JSON, Qwen4 `<think>` split)

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;

#[inline]
fn peer_disconnected(stream: &TcpStream) -> bool {
    let mut pfd = libc::pollfd {
        fd: stream.as_raw_fd(),
        events: libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
    rc > 0 && (pfd.revents & (libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
}

use inference::kernels::MAX_BATCH_SLOTS;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::MappedShm;
use crate::model_store::{MappedModel, ShmClient, VisionPayload, VisionSpan};
use crate::suffix_drafter::{DraftSource, SuffixDrafter};
use crate::tokenizer::{
    ChatPart, Qwen4Tokenizer, StreamDecoder, TOK_ENDOFTEXT, TOK_IM_END, TOK_IM_START,
    TOK_THINK_END, TOK_THINK_START,
};
use crate::vision::{PreprocessedImage, preprocess_image_url};

pub struct PendingVision {
    pub images: Vec<(usize, PreprocessedImage)>,
    pub pos_thw: Vec<[u32; 3]>,
    pub rope_delta: i32,
}

#[inline]
fn is_stop_tok(tok: u32) -> bool {
    tok == TOK_ENDOFTEXT || tok == TOK_IM_END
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
    pub max_tokens: u32,
    pub temperature: f32,
    pub seed: u64,
    pub loop_depth: u32,
    pub eos_id: u32,
    pub created_at: Instant,
    pub cancelled: Arc<AtomicBool>,
    pub tx: mpsc::Sender<JobEvent>,
}

enum SlotPhase {
    Prefill { next_idx: usize },
    Decode { last_tok: u32 },
}

struct ActiveJob {
    slot_id: u32,
    slot_max_seq: usize,
    job: ChatJob,
    phase: SlotPhase,
    prev2: u32,
    prev1: u32,
    comp_tokens: u32,
    cached_tokens: usize,
    restore_ns: u64,
    prefill_gpu_ns: u64,
    df_dirty: bool,
    df_ema_acc: f32,
    committed_tokens: Vec<u32>,
    drafter: SuffixDrafter,
}

fn make_job_drafter(
    prompt_tokens: &[u32],
    max_tokens: u32,
    digit0: Option<u32>,
    enabled: bool,
) -> SuffixDrafter {
    let cap = if enabled {
        prompt_tokens
            .len()
            .saturating_add(max_tokens as usize)
            .clamp(2048, 32_768)
    } else {
        64
    };
    let mut drafter = SuffixDrafter::new(3, 64, cap, digit0);
    drafter.set_consensus(8);
    if enabled {
        drafter.append(prompt_tokens);
    }
    drafter
}

/// Spawn the single GPU scheduler thread that owns `ShmClient` and runs:
/// - `c = 1` solo fast path: `B=16` prefill + GDDR7 prefix cache + `DFlash2` / host suffix speculative decode
/// - `c = 2..MAX_BATCH_SLOTS` continuous batching: true multi-slot `STEP_MODE_MB_*` sharing weight reads
pub fn spawn_gpu_scheduler(
    model: Arc<MappedModel>,
    mut client: ShmClient,
    digit0: Option<u32>,
    metrics: Arc<ProxyMetrics>,
) -> mpsc::Sender<ChatJob> {
    let (job_tx, job_rx) = mpsc::channel::<ChatJob>();
    std::thread::spawn(move || {
        let max_slots = client.active_slot_count().clamp(1, MAX_BATCH_SLOTS);
        let slot0_max_seq = client.max_seq_len() as usize;
        let extra_slot_max_seq = slot0_max_seq.min(client.aux_slot_max_seq());
        let use_dflash2 = model.has_dflash2();
        let adaptive_df2 = model.header().is_some_and(|h| h.num_experts >= 512);
        let host_draft_enabled = std::env::var("CHAOS_HOST_DRAFT")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let mut free_slots = [false; MAX_BATCH_SLOTS];
        for s in free_slots.iter_mut().take(max_slots) {
            *s = true;
        }
        let mut waiting: VecDeque<ChatJob> = VecDeque::new();
        let mut active: Vec<ActiveJob> = Vec::with_capacity(max_slots);
        let mut rr_prefer_t1 = false;
        let mut last_was_b0_prefill = false;

        loop {
            // Drop any cancelled active jobs before scheduling the next GPU step.
            active.retain(|aj| {
                if aj.job.cancelled.load(Ordering::Relaxed) {
                    free_slots[aj.slot_id as usize] = true;
                    false
                } else {
                    true
                }
            });
            waiting.retain(|j| !j.cancelled.load(Ordering::Relaxed));

            if active.is_empty() && waiting.is_empty() {
                match job_rx.recv() {
                    Ok(j) => waiting.push_back(j),
                    Err(_) => break,
                }
            }
            while let Ok(j) = job_rx.try_recv() {
                if !j.cancelled.load(Ordering::Relaxed) {
                    waiting.push_back(j);
                }
            }

            // Admit waiting jobs into free GPU active slots (prefer slot 0 for 128K + DFlash2).
            // Preserve FIFO order: if the head job requires slot 0 (vision, >512 uncached tokens,
            // or long context) and cannot enter yet, stop admitting bypassing jobs so active drains
            // cleanly without starving the head job.
            while let Some(job) = waiting.pop_front() {
                if job.cancelled.load(Ordering::Relaxed) {
                    continue;
                }
                let is_vision = job.vision.is_some();
                // Auxiliary slots use slow B=16 non-TC prefill (~400 tok/s) and stall active
                // decodes. Hold prompts with >256 uncached tokens (and all vision jobs) for
                // slot 0's Tensor Core B=4096 prefill (~4,500-6,500 tok/s) + prefix caching.
                const TC_PREFILL_THRESHOLD: usize = 256;
                let cached_hit = if is_vision {
                    0
                } else {
                    client
                        .find_prefix_match(&job.prompt_tokens, job.loop_depth, slot0_max_seq)
                        .map(|(_, hlen, _, _)| hlen)
                        .unwrap_or(0)
                };
                let uncached_tokens = job.prompt_tokens.len().saturating_sub(cached_hit);
                let want_tc_solo = is_vision || uncached_tokens > TC_PREFILL_THRESHOLD;
                if want_tc_solo && (!active.is_empty() || !free_slots[0]) {
                    waiting.push_front(job);
                    break;
                }
                let need_long = job.prompt_tokens.len() + (job.max_tokens as usize) > extra_slot_max_seq;
                let chosen_slot = if free_slots[0] {
                    Some(0u32)
                } else if !need_long {
                    (1..max_slots).find(|&s| free_slots[s]).map(|s| s as u32)
                } else {
                    None
                };
                let Some(slot_id) = chosen_slot else {
                    waiting.push_front(job);
                    break;
                };
                let slot_max_seq = if slot_id == 0 {
                    slot0_max_seq
                } else {
                    extra_slot_max_seq
                };
                if job.prompt_tokens.len() >= slot_max_seq {
                    let _ = job.tx.send(JobEvent::Error(format!(
                        "400:prompt length {} exceeds slot capacity {}",
                        job.prompt_tokens.len(),
                        slot_max_seq
                    )));
                    continue;
                }
                free_slots[slot_id as usize] = false;

                // Solo `c=1` fast path (and all multimodal / large-uncached TC prefill jobs): run directly on slot 0!
                // Also run solo fast path if the next waiting job cannot be admitted concurrently anyway.
                let next_blocks_concurrent = waiting.front().is_some_and(|nj| {
                    nj.vision.is_some()
                        || nj.prompt_tokens.len() + (nj.max_tokens as usize) > extra_slot_max_seq
                        || nj.prompt_tokens.len() > TC_PREFILL_THRESHOLD
                });
                if active.is_empty()
                    && slot_id == 0
                    && (waiting.is_empty() || want_tc_solo || next_blocks_concurrent)
                {
                    let pf_res = if let Some(ref pend) = job.vision {
                        let mut spans = Vec::with_capacity(pend.images.len());
                        let mut vis_err: Option<String> = None;
                        let vis_out_hidden = model.header().map(|h| h.hidden_size as usize).unwrap_or(2048);
                        for (start_idx, prep) in &pend.images {
                            match client.encode_vision_gpu(prep, vis_out_hidden) {
                                Ok((embeds_bf16, v_ns)) => {
                                    eprintln!(
                                        "[vis]  Ring-0 GPU ViT {}x{} ({} tok) in {:.2}ms",
                                        prep.grid_w * 16,
                                        prep.grid_h * 16,
                                        prep.num_tokens,
                                        (v_ns as f64) * 1e-6,
                                    );
                                    spans.push(VisionSpan {
                                        start_idx: *start_idx,
                                        num_tokens: prep.num_tokens,
                                        embeds_bf16,
                                    });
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
                            client.prefill_multimodal(
                                &model,
                                &job.prompt_tokens,
                                &vis_payload,
                                job.eos_id,
                                job.temperature,
                                job.seed,
                                job.loop_depth,
                                &job.cancelled,
                            )
                        }
                    } else {
                        client.prefill_cached(
                            &model,
                            &job.prompt_tokens,
                            job.eos_id,
                            job.temperature,
                            job.seed,
                            job.loop_depth,
                            &job.split_points,
                            &job.cancelled,
                        )
                    };
                    match pf_res {
                        Ok(pf) => {
                            let ttft_ms = job.created_at.elapsed().as_secs_f64() * 1e3;
                            let _ = job.tx.send(JobEvent::PrefillDone {
                                ttft_ms,
                                prefill_gpu_ns: pf.prefill_gpu_ns,
                                cached_tokens: pf.cached_tokens,
                                cache_restore_ms: (pf.restore_ns as f64) * 1e-6,
                            });
                            let first_tok = pf.first_tok;
                            if is_stop_tok(first_tok) {
                                let _ = job.tx.send(JobEvent::Done {
                                    finish_reason: "stop",
                                });
                                free_slots[0] = true;
                                continue;
                            }
                            if job.tx.send(JobEvent::Token {
                                tok: first_tok,
                                gpu_ns: 0,
                                spec_round_inc: 0,
                                spec_acc_inc: 0,
                            }).is_err() {
                                free_slots[0] = true;
                                continue;
                            }
                            if job.max_tokens <= 1 || job.prompt_tokens.len() + 1 >= slot_max_seq {
                                let _ = job.tx.send(JobEvent::Done {
                                    finish_reason: "length",
                                });
                                free_slots[0] = true;
                                continue;
                            }
                            let committed = job.prompt_tokens.clone();
                            let drafter = make_job_drafter(
                                &job.prompt_tokens,
                                job.max_tokens,
                                digit0,
                                host_draft_enabled,
                            );
                            active.push(ActiveJob {
                                slot_id: 0,
                                slot_max_seq,
                                job,
                                phase: SlotPhase::Decode { last_tok: first_tok },
                                prev2: pf.prev2,
                                prev1: pf.prev1,
                                comp_tokens: 1,
                                cached_tokens: pf.cached_tokens,
                                restore_ns: pf.restore_ns,
                                prefill_gpu_ns: pf.prefill_gpu_ns,
                                df_dirty: false,
                                df_ema_acc: 8.0,
                                committed_tokens: committed,
                                drafter,
                            });
                        }
                        Err(e) => {
                            let _ = job.tx.send(JobEvent::Error(e));
                            free_slots[0] = true;
                        }
                    }
                } else {
                    // Concurrent admission: restore prefix cache into `slot_id` if available, else reset slot.
                    let mut start_idx = 0usize;
                    let mut p2 = job.eos_id;
                    let mut p1 = job.eos_id;
                    let mut cached = 0usize;
                    let mut r_ns = 0u64;
                    let mut init_ok = true;
                    if let Some((cid, hlen, hp2, hp1)) =
                        client.find_prefix_match(&job.prompt_tokens, job.loop_depth, slot_max_seq)
                    {
                        match client.restore_prefix_to_slot(
                            slot_id,
                            cid,
                            job.temperature,
                            job.seed,
                            job.loop_depth,
                        ) {
                            Ok((rpos, dma_ns)) if rpos == hlen => {
                                start_idx = hlen;
                                p2 = hp2;
                                p1 = hp1;
                                cached = hlen;
                                r_ns = dma_ns;
                            }
                            _ => {
                                if let Err(e) = client.reset_active_slot(
                                    slot_id,
                                    job.temperature,
                                    job.seed,
                                    job.loop_depth,
                                ) {
                                    let _ = job.tx.send(JobEvent::Error(e));
                                    init_ok = false;
                                }
                            }
                        }
                    } else if let Err(e) = client.reset_active_slot(
                        slot_id,
                        job.temperature,
                        job.seed,
                        job.loop_depth,
                    ) {
                        let _ = job.tx.send(JobEvent::Error(e));
                        init_ok = false;
                    }
                    if !init_ok {
                        free_slots[slot_id as usize] = true;
                        continue;
                    }
                    let committed = job.prompt_tokens[..start_idx].to_vec();
                    let drafter = make_job_drafter(
                        &job.prompt_tokens,
                        job.max_tokens,
                        digit0,
                        host_draft_enabled,
                    );
                    active.push(ActiveJob {
                        slot_id,
                        slot_max_seq,
                        job,
                        phase: SlotPhase::Prefill { next_idx: start_idx },
                        prev2: p2,
                        prev1: p1,
                        comp_tokens: 0,
                        cached_tokens: cached,
                        restore_ns: r_ns,
                        prefill_gpu_ns: 0,
                        df_dirty: false,
                        df_ema_acc: 8.0,
                        committed_tokens: committed,
                        drafter,
                    });
                }
            }

            if active.is_empty() {
                continue;
            }

            // Case A: Solo `c=1` in slot 0 -> run full-speed DFlash2 (text) or `decode_one` (vision/dirty).
            // Any job still in `waiting` after the admission loop above is waiting for slot 0 to drain,
            // so keeping full speed here clears slot 0 as fast as possible.
            if active.len() == 1
                && active[0].slot_id == 0
                && matches!(active[0].phase, SlotPhase::Decode { .. })
            {
                let aj = &mut active[0];
                let SlotPhase::Decode { last_tok } = aj.phase else {
                    unreachable!()
                };
                let rem = (aj.job.max_tokens.saturating_sub(aj.comp_tokens)) as usize;
                let eos_id = aj.job.eos_id;
                let mut finished: Option<&'static str> = None;
                let mut clean_save = false;

                if use_dflash2
                    && !aj.df_dirty
                    && rem >= 2
                    && (aj.committed_tokens.len() + 8) < aj.slot_max_seq
                {
                    let max_emit = if adaptive_df2 {
                        let cap = if aj.df_ema_acc < 3.6 {
                            5
                        } else if aj.df_ema_acc < 5.2 {
                            6
                        } else {
                            8
                        };
                        rem.min(cap)
                    } else {
                        rem
                    };
                    let mut host_buf = [0u32; 7];
                    let max_host_k = (max_emit - 1).min(7);
                    let (host_k, host_src) = if host_draft_enabled && max_host_k >= 2 {
                        aj.drafter
                            .propose_after(&[last_tok], max_host_k, &mut host_buf)
                    } else {
                        (0, DraftSource::None)
                    };
                    let use_host = host_k >= 4
                        || (host_src == DraftSource::Numeric && host_k >= 2)
                        || (host_k == max_emit - 1 && host_k >= 2);
                    let step_res = if use_host {
                        client.verify_draft_tokens(
                            &model,
                            aj.prev2,
                            aj.prev1,
                            last_tok,
                            &host_buf,
                            host_k + 1,
                            eos_id,
                        )
                    } else {
                        client.decode_dflash2(
                            &model, aj.prev2, aj.prev1, last_tok, eos_id, max_emit,
                        )
                    };
                    match step_res {
                        Ok((toks, dt_ns, np2, np1)) => {
                            let n_toks = toks.len();
                            if use_host {
                                metrics
                                    .host_draft_rounds_total
                                    .fetch_add(1, Ordering::Relaxed);
                                metrics
                                    .host_draft_accepted_total
                                    .fetch_add(n_toks as u64, Ordering::Relaxed);
                            } else {
                                aj.df_ema_acc = 0.6 * aj.df_ema_acc + 0.4 * (n_toks as f32);
                            }
                            aj.prev2 = np2;
                            aj.prev1 = np1;
                            aj.committed_tokens.push(last_tok);
                            for &t in &toks[..n_toks.saturating_sub(1)] {
                                aj.committed_tokens.push(t);
                            }
                            if host_draft_enabled {
                                aj.drafter.append(&[last_tok]);
                                if n_toks > 1 {
                                    aj.drafter.append(&toks[..n_toks - 1]);
                                }
                            }
                            for (ti, &t) in toks.iter().enumerate() {
                                if is_stop_tok(t) {
                                    finished = Some("stop");
                                    clean_save = ti + 1 == n_toks;
                                    break;
                                }
                                aj.comp_tokens += 1;
                                let send_res = aj.job.tx.send(JobEvent::Token {
                                    tok: t,
                                    gpu_ns: if ti == 0 { dt_ns } else { 0 },
                                    spec_round_inc: if ti == 0 { 1 } else { 0 },
                                    spec_acc_inc: if ti == 0 { n_toks as u32 } else { 0 },
                                });
                                if send_res.is_err() {
                                    finished = Some("abort");
                                    break;
                                }
                                aj.phase = SlotPhase::Decode { last_tok: t };
                                if aj.comp_tokens >= aj.job.max_tokens {
                                    finished = Some("length");
                                    clean_save = ti + 1 == n_toks;
                                    break;
                                }
                            }
                        }
                        Err(e) => {
                            let _ = aj.job.tx.send(JobEvent::Error(e));
                            finished = Some("error");
                        }
                    }
                } else {
                    match client.decode_one(&model, aj.prev2, aj.prev1, last_tok, eos_id) {
                        Ok((next_tok, dt_ns, np2, np1)) => {
                            aj.prev2 = np2;
                            aj.prev1 = np1;
                            aj.committed_tokens.push(last_tok);
                            if host_draft_enabled {
                                aj.drafter.append(&[last_tok]);
                            }
                            if is_stop_tok(next_tok) {
                                finished = Some("stop");
                                clean_save = true;
                            } else {
                                aj.comp_tokens += 1;
                                if aj.job.tx.send(JobEvent::Token {
                                    tok: next_tok,
                                    gpu_ns: dt_ns,
                                    spec_round_inc: 0,
                                    spec_acc_inc: 0,
                                }).is_err() {
                                    finished = Some("abort");
                                } else {
                                    aj.phase = SlotPhase::Decode { last_tok: next_tok };
                                    if aj.comp_tokens >= aj.job.max_tokens
                                        || aj.committed_tokens.len() + 1 >= aj.slot_max_seq
                                    {
                                        finished = Some("length");
                                        clean_save = true;
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let _ = aj.job.tx.send(JobEvent::Error(e));
                            finished = Some("error");
                        }
                    }
                }

                if let Some(reason) = finished {
                    if clean_save
                        && aj.job.vision.is_none()
                        && aj.committed_tokens.len() > aj.job.prompt_tokens.len()
                        && aj.committed_tokens.len() >= 64
                    {
                        let _ = client.save_prefix_checkpoint(
                            &aj.committed_tokens,
                            aj.job.loop_depth,
                            aj.prev2,
                            aj.prev1,
                        );
                    }
                    if reason != "error" && reason != "abort" {
                        let _ = aj.job.tx.send(JobEvent::Done {
                            finish_reason: reason,
                        });
                    }
                    free_slots[0] = true;
                    active.clear();
                }
                continue;
            }

            // Case B0: Fast batched slot prefill for any concurrently admitted job still in Prefill.
            // Alternate 1 prefill chunk (64 tok) with 1 decode step when decoders are active so
            // concurrent decoders never stall during auxiliary prefill.
            let has_active_decoders = active
                .iter()
                .any(|a| matches!(a.phase, SlotPhase::Decode { .. }));
            if (!last_was_b0_prefill || !has_active_decoders)
                && let Some(pidx) = active
                    .iter()
                    .position(|a| matches!(a.phase, SlotPhase::Prefill { .. }))
            {
                let mut remove_it = false;
                {
                    let aj = &mut active[pidx];
                    let SlotPhase::Prefill { next_idx } = aj.phase else { unreachable!() };
                    let plen = aj.job.prompt_tokens.len();
                    let end = (next_idx + 64).min(plen);
                    let is_last = end == plen;
                    match client.step_slot_prefill(
                        &model,
                        aj.slot_id,
                        &aj.job.prompt_tokens[next_idx..end],
                        aj.job.eos_id,
                        aj.prev2,
                        aj.prev1,
                        is_last,
                    ) {
                        Ok((sampled, dt_ns, np2, np1)) => {
                            aj.prev2 = np2;
                            aj.prev1 = np1;
                            aj.committed_tokens.extend_from_slice(&aj.job.prompt_tokens[next_idx..end]);
                            aj.prefill_gpu_ns = aj.prefill_gpu_ns.saturating_add(dt_ns);
                            if is_last {
                                let ttft_ms = aj.job.created_at.elapsed().as_secs_f64() * 1e3;
                                let _ = aj.job.tx.send(JobEvent::PrefillDone {
                                    ttft_ms,
                                    prefill_gpu_ns: aj.prefill_gpu_ns,
                                    cached_tokens: aj.cached_tokens,
                                    cache_restore_ms: (aj.restore_ns as f64) * 1e-6,
                                });
                                if is_stop_tok(sampled) {
                                    let _ = aj.job.tx.send(JobEvent::Done { finish_reason: "stop" });
                                    remove_it = true;
                                } else {
                                    aj.comp_tokens += 1;
                                    if aj.job.tx.send(JobEvent::Token {
                                        tok: sampled,
                                        gpu_ns: 0,
                                        spec_round_inc: 0,
                                        spec_acc_inc: 0,
                                    }).is_err() {
                                        remove_it = true;
                                    } else if aj.comp_tokens >= aj.job.max_tokens
                                        || aj.committed_tokens.len() + 1 >= aj.slot_max_seq
                                    {
                                        let _ = aj.job.tx.send(JobEvent::Done { finish_reason: "length" });
                                        remove_it = true;
                                    } else {
                                        aj.phase = SlotPhase::Decode { last_tok: sampled };
                                    }
                                }
                            } else {
                                aj.phase = SlotPhase::Prefill { next_idx: end };
                            }
                        }
                        Err(e) => {
                            let _ = aj.job.tx.send(JobEvent::Error(e));
                            remove_it = true;
                        }
                    }
                }
                if remove_it {
                    let slot = active.remove(pidx).slot_id as usize;
                    free_slots[slot] = true;
                }
                last_was_b0_prefill = true;
                continue;
            }
            last_was_b0_prefill = false;

            // Case B: Multi-slot continuous batching (`bs = 1..MAX_BATCH_SLOTS` sharing weights in one GPU launch!)
            let has_t1 = active
                .iter()
                .any(|a| matches!(a.phase, SlotPhase::Decode { .. }) && a.job.loop_depth == 1);
            let has_t3 = active
                .iter()
                .any(|a| matches!(a.phase, SlotPhase::Decode { .. }) && a.job.loop_depth != 1);
            let step_use_t1 = if has_t1 && has_t3 {
                rr_prefer_t1 = !rr_prefer_t1;
                rr_prefer_t1
            } else {
                has_t1
            };

            let mut selected: Vec<usize> = Vec::with_capacity(MAX_BATCH_SLOTS);
            for (idx, aj) in active.iter().enumerate() {
                if !matches!(aj.phase, SlotPhase::Decode { .. })
                    || (aj.job.loop_depth == 1) != step_use_t1
                {
                    continue;
                }
                if selected.len() >= MAX_BATCH_SLOTS {
                    break;
                }
                selected.push(idx);
            }
            if selected.is_empty() {
                continue;
            }

            let k_blk_try: usize = if selected.len() <= 4 { 8 } else { 4 };
            let can_mb_df2 = use_dflash2
                && selected.iter().all(|&idx| {
                    let aj = &active[idx];
                    let rem = aj.job.max_tokens.saturating_sub(aj.comp_tokens) as usize;
                    let cur_len = aj.job.prompt_tokens.len() + (aj.comp_tokens as usize);
                    matches!(aj.phase, SlotPhase::Decode { .. })
                        && !aj.df_dirty
                        && aj.job.vision.is_none()
                        && rem >= 2
                        && (cur_len + k_blk_try) < aj.slot_max_seq
                });

            if can_mb_df2 {
                let mut df_lanes: Vec<(u32, u32, u32, u32, u32)> = Vec::with_capacity(selected.len());
                for &idx in &selected {
                    let aj = &active[idx];
                    let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
                    df_lanes.push((aj.slot_id, aj.prev2, aj.prev1, last_tok, aj.job.eos_id));
                }
                match client.decode_mb_dflash2(&model, &df_lanes, step_use_t1) {
                    Ok((lane_results, dt_ns)) => {
                        let per_lane_ns = dt_ns / (selected.len() as u64).max(1);
                        let mut remove_flags = vec![false; active.len()];
                        let mut save_flags = vec![false; active.len()];
                        for (bi, &idx) in selected.iter().enumerate() {
                            let aj = &mut active[idx];
                            let (ref toks, np2, np1) = lane_results[bi];
                            let anchor_tok = df_lanes[bi].3;
                            aj.prev2 = np2;
                            aj.prev1 = np1;
                            let n_toks = toks.len();
                            aj.committed_tokens.push(anchor_tok);
                            for &t in &toks[..n_toks.saturating_sub(1)] {
                                aj.committed_tokens.push(t);
                            }
                            if host_draft_enabled {
                                aj.drafter.append(&[anchor_tok]);
                                if n_toks > 1 {
                                    aj.drafter.append(&toks[..n_toks - 1]);
                                }
                            }
                            for (ti, &t) in toks.iter().enumerate() {
                                if is_stop_tok(t) {
                                    let _ = aj.job.tx.send(JobEvent::Done { finish_reason: "stop" });
                                    remove_flags[idx] = true;
                                    save_flags[idx] = ti + 1 == n_toks;
                                    break;
                                }
                                aj.comp_tokens += 1;
                                if aj.job.tx.send(JobEvent::Token {
                                    tok: t,
                                    gpu_ns: if ti == 0 { per_lane_ns } else { 0 },
                                    spec_round_inc: if ti == 0 { 1 } else { 0 },
                                    spec_acc_inc: if ti == 0 { n_toks as u32 } else { 0 },
                                }).is_err() {
                                    remove_flags[idx] = true;
                                    break;
                                }
                                aj.phase = SlotPhase::Decode { last_tok: t };
                                if aj.comp_tokens >= aj.job.max_tokens
                                    || (aj.job.prompt_tokens.len() + aj.comp_tokens as usize) >= aj.slot_max_seq
                                {
                                    let _ = aj.job.tx.send(JobEvent::Done { finish_reason: "length" });
                                    remove_flags[idx] = true;
                                    save_flags[idx] = ti + 1 == n_toks;
                                    break;
                                }
                            }
                        }
                        let mut i = 0usize;
                        active.retain(|aj| {
                            let rm = remove_flags[i];
                            let sv = save_flags[i];
                            i += 1;
                            if rm {
                                if sv
                                    && aj.job.vision.is_none()
                                    && aj.committed_tokens.len() > aj.job.prompt_tokens.len()
                                    && aj.committed_tokens.len() >= 64
                                {
                                    let _ = client.save_prefix_checkpoint_from_slot(
                                        aj.slot_id,
                                        &aj.committed_tokens,
                                        aj.job.loop_depth,
                                        aj.prev2,
                                        aj.prev1,
                                    );
                                }
                                free_slots[aj.slot_id as usize] = true;
                            }
                            !rm
                        });
                    }
                    Err(e) => {
                        for &idx in &selected {
                            let _ = active[idx].job.tx.send(JobEvent::Error(e.clone()));
                            free_slots[active[idx].slot_id as usize] = true;
                        }
                        let mut i = 0usize;
                        active.retain(|_| {
                            let rm = selected.contains(&i);
                            i += 1;
                            !rm
                        });
                    }
                }
                continue;
            }

            let mut lanes: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(selected.len());
            for &idx in &selected {
                let aj = &active[idx];
                let cur_tok = match aj.phase {
                    SlotPhase::Prefill { next_idx } => aj.job.prompt_tokens[next_idx],
                    SlotPhase::Decode { last_tok } => last_tok,
                };
                lanes.push((aj.slot_id, aj.prev2, aj.prev1, cur_tok));
            }

            match client.step_multi_batch(&model, &lanes, step_use_t1) {
                Ok((out_toks, dt_ns)) => {
                    let per_lane_ns = dt_ns / (lanes.len() as u64).max(1);
                    let mut remove_flags = vec![false; active.len()];
                    let mut save_flags = vec![false; active.len()];
                    for (bi, &idx) in selected.iter().enumerate() {
                        let aj = &mut active[idx];
                        let cur_tok = lanes[bi].3;
                        let eos_id = aj.job.eos_id;
                        if cur_tok == eos_id {
                            aj.prev2 = eos_id;
                            aj.prev1 = eos_id;
                        } else {
                            aj.prev2 = aj.prev1;
                            aj.prev1 = cur_tok;
                        }
                        aj.committed_tokens.push(cur_tok);
                        let sampled = out_toks[bi];
                        if host_draft_enabled {
                            aj.drafter.append(&[cur_tok]);
                        }
                        if is_stop_tok(sampled) {
                            let _ = aj.job.tx.send(JobEvent::Done {
                                finish_reason: "stop",
                            });
                            remove_flags[idx] = true;
                            save_flags[idx] = true;
                        } else {
                            aj.comp_tokens += 1;
                            if aj.job.tx.send(JobEvent::Token {
                                tok: sampled,
                                gpu_ns: per_lane_ns,
                                spec_round_inc: 0,
                                spec_acc_inc: 0,
                            }).is_err() {
                                remove_flags[idx] = true;
                            } else if aj.comp_tokens >= aj.job.max_tokens
                                || aj.committed_tokens.len() + 1 >= aj.slot_max_seq
                            {
                                let _ = aj.job.tx.send(JobEvent::Done {
                                    finish_reason: "length",
                                });
                                remove_flags[idx] = true;
                                save_flags[idx] = true;
                            } else {
                                aj.phase = SlotPhase::Decode { last_tok: sampled };
                            }
                        }
                    }
                    let mut i = 0usize;
                    active.retain(|aj| {
                        let rm = remove_flags[i];
                        let sv = save_flags[i];
                        i += 1;
                        if rm {
                            if sv
                                && aj.job.vision.is_none()
                                && aj.committed_tokens.len() > aj.job.prompt_tokens.len()
                                && aj.committed_tokens.len() >= 64
                            {
                                let _ = client.save_prefix_checkpoint_from_slot(
                                    aj.slot_id,
                                    &aj.committed_tokens,
                                    aj.job.loop_depth,
                                    aj.prev2,
                                    aj.prev1,
                                );
                            }
                            free_slots[aj.slot_id as usize] = true;
                        }
                        !rm
                    });
                }
                Err(e) => {
                    for &idx in &selected {
                        let _ = active[idx].job.tx.send(JobEvent::Error(e.clone()));
                        free_slots[active[idx].slot_id as usize] = true;
                    }
                    let mut i = 0usize;
                    active.retain(|_| {
                        let rm = selected.contains(&i);
                        i += 1;
                        !rm
                    });
                }
            }
        }
    });
    job_tx
}

#[derive(Default)]
pub struct ProxyMetrics {
    pub requests_total: AtomicU64,
    pub requests_errors_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub completion_tokens_total: AtomicU64,
    pub prefix_hits_total: AtomicU64,
    pub prefix_cached_tokens_total: AtomicU64,
    pub spec_rounds_total: AtomicU64,
    pub spec_accepted_tokens_total: AtomicU64,
    pub host_draft_rounds_total: AtomicU64,
    pub host_draft_accepted_total: AtomicU64,
    pub last_decode_tps_milli: AtomicU64,
}

struct ActiveRequestGuard<'a>(&'a AtomicU64);

impl<'a> ActiveRequestGuard<'a> {
    fn enter(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}

impl Drop for ActiveRequestGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct ServerState {
    pub model_name: String,
    pub default_loop_depth: u32,
    pub vram_mib: u64,
    pub prefix_slots: usize,
    pub max_seq_len: u32,
    pub batch_slots: usize,
    pub model: Arc<MappedModel>,
    pub vision_enabled: bool,
    pub vision_max_pixels: usize,
    pub tokenizer: Qwen4Tokenizer,
    pub job_tx: mpsc::Sender<ChatJob>,
    pub shm: Arc<MappedShm>,
    pub metrics: Arc<ProxyMetrics>,
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
}

enum RawPart {
    Text(String),
    Special(u32),
    ImageUrl { url: String, low_detail: bool },
}

fn append_assistant_tool_calls(tool_calls: &[Value], out: &mut Vec<RawPart>) {
    for tc in tool_calls {
        let Some(func) = tc.get("function") else {
            continue;
        };
        let Some(name) = func.get("name").and_then(|s| s.as_str()) else {
            continue;
        };
        let args_val: Value = match func.get("arguments") {
            Some(Value::String(s)) => {
                serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
            }
            Some(v) => v.clone(),
            None => Value::Object(serde_json::Map::new()),
        };
        let mut body = String::new();
        body.push_str("\n<function=");
        body.push_str(name);
        body.push_str(">\n");
        if let Value::Object(map) = args_val {
            for (k, v) in map {
                body.push_str("<parameter=");
                body.push_str(&k);
                body.push_str(">\n");
                match v {
                    Value::String(s) => body.push_str(&s),
                    other => body.push_str(&other.to_string()),
                }
                body.push_str("\n</parameter>\n");
            }
        }
        body.push_str("</function>\n");
        out.push(RawPart::Special(crate::tokenizer::TOK_TOOL_CALL_START));
        out.push(RawPart::Text(body));
        out.push(RawPart::Special(crate::tokenizer::TOK_TOOL_CALL_END));
        out.push(RawPart::Text("\n".to_string()));
    }
}

fn extract_content_parts(m: &ChatMessage) -> Result<Vec<RawPart>, String> {
    let mut parts = match &m.content {
        Value::String(s) => vec![RawPart::Text(s.clone())],
        Value::Array(arr) => {
            let mut ps = Vec::with_capacity(arr.len());
            for item in arr {
                let kind = item.get("type").and_then(|x| x.as_str()).unwrap_or("");
                if kind == "image_url" || kind == "input_image" || kind == "image" {
                    let img_obj = item.get("image_url");
                    let url_opt = img_obj
                        .and_then(|u| {
                            u.as_str()
                                .or_else(|| u.get("url").and_then(|s| s.as_str()))
                        })
                        .or_else(|| item.get("url").and_then(|s| s.as_str()))
                        .or_else(|| item.get("image").and_then(|s| s.as_str()));
                    let low_detail = img_obj
                        .and_then(|u| u.get("detail"))
                        .or_else(|| item.get("detail"))
                        .and_then(|d| d.as_str())
                        .is_some_and(|d| d.eq_ignore_ascii_case("low"));
                    if let Some(u) = url_opt {
                        ps.push(RawPart::ImageUrl {
                            url: u.to_string(),
                            low_detail,
                        });
                    } else {
                        return Err(format!("image content part (type={kind}) missing url"));
                    }
                } else if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    ps.push(RawPart::Text(t.to_string()));
                }
            }
            ps
        }
        _ => Vec::new(),
    };
    if let Some(ref tcs) = m.tool_calls
        && !tcs.is_empty()
    {
        append_assistant_tool_calls(tcs, &mut parts);
    }
    Ok(parts)
}

/// Build Qwen3-VL/Qwen4 exact 3D mRoPE positions `[pos_t, pos_h, pos_w]` and `rope_delta`.
fn build_mrope_positions(
    prompt_len: usize,
    image_grids: &[(usize, u32, u32)], // (start_idx, llm_h, llm_w)
) -> (Vec<[u32; 3]>, i32) {
    let mut pos_thw = vec![[0u32; 3]; prompt_len];
    let mut cur_pos: u32 = 0;
    let mut i = 0usize;
    let mut img_i = 0usize;
    while i < prompt_len {
        if img_i < image_grids.len() && image_grids[img_i].0 == i {
            let (_, llm_h, llm_w) = image_grids[img_i];
            let n = (llm_h as usize) * (llm_w as usize);
            let mut k = 0usize;
            for r in 0..llm_h {
                for c in 0..llm_w {
                    if i + k < prompt_len {
                        pos_thw[i + k] = [cur_pos, cur_pos + r, cur_pos + c];
                    }
                    k += 1;
                }
            }
            cur_pos += llm_h.max(llm_w);
            i += n;
            img_i += 1;
        } else {
            pos_thw[i] = [cur_pos, cur_pos, cur_pos];
            cur_pos += 1;
            i += 1;
        }
    }
    let rope_delta = (cur_pos as i32) - (prompt_len as i32);
    (pos_thw, rope_delta)
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &Value) {
    let payload = body.to_string();
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(payload.as_bytes());
    let _ = stream.flush();
}

fn write_text_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let hdr = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn format_prometheus_metrics(state: &ServerState) -> String {
    use std::fmt::Write as _;
    let m = state.model_name.replace('\\', "\\\\").replace('"', "\\\"");
    let t = state.shm.read_gpu_telemetry();
    let pm = &state.metrics;
    let mut out = String::with_capacity(2048);
    let _ = writeln!(out, "# HELP chaos_blackwell_up 1 when the chaOS Blackwell proxy is ready.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_up gauge");
    let _ = writeln!(out, "chaos_blackwell_up{{model=\"{m}\"}} 1");
    if t.temp_mc > 0 {
        let _ = writeln!(out, "# HELP chaos_blackwell_gpu_temperature_celsius Live Ring-0 GSP-RM GPU die temperature in Celsius.");
        let _ = writeln!(out, "# TYPE chaos_blackwell_gpu_temperature_celsius gauge");
        let _ = writeln!(out, "chaos_blackwell_gpu_temperature_celsius{{model=\"{m}\"}} {:.3}", (t.temp_mc as f64) / 1000.0);
    }
    if t.power_mw > 0 {
        let _ = writeln!(out, "# HELP chaos_blackwell_gpu_power_watts Live Ring-0 GSP-RM GPU power draw in watts.");
        let _ = writeln!(out, "# TYPE chaos_blackwell_gpu_power_watts gauge");
        let _ = writeln!(out, "chaos_blackwell_gpu_power_watts{{model=\"{m}\"}} {:.3}", (t.power_mw as f64) / 1000.0);
    }
    if t.power_limit_mw > 0 {
        let _ = writeln!(out, "# HELP chaos_blackwell_gpu_power_limit_watts Enforced Ring-0 GSP-RM TGP power limit in watts.");
        let _ = writeln!(out, "# TYPE chaos_blackwell_gpu_power_limit_watts gauge");
        let _ = writeln!(out, "chaos_blackwell_gpu_power_limit_watts{{model=\"{m}\"}} {:.3}", (t.power_limit_mw as f64) / 1000.0);
    }
    let _ = writeln!(out, "# HELP chaos_blackwell_gpu_vram_total_bytes Total GPU VRAM in bytes.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_gpu_vram_total_bytes gauge");
    let _ = writeln!(out, "chaos_blackwell_gpu_vram_total_bytes{{model=\"{m}\"}} {}", state.vram_mib * 1024 * 1024);
    let _ = writeln!(out, "# HELP chaos_blackwell_gpu_vram_used_bytes Allocated GPU VRAM in bytes.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_gpu_vram_used_bytes gauge");
    let _ = writeln!(out, "chaos_blackwell_gpu_vram_used_bytes{{model=\"{m}\"}} {}", (t.vram_used_mib as u64) * 1024 * 1024);
    if t.pstate != u32::MAX {
        let _ = writeln!(out, "# HELP chaos_blackwell_gpu_pstate_mask Current GPU P-state bitmask (1 = P0).");
        let _ = writeln!(out, "# TYPE chaos_blackwell_gpu_pstate_mask gauge");
        let _ = writeln!(out, "chaos_blackwell_gpu_pstate_mask{{model=\"{m}\"}} {}", t.pstate);
    }
    let _ = writeln!(out, "# HELP chaos_blackwell_gpu_telemetry_updates_total Number of Ring-0 telemetry updates written to shared memory.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_gpu_telemetry_updates_total counter");
    let _ = writeln!(out, "chaos_blackwell_gpu_telemetry_updates_total{{model=\"{m}\"}} {}", t.seq);
    let _ = writeln!(out, "# HELP chaos_blackwell_batch_slots Active continuous-batching GPU slots.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_batch_slots gauge");
    let _ = writeln!(out, "chaos_blackwell_batch_slots{{model=\"{m}\"}} {}", state.batch_slots);
    let _ = writeln!(out, "# HELP chaos_blackwell_prefix_slots GDDR7 prefix cache slots.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_prefix_slots gauge");
    let _ = writeln!(out, "chaos_blackwell_prefix_slots{{model=\"{m}\"}} {}", state.prefix_slots);
    let _ = writeln!(out, "# HELP chaos_blackwell_max_seq_len Maximum context length on primary slot.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_max_seq_len gauge");
    let _ = writeln!(out, "chaos_blackwell_max_seq_len{{model=\"{m}\"}} {}", state.max_seq_len);
    let _ = writeln!(out, "# HELP chaos_blackwell_requests_total Total chat completion requests served.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_requests_total counter");
    let _ = writeln!(out, "chaos_blackwell_requests_total{{model=\"{m}\"}} {}", pm.requests_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_requests_errors_total Total chat completion requests that failed.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_requests_errors_total counter");
    let _ = writeln!(out, "chaos_blackwell_requests_errors_total{{model=\"{m}\"}} {}", pm.requests_errors_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_requests_active Currently active chat completion requests.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_requests_active gauge");
    let _ = writeln!(out, "chaos_blackwell_requests_active{{model=\"{m}\"}} {}", pm.requests_active.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_prompt_tokens_total Total prompt tokens processed.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_prompt_tokens_total counter");
    let _ = writeln!(out, "chaos_blackwell_prompt_tokens_total{{model=\"{m}\"}} {}", pm.prompt_tokens_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_completion_tokens_total Total completion tokens generated.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_completion_tokens_total counter");
    let _ = writeln!(out, "chaos_blackwell_completion_tokens_total{{model=\"{m}\"}} {}", pm.completion_tokens_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_prefix_cache_hits_total Total requests with a GDDR7 prefix cache hit.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_prefix_cache_hits_total counter");
    let _ = writeln!(out, "chaos_blackwell_prefix_cache_hits_total{{model=\"{m}\"}} {}", pm.prefix_hits_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_prefix_cache_tokens_total Total prompt tokens served from GDDR7 prefix cache.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_prefix_cache_tokens_total counter");
    let _ = writeln!(out, "chaos_blackwell_prefix_cache_tokens_total{{model=\"{m}\"}} {}", pm.prefix_cached_tokens_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_dflash2_rounds_total Total DFlash2 speculative decoding rounds.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_dflash2_rounds_total counter");
    let _ = writeln!(out, "chaos_blackwell_dflash2_rounds_total{{model=\"{m}\"}} {}", pm.spec_rounds_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_dflash2_accepted_tokens_total Total tokens accepted via DFlash2 speculative decoding.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_dflash2_accepted_tokens_total counter");
    let _ = writeln!(out, "chaos_blackwell_dflash2_accepted_tokens_total{{model=\"{m}\"}} {}", pm.spec_accepted_tokens_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_host_draft_rounds_total Total host-side suffix/numeric speculative draft rounds.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_host_draft_rounds_total counter");
    let _ = writeln!(out, "chaos_blackwell_host_draft_rounds_total{{model=\"{m}\"}} {}", pm.host_draft_rounds_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_host_draft_accepted_total Total tokens accepted via host-side speculative drafting.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_host_draft_accepted_total counter");
    let _ = writeln!(out, "chaos_blackwell_host_draft_accepted_total{{model=\"{m}\"}} {}", pm.host_draft_accepted_total.load(Ordering::Relaxed));
    let _ = writeln!(out, "# HELP chaos_blackwell_last_decode_tokens_per_second Wall-clock decode throughput of the most recent completed request.");
    let _ = writeln!(out, "# TYPE chaos_blackwell_last_decode_tokens_per_second gauge");
    let _ = writeln!(out, "chaos_blackwell_last_decode_tokens_per_second{{model=\"{m}\"}} {:.3}", (pm.last_decode_tps_milli.load(Ordering::Relaxed) as f64) / 1000.0);
    out
}

fn write_sse_chunk(stream: &mut TcpStream, body: &Value) -> std::io::Result<()> {
    let line = format!("data: {}\n\n", body);
    stream.write_all(line.as_bytes())?;
    stream.flush()
}

pub fn run_http_server(listen: &str, state: Arc<ServerState>) -> Result<(), String> {
    let listener =
        TcpListener::bind(listen).map_err(|e| format!("bind {listen} failed: {e}"))?;
    eprintln!(
        "[http] listening on http://{listen}  model={}  (OpenAI /v1/chat/completions + SSE)",
        state.model_name
    );

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            handle_connection(stream, &st);
        });
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, state: &ServerState) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let mut reader = match stream.try_clone() {
        Ok(s) => BufReader::new(s),
        Err(_) => return,
    };

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut expect_continue = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            return;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                match v.trim().parse::<usize>() {
                    Ok(n) => content_length = Some(n),
                    Err(_) => {
                        write_json_response(
                            &mut stream,
                            "400 Bad Request",
                            &json!({"error": {"message": "invalid Content-Length header"}}),
                        );
                        return;
                    }
                }
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if k.eq_ignore_ascii_case("expect")
                && v.trim().eq_ignore_ascii_case("100-continue")
            {
                expect_continue = true;
            }
        }
    }

    if let Some(cl) = content_length
        && cl > MAX_HTTP_BODY_BYTES
    {
        write_json_response(
            &mut stream,
            "413 Payload Too Large",
            &json!({"error": {"message": format!("request body {cl} bytes exceeds 32 MiB limit")}}),
        );
        return;
    }
    if expect_continue && stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err() {
        return;
    }

    let body = if is_chunked {
        let mut buf = Vec::new();
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line).unwrap_or(0) == 0 {
                return;
            }
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("");
            let Ok(chunk_sz) = usize::from_str_radix(sz_hex, 16) else {
                write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": {"message": "invalid chunked encoding"}}),
                );
                return;
            };
            if chunk_sz == 0 {
                let mut crlf = String::new();
                let _ = reader.read_line(&mut crlf);
                break;
            }
            if buf.len().saturating_add(chunk_sz) > MAX_HTTP_BODY_BYTES {
                write_json_response(
                    &mut stream,
                    "413 Payload Too Large",
                    &json!({"error": {"message": "chunked request body exceeds 32 MiB limit"}}),
                );
                return;
            }
            let old_len = buf.len();
            buf.resize(old_len + chunk_sz, 0);
            if reader.read_exact(&mut buf[old_len..]).is_err() {
                return;
            }
            let mut crlf = [0u8; 2];
            if reader.read_exact(&mut crlf).is_err() {
                return;
            }
        }
        buf
    } else {
        let mut buf = vec![0u8; content_length.unwrap_or(0)];
        if !buf.is_empty() && reader.read_exact(&mut buf).is_err() {
            return;
        }
        buf
    };

    match (method, path) {
        ("GET", "/health") => {
            let t = state.shm.read_gpu_telemetry();
            let temp_c = if t.temp_mc > 0 {
                json!((t.temp_mc as f64) / 1000.0)
            } else {
                Value::Null
            };
            let power_w = if t.power_mw > 0 {
                json!((t.power_mw as f64) / 1000.0)
            } else {
                Value::Null
            };
            let power_limit_w = if t.power_limit_mw > 0 {
                json!((t.power_limit_mw as f64) / 1000.0)
            } else {
                Value::Null
            };
            let pstate = if t.pstate != u32::MAX {
                json!(t.pstate)
            } else {
                Value::Null
            };
            write_json_response(
                &mut stream,
                "200 OK",
                &json!({
                    "status": "ok",
                    "model": state.model_name,
                    "backend": "chaOS-Ring0-GB202",
                    "vram_mib": state.vram_mib,
                    "vram_used_mib": t.vram_used_mib,
                    "gpu_temp_c": temp_c,
                    "gpu_power_w": power_w,
                    "gpu_power_limit_w": power_limit_w,
                    "gpu_pstate": pstate,
                    "gpu_telemetry_seq": t.seq,
                    "prefix_slots": state.prefix_slots,
                    "batch_slots": state.batch_slots,
                    "max_seq_len": state.max_seq_len,
                    "vision": state.vision_enabled,
                    "vision_backend": if state.vision_enabled { "chaOS-Ring0-GB202-ViT" } else { "none" },
                }),
            );
        }
        ("GET", "/metrics") => {
            let body = format_prometheus_metrics(state);
            write_text_response(
                &mut stream,
                "200 OK",
                "text/plain; version=0.0.4; charset=utf-8",
                &body,
            );
        }
        ("GET", "/v1/models") => {
            let now = unix_ts();
            let mut models = vec![
                json!({
                    "id": state.model_name,
                    "object": "model",
                    "created": now,
                    "owned_by": "chaOS",
                }),
                json!({
                    "id": format!("{}-nothink", state.model_name),
                    "object": "model",
                    "created": now,
                    "owned_by": "chaOS",
                }),
            ];
            if state.model.has_loop_adapter() && state.default_loop_depth != 1 {
                models.push(json!({
                    "id": format!("{}-fast", state.model_name),
                    "object": "model",
                    "created": now,
                    "owned_by": "chaOS",
                }));
                models.push(json!({
                    "id": format!("{}-loop", state.model_name),
                    "object": "model",
                    "created": now,
                    "owned_by": "chaOS",
                }));
            }
            write_json_response(
                &mut stream,
                "200 OK",
                &json!({
                    "object": "list",
                    "data": models,
                }),
            );
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, state, &body);
        }
        _ => {
            write_json_response(
                &mut stream,
                "404 Not Found",
                &json!({"error": {"message": format!("unknown endpoint {method} {path}")}}),
            );
        }
    }
}

fn handle_chat_completions(stream: &mut TcpStream, state: &ServerState, body: &[u8]) {
    let req: ChatRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            write_json_response(
                stream,
                "400 Bad Request",
                &json!({"error": {"message": format!("invalid JSON: {e}")}}),
            );
            return;
        }
    };

    if req.messages.is_empty() {
        write_json_response(
            stream,
            "400 Bad Request",
            &json!({"error": {"message": "messages must be non-empty"}}),
        );
        return;
    }

    let model_id = req.model.unwrap_or_else(|| state.model_name.clone());
    let mut enable_thinking = !model_id.ends_with("-nothink");
    if let Some(ref eff) = req.reasoning_effort
        && (eff.eq_ignore_ascii_case("off") || eff.eq_ignore_ascii_case("none"))
    {
        enable_thinking = false;
    }
    if let Some(ref kwargs) = req.chat_template_kwargs
        && let Some(b) = kwargs.get("enable_thinking").and_then(|v| v.as_bool())
    {
        enable_thinking = b;
    }

    let tools_json: Vec<String> = req
        .tools
        .as_ref()
        .map(|ts| ts.iter().map(|t| t.to_string()).collect())
        .unwrap_or_default();

    let mut raw_msgs: Vec<(String, Vec<RawPart>)> = Vec::with_capacity(req.messages.len());
    for m in &req.messages {
        match extract_content_parts(m) {
            Ok(parts) => raw_msgs.push((m.role.clone(), parts)),
            Err(e) => {
                write_json_response(
                    stream,
                    "400 Bad Request",
                    &json!({"error": {"message": e}}),
                );
                return;
            }
        }
    }
    let has_images = raw_msgs
        .iter()
        .any(|(_, parts)| parts.iter().any(|p| matches!(p, RawPart::ImageUrl { .. })));

    if has_images && !state.vision_enabled {
        write_json_response(
            stream,
            "400 Bad Request",
            &json!({"error": {"message": "vision encoder is not enabled on this endpoint"}}),
        );
        return;
    }

    let mut prep_imgs = Vec::new();
    let mut chat_msgs: Vec<(String, Vec<ChatPart>)> = Vec::with_capacity(raw_msgs.len());
    for (role, parts) in raw_msgs {
        let mut out_parts = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                RawPart::Text(t) => out_parts.push(ChatPart::Text(t)),
                RawPart::Special(id) => out_parts.push(ChatPart::Special(id)),
                RawPart::ImageUrl { url, low_detail } => {
                    let cap = if low_detail {
                        state.vision_max_pixels.min(262_144)
                    } else {
                        state.vision_max_pixels
                    };
                    match preprocess_image_url(&url, cap) {
                        Ok(prep) => {
                            let n_tok = prep.num_tokens;
                            prep_imgs.push(prep);
                            out_parts.push(ChatPart::ImageTokens(n_tok));
                        }
                        Err(e) => {
                            write_json_response(
                                stream,
                                "400 Bad Request",
                                &json!({"error": {"message": format!("image preprocess failed: {e}")}}),
                            );
                            return;
                        }
                    }
                }
            }
        }
        chat_msgs.push((role, out_parts));
    }
    let (prompt_tokens, starts) =
        state
            .tokenizer
            .encode_chat(&chat_msgs, enable_thinking, &tools_json);
    let vision_payload = if prep_imgs.is_empty() {
        None
    } else {
        let mut images = Vec::with_capacity(prep_imgs.len());
        let mut grids = Vec::with_capacity(prep_imgs.len());
        for (prep, start_idx) in prep_imgs.into_iter().zip(starts.into_iter()) {
            let llm_h = prep.grid_h / 2;
            let llm_w = prep.grid_w / 2;
            grids.push((start_idx, llm_h, llm_w));
            images.push((start_idx, prep));
        }
        let (pos_thw, rope_delta) = build_mrope_positions(prompt_tokens.len(), &grids);
        Some(PendingVision {
            images,
            pos_thw,
            rope_delta,
        })
    };
    let prompt_len = prompt_tokens.len();
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(512)
        .clamp(1, 8192);
    let temperature = req.temperature.unwrap_or(0.0);
    if !temperature.is_finite() || temperature < 0.0 {
        write_json_response(
            stream,
            "400 Bad Request",
            &json!({"error": {"message": "temperature must be finite and >= 0.0"}}),
        );
        return;
    }
    let seed = req.seed.unwrap_or_else(unix_ts);
    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .is_some_and(|o| o.include_usage);
    // Normalize loop_depth to the effective execution mode so prefix cache keys never miss on 0 vs 1/3.
    let loop_tag = model_id.strip_suffix("-nothink").unwrap_or(&model_id);
    let raw_loop_depth = if loop_tag.ends_with("-fast") || loop_tag.ends_with("-t1") {
        1u32
    } else if loop_tag.ends_with("-loop") || loop_tag.ends_with("-t3") {
        3u32
    } else {
        state.default_loop_depth
    };
    let req_loop_depth = if !state.model.has_loop_adapter() || raw_loop_depth == 1 {
        1u32
    } else if raw_loop_depth == 0 {
        state
            .model
            .header()
            .map(|h| h.loop_adapter.num_passes.max(1))
            .unwrap_or(1)
    } else {
        raw_loop_depth
    };
    let req_seq = NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed);
    let req_id = format!("chatcmpl-chaos-{}-{req_seq}", unix_ts());
    let created = unix_ts();
    let eos_id = state
        .model
        .header()
        .map(|h| h.ple_eos_token_id)
        .unwrap_or(TOK_ENDOFTEXT);

    // Identify semantic message boundaries (system+tools end + before last user turn) so shared prefixes cache cleanly.
    let im_starts: Vec<usize> = prompt_tokens
        .iter()
        .enumerate()
        .filter_map(|(idx, &t)| if t == TOK_IM_START { Some(idx) } else { None })
        .collect();
    let mut split_points: Vec<usize> = Vec::new();
    if im_starts.len() >= 2 && im_starts[1] >= 64 {
        split_points.push(im_starts[1]);
    }
    // Last `<|im_start|>` is `assistant`; second-to-last is the latest user message.
    if im_starts.len() >= 3 {
        let before_last_user = im_starts[im_starts.len() - 2];
        if before_last_user >= 64 {
            split_points.push(before_last_user);
        }
    }

    let cancelled = Arc::new(AtomicBool::new(false));
    struct CancelOnDrop(Arc<AtomicBool>);
    impl Drop for CancelOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancelled));

    let (ev_tx, ev_rx) = mpsc::channel::<JobEvent>();
    let job = ChatJob {
        prompt_tokens,
        vision: vision_payload,
        split_points,
        max_tokens,
        temperature,
        seed,
        loop_depth: req_loop_depth,
        eos_id,
        created_at: Instant::now(),
        cancelled: Arc::clone(&cancelled),
        tx: ev_tx,
    };
    let _active_guard = ActiveRequestGuard::enter(&state.metrics.requests_active);
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
    if state.job_tx.send(job).is_err() {
        state.metrics.requests_errors_total.fetch_add(1, Ordering::Relaxed);
        write_json_response(
            stream,
            "503 Service Unavailable",
            &json!({"error": {"message": "GPU scheduler unavailable"}}),
        );
        return;
    }

    let mut ttft_ms = 0.0f64;
    let mut prefill_gpu_ns = 0u64;
    let mut cached_tokens = 0usize;
    let mut cache_restore_ms = 0.0f64;
    let mut sse_headers_sent = false;
    let mut decode_t0 = Instant::now();

    let mut in_think = enable_thinking;
    let mut in_tool_call = false;
    let mut tool_call_buf = String::new();
    let mut streamed_tool_calls = 0usize;
    let mut dec_think = StreamDecoder::new();
    let mut dec_content = StreamDecoder::new();
    let mut full_think = String::new();
    let mut full_content = String::new();
    let mut comp_tokens = 0u32;
    let mut decode_gpu_ns = 0u64;
    let mut spec_rounds = 0u32;
    let mut spec_accepted = 0u32;
    let mut finish_reason = "length";

    loop {
        let ev = match ev_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(ev) => ev,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if peer_disconnected(stream) {
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        match ev {
            JobEvent::Error(e) => {
                if e == "client disconnected" {
                    return;
                }
                state.metrics.requests_errors_total.fetch_add(1, Ordering::Relaxed);
                if !sse_headers_sent {
                    let (status, msg) = if let Some(rest) = e.strip_prefix("400:") {
                        ("400 Bad Request", rest)
                    } else {
                        ("500 Internal Server Error", e.as_str())
                    };
                    write_json_response(
                        stream,
                        status,
                        &json!({"error": {"message": msg}}),
                    );
                } else {
                    eprintln!("[http] mid-stream error: {e}");
                }
                return;
            }
            JobEvent::PrefillDone {
                ttft_ms: t,
                prefill_gpu_ns: p_ns,
                cached_tokens: c_tok,
                cache_restore_ms: r_ms,
            } => {
                ttft_ms = t;
                prefill_gpu_ns = p_ns;
                cached_tokens = c_tok;
                cache_restore_ms = r_ms;
                decode_t0 = Instant::now();
                if is_stream && !sse_headers_sent {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                    if stream.write_all(hdr.as_bytes()).is_err() {
                        return;
                    }
                    sse_headers_sent = true;
                    let role_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant"},
                            "finish_reason": Value::Null,
                        }]
                    });
                    if write_sse_chunk(stream, &role_chunk).is_err() {
                        return;
                    }
                }
            }
            JobEvent::Token {
                tok: cur_tok,
                gpu_ns,
                spec_round_inc,
                spec_acc_inc,
            } => {
                decode_gpu_ns = decode_gpu_ns.saturating_add(gpu_ns);
                spec_rounds += spec_round_inc;
                spec_accepted += spec_acc_inc;
                comp_tokens += 1;

                if cur_tok == TOK_THINK_END {
                    in_think = false;
                } else if cur_tok == TOK_THINK_START {
                    in_think = true;
                } else {
                    let bytes = state.tokenizer.token_bytes(cur_tok);
                    let piece = if in_think {
                        let s = dec_think.push(bytes);
                        full_think.push_str(&s);
                        s
                    } else {
                        let s = dec_content.push(bytes);
                        full_content.push_str(&s);
                        s
                    };
                    if is_stream && !piece.is_empty() {
                        if in_think {
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"reasoning_content": piece},
                                    "finish_reason": Value::Null,
                                }]
                            });
                            if write_sse_chunk(stream, &chunk).is_err() {
                                return;
                            }
                        } else if in_tool_call || piece.contains("<tool_call>") {
                            in_tool_call = true;
                            tool_call_buf.push_str(&piece);
                            if tool_call_buf.contains("</tool_call>") {
                                let (surrounding, parsed) = parse_qwen4_tool_calls(&tool_call_buf);
                                if !surrounding.is_empty() {
                                    let chunk = json!({
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [{
                                            "index": 0,
                                            "delta": {"content": surrounding},
                                            "finish_reason": Value::Null,
                                        }]
                                    });
                                    if write_sse_chunk(stream, &chunk).is_err() {
                                        return;
                                    }
                                }
                                for mut tc in parsed {
                                    tc["id"] = json!(format!("call_chaos_{streamed_tool_calls}"));
                                    tc["index"] = json!(streamed_tool_calls);
                                    streamed_tool_calls += 1;
                                    let chunk = json!({
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_id,
                                        "choices": [{
                                            "index": 0,
                                            "delta": {"tool_calls": [tc]},
                                            "finish_reason": Value::Null,
                                        }]
                                    });
                                    if write_sse_chunk(stream, &chunk).is_err() {
                                        return;
                                    }
                                }
                                tool_call_buf.clear();
                                in_tool_call = false;
                            }
                        } else {
                            let chunk = json!({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": piece},
                                    "finish_reason": Value::Null,
                                }]
                            });
                            if write_sse_chunk(stream, &chunk).is_err() {
                                return;
                            }
                        }
                    }
                }
            }
            JobEvent::Done { finish_reason: fr } => {
                finish_reason = fr;
                break;
            }
        }
    }

    let tail_t = dec_think.flush();
    let tail_c = dec_content.flush();
    full_think.push_str(&tail_t);
    full_content.push_str(&tail_c);
    if is_stream && sse_headers_sent {
        if !tail_t.is_empty() {
            let chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": {"reasoning_content": tail_t},
                    "finish_reason": Value::Null,
                }]
            });
            let _ = write_sse_chunk(stream, &chunk);
        }
        let mut flush_content = String::new();
        if !tool_call_buf.is_empty() {
            flush_content.push_str(&tool_call_buf);
            tool_call_buf.clear();
        }
        if !tail_c.is_empty() {
            flush_content.push_str(&tail_c);
        }
        if !flush_content.is_empty() {
            let chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "delta": {"content": flush_content},
                    "finish_reason": Value::Null,
                }]
            });
            let _ = write_sse_chunk(stream, &chunk);
        }
    }

    let decode_sec = decode_t0.elapsed().as_secs_f64().max(1e-6);
    let decode_tps = (comp_tokens as f64) / decode_sec;
    let total_tokens = prompt_len + (comp_tokens as usize);
    state.metrics.prompt_tokens_total.fetch_add(prompt_len as u64, Ordering::Relaxed);
    state.metrics.completion_tokens_total.fetch_add(comp_tokens as u64, Ordering::Relaxed);
    if cached_tokens > 0 {
        state.metrics.prefix_hits_total.fetch_add(1, Ordering::Relaxed);
        state.metrics.prefix_cached_tokens_total.fetch_add(cached_tokens as u64, Ordering::Relaxed);
    }
    if spec_rounds > 0 {
        state.metrics.spec_rounds_total.fetch_add(spec_rounds as u64, Ordering::Relaxed);
        state.metrics.spec_accepted_tokens_total.fetch_add(spec_accepted as u64, Ordering::Relaxed);
    }
    if comp_tokens > 0 {
        state.metrics.last_decode_tps_milli.store((decode_tps * 1000.0) as u64, Ordering::Relaxed);
    }
    let avg_acc = if spec_rounds > 0 {
        (spec_accepted as f64) / (spec_rounds as f64)
    } else {
        1.0
    };
    eprintln!(
        "[req]  prompt={} tok (cached={} tok, restore={:.2}ms, {:.1}ms TTFT)  gen={} tok ({:.1} tok/s wall, {:.1} tok/s GPU, df2_acc={:.2}/8)  finish={}",
        prompt_len,
        cached_tokens,
        cache_restore_ms,
        ttft_ms,
        comp_tokens,
        decode_tps,
        if decode_gpu_ns > 0 {
            ((comp_tokens.saturating_sub(1)) as f64) / ((decode_gpu_ns as f64) * 1e-9)
        } else {
            0.0
        },
        avg_acc,
        finish_reason
    );

    if is_stream {
        let final_finish = if streamed_tool_calls > 0 && finish_reason == "stop" {
            "tool_calls"
        } else {
            finish_reason
        };
        let fin = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": final_finish,
            }],
            "usage": if include_usage {
                json!({
                    "prompt_tokens": prompt_len,
                    "completion_tokens": comp_tokens,
                    "total_tokens": total_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": cached_tokens,
                    },
                })
            } else {
                Value::Null
            }
        });
        let _ = write_sse_chunk(stream, &fin);
        let _ = stream.write_all(b"data: [DONE]\n\n");
        let _ = stream.flush();
    } else {
        let (clean_content, tool_calls) = parse_qwen4_tool_calls(&full_content);
        let final_finish = if !tool_calls.is_empty() && finish_reason == "stop" {
            "tool_calls"
        } else {
            finish_reason
        };
        let mut msg = json!({
            "role": "assistant",
            "content": if clean_content.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(clean_content) },
        });
        if !tool_calls.is_empty() {
            msg["tool_calls"] = json!(tool_calls);
        }
        if !full_think.is_empty() {
            msg["reasoning_content"] = json!(full_think);
        }
        let resp = json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": final_finish,
            }],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": comp_tokens,
                "total_tokens": total_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": cached_tokens,
                },
            },
            "timings": {
                "ttft_ms": ttft_ms,
                "prefill_gpu_ms": (prefill_gpu_ns as f64) * 1e-6,
                "cache_restore_ms": cache_restore_ms,
                "prefix_hit_tokens": cached_tokens,
                "decode_gpu_ms": (decode_gpu_ns as f64) * 1e-6,
                "decode_tok_per_s": decode_tps,
            }
        });
        write_json_response(stream, "200 OK", &resp);
    }
}

/// Parse Qwen4 `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`
/// blocks into standard OpenAI `tool_calls` objects.
fn parse_qwen4_tool_calls(text: &str) -> (String, Vec<Value>) {
    let mut calls = Vec::new();
    let mut clean = String::new();
    let mut rest = text;
    let mut idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        let Some(end) = after.find("</tool_call>") else {
            clean.push_str(&rest[start..]);
            return (clean.trim().to_string(), calls);
        };
        let block = &after[..end];
        rest = &after[end + "</tool_call>".len()..];

        if let Some(f_start) = block.find("<function=") {
            let f_after = &block[f_start + "<function=".len()..];
            if let Some(gt) = f_after.find('>') {
                let fn_name = f_after[..gt].trim();
                let mut params_area = &f_after[gt + 1..];
                if let Some(f_end) = params_area.find("</function>") {
                    params_area = &params_area[..f_end];
                }
                let mut args_map = serde_json::Map::new();
                let mut p_rest = params_area;
                while let Some(p_start) = p_rest.find("<parameter=") {
                    let p_after = &p_rest[p_start + "<parameter=".len()..];
                    let Some(p_gt) = p_after.find('>') else { break };
                    let p_name = p_after[..p_gt].trim();
                    let v_after = &p_after[p_gt + 1..];
                    let Some(p_end) = v_after.find("</parameter>") else { break };
                    let raw_val = v_after[..p_end].trim();
                    let parsed_val: Value = serde_json::from_str(raw_val)
                        .unwrap_or_else(|_| Value::String(raw_val.to_string()));
                    args_map.insert(p_name.to_string(), parsed_val);
                    p_rest = &v_after[p_end + "</parameter>".len()..];
                }
                calls.push(json!({
                    "id": format!("call_chaos_{idx}"),
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": Value::Object(args_map).to_string(),
                    }
                }));
                idx += 1;
            }
        }
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}
