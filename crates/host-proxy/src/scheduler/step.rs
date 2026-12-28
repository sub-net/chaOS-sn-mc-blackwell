//! GPU execution step dispatch: solo speculative decode, interleaved B0 prefill, and multi-batch decode.

use std::sync::atomic::Ordering;

use inference::ipc::{EngineKind, MAX_BATCH_SLOTS};

use crate::model_store::advance_ple;
use crate::suffix_drafter::DraftSource;

use super::policies::{
    B0_FAST_TAIL_NS, B0_FAST_TAIL_REM_TOK, B0_MAX_FAST_CHAIN, B0_TARGET_NS, b0_cooldown_for_ns,
    b0_tc_chunk_cap, build_q4_tree, nc_host_pld_rpc_len, nc_mb_spec_depth, nc_select_mtp_depth,
    nc_should_use_host_pld, nc_update_after_host_pld, nc_update_after_mtp,
    pick_adaptive_df2_k_curvek, select_b0_prefill_candidate,
};
use super::{FinishOutcome, JobEvent, Scheduler, SlotPhase, emit_prefill_first_token};

impl Scheduler {
    pub(super) fn step_solo_decode(&mut self) {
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

    pub(super) fn pick_b0_prefill_slot(&self) -> Option<(usize, bool)> {
        let mut candidates: Vec<(usize, usize)> = Vec::with_capacity(self.active.len());
        for (idx, aj) in self.active.iter().enumerate() {
            if let SlotPhase::Prefill { next_idx, .. } = aj.phase {
                let rem = aj.job.prompt_tokens.len().saturating_sub(next_idx);
                candidates.push((idx, rem));
            }
        }
        select_b0_prefill_candidate(&candidates, self.b0_fast_preempts)
    }

    pub(super) fn step_b0_prefill(&mut self, pidx: usize) {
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
            let slot_id = self.active.remove(pidx).slot_id;
            self.release_slot(slot_id);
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

    pub(super) fn step_multi_batch(&mut self) {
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

}
