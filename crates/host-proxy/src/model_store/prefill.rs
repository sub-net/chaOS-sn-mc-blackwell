//! Slot prefill, multimodal prefill, and active-slot reset/restore IPC helpers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use chaos_ipc::{BULK_CHUNK_MAX, MsgType};
use inference::ipc::{
    EngineKind, MAX_BATCH_SLOTS, PREFILL_MAX_BATCH, STEP_MODE_PF_EXEC, STEP_MODE_PF_STAGE,
    STEP_MODE_PREFILL, STEP_MODE_SAMPLE, STEP_MODE_SLOT_CACHE_RESTORE, STEP_MODE_SLOT_PREFILL,
    STEP_MODE_SLOT_RESET, SamplingParams,
};
use inference::qwen4::format::DF2_WINDOW;

use super::mapped_model::collect_ple_triples;
use super::{
    MappedModel, PayloadWriter, PrefillResult, ReplySlice, ShmClient, VisionPayload, advance_ple,
};

impl ShmClient {
    pub fn prefill_multimodal(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        vision: &VisionPayload,
        eos_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
        cancel: &AtomicBool,
    ) -> Result<PrefillResult, String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let use_mrope = !vision.pos_thw.is_empty();
        if use_mrope && vision.pos_thw.len() != tokens.len() {
            return Err(format!(
                "mRoPE pos_thw length {} != prompt length {}",
                vision.pos_thw.len(),
                tokens.len()
            ));
        }
        // Pure-text tokens strictly before the first image span have 1D RoPE (`t=h=w=pos`) and
        // can reuse GDDR7 prefix-cache checkpoints (system prompt + tools + prior text turns).
        let first_img_start = vision
            .spans
            .iter()
            .map(|s| s.start_idx)
            .min()
            .unwrap_or(tokens.len());
        let candidate = (first_img_start >= 64)
            .then(|| self.find_or_promote_prefix_match(&tokens[..first_img_start], loop_depth, first_img_start))
            .flatten();
        let (mut i, mut prev2, mut prev1, restore_ns, cached_tokens) =
            self.restore_or_reset_slot0(candidate, eos_id, sampling, seed, loop_depth)?;

        let pair_bytes = model.pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes;
        let use_t1 = loop_depth == 1 || !model.has_loop_adapter();
        let prefill_end = tokens.len().saturating_sub(1);
        let mut total_gpu_ns = 0u64;

        // Large-batch TC prefill for chunks (`<= min(pf_cap, 4096)`) with full 3D mRoPE (T=1 and Looped T=2/T=3).
        let _ = use_t1;
        let pf_cap = self.pf_cap.min(4096);
        while pf_cap >= 96 && (prefill_end - i) >= 96 {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let chunk = (prefill_end - i).min(pf_cap);
            let mut staged = 0usize;
            while staged < chunk {
                let sub = (chunk - staged).min(batch_max);
                let triples = collect_ple_triples(
                    &tokens[i + staged..i + staged + sub],
                    eos_id,
                    &mut prev2,
                    &mut prev1,
                );
                {
                    let bulk = self.bulk_mut(sub * pair_bytes);
                    model.fill_token_pairs_par_with_vision(
                        &triples,
                        i + staged,
                        &vision.spans,
                        bulk,
                    );
                }
                let mut sp = PayloadWriter::new();
                sp.u32(sub as u32)
                    .u32(STEP_MODE_PF_STAGE)
                    .u32(staged as u32);
                let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
                staged += sub;
            }
            if use_mrope {
                self.set_mrope(0, vision.rope_delta, &vision.pos_thw[i..i + chunk])?;
            }
            let skip_df = u32::from((tokens.len() - (i + chunk)) > DF2_WINDOW as usize);
            let mut ep = PayloadWriter::new();
            ep.u32(chunk as u32).u32(STEP_MODE_PF_EXEC).u32(skip_df);
            let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(120))?;
            total_gpu_ns =
                total_gpu_ns.saturating_add(ReplySlice(resp.payload_slice()).u64_or(0, 0));
            self.slot_pos[0] += chunk;
            i += chunk;
        }

        // Remaining prefill tokens in `<= PREFILL_MAX_BATCH` (32) chunks with exact 3D mRoPE.
        while i < prefill_end {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let n = (prefill_end - i).min(PREFILL_MAX_BATCH);
            let triples = collect_ple_triples(&tokens[i..i + n], eos_id, &mut prev2, &mut prev1);
            if use_mrope {
                self.set_mrope(0, vision.rope_delta, &vision.pos_thw[i..i + n])?;
            }
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par_with_vision(&triples, i, &vision.spans, bulk);
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32).u32(STEP_MODE_PREFILL);
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            self.slot_pos[0] += n;
            i += n;
        }

        if cancel.load(Ordering::Relaxed) {
            return Err("client disconnected".into());
        }
        // Final prompt token (`<think>` / `</think>`): text token with `t == h == w == pos + rope_delta`.
        let last_idx = tokens.len() - 1;
        let last_tok = tokens[last_idx];
        let last_triple = [(prev2, prev1, last_tok)];
        (prev2, prev1) = advance_ple(prev1, last_tok, eos_id);
        if use_mrope {
            self.set_mrope(0, vision.rope_delta, &[])?;
        }
        {
            let bulk = self.bulk_mut(pair_bytes);
            model.fill_token_pairs_par_with_vision(&last_triple, last_idx, &vision.spans, bulk);
        }
        let mut p = PayloadWriter::new();
        p.u32(1).u32(STEP_MODE_SAMPLE);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
        let rp = ReplySlice(resp.payload_slice());
        let mut first_tok = 0u32;
        if rp.len() >= 12 {
            first_tok = rp.u32_at(0);
            total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
        }
        self.slot_pos[0] += 1;

        Ok(PrefillResult {
            first_tok,
            prefill_gpu_ns: total_gpu_ns,
            restore_ns,
            cached_tokens,
            prev2,
            prev1,
        })
    }


    #[allow(clippy::too_many_arguments)]
    fn step_prefill_range(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
        mut prev2: u32,
        mut prev1: u32,
        want_sample_last: bool,
        use_t1: bool,
        want_hidraft: bool,
        cancel: &AtomicBool,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes; // full 8 MiB bulk buffer
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;
        let mut i = 0usize;

        // Stage C: High-throughput Tensor Core chunked prefill (B <= pf_cap) for non-sampled prefix chunks >= 96 tok
        // (supports both T=1 and Looped T=2/T=3 via dedicated pf_large_body / pf_large_body_t1 slices!).
        let _ = use_t1;
        let fused_sample_pf = want_sample_last && model.engine_kind() == EngineKind::Glimmer;
        let prefill_end = if want_sample_last && !fused_sample_pf {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let eff_pf_cap = if want_hidraft {
            self.pf_cap.min(DF2_WINDOW as usize)
        } else {
            self.pf_cap
        };
        while eff_pf_cap >= 96 && (prefill_end - i) >= 96 {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let chunk = (prefill_end - i).min(eff_pf_cap);
            let t_st = Instant::now();
            let mut staged = 0usize;
            while staged < chunk {
                let sub = (chunk - staged).min(batch_max);
                let triples = collect_ple_triples(
                    &tokens[i + staged..i + staged + sub],
                    eos_id,
                    &mut prev2,
                    &mut prev1,
                );
                {
                    let bulk = self.bulk_mut(sub * pair_bytes);
                    model.fill_token_pairs_par(&triples, bulk);
                }
                let mut sp = PayloadWriter::new();
                sp.u32(sub as u32)
                    .u32(STEP_MODE_PF_STAGE)
                    .u32(staged as u32);
                let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
                staged += sub;
            }
            let stage_ms = t_st.elapsed().as_secs_f64() * 1000.0;
            let t_ex = Instant::now();
            // Skip DFlash2 ring commit on intermediate chunks > DF2_WINDOW tokens before prompt end unless HiDraft is archiving.
            let rem_in_range = tokens.len() - (i + chunk);
            let skip_df = u32::from(!want_hidraft && rem_in_range > DF2_WINDOW as usize);
            let do_sample = fused_sample_pf && (i + chunk == tokens.len());
            let flags = skip_df | (u32::from(do_sample) << 1);
            let mut ep = PayloadWriter::new();
            ep.u32(chunk as u32).u32(STEP_MODE_PF_EXEC).u32(flags);
            let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            let gpu_ns = if do_sample && rp.len() >= 12 {
                sampled = rp.u32_at(0);
                rp.u64_at(4)
            } else {
                rp.u64_or(0, 0)
            };
            total_gpu_ns = total_gpu_ns.saturating_add(gpu_ns);
            self.slot_pos[0] += chunk;
            if want_hidraft {
                self.hidraft_archive_completed(model, 0);
            }
            eprintln!(
                "[pf]   B={} stage={:.1}ms gpu={:.1}ms wall_exec={:.1}ms ({:.0} tok/s)",
                chunk,
                stage_ms,
                (gpu_ns as f64) / 1e6,
                t_ex.elapsed().as_secs_f64() * 1000.0,
                if gpu_ns > 0 { (chunk as f64) * 1e9 / (gpu_ns as f64) } else { 0.0 },
            );
            i += chunk;
        }

        while i < tokens.len() {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let n = (tokens.len() - i).min(batch_max);
            let is_last = want_sample_last && (i + n == tokens.len());
            let triples = collect_ple_triples(&tokens[i..i + n], eos_id, &mut prev2, &mut prev1);
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32)
                .u32(if is_last { STEP_MODE_SAMPLE } else { STEP_MODE_PREFILL });
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                sampled = rp.u32_at(0);
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            self.slot_pos[0] += n;
            if want_hidraft {
                self.hidraft_archive_completed(model, 0);
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }

    /// Plan sorted semantic checkpoint boundaries strictly inside `(cur_pos .. n_tok)` within `prefix_max_seq`.

    /// Prefill `tokens` with GDDR7 prefix-cache lookup, restore, and semantic boundary checkpointing.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_cached(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
        split_points: &[usize],
        cancel: &AtomicBool,
    ) -> Result<PrefillResult, String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let n_tok = tokens.len();

        // 1. Find longest strict prefix match (`cached_len < n_tok`) across GDDR7 and host DDR5 RAM.
        let best = self.find_or_promote_prefix_match(tokens, loop_depth, n_tok);
        let (mut cur_pos, mut prev2, mut prev1, restore_ns, cached_tokens) =
            self.restore_or_reset_slot0(best, eos_id, sampling, seed, loop_depth)?;
        self.log_prefix_miss_diag(tokens, loop_depth, cached_tokens);

        // 2. Build sorted semantic checkpoint boundaries strictly inside `(cur_pos .. n_tok)` within `prefix_max_seq`.
        // On Glimmer, short prompts (< 1024 tok) run in a single fused `g_prefill_sample` call without
        // stalling TTFT on a pre-decode checkpoint + synchronous DDR5 park (post-decode still checkpoints!).
        let min_cp = if model.engine_kind() == EngineKind::Glimmer { 1024 } else { 32 };
        let cps = self.plan_prefix_checkpoints(cur_pos, n_tok, split_points, min_cp);

        // 3. Prefill up to each semantic checkpoint and save snapshot in GDDR7.
        let use_t1 = loop_depth == 1 || !model.has_loop_adapter();
        let want_hidraft = self.hidraft_enabled && model.has_dflash2() && n_tok >= DF2_WINDOW as usize;
        let mut total_gpu_ns = 0u64;
        for cp in cps {
            if cp > cur_pos {
                let (_, dt, p2, p1) = self.step_prefill_range(
                    model,
                    &tokens[cur_pos..cp],
                    eos_id,
                    prev2,
                    prev1,
                    false,
                    use_t1,
                    want_hidraft,
                    cancel,
                )?;
                total_gpu_ns = total_gpu_ns.saturating_add(dt);
                prev2 = p2;
                prev1 = p1;
                cur_pos = cp;
                let is_sys = split_points.first().copied() == Some(cp);
                let _ = self.save_prefix_checkpoint(&tokens[..cp], loop_depth, prev2, prev1, is_sys);
            }
        }

        // 4. Prefill remaining tail (at least the final token) and sample `first_tok`.
        let (first_tok, dt, p2, p1) = self.step_prefill_range(
            model,
            &tokens[cur_pos..n_tok],
            eos_id,
            prev2,
            prev1,
            true,
            use_t1,
            want_hidraft,
            cancel,
        )?;
        total_gpu_ns = total_gpu_ns.saturating_add(dt);

        Ok(PrefillResult {
            first_tok,
            prefill_gpu_ns: total_gpu_ns,
            restore_ns,
            cached_tokens,
            prev2: p2,
            prev1: p1,
        })
    }

    /// Prefill a slice of prompt tokens in batched chunks (up to 512 tokens per IPC call)
    /// and return `(first_sampled_token, total_gpu_ns)`.
    pub fn prefill(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
    ) -> Result<(u32, u64, u32, u32), String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let pair_bytes = model.pair_bytes();
        let batch_max = (4 * 1024 * 1024) / pair_bytes; // <= 4 MiB (< 8 MiB bulk buffer)
        let mut prev2 = eos_id;
        let mut prev1 = eos_id;
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;

        let mut i = 0usize;
        while i < tokens.len() {
            let n = (tokens.len() - i).min(batch_max);
            let is_last = i + n == tokens.len();
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                for k in 0..n {
                    let cur = tokens[i + k];
                    model.fill_token_pair(
                        prev2,
                        prev1,
                        cur,
                        &mut bulk[k * pair_bytes..(k + 1) * pair_bytes],
                    );
                    (prev2, prev1) = advance_ple(prev1, cur, eos_id);
                }
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32)
                .u32(if is_last { STEP_MODE_SAMPLE } else { STEP_MODE_PREFILL });
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                sampled = rp.u32_at(0);
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }


    pub fn reset_active_slot(
        &mut self,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(), String> {
        let mut p = PayloadWriter::new();
        p.u32(slot_id)
            .u32(STEP_MODE_SLOT_RESET)
            .f32(sampling.temperature)
            .u64(seed)
            .u32(loop_depth)
            .sampling_extra(sampling);
        let _ = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] = 0;
        self.hidraft_slots[sid].clear();
        Ok(())
    }

    pub fn restore_prefix_to_slot(
        &mut self,
        active_slot_id: u32,
        cache_slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(usize, u64), String> {
        let mut p = PayloadWriter::new();
        p.u32(active_slot_id)
            .u32(STEP_MODE_SLOT_CACHE_RESTORE)
            .u32(cache_slot_id)
            .f32(sampling.temperature)
            .u64(seed)
            .u32(loop_depth)
            .sampling_extra(sampling);
        let resp = match self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(30)) {
            Ok(r) => r,
            Err(e) => {
                if let Some(slot) = self.prefix_slots.get_mut(cache_slot_id as usize) {
                    *slot = None;
                }
                return Err(e);
            }
        };
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated SlotCacheRestore reply".into());
        }
        let restored_pos = rp.u32_at(0) as usize;
        let dma_ns = rp.u64_at(4);
        self.touch_prefix_slot(cache_slot_id as usize, true);
        let sid = (active_slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] = restored_pos;
        if let Some(Some(ent)) = self.prefix_slots.get(cache_slot_id as usize) {
            let pages = ent.hidraft_pages.clone();
            self.hidraft_slots[sid].restore_from(&pages);
        } else {
            self.hidraft_slots[sid].clear();
        }
        Ok((restored_pos, dma_ns))
    }


    #[allow(clippy::too_many_arguments)]
    pub fn step_slot_pf_large(
        &mut self,
        model: &MappedModel,
        slot_id: u32,
        tokens: &[u32],
        eos_id: u32,
        mut prev2: u32,
        mut prev1: u32,
        skip_df: bool,
    ) -> Result<(u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes;
        let chunk = tokens.len();
        let mut staged = 0usize;
        while staged < chunk {
            let sub = (chunk - staged).min(batch_max);
            let triples = collect_ple_triples(
                &tokens[staged..staged + sub],
                eos_id,
                &mut prev2,
                &mut prev1,
            );
            {
                let bulk = self.bulk_mut(sub * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut sp = PayloadWriter::new();
            sp.u32(sub as u32)
                .u32(STEP_MODE_PF_STAGE)
                .u32(staged as u32);
            let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
            staged += sub;
        }
        let mut ep = PayloadWriter::new();
        ep.u32(chunk as u32)
            .u32(STEP_MODE_PF_EXEC)
            .u32(u32::from(skip_df))
            .u32(slot_id);
        let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(120))?;
        let gpu_ns = ReplySlice(resp.payload_slice()).u64_or(0, 0);
        let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] += chunk;
        if !skip_df && self.hidraft_enabled && model.has_dflash2() {
            self.hidraft_archive_completed(model, sid);
        }
        Ok((gpu_ns, prev2, prev1))
    }

    /// Batched prefill directly on active slot `slot_id` (updates GDN, PLE, QSA KV, and DF2 rings).
    #[allow(clippy::too_many_arguments)]
    pub fn step_slot_prefill(
        &mut self,
        model: &MappedModel,
        slot_id: u32,
        tokens: &[u32],
        eos_id: u32,
        mut prev2: u32,
        mut prev1: u32,
        want_sample_last: bool,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        let batch_max = (4 * 1024 * 1024) / pair_bytes;
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;
        let mut i = 0usize;
        while i < tokens.len() {
            let n = (tokens.len() - i).min(batch_max);
            let is_last = want_sample_last && (i + n == tokens.len());
            let triples = collect_ple_triples(&tokens[i..i + n], eos_id, &mut prev2, &mut prev1);
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32)
                .u32(STEP_MODE_SLOT_PREFILL)
                .u32(slot_id)
                .u32(u32::from(is_last));
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                sampled = rp.u32_at(0);
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
            self.slot_pos[sid] += n;
            if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[sid] >= DF2_WINDOW as usize {
                self.hidraft_archive_completed(model, sid);
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }
}
