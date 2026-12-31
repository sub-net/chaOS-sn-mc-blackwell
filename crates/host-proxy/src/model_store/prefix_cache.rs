//! GDDR7 prefix cache management, Premix/Landlord eviction, and host DDR5 parking/promotion.

use std::sync::Arc;
use std::time::{Duration, Instant};

use chaos_ipc::{BULK_CHUNK_MAX, BULK_OFFSET, MsgType};
use inference::ipc::{
    EngineKind, MAX_BATCH_SLOTS, STEP_MODE_CACHE_EVICT, STEP_MODE_CACHE_EXPORT_CHUNK,
    STEP_MODE_CACHE_EXPORT_META, STEP_MODE_CACHE_IMPORT_BEGIN, STEP_MODE_CACHE_IMPORT_CHUNK,
    STEP_MODE_CACHE_RESTORE, STEP_MODE_CACHE_SAVE, SamplingParams,
};
#[cfg(test)]
use inference::qwen4::format::DF2_RING_CAP;

#[cfg(test)]
use super::decode::{HiDraftSlot, plan_hidraft_installs};
use super::{PayloadWriter, ReplySlice, ShmClient};

#[derive(Debug, Clone)]
pub(super) struct PrefixEntry {
    tokens: Vec<u32>,
    loop_depth: u32,
    prev2: u32,
    prev1: u32,
    last_used: u64,
    hits: u64,
    last_touch: Instant,
    is_system_prefix: bool,
    is_post_decode: bool,
    pub(super) hidraft_pages: Vec<Arc<[u8]>>,
}


/// Minimum prefix token length worth parking in host DDR5 RAM.
const HOST_PREFIX_MIN_TOKENS: usize = 256;
/// Minimum ancestor length eligible for in-place VRAM overwrite (keeps short <2K repeat prompts intact).
const PREFIX_INPLACE_MIN_TOKENS: usize = 2048;
/// Maximum linear token extension for superseding a single-use session ancestor in VRAM or DDR5.
const PREFIX_SUPERSEDE_MAX_DELTA: usize = 8192;
/// Maximum pre-faulted park buffers kept warm in DDR5 (1 small <=32 MiB + 1 large >=64 MiB).
const PARK_BUF_POOL_MAX: usize = 2;
/// Small pre-faulted spare park buffer size (covers 16-24 MiB short/NemoChonk parks without RSS bloat).
const PARK_SMALL_SPARE_BYTES: usize = 24 * 1024 * 1024;
/// Upper capacity threshold classifying a pooled park buffer as a small spare.
const PARK_SMALL_MAX_CAP: usize = 32 * 1024 * 1024;

/// One serialized GDDR7 prefix-cache checkpoint parked in host DDR5 RAM.
pub(super) struct ParkedPrefixEntry {
    tokens: Vec<u32>,
    loop_depth: u32,
    prev2: u32,
    prev1: u32,
    use_t1: bool,
    last_used: u64,
    hits: u64,
    is_system_prefix: bool,
    is_post_decode: bool,
    data: Vec<u8>,
    hidraft_pages: Vec<Arc<[u8]>>,
}

/// Minimum uncached prefill tail before emitting a `[prefix-miss]` divergence diagnostic.
const PREFIX_MISS_DIAG_MIN_UNCACHED: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefixLcpDiag {
    lcp: usize,
    entry_len: usize,
    in_ddr5: bool,
    is_post_decode: bool,
    tok_in: Option<u32>,
    tok_cache: Option<u32>,
}


impl ShmClient {
    pub(super) fn touch_prefix_slot(&mut self, slot_idx: usize, count_hit: bool) {
        self.prefix_clock = self.prefix_clock.wrapping_add(1);
        if let Some(Some(ent)) = self.prefix_slots.get_mut(slot_idx) {
            ent.last_used = self.prefix_clock;
            if count_hit {
                ent.hits = ent.hits.saturating_add(1);
            }
            ent.last_touch = Instant::now();
        }
    }

    pub(super) fn restore_or_reset_slot0(
        &mut self,
        candidate: Option<(u32, usize, u32, u32, u64)>,
        eos_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(usize, u32, u32, u64, usize), String> {
        if let Some((slot_idx, hit_len, p2, p1, promote_ns)) = candidate {
            let mut rp_req = PayloadWriter::new();
            rp_req
                .u32(slot_idx)
                .u32(STEP_MODE_CACHE_RESTORE)
                .f32(sampling.temperature)
                .u64(seed)
                .u32(loop_depth)
                .sampling_extra(sampling);
            match self.rpc(MsgType::TokenStep, rp_req.as_slice(), Duration::from_secs(30)) {
                Ok(resp) => {
                    let rp = ReplySlice(resp.payload_slice());
                    let restored_pos = rp.u32_or(0, 0) as usize;
                    let dma_ns = rp.u64_or(4, 0);
                    if restored_pos == hit_len {
                        self.touch_prefix_slot(slot_idx as usize, true);
                        self.slot_pos[0] = hit_len;
                        if let Some(Some(ent)) = self.prefix_slots.get(slot_idx as usize) {
                            let pages = ent.hidraft_pages.clone();
                            self.hidraft_slots[0].restore_from(&pages);
                        } else {
                            self.hidraft_slots[0].clear();
                        }
                        return Ok((hit_len, p2, p1, dma_ns.saturating_add(promote_ns), hit_len));
                    }
                    if let Some(slot) = self.prefix_slots.get_mut(slot_idx as usize) {
                        *slot = None;
                    }
                }
                Err(_) => {
                    if let Some(slot) = self.prefix_slots.get_mut(slot_idx as usize) {
                        *slot = None;
                    }
                }
            }
        }
        self.reset_session(sampling, seed, loop_depth)?;
        Ok((0, eos_id, eos_id, 0, 0))
    }


    /// Save the guest's active slot 0 session state into an LRU GDDR7 prefix-cache slot.
    pub fn save_prefix_checkpoint(
        &mut self,
        tokens: &[u32],
        loop_depth: u32,
        prev2: u32,
        prev1: u32,
        is_system_prefix: bool,
    ) -> Result<u64, String> {
        self.save_prefix_checkpoint_from_slot(
            0,
            tokens,
            loop_depth,
            prev2,
            prev1,
            is_system_prefix,
            false,
        )
    }

    /// Save any active slot `active_slot_id` session state into an LRU GDDR7 prefix-cache slot.
    /// When `is_post_decode` is true (saved after completion, potentially containing client-stripped
    /// reasoning tokens), it never supersedes a pre-decode checkpoint in VRAM or DDR5.
    #[allow(clippy::too_many_arguments)]
    pub fn save_prefix_checkpoint_from_slot(
        &mut self,
        active_slot_id: u32,
        tokens: &[u32],
        loop_depth: u32,
        prev2: u32,
        prev1: u32,
        is_system_prefix: bool,
        is_post_decode: bool,
    ) -> Result<u64, String> {
        if self.prefix_slots.is_empty()
            || tokens.len() < 32
            || tokens.len() > self.prefix_max_seq
        {
            return Ok(0);
        }
        // If an identical `(tokens, loop_depth)` is already cached, just refresh recency.
        if let Some(idx) = self.prefix_slots.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|ent| ent.loop_depth == loop_depth && ent.tokens.as_slice() == tokens)
        }) {
            if let Some(Some(ent)) = self.prefix_slots.get_mut(idx) {
                ent.is_system_prefix |= is_system_prefix;
                ent.is_post_decode &= is_post_decode;
            }
            self.touch_prefix_slot(idx, false);
            return Ok(0);
        }
        // If a VRAM slot already holds a single-use non-system linear ancestor from this same long
        // session, update it in-place without spilling the obsolete earlier turn to DDR5.
        let (target_idx, skip_park) = if let Some(anc_idx) =
            find_vram_linear_ancestor(&self.prefix_slots, tokens, loop_depth, is_post_decode)
        {
            (anc_idx, true)
        } else {
                // Pick first empty slot, or evict via three-tier quick demotion + Premix
                // shadowed-ancestor / mirror-aware scoring (arXiv:2609.28870 + 2612.00909 + 2612.17776).
                let idx = pick_prefix_eviction_slot_with_ddr5(
                    &self.prefix_slots,
                    &self.host_prefix_cache,
                    Instant::now(),
                );
                // Never self-evict a reusable ancestor checkpoint (e.g. a shared system-prompt split
                // boundary just saved in this same request) just to extend it by a tiny trailing user
                // turn (< 256 tokens) that follow-up turns cannot reuse.
                if let Some(ent) = &self.prefix_slots[idx]
                    && ent.loop_depth == loop_depth
                    && tokens.starts_with(&ent.tokens)
                    && tokens.len().saturating_sub(ent.tokens.len()) < 256
                {
                    self.touch_prefix_slot(idx, false);
                    return Ok(0);
                }
                (idx, false)
            };
        // Before overwriting an occupied GDDR7 slot, spill its checkpoint to host DDR5 RAM so
        // evicted long-context sessions reload in ~50-100ms instead of multi-second cold prefill.
        if !skip_park && self.prefix_slots[target_idx].is_some() {
            let _ = self.park_vram_prefix_slot(target_idx, false);
        }
        // Invalidate host metadata BEFORE overwriting VRAM slot `target_idx` so a length
        // mismatch or RPC error can never leave stale metadata pointing at overwritten KV.
        self.prefix_slots[target_idx] = None;
        let mut p = PayloadWriter::new();
        p.u32(target_idx as u32)
            .u32(STEP_MODE_CACHE_SAVE)
            .u32(active_slot_id);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        let saved_pos = rp.u32_or(0, 0) as usize;
        let dma_ns = rp.u64_or(4, 0);
        if saved_pos == tokens.len() {
            self.prefix_clock = self.prefix_clock.wrapping_add(1);
            // Retain any clean DDR5 mirror of this exact prefix so future VRAM evictions
            // skip re-exporting it (zero-copy eviction).
            if let Some(mirror) = self
                .host_prefix_cache
                .iter_mut()
                .find(|e| e.loop_depth == loop_depth && e.tokens.as_slice() == tokens)
            {
                mirror.last_used = self.prefix_clock;
                mirror.is_system_prefix |= is_system_prefix;
                mirror.is_post_decode &= is_post_decode;
            }
            let sid = (active_slot_id as usize).min(MAX_BATCH_SLOTS - 1);
            let n_pages = saved_pos / 64;
            let hidraft_pages = if self.hidraft_slots[sid].pages.len() >= n_pages {
                self.hidraft_slots[sid].pages[..n_pages].to_vec()
            } else {
                Vec::new()
            };
            self.prefix_slots[target_idx] = Some(PrefixEntry {
                tokens: tokens.to_vec(),
                loop_depth,
                prev2,
                prev1,
                last_used: self.prefix_clock,
                hits: 0,
                last_touch: Instant::now(),
                is_system_prefix,
                is_post_decode,
                hidraft_pages,
            });
        }
        Ok(dma_ns)
    }


    /// Avoids fixed 2K/4K stride checkpoints so one long prompt doesn't thrash all LRU prefix slots.
    pub fn plan_prefix_checkpoints(
        &self,
        cur_pos: usize,
        n_tok: usize,
        split_points: &[usize],
        min_prompt_len: usize,
    ) -> Vec<usize> {
        if self.prefix_slots.is_empty() || n_tok < min_prompt_len {
            return Vec::new();
        }
        let cp_cap = n_tok.saturating_sub(1).min(self.prefix_max_seq);
        if cp_cap <= cur_pos {
            return Vec::new();
        }
        let mut cps: Vec<usize> = Vec::new();
        for &sp in split_points {
            // Only split at intermediate checkpoints when both halves are substantial,
            // EXCEPT always checkpoint system/agent prefixes (`sp >= 512`) even when
            // the trailing user turn is short so follow-up requests get instant
            // prefix-cache hits instead of full re-prefill.
            if sp >= 64
                && sp >= cur_pos.saturating_add(512)
                && (cp_cap >= sp.saturating_add(256) || (sp >= 512 && cp_cap > sp))
            {
                cps.push(sp);
            }
        }
        if cp_cap >= min_prompt_len && cp_cap > cur_pos {
            cps.push(cp_cap);
        }
        cps.sort_unstable();
        cps.dedup();
        cps
    }


    /// Find the longest cached strict prefix of `tokens` with matching `loop_depth` and length <= `max_len`.
    pub fn find_prefix_match(
        &self,
        tokens: &[u32],
        loop_depth: u32,
        max_len: usize,
    ) -> Option<(u32, usize, u32, u32)> {
        let n_tok = tokens.len();
        let mut best: Option<(u32, usize, u32, u32)> = None;
        for (idx, slot) in self.prefix_slots.iter().enumerate() {
            if let Some(ent) = slot {
                let clen = ent.tokens.len();
                if ent.loop_depth == loop_depth
                    && clen > 0
                    && clen < n_tok
                    && clen <= max_len
                    && tokens.starts_with(&ent.tokens)
                    && best.is_none_or(|b| clen > b.1)
                {
                    best = Some((idx as u32, clen, ent.prev2, ent.prev1));
                }
            }
        }
        best
    }

    fn evict_vram_slot_rpc(&self, slot_idx: usize) -> Result<u32, String> {
        let mut p = PayloadWriter::new();
        p.u32(slot_idx as u32).u32(STEP_MODE_CACHE_EVICT);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        Ok(ReplySlice(resp.payload_slice()).u32_or(0, 0))
    }

    /// Export GDDR7 prefix slot `slot_idx` into the host DDR5 RAM pool. When `evict_vram` is
    /// true, immediately releases the slot's GDDR7 KV blocks via `STEP_MODE_CACHE_EVICT`.
    pub fn park_vram_prefix_slot(&mut self, slot_idx: usize, evict_vram: bool) -> bool {
        if self.host_prefix_max_bytes == 0 {
            return false;
        }
        let Some(ent) = self.prefix_slots.get(slot_idx).and_then(|s| s.as_ref()) else {
            return false;
        };
        if ent.tokens.len() < HOST_PREFIX_MIN_TOKENS {
            return false;
        }
        let tokens = ent.tokens.clone();
        let loop_depth = ent.loop_depth;
        let prev2 = ent.prev2;
        let prev1 = ent.prev1;
        let last_used = ent.last_used;
        let hits = ent.hits;
        let is_system_prefix = ent.is_system_prefix;
        let is_post_decode = ent.is_post_decode;
        let hidraft_pages = ent.hidraft_pages.clone();

        // Avoid duplicate serialization if a clean DDR5 mirror (or strictly fresher linear
        // descendant of a single-use non-system turn) is already parked in DDR5.
        if refresh_ddr5_mirror_or_covered(
            &mut self.host_prefix_cache,
            &tokens,
            loop_depth,
            last_used,
            hits,
            is_system_prefix,
            is_post_decode,
        ) {
            if evict_vram {
                let _ = self.evict_vram_slot_rpc(slot_idx);
                self.prefix_slots[slot_idx] = None;
                return true;
            }
            return false;
        }

        if self.guest_engine == Some(EngineKind::MiniCpmO) {
            if evict_vram {
                let _ = self.evict_vram_slot_rpc(slot_idx);
                self.prefix_slots[slot_idx] = None;
                return true;
            }
            return false;
        }

        let t0 = Instant::now();
        let mut mp = PayloadWriter::new();
        mp.u32(slot_idx as u32).u32(STEP_MODE_CACHE_EXPORT_META);
        let meta_resp = match self.rpc(MsgType::TokenStep, mp.as_slice(), Duration::from_secs(10)) {
            Ok(r) => r,
            Err(_) => {
                // Unikernel already evicted this slot under VRAM pressure.
                self.prefix_slots[slot_idx] = None;
                return false;
            }
        };
        let mrp = ReplySlice(meta_resp.payload_slice());
        if mrp.len() < 16 {
            return false;
        }
        let saved_pos = mrp.u32_at(0) as usize;
        let use_t1 = mrp.u32_at(4) != 0;
        let total_bytes = mrp.u64_at(8) as usize;
        if saved_pos != tokens.len() || total_bytes == 0 || total_bytes > self.host_prefix_max_bytes
        {
            return false;
        }

        const PARK_PING_PONG_CHUNK: usize = 7 * 1024 * 1024;
        let use_ping_pong = self.len >= BULK_OFFSET + 2 * PARK_PING_PONG_CHUNK;
        let chunk_cap = if use_ping_pong {
            PARK_PING_PONG_CHUNK
        } else {
            BULK_CHUNK_MAX
        };
        self.drain_prefetched_park_buf();
        let mut data = take_park_buf(&mut self.park_buf_pool, total_bytes);
        self.park_high_water_bytes = self.park_high_water_bytes.max(total_bytes);
        self.maybe_prefetch_park_buf();
        let mut total_dma_ns = 0u64;
        if use_ping_pong {
            // Overlap host `ivshmem -> DDR5` copy of chunk `k-1` with guest GPU CE DMA of chunk `k`.
            let mut off = 0usize;
            let mut idx = 0usize;
            let first_len = total_bytes.min(chunk_cap);
            let mut cp0 = PayloadWriter::new();
            cp0.u32(slot_idx as u32)
                .u32(STEP_MODE_CACHE_EXPORT_CHUNK)
                .u64(0)
                .u32(first_len as u32)
                .u32(0);
            let mut in_flight = match self.push_req(
                MsgType::TokenStep,
                cp0.as_slice(),
                Duration::from_secs(30),
            ) {
                Ok(seq) => Some((seq, 0usize, first_len)),
                Err(e) => {
                    eprintln!("[park] VRAM->DDR5 export push failed slot={slot_idx}: {e}");
                    recycle_park_buf(&mut self.park_buf_pool, data);
                    return false;
                }
            };
            off += first_len;
            idx += 1;
            while let Some((seq, prev_bulk_off, prev_len)) = in_flight.take() {
                let resp = match self.wait_reply(MsgType::TokenStep, seq, Duration::from_secs(30)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[park] VRAM->DDR5 export chunk failed slot={slot_idx}: {e}");
                        recycle_park_buf(&mut self.park_buf_pool, data);
                        return false;
                    }
                };
                let rp = ReplySlice(resp.payload_slice());
                if rp.u32_or(0, 0) as usize != prev_len {
                    recycle_park_buf(&mut self.park_buf_pool, data);
                    return false;
                }
                total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                if off < total_bytes {
                    let next_len = (total_bytes - off).min(chunk_cap);
                    let next_bulk_off = (idx & 1) * PARK_PING_PONG_CHUNK;
                    let mut cp = PayloadWriter::new();
                    cp.u32(slot_idx as u32)
                        .u32(STEP_MODE_CACHE_EXPORT_CHUNK)
                        .u64(off as u64)
                        .u32(next_len as u32)
                        .u32(next_bulk_off as u32);
                    match self.push_req(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                        Ok(next_seq) => {
                            in_flight = Some((next_seq, next_bulk_off, next_len));
                            off += next_len;
                            idx += 1;
                        }
                        Err(e) => {
                            eprintln!("[park] VRAM->DDR5 export push failed slot={slot_idx}: {e}");
                            recycle_park_buf(&mut self.park_buf_pool, data);
                            return false;
                        }
                    }
                }
                data.extend_from_slice(self.bulk_slice_at(prev_bulk_off, prev_len));
            }
        } else {
            let mut off = 0usize;
            while off < total_bytes {
                let chunk = (total_bytes - off).min(chunk_cap);
                let mut cp = PayloadWriter::new();
                cp.u32(slot_idx as u32)
                    .u32(STEP_MODE_CACHE_EXPORT_CHUNK)
                    .u64(off as u64)
                    .u32(chunk as u32);
                let resp = match self.rpc(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[park] VRAM->DDR5 export chunk failed slot={slot_idx}: {e}");
                        recycle_park_buf(&mut self.park_buf_pool, data);
                        return false;
                    }
                };
                let rp = ReplySlice(resp.payload_slice());
                if rp.u32_or(0, 0) as usize != chunk {
                    recycle_park_buf(&mut self.park_buf_pool, data);
                    return false;
                }
                total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                data.extend_from_slice(self.bulk_slice(chunk));
                off += chunk;
            }
        }

        let entry = ParkedPrefixEntry {
            tokens,
            loop_depth,
            prev2,
            prev1,
            use_t1,
            last_used,
            hits,
            is_system_prefix,
            is_post_decode,
            data,
            hidraft_pages,
        };
        if !insert_host_cache_entry_with_vram(
            &mut self.host_prefix_cache,
            &mut self.host_prefix_bytes,
            self.host_prefix_max_bytes,
            &mut self.park_buf_pool,
            &self.prefix_slots,
            entry,
        ) {
            return false;
        }
        self.host_parks_total = self.host_parks_total.saturating_add(1);
        if evict_vram {
            let _ = self.evict_vram_slot_rpc(slot_idx);
            self.prefix_slots[slot_idx] = None;
        }
        eprintln!(
            "[park] VRAM->DDR5 slot={} tok={} size={:.1}MiB dma={:.1}ms wall={:.1}ms evict={} (ddr5={}/{:.1}MiB)",
            slot_idx,
            saved_pos,
            (total_bytes as f64) / (1024.0 * 1024.0),
            (total_dma_ns as f64) / 1e6,
            t0.elapsed().as_secs_f64() * 1e3,
            evict_vram,
            self.host_prefix_cache.len(),
            (self.host_prefix_bytes as f64) / (1024.0 * 1024.0),
        );
        true
    }

    /// Drain a completed background pre-faulted park buffer into `park_buf_pool` (non-blocking).
    fn drain_prefetched_park_buf(&mut self) {
        if let Some(rx) = &self.park_prefetch_rx {
            match rx.try_recv() {
                Ok(buf) => {
                    self.park_prefetch_rx = None;
                    recycle_park_buf(&mut self.park_buf_pool, buf);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.park_prefetch_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    /// Keep up to 2 spare park buffers (1 small 24 MiB + 1 large >=64 MiB) pre-faulted
    /// asynchronously off the GPU scheduler thread so both short and deep VRAM->DDR5 parks hit
    /// zero 4 KiB page-fault stalls (`wall ≈ dma`) without trapping oversized DDR5 RSS.
    pub(super) fn maybe_prefetch_park_buf(&mut self) {
        self.drain_prefetched_park_buf();
        if self.host_prefix_max_bytes < 256 * 1024 * 1024
            || self.park_buf_pool.len() >= PARK_BUF_POOL_MAX
            || self.park_prefetch_rx.is_some()
        {
            return;
        }
        let has_small = self
            .park_buf_pool
            .iter()
            .any(|b| b.capacity() <= PARK_SMALL_MAX_CAP);
        let has_large = self
            .park_buf_pool
            .iter()
            .any(|b| b.capacity() > PARK_SMALL_MAX_CAP);
        let max_spare = (self.host_prefix_max_bytes / 4).min(512 * 1024 * 1024);
        let want = if !has_small {
            PARK_SMALL_SPARE_BYTES
        } else if !has_large {
            self.park_high_water_bytes.clamp(64 * 1024 * 1024, max_spare)
        } else {
            return;
        };
        if self.host_prefix_bytes.saturating_add(want) > self.host_prefix_max_bytes {
            return;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.park_prefetch_rx = Some(rx);
        let _ = std::thread::Builder::new()
            .name("park-prefault".into())
            .spawn(move || {
                let buf = alloc_prefaulted_park_buf(want);
                let _ = tx.send(buf);
            });
    }

    /// Park one idle GDDR7 prefix slot to host DDR5 RAM when occupied VRAM slots exceed
    /// `park_keep_vram` and the oldest candidate has been idle for at least `park_idle_secs`.
    pub fn maybe_park_one_idle_prefix(&mut self) -> bool {
        if self.host_prefix_max_bytes == 0 || self.prefix_slots.is_empty() {
            return false;
        }
        let occupied = self.prefix_slots.iter().filter(|s| s.is_some()).count();
        if occupied <= self.park_keep_vram {
            return false;
        }
        let now = Instant::now();
        let mut best: Option<(usize, (u8, u64))> = None;
        for (idx, slot) in self.prefix_slots.iter().enumerate() {
            let Some(ent) = slot else {
                continue;
            };
            if ent.tokens.len() < HOST_PREFIX_MIN_TOKENS {
                continue;
            }
            let idle_secs = now.saturating_duration_since(ent.last_touch).as_secs();
            if idle_secs < self.park_idle_secs {
                continue;
            }
            // Keep reused shared system/tool prefixes hot in VRAM (arxiv:2612.00909).
            if is_pinned_system_prefix(ent.is_system_prefix, ent.hits, idle_secs as f64) {
                continue;
            }
            let key = (u8::from(ent.hits > 0), ent.last_used);
            if best.is_none_or(|(_, bk)| key < bk) {
                best = Some((idx, key));
            }
        }
        let Some((slot_idx, _)) = best else {
            return false;
        };
        self.park_vram_prefix_slot(slot_idx, true)
    }

    /// Reload parked host-RAM entry `host_idx` into a GDDR7 prefix slot via CE DMA.
    fn promote_host_prefix_to_vram(
        &mut self,
        host_idx: usize,
    ) -> Option<(u32, usize, u32, u32, u64)> {
        if self.prefix_slots.is_empty() || host_idx >= self.host_prefix_cache.len() {
            return None;
        }
        let t0 = Instant::now();
        let entry = self.host_prefix_cache.swap_remove(host_idx);
        self.host_prefix_bytes = self.host_prefix_bytes.saturating_sub(entry.data.len());

        let target_idx = pick_prefix_eviction_slot_with_ddr5(
            &self.prefix_slots,
            &self.host_prefix_cache,
            Instant::now(),
        );
        if self.prefix_slots[target_idx].is_some() {
            let _ = self.park_vram_prefix_slot(target_idx, false);
        }
        self.prefix_slots[target_idx] = None;

        let tok_len = entry.tokens.len();
        let mut bp = PayloadWriter::new();
        bp.u32(target_idx as u32)
            .u32(STEP_MODE_CACHE_IMPORT_BEGIN)
            .u32(tok_len as u32)
            .u32(u32::from(entry.use_t1));
        let bresp = match self.rpc(MsgType::TokenStep, bp.as_slice(), Duration::from_secs(10)) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[park] DDR5->VRAM import begin failed slot={target_idx}: {e}");
                let _ = self.evict_vram_slot_rpc(target_idx);
                let _ = insert_host_cache_entry_with_vram(
                    &mut self.host_prefix_cache,
                    &mut self.host_prefix_bytes,
                    self.host_prefix_max_bytes,
                    &mut self.park_buf_pool,
                    &self.prefix_slots,
                    entry,
                );
                return None;
            }
        };
        let brp = ReplySlice(bresp.payload_slice());
        if brp.len() < 12 {
            let _ = self.evict_vram_slot_rpc(target_idx);
            let _ = insert_host_cache_entry_with_vram(
                &mut self.host_prefix_cache,
                &mut self.host_prefix_bytes,
                self.host_prefix_max_bytes,
                &mut self.park_buf_pool,
                &self.prefix_slots,
                entry,
            );
            return None;
        }
        let expected_total = brp.u64_at(0) as usize;
        let evicted_mask = brp.u32_at(8);
        for cid in 0..self.prefix_slots.len().min(32) {
            if (evicted_mask & (1u32 << cid)) != 0 {
                self.prefix_slots[cid] = None;
            }
        }
        if expected_total != entry.data.len() {
            let _ = self.evict_vram_slot_rpc(target_idx);
            let _ = insert_host_cache_entry_with_vram(
                &mut self.host_prefix_cache,
                &mut self.host_prefix_bytes,
                self.host_prefix_max_bytes,
                &mut self.park_buf_pool,
                &self.prefix_slots,
                entry,
            );
            return None;
        }

        const IMPORT_PING_PONG_CHUNK: usize = 7 * 1024 * 1024;
        let use_ping_pong = self.len >= BULK_OFFSET + 2 * IMPORT_PING_PONG_CHUNK;
        let chunk_cap = if use_ping_pong {
            IMPORT_PING_PONG_CHUNK
        } else {
            BULK_CHUNK_MAX
        };
        let mut total_dma_ns = 0u64;
        let mut import_ok = true;
        if use_ping_pong {
            // Overlap host `DDR5 -> ivshmem` staging of chunk `k+1` with guest GPU CE DMA of chunk `k`.
            let mut off = 0usize;
            let mut idx = 0usize;
            let mut in_flight: Option<(u64, usize)> = None;
            while off < expected_total {
                let chunk = (expected_total - off).min(chunk_cap);
                let is_final = off + chunk == expected_total;
                let bulk_off = (idx & 1) * IMPORT_PING_PONG_CHUNK;
                self.bulk_mut_at(bulk_off, chunk)
                    .copy_from_slice(&entry.data[off..off + chunk]);
                if let Some((prev_seq, prev_len)) = in_flight.take() {
                    match self.wait_reply(MsgType::TokenStep, prev_seq, Duration::from_secs(30)) {
                        Ok(r) => {
                            let rp = ReplySlice(r.payload_slice());
                            if rp.u32_or(0, 0) as usize != prev_len {
                                import_ok = false;
                                break;
                            }
                            total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                        }
                        Err(e) => {
                            eprintln!("[park] DDR5->VRAM import chunk failed slot={target_idx}: {e}");
                            import_ok = false;
                            break;
                        }
                    }
                }
                let mut cp = PayloadWriter::new();
                cp.u32(target_idx as u32)
                    .u32(STEP_MODE_CACHE_IMPORT_CHUNK)
                    .u64(off as u64)
                    .u32(chunk as u32)
                    .u32(u32::from(is_final))
                    .u32(bulk_off as u32);
                match self.push_req(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                    Ok(seq) => {
                        in_flight = Some((seq, chunk));
                        off += chunk;
                        idx += 1;
                    }
                    Err(e) => {
                        eprintln!("[park] DDR5->VRAM import push failed slot={target_idx}: {e}");
                        import_ok = false;
                        break;
                    }
                }
            }
            if let Some((last_seq, last_len)) = in_flight.take() {
                match self.wait_reply(MsgType::TokenStep, last_seq, Duration::from_secs(30)) {
                    Ok(r) => {
                        let rp = ReplySlice(r.payload_slice());
                        if rp.u32_or(0, 0) as usize != last_len {
                            import_ok = false;
                        } else {
                            total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                        }
                    }
                    Err(e) => {
                        eprintln!("[park] DDR5->VRAM import chunk failed slot={target_idx}: {e}");
                        import_ok = false;
                    }
                }
            }
        } else {
            let mut off = 0usize;
            while off < expected_total {
                let chunk = (expected_total - off).min(chunk_cap);
                let is_final = off + chunk == expected_total;
                self.bulk_mut(chunk).copy_from_slice(&entry.data[off..off + chunk]);
                let mut cp = PayloadWriter::new();
                cp.u32(target_idx as u32)
                    .u32(STEP_MODE_CACHE_IMPORT_CHUNK)
                    .u64(off as u64)
                    .u32(chunk as u32)
                    .u32(u32::from(is_final));
                let resp = match self.rpc(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[park] DDR5->VRAM import chunk failed slot={target_idx}: {e}");
                        import_ok = false;
                        break;
                    }
                };
                let rp = ReplySlice(resp.payload_slice());
                if rp.u32_or(0, 0) as usize != chunk {
                    import_ok = false;
                    break;
                }
                total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                off += chunk;
            }
        }
        if !import_ok {
            let _ = self.evict_vram_slot_rpc(target_idx);
            let _ = insert_host_cache_entry_with_vram(
                &mut self.host_prefix_cache,
                &mut self.host_prefix_bytes,
                self.host_prefix_max_bytes,
                &mut self.park_buf_pool,
                &self.prefix_slots,
                entry,
            );
            return None;
        }

        let p2 = entry.prev2;
        let p1 = entry.prev1;
        let size_bytes = entry.data.len();
        self.prefix_clock = self.prefix_clock.wrapping_add(1);
        self.prefix_slots[target_idx] = Some(PrefixEntry {
            tokens: entry.tokens.clone(),
            loop_depth: entry.loop_depth,
            prev2: p2,
            prev1: p1,
            last_used: self.prefix_clock,
            hits: entry.hits,
            last_touch: Instant::now(),
            is_system_prefix: entry.is_system_prefix,
            is_post_decode: entry.is_post_decode,
            hidraft_pages: entry.hidraft_pages.clone(),
        });
        // Keep a clean read-only mirror in DDR5 so future VRAM evictions of this prefix
        // skip the VRAM->DDR5 export (zero-copy eviction).
        let mut mirror = entry;
        mirror.last_used = self.prefix_clock;
        mirror.hits = mirror.hits.saturating_add(1);
        let _ = insert_host_cache_entry_with_vram(
            &mut self.host_prefix_cache,
            &mut self.host_prefix_bytes,
            self.host_prefix_max_bytes,
            &mut self.park_buf_pool,
            &self.prefix_slots,
            mirror,
        );
        self.host_reloads_total = self.host_reloads_total.saturating_add(1);
        let wall_ns = t0.elapsed().as_nanos() as u64;
        eprintln!(
            "[park] DDR5->VRAM slot={} tok={} size={:.1}MiB dma={:.1}ms wall={:.1}ms (ddr5={}/{:.1}MiB)",
            target_idx,
            tok_len,
            (size_bytes as f64) / (1024.0 * 1024.0),
            (total_dma_ns as f64) / 1e6,
            (wall_ns as f64) / 1e6,
            self.host_prefix_cache.len(),
            (self.host_prefix_bytes as f64) / (1024.0 * 1024.0),
        );
        Some((target_idx as u32, tok_len, p2, p1, wall_ns))
    }

    /// Find the longest strict prefix match across hot GDDR7 slots and parked host DDR5 RAM.
    /// If DDR5 holds a strictly longer prefix match, transparently reloads it into GDDR7 and
    /// returns `(vram_slot_id, hit_len, prev2, prev1, promote_ns)`.
    pub fn find_or_promote_prefix_match(
        &mut self,
        tokens: &[u32],
        loop_depth: u32,
        max_len: usize,
    ) -> Option<(u32, usize, u32, u32, u64)> {
        let vram_best = self.find_prefix_match(tokens, loop_depth, max_len);
        let vram_len = vram_best.map_or(0, |b| b.1);
        if let Some((host_idx, _)) =
            find_best_host_prefix_match(&self.host_prefix_cache, tokens, loop_depth, max_len, vram_len)
            && let Some(promoted) = self.promote_host_prefix_to_vram(host_idx)
        {
            return Some(promoted);
        }
        vram_best.map(|(idx, len, p2, p1)| (idx, len, p2, p1, 0))
    }

    /// Emit a compact `[prefix-miss]` line (token indices and token IDs only, no user text)
    /// whenever a request leaves >= `PREFIX_MISS_DIAG_MIN_UNCACHED` uncached tokens so we can
    /// separate client mid-prompt mutations from cache eviction or tail-checkpoint divergence.
    pub fn log_prefix_miss_diag(&self, tokens: &[u32], loop_depth: u32, matched_len: usize) {
        let uncached = tokens.len().saturating_sub(matched_len);
        if uncached < PREFIX_MISS_DIAG_MIN_UNCACHED {
            return;
        }
        let vram_used = self.prefix_slots.iter().filter(|s| s.is_some()).count();
        let ddr5_mib = (self.host_prefix_bytes as f64) / (1024.0 * 1024.0);
        if let Some(d) =
            find_best_prefix_lcp(&self.prefix_slots, &self.host_prefix_cache, tokens, loop_depth)
        {
            let src = if d.in_ddr5 { "ddr5" } else { "vram" };
            let kind = if d.is_post_decode { "post" } else { "pre" };
            let tin = d.tok_in.map_or(-1i64, i64::from);
            let tca = d.tok_cache.map_or(-1i64, i64::from);
            eprintln!(
                "[prefix-miss] prompt={} matched={} uncached={} best_lcp={}/{} ({},{}) diff_at={} tok_in={} tok_cache={} vram={} ddr5={}/{:.0}MiB",
                tokens.len(),
                matched_len,
                uncached,
                d.lcp,
                d.entry_len,
                src,
                kind,
                d.lcp,
                tin,
                tca,
                vram_used,
                self.host_prefix_cache.len(),
                ddr5_mib,
            );
        } else {
            eprintln!(
                "[prefix-miss] prompt={} matched={} uncached={} best_lcp=none vram={} ddr5={}/{:.0}MiB",
                tokens.len(),
                matched_len,
                uncached,
                vram_used,
                self.host_prefix_cache.len(),
                ddr5_mib,
            );
        }
    }

}

/// Protected prefix slots idle longer than this (30 min) drop back to the probation tier
/// so dead sessions cannot pin GDDR7 slots indefinitely.
const PREFIX_PROTECTED_STALE_SECS: f64 = 1800.0;

/// Reused shared system/tool prefixes stay pinned above single-session tails for up to 4 hours
/// (arxiv:2612.00909: keeping the shared prefix out of eviction costs zero extra memory per
/// session and prevents tool-documentation loss / cold prefill across sessions).
const PREFIX_SYSTEM_PIN_STALE_SECS: f64 = 14_400.0;

#[inline]
fn is_pinned_system_prefix(is_system_prefix: bool, hits: u64, idle_secs: f64) -> bool {
    is_system_prefix && hits >= 1 && idle_secs < PREFIX_SYSTEM_PIN_STALE_SECS
}

/// Select which prefix-cache slot to fill or evict (arxiv:2609.28870 + arxiv:2612.00909).
///
/// 1. Any empty slot (`None`) is returned immediately.
/// 2. Three-tier quick demotion + shared-prefix pinning:
///    - Tier 0 (probation): one-hit (`hits == 0`) or stale slots (`idle >= 30 min`, or `>= 4 h`
///      for shared system prefixes).
///    - Tier 1 (active session): reused single-session prefixes (`hits > 0 && idle < 30 min`).
///    - Tier 2 (pinned shared system prefix): reused system+tools boundary checkpoints
///      (`is_system_prefix && hits >= 1 && idle < 4 h`), never evicted ahead of Tier 0/1.
/// 3. Within a tier, eviction minimizes compute-aware reuse value:
///    `score = (1 + hits) * tokens * (1 + tokens / 16384.0) / idle_secs`,
///    weighting deeper prefixes super-linearly to reflect attention prefill cost.
#[cfg(test)]
fn pick_prefix_eviction_slot(slots: &[Option<PrefixEntry>], now: Instant) -> usize {
    pick_prefix_eviction_slot_with_ddr5(slots, &[], now)
}

/// Premix-aware VRAM prefix eviction (arXiv:2609.28870 + arXiv:2612.00909 + arXiv:2612.17776):
/// - Discounts non-system VRAM ancestors that are shadowed by a live strict descendant in VRAM
///   (value dependency: requests resume from the descendant, not the ancestor).
/// - Prefers evicting slots already mirrored in DDR5 (zero-copy eviction avoids synchronous
///   VRAM->DDR5 export stalls on the TTFT critical path).
fn pick_prefix_eviction_slot_with_ddr5(
    slots: &[Option<PrefixEntry>],
    ddr5_cache: &[ParkedPrefixEntry],
    now: Instant,
) -> usize {
    let mut target_idx = 0usize;
    let mut best_tier = u8::MAX;
    let mut best_score = f64::INFINITY;
    let mut best_lru = u64::MAX;
    for (idx, slot) in slots.iter().enumerate() {
        let Some(ent) = slot else {
            return idx;
        };
        let idle_secs = now.saturating_duration_since(ent.last_touch).as_secs_f64().max(1.0);
        let tier = if is_pinned_system_prefix(ent.is_system_prefix, ent.hits, idle_secs) {
            2u8
        } else if ent.hits > 0 && idle_secs < PREFIX_PROTECTED_STALE_SECS {
            1u8
        } else {
            0u8
        };
        let tok = ent.tokens.len() as f64;
        let mut depth_cost = tok * (1.0 + tok / 16384.0);
        if !ent.is_system_prefix {
            let shadowed_in_vram = slots.iter().enumerate().any(|(other_idx, other_slot)| {
                other_idx != idx
                    && other_slot.as_ref().is_some_and(|other| {
                        other.loop_depth == ent.loop_depth
                            && (!other.is_post_decode || ent.is_post_decode)
                            && other.tokens.len() > ent.tokens.len()
                            && other.tokens.starts_with(&ent.tokens)
                    })
            });
            if shadowed_in_vram {
                depth_cost *= 0.25;
            }
        }
        let has_ddr5_mirror = ddr5_cache
            .iter()
            .any(|d| d.loop_depth == ent.loop_depth && d.tokens == ent.tokens);
        let mirror_factor = if has_ddr5_mirror { 0.5 } else { 1.0 };
        let score = ((1u64.saturating_add(ent.hits)) as f64) * depth_cost * mirror_factor / idle_secs;
        let is_better = tier < best_tier
            || (tier == best_tier
                && (score < best_score || (score == best_score && ent.last_used < best_lru)));
        if is_better {
            best_tier = tier;
            best_score = score;
            best_lru = ent.last_used;
            target_idx = idx;
        }
    }
    target_idx
}

/// Premix (arXiv:2612.17776 Alg. 1): net TTFT saved (ms) by promoting a DDR5 prefix of
/// `host_len` tokens (`data_bytes`) over an existing `vram_len` hit instead of prefilling the delta.
fn host_promotion_net_gain_ms(vram_len: usize, host_len: usize, data_bytes: usize) -> f64 {
    let delta_tok = host_len.saturating_sub(vram_len);
    if delta_tok == 0 {
        return -1.0;
    }
    let prefill_saved_ms = (delta_tok as f64) * (1.0 + (host_len as f64) / 32_768.0) / 8.0;
    let fixed_ms = if data_bytes >= 1024 * 1024 { 6.0 } else { 0.0 };
    let dma_ms = fixed_ms + (data_bytes as f64) / (2.5 * 1024.0 * 1024.0);
    prefill_saved_ms - dma_ms
}

/// Find the best strict prefix match in the host DDR5 pool strictly exceeding `min_len` whose
/// incremental prefill savings exceed the estimated CE DMA reload cost (Premix Alg. 1).
fn find_best_host_prefix_match(
    cache: &[ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
    max_len: usize,
    min_len: usize,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, f64)> = None;
    for (idx, ent) in cache.iter().enumerate() {
        let clen = ent.tokens.len();
        if ent.loop_depth == loop_depth
            && clen > min_len
            && clen < tokens.len()
            && clen <= max_len
            && tokens[..clen] == ent.tokens[..clen]
        {
            let net_gain_ms = host_promotion_net_gain_ms(min_len, clen, ent.data.len());
            if min_len > 0 && net_gain_ms <= 0.0 {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, blen, bgain)) => {
                    net_gain_ms > bgain || ((net_gain_ms - bgain).abs() < 1e-6 && clen > blen)
                }
            };
            if better {
                best = Some((idx, clen, net_gain_ms));
            }
        }
    }
    best.map(|(idx, len, _)| (idx, len))
}

fn find_best_prefix_lcp(
    vram_slots: &[Option<PrefixEntry>],
    ddr5_cache: &[ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
) -> Option<PrefixLcpDiag> {
    let mut best: Option<PrefixLcpDiag> = None;
    let mut consider = |ent_toks: &[u32], in_ddr5: bool, is_post_decode: bool| {
        let lcp = tokens
            .iter()
            .zip(ent_toks.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let cand = PrefixLcpDiag {
            lcp,
            entry_len: ent_toks.len(),
            in_ddr5,
            is_post_decode,
            tok_in: tokens.get(lcp).copied(),
            tok_cache: ent_toks.get(lcp).copied(),
        };
        let better = match best {
            None => true,
            Some(cur) => {
                cand.lcp > cur.lcp
                    || (cand.lcp == cur.lcp && cand.entry_len < cur.entry_len)
            }
        };
        if better {
            best = Some(cand);
        }
    };
    for ent in vram_slots.iter().flatten() {
        if ent.loop_depth == loop_depth {
            consider(&ent.tokens, false, ent.is_post_decode);
        }
    }
    for ent in ddr5_cache {
        if ent.loop_depth == loop_depth {
            consider(&ent.tokens, true, ent.is_post_decode);
        }
    }
    best
}

/// Find the longest single-use non-system linear ancestor in VRAM that belongs to the same long
/// session (`len >= PREFIX_INPLACE_MIN_TOKENS`, `hits <= 1`, delta `<= PREFIX_SUPERSEDE_MAX_DELTA`).
/// Updating this slot in-place avoids spilling obsolete earlier turns to DDR5.
/// Post-decode completions (`is_post_decode == true`) never supersede pre-decode checkpoints so
/// clients that strip thinking tokens still hit the clean `prompt - 1` checkpoint on the next turn.
fn find_vram_linear_ancestor(
    slots: &[Option<PrefixEntry>],
    tokens: &[u32],
    loop_depth: u32,
    is_post_decode: bool,
) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    for (idx, slot) in slots.iter().enumerate() {
        let Some(ent) = slot else {
            continue;
        };
        if is_post_decode && !ent.is_post_decode {
            continue;
        }
        let clen = ent.tokens.len();
        if ent.loop_depth == loop_depth
            && !ent.is_system_prefix
            && clen >= PREFIX_INPLACE_MIN_TOKENS
            && ent.hits <= 1
            && tokens.len() > clen
            && tokens.len() - clen <= PREFIX_SUPERSEDE_MAX_DELTA
            && tokens.starts_with(&ent.tokens)
            && best.is_none_or(|(_, blen)| clen > blen)
        {
            best = Some((idx, clen));
        }
    }
    best.map(|(idx, _)| idx)
}

/// Check whether a VRAM prefix is already backed by a clean DDR5 mirror (refreshing its
/// recency/hits/pin metadata in place) or superseded by a strictly fresher linear descendant
/// of a single-use non-system turn. A post-decode DDR5 entry never covers a pre-decode VRAM entry.
fn refresh_ddr5_mirror_or_covered(
    cache: &mut [ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
    last_used: u64,
    hits: u64,
    is_system_prefix: bool,
    is_post_decode: bool,
) -> bool {
    if let Some(mirror) = cache
        .iter_mut()
        .find(|e| e.loop_depth == loop_depth && e.tokens.as_slice() == tokens)
    {
        mirror.last_used = mirror.last_used.max(last_used);
        mirror.hits = mirror.hits.max(hits);
        mirror.is_system_prefix |= is_system_prefix;
        mirror.is_post_decode &= is_post_decode;
        return true;
    }
    hits == 0
        && !is_system_prefix
        && cache.iter().any(|e| {
            e.loop_depth == loop_depth
                && (is_post_decode || !e.is_post_decode)
                && e.tokens.len() > tokens.len()
                && e.tokens.len() - tokens.len() <= PREFIX_SUPERSEDE_MAX_DELTA
                && e.tokens.starts_with(tokens)
        })
}

/// Returns true only when Linux `/sys/kernel/mm/transparent_hugepage/defrag` is non-blocking
/// (`[never]` or `[defer]`). On default `[madvise]` / `[defer+madvise]` / `[always]` hosts
/// with large model page cache, `MADV_HUGEPAGE` triggers synchronous direct memory compaction
/// inside page faults (+100–200 ms stalls per park buffer).
fn parse_thp_defrag_nonblocking(defrag_line: &str) -> bool {
    defrag_line.contains("[never]") || defrag_line.contains("[defer]")
}

#[cfg(target_os = "linux")]
fn thp_madvise_is_nonblocking() -> bool {
    static SAFE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SAFE.get_or_init(|| {
        std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
            .map(|s| parse_thp_defrag_nonblocking(&s))
            .unwrap_or(false)
    })
}

/// Hint Linux Transparent Huge Pages (`MADV_HUGEPAGE`, 2 MiB faults instead of 4 KiB) on fresh
/// multi-megabyte park buffers only when THP defrag is non-blocking (`defer` or `never`).
#[cfg(target_os = "linux")]
fn hint_hugepage_buf(buf: &mut Vec<u8>) {
    const THP_MIN_BYTES: usize = 2 * 1024 * 1024;
    let cap = buf.capacity();
    if cap < THP_MIN_BYTES || !thp_madvise_is_nonblocking() {
        return;
    }
    let base = buf.as_mut_ptr() as usize;
    let start = (base + 4095) & !4095;
    let end = (base + cap) & !4095;
    if end > start {
        // SAFETY: `start..end` is page-aligned and lies strictly within `buf`'s live allocation.
        // `MADV_HUGEPAGE` is an advisory hint only.
        unsafe {
            let _ = libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn hint_hugepage_buf(_buf: &mut Vec<u8>) {}

/// Allocate a `need`-byte park buffer and pre-fault every 4 KiB page (1 byte per page, safe Rust)
/// so subsequent `extend_from_slice` on the GPU scheduler thread incurs zero page-fault stalls.
fn alloc_prefaulted_park_buf(need: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(need);
    hint_hugepage_buf(&mut buf);
    for page in buf.spare_capacity_mut().chunks_mut(4096) {
        page[0].write(0);
    }
    buf
}

/// Recycle a parked DDR5 buffer into the warm pool (preserving 1 small <=32 MiB and 1 large
/// >32 MiB pre-faulted buffer up to `PARK_BUF_POOL_MAX`) so subsequent parks skip page faults.
fn recycle_park_buf(pool: &mut Vec<Vec<u8>>, mut buf: Vec<u8>) {
    if buf.capacity() < 4 * 1024 * 1024 {
        return;
    }
    buf.clear();
    pool.push(buf);
    while pool.len() > PARK_BUF_POOL_MAX {
        // Keep one small (<=32 MiB) and one large (>32 MiB) buffer when both classes exist;
        // drop duplicates within the same size class by keeping the larger capacity in that class.
        let smalls: Vec<(usize, usize)> = pool
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() <= PARK_SMALL_MAX_CAP)
            .map(|(i, b)| (i, b.capacity()))
            .collect();
        let drop_idx = if smalls.len() > 1 {
            smalls.iter().min_by_key(|(_, c)| *c).map(|(i, _)| *i)
        } else {
            let larges: Vec<(usize, usize)> = pool
                .iter()
                .enumerate()
                .filter(|(_, b)| b.capacity() > PARK_SMALL_MAX_CAP)
                .map(|(i, b)| (i, b.capacity()))
                .collect();
            if larges.len() > 1 {
                larges.iter().min_by_key(|(_, c)| *c).map(|(i, _)| *i)
            } else {
                pool.iter().enumerate().min_by_key(|(_, b)| b.capacity()).map(|(i, _)| i)
            }
        };
        if let Some(i) = drop_idx {
            pool.swap_remove(i);
        } else {
            break;
        }
    }
}

/// Borrow a pre-faulted buffer from `pool`, refusing grossly oversized buffers (`cap > max(2*need, 32 MiB)`)
/// so tiny 16–24 MiB parks never trap 128–256 MiB spare allocations in host DDR5 RSS.
fn take_park_buf(pool: &mut Vec<Vec<u8>>, need: usize) -> Vec<u8> {
    let max_cap = need.saturating_mul(2).max(PARK_SMALL_MAX_CAP);
    let picked = pool
        .iter()
        .enumerate()
        .filter(|(_, b)| b.capacity() >= need && b.capacity() <= max_cap)
        .min_by_key(|(_, b)| b.capacity())
        .or_else(|| {
            pool.iter()
                .enumerate()
                .filter(|(_, b)| b.capacity() < need)
                .max_by_key(|(_, b)| b.capacity())
        })
        .map(|(i, _)| i);
    if let Some(i) = picked {
        let mut buf = pool.swap_remove(i);
        buf.clear();
        if buf.capacity() < need {
            buf.reserve(need - buf.capacity());
            hint_hugepage_buf(&mut buf);
        }
        buf
    } else {
        let mut buf = Vec::with_capacity(need);
        hint_hugepage_buf(&mut buf);
        buf
    }
}

#[cfg(test)]
fn insert_host_cache_entry(
    cache: &mut Vec<ParkedPrefixEntry>,
    used_bytes: &mut usize,
    max_bytes: usize,
    pool: &mut Vec<Vec<u8>>,
    entry: ParkedPrefixEntry,
) -> bool {
    insert_host_cache_entry_with_vram(cache, used_bytes, max_bytes, pool, &[], entry)
}

/// Insert `entry` into the host DDR5 pool, superseding any single-use non-system linear ancestor
/// from the same session and applying Premix tiered Landlord eviction (arXiv:2612.17776 §4.2, §6.3):
/// - Tier 0: clean DDR5 mirrors whose exact prefix is still resident in VRAM (0 recompute loss).
/// - Tier 1: DDR5-only probation (`hits == 0`).
/// - Tier 2: DDR5-only active sessions (`hits > 0`).
/// - Tier 3: DDR5-only pinned shared system prefixes (`is_system_prefix && hits >= 1`).
/// Within each DDR5-only tier, evicts the lowest marginal recompute value per byte (aged by recency).
fn insert_host_cache_entry_with_vram(
    cache: &mut Vec<ParkedPrefixEntry>,
    used_bytes: &mut usize,
    max_bytes: usize,
    pool: &mut Vec<Vec<u8>>,
    vram_slots: &[Option<PrefixEntry>],
    entry: ParkedPrefixEntry,
) -> bool {
    let need = entry.data.len();
    if need == 0 || need > max_bytes {
        recycle_park_buf(pool, entry.data);
        return false;
    }
    let mut i = 0usize;
    while i < cache.len() {
        let e = &cache[i];
        let is_linear_ancestor = e.loop_depth == entry.loop_depth
            && !e.is_system_prefix
            && (!entry.is_post_decode || e.is_post_decode)
            && e.hits <= 1
            && entry.tokens.len() > e.tokens.len()
            && entry.tokens.len() - e.tokens.len() <= PREFIX_SUPERSEDE_MAX_DELTA
            && entry.tokens.starts_with(&e.tokens);
        if is_linear_ancestor {
            let removed = cache.swap_remove(i);
            *used_bytes = used_bytes.saturating_sub(removed.data.len());
            recycle_park_buf(pool, removed.data);
        } else {
            i += 1;
        }
    }
    while used_bytes.saturating_add(need) > max_bytes {
        let max_clock = cache.iter().map(|e| e.last_used).max().unwrap_or(0);
        let mut victim_idx: Option<usize> = None;
        let mut best_tier = u8::MAX;
        let mut best_score = f64::INFINITY;
        let mut best_lru = u64::MAX;

        for (idx, e) in cache.iter().enumerate() {
            let is_vram_mirrored = vram_slots
                .iter()
                .flatten()
                .any(|v| v.loop_depth == e.loop_depth && v.tokens == e.tokens);
            let is_sys = e.is_system_prefix && e.hits >= 1;
            let tier = if is_vram_mirrored {
                0u8
            } else if is_sys {
                3u8
            } else if e.hits > 0 {
                2u8
            } else {
                1u8
            };
            let score = if is_vram_mirrored {
                if is_sys { 1.0 } else { 0.0 }
            } else {
                let mut anc_len = 0usize;
                for (oidx, other) in cache.iter().enumerate() {
                    if oidx != idx
                        && other.loop_depth == e.loop_depth
                        && other.tokens.len() < e.tokens.len()
                        && e.tokens.starts_with(&other.tokens)
                    {
                        anc_len = anc_len.max(other.tokens.len());
                    }
                }
                for v in vram_slots.iter().flatten() {
                    if v.loop_depth == e.loop_depth
                        && v.tokens.len() < e.tokens.len()
                        && e.tokens.starts_with(&v.tokens)
                    {
                        anc_len = anc_len.max(v.tokens.len());
                    }
                }
                let marginal_tok = e.tokens.len().saturating_sub(anc_len).max(1) as f64;
                let depth_cost = marginal_tok * (1.0 + (e.tokens.len() as f64) / 16_384.0);
                let age = max_clock.saturating_sub(e.last_used) as f64;
                ((1u64.saturating_add(e.hits)) as f64) * depth_cost
                    / ((e.data.len().max(1) as f64) * (1.0 + age / 16.0))
            };
            let is_better = tier < best_tier
                || (tier == best_tier
                    && (score < best_score || (score == best_score && e.last_used < best_lru)));
            if is_better {
                best_tier = tier;
                best_score = score;
                best_lru = e.last_used;
                victim_idx = Some(idx);
            }
        }
        let Some(victim) = victim_idx else {
            break;
        };
        let removed = cache.swap_remove(victim);
        *used_bytes = used_bytes.saturating_sub(removed.data.len());
        recycle_park_buf(pool, removed.data);
    }
    *used_bytes = used_bytes.saturating_add(need);
    cache.push(entry);
    true
}

#[cfg(test)]
mod prefix_eviction_tests {
    use super::*;

    fn mk_entry(tokens: usize, hits: u64, last_used: u64, idle_secs: u64, now: Instant) -> Option<PrefixEntry> {
        Some(PrefixEntry {
            tokens: vec![1u32; tokens],
            loop_depth: 2,
            prev2: 0,
            prev1: 0,
            last_used,
            hits,
            last_touch: now - Duration::from_secs(idle_secs),
            is_system_prefix: false,
            is_post_decode: false,
            hidraft_pages: Vec::new(),
        })
    }

    #[test]
    fn pinned_shared_system_prefix_survives_deep_session_in_vram() {
        let now = Instant::now();
        let mut sys = mk_entry(2_007, 1, 5, 60, now);
        sys.as_mut().unwrap().is_system_prefix = true;
        let deep_session = mk_entry(34_490, 2, 20, 10, now);
        let slots = vec![sys, deep_session];
        // Reused shared system prompt (Tier 2) must survive a much longer single-session tail (Tier 1).
        assert_eq!(pick_prefix_eviction_slot(&slots, now), 1);

        // One-off un-reused system prompt (hits=0) stays in Tier 0 probation and evicts first.
        let mut one_off_sys = mk_entry(2_007, 0, 25, 1, now);
        one_off_sys.as_mut().unwrap().is_system_prefix = true;
        let slots2 = vec![one_off_sys, mk_entry(8_000, 1, 10, 30, now)];
        assert_eq!(pick_prefix_eviction_slot(&slots2, now), 0);
    }

    #[test]
    fn quick_demotion_evicts_fresh_one_hit_before_active_agent() {
        let now = Instant::now();
        let slots = vec![
            // Active multi-turn agent paused 30s between tool calls (hits=5, 16k tokens).
            mk_entry(16_000, 5, 10, 30, now),
            // Brand-new single-turn one-hit prompt (hits=0, 8k tokens, idle=1s).
            mk_entry(8_000, 0, 11, 1, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now), 1);
    }

    #[test]
    fn stale_protected_session_yields_to_active_reused_session() {
        let now = Instant::now();
        let slots = vec![
            // Dead session from 45 min ago (stale > 30 min -> demoted to probation).
            mk_entry(32_000, 12, 1, 2700, now),
            // Active session with fewer hits but touched 20s ago.
            mk_entry(8_000, 2, 20, 20, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now), 0);
    }

    #[test]
    fn depth_weighting_protects_expensive_deep_prefix_within_same_tier() {
        let now = Instant::now();
        let slots = vec![
            mk_entry(32_768, 2, 10, 15, now),
            mk_entry(4_096, 2, 11, 15, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now), 1);
    }

    #[test]
    fn replay_mixed_agent_and_one_hit_workload_beats_plain_lru() {
        // Offline trace replay on 16 prefix slots (matching gpu02 chaOS Ring-0):
        // 4 active multi-turn Hermes agent sessions (32k-64k tokens, turning every 25s)
        // interleaved with a steady stream of one-hit single-turn prompts (2k-8k tokens, every 2s).
        #[derive(Clone)]
        struct Req {
            key: u32,
            tokens: usize,
            t_sec: u64,
        }
        let mut trace = Vec::new();
        let mut one_hit_id = 1000u32;
        for step in 0..240u64 {
            let t = step * 2;
            // Every 12s, one of the 4 active long-context agents takes a turn (48s cadence per agent),
            // interleaved with 20 one-hit single-turn calls per cycle (overflowing the 16-slot LRU window).
            if step % 6 == 0 {
                let agent = ((step / 6) % 4) as u32;
                let tok = 32_768 + (agent as usize) * 8_192;
                trace.push(Req { key: agent, tokens: tok, t_sec: t });
            } else {
                // Single-turn one-hit call (never reused).
                let tok = 2_048 + ((step as usize % 4) * 2_048);
                trace.push(Req { key: one_hit_id, tokens: tok, t_sec: t });
                one_hit_id += 1;
            }
        }

        let base = Instant::now() - Duration::from_secs(10_000);
        let run_sim = |use_smart: bool| -> (usize, usize) {
            let mut slots: Vec<Option<PrefixEntry>> = vec![None; 16];
            let mut clock = 0u64;
            let mut agent_hits = 0usize;
            let mut tokens_saved = 0usize;
            for req in &trace {
                let now = base + Duration::from_secs(req.t_sec);
                if let Some(pos) = slots.iter().position(|s| {
                    s.as_ref().is_some_and(|e| e.prev1 == req.key)
                }) {
                    clock += 1;
                    let ent = slots[pos].as_mut().unwrap();
                    ent.hits += 1;
                    ent.last_used = clock;
                    ent.last_touch = now;
                    agent_hits += 1;
                    tokens_saved += req.tokens;
                    continue;
                }
                let victim = if use_smart {
                    pick_prefix_eviction_slot(&slots, now)
                } else {
                    slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.as_ref().map_or(0, |e| e.last_used))
                        .map(|(i, _)| i)
                        .unwrap()
                };
                clock += 1;
                slots[victim] = Some(PrefixEntry {
                    tokens: vec![1u32; req.tokens],
                    loop_depth: 2,
                    prev2: 0,
                    prev1: req.key,
                    last_used: clock,
                    hits: 0,
                    last_touch: now,
                    is_system_prefix: false,
                    is_post_decode: false,
                    hidraft_pages: Vec::new(),
                });
            }
            (agent_hits, tokens_saved)
        };

        let (lru_hits, lru_saved) = run_sim(false);
        let (smart_hits, smart_saved) = run_sim(true);
        eprintln!(
            "REPLAY_RESULT: plain_lru hits={lru_hits} saved_tok={lru_saved} | smart hits={smart_hits} saved_tok={smart_saved}"
        );
        // After warm-up (4 agent cold starts out of 40 agent turns = 36 possible hits),
        // quick-demotion + depth-weighting must preserve active agent prefixes
        // while plain LRU thrashes under the 20-request one-hit burst.
        assert!(smart_hits >= 32, "expected >=32 smart hits, got {smart_hits}");
        assert!(smart_hits > lru_hits, "expected smart ({smart_hits}) > plain LRU ({lru_hits})");
        assert!(smart_saved > lru_saved);
    }

    #[test]
    fn host_ddr5_cache_evicts_probation_lru_and_picks_strictly_longer_match() {
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        let max_bytes = 250usize;

        let mk = |toks: Vec<u32>, hits: u64, last_used: u64, bytes: usize| ParkedPrefixEntry {
            tokens: toks,
            loop_depth: 2,
            prev2: 0,
            prev1: 0,
            use_t1: false,
            last_used,
            hits,
            is_system_prefix: false,
            is_post_decode: false,
            data: vec![0u8; bytes],
            hidraft_pages: Vec::new(),
        };

        // Reused deep prefix (hits=3, 100B) and one-hit probation prefix (hits=0, 100B).
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2, 3, 4], 3, 1, 100)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![9, 9, 9], 0, 10, 100)));
        assert_eq!(used, 200);

        // Oversized entry (> max_bytes) is rejected without evicting existing entries.
        assert!(!insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![7, 7], 0, 20, 300)));
        assert_eq!(cache.len(), 2);

        // Inserting 100B must evict the newer probation entry (hits=0) and keep the reused entry (hits=3).
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2], 0, 30, 100)));
        assert_eq!(used, 200);
        assert_eq!(cache.len(), 2);

        // Longest strict prefix match beats a shorter VRAM match (min_len=2 -> picks len=4).
        let prompt = [1u32, 2, 3, 4, 5];
        let m = find_best_host_prefix_match(&cache, &prompt, 2, prompt.len(), 2);
        assert_eq!(m.map(|(_, len)| len), Some(4));
        // If VRAM already matches len=4, host cache does not trigger a redundant reload.
        assert_eq!(find_best_host_prefix_match(&cache, &prompt, 2, prompt.len(), 4), None);

        // Tier-2 pinned shared system prefix survives DDR5 eviction ahead of Tier-1 active sessions.
        let mut cache2 = Vec::new();
        let mut pool2 = Vec::new();
        let mut used2 = 0usize;
        let mut sys = mk(vec![10, 20], 1, 1, 100);
        sys.is_system_prefix = true;
        assert!(insert_host_cache_entry(&mut cache2, &mut used2, 200, &mut pool2, sys));
        assert!(insert_host_cache_entry(&mut cache2, &mut used2, 200, &mut pool2, mk(vec![30, 40], 5, 50, 100)));
        assert!(insert_host_cache_entry(&mut cache2, &mut used2, 200, &mut pool2, mk(vec![50, 60], 0, 60, 100)));
        assert!(cache2.iter().any(|e| e.is_system_prefix && e.tokens == vec![10, 20]));

        // Clean DDR5 mirror refreshes recency/hits/pin metadata and short-circuits re-export.
        assert!(refresh_ddr5_mirror_or_covered(&mut cache2, &[10, 20], 2, 99, 4, true, false));
        let mirrored = cache2.iter().find(|e| e.tokens == vec![10, 20]).unwrap();
        assert_eq!(mirrored.last_used, 99);
        assert_eq!(mirrored.hits, 4);
        assert!(mirrored.is_system_prefix);
        assert!(!refresh_ddr5_mirror_or_covered(&mut cache2, &[70, 80], 2, 100, 1, false, false));

        // THP MADV_HUGEPAGE only fires when kernel defrag is non-blocking ([never] or [defer]).
        assert!(parse_thp_defrag_nonblocking("always defer defer+madvise madvise [never]\n"));
        assert!(parse_thp_defrag_nonblocking("always [defer] defer+madvise madvise never\n"));
        assert!(!parse_thp_defrag_nonblocking("always defer defer+madvise [madvise] never\n"));
        assert!(!parse_thp_defrag_nonblocking("always defer [defer+madvise] madvise never\n"));
        assert!(!parse_thp_defrag_nonblocking("[always] defer defer+madvise madvise never\n"));

        // Pre-faulted small+large spare park pool keeps both classes and refuses 128 MiB -> 16 MiB bloat.
        let mut p = Vec::new();
        recycle_park_buf(&mut p, alloc_prefaulted_park_buf(128 * 1024 * 1024));
        let small_fresh = take_park_buf(&mut p, 16 * 1024 * 1024);
        assert!(small_fresh.capacity() < 32 * 1024 * 1024);
        assert_eq!(p.len(), 1, "128 MiB spare must stay pooled for large parks");
        recycle_park_buf(&mut p, alloc_prefaulted_park_buf(24 * 1024 * 1024));
        assert_eq!(p.len(), 2, "pool must keep both 24 MiB small and 128 MiB large spares");
        let small_hit = take_park_buf(&mut p, 18 * 1024 * 1024);
        assert!(small_hit.capacity() >= 18 * 1024 * 1024 && small_hit.capacity() <= 32 * 1024 * 1024);
        assert_eq!(p.len(), 1);
        let large_hit = take_park_buf(&mut p, 100 * 1024 * 1024);
        assert!(large_hit.capacity() >= 100 * 1024 * 1024);
        assert!(p.is_empty());
    }

    #[test]
    fn host_ddr5_supersedes_linear_session_ancestors_without_evicting_peers() {
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        let max_bytes = 300usize;
        let mk = |toks: Vec<u32>, hits: u64, last_used: u64, is_sys: bool| ParkedPrefixEntry {
            tokens: toks,
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            use_t1: true,
            last_used,
            hits,
            is_system_prefix: is_sys,
            is_post_decode: false,
            data: vec![0u8; 100],
            hidraft_pages: Vec::new(),
        };

        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2], 1, 1, true)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2, 10, 11], 1, 2, false)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2, 20, 21], 1, 3, false)));
        assert_eq!(cache.len(), 3);

        for turn in 0u32..3 {
            let mut toks = vec![1, 2, 10, 11];
            for step in 0..=turn {
                toks.push(100 + step);
            }
            assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(toks, 0, 10 + turn as u64, false)));
            assert_eq!(cache.len(), 3);
            assert_eq!(used, 300);
        }
        assert!(cache.iter().any(|e| e.is_system_prefix && e.tokens == vec![1, 2]));
        assert!(cache.iter().any(|e| e.tokens == vec![1, 2, 20, 21]));
        assert!(cache.iter().any(|e| e.tokens == vec![1, 2, 10, 11, 100, 101, 102]));

        // VRAM linear ancestor updates single-use non-system session in-place, never system prefix.
        let now = Instant::now();
        let mut sys = mk_entry(4096, 0, 1, 1, now);
        sys.as_mut().unwrap().is_system_prefix = true;
        let sess = mk_entry(4096, 1, 2, 1, now);
        let slots = vec![sys, sess];
        let mut ext = vec![1u32; 4200];
        ext[4096] = 9;
        assert_eq!(find_vram_linear_ancestor(&slots, &ext, 2, false), Some(1));
        assert_eq!(find_vram_linear_ancestor(&slots, &ext, 2, true), None);
    }

    #[test]
    fn hidraft_far_slot_diff_and_ring_bounds() {
        let mut slot = HiDraftSlot::new();
        for _ in 0..800 {
            slot.pages.push(Arc::<[u8]>::from(vec![0u8; 4]));
        }
        let mut sel = [0u32; 26];
        sel[0] = 24;
        sel[1] = 750;
        for j in 0..24 {
            sel[2 + j] = (j as u32) * 10;
        }
        // First install at pos=48748 -> all 24 slots installed, zero ring wrap collision with local window.
        let (far_start, target, installs) = plan_hidraft_installs(&slot, 48748, &sel).unwrap();
        assert_eq!(far_start, ((48748 - 512) & !63) - 24 * 64);
        assert_eq!(installs.len(), 24);
        assert!((48748 + 8) - (far_start as usize) <= DF2_RING_CAP as usize);
        slot.installed_far_start = far_start;
        slot.installed_slots = target;

        // Same local_start (pos advances +5) and identical selection -> 0 installs!
        let (far_start2, _, installs2) = plan_hidraft_installs(&slot, 48753, &sel).unwrap();
        assert_eq!(far_start2, far_start);
        assert!(installs2.is_empty());

        // <=6 changed pages in selection -> 75% hysteresis skips noisy tail reshuffle!
        for k in 0..6 {
            sel[2 + k * 3] = (k as u32) * 30 + 5;
        }
        let (_, _, installs3) = plan_hidraft_installs(&slot, 48753, &sel).unwrap();
        assert!(installs3.is_empty());

        // 7 changed pages in selection -> refreshes immediately (only changed indices uploaded)!
        sel[2 + 20] = 205;
        let (_, _, installs4) = plan_hidraft_installs(&slot, 48753, &sel).unwrap();
        assert_eq!(installs4.len(), 7);
        assert_eq!(installs4[0].0, 5);
        assert_eq!(installs4[6].0, 205);
    }

    #[test]
    fn premix_cost_gated_promotion_and_mirror_first_landlord_eviction() {
        let now = Instant::now();
        let mk_parked = |toks: Vec<u32>, hits: u64, last_used: u64, bytes: usize, is_sys: bool| {
            ParkedPrefixEntry {
                tokens: toks,
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                use_t1: true,
                last_used,
                hits,
                is_system_prefix: is_sys,
                is_post_decode: false,
                data: vec![0u8; bytes],
                hidraft_pages: Vec::new(),
            }
        };

        // 1. Cost-gated promotion (Premix Alg. 1): a 100 MiB DDR5 entry only +64 tokens ahead
        // of VRAM must NOT promote (DMA ~46 ms > prefill ~10 ms), while +2048 tokens DOES promote.
        let base_prompt: Vec<u32> = (0u32..10_500).collect();
        let ddr5_tiny_gain = vec![mk_parked(base_prompt[..8064].to_vec(), 2, 10, 100 * 1024 * 1024, false)];
        assert_eq!(
            find_best_host_prefix_match(&ddr5_tiny_gain, &base_prompt, 1, base_prompt.len(), 8000),
            None,
            "100 MiB reload for +64 tokens loses to incremental prefill"
        );
        let ddr5_big_gain = vec![mk_parked(base_prompt[..10_048].to_vec(), 2, 10, 100 * 1024 * 1024, false)];
        assert_eq!(
            find_best_host_prefix_match(&ddr5_big_gain, &base_prompt, 1, base_prompt.len(), 8000),
            Some((0, 10_048))
        );

        // 2. Mirror-first DDR5 eviction (Premix §6.3): a DDR5 mirror of a hot VRAM system prompt
        // must evict ahead of a DDR5-only unique session so recomputation is never thrown away.
        let sys_toks = vec![10u32; 2000];
        let vram_slots = vec![Some(PrefixEntry {
            tokens: sys_toks.clone(),
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            last_used: 50,
            hits: 10,
            last_touch: now,
            is_system_prefix: true,
            is_post_decode: false,
            hidraft_pages: Vec::new(),
        })];
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        assert!(insert_host_cache_entry_with_vram(
            &mut cache, &mut used, 200, &mut pool, &vram_slots,
            mk_parked(sys_toks.clone(), 10, 50, 100, true),
        ));
        assert!(insert_host_cache_entry_with_vram(
            &mut cache, &mut used, 200, &mut pool, &vram_slots,
            mk_parked(vec![20u32; 4000], 0, 1, 100, false),
        ));
        // Inserting a 3rd 100B entry must drop the VRAM-mirrored sys copy, keeping the DDR5-only session.
        assert!(insert_host_cache_entry_with_vram(
            &mut cache, &mut used, 200, &mut pool, &vram_slots,
            mk_parked(vec![30u32; 4000], 0, 2, 100, false),
        ));
        assert!(cache.iter().any(|e| e.tokens == vec![20u32; 4000]));
        assert!(!cache.iter().any(|e| e.tokens == sys_toks));

        // 3. Shadowed VRAM ancestor discounting + mirror tie-break (Premix §3 & §4.2):
        // an ancestor shadowed by a live VRAM descendant evicts before an unshadowed peer.
        let anc_toks: Vec<u32> = (0u32..8000).collect();
        let desc_toks: Vec<u32> = (0u32..16000).collect();
        let peer_toks: Vec<u32> = (100_000u32..108_000).collect();
        let mk_v = |toks: Vec<u32>, lu: u64| {
            Some(PrefixEntry {
                tokens: toks,
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                last_used: lu,
                hits: 2,
                last_touch: now - Duration::from_secs(10),
                is_system_prefix: false,
                is_post_decode: false,
                hidraft_pages: Vec::new(),
            })
        };
        let slots = vec![mk_v(anc_toks, 20), mk_v(desc_toks, 25), mk_v(peer_toks.clone(), 15)];
        assert_eq!(pick_prefix_eviction_slot_with_ddr5(&slots, &[], now), 0);

        // Among equal peers, the one already mirrored in DDR5 evicts first (zero-copy eviction).
        let peer2_toks: Vec<u32> = (200_000u32..208_000).collect();
        let slots_eq = vec![mk_v(peer_toks.clone(), 15), mk_v(peer2_toks.clone(), 20)];
        let ddr5_m = vec![mk_parked(peer2_toks, 2, 20, 100, false)];
        assert_eq!(pick_prefix_eviction_slot_with_ddr5(&slots_eq, &ddr5_m, now), 1);
    }

    #[test]
    fn landlord_discounts_post_decode_tail_covered_by_pre_decode_ancestor() {
        let now = Instant::now();
        let pre_prompt: Vec<u32> = (0u32..10_000).collect();
        let mut post_tail = pre_prompt.clone();
        post_tail.extend(10_000u32..10_200);
        let indep_session: Vec<u32> = (50_000u32..56_000).collect();
        let incoming: Vec<u32> = (90_000u32..96_000).collect();

        // Pre-decode prompt is live in VRAM; DDR5 holds its 10_200-tok post-decode tail (only
        // 200 marginal tokens above the VRAM ancestor) alongside an independent 6_000-tok session.
        let vram_slots = vec![Some(PrefixEntry {
            tokens: pre_prompt,
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            last_used: 10,
            hits: 1,
            last_touch: now,
            is_system_prefix: false,
            is_post_decode: false,
            hidraft_pages: Vec::new(),
        })];
        let mk_p = |toks: Vec<u32>, is_post: bool, lu: u64| ParkedPrefixEntry {
            tokens: toks,
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            use_t1: true,
            last_used: lu,
            hits: 0,
            is_system_prefix: false,
            is_post_decode: is_post,
            data: vec![0u8; 100],
            hidraft_pages: Vec::new(),
        };
        let mut cache = vec![
            mk_p(post_tail.clone(), true, 12),
            mk_p(indep_session.clone(), false, 11),
        ];
        let mut used = 200usize;
        let mut pool = Vec::new();
        assert!(insert_host_cache_entry_with_vram(
            &mut cache,
            &mut used,
            200,
            &mut pool,
            &vram_slots,
            mk_p(incoming.clone(), false, 13),
        ));
        // The 200-marginal-token post-decode tail must evict ahead of the 6_000-token independent session.
        assert!(cache.iter().any(|e| e.tokens == indep_session));
        assert!(!cache.iter().any(|e| e.tokens == post_tail));
    }

    #[test]
    fn host_prefix_match_allows_exact_max_len_when_prompt_is_longer() {
        let cached_toks: Vec<u32> = (0u32..4096).collect();
        let prompt_toks: Vec<u32> = (0u32..4100).collect();
        let cache = vec![ParkedPrefixEntry {
            tokens: cached_toks,
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            use_t1: true,
            last_used: 1,
            hits: 0,
            is_system_prefix: false,
            is_post_decode: false,
            data: vec![0u8; 64 * 1024],
            hidraft_pages: Vec::new(),
        }];
        assert_eq!(
            find_best_host_prefix_match(&cache, &prompt_toks, 1, 4096, 0),
            Some((0, 4096))
        );
        // Strict prefix invariant: exact prompt length (clen == tokens.len()) is still rejected.
        assert_eq!(
            find_best_host_prefix_match(&cache, &prompt_toks[..4096], 1, 4096, 0),
            None
        );
    }
}
