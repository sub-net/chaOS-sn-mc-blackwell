//! Runtime session, slot, prefix-cache, and step execution methods for [`Qwen4Engine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::ipc::{MAX_BATCH_SLOTS, PREFILL_MAX_BATCH, SamplingParams};
use inference::qwen4::format::{DF2_NUM_LAYERS, DF2_RING_CAP};
use inference::qwen4::kernels::{
    GdnSnapDesc, HiDraftXferDesc, HiDraftXferEntry, MbBatchDesc, df, param_bytes, scratch,
};
use inference::qwen4::kv_pool::{KV_BLOCK_BYTES, KV_BLOCK_TOKENS, KV_INVALID_BLOCK, KvPoolError};

use super::{ActiveSlot, PrefixSlot, Qwen4Engine};

impl Qwen4Engine {
    /// Inspect bit-31 non-finite logit sentinel piggybacked on every GPU token output.
    #[inline]
    pub(super) fn sanitize_gpu_tok(&mut self, raw: u32, tag: &str) -> u32 {
        if (raw & 0x8000_0000) != 0 {
            self.gpu_fault_count = self.gpu_fault_count.saturating_add(1);
            if self.gpu_fault_count <= 16 || (self.gpu_fault_count & 0xFF) == 0 {
                kprintln!(
                    "[fault] GPU non-finite logit sentinel ({}) pos={} raw=0x{:08x} total={}",
                    tag,
                    self.pos,
                    raw,
                    self.gpu_fault_count
                );
            }
            raw & 0x7FFF_FFFF
        } else {
            raw
        }
    }

    #[inline]
    pub(super) fn active_decode_body(&self) -> GraphSlice {
        if self.active_use_t1 && self.has_dual_t1 {
            self.decode_body_t1
        } else {
            self.decode_body
        }
    }

    #[inline]
    pub(super) fn active_prefill_batch(&self) -> GraphSlice {
        if self.active_use_t1 && self.has_dual_t1 {
            self.prefill_batch_t1
        } else {
            self.prefill_batch
        }
    }

    #[inline]
    pub(super) fn active_verify_commit(&self) -> GraphSlice {
        if self.active_use_t1 && self.has_dual_t1 {
            self.verify_commit_t1
        } else {
            self.verify_commit
        }
    }

    #[inline]
    fn active_mb_decode(&self, use_t1: bool) -> GraphSlice {
        if use_t1 && self.has_dual_t1 {
            self.mb_decode_t1
        } else {
            self.mb_decode
        }
    }

    #[inline]
    pub(super) fn active_kv_streams(&self, use_t1: bool) -> usize {
        let n_qsa = if use_t1 && self.has_dual_t1 {
            self.n_qsa_t1
        } else {
            self.n_qsa_total
        };
        (n_qsa as usize) * (self.kv_heads as usize)
    }

    /// DMA-upload `active_tables[aid][0..streams][first_blk..=last_blk]` into GPU `block_table_va`.
    fn sync_active_block_table_range(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        aid: usize,
        streams: usize,
        first_blk: usize,
        last_blk: usize,
    ) -> Result<(), ExecError> {
        if streams == 0 || first_blk > last_blk {
            return Ok(());
        }
        let bt_va = self.active_slots[aid].block_table_va;
        let max_blocks = self.kv_max_blocks as u64;
        let kv_pool = &self.kv_pool;
        let rt = &mut self.rt;
        let mut s = 0usize;
        while s < streams {
            let chunk_end = (s + 64).min(streams);
            let mut ops: [(u64, &[u8]); 64] = [(0, &[]); 64];
            let mut n_ops = 0usize;
            for stream in s..chunk_end {
                let dst = bt_va + ((stream as u64) * max_blocks + (first_blk as u64)) * 4;
                let src = kv_pool.active_stream_slice_bytes(aid, stream, first_blk, last_blk);
                ops[n_ops] = (dst, src);
                n_ops += 1;
            }
            rt.upload_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
            s = chunk_end;
        }
        Ok(())
    }

    /// Ensure `[pos .. pos + tokens_needed)` on active slot `aid` has exclusively owned
    /// (`refcount == 1`) physical KV blocks, performing COW copies and LRU prefix eviction
    /// automatically if the pool is tight.
    pub(super) fn ensure_slot_kv_writable(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        aid: usize,
        pos: u32,
        tokens_needed: u32,
        use_t1: bool,
    ) -> Result<(), ExecError> {
        if tokens_needed == 0 {
            return Ok(());
        }
        let streams = self.active_kv_streams(use_t1);
        let kv_pool_va = self.kv_pool_va;
        let mut cow_ops = [(0u64, 0u64, 0u64); 128];
        let mut n_cows: usize;
        let mut cow_err: Option<ExecError>;

        let plan = loop {
            n_cows = 0;
            cow_err = None;
            let rt = &mut self.rt;
            let res = self.kv_pool.ensure_writable(aid, pos, tokens_needed, streams, |old_blk, new_blk| {
                if cow_err.is_some() {
                    return;
                }
                if n_cows == cow_ops.len() {
                    if let Err(e) = rt.copy_vram_dma_batch(bar0, bar1, &cow_ops[..n_cows]) {
                        cow_err = Some(e);
                        return;
                    }
                    n_cows = 0;
                }
                let dst = kv_pool_va + (new_blk as u64) * KV_BLOCK_BYTES;
                let src = kv_pool_va + (old_blk as u64) * KV_BLOCK_BYTES;
                cow_ops[n_cows] = (dst, src, KV_BLOCK_BYTES);
                n_cows += 1;
            });
            match res {
                Ok(p) => break p,
                Err(KvPoolError::OutOfBlocks) => {
                    if let Some((evicted_cid, _)) = self.kv_pool.evict_lru_prefix() {
                        if evicted_cid < self.prefix_slots.len() {
                            self.prefix_slots[evicted_cid].valid = false;
                            self.prefix_slots[evicted_cid].saved_pos = 0;
                        }
                        continue;
                    }
                    return Err(ExecError::DmaOutOfMemory);
                }
                Err(_) => return Err(ExecError::MissingStaticInfo),
            }
        };
        if let Some(e) = cow_err {
            return Err(e);
        }
        if n_cows > 0 {
            self.rt.copy_vram_dma_batch(bar0, bar1, &cow_ops[..n_cows])?;
        }
        if plan.modified {
            self.sync_active_block_table_range(
                bar0,
                bar1,
                aid,
                plan.streams,
                plan.first_blk,
                plan.last_blk,
            )?;
        }
        Ok(())
    }

    /// Validate a unique set of active slots against `use_t1` and KV headroom, then populate `desc`.
    fn validate_and_fill_mb_lanes(
        &self,
        desc: &mut MbBatchDesc,
        lane_slots: &[u32],
        use_t1: bool,
        tokens_needed: u32,
        accept_len: u32,
    ) -> Result<(), ExecError> {
        let eff_use_t1 = use_t1 && self.has_dual_t1;
        let mut seen_slots = 0u16;
        for (lane, &sid_u32) in lane_slots.iter().enumerate() {
            let sid = sid_u32 as usize;
            if sid >= self.num_active_slots
                || !self.active_slots[sid].allocated
                || (seen_slots & (1u16 << sid)) != 0
            {
                return Err(ExecError::MissingStaticInfo);
            }
            seen_slots |= 1u16 << sid;
            let sl = self.active_slots[sid];
            if sl.use_t1 != eff_use_t1 {
                return Err(ExecError::MissingStaticInfo);
            }
            if sl.pos.saturating_add(tokens_needed) > sl.max_seq {
                return Err(ExecError::DmaOutOfMemory);
            }
            sl.fill_mb_lane(desc, lane, accept_len, self.kv_pool_va);
        }
        Ok(())
    }

    pub(super) fn zero_pen_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
    ) -> Result<(), ExecError> {
        if self.pen_counts_va == 0
            || self.pen_update_slice.pb_bytes == 0
            || !self.active_slots[sid].sampling.has_penalty()
        {
            return Ok(());
        }
        let mut hdr = [0u8; 8];
        hdr[0..4].copy_from_slice(&0u32.to_le_bytes());
        hdr[4..8].copy_from_slice(&(sid as u32).to_le_bytes());
        self.rt
            .upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_PEN_UPD_MODE, &hdr)?;
        let _ = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.pen_update_slice], 500_000_000)?;
        Ok(())
    }

    pub(super) fn inc_pen_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
        toks: &[u32],
    ) -> Result<(), ExecError> {
        if self.pen_counts_va == 0
            || self.pen_update_slice.pb_bytes == 0
            || toks.is_empty()
            || !self.active_slots[sid].sampling.has_penalty()
        {
            return Ok(());
        }
        for chunk in toks.chunks(16) {
            let mut pkt = [0u8; 80];
            pkt[0..4].copy_from_slice(&1u32.to_le_bytes());
            pkt[4..8].copy_from_slice(&(sid as u32).to_le_bytes());
            pkt[8..12].copy_from_slice(&(chunk.len() as u32).to_le_bytes());
            for (i, &tk) in chunk.iter().enumerate() {
                pkt[16 + i * 4..20 + i * 4].copy_from_slice(&tk.to_le_bytes());
            }
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_PEN_UPD_MODE,
                &pkt[..16 + chunk.len() * 4],
            )?;
            let _ = self
                .rt
                .submit_slices_and_wait(bar0, bar1, &[self.pen_update_slice], 500_000_000)?;
        }
        Ok(())
    }

    /// Handle `MsgType::SessionReset`: zero GDN + PLE recurrent states, select per-request T=1/T=3, and set sampling params.
    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        self.reset_active_slot(bar0, bar1, 0, sampling, seed, req_loop_depth)
    }

    /// Return `(num_prefix_slots, max_seq_len, kv_token_bytes, prefix_max_seq, num_active_slots, pf_cap, aux_slot_max_seq)`.
    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        if !self.graph_ready {
            return (0, 0, 0, 0, 0, 0, 0);
        }
        (
            self.num_prefix_slots as u32,
            self.max_seq_len,
            self.kv_token_bytes,
            self.prefix_max_seq,
            self.num_active_slots as u32,
            self.pf.cap,
            self.aux_slot_max_seq,
        )
    }

    /// Configure 3D mRoPE positions (`[count, 3] u32`, up to 4096 tokens) for the next
    /// prefill batch on slot 0 and update `rope_delta` for subsequent 1D decode steps.
    pub fn set_mrope(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        rope_delta: i32,
        pos_thw_bytes: &[u8],
    ) -> Result<(), ExecError> {
        let sid = slot_id as usize;
        if !self.graph_ready
            || sid >= self.num_active_slots
            || !self.active_slots[sid].allocated
            || pos_thw_bytes.len() > 4096 * 12
            || (sid != 0 && !pos_thw_bytes.is_empty())
        {
            return Err(ExecError::MissingStaticInfo);
        }
        if !pos_thw_bytes.is_empty() {
            self.rt
                .upload_vram_dma(bar0, bar1, self.scratch_va + scratch::MROPE_POS, pos_thw_bytes)?;
            self.mrope_active = true;
        } else if sid == 0 {
            self.mrope_active = false;
        }
        self.active_slots[sid].rope_delta = rope_delta;
        if sid == 0 {
            self.rope_delta = rope_delta;
        }
        Ok(())
    }

    /// Reset any active concurrent sequence slot `0..num_active_slots`.
    pub fn reset_active_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        let sid = slot_id as usize;
        if !self.graph_ready || sid >= self.num_active_slots || !self.active_slots[sid].allocated {
            return Err(ExecError::MissingStaticInfo);
        }
        let inv_temp = if sampling.temperature > 1e-5 {
            1.0 / sampling.temperature
        } else {
            0.0
        };
        let eff_seed = seed.max(1);
        let use_t1 = self.has_dual_t1 && req_loop_depth == 1;
        let gdn_s_va = self.active_slots[sid].gdn_s_va;
        let gdn_conv_va = self.active_slots[sid].gdn_conv_va;
        let ple_conv_va = self.active_slots[sid].ple_conv_va;
        let df_k_va = self.active_slots[sid].df_k_ring_va;
        let df_v_va = self.active_slots[sid].df_v_ring_va;
        self.rt.memset_vram_dma(bar0, bar1, gdn_s_va, self.gdn_s_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, gdn_conv_va, self.gdn_conv_bytes, 0)?;
        self.rt.memset_vram_dma(bar0, bar1, ple_conv_va, self.ple_conv_bytes, 0)?;
        if self.df_enabled {
            let df_ring_len = (DF2_NUM_LAYERS as u64) * self.df_ring_layer_stride;
            self.rt.memset_vram_dma(bar0, bar1, df_k_va, df_ring_len, 0)?;
            self.rt.memset_vram_dma(bar0, bar1, df_v_va, df_ring_len, 0)?;
        }
        self.kv_pool.release_active_slot(sid);
        let sl = &mut self.active_slots[sid];
        sl.pos = 0;
        sl.rope_delta = 0;
        sl.inv_temp = inv_temp;
        sl.rng_seed = eff_seed;
        sl.sampling = sampling;
        sl.use_t1 = use_t1;
        if sid == 0 {
            self.pos = 0;
            self.rope_delta = 0;
            self.mrope_active = false;
            self.inv_temp = inv_temp;
            self.rng_seed = eff_seed;
            self.sampling = sampling;
            self.active_use_t1 = use_t1;
        }
        self.zero_pen_slot(bar0, bar1, sid)?;
        Ok(())
    }

    /// Restore a GDDR7 prefix-cache slot directly into active batch slot `active_slot_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_prefix_to_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        active_slot_id: u32,
        cache_slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        let aid = active_slot_id as usize;
        let cid = cache_slot_id as usize;
        if !self.graph_ready
            || aid >= self.num_active_slots
            || !self.active_slots[aid].allocated
            || cid >= self.num_prefix_slots
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let cslot = self.prefix_slots[cid];
        let aslot = self.active_slots[aid];
        let want_t1 = self.has_dual_t1 && req_loop_depth == 1;
        if !cslot.valid || cslot.use_t1 != want_t1 || cslot.saved_pos > aslot.max_seq {
            return Err(ExecError::MissingStaticInfo);
        }
        let t0 = chaos::time::now_ns();
        let (n_blks, streams) = self
            .kv_pool
            .restore_prefix(aid, cid)
            .map_err(|_| ExecError::MissingStaticInfo)?;
        if n_blks > 0 {
            if let Err(err) = self.sync_active_block_table_range(bar0, bar1, aid, streams, 0, n_blks - 1) {
                self.kv_pool.release_active_slot(aid);
                return Err(err);
            }
        }
        if let Err(err) = self.copy_slot_vram_state(bar0, bar1, aslot, cslot, want_t1, false) {
            self.kv_pool.release_active_slot(aid);
            return Err(err);
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        let inv_temp = if sampling.temperature > 1e-5 {
            1.0 / sampling.temperature
        } else {
            0.0
        };
        let eff_seed = seed.max(1);
        let sl = &mut self.active_slots[aid];
        sl.pos = cslot.saved_pos;
        sl.rope_delta = 0;
        sl.inv_temp = inv_temp;
        sl.rng_seed = eff_seed;
        sl.sampling = sampling;
        sl.use_t1 = want_t1;
        if aid == 0 {
            self.pos = cslot.saved_pos;
            self.rope_delta = 0;
            self.mrope_active = false;
            self.inv_temp = inv_temp;
            self.rng_seed = eff_seed;
            self.sampling = sampling;
            self.active_use_t1 = want_t1;
        }
        self.zero_pen_slot(bar0, bar1, aid)?;
        Ok((cslot.saved_pos, dt_ns))
    }

    /// Execute one batched forward + sample step across `1..=8` independent active slots simultaneously.
    pub fn step_multi_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        lane_slots: &[u32],
        use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let pair_sz = hdr.pair_bytes();
        let b = lane_slots.len();
        if !self.graph_ready || b == 0 || b > MAX_BATCH_SLOTS || pairs_bytes.len() < b * pair_sz {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut desc = MbBatchDesc {
            batch_size: b as u32,
            tokens_per_lane: 1,
            verify_mode: 0,
            ..Default::default()
        };
        self.validate_and_fill_mb_lanes(&mut desc, lane_slots, use_t1, 1, 1)?;
        for &sid_u32 in lane_slots {
            let sid = sid_u32 as usize;
            let sl_pos = self.active_slots[sid].pos;
            self.ensure_slot_kv_writable(bar0, bar1, sid, sl_pos, 1, use_t1)?;
        }

        let pkt = Self::make_scalar_pkt(0, 0.0, 1, b as u32, 0, 0, b as u32, 0);
        let mut samp_cfgs = [0u8; MAX_BATCH_SLOTS * 32];
        for (bi, &sid_u32) in lane_slots.iter().enumerate() {
            let sid = sid_u32 as usize;
            let c = self.active_slots[sid].encode_samp_cfg(
                self.pen_counts_va,
                self.pen_slot_stride,
                sid,
            );
            samp_cfgs[bi * 32..bi * 32 + 32].copy_from_slice(&c);
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::B_PAIRS_BF16, &pairs_bytes[..b * pair_sz]),
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::MB_DESC, param_bytes(&desc)),
                (self.scratch_va + scratch::SCALAR_SLOT_SAMP_CFG, &samp_cfgs[..b * 32]),
            ],
        )?;

        let body = self.active_mb_decode(use_t1);
        let dt_ns = if self.df_enabled {
            self.rt.submit_slices_and_wait(bar0, bar1, &[body, self.mb_head, self.mb_df_commit], 2_000_000_000)?
        } else {
            self.rt.submit_slices_and_wait(bar0, bar1, &[body, self.mb_head], 2_000_000_000)?
        };

        let mut raw = [0u8; MAX_BATCH_SLOTS * 4];
        self.rt.download_vram_dma(bar0, bar1, self.df_va + df::OUT_ARGMAX, &mut raw)?;
        let mut out_toks = [0u32; MAX_BATCH_SLOTS];
        for bi in 0..b {
            let raw_tok = u32::from_le_bytes(raw[bi * 4..bi * 4 + 4].try_into().unwrap());
            out_toks[bi] = self.sanitize_gpu_tok(raw_tok, "mb_decode");
            let sid = lane_slots[bi] as usize;
            self.active_slots[sid].pos += 1;
            if sid == 0 {
                self.pos = self.active_slots[0].pos;
            }
            self.inc_pen_tokens(bar0, bar1, sid, &[out_toks[bi]])?;
        }
        Ok((out_toks, dt_ns))
    }

    /// Batched prefill directly on any active slot `slot_id` (`<= 32` tokens/chunk, updates DF2 rings too).
    pub fn step_slot_prefill(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let sid = slot_id as usize;
        if !self.graph_ready
            || sid >= self.num_active_slots
            || !self.active_slots[sid].allocated
            || token_count == 0
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pair_sz = hdr.pair_bytes();
        let total = token_count as usize;
        if pairs_bytes.len() < total * pair_sz {
            return Err(ExecError::DmaOutOfMemory);
        }
        if self.active_slots[sid].pos.saturating_add(token_count) > self.active_slots[sid].max_seq {
            return Err(ExecError::DmaOutOfMemory);
        }
        let sl_pos = self.active_slots[sid].pos;
        let sl_use_t1 = self.active_slots[sid].use_t1;
        self.ensure_slot_kv_writable(bar0, bar1, sid, sl_pos, token_count, sl_use_t1)?;
        let body = self.active_mb_decode(sl_use_t1);

        let mut total_gpu_ns = 0u64;
        let mut out_tok = 0u32;
        let mut idx = 0usize;
        while idx < total {
            let batch = (total - idx).min(PREFILL_MAX_BATCH);
            let is_last = idx + batch == total;
            let sl = self.active_slots[sid];
            let mut desc = MbBatchDesc {
                batch_size: 1,
                tokens_per_lane: batch as u32,
                verify_mode: 0,
                ..Default::default()
            };
            sl.fill_mb_lane(&mut desc, 0, batch as u32, self.kv_pool_va);

            let chunk = &pairs_bytes[idx * pair_sz..(idx + batch) * pair_sz];
            let pkt = Self::make_scalar_pkt(0, 0.0, 1, batch as u32, 0, 0, batch as u32, 0);
            let samp_cfg = sl.encode_samp_cfg(self.pen_counts_va, self.pen_slot_stride, sid);
            self.rt.upload_vram_dma_batch(
                bar0,
                bar1,
                &[
                    (self.scratch_va + scratch::B_PAIRS_BF16, chunk),
                    (self.scratch_va + scratch::SCALARS, &pkt),
                    (self.scratch_va + scratch::MB_DESC, param_bytes(&desc)),
                    (self.scratch_va + scratch::SCALAR_SLOT_SAMP_CFG, &samp_cfg),
                ],
            )?;

            let dt = match (is_last && want_sample, self.df_enabled) {
                (true, true) => self.rt.submit_slices_and_wait(bar0, bar1, &[body, self.mb_head, self.mb_df_commit], 2_000_000_000)?,
                (true, false) => self.rt.submit_slices_and_wait(bar0, bar1, &[body, self.mb_head], 2_000_000_000)?,
                (false, true) => self.rt.submit_slices_and_wait(bar0, bar1, &[body, self.mb_df_commit], 2_000_000_000)?,
                (false, false) => self.rt.submit_slices_and_wait(bar0, bar1, &[body], 2_000_000_000)?,
            };
            total_gpu_ns = total_gpu_ns.saturating_add(dt);
            if is_last && want_sample {
                let mut raw = [0u8; 4];
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    self.df_va + df::OUT_ARGMAX + ((batch - 1) as u64) * 4,
                    &mut raw,
                )?;
                let raw_tok = u32::from_le_bytes(raw);
                out_tok = self.sanitize_gpu_tok(raw_tok, "slot_prefill");
                self.inc_pen_tokens(bar0, bar1, sid, &[out_tok])?;
            }
            self.active_slots[sid].pos += batch as u32;
            if sid == 0 {
                self.pos = self.active_slots[0].pos;
            }
            idx += batch;
        }
        Ok((out_tok, total_gpu_ns))
    }

    /// Multi-slot batched DFlash2 draft across `1..=4` active slots (`k_blk = 4` or `8`, `L * k_blk <= 16`).
    pub fn step_mb_df_draft(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        anchor_ids: &[u32],
        anchors_bf16: &[u8],
        k_blk: u32,
    ) -> Result<([[u32; 7]; MAX_BATCH_SLOTS], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let emb_bytes = hdr.embed_bytes();
        let l_cnt = lane_slots.len();
        let draft_k: u32 = if k_blk <= 4 { 4 } else { 8 };
        if !self.graph_ready
            || !self.df_enabled
            || l_cnt == 0
            || l_cnt > MAX_BATCH_SLOTS
            || !(2..=8).contains(&k_blk)
            || (l_cnt as u32) * draft_k > PREFILL_MAX_BATCH as u32
            || anchor_ids.len() < l_cnt
            || anchors_bf16.len() < l_cnt * emb_bytes
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut desc = MbBatchDesc {
            batch_size: l_cnt as u32,
            tokens_per_lane: draft_k,
            verify_mode: 0,
            ..Default::default()
        };
        for (li, &sid_u32) in lane_slots.iter().enumerate() {
            let sid = sid_u32 as usize;
            if sid >= self.num_active_slots || !self.active_slots[sid].allocated {
                return Err(ExecError::MissingStaticInfo);
            }
            let sl = self.active_slots[sid];
            desc.pos[li] = sl.pos;
            desc.kv_max_blocks[li] = sl.max_blocks;
            desc.anchor_id[li] = anchor_ids[li];
            desc.df_k_ring_base[li] = sl.df_k_ring_va;
            desc.df_v_ring_base[li] = sl.df_v_ring_va;
        }
        let total_b = (l_cnt as u32) * draft_k;
        for &aid in &anchor_ids[..l_cnt] {
            self.queue_df_ctx_token(aid);
        }
        let pkt = Self::make_scalar_pkt(0, 0.0, 1, total_b, 0, 0, total_b, 0);
        let mut ops: [(u64, &[u8]); 35] = [(0, &[]); 35];
        let mut n_ops = 0usize;
        for i in 0..self.df_ctx_pending_len {
            ops[n_ops] = (self.df_ctx_pending[i].0, &self.df_ctx_pending[i].1);
            n_ops += 1;
        }
        ops[n_ops] = (self.df_va + df::ANCHOR_BF16, &anchors_bf16[..l_cnt * emb_bytes]);
        n_ops += 1;
        ops[n_ops] = (self.scratch_va + scratch::SCALARS, &pkt);
        n_ops += 1;
        ops[n_ops] = (self.scratch_va + scratch::MB_DESC, param_bytes(&desc));
        n_ops += 1;
        self.rt.upload_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        self.df_ctx_pending_len = 0;

        let draft_s = if draft_k == 4 { self.mb_df_draft_b4 } else { self.mb_df_draft_b8 };
        let dt_ns = self.rt.submit_slices_and_wait(bar0, bar1, &[draft_s], 1_000_000_000)?;

        let mut raw = [0u8; MAX_BATCH_SLOTS * 8 * 4];
        self.rt.download_vram_dma(bar0, bar1, self.df_va + df::DRAFT_IDS, &mut raw)?;
        let mut out = [[0u32; 7]; MAX_BATCH_SLOTS];
        for li in 0..l_cnt {
            for d in 0..(k_blk as usize - 1) {
                let off = (li * 8 + d) * 4;
                out[li][d] = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            }
        }
        Ok((out, dt_ns))
    }

    /// Multi-slot batched DFlash2 verify + commit across `1..=4` active slots (`k_blk = 4` or `8`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_mb_df_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        pairs_bytes: &[u8],
        draft_ids: &[[u32; 7]; MAX_BATCH_SLOTS],
        k_blk: u32,
        use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], [[u32; 8]; MAX_BATCH_SLOTS], [[u32; 26]; MAX_BATCH_SLOTS], u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        let pair_sz = hdr.pair_bytes();
        let l_cnt = lane_slots.len();
        let total_b = (l_cnt as u32) * k_blk;
        if !self.graph_ready
            || !self.df_enabled
            || l_cnt == 0
            || l_cnt > MAX_BATCH_SLOTS
            || !(2..=8).contains(&k_blk)
            || total_b > PREFILL_MAX_BATCH as u32
            || pairs_bytes.len() < (total_b as usize) * pair_sz
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut desc = MbBatchDesc {
            batch_size: l_cnt as u32,
            tokens_per_lane: k_blk,
            verify_mode: 1,
            ..Default::default()
        };
        self.validate_and_fill_mb_lanes(&mut desc, lane_slots, use_t1, k_blk, 0)?;
        for &sid_u32 in lane_slots {
            let sid = sid_u32 as usize;
            let sl_pos = self.active_slots[sid].pos;
            self.ensure_slot_kv_writable(bar0, bar1, sid, sl_pos, k_blk, use_t1)?;
        }

        // Pack IPC-supplied draft_ids into stride-8 per lane for k_mb_df_check_accept!
        let mut dids_gpu = [0u32; MAX_BATCH_SLOTS * 8];
        for li in 0..l_cnt {
            for d in 0..7 {
                dids_gpu[li * 8 + d] = draft_ids[li][d];
            }
        }

        // Fused single-submit Verify + On-GPU CheckAccept + Commit + DF2 Ring Update!
        let pkt = Self::make_scalar_pkt(0, 0.0, 1, total_b, 1, 0, total_b, 0);
        let mut mb_samp_cfgs = [0u8; MAX_BATCH_SLOTS * 32];
        for (li, &sid_u32) in lane_slots.iter().enumerate() {
            let sid = sid_u32 as usize;
            let c = self.active_slots[sid].encode_samp_cfg(
                self.pen_counts_va,
                self.pen_slot_stride,
                sid,
            );
            mb_samp_cfgs[li * 32..li * 32 + 32].copy_from_slice(&c);
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (
                    self.scratch_va + scratch::B_PAIRS_BF16,
                    &pairs_bytes[..(total_b as usize) * pair_sz],
                ),
                (self.df_va + df::DRAFT_IDS, param_bytes(&dids_gpu)),
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::MB_DESC, param_bytes(&desc)),
                (
                    self.scratch_va + scratch::SCALAR_SLOT_SAMP_CFG,
                    &mb_samp_cfgs[..l_cnt * 32],
                ),
            ],
        )?;
        let body = self.active_mb_decode(use_t1);
        let vc_s = if use_t1 && self.has_dual_t1 {
            self.mb_verify_commit_t1
        } else {
            self.mb_verify_commit
        };
        let dt_total = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[body, self.mb_head, vc_s, self.mb_df_commit],
            2_000_000_000,
        )?;

        let mut raw = [0u8; PREFILL_MAX_BATCH * 4];
        self.rt.download_vram_dma(bar0, bar1, self.df_va + df::OUT_ARGMAX, &mut raw)?;
        let any_far = lane_slots
            .iter()
            .any(|&sid| self.active_slots[sid as usize].pos >= 2048);
        let mut hidraft_sels = [[0u32; 26]; MAX_BATCH_SLOTS];
        if any_far {
            let mut hraw = [0u8; MAX_BATCH_SLOTS * 32 * 4];
            self.rt.download_vram_dma(bar0, bar1, self.df_va + df::HIDRAFT_SEL, &mut hraw)?;
            for li in 0..l_cnt {
                let base = li * 32 * 4;
                for i in 0..26 {
                    let o = base + i * 4;
                    hidraft_sels[li][i] = u32::from_le_bytes(hraw[o..o + 4].try_into().unwrap());
                }
            }
        }

        let mut acc_lens = [0u32; MAX_BATCH_SLOTS];
        let mut out_toks = [[0u32; 8]; MAX_BATCH_SLOTS];
        for li in 0..l_cnt {
            for t in 0..(k_blk as usize) {
                let idx = (li * (k_blk as usize) + t) * 4;
                let raw_tok = u32::from_le_bytes(raw[idx..idx + 4].try_into().unwrap());
                out_toks[li][t] = self.sanitize_gpu_tok(raw_tok, "mb_verify");
            }
            let mut acc = 1u32;
            while acc < k_blk {
                let d = (acc - 1) as usize;
                if out_toks[li][d] == draft_ids[li][d] {
                    acc += 1;
                } else {
                    break;
                }
            }
            acc_lens[li] = acc;
            let sid = lane_slots[li] as usize;
            self.active_slots[sid].pos += acc;
            if sid == 0 {
                self.pos = self.active_slots[0].pos;
            }
            self.inc_pen_tokens(bar0, bar1, sid, &out_toks[li][..(acc as usize).min(8)])?;
        }
        Ok((acc_lens, out_toks, hidraft_sels, dt_total))
    }

    #[inline]
    pub fn hidraft_page_bytes(&self) -> usize {
        (DF2_NUM_LAYERS as usize) * 2 * 64 * (self.df_kv_heads as usize) * 128
    }

    /// Export `num_pages` (`1..=32`) contiguous DFlash2 64-token pages starting at `start_page`
    /// from active slot `slot_id`'s `(k_ring, v_ring)` into packed per-page `dst_buf`.
    pub fn hidraft_export_pages(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        start_page: u32,
        num_pages: u32,
        dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        let sid = slot_id as usize;
        let ring_pages = DF2_RING_CAP / 64;
        if !self.graph_ready
            || !self.df_enabled
            || sid >= self.num_active_slots
            || !self.active_slots[sid].allocated
            || num_pages == 0
            || num_pages > 32
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let page_bytes = self.hidraft_page_bytes();
        let total_bytes = (num_pages as usize).saturating_mul(page_bytes);
        if total_bytes == 0 || dst_buf.len() < total_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }
        let sl = self.active_slots[sid];
        let mut entries = [HiDraftXferEntry::default(); 32];
        for i in 0..(num_pages as usize) {
            let p = start_page.wrapping_add(i as u32);
            entries[i] = HiDraftXferEntry {
                orig_page: p,
                dst_vpage: p,
                ring_page: p % ring_pages,
                _pad: 0,
            };
        }
        let desc = HiDraftXferDesc {
            df_k_ring_va: sl.df_k_ring_va,
            df_v_ring_va: sl.df_v_ring_va,
            stage_va: self.df_va + df::GDN_SAVE_CONV_IN,
            df_ring_layer_stride: self.df_ring_layer_stride as u32,
            df_kv_heads: self.df_kv_heads,
            num_pages,
            mode: 1,
            rope_inv_step: self.df_rope_inv_step,
            _pad: 0,
            entries,
        };
        let t0 = chaos::time::now_ns();
        self.rt.upload_vram_dma(bar0, bar1, self.df_va + df::HIDRAFT_DESC, param_bytes(&desc))?;
        let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[self.hidraft_xfer_slice], 500_000_000)?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.df_va + df::GDN_SAVE_CONV_IN,
            &mut dst_buf[..total_bytes],
        )?;
        Ok((total_bytes as u32, chaos::time::now_ns().saturating_sub(t0)))
    }

    /// Install `entries.len()` (`1..=32`) packed DFlash2 64-token pages from `page_data` into
    /// active slot `slot_id`'s `(k_ring, v_ring)` with exact `delta-RoPE` on `K`.
    pub fn hidraft_install_pages(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        entries_in: &[HiDraftXferEntry],
        page_data: &[u8],
    ) -> Result<u64, ExecError> {
        let sid = slot_id as usize;
        let n = entries_in.len();
        if !self.graph_ready
            || !self.df_enabled
            || sid >= self.num_active_slots
            || !self.active_slots[sid].allocated
            || n == 0
            || n > 32
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let page_bytes = self.hidraft_page_bytes();
        let total_bytes = n.saturating_mul(page_bytes);
        if total_bytes == 0 || page_data.len() < total_bytes {
            return Err(ExecError::DmaOutOfMemory);
        }
        let sl = self.active_slots[sid];
        let mut entries = [HiDraftXferEntry::default(); 32];
        entries[..n].copy_from_slice(entries_in);
        let desc = HiDraftXferDesc {
            df_k_ring_va: sl.df_k_ring_va,
            df_v_ring_va: sl.df_v_ring_va,
            stage_va: self.df_va + df::GDN_SAVE_CONV_IN,
            df_ring_layer_stride: self.df_ring_layer_stride as u32,
            df_kv_heads: self.df_kv_heads,
            num_pages: n as u32,
            mode: 0,
            rope_inv_step: self.df_rope_inv_step,
            _pad: 0,
            entries,
        };
        let t0 = chaos::time::now_ns();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.df_va + df::HIDRAFT_DESC, param_bytes(&desc)),
                (self.df_va + df::GDN_SAVE_CONV_IN, &page_data[..total_bytes]),
            ],
        )?;
        let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[self.hidraft_xfer_slice], 500_000_000)?;
        Ok(chaos::time::now_ns().saturating_sub(t0))
    }

    /// Unified CE DMA transfer of non-KV recurrent/ring state (GDN/PLE/DFlash2) between an
    /// `ActiveSlot` and a `PrefixSlot` (`save=true`: active -> prefix; `save=false`: prefix -> active).
    /// QSA KV blocks are zero-copy refcounted in `self.kv_pool` and never copied here.
    fn copy_slot_vram_state(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        aslot: ActiveSlot,
        cslot: PrefixSlot,
        use_t1: bool,
        save: bool,
    ) -> Result<u64, ExecError> {
        let n_gdn = if use_t1 { self.n_gdn_t1 } else { self.n_gdn_total } as u64;
        let rows_per_layer = self.gdn_layer_s_bytes / (128 * 4);
        let max_rows = (self.n_gdn_total as u64) * rows_per_layer;
        let n_rows = (n_gdn * rows_per_layer) as u32;
        let gdn_conv_len = n_gdn * self.gdn_layer_conv_bytes;
        let ple_len = self.ple_conv_bytes;
        let df_ring_len = (DF2_NUM_LAYERS as u64) * self.df_ring_layer_stride;

        let t0 = chaos::time::now_ns();
        let mut ops = [(0u64, 0u64, 0u64); 8];
        let mut n_ops = 0usize;
        let mut enqueue = |a: u64, c: u64, len: u64| {
            if len > 0 {
                ops[n_ops] = if save { (c, a, len) } else { (a, c, len) };
                n_ops += 1;
            }
        };

        enqueue(aslot.gdn_conv_va, cslot.gdn_conv_va, gdn_conv_len);
        enqueue(aslot.ple_conv_va, cslot.ple_conv_va, ple_len);
        if self.df_enabled {
            enqueue(aslot.df_k_ring_va, cslot.df_k_ring_va, df_ring_len);
            enqueue(aslot.df_v_ring_va, cslot.df_v_ring_va, df_ring_len);
        }
        if n_ops > 0 {
            self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        }
        if n_rows > 0 {
            let snap_desc = GdnSnapDesc {
                fp32_va: aslot.gdn_s_va,
                fp8_va: cslot.gdn_s_va,
                scale_va: cslot.gdn_s_va + max_rows * 128,
                n_rows,
                mode: if save { 0 } else { 1 },
            };
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::GDN_SNAP_DESC,
                param_bytes(&snap_desc),
            )?;
            let _ = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.gdn_s_snap_slice],
                500_000_000,
            )?;
        }
        Ok(chaos::time::now_ns().saturating_sub(t0))
    }

    /// Snapshot active slot `active_slot_id` GDN/PLE/DFlash2 state (via CE DMA) and QSA KV blocks
    /// (zero-copy refcount share) into prefix cache slot `slot_id`.
    pub fn save_prefix_slot_from_active(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        active_slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        let aid = active_slot_id as usize;
        if !self.graph_ready
            || idx >= self.num_prefix_slots
            || aid >= self.num_active_slots
            || !self.active_slots[aid].allocated
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let aslot = self.active_slots[aid];
        let pos = if aid == 0 { self.pos } else { aslot.pos };
        let use_t1 = if aid == 0 { self.active_use_t1 } else { aslot.use_t1 };
        let rope_delta = if aid == 0 { self.rope_delta } else { aslot.rope_delta };
        if pos == 0 || pos > self.prefix_max_seq || rope_delta != 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let cslot = self.prefix_slots[idx];
        let streams = self.active_kv_streams(use_t1);
        let t0 = chaos::time::now_ns();
        self.kv_pool
            .save_prefix(idx, aid, pos, streams)
            .map_err(|_| ExecError::MissingStaticInfo)?;
        if let Err(err) = self.copy_slot_vram_state(bar0, bar1, aslot, cslot, use_t1, true) {
            self.kv_pool.release_prefix_slot(idx);
            self.prefix_slots[idx].valid = false;
            self.prefix_slots[idx].saved_pos = 0;
            return Err(err);
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        self.prefix_slots[idx].saved_pos = pos;
        self.prefix_slots[idx].use_t1 = use_t1;
        self.prefix_slots[idx].valid = true;
        Ok((pos, dt_ns))
    }

    /// Restore a GDDR7 prefix cache slot into active session state and configure sampling params.
    pub fn restore_prefix_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        self.restore_prefix_to_slot(bar0, bar1, 0, slot_id, sampling, seed, req_loop_depth)
    }

    /// Compute the 6 fixed non-KV VRAM state regions for a prefix slot (`gdn_s` FP8, `gdn_s` FP32
    /// row scales, `gdn_conv`, `ple_conv`, `df_k_ring`, `df_v_ring`) and their exact byte sum.
    fn prefix_state_regions(&self, cslot: PrefixSlot, use_t1: bool) -> ([(u64, u64); 6], u64) {
        let n_gdn = if use_t1 { self.n_gdn_t1 } else { self.n_gdn_total } as u64;
        let rows_per_layer = self.gdn_layer_s_bytes / (128 * 4);
        let max_rows = (self.n_gdn_total as u64) * rows_per_layer;
        let n_rows = n_gdn * rows_per_layer;
        let df_ring_len = if self.df_enabled {
            (DF2_NUM_LAYERS as u64) * self.df_ring_layer_stride
        } else {
            0
        };
        let regions = [
            (cslot.gdn_s_va, n_rows * 128),
            (cslot.gdn_s_va + max_rows * 128, n_rows * 4),
            (cslot.gdn_conv_va, n_gdn * self.gdn_layer_conv_bytes),
            (cslot.ple_conv_va, self.ple_conv_bytes),
            (cslot.df_k_ring_va, df_ring_len),
            (cslot.df_v_ring_va, df_ring_len),
        ];
        let mut total = 0u64;
        for &(_, len) in &regions {
            total += len;
        }
        (regions, total)
    }

    /// Gather (export) or scatter (import) one `<= 8 MiB` byte range `[byte_offset .. byte_offset + len)`
    /// of a prefix slot's serialized state+KV stream using `stage_va` (`df::GDN_SAVE_CONV_IN`)
    /// so scattered `18 KiB` KV blocks transfer over PCIe Gen5 as a single contiguous CE DMA.
    #[allow(clippy::too_many_arguments)]
    fn copy_prefix_stream_with_stage(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        idx: usize,
        regions: &[(u64, u64); 6],
        state_bytes: u64,
        n_streams: usize,
        n_blks: usize,
        byte_offset: u64,
        chunk_len: u64,
        stage_va: u64,
        export: bool,
    ) -> Result<(), ExecError> {
        let byte_end = byte_offset + chunk_len;
        let mut ops = [(0u64, 0u64, 0u64); 512];
        let mut n_ops = 0usize;

        let flush_ops = |rt: &mut chaos::gb202::runtime::BlackwellRuntime,
                         ops: &[(u64, u64, u64)],
                         n: &mut usize|
         -> Result<(), ExecError> {
            if *n > 0 {
                rt.copy_vram_dma_batch(bar0, bar1, &ops[..*n])?;
                *n = 0;
            }
            Ok(())
        };

        let mut push_op = |rt: &mut chaos::gb202::runtime::BlackwellRuntime,
                           stage_off: u64,
                           vram_va: u64,
                           seg_len: u64|
         -> Result<(), ExecError> {
            if seg_len == 0 {
                return Ok(());
            }
            let (dst, src) = if export {
                (stage_va + stage_off, vram_va)
            } else {
                (vram_va, stage_va + stage_off)
            };
            if n_ops > 0 {
                let prev = &mut ops[n_ops - 1];
                if prev.0 + prev.2 == dst && prev.1 + prev.2 == src {
                    prev.2 += seg_len;
                    return Ok(());
                }
            }
            if n_ops == ops.len() {
                flush_ops(rt, &ops, &mut n_ops)?;
            }
            ops[n_ops] = (dst, src, seg_len);
            n_ops += 1;
            Ok(())
        };

        // 1. State regions [0 .. state_bytes).
        let mut cursor = 0u64;
        for &(va, len) in regions {
            if len == 0 {
                continue;
            }
            let r_end = cursor + len;
            let ov_s = cursor.max(byte_offset);
            let ov_e = r_end.min(byte_end);
            if ov_s < ov_e {
                push_op(
                    &mut self.rt,
                    ov_s - byte_offset,
                    va + (ov_s - cursor),
                    ov_e - ov_s,
                )?;
            }
            cursor = r_end;
        }

        // 2. Paged KV blocks [state_bytes .. state_bytes + kv_bytes).
        let kv_bytes = (n_streams as u64) * (n_blks as u64) * KV_BLOCK_BYTES;
        let kv_ov_s = byte_offset.max(state_bytes);
        let kv_ov_e = byte_end.min(state_bytes + kv_bytes);
        if kv_ov_s < kv_ov_e {
            let rel_s = kv_ov_s - state_bytes;
            let rel_e = kv_ov_e - state_bytes;
            let first_flat = (rel_s / KV_BLOCK_BYTES) as usize;
            let last_flat = ((rel_e - 1) / KV_BLOCK_BYTES) as usize;
            let kv_pool_va = self.kv_pool_va;
            for flat in first_flat..=last_flat {
                let stream = flat / n_blks;
                let blk = flat % n_blks;
                let phys = self.kv_pool.prefix_block(idx, stream, blk);
                if phys == KV_INVALID_BLOCK {
                    return Err(ExecError::MissingStaticInfo);
                }
                let blk_lo = (flat as u64) * KV_BLOCK_BYTES;
                let s_in_blk = rel_s.saturating_sub(blk_lo);
                let e_in_blk = (rel_e - blk_lo).min(KV_BLOCK_BYTES);
                let seg_len = e_in_blk - s_in_blk;
                let vram_va = kv_pool_va + (phys as u64) * KV_BLOCK_BYTES + s_in_blk;
                let stage_off = (state_bytes + blk_lo + s_in_blk) - byte_offset;
                push_op(&mut self.rt, stage_off, vram_va, seg_len)?;
            }
        }
        flush_ops(&mut self.rt, &ops, &mut n_ops)
    }

    /// Return `(saved_pos, use_t1, total_bytes)` for a valid GDDR7 prefix cache slot so the host
    /// proxy can stream it into DDR5 RAM via [`Self::export_prefix_chunk`].
    pub fn export_prefix_meta(&self, slot_id: u32) -> Result<(u32, bool, u64), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let cslot = self.prefix_slots[idx];
        if !cslot.valid || cslot.saved_pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let expected_streams = self.active_kv_streams(cslot.use_t1);
        let expected_blks = (cslot.saved_pos as usize).div_ceil(KV_BLOCK_TOKENS as usize);
        match self.kv_pool.prefix_info(idx) {
            Some((b, s)) if b == expected_blks && s == expected_streams => {}
            _ => return Err(ExecError::MissingStaticInfo),
        }
        let (_, state_bytes) = self.prefix_state_regions(cslot, cslot.use_t1);
        let kv_bytes = (expected_streams as u64) * (expected_blks as u64) * KV_BLOCK_BYTES;
        Ok((cslot.saved_pos, cslot.use_t1, state_bytes + kv_bytes))
    }

    /// Export one chunk `[byte_offset .. byte_offset + dst_buf.len())` of a valid GDDR7 prefix
    /// slot into `dst_buf` (in ivshmem bulk space).
    pub fn export_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        let (saved_pos, use_t1, total_bytes) = self.export_prefix_meta(slot_id)?;
        let chunk_len = dst_buf.len() as u64;
        if chunk_len == 0
            || chunk_len > 8 * 1024 * 1024
            || byte_offset.checked_add(chunk_len).is_none_or(|e| e > total_bytes)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let cslot = self.prefix_slots[idx];
        let (regions, state_bytes) = self.prefix_state_regions(cslot, use_t1);
        let n_streams = self.active_kv_streams(use_t1);
        let n_blks = (saved_pos as usize).div_ceil(KV_BLOCK_TOKENS as usize);

        let t0 = chaos::time::now_ns();
        if self.df_va != 0 {
            let stage_va = self.df_va + df::GDN_SAVE_CONV_IN;
            self.copy_prefix_stream_with_stage(
                bar0,
                bar1,
                idx,
                &regions,
                state_bytes,
                n_streams,
                n_blks,
                byte_offset,
                chunk_len,
                stage_va,
                true,
            )?;
            self.rt.download_vram_dma(bar0, bar1, stage_va, dst_buf)?;
        } else {
            // Fallback when DFlash2 staging arena is absent: download segments directly.
            let byte_end = byte_offset + chunk_len;
            let mut cursor = 0u64;
            for &(va, len) in &regions {
                if len == 0 {
                    continue;
                }
                let ov_s = cursor.max(byte_offset);
                let ov_e = (cursor + len).min(byte_end);
                if ov_s < ov_e {
                    let lo = (ov_s - byte_offset) as usize;
                    let hi = (ov_e - byte_offset) as usize;
                    self.rt.download_vram_dma(bar0, bar1, va + (ov_s - cursor), &mut dst_buf[lo..hi])?;
                }
                cursor += len;
            }
            let kv_bytes = (n_streams as u64) * (n_blks as u64) * KV_BLOCK_BYTES;
            let kv_ov_s = byte_offset.max(state_bytes);
            let kv_ov_e = byte_end.min(state_bytes + kv_bytes);
            if kv_ov_s < kv_ov_e {
                let rel_s = kv_ov_s - state_bytes;
                let rel_e = kv_ov_e - state_bytes;
                let first_flat = (rel_s / KV_BLOCK_BYTES) as usize;
                let last_flat = ((rel_e - 1) / KV_BLOCK_BYTES) as usize;
                for flat in first_flat..=last_flat {
                    let phys = self.kv_pool.prefix_block(idx, flat / n_blks, flat % n_blks);
                    if phys == KV_INVALID_BLOCK {
                        return Err(ExecError::MissingStaticInfo);
                    }
                    let blk_lo = (flat as u64) * KV_BLOCK_BYTES;
                    let s_in_blk = rel_s.saturating_sub(blk_lo);
                    let e_in_blk = (rel_e - blk_lo).min(KV_BLOCK_BYTES);
                    let lo = ((state_bytes + blk_lo + s_in_blk) - byte_offset) as usize;
                    let hi = lo + (e_in_blk - s_in_blk) as usize;
                    let vram_va = self.kv_pool_va + (phys as u64) * KV_BLOCK_BYTES + s_in_blk;
                    self.rt.download_vram_dma(bar0, bar1, vram_va, &mut dst_buf[lo..hi])?;
                }
            }
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        Ok((dst_buf.len() as u32, dt_ns))
    }

    /// Reserve fresh GDDR7 KV blocks in `slot_id` for importing a host-RAM parked prefix.
    /// Returns `(total_bytes, evicted_mask)` where `evicted_mask` lists any other prefix slots
    /// evicted from `kv_pool` to satisfy the allocation.
    pub fn import_prefix_begin(
        &mut self,
        slot_id: u32,
        saved_pos: u32,
        use_t1: bool,
    ) -> Result<(u64, u32), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready
            || idx >= self.num_prefix_slots
            || saved_pos == 0
            || saved_pos > self.prefix_max_seq
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let streams = self.active_kv_streams(use_t1);
        let mut evicted_mask = 0u32;
        let n_blks = loop {
            match self.kv_pool.allocate_prefix_fresh(idx, saved_pos, streams) {
                Ok(nb) => break nb,
                Err(KvPoolError::OutOfBlocks) => {
                    if let Some((evicted_cid, _)) = self.kv_pool.evict_lru_prefix() {
                        if evicted_cid < self.prefix_slots.len() {
                            self.prefix_slots[evicted_cid].valid = false;
                            self.prefix_slots[evicted_cid].saved_pos = 0;
                        }
                        if evicted_cid != idx && evicted_cid < 32 {
                            evicted_mask |= 1u32 << evicted_cid;
                        }
                        continue;
                    }
                    return Err(ExecError::DmaOutOfMemory);
                }
                Err(_) => return Err(ExecError::MissingStaticInfo),
            }
        };
        self.prefix_slots[idx].saved_pos = saved_pos;
        self.prefix_slots[idx].use_t1 = use_t1;
        self.prefix_slots[idx].valid = false;
        let (_, state_bytes) = self.prefix_state_regions(self.prefix_slots[idx], use_t1);
        let kv_bytes = (streams as u64) * (n_blks as u64) * KV_BLOCK_BYTES;
        Ok((state_bytes + kv_bytes, evicted_mask))
    }

    /// Upload one chunk `[byte_offset .. byte_offset + src_buf.len())` of a host-RAM parked
    /// prefix into `slot_id`. Marks the slot valid and restorable when `is_final` is true.
    pub fn import_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        src_buf: &[u8],
        is_final: bool,
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let cslot = self.prefix_slots[idx];
        if cslot.valid || cslot.saved_pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let n_streams = self.active_kv_streams(cslot.use_t1);
        let n_blks = (cslot.saved_pos as usize).div_ceil(KV_BLOCK_TOKENS as usize);
        match self.kv_pool.prefix_alloc_info(idx) {
            Some((b, s)) if b == n_blks && s == n_streams => {}
            _ => return Err(ExecError::MissingStaticInfo),
        }
        let (regions, state_bytes) = self.prefix_state_regions(cslot, cslot.use_t1);
        let kv_bytes = (n_streams as u64) * (n_blks as u64) * KV_BLOCK_BYTES;
        let total_bytes = state_bytes + kv_bytes;
        let chunk_len = src_buf.len() as u64;
        if chunk_len == 0
            || chunk_len > 8 * 1024 * 1024
            || byte_offset.checked_add(chunk_len).is_none_or(|e| e > total_bytes)
            || (is_final && byte_offset + chunk_len != total_bytes)
        {
            return Err(ExecError::MissingStaticInfo);
        }

        let t0 = chaos::time::now_ns();
        if self.df_va != 0 {
            let stage_va = self.df_va + df::GDN_SAVE_CONV_IN;
            self.rt.upload_vram_dma(bar0, bar1, stage_va, src_buf)?;
            self.copy_prefix_stream_with_stage(
                bar0,
                bar1,
                idx,
                &regions,
                state_bytes,
                n_streams,
                n_blks,
                byte_offset,
                chunk_len,
                stage_va,
                false,
            )?;
        } else {
            let byte_end = byte_offset + chunk_len;
            let mut cursor = 0u64;
            for &(va, len) in &regions {
                if len == 0 {
                    continue;
                }
                let ov_s = cursor.max(byte_offset);
                let ov_e = (cursor + len).min(byte_end);
                if ov_s < ov_e {
                    let lo = (ov_s - byte_offset) as usize;
                    let hi = (ov_e - byte_offset) as usize;
                    self.rt.upload_vram_dma(bar0, bar1, va + (ov_s - cursor), &src_buf[lo..hi])?;
                }
                cursor += len;
            }
            let kv_ov_s = byte_offset.max(state_bytes);
            let kv_ov_e = byte_end.min(state_bytes + kv_bytes);
            if kv_ov_s < kv_ov_e {
                let rel_s = kv_ov_s - state_bytes;
                let rel_e = kv_ov_e - state_bytes;
                let first_flat = (rel_s / KV_BLOCK_BYTES) as usize;
                let last_flat = ((rel_e - 1) / KV_BLOCK_BYTES) as usize;
                for flat in first_flat..=last_flat {
                    let phys = self.kv_pool.prefix_block(idx, flat / n_blks, flat % n_blks);
                    if phys == KV_INVALID_BLOCK {
                        return Err(ExecError::MissingStaticInfo);
                    }
                    let blk_lo = (flat as u64) * KV_BLOCK_BYTES;
                    let s_in_blk = rel_s.saturating_sub(blk_lo);
                    let e_in_blk = (rel_e - blk_lo).min(KV_BLOCK_BYTES);
                    let lo = ((state_bytes + blk_lo + s_in_blk) - byte_offset) as usize;
                    let hi = lo + (e_in_blk - s_in_blk) as usize;
                    let vram_va = self.kv_pool_va + (phys as u64) * KV_BLOCK_BYTES + s_in_blk;
                    self.rt.upload_vram_dma(bar0, bar1, vram_va, &src_buf[lo..hi])?;
                }
            }
        }
        if is_final {
            if !self.kv_pool.commit_prefix_import(idx) {
                return Err(ExecError::MissingStaticInfo);
            }
            self.prefix_slots[idx].valid = true;
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        Ok((src_buf.len() as u32, dt_ns))
    }

    /// Release all GDDR7 KV blocks held by prefix slot `slot_id` and mark it empty.
    pub fn evict_prefix_slot(&mut self, slot_id: u32) -> Result<u32, ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let freed = self.kv_pool.release_prefix_slot(idx);
        self.prefix_slots[idx].valid = false;
        self.prefix_slots[idx].saved_pos = 0;
        Ok(freed)
    }

    /// Execute one or more tokens from the bulk `(embed_bf16[2*H B], ple_bf16[2*H B])` array.
    pub fn step_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let hdr = self.header.ok_or(ExecError::MissingStaticInfo)?;
        if !self.graph_ready || token_count == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let pair_sz = hdr.pair_bytes();
        let total = token_count as usize;
        if pairs_bytes.len() < total * pair_sz {
            return Err(ExecError::DmaOutOfMemory);
        }
        if self.pos.saturating_add(token_count) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.ensure_slot_kv_writable(bar0, bar1, 0, self.pos, token_count, self.active_use_t1)?;

        let mrope_active = core::mem::take(&mut self.mrope_active);
        let prefill_s = self.active_prefill_batch();
        let decode_s = self.active_decode_body();
        let mut total_gpu_ns = 0u64;
        let prefill_end = if want_sample { total - 1 } else { total };
        if mrope_active && (prefill_end == 0 || prefill_end > PREFILL_MAX_BATCH) {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut idx = 0usize;

        while idx < prefill_end {
            let rem = prefill_end - idx;
            let use_mrope = mrope_active && idx == 0;
            if rem >= 2 || use_mrope {
                let batch = rem.min(PREFILL_MAX_BATCH);
                let chunk = &pairs_bytes[idx * pair_sz..(idx + batch) * pair_sz];
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::B_PAIRS_BF16, chunk)?;

                let mrope_mode = if use_mrope { 1u32 } else { 0u32 };
                let pkt = Self::make_scalar_pkt_rope(
                    self.pos,
                    self.inv_temp,
                    0,
                    batch as u32,
                    0,
                    0,
                    batch as u32,
                    0,
                    self.rope_delta,
                    mrope_mode,
                );
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)?;

                let dt = if self.df_enabled {
                    self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[prefill_s, self.df_commit],
                        2_000_000_000,
                    )?
                } else {
                    self.rt.submit_slices_and_wait(bar0, bar1, &[prefill_s], 2_000_000_000)?
                };
                total_gpu_ns = total_gpu_ns.saturating_add(dt);
                self.pos += batch as u32;
                self.active_slots[0].pos = self.pos;
                idx += batch;
            } else {
                let pair = &pairs_bytes[idx * pair_sz..(idx + 1) * pair_sz];
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::EMBED_BF16, pair)?;

                let pkt = Self::make_scalar_pkt_rope(
                    self.pos,
                    self.inv_temp,
                    0,
                    1,
                    0,
                    0,
                    1,
                    0,
                    self.rope_delta,
                    0,
                );
                self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALARS, &pkt)?;

                let dt = if self.df_enabled {
                    self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[decode_s, self.df_commit],
                        500_000_000,
                    )?
                } else {
                    self.rt.submit_slices_and_wait(bar0, bar1, &[decode_s], 500_000_000)?
                };
                total_gpu_ns = total_gpu_ns.saturating_add(dt);
                self.pos += 1;
                self.active_slots[0].pos = self.pos;
                idx += 1;
            }
        }

        let mut out_tok = 0u32;
        if want_sample {
            let pair = &pairs_bytes[(total - 1) * pair_sz..total * pair_sz];
            self.rt.upload_vram_dma(bar0, bar1, self.scratch_va + scratch::EMBED_BF16, pair)?;

            let step_seed = self
                .rng_seed
                .wrapping_add((self.pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let pkt = Self::make_scalar_pkt_rope(
                self.pos,
                self.inv_temp,
                step_seed,
                1,
                0,
                0,
                1,
                0,
                self.rope_delta,
                0,
            );
            let samp_cfg = self.active_slots[0].encode_samp_cfg(
                self.pen_counts_va,
                self.pen_slot_stride,
                0,
            );
            self.rt.upload_vram_dma_batch(
                bar0,
                bar1,
                &[
                    (self.scratch_va + scratch::SCALARS, &pkt),
                    (self.scratch_va + scratch::SCALAR_SAMP_CFG, &samp_cfg),
                ],
            )?;

            let dt = if self.df_enabled {
                self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[decode_s, self.decode_head, self.df_commit],
                    500_000_000,
                )?
            } else {
                self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[decode_s, self.decode_head],
                    500_000_000,
                )?
            };
            total_gpu_ns = total_gpu_ns.saturating_add(dt);
            self.pos += 1;

            let mut tok_bytes = [0u8; 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_OUT_TOK,
                &mut tok_bytes,
            )?;
            let raw_tok = u32::from_le_bytes(tok_bytes);
            out_tok = self.sanitize_gpu_tok(raw_tok, "decode");
            self.inc_pen_tokens(bar0, bar1, 0, &[out_tok])?;
        }
        self.active_slots[0].pos = self.pos;
        Ok((out_tok, total_gpu_ns))
    }
}
