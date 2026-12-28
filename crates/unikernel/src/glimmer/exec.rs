//! Runtime step execution, continuous batching, and prefix cache management for [`GlimmerEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::pci::MmioRegion;
use inference::glimmer::{
    DF_BLOCK_SIZE, DF_NUM_DRAFTS, DF_RING_SLOT_BYTES, GL_MAX_BATCH, GLOBAL_KV_ROW_BYTES, GLOBAL_TOK_KV_BYTES, NUM_GLOBAL_LAYERS, SWA_SLOT_KV_BYTES, scratch,
};
use inference::ipc::{
    MAX_BATCH_SLOTS, SamplingParams,
};

use super::{
    GlimmerEngine, GL_MB_DF16_MAX_LANES, GlActiveSlot, GlPrefixSlot,
};

impl GlimmerEngine {
    // -----------------------------------------------------------------------
    // Runtime execution
    // -----------------------------------------------------------------------

    pub(super) fn upload_single_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: usize,
        pos: u32,
        batch: u32,
        sample_cnt: u32,
    ) -> Result<(), ExecError> {
        let s = self.active_slots[slot_id];
        let mut buf = [0u8; 100];
        buf[0..4].copy_from_slice(&pos.to_le_bytes());
        buf[4..8].copy_from_slice(&batch.to_le_bytes());
        buf[8..12].copy_from_slice(&s.inv_temp.to_le_bytes());
        buf[16..24].copy_from_slice(&s.rng_seed.to_le_bytes());
        buf[88..92].copy_from_slice(&sample_cnt.to_le_bytes());
        buf[92..96].copy_from_slice(&(slot_id as u32).to_le_bytes());
        buf[96..100].copy_from_slice(&pos.to_le_bytes()); // SCALAR_DF_CTX_LEN
        let cfg = s.encode_samp_cfg(self.pen_counts_va, slot_id);
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &buf),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
            ],
        )
    }

    fn zero_pen_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
    ) -> Result<(), ExecError> {
        if self.pen_counts_va == 0
            || self.g_pen_update.pb_bytes == 0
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
            .submit_slices_and_wait(bar0, bar1, &[self.g_pen_update], 500_000_000)?;
        Ok(())
    }

    fn inc_pen_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
        toks: &[u32],
    ) -> Result<(), ExecError> {
        if self.pen_counts_va == 0
            || self.g_pen_update.pb_bytes == 0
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
                .submit_slices_and_wait(bar0, bar1, &[self.g_pen_update], 500_000_000)?;
        }
        Ok(())
    }

    fn run_df_commit(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
        commit_pos: u32,
        commit_b: u32,
    ) -> Result<u64, ExecError> {
        if !self.df_enabled || commit_b == 0 {
            return Ok(0);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_ACTIVE_SLOT,
            &(sid as u32).to_le_bytes(),
        )?;
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&commit_b.to_le_bytes());
        buf[4..8].copy_from_slice(&commit_pos.to_le_bytes());
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_COMMIT_B,
            &buf,
        )?;
        let g = if commit_b <= 16 {
            self.g_df_commit_b16
        } else {
            self.g_df_commit_pf
        };
        let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[g], 2_000_000_000)?;
        if sid == 0 {
            let new_ctx = commit_pos + commit_b;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_CTX_LEN,
                &new_ctx.to_le_bytes(),
            )?;
        }
        Ok(dt)
    }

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

    pub fn reset_active_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        _req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        let sid = slot_id as usize;
        if self.recorded_qmds == 0 || sid >= self.num_active_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        self.active_slots[sid] = GlActiveSlot {
            pos: 0,
            inv_temp: if sampling.temperature > 1e-6 {
                1.0 / sampling.temperature
            } else {
                0.0
            },
            rng_seed: if seed == 0 { 1 } else { seed },
            df_synced: true,
            sampling,
        };
        self.zero_pen_slot(bar0, bar1, sid)?;
        if sid == 0 {
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_CTX_LEN,
                &0u32.to_le_bytes(),
            )?;
        }
        Ok(())
    }

    pub fn step_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        self.step_slot_prefill(bar0, bar1, 0, pairs_bytes, token_count, want_sample)
    }

    pub fn step_slot_prefill(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let sid = slot_id as usize;
        let n = token_count as usize;
        let eb = self.embed_bytes();
        let need_bytes = n.saturating_mul(eb);
        if self.recorded_qmds == 0
            || sid >= self.num_active_slots
            || n == 0
            || n > GL_MAX_BATCH
            || pairs_bytes.len() < need_bytes
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[sid].pos;
        if pos.saturating_add(token_count) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }

        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..need_bytes],
        )?;
        self.upload_single_scalars(bar0, bar1, sid, pos, token_count, u32::from(want_sample))?;

        let g = if token_count == 1 {
            if want_sample {
                self.g_decode1
            } else {
                self.g_decode1_nosample
            }
        } else if want_sample {
            self.g_prefill_sample
        } else {
            self.g_prefill_nosample
        };
        let mut dt = self.rt.submit_slices_and_wait(bar0, bar1, &[g], 3_000_000_000)?;
        self.active_slots[sid].pos = pos + token_count;
        self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(1);

        if self.df_enabled && (pos == 0 || self.active_slots[sid].df_synced) {
            dt += self.run_df_commit(bar0, bar1, sid, pos, token_count)?;
            self.active_slots[sid].df_synced = true;
        }

        let tok = if want_sample {
            let mut out = [0u8; 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_OUT_TOK,
                &mut out,
            )?;
            let tk = u32::from_le_bytes(out);
            self.inc_pen_tokens(bar0, bar1, sid, &[tk])?;
            tk
        } else {
            0
        };
        Ok((tok, dt))
    }

    pub fn stage_pf_pairs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_off: u32,
        tok_count: u32,
        pairs_bytes: &[u8],
    ) -> Result<(), ExecError> {
        if self.recorded_qmds == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let eb = self.embed_bytes();
        let off = (tok_off as u64).saturating_mul(eb as u64);
        let end_tok = (tok_off as usize).saturating_add(tok_count as usize);
        let len = (tok_count as usize).saturating_mul(eb);
        if end_tok > GL_MAX_BATCH || pairs_bytes.len() < len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16 + off,
            &pairs_bytes[..len],
        )
    }

    pub fn exec_pf_large(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<u64, ExecError> {
        let sid = slot_id as usize;
        if self.recorded_qmds == 0
            || sid >= self.num_active_slots
            || tok_count == 0
            || (tok_count as usize) > GL_MAX_BATCH
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[sid].pos;
        if pos.saturating_add(tok_count) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.upload_single_scalars(bar0, bar1, sid, pos, tok_count, 0)?;
        let mut dt = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.g_prefill_nosample], 3_000_000_000)?;
        self.active_slots[sid].pos = pos + tok_count;
        if self.df_enabled {
            if skip_df_commit {
                self.active_slots[sid].df_synced = false;
            } else if pos == 0 || self.active_slots[sid].df_synced {
                dt += self.run_df_commit(bar0, bar1, sid, pos, tok_count)?;
                self.active_slots[sid].df_synced = true;
            }
        }
        Ok(dt)
    }

    pub fn exec_pf_large_sample(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        let sid = slot_id as usize;
        if self.recorded_qmds == 0
            || sid >= self.num_active_slots
            || tok_count == 0
            || (tok_count as usize) > GL_MAX_BATCH
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[sid].pos;
        if pos.saturating_add(tok_count) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.upload_single_scalars(bar0, bar1, sid, pos, tok_count, 1)?;
        let g = if tok_count == 1 {
            self.g_decode1
        } else {
            self.g_prefill_sample
        };
        let mut dt = self.rt.submit_slices_and_wait(bar0, bar1, &[g], 3_000_000_000)?;
        self.active_slots[sid].pos = pos + tok_count;
        self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(1);
        if self.df_enabled {
            if skip_df_commit {
                self.active_slots[sid].df_synced = false;
            } else if pos == 0 || self.active_slots[sid].df_synced {
                dt += self.run_df_commit(bar0, bar1, sid, pos, tok_count)?;
                self.active_slots[sid].df_synced = true;
            }
        }
        let mut out = [0u8; 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut out,
        )?;
        let tk = u32::from_le_bytes(out);
        self.inc_pen_tokens(bar0, bar1, sid, &[tk])?;
        Ok((tk, dt))
    }

    /// Single-RPC, single-GPU-submit fused DFlash-2 (`block_size=16`, B=32 tree with optional
    /// post-depth-15 suffix extension up to 32 accepted tokens!) on any active slot `sid`.
    pub fn step_gl_df16_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        anchor_tok: u32,
        suffix: &[u32],
        tree_mode: u8,
    ) -> Result<(u32, [u32; 32], u64), ExecError> {
        let sid = slot_id as usize;
        if self.recorded_qmds == 0
            || !self.df_enabled
            || sid >= self.num_active_slots
            || !self.active_slots[sid].df_synced
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[sid].pos;
        if pos.saturating_add(DF_BLOCK_SIZE as u32) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        let can_tree = self.lm_head_q2_va != 0 && self.swa_tree_kv_va != 0;
        let eff_mode = if can_tree && tree_mode <= 2 { tree_mode } else { 2 };
        let use_tree = eff_mode != 2;
        let max_suf = if eff_mode == 0 {
            (self.max_seq_len.saturating_sub(pos).saturating_sub(1) as usize).min(31)
        } else {
            0
        };
        let suf_len = if suffix.len() > DF_NUM_DRAFTS {
            suffix.len().min(max_suf)
        } else {
            0
        };
        let mut suf_bytes = [0u8; 128];
        suf_bytes[0..4].copy_from_slice(&(suf_len as u32).to_le_bytes());
        for i in 0..suf_len {
            suf_bytes[(i + 1) * 4..(i + 2) * 4].copy_from_slice(&suffix[i].to_le_bytes());
        }

        let s = self.active_slots[sid];
        let mut buf = [0u8; 108];
        buf[0..4].copy_from_slice(&pos.to_le_bytes());
        buf[4..8].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
        buf[8..12].copy_from_slice(&s.inv_temp.to_le_bytes());
        buf[16..24].copy_from_slice(&s.rng_seed.to_le_bytes());
        buf[88..92].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes()); // SCALAR_SAMPLE_CNT
        buf[92..96].copy_from_slice(&(sid as u32).to_le_bytes()); // SCALAR_ACTIVE_SLOT
        buf[96..100].copy_from_slice(&pos.to_le_bytes()); // SCALAR_DF_CTX_LEN
        buf[104..108].copy_from_slice(&anchor_tok.to_le_bytes()); // SCALAR_DF_ANCHOR
        let cfg = s.encode_samp_cfg(self.pen_counts_va, sid);
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &buf),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
                (self.scratch_va + scratch::SCALAR_DF_SUFFIX, &suf_bytes[..(suf_len + 1) * 4]),
            ],
        )?;

        let graph = match eff_mode {
            0 => self.g_df16_spec,
            1 => self.g_df16_spec_tree16,
            _ => self.g_df16_spec_lin16,
        };
        let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[graph], 3_000_000_000)?;

        let mut out_toks = [0u32; 32];
        let accept = if use_tree {
            let max_acc = if eff_mode == 0 { 32u32 } else { 16u32 };
            let mut acc_b = [0u8; 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_ACCEPT,
                &mut acc_b,
            )?;
            let acc = u32::from_le_bytes(acc_b).clamp(1, max_acc);
            let mut tok_b = [0u8; 128];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_TREE_EMIT_TOK,
                &mut tok_b[..(max_acc as usize * 4)],
            )?;
            for i in 0..acc as usize {
                out_toks[i] = u32::from_le_bytes(tok_b[i * 4..i * 4 + 4].try_into().unwrap());
            }
            acc
        } else {
            let mut res = [0u8; 80];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_OUT_TOK,
                &mut res,
            )?;
            for i in 0..16 {
                out_toks[i] = u32::from_le_bytes(res[i * 4..i * 4 + 4].try_into().unwrap());
            }
            u32::from_le_bytes(res[76..80].try_into().unwrap()).clamp(1, 16)
        };
        self.active_slots[sid].pos = pos + accept;
        self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(if eff_mode == 0 { 32 } else { 16 });
        for chunk in out_toks[..accept as usize].chunks(16) {
            self.inc_pen_tokens(bar0, bar1, sid, chunk)?;
        }
        Ok((accept, out_toks, dt))
    }

    /// Single-RPC, single-GPU-submit fused DFlash-2 (`mode`: 0=tree32, 1=tree16, 2=lin16) on slot 0.
    pub fn step_gl_df16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_tok: u32,
        suffix: &[u32],
        tree_mode: u8,
    ) -> Result<(u32, [u32; 32], u64), ExecError> {
        self.step_gl_df16_slot(bar0, bar1, 0, anchor_tok, suffix, tree_mode)
    }

    /// Multi-Batch DFlash-2 speculative decode (`1 <= L <= 4` concurrent slots in 1 RPC):
    /// - `L == 1`: single-submit fused `g_df16_spec` on `lane_slots[0]`.
    /// - `L == 2..=4`: per-lane 5L draft -> single batched 52L `Nvfp4GemmPf` verify (`B = L*16 <= 64`,
    ///   reading the 15.4 GiB backbone ONCE across all users!) -> per-lane Q2 LM-head + accept + ring commit.
    pub fn step_gl_mb_df16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        anchors: &[u32],
    ) -> Result<([u8; 4], [u32; 64], u64), ExecError> {
        let l_cnt = lane_slots.len();
        if self.recorded_qmds == 0
            || !self.df_enabled
            || l_cnt == 0
            || l_cnt > GL_MB_DF16_MAX_LANES
            || anchors.len() < l_cnt
        {
            return Err(ExecError::MissingStaticInfo);
        }
        if l_cnt == 1 {
            let (acc, toks, dt) = self.step_gl_df16_slot(bar0, bar1, lane_slots[0], anchors[0], &[], 1)?;
            let mut accepts = [0u8; 4];
            let mut out = [0u32; 64];
            let n = (acc as usize).min(16);
            accepts[0] = n as u8;
            out[0..n].copy_from_slice(&toks[0..n]);
            return Ok((accepts, out, dt));
        }

        let mut sids = [0usize; GL_MB_DF16_MAX_LANES];
        let mut positions = [0u32; GL_MB_DF16_MAX_LANES];
        let mut seen_slots = 0u16;
        for li in 0..l_cnt {
            let sid = lane_slots[li] as usize;
            if sid >= self.num_active_slots
                || !self.active_slots[sid].df_synced
                || (seen_slots & (1u16 << sid)) != 0
            {
                return Err(ExecError::MissingStaticInfo);
            }
            seen_slots |= 1u16 << sid;
            let pos = self.active_slots[sid].pos;
            if pos.saturating_add(DF_BLOCK_SIZE as u32) > self.max_seq_len {
                return Err(ExecError::DmaOutOfMemory);
            }
            sids[li] = sid;
            positions[li] = pos;
        }

        let mut total_dt = 0u64;
        let mut lane_drafts = [[0u32; DF_BLOCK_SIZE]; GL_MB_DF16_MAX_LANES];
        let mut accepts = [0u8; 4];
        let mut out_all = [0u32; 64];
        let verify_slice = if l_cnt == 2 && self.g_mb_verify16_b32.pb_bytes != 0 {
            self.g_mb_verify16_b32
        } else {
            self.g_mb_verify16
        };

        // Fast path: chain Phase 1 (batched 5L draft + 1 single 60-tok Q2 LM-head) -> Phase 2
        // (52L target verify with fused multi-lane GqaVerSplitk) -> Phase 3 (1 single 64-tok Q2 LM-head
        // + on-GPU MbDfAcceptPack + batched single-pass DFlash-2 commit) in ONE SINGLE GPU SUBMIT!
        if self.lm_head_q2_va != 0
            && self.g_mb_df_q2_all.pb_bytes != 0
            && self.g_mb_lm_all.pb_bytes != 0
            && self.g_mb_df_commit_all.pb_bytes != 0
        {
            const OUT_TO_ACCEPT_OFF: usize =
                (scratch::SCALAR_MB_COMMIT_B - scratch::SCALAR_MB_OUT_TOK) as usize;
            const _: () = assert!(
                scratch::SCALAR_MB_COMMIT_B >= scratch::SCALAR_MB_OUT_TOK + 256
                    && OUT_TO_ACCEPT_OFF + 16 <= 320
            );
            let total_b = (l_cnt * DF_BLOCK_SIZE) as u32;
            let total_b_bytes = total_b.to_le_bytes();
            let df_q2_cnt = ((l_cnt * DF_NUM_DRAFTS) as u32).to_le_bytes();

            let mut df_meta = [0u8; 48]; // ANCHOR[4] + POS[4] + SLOT[4]
            let mut invt_buf = [0u8; 16];
            let mut seed_buf = [0u8; 32];
            let mut cfg_buf = [0u8; 128];
            let mut mb_meta = [0u8; 512]; // SCALAR_MB_VER_SLOTS (256 B) + SCALAR_MB_VER_POS (256 B)
            for li in 0..GL_MB_DF16_MAX_LANES {
                // Pad inactive lanes (e.g. lane 3 at L=3) with lane 0's valid slot/pos/anchor so
                // fixed-grid kernels (DfWindowGqa/DfInitBlock) never read an out-of-bounds slot.
                let src_li = if li < l_cnt { li } else { 0 };
                let sid = sids[src_li];
                let sid_u = sid as u32;
                let base_pos = positions[src_li];
                df_meta[li * 4..li * 4 + 4].copy_from_slice(&anchors[src_li].to_le_bytes());
                df_meta[16 + li * 4..16 + li * 4 + 4].copy_from_slice(&base_pos.to_le_bytes());
                df_meta[32 + li * 4..32 + li * 4 + 4].copy_from_slice(&sid_u.to_le_bytes());
                if li < l_cnt {
                    let s = self.active_slots[sid];
                    invt_buf[li * 4..li * 4 + 4].copy_from_slice(&s.inv_temp.to_le_bytes());
                    seed_buf[li * 8..li * 8 + 8].copy_from_slice(&s.rng_seed.to_le_bytes());
                    let c = s.encode_samp_cfg(self.pen_counts_va, sid);
                    cfg_buf[li * 32..li * 32 + 32].copy_from_slice(&c);
                    for k in 0..DF_BLOCK_SIZE {
                        let idx = li * DF_BLOCK_SIZE + k;
                        mb_meta[idx * 4..idx * 4 + 4].copy_from_slice(&sid_u.to_le_bytes());
                        mb_meta[256 + idx * 4..256 + idx * 4 + 4]
                            .copy_from_slice(&(base_pos + k as u32).to_le_bytes());
                    }
                }
            }
            self.rt.upload_vram_dma_batch(
                bar0,
                bar1,
                &[
                    (self.scratch_va + scratch::SCALAR_BATCH, &total_b_bytes),
                    (self.scratch_va + scratch::SCALAR_MB_DF_Q2_CNT, &df_q2_cnt),
                    (self.scratch_va + scratch::SCALAR_MB_DF_ANCHOR, &df_meta),
                    (self.scratch_va + scratch::SCALAR_SLOT_INV_TEMP, &invt_buf[..l_cnt * 4]),
                    (self.scratch_va + scratch::SCALAR_SLOT_SEED, &seed_buf[..l_cnt * 8]),
                    (self.scratch_va + scratch::SCALAR_SLOT_SAMP_CFG, &cfg_buf[..l_cnt * 32]),
                    (self.scratch_va + scratch::SCALAR_MB_VER_SLOTS, &mb_meta),
                ],
            )?;

            let df_body_slice = if l_cnt == 2 {
                self.g_mb_df_body_b32
            } else {
                self.g_mb_df_body_b64
            };
            let mut chain = [GraphSlice::default(); 9];
            let mut ns = 0usize;
            chain[ns] = df_body_slice;
            ns += 1;
            chain[ns] = self.g_mb_df_q2_all;
            ns += 1;
            for li in 0..l_cnt {
                chain[ns] = self.g_mb_df_sel[li];
                ns += 1;
            }
            chain[ns] = verify_slice;
            ns += 1;
            chain[ns] = self.g_mb_lm_all;
            ns += 1;
            chain[ns] = self.g_mb_df_commit_all;
            ns += 1;
            total_dt += self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &chain[..ns],
                4_000_000_000,
            )?;

            let dl_len = OUT_TO_ACCEPT_OFF + l_cnt * 4;
            let mut raw = [0u8; OUT_TO_ACCEPT_OFF + GL_MB_DF16_MAX_LANES * 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_MB_OUT_TOK,
                &mut raw[..dl_len],
            )?;
            for li in 0..l_cnt {
                let base = li * DF_BLOCK_SIZE;
                for k in 0..DF_BLOCK_SIZE {
                    let off = (base + k) * 4;
                    out_all[base + k] = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
                }
                let aoff = OUT_TO_ACCEPT_OFF + li * 4;
                let acc = u32::from_le_bytes(raw[aoff..aoff + 4].try_into().unwrap()).clamp(1, 16);
                accepts[li] = acc as u8;
                let sid = sids[li];
                let pos = positions[li];
                self.active_slots[sid].pos = pos + acc;
                self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(16);
                self.inc_pen_tokens(
                    bar0,
                    bar1,
                    sid,
                    &out_all[base..base + (acc as usize)],
                )?;
            }
        } else {
            for li in 0..l_cnt {
                let sid = sids[li];
                let pos = positions[li];
                let s = self.active_slots[sid];
                let mut buf = [0u8; 108];
                buf[0..4].copy_from_slice(&pos.to_le_bytes());
                buf[4..8].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
                buf[8..12].copy_from_slice(&s.inv_temp.to_le_bytes());
                buf[16..24].copy_from_slice(&s.rng_seed.to_le_bytes());
                buf[92..96].copy_from_slice(&(sid as u32).to_le_bytes());
                buf[96..100].copy_from_slice(&pos.to_le_bytes());
                buf[104..108].copy_from_slice(&anchors[li].to_le_bytes());
                let cfg = s.encode_samp_cfg(self.pen_counts_va, sid);
                self.rt.upload_vram_dma_batch(
                    bar0,
                    bar1,
                    &[
                        (self.scratch_va + scratch::SCALARS, &buf),
                        (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
                    ],
                )?;
                total_dt += self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.g_df16_draft_only],
                    2_000_000_000,
                )?;
                let mut raw = [0u8; DF_BLOCK_SIZE * 4];
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    self.scratch_va + scratch::SCALAR_DRAFT_IDS,
                    &mut raw,
                )?;
                for k in 0..DF_BLOCK_SIZE {
                    lane_drafts[li][k] =
                        u32::from_le_bytes(raw[k * 4..k * 4 + 4].try_into().unwrap());
                }
            }

            let total_b = (l_cnt * DF_BLOCK_SIZE) as u32;
            let total_b_bytes = total_b.to_le_bytes();
            let mut tok_buf = [0u8; GL_MB_DF16_MAX_LANES * DF_BLOCK_SIZE * 4];
            let mut mb_meta = [0u8; 512];
            let mut lane_b_buf = [0u8; GL_MB_DF16_MAX_LANES * 4];
            for li in 0..l_cnt {
                let sid_u = sids[li] as u32;
                let base_pos = positions[li];
                lane_b_buf[li * 4..li * 4 + 4]
                    .copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
                for k in 0..DF_BLOCK_SIZE {
                    let idx = li * DF_BLOCK_SIZE + k;
                    tok_buf[idx * 4..idx * 4 + 4]
                        .copy_from_slice(&lane_drafts[li][k].to_le_bytes());
                    mb_meta[idx * 4..idx * 4 + 4].copy_from_slice(&sid_u.to_le_bytes());
                    mb_meta[256 + idx * 4..256 + idx * 4 + 4]
                        .copy_from_slice(&(base_pos + k as u32).to_le_bytes());
                }
            }
            self.rt.upload_vram_dma_batch(
                bar0,
                bar1,
                &[
                    (self.scratch_va + scratch::SCALAR_BATCH, &total_b_bytes),
                    (
                        self.scratch_va + scratch::SCALAR_MB_DRAFT_IDS,
                        &tok_buf[..(total_b as usize) * 4],
                    ),
                    (self.scratch_va + scratch::SCALAR_MB_VER_SLOTS, &mb_meta),
                    (self.scratch_va + scratch::SCALAR_MB_LANE_B, &lane_b_buf),
                ],
            )?;
            total_dt += self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[verify_slice],
                4_000_000_000,
            )?;

            for li in 0..l_cnt {
                let sid = sids[li];
                let pos = positions[li];
                let s = self.active_slots[sid];
                let mut buf = [0u8; 108];
                buf[0..4].copy_from_slice(&pos.to_le_bytes());
                buf[4..8].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
                buf[8..12].copy_from_slice(&s.inv_temp.to_le_bytes());
                buf[16..24].copy_from_slice(&s.rng_seed.to_le_bytes());
                buf[88..92].copy_from_slice(&(DF_BLOCK_SIZE as u32).to_le_bytes());
                buf[92..96].copy_from_slice(&(sid as u32).to_le_bytes());
                buf[96..100].copy_from_slice(&pos.to_le_bytes());
                buf[104..108].copy_from_slice(&anchors[li].to_le_bytes());

                let mut d_raw = [0u8; DF_BLOCK_SIZE * 4];
                for k in 0..DF_BLOCK_SIZE {
                    d_raw[k * 4..k * 4 + 4].copy_from_slice(&lane_drafts[li][k].to_le_bytes());
                }
                let cfg = s.encode_samp_cfg(self.pen_counts_va, sid);
                self.rt.upload_vram_dma_batch(
                    bar0,
                    bar1,
                    &[
                        (self.scratch_va + scratch::SCALARS, &buf),
                        (self.scratch_va + scratch::SCALAR_DRAFT_IDS, &d_raw),
                        (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
                    ],
                )?;

                if li == 0 {
                    total_dt += self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[self.g_df16_tail_commit],
                        2_000_000_000,
                    )?;
                } else {
                    total_dt += self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[self.g_mb_lane_copy[li - 1], self.g_df16_tail_commit],
                        2_000_000_000,
                    )?;
                }

                let mut res = [0u8; 80];
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    self.scratch_va + scratch::SCALAR_OUT_TOK,
                    &mut res,
                )?;
                for k in 0..DF_BLOCK_SIZE {
                    out_all[li * DF_BLOCK_SIZE + k] =
                        u32::from_le_bytes(res[k * 4..k * 4 + 4].try_into().unwrap());
                }
                let acc = u32::from_le_bytes(res[76..80].try_into().unwrap()).clamp(1, 16);
                accepts[li] = acc as u8;
                self.active_slots[sid].pos = pos + acc;
                self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(16);
                self.inc_pen_tokens(
                    bar0,
                    bar1,
                    sid,
                    &out_all[li * DF_BLOCK_SIZE..li * DF_BLOCK_SIZE + (acc as usize)],
                )?;
            }
        }

        Ok((accepts, out_all, total_dt))
    }

    pub fn step_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        batch: u32,
        draft_ids: &[u32; 15],
    ) -> Result<(u32, [u32; 16], [u32; 26], u64), ExecError> {
        let b = batch as usize;
        let eb = self.embed_bytes();
        let need_bytes = b.saturating_mul(eb);
        if self.recorded_qmds == 0
            || self.num_active_slots == 0
            || !(1..=16).contains(&b)
            || pairs_bytes.len() < need_bytes
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[0].pos;
        if pos.saturating_add(b as u32) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..need_bytes],
        )?;
        self.upload_single_scalars(bar0, bar1, 0, pos, b as u32, b as u32)?;
        let mut dt = self.rt.submit_slices_and_wait(bar0, bar1, &[self.g_verify16], 3_000_000_000)?;

        let mut raw = [0u8; 64];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw,
        )?;
        let mut target_toks = [0u32; 16];
        for i in 0..b {
            target_toks[i] = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let mut accept = 1usize;
        for i in 0..b.saturating_sub(1) {
            if target_toks[i] == draft_ids[i] {
                accept += 1;
            } else {
                break;
            }
        }
        self.active_slots[0].pos = pos + (accept as u32);
        self.active_slots[0].rng_seed = self.active_slots[0].rng_seed.wrapping_add(b as u64);
        self.inc_pen_tokens(bar0, bar1, 0, &target_toks[..accept])?;
        if self.df_enabled {
            dt += self.run_df_commit(bar0, bar1, 0, pos, accept as u32)?;
        }
        Ok((accept as u32, target_toks, [0u32; 26], dt))
    }

    pub fn step_multi_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        lane_slots: &[u32],
        _use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), ExecError> {
        let l = lane_slots.len();
        let eb = self.embed_bytes();
        let need_bytes = l.saturating_mul(eb);
        if self.recorded_qmds == 0
            || l == 0
            || l > MAX_BATCH_SLOTS
            || pairs_bytes.len() < need_bytes
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut seen_slots = 0u16;
        for &sid_u in lane_slots {
            let sid = sid_u as usize;
            if sid >= self.num_active_slots || (seen_slots & (1u16 << sid)) != 0 {
                return Err(ExecError::MissingStaticInfo);
            }
            seen_slots |= 1u16 << sid;
            if self.active_slots[sid].pos.saturating_add(1) > self.max_seq_len {
                return Err(ExecError::DmaOutOfMemory);
            }
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..need_bytes],
        )?;

        let mut s_ids = [0u32; 16];
        let mut s_pos = [0u32; 16];
        let mut s_invt = [0f32; 16];
        let mut s_seed = [0u64; 16];
        for (i, &sid_u) in lane_slots.iter().enumerate() {
            let sid = sid_u as usize;
            s_ids[i] = sid as u32;
            s_pos[i] = self.active_slots[sid].pos;
            s_invt[i] = self.active_slots[sid].inv_temp;
            s_seed[i] = self.active_slots[sid].rng_seed;
        }

        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_BATCH,
            &(l as u32).to_le_bytes(),
        )?;
        let mut meta = [0u8; 320]; // 128..448
        let mut samp_cfgs = [0u8; 16 * 32];
        for i in 0..16 {
            meta[i * 4..i * 4 + 4].copy_from_slice(&s_ids[i].to_le_bytes());
            meta[64 + i * 4..64 + i * 4 + 4].copy_from_slice(&s_pos[i].to_le_bytes());
            meta[128 + i * 4..128 + i * 4 + 4].copy_from_slice(&s_invt[i].to_le_bytes());
            meta[192 + i * 8..192 + i * 8 + 8].copy_from_slice(&s_seed[i].to_le_bytes());
        }
        for (i, &sid_u) in lane_slots.iter().enumerate() {
            let sid = sid_u as usize;
            let c = self.active_slots[sid].encode_samp_cfg(self.pen_counts_va, sid);
            samp_cfgs[i * 32..i * 32 + 32].copy_from_slice(&c);
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALAR_SLOT_IDS, &meta),
                (self.scratch_va + scratch::SCALAR_SLOT_SAMP_CFG, &samp_cfgs[..l * 32]),
            ],
        )?;

        let dt = self.rt.submit_slices_and_wait(bar0, bar1, &[self.g_mb_decode], 3_000_000_000)?;
        let mut raw = [0u8; MAX_BATCH_SLOTS * 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw,
        )?;
        let mut out = [0u32; MAX_BATCH_SLOTS];
        for (i, &sid_u) in lane_slots.iter().enumerate() {
            out[i] = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            let sid = sid_u as usize;
            self.active_slots[sid].pos += 1;
            self.active_slots[sid].rng_seed = self.active_slots[sid].rng_seed.wrapping_add(1);
            self.active_slots[sid].df_synced = false;
            self.inc_pen_tokens(bar0, bar1, sid, &[out[i]])?;
        }
        Ok((out, dt))
    }

    // -----------------------------------------------------------------------
    // Prefix cache save / restore (fast on-GPU DMA copy)
    // -----------------------------------------------------------------------

    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        if self.recorded_qmds == 0 {
            return (0, 0, 0, 0, 0, 0, 0);
        }
        (
            self.num_prefix_slots as u32,
            self.max_seq_len,
            GLOBAL_TOK_KV_BYTES as u32,
            self.max_seq_len,
            self.num_active_slots as u32,
            GL_MAX_BATCH as u32,
            self.max_seq_len,
        )
    }

    pub fn save_prefix_slot_from_active(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        active_slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        let ps = slot_id as usize;
        let asid = active_slot_id as usize;
        if self.recorded_qmds == 0 || ps >= self.num_prefix_slots || asid >= self.num_active_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[asid].pos;
        if pos == 0 || pos > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        let dst_swa = self.prefix_slots[ps].swa_va;
        let dst_glb = self.prefix_slots[ps].global_va;
        let dst_df = self.prefix_slots[ps].df_ring_va;
        let src_swa = self.swa_slots_va + (asid as u64) * SWA_SLOT_KV_BYTES;
        let src_glb = self.global_slots_va + (asid as u64) * self.global_slot_bytes;

        let t0 = chaos::time::now_ns();
        let mut ops = [(0u64, 0u64, 0u64); 16];
        let mut n_ops = 0usize;
        ops[n_ops] = (dst_swa, src_swa, SWA_SLOT_KV_BYTES);
        n_ops += 1;
        let used_layer_bytes =
            ((pos as u64) * (GLOBAL_KV_ROW_BYTES as u64)).min(self.global_layer_bytes);
        if used_layer_bytes > 0 {
            for g in 0..NUM_GLOBAL_LAYERS {
                let loff = (g as u64) * self.global_layer_bytes;
                ops[n_ops] = (dst_glb + loff, src_glb + loff, used_layer_bytes);
                n_ops += 1;
            }
        }
        let save_df = self.df_enabled && dst_df != 0 && self.active_slots[asid].df_synced;
        if save_df {
            let src_df = self.df_ring_va + (asid as u64) * DF_RING_SLOT_BYTES;
            ops[n_ops] = (dst_df, src_df, DF_RING_SLOT_BYTES);
            n_ops += 1;
        }
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        self.prefix_slots[ps].saved_pos = pos;
        self.prefix_slots[ps].valid = true;
        self.prefix_slots[ps].has_df_ring = save_df;
        Ok((pos, chaos::time::now_ns().saturating_sub(t0)))
    }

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

    #[allow(clippy::too_many_arguments)]
    pub fn restore_prefix_to_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        active_slot_id: u32,
        cache_slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        _req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        let ps = cache_slot_id as usize;
        let asid = active_slot_id as usize;
        if self.recorded_qmds == 0
            || ps >= self.num_prefix_slots
            || asid >= self.num_active_slots
            || !self.prefix_slots[ps].valid
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.prefix_slots[ps].saved_pos;
        let src_swa = self.prefix_slots[ps].swa_va;
        let src_glb = self.prefix_slots[ps].global_va;
        let src_df = self.prefix_slots[ps].df_ring_va;
        let dst_swa = self.swa_slots_va + (asid as u64) * SWA_SLOT_KV_BYTES;
        let dst_glb = self.global_slots_va + (asid as u64) * self.global_slot_bytes;

        let t0 = chaos::time::now_ns();
        let mut ops = [(0u64, 0u64, 0u64); 16];
        let mut n_ops = 0usize;
        ops[n_ops] = (dst_swa, src_swa, SWA_SLOT_KV_BYTES);
        n_ops += 1;
        let used_layer_bytes =
            ((pos as u64) * (GLOBAL_KV_ROW_BYTES as u64)).min(self.global_layer_bytes);
        if used_layer_bytes > 0 {
            for g in 0..NUM_GLOBAL_LAYERS {
                let loff = (g as u64) * self.global_layer_bytes;
                ops[n_ops] = (dst_glb + loff, src_glb + loff, used_layer_bytes);
                n_ops += 1;
            }
        }
        let restore_df = self.df_enabled && src_df != 0 && self.prefix_slots[ps].has_df_ring;
        if restore_df {
            let dst_df = self.df_ring_va + (asid as u64) * DF_RING_SLOT_BYTES;
            ops[n_ops] = (dst_df, src_df, DF_RING_SLOT_BYTES);
            n_ops += 1;
        }
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        if restore_df && asid == 0 {
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_CTX_LEN,
                &pos.to_le_bytes(),
            )?;
        }
        self.active_slots[asid] = GlActiveSlot {
            pos,
            inv_temp: if sampling.temperature > 1e-6 {
                1.0 / sampling.temperature
            } else {
                0.0
            },
            rng_seed: if seed == 0 { 1 } else { seed },
            df_synced: !self.df_enabled || restore_df,
            sampling,
        };
        self.zero_pen_slot(bar0, bar1, asid)?;
        Ok((pos, chaos::time::now_ns().saturating_sub(t0)))
    }

    pub fn evict_prefix_slot(&mut self, slot_id: u32) -> Result<u32, ExecError> {
        let ps = slot_id as usize;
        if ps >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let was = u32::from(self.prefix_slots[ps].valid);
        self.prefix_slots[ps].valid = false;
        self.prefix_slots[ps].saved_pos = 0;
        self.prefix_slots[ps].has_df_ring = false;
        Ok(was)
    }

    fn prefix_slot_regions(&self, slot: GlPrefixSlot) -> ([(u64, u64); 16], usize, u64) {
        let mut regions = [(0u64, 0u64); 16];
        let mut n = 0usize;
        let mut total = 0u64;
        regions[n] = (slot.swa_va, SWA_SLOT_KV_BYTES);
        n += 1;
        total += SWA_SLOT_KV_BYTES;
        let used_layer_bytes = ((slot.saved_pos as u64) * (GLOBAL_KV_ROW_BYTES as u64))
            .min(self.global_layer_bytes);
        if used_layer_bytes > 0 {
            for g in 0..NUM_GLOBAL_LAYERS {
                let loff = (g as u64) * self.global_layer_bytes;
                regions[n] = (slot.global_va + loff, used_layer_bytes);
                n += 1;
                total += used_layer_bytes;
            }
        }
        if slot.has_df_ring && self.df_enabled && slot.df_ring_va != 0 {
            regions[n] = (slot.df_ring_va, DF_RING_SLOT_BYTES);
            n += 1;
            total += DF_RING_SLOT_BYTES;
        }
        (regions, n, total)
    }

    pub fn export_prefix_meta(&self, slot_id: u32) -> Result<(u32, bool, u64), ExecError> {
        let ps = slot_id as usize;
        if self.header.is_none() || ps >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[ps];
        if !slot.valid || slot.saved_pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let (_, _, total_bytes) = self.prefix_slot_regions(slot);
        Ok((slot.saved_pos, slot.has_df_ring, total_bytes))
    }

    pub fn export_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        let ps = slot_id as usize;
        let (_, _, total_bytes) = self.export_prefix_meta(slot_id)?;
        let chunk_len = dst_buf.len() as u64;
        if chunk_len == 0
            || chunk_len > 8 * 1024 * 1024
            || byte_offset.checked_add(chunk_len).is_none_or(|e| e > total_bytes)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[ps];
        let (regions, n_regions, _) = self.prefix_slot_regions(slot);
        let byte_end = byte_offset + chunk_len;
        let t0 = chaos::time::now_ns();
        let mut cursor = 0u64;
        for &(va, len) in &regions[..n_regions] {
            if len == 0 {
                continue;
            }
            let ov_s = cursor.max(byte_offset);
            let ov_e = (cursor + len).min(byte_end);
            if ov_s < ov_e {
                let lo = (ov_s - byte_offset) as usize;
                let hi = (ov_e - byte_offset) as usize;
                self.rt
                    .download_vram_dma(bar0, bar1, va + (ov_s - cursor), &mut dst_buf[lo..hi])?;
            }
            cursor += len;
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        Ok((dst_buf.len() as u32, dt_ns))
    }

    pub fn import_prefix_begin(
        &mut self,
        slot_id: u32,
        saved_pos: u32,
        use_t1: bool,
    ) -> Result<(u64, u32), ExecError> {
        let ps = slot_id as usize;
        if self.header.is_none()
            || ps >= self.num_prefix_slots
            || saved_pos == 0
            || saved_pos > self.max_seq_len
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let has_df_ring = use_t1 && self.df_enabled && self.prefix_slots[ps].df_ring_va != 0;
        self.prefix_slots[ps].saved_pos = saved_pos;
        self.prefix_slots[ps].has_df_ring = has_df_ring;
        self.prefix_slots[ps].valid = false;
        let (_, _, total_bytes) = self.prefix_slot_regions(self.prefix_slots[ps]);
        Ok((total_bytes, 0))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn import_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        src_buf: &[u8],
        is_final: bool,
    ) -> Result<(u32, u64), ExecError> {
        let ps = slot_id as usize;
        if self.header.is_none() || ps >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[ps];
        if slot.valid || slot.saved_pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let (regions, n_regions, total_bytes) = self.prefix_slot_regions(slot);
        let chunk_len = src_buf.len() as u64;
        if chunk_len == 0
            || chunk_len > 8 * 1024 * 1024
            || byte_offset.checked_add(chunk_len).is_none_or(|e| e > total_bytes)
            || (is_final && byte_offset + chunk_len != total_bytes)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let byte_end = byte_offset + chunk_len;
        let t0 = chaos::time::now_ns();
        let mut cursor = 0u64;
        for &(va, len) in &regions[..n_regions] {
            if len == 0 {
                continue;
            }
            let ov_s = cursor.max(byte_offset);
            let ov_e = (cursor + len).min(byte_end);
            if ov_s < ov_e {
                let lo = (ov_s - byte_offset) as usize;
                let hi = (ov_e - byte_offset) as usize;
                self.rt
                    .upload_vram_dma(bar0, bar1, va + (ov_s - cursor), &src_buf[lo..hi])?;
            }
            cursor += len;
        }
        if is_final {
            self.prefix_slots[ps].valid = true;
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        Ok((src_buf.len() as u32, dt_ns))
    }

}
