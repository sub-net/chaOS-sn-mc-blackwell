//! Runtime step execution, speculative decoding, and continuous batching for [`NemoChonkEngine`].

use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::GraphSlice;
use chaos::kprintln;
use chaos::pci::MmioRegion;
use inference::nemochonk::{
    DF_BLOCK_SIZE, DRIFTGUARD_MASK_BYTES, DSA_TOKEN_ALL_LAYERS_BYTES, GDP_TOTAL_STATE_BYTES, MTP_WIN_SLOT_BYTES, NC_MAX_ACTIVE_SLOTS, NC_MAX_VERIFY_BATCH, NcDriftGuardCfg, VOCAB_SIZE, scratch,
};
use inference::ipc::{
    MAX_BATCH_SLOTS, SamplingParams,
};

use super::{
    NemoChonkEngine, MAX_NC_PREFIX_SLOTS, MTP_H_BYTES, MTP_H_SLOT_STRIDE, NC_DF_SLOTS, NC_MTP_SLOTS, NcActiveSlot,
};

impl NemoChonkEngine {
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
            .upload_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_PEN_MODE, &hdr)?;
        let _ = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.pen_update_slice], 500_000_000)?;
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
                self.scratch_va + scratch::SCALAR_PEN_MODE,
                &pkt[..16 + chunk.len() * 4],
            )?;
            let _ = self
                .rt
                .submit_slices_and_wait(bar0, bar1, &[self.pen_update_slice], 500_000_000)?;
        }
        Ok(())
    }

    pub(super) fn write_solo_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: usize,
        pos: u32,
        batch: u32,
    ) -> Result<(), ExecError> {
        let slot = self.active_slots[slot_id];
        let mut pkt = [0u8; (scratch::SCALAR_MTP_MODE as usize) + 4];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&batch.to_le_bytes());
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&slot.inv_temp.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&slot.rng_seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        let score_stride = pos
            .saturating_add(batch)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&(slot_id as u32).to_le_bytes());
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, slot_id);
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
            ],
        )
    }

    #[inline]
    pub(super) fn active_mtp_dsa_va(&self, sid: usize) -> u64 {
        self.mtp_dsa_va + (sid as u64) * MTP_WIN_SLOT_BYTES
    }

    #[inline]
    pub(super) fn active_mtp_h_va(&self, sid: usize) -> u64 {
        self.prefix_mtp_h_va + ((MAX_NC_PREFIX_SLOTS + sid) as u64) * MTP_H_SLOT_STRIDE
    }

    pub(super) fn write_mtp_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        mtp_pos: u32,
        batch: u32,
        mode: u32,
    ) -> Result<(), ExecError> {
        let slot_idx = (slot_id as usize).min(NC_MAX_ACTIVE_SLOTS - 1);
        let slot = self.active_slots[slot_idx];
        let mut pkt = [0u8; (scratch::SCALAR_MTP_MODE as usize) + 4];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&mtp_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&batch.to_le_bytes());
        // Zero Entropy Spec (ZE): draft shares exact target (inv_temp, rng_seed, pos+1)
        let inv_t = if mode <= 1 { slot.inv_temp } else { 0.0f32 };
        let seed = if mode <= 1 { slot.rng_seed } else { 1u64 };
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&inv_t.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&self.max_seq_len.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&slot_id.to_le_bytes());
        pkt[scratch::SCALAR_MTP_POS as usize..scratch::SCALAR_MTP_POS as usize + 4]
            .copy_from_slice(&mtp_pos.to_le_bytes());
        pkt[scratch::SCALAR_MTP_MODE as usize..scratch::SCALAR_MTP_MODE as usize + 4]
            .copy_from_slice(&mode.to_le_bytes());
        let pos_p1 = mtp_pos.saturating_add(1).to_le_bytes();
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, slot_idx);
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_MTP_POS_PLUS1, &pos_p1),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfg),
            ],
        )
    }

    pub(super) fn write_mb_ver_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        depth: usize,
    ) -> Result<(), ExecError> {
        let l_cnt = lane_slots.len();
        let total = (l_cnt * depth) as u32;
        let mut pkt = [0u8; (scratch::SCALAR_SLOT_SEED as usize) + 16 * 8];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&total.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&total.to_le_bytes());
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&self.max_seq_len.to_le_bytes());
        let id_base = scratch::SCALAR_SLOT_IDS as usize;
        let pos_base = scratch::SCALAR_SLOT_POS as usize;
        let inv_base = scratch::SCALAR_SLOT_INV_TEMP as usize;
        let seed_base = scratch::SCALAR_SLOT_SEED as usize;
        let mut anc_mask = 0u32;
        for (li, &sid) in lane_slots.iter().enumerate() {
            anc_mask |= 1u32 << (li * depth);
            let st = self.active_slots[sid as usize];
            let cfg = st.encode_samp_cfg(self.pen_counts_va, sid as usize);
            for r in 0..depth {
                let row = li * depth + r;
                pkt[id_base + row * 4..id_base + row * 4 + 4].copy_from_slice(&sid.to_le_bytes());
                pkt[pos_base + row * 4..pos_base + row * 4 + 4]
                    .copy_from_slice(&(st.pos + r as u32).to_le_bytes());
                pkt[inv_base + row * 4..inv_base + row * 4 + 4]
                    .copy_from_slice(&st.inv_temp.to_le_bytes());
                pkt[seed_base + row * 8..seed_base + row * 8 + 8]
                    .copy_from_slice(&st.rng_seed.to_le_bytes());
                cfgs[row * 32..row * 32 + 32].copy_from_slice(&cfg);
            }
        }
        let anc_bytes = anc_mask.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_MB_ANCHOR_MASK, &anc_bytes),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(total as usize) * 32],
                ),
            ],
        )
    }

    pub(super) fn write_mb_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
    ) -> Result<(), ExecError> {
        let b = lane_slots.len() as u32;
        let mut pkt = [0u8; (scratch::SCALAR_SLOT_SEED as usize) + 16 * 8];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&b.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&b.to_le_bytes());
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&self.max_seq_len.to_le_bytes());
        let id_base = scratch::SCALAR_SLOT_IDS as usize;
        let pos_base = scratch::SCALAR_SLOT_POS as usize;
        let inv_base = scratch::SCALAR_SLOT_INV_TEMP as usize;
        let seed_base = scratch::SCALAR_SLOT_SEED as usize;
        for (r, &sid) in lane_slots.iter().enumerate() {
            let st = self.active_slots[sid as usize];
            let cfg = st.encode_samp_cfg(self.pen_counts_va, sid as usize);
            pkt[id_base + r * 4..id_base + r * 4 + 4].copy_from_slice(&sid.to_le_bytes());
            pkt[pos_base + r * 4..pos_base + r * 4 + 4].copy_from_slice(&st.pos.to_le_bytes());
            pkt[inv_base + r * 4..inv_base + r * 4 + 4]
                .copy_from_slice(&st.inv_temp.to_le_bytes());
            pkt[seed_base + r * 8..seed_base + r * 8 + 8]
                .copy_from_slice(&st.rng_seed.to_le_bytes());
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(b as usize) * 32],
                ),
            ],
        )
    }

    pub(super) fn write_ver_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        start_pos: u32,
        batch: u32,
    ) -> Result<(), ExecError> {
        let st = self.active_slots[0];
        let cfg = st.encode_samp_cfg(self.pen_counts_va, 0);
        let mut pkt = [0u8; (scratch::SCALAR_SLOT_SEED as usize) + 16 * 8];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&start_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&batch.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&batch.to_le_bytes());
        let score_stride = start_pos
            .saturating_add(batch)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        let pos_base = scratch::SCALAR_SLOT_POS as usize;
        let inv_base = scratch::SCALAR_SLOT_INV_TEMP as usize;
        let seed_base = scratch::SCALAR_SLOT_SEED as usize;
        for r in 0..(batch as usize) {
            pkt[pos_base + r * 4..pos_base + r * 4 + 4]
                .copy_from_slice(&(start_pos + r as u32).to_le_bytes());
            pkt[inv_base + r * 4..inv_base + r * 4 + 4]
                .copy_from_slice(&st.inv_temp.to_le_bytes());
            pkt[seed_base + r * 8..seed_base + r * 8 + 8]
                .copy_from_slice(&st.rng_seed.to_le_bytes());
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(batch as usize) * 32],
                ),
            ],
        )
    }

    fn check_tok(&mut self, slot_id: usize, raw: u32) -> u32 {
        if (raw & 0x8000_0000) != 0 {
            self.gpu_fault_count = self.gpu_fault_count.saturating_add(1);
            if self.gpu_fault_count <= 16 || (self.gpu_fault_count & 0xFF) == 0 {
                kprintln!(
                    "[fault] [nc] GPU non-finite logit sentinel slot={} pos={} raw=0x{:08x} total={}",
                    slot_id,
                    self.active_slots[slot_id].pos,
                    raw,
                    self.gpu_fault_count
                );
            }
            raw & 0x7FFF_FFFF
        } else {
            raw
        }
    }

    fn read_sampled_tok(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: usize,
    ) -> Result<u32, ExecError> {
        let mut raw = [0u8; 4];
        self.rt
            .download_vram_dma(bar0, bar1, self.scratch_va + scratch::SCALAR_OUT_TOK, &mut raw)?;
        Ok(self.check_tok(slot_id, u32::from_le_bytes(raw)))
    }

    fn exec_slot_batch_in_embed(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: usize,
        batch: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        let pos = self.active_slots[slot_id].pos;
        self.write_solo_scalars(bar0, bar1, slot_id, pos, batch)?;
        let body = if batch == 1 {
            self.decode_body
        } else {
            self.prefill_body
        };
        let mut dt_ns = if want_sample {
            self.rt
                .submit_slices_and_wait(bar0, bar1, &[body, self.lm_head_sample], 4_000_000_000)?
        } else {
            self.rt
                .submit_slices_and_wait(bar0, bar1, &[body], 4_000_000_000)?
        };
        let tok = if want_sample {
            self.read_sampled_tok(bar0, bar1, slot_id)?
        } else {
            0
        };
        if self.df_enabled
            && slot_id < NC_DF_SLOTS
            && (pos == 0 || self.active_slots[slot_id].df_synced)
        {
            // SCALAR_POS, SCALAR_BATCH, SCALAR_ACTIVE_SLOT are still live from `body`!
            let df_slice = if batch <= (NC_MAX_VERIFY_BATCH as u32) {
                self.df_commit_ver_slice
            } else {
                self.df_commit_pf_slice
            };
            dt_ns = dt_ns.saturating_add(self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[df_slice],
                4_000_000_000,
            )?);
            self.active_slots[slot_id].df_synced = true;
        }
        if self.mtp_enabled && slot_id < NC_MTP_SLOTS {
            let h_slot_va = self.active_mtp_h_va(slot_id);
            if pos == 0 {
                if batch >= 2 {
                    self.write_mtp_scalars(bar0, bar1, slot_id as u32, 0, batch - 1, 3)?;
                    dt_ns = dt_ns.saturating_add(self.rt.submit_slices_and_wait(
                        bar0,
                        bar1,
                        &[self.mtp_sync_body],
                        4_000_000_000,
                    )?);
                }
            } else {
                self.rt.copy_vram_dma_batch(
                    bar0,
                    bar1,
                    &[(self.scratch_va + scratch::MTP_H_LAST, h_slot_va, MTP_H_BYTES)],
                )?;
                self.write_mtp_scalars(bar0, bar1, slot_id as u32, pos - 1, batch, 2)?;
                dt_ns = dt_ns.saturating_add(self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.mtp_sync_body],
                    4_000_000_000,
                )?);
            }
            let src_last = self.scratch_va + scratch::H_RAW_BUF + ((batch - 1) as u64) * MTP_H_BYTES;
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[
                    (h_slot_va, src_last, MTP_H_BYTES),
                    (self.scratch_va + scratch::MTP_H_LAST, src_last, MTP_H_BYTES),
                ],
            )?;
            self.active_slots[slot_id].mtp_synced = true;
        }
        self.active_slots[slot_id].pos = pos.saturating_add(batch);
        if want_sample {
            self.inc_pen_tokens(bar0, bar1, slot_id, &[tok])?;
        }
        Ok((tok, dt_ns))
    }

    pub fn step_draft(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        step_idx: u32,
        embed_bf16: &[u8],
    ) -> Result<([u32; 7], [u8; 7], u64), ExecError> {
        let eb = self.embed_bytes();
        if !self.graph_ready
            || !self.mtp_enabled
            || self.active_slots[0].pos == 0
            || embed_bf16.len() < eb
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let mtp_pos = (self.active_slots[0].pos - 1).saturating_add(step_idx);
        if mtp_pos >= self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::MTP_EMBED_IN,
            &embed_bf16[..eb],
        )?;
        let mode = if step_idx == 0 { 1u32 } else { 0u32 };
        if step_idx == 0 {
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(
                    self.scratch_va + scratch::MTP_H_LAST,
                    self.active_mtp_h_va(0),
                    MTP_H_BYTES,
                )],
            )?;
        }
        self.write_mtp_scalars(bar0, bar1, 0, mtp_pos, 1, mode)?;
        let dt_ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.mtp_draft_body, self.lm_head_sample_mtp],
            4_000_000_000,
        )?;
        let tok = self.read_sampled_tok(bar0, bar1, 0)?;
        let mut ids = [0u32; 7];
        ids[0] = tok;
        Ok((ids, [0u8; 7], dt_ns))
    }

    pub(super) fn build_spec_chain(&self, depth: u32, out: &mut [GraphSlice; 28]) -> usize {
        let di = match depth {
            8 => 3,
            6 => 2,
            4 => 1,
            _ => 0,
        };
        let mut n = 0usize;
        out[n] = self.mtp_prep0;
        n += 1;
        let cont_steps = (depth as usize).saturating_sub(2);
        for s_idx in 0..cont_steps {
            out[n] = self.mtp_draft_body;
            out[n + 1] = self.lm_head_sample_mtp;
            out[n + 2] = self.mtp_prep_cont[s_idx];
            n += 3;
        }
        out[n] = self.mtp_draft_body;
        out[n + 1] = self.lm_head_sample_mtp;
        out[n + 2] = self.mtp_prep_fin[di];
        n += 3;
        if depth <= 4 {
            out[n] = self.verify4_body;
            out[n + 1] = self.lm_head_sample_ver4;
        } else {
            out[n] = self.verify8_body;
            out[n + 1] = if self.lm_head_sample_ver8.pb_bytes != 0 {
                self.lm_head_sample_ver8
            } else if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
        }
        out[n + 2] = self.mtp_post_check[di];
        out[n + 3] = self.mtp_sync_small;
        out[n + 4] = self.mtp_post_commit;
        n + 5
    }

    pub(super) fn build_tree8_chain(&self, out: &mut [GraphSlice; 28]) -> usize {
        let head_mtp_mb = if self.lm_head_sample_mb_mtp.pb_bytes != 0 {
            self.lm_head_sample_mb_mtp
        } else {
            self.lm_head_sample_mb
        };
        let head_ver8 = if self.lm_head_sample_ver8.pb_bytes != 0 {
            self.lm_head_sample_ver8
        } else if self.num_active_slots >= 8 {
            self.lm_head_sample_mb
        } else {
            self.lm_head_sample_ver
        };
        out[0] = self.mtp_prep0;
        out[1] = self.mtp_draft_body;
        out[2] = self.lm_head_sample_mtp;
        out[3] = self.tree_ctrl[0];
        out[4] = self.mb_mtp_draft_body;
        out[5] = self.tree_head_prep[0];
        out[6] = head_mtp_mb;
        out[7] = self.tree_ctrl[1];
        out[8] = self.mb_mtp_draft_body;
        out[9] = self.tree_head_prep[1];
        out[10] = head_mtp_mb;
        out[11] = self.tree_ctrl[2];
        out[12] = self.verify8_body;
        out[13] = head_ver8;
        out[14] = self.mtp_post_check[3];
        out[15] = self.mtp_sync_small;
        out[16] = self.mtp_post_commit;
        17
    }

    pub(super) fn write_spec_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        start_pos: u32,
        anchor_tok: u32,
        depth: u32,
        span_lock: u32,
    ) -> Result<(), ExecError> {
        let slot = self.active_slots[0];
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, 0);
        let mut pkt = [0u8; (scratch::SCALAR_NEED_ROLLBACK as usize) + 4];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&start_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        // Zero Entropy Spec (arXiv:2612.25280): draft shares exact target (inv_temp, rng_seed, start_pos+d)!
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&slot.inv_temp.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&slot.rng_seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        let score_stride = start_pos
            .saturating_add(depth)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&0u32.to_le_bytes());
        let mtp_pos = start_pos.saturating_sub(1);
        pkt[scratch::SCALAR_MTP_POS as usize..scratch::SCALAR_MTP_POS as usize + 4]
            .copy_from_slice(&mtp_pos.to_le_bytes());
        pkt[scratch::SCALAR_MTP_MODE as usize..scratch::SCALAR_MTP_MODE as usize + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        for r in 0..(depth as usize) {
            let po = (scratch::SCALAR_SLOT_POS as usize) + r * 4;
            pkt[po..po + 4].copy_from_slice(&(start_pos + r as u32).to_le_bytes());
            let io = (scratch::SCALAR_SLOT_INV_TEMP as usize) + r * 4;
            pkt[io..io + 4].copy_from_slice(&slot.inv_temp.to_le_bytes());
            let so = (scratch::SCALAR_SLOT_SEED as usize) + r * 8;
            pkt[so..so + 8].copy_from_slice(&slot.rng_seed.to_le_bytes());
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
        }
        let d0 = scratch::SCALAR_DRAFT_IDS as usize;
        pkt[d0..d0 + 4].copy_from_slice(&anchor_tok.to_le_bytes());
        let pos_p1 = start_pos.to_le_bytes();
        let span_bytes = (span_lock & 1).to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_MTP_POS_PLUS1, &pos_p1),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(depth as usize) * 32],
                ),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &span_bytes),
            ],
        )
    }

    /// Single-submit fused N-step MTP draft + verify (`depth in {4, 6, 8}`) + on-GPU accept check
    /// + conditional GDP rollback + MTP KV sync + MTP_H_LAST commit (1 GPU submit, 0 host uploads!).
    pub fn step_nc_spec(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_tok: u32,
        depth_req: u32,
    ) -> Result<(u32, [u32; 8], u64), ExecError> {
        if !self.graph_ready || !self.mtp_enabled || !self.embed_uploaded || self.embed_va == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let span_lock = (depth_req >> 31) & 1;
        let depth_raw = depth_req & 0x7FFF_FFFF;
        let is_tree8 = depth_raw == 108 && self.tree_ctrl[0].pb_bytes != 0;
        let depth = if is_tree8 || depth_raw >= 8 {
            8u32
        } else if depth_raw >= 6 {
            6u32
        } else if depth_raw >= 4 {
            4u32
        } else {
            3u32
        };
        let start_pos = self.active_slots[0].pos;
        if start_pos == 0 || start_pos.saturating_add(depth) > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[(
                self.scratch_va + scratch::MTP_H_LAST,
                self.active_mtp_h_va(0),
                MTP_H_BYTES,
            )],
        )?;
        self.write_spec_scalars(bar0, bar1, start_pos, anchor_tok, depth, span_lock)?;
        let mut chain = [GraphSlice::default(); 28];
        let n_slices = if is_tree8 {
            self.build_tree8_chain(&mut chain)
        } else {
            self.build_spec_chain(depth, &mut chain)
        };
        let total_ns = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &chain[..n_slices], 4_000_000_000)?;
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[(
                self.active_mtp_h_va(0),
                self.scratch_va + scratch::MTP_H_LAST,
                MTP_H_BYTES,
            )],
        )?;
        let mut raw_toks = [0u8; 32];
        let mut raw_acc = [0u8; 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw_toks[..(depth as usize) * 4],
        )?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_ACCEPT,
            &mut raw_acc,
        )?;
        let accept = u32::from_le_bytes(raw_acc).clamp(1, depth);
        let mut out_toks = [0u32; 8];
        for r in 0..(depth as usize) {
            let v = u32::from_le_bytes(raw_toks[r * 4..r * 4 + 4].try_into().unwrap());
            out_toks[r] = if (r as u32) < accept {
                self.check_tok(0, v)
            } else {
                v & 0x7FFF_FFFF
            };
        }
        self.active_slots[0].pos = start_pos.saturating_add(accept);
        self.active_slots[0].mtp_synced = true;
        self.active_slots[0].df_synced = false;
        self.inc_pen_tokens(bar0, bar1, 0, &out_toks[..accept as usize])?;
        Ok((accept, out_toks, total_ns))
    }

    /// Single-submit lossless PLD/Suffix-Match direct verify (`2 <= draft_toks.len() <= 8`):
    /// parallel on-GPU EmbedLookup + target verify4/verify8 + on-GPU accept/GDP commit + MTP KV sync
    /// (zero host embedding uploads, zero MTP draft passes!).
    pub fn step_nc_pld(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        draft_toks: &[u32],
        span_lock: u32,
    ) -> Result<(u32, [u32; 8], u64), ExecError> {
        let depth = draft_toks.len() as u32;
        if !self.graph_ready
            || !self.mtp_enabled
            || !self.embed_uploaded
            || self.embed_va == 0
            || !(2..=8).contains(&depth)
            || self.pld_embed_stage8.pb_bytes == 0
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let start_pos = self.active_slots[0].pos;
        if start_pos == 0 || start_pos.saturating_add(depth) > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[(
                self.scratch_va + scratch::MTP_H_LAST,
                self.active_mtp_h_va(0),
                MTP_H_BYTES,
            )],
        )?;
        let slot = self.active_slots[0];
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, 0);
        let mut pkt = [0u8; (scratch::SCALAR_NEED_ROLLBACK as usize) + 4];
        let mut cfgs = [0u8; 8 * 32];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&start_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&depth.to_le_bytes());
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&slot.inv_temp.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&slot.rng_seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&depth.to_le_bytes());
        let score_stride = start_pos
            .saturating_add(depth)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&0u32.to_le_bytes());
        for r in 0..(depth as usize) {
            let po = (scratch::SCALAR_SLOT_POS as usize) + r * 4;
            pkt[po..po + 4].copy_from_slice(&(start_pos + r as u32).to_le_bytes());
            let io = (scratch::SCALAR_SLOT_INV_TEMP as usize) + r * 4;
            pkt[io..io + 4].copy_from_slice(&slot.inv_temp.to_le_bytes());
            let so = (scratch::SCALAR_SLOT_SEED as usize) + r * 8;
            pkt[so..so + 8].copy_from_slice(&slot.rng_seed.to_le_bytes());
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
            let doff = (scratch::SCALAR_DRAFT_IDS as usize) + r * 4;
            pkt[doff..doff + 4].copy_from_slice(&draft_toks[r].to_le_bytes());
        }
        let exec_d = depth.to_le_bytes();
        let mut lin_tree = [0u8; 64];
        for i in 0..8usize {
            let par: i32 = if i == 0 { -1 } else { (i - 1) as i32 };
            let anc: u32 = (1u32 << (i + 1)) - 1;
            lin_tree[i * 4..i * 4 + 4].copy_from_slice(&par.to_le_bytes());
            lin_tree[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&anc.to_le_bytes());
        }
        let span_bytes = (span_lock & 1).to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_EXEC_DEPTH, &exec_d),
                (self.scratch_va + scratch::SCALAR_TREE_PARENT, &lin_tree),
                (
                    self.scratch_va + scratch::SCALAR_SAMP_CFG,
                    &cfgs[..(depth as usize) * 32],
                ),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &span_bytes),
            ],
        )?;
        let (embed_sl, ver_body, ver_head) = if depth <= 4 {
            (
                self.pld_embed_stage4,
                self.verify4_body,
                self.lm_head_sample_ver4,
            )
        } else {
            let h8 = if self.lm_head_sample_ver8.pb_bytes != 0 {
                self.lm_head_sample_ver8
            } else if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
            (self.pld_embed_stage8, self.verify8_body, h8)
        };
        let total_ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[
                embed_sl,
                ver_body,
                ver_head,
                self.mtp_post_check[3],
                self.mtp_sync_small,
                self.mtp_post_commit,
            ],
            4_000_000_000,
        )?;
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[(
                self.active_mtp_h_va(0),
                self.scratch_va + scratch::MTP_H_LAST,
                MTP_H_BYTES,
            )],
        )?;
        let mut raw_toks = [0u8; 32];
        let mut raw_acc = [0u8; 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw_toks[..(depth as usize) * 4],
        )?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_ACCEPT,
            &mut raw_acc,
        )?;
        let accept = u32::from_le_bytes(raw_acc).clamp(1, depth);
        let mut out_toks = [0u32; 8];
        for r in 0..(depth as usize) {
            let v = u32::from_le_bytes(raw_toks[r * 4..r * 4 + 4].try_into().unwrap());
            out_toks[r] = if (r as u32) < accept {
                self.check_tok(0, v)
            } else {
                v & 0x7FFF_FFFF
            };
        }
        self.active_slots[0].pos = start_pos.saturating_add(accept);
        self.active_slots[0].mtp_synced = true;
        self.active_slots[0].df_synced = false;
        self.inc_pen_tokens(bar0, bar1, 0, &out_toks[..accept as usize])?;
        Ok((accept, out_toks, total_ns))
    }

    pub(super) fn write_df_scalars(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        start_pos: u32,
        anchor_tok: u32,
        verify_b: u32,
    ) -> Result<(), ExecError> {
        let slot = self.active_slots[0];
        let cfg = slot.encode_samp_cfg(self.pen_counts_va, 0);
        let mut pkt = [0u8; (scratch::SCALAR_SLOT_SEED as usize) + 16 * 8];
        let mut cfgs = [0u8; 16 * 32];
        pkt[scratch::SCALAR_POS as usize..scratch::SCALAR_POS as usize + 4]
            .copy_from_slice(&start_pos.to_le_bytes());
        pkt[scratch::SCALAR_BATCH as usize..scratch::SCALAR_BATCH as usize + 4]
            .copy_from_slice(&verify_b.to_le_bytes());
        pkt[scratch::SCALAR_INV_TEMP as usize..scratch::SCALAR_INV_TEMP as usize + 4]
            .copy_from_slice(&slot.inv_temp.to_le_bytes());
        pkt[scratch::SCALAR_SEED as usize..scratch::SCALAR_SEED as usize + 8]
            .copy_from_slice(&slot.rng_seed.to_le_bytes());
        pkt[scratch::SCALAR_SAMPLE_CNT as usize..scratch::SCALAR_SAMPLE_CNT as usize + 4]
            .copy_from_slice(&verify_b.to_le_bytes());
        let score_stride = start_pos
            .saturating_add(verify_b)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        pkt[scratch::SCALAR_SCORE_STRIDE as usize..scratch::SCALAR_SCORE_STRIDE as usize + 4]
            .copy_from_slice(&score_stride.to_le_bytes());
        pkt[scratch::SCALAR_ACTIVE_SLOT as usize..scratch::SCALAR_ACTIVE_SLOT as usize + 4]
            .copy_from_slice(&0u32.to_le_bytes());
        for r in 0..16usize {
            cfgs[r * 32..r * 32 + 32].copy_from_slice(&cfg);
        }
        for r in 0..(verify_b as usize) {
            let po = (scratch::SCALAR_SLOT_POS as usize) + r * 4;
            pkt[po..po + 4].copy_from_slice(&(start_pos + r as u32).to_le_bytes());
            let io = (scratch::SCALAR_SLOT_INV_TEMP as usize) + r * 4;
            pkt[io..io + 4].copy_from_slice(&slot.inv_temp.to_le_bytes());
            let so = (scratch::SCALAR_SLOT_SEED as usize) + r * 8;
            pkt[so..so + 8].copy_from_slice(&slot.rng_seed.to_le_bytes());
        }
        let mut df_ctl = [0u8; 8];
        df_ctl[0..4].copy_from_slice(&start_pos.to_le_bytes()); // SCALAR_DF_CTX_LEN
        df_ctl[4..8].copy_from_slice(&anchor_tok.to_le_bytes()); // SCALAR_DF_ANCHOR
        let vb_bytes = verify_b.to_le_bytes();
        // Reset linear tree metadata so `verify_body` never inherits stale `tree8` masks!
        let mut lin_tree = [0u8; 64];
        for i in 0..8usize {
            let par: i32 = if i == 0 { -1 } else { (i - 1) as i32 };
            let anc: u32 = (1u32 << (i + 1)) - 1;
            lin_tree[i * 4..i * 4 + 4].copy_from_slice(&par.to_le_bytes());
            lin_tree[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&anc.to_le_bytes());
        }
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALARS, &pkt),
                (self.scratch_va + scratch::SCALAR_EXEC_DEPTH, &vb_bytes),
                (self.scratch_va + scratch::SCALAR_TREE_PARENT, &lin_tree),
                (self.scratch_va + scratch::SCALAR_DF_CTX_LEN, &df_ctl),
                (self.scratch_va + scratch::SCALAR_DF_VERIFY_B, &vb_bytes),
                (self.scratch_va + scratch::SCALAR_SAMP_CFG, &cfgs),
            ],
        )
    }

    /// Single-submit fused DFlash-2 (`block_size=16`, configurable verify `B=2..=16`) on slot 0:
    /// 5L DFlash-2 draft + CandidateSelector walk + VRAM embed stage + 40-block target verify
    /// + on-GPU accept check + conditional GDP rollback + DFlash-2 FP8 KV ring commit.
    pub fn step_nc_df16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_tok: u32,
        verify_b_req: u32,
    ) -> Result<(u32, [u32; 16], u64), ExecError> {
        let use_dash = self.dash_enabled;
        if !self.graph_ready
            || (!use_dash && (!self.df_enabled || !self.active_slots[0].df_synced))
            || (use_dash
                && self.dash_dmtp_enabled
                && (!self.mtp_enabled || !self.active_slots[0].mtp_synced))
            || !self.embed_uploaded
            || self.embed_va == 0
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let verify_b = verify_b_req.clamp(2, DF_BLOCK_SIZE as u32);
        let start_pos = self.active_slots[0].pos;
        if start_pos == 0 || start_pos.saturating_add(verify_b) > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut dmtp_ns = 0u64;
        let mut dmtp_t1: Option<u32> = None;
        let run_dmtp = use_dash && self.dash_dmtp_enabled && self.mtp_enabled;
        if run_dmtp {
            // Load slot 0's live MTP_H_LAST before Stage A DMTP (matches step_nc_spec)
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(
                    self.scratch_va + scratch::MTP_H_LAST,
                    self.active_mtp_h_va(0),
                    MTP_H_BYTES,
                )],
            )?;
            // DMTP Stage A: 1-step native Windowed-MTP -> T1 + pre-logit h_mtp in MTP_H_CUR
            self.write_mtp_scalars(bar0, bar1, 0, start_pos.saturating_sub(1), 1, 1)?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DRAFT_IDS,
                &anchor_tok.to_le_bytes(),
            )?;
            dmtp_ns = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_prep0, self.mtp_draft_body, self.lm_head_sample_mtp],
                2_000_000_000,
            )?;
            let mut t1_raw = [0u8; 4];
            self.rt.download_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_OUT_TOK,
                &mut t1_raw,
            )?;
            dmtp_t1 = Some(u32::from_le_bytes(t1_raw) & 0x7FFF_FFFF);
        }
        self.write_df_scalars(bar0, bar1, start_pos, anchor_tok, verify_b)?;
        if let Some(t1) = dmtp_t1 {
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DF_DRAFT_IDS + 4,
                &t1.to_le_bytes(),
            )?;
        }
        let step_ns = if use_dash {
            // Zero drafter KV cache -> skip df_commit_ver_slice!
            self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[
                    self.dash_draft_slice,
                    self.verify_body,
                    self.lm_head_sample_ver,
                    self.df_post_slice,
                ],
                4_000_000_000,
            )?
        } else {
            self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[
                    self.df_draft_slice,
                    self.verify_body,
                    self.lm_head_sample_ver,
                    self.df_post_slice,
                    self.df_commit_ver_slice,
                ],
                4_000_000_000,
            )?
        };
        let total_ns = dmtp_ns.saturating_add(step_ns);
        let mut raw_toks = [0u8; 64];
        let mut raw_acc = [0u8; 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw_toks[..(verify_b as usize) * 4],
        )?;
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_DF_ACCEPT,
            &mut raw_acc,
        )?;
        let accept = u32::from_le_bytes(raw_acc).clamp(1, verify_b);
        let mut sync_ns = 0u64;
        if run_dmtp {
            // Keep Windowed-MTP KV ring + active_mtp_h_va(0) synced across continuous DMTP rounds
            self.write_mtp_scalars(bar0, bar1, 0, start_pos.saturating_sub(1), accept, 2)?;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_ACCEPT,
                &accept.to_le_bytes(),
            )?;
            let sync_slice = if accept <= 8 {
                self.mtp_sync_small
            } else {
                self.mtp_sync_body
            };
            sync_ns = self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[sync_slice, self.mtp_post_commit],
                2_000_000_000,
            )?;
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(
                    self.active_mtp_h_va(0),
                    self.scratch_va + scratch::MTP_H_LAST,
                    MTP_H_BYTES,
                )],
            )?;
        }
        let total_ns = total_ns.saturating_add(sync_ns);
        let mut out_toks = [0u32; 16];
        for r in 0..(verify_b as usize) {
            let v = u32::from_le_bytes(raw_toks[r * 4..r * 4 + 4].try_into().unwrap());
            out_toks[r] = if (r as u32) < accept {
                self.check_tok(0, v)
            } else {
                v & 0x7FFF_FFFF
            };
        }
        self.active_slots[0].pos = start_pos.saturating_add(accept);
        self.active_slots[0].rng_seed = self.active_slots[0].rng_seed.wrapping_add(verify_b as u64);
        self.active_slots[0].df_synced = !use_dash;
        self.active_slots[0].mtp_synced = run_dmtp;
        self.inc_pen_tokens(bar0, bar1, 0, &out_toks[..accept as usize])?;
        Ok((accept, out_toks, total_ns))
    }

    /// Multi-slot depth-4 MTP speculative decoding (`2 <= L <= 4` slots in `0..NC_MTP_SLOTS`).
    /// Drafts 3 steps per lane sharing ONE `lm_head_sample_mb` per step, verifies all 8 tokens
    /// in ONE `mb_verify_body + head_ver8` pass, commits Twig GDP factors for both lanes in ONE
    /// launch, and syncs both lanes' MTP KV rings in ONE GPU-chained post-verify submit (0 DMA copies!).
    /// Runtime LuckySpec CoPrune configuration (`0` = exact K=10; `k_min | (resid<<8) | (use_anc<<16)`).
    pub(super) fn default_dg_state_bytes() -> [u8; 128] {
        let mut st = [0u8; 128];
        // ledger[0..8] = 0.0, consec[0..8] = 0, rar[0..8] = 0.65, zero_streak[0..8] = 0
        for s in 0..8usize {
            st[64 + s * 4..68 + s * 4].copy_from_slice(&0.65f32.to_le_bytes());
        }
        st
    }

    pub(super) fn reset_dg_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sid: usize,
    ) -> Result<(), ExecError> {
        if sid >= 8 {
            return Ok(());
        }
        let off = (sid as u64) * 4;
        let zero_f = 0.0f32.to_le_bytes();
        let zero_u = 0u32.to_le_bytes();
        let init_rar = 0.65f32.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALAR_DG_LEDGER + off, &zero_f),
                (self.scratch_va + scratch::SCALAR_DG_CONSEC + off, &zero_u),
                (self.scratch_va + scratch::SCALAR_DG_RAR + off, &init_rar),
                (self.scratch_va + scratch::SCALAR_DG_ZERO_STREAK + off, &zero_u),
            ],
        )
    }

    /// Configure opt-in DriftGuard (`arXiv:2612.19204`) + AdaptiveSpec (`arXiv:2609.02897`),
    /// optionally uploading the 32 KiB protected-token bitmask (`262,144` bits) once at boot.
    pub fn set_driftguard_cfg(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        cfg_raw: &[u8; 40],
        mask_opt: Option<&[u8]>,
    ) -> Result<u32, ExecError> {
        if !self.graph_ready || self.driftguard_mask_va == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        if let Some(mask) = mask_opt {
            if mask.len() != DRIFTGUARD_MASK_BYTES {
                return Err(ExecError::MissingStaticInfo);
            }
            self.rt
                .upload_vram_dma(bar0, bar1, self.driftguard_mask_va, mask)?;
        }
        let cfg = NcDriftGuardCfg::from_ipc_bytes(cfg_raw, self.driftguard_mask_va);
        let cfg_bytes = cfg.to_gpu_bytes();
        let st_bytes = Self::default_dg_state_bytes();
        let zero_lock = 0u32.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALAR_DG_CFG, &cfg_bytes),
                (self.scratch_va + scratch::SCALAR_DG_STATE, &st_bytes),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &zero_lock),
            ],
        )?;
        Ok(cfg.flags)
    }

    pub fn set_coprune_cfg(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        cfg: u32,
        accept_probs: Option<&[u8; 32]>,
    ) -> Result<(), ExecError> {
        if !self.graph_ready {
            return Err(ExecError::MissingStaticInfo);
        }
        let zeros = [0u8; 32];
        let p_bytes: &[u8] = match accept_probs {
            Some(p) => p,
            None => &zeros,
        };
        let cfg_bytes = cfg.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.scratch_va + scratch::SCALAR_COPRUNE_CFG, &cfg_bytes),
                (self.scratch_va + scratch::SCALAR_ACCEPT_PROB, p_bytes),
            ],
        )
    }

    /// Upload a chunk of the 262K Q2 permutation (`q2_perm[262144]`), optionally repack Q2 in-place
    /// (`commit == 2`, ~8 ms) and set the lossless FR-Spec draft tile cap (`draft_tiles <= 8192`).
    pub fn set_frspec_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u64,
        data: &[u8],
        draft_tiles: u32,
        commit: u32,
    ) -> Result<u64, ExecError> {
        if !self.graph_ready || self.lm_head_q2_perm_va == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let max_bytes = (VOCAB_SIZE as u64) * 4;
        if !data.is_empty() {
            if byte_off.saturating_add(data.len() as u64) > max_bytes {
                return Err(ExecError::MissingStaticInfo);
            }
            self.rt.upload_vram_dma(bar0, bar1, self.lm_head_q2_perm_va + byte_off, data)?;
        }
        let mut repack_ns = 0u64;
        if commit != 0 {
            if commit >= 2 && self.lm_head_q2_repack.pb_bytes != 0 {
                repack_ns = self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.lm_head_q2_repack],
                    4_000_000_000,
                )?;
            }
            let max_tiles = (VOCAB_SIZE / 32) as u32;
            let clamped = if draft_tiles == 0 || draft_tiles > max_tiles {
                max_tiles
            } else {
                draft_tiles.max(64)
            };
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::SCALAR_DRAFT_Q2_TILES,
                &clamped.to_le_bytes(),
            )?;
        }
        Ok(repack_ns)
    }

    pub fn step_nc_mb_spec4(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        anchors: &[u32],
        depth_req: usize,
        lane_span_mask: u32,
    ) -> Result<([u8; MAX_BATCH_SLOTS], [u32; 32], u64), ExecError> {
        let l_cnt = lane_slots.len();
        if !self.graph_ready
            || !self.mtp_enabled
            || !self.embed_uploaded
            || self.embed_va == 0
            || !(1..=NC_MTP_SLOTS).contains(&l_cnt)
            || self.mb_mtp_prep2[0].pb_bytes == 0
            || anchors.len() < l_cnt
        {
            return Err(ExecError::MissingStaticInfo);
        }
        // Default scaling across all 8 active slots (`B = L * D <= 16`):
        // - L in 1..=2 -> depth=4 (B=4..8, `mb_verify_body`)
        // - L in 3..=4 -> depth=2 default (B=6..8, `mb_verify_body`; explicit `depth_req=3` runs `mb_verify16_body`)
        // - L in 5..=8 -> depth=2 (B=10..16, `mb_verify16_body`, 1 batched MTP draft step)
        let default_d: usize = if l_cnt <= 2 { 4 } else { 2 };
        let depth: usize = if depth_req == 0 {
            default_d
        } else if (2..=4).contains(&depth_req) && l_cnt * depth_req <= NC_MAX_VERIFY_BATCH {
            depth_req
        } else {
            return Err(ExecError::MissingStaticInfo);
        };
        let total_b = l_cnt * depth;
        let mut max_raw_pos = 0u32;
        let mut seen_slots = 0u16;
        for &sid in lane_slots {
            let s = sid as usize;
            if s >= NC_MTP_SLOTS
                || s >= self.num_active_slots
                || (seen_slots & (1u16 << s)) != 0
                || self.active_slots[s].pos == 0
                || self.active_slots[s].pos.saturating_add(depth as u32) > self.max_seq_len
            {
                return Err(ExecError::MissingStaticInfo);
            }
            seen_slots |= 1u16 << s;
            max_raw_pos = max_raw_pos.max(self.active_slots[s].pos);
        }
        let s = self.scratch_va;
        let (ver_body, ver_head) = if total_b <= 8 {
            let head_ver8 = if self.lm_head_sample_mb_ver8.pb_bytes != 0 {
                self.lm_head_sample_mb_ver8
            } else if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
            (self.mb_verify_body, head_ver8)
        } else {
            let head_ver16 = if self.lm_head_sample_mb_ver16.pb_bytes != 0 {
                self.lm_head_sample_mb_ver16
            } else {
                self.lm_head_sample_ver
            };
            (self.mb_verify16_body, head_ver16)
        };
        let mb_ctl_va = s + scratch::PF_STAGE_BF16 + 0x7_0000;

        // Pack 8-lane NcMbMtpCtlBuf header (+0..624; exact 720 B struct with accepts@624, ver_toks@656)
        let mut ctl = [0u8; 624];
        for li in 0..l_cnt {
            let sid = lane_slots[li];
            let st = self.active_slots[sid as usize];
            ctl[li * 4..li * 4 + 4].copy_from_slice(&sid.to_le_bytes());
            ctl[32 + li * 4..36 + li * 4].copy_from_slice(&st.pos.to_le_bytes());
            ctl[64 + li * 4..68 + li * 4].copy_from_slice(&st.inv_temp.to_le_bytes());
            ctl[96 + li * 8..104 + li * 8].copy_from_slice(&st.rng_seed.to_le_bytes());
            ctl[160 + li * 4..164 + li * 4].copy_from_slice(&anchors[li].to_le_bytes());
            ctl[192 + li * 8..200 + li * 8]
                .copy_from_slice(&self.active_mtp_h_va(sid as usize).to_le_bytes());
            ctl[256 + li * 32..288 + li * 32]
                .copy_from_slice(&st.encode_samp_cfg(self.pen_counts_va, sid as usize));
        }
        let max_p = max_raw_pos
            .saturating_add(depth as u32)
            .next_multiple_of(64)
            .max(64)
            .min(self.max_seq_len);
        ctl[608..612].copy_from_slice(&max_p.to_le_bytes());
        ctl[612..616].copy_from_slice(&self.max_seq_len.to_le_bytes());
        ctl[616..620].copy_from_slice(&(l_cnt as u32).to_le_bytes());
        ctl[620..624].copy_from_slice(&(depth as u32).to_le_bytes());
        let span_bytes = (lane_span_mask & 0xFF).to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (mb_ctl_va, &ctl),
                (self.scratch_va + scratch::SCALAR_DG_SPAN_LOCK, &span_bytes),
            ],
        )?;

        // Single-submit fused batched L-lane (L=1..8, B=L*D<=16) MTP + FR-Spec shared draft heads
        // + mb_verify_body/mb_verify16_body + on-GPU accept check + Twig GDP commit + L-lane MTP KV sync!
        let head_mtp_mb = if self.lm_head_sample_mb_mtp.pb_bytes != 0 {
            self.lm_head_sample_mb_mtp
        } else {
            self.lm_head_sample_mb
        };
        let mut chain = [GraphSlice::default(); 40];
        let mut n = 0usize;
        for d in 0..(depth - 1) {
            chain[n] = self.mb_mtp_prep2[d];
            chain[n + 1] = self.mb_mtp_draft_body;
            chain[n + 2] = self.mb_mtp_head_prep2[d];
            chain[n + 3] = head_mtp_mb;
            chain[n + 4] = self.mb_mtp_head_save[d];
            n += 5;
        }
        chain[n] = ver_body;
        chain[n + 1] = ver_head;
        chain[n + 2] = self.mb_mtp_accept_check;
        chain[n + 3] = self.mb_gdp_commit;
        n += 4;
        for li in 0..l_cnt {
            chain[n] = self.mb_mtp_sync_prep[li];
            chain[n + 1] = self.mtp_sync_small;
            n += 2;
        }
        chain[n] = self.mb_mtp_sync_done;
        n += 1;
        let total_ns = self.rt.submit_slices_and_wait(bar0, bar1, &chain[..n], 4_000_000_000)?;

        // Single 96-byte download: accepts[8] (+624) + raw ver_toks[16] (+656..720)
        let mut raw_res = [0u8; 96];
        self.rt.download_vram_dma(bar0, bar1, mb_ctl_va + 624, &mut raw_res)?;

        let mut accepts = [0u8; MAX_BATCH_SLOTS];
        let mut acc_u32 = [0u32; MAX_BATCH_SLOTS];
        let mut out_toks = [0u32; 32];
        for li in 0..l_cnt {
            let sid = lane_slots[li] as usize;
            let acc = (u32::from_le_bytes(raw_res[li * 4..li * 4 + 4].try_into().unwrap()) as usize)
                .clamp(1, depth);
            accepts[li] = acc as u8;
            acc_u32[li] = acc as u32;
            for r in 0..depth {
                let src_row = li * depth + r;
                let off = 32 + src_row * 4;
                let v = u32::from_le_bytes(raw_res[off..off + 4].try_into().unwrap());
                out_toks[li * 4 + r] = self.check_tok(sid, v);
            }
        }

        for li in 0..l_cnt {
            let sid = lane_slots[li] as usize;
            let acc = acc_u32[li] as usize;
            self.active_slots[sid].pos = self.active_slots[sid].pos.saturating_add(acc as u32);
            self.active_slots[sid].mtp_synced = true;
            self.active_slots[sid].df_synced = false;
            self.inc_pen_tokens(bar0, bar1, sid, &out_toks[li * 4..li * 4 + acc])?;
        }

        Ok((accepts, out_toks, total_ns))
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
        if !self.graph_ready
            || !self.mtp_enabled
            || !(2..=NC_MAX_VERIFY_BATCH).contains(&b)
            || pairs_bytes.len() < b * eb
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let start_pos = self.active_slots[0].pos;
        if start_pos.saturating_add(batch) > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..b * eb],
        )?;
        self.write_ver_scalars(bar0, bar1, start_pos, batch)?;
        let (vbody, vhead) = if batch <= 4 {
            (self.verify4_body, self.lm_head_sample_ver4)
        } else if batch <= 8 {
            let head8 = if self.num_active_slots >= 8 {
                self.lm_head_sample_mb
            } else {
                self.lm_head_sample_ver
            };
            (self.verify8_body, head8)
        } else {
            (self.verify_body, self.lm_head_sample_ver)
        };
        let mut total_ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[vbody, vhead],
            4_000_000_000,
        )?;
        let mut raw = [0u8; NC_MAX_VERIFY_BATCH * 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw[..b * 4],
        )?;
        let mut out_toks = [0u32; 16];
        for r in 0..b {
            let v = u32::from_le_bytes(raw[r * 4..r * 4 + 4].try_into().unwrap());
            out_toks[r] = self.check_tok(0, v);
        }
        let mut accept = 1usize;
        while accept < b && out_toks[accept - 1] == draft_ids[accept - 1] {
            accept += 1;
        }
        // Commit accepted GDP state across all 32 layers in ONE Twig/HybridSpec launch
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_ACCEPT,
            &(accept as u32).to_le_bytes(),
        )?;
        total_ns = total_ns.saturating_add(self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[self.gdp_commit_slice],
            2_000_000_000,
        )?);
        if start_pos > 0 {
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(self.scratch_va + scratch::MTP_H_LAST, self.active_mtp_h_va(0), MTP_H_BYTES)],
            )?;
            self.write_mtp_scalars(bar0, bar1, 0, start_pos - 1, accept as u32, 2)?;
            let sync_slice = if accept <= 8 {
                self.mtp_sync_small
            } else {
                self.mtp_sync_body
            };
            total_ns = total_ns.saturating_add(self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[sync_slice],
                4_000_000_000,
            )?);
        }
        let src_last = self.scratch_va + scratch::H_RAW_BUF + ((accept - 1) as u64) * MTP_H_BYTES;
        self.rt.copy_vram_dma_batch(
            bar0,
            bar1,
            &[
                (self.active_mtp_h_va(0), src_last, MTP_H_BYTES),
                (self.scratch_va + scratch::MTP_H_LAST, src_last, MTP_H_BYTES),
            ],
        )?;
        self.active_slots[0].pos = start_pos.saturating_add(accept as u32);
        self.active_slots[0].mtp_synced = true;
        self.active_slots[0].df_synced = false;
        self.inc_pen_tokens(bar0, bar1, 0, &out_toks[..accept])?;
        Ok((accept as u32, out_toks, [0u32; 26], total_ns))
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
        if !self.graph_ready || sid >= self.num_active_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let gdp_va = self.active_gdp_va(sid);
        self.rt
            .memset_vram_dma(bar0, bar1, gdp_va, GDP_TOTAL_STATE_BYTES, 0)?;
        if sid < NC_MTP_SLOTS && self.mtp_enabled {
            self.rt
                .memset_vram_dma(bar0, bar1, self.active_mtp_dsa_va(sid), MTP_WIN_SLOT_BYTES, 0)?;
            self.rt
                .memset_vram_dma(bar0, bar1, self.active_mtp_h_va(sid), MTP_H_BYTES, 0)?;
            if sid == 0 {
                self.rt
                    .memset_vram_dma(bar0, bar1, self.scratch_va + scratch::MTP_H_LAST, MTP_H_BYTES, 0)?;
            }
        }
        self.active_slots[sid] = NcActiveSlot {
            pos: 0,
            inv_temp: if sampling.temperature > 1.0e-6 {
                1.0 / sampling.temperature
            } else {
                0.0
            },
            rng_seed: seed.max(1),
            mtp_synced: false,
            df_synced: false,
            sampling,
        };
        self.zero_pen_slot(bar0, bar1, sid)?;
        self.reset_dg_slot(bar0, bar1, sid)?;
        Ok(())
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

    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        if self.recorded_qmds == 0 {
            return (0, 0, 0, 0, 0, 0, 0);
        }
        (
            self.num_prefix_slots as u32,
            self.max_seq_len,
            DSA_TOKEN_ALL_LAYERS_BYTES as u32,
            self.max_seq_len,
            self.num_active_slots as u32,
            self.pf_max_batch as u32,
            self.max_seq_len,
        )
    }

    #[inline]
    fn pf_chunk_cap(&self, _pos: u32) -> usize {
        // LiteTopK (`k_nc_dsa_index_topk_fused`) eliminates the O(B * seq_len) IDX_SCORES
        // matrix, unlocking full `pf_max_batch = 1024` all the way to `256K` context!
        self.pf_max_batch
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
        if !self.graph_ready || sid >= self.num_active_slots || token_count == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let eb = self.embed_bytes();
        let total = token_count as usize;
        if pairs_bytes.len() < total.saturating_mul(eb) {
            return Err(ExecError::MissingStaticInfo);
        }
        if self.active_slots[sid].pos.saturating_add(token_count) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        let mut done = 0usize;
        let mut total_ns = 0u64;
        let mut tok = 0u32;
        while done < total {
            let cap = self.pf_chunk_cap(self.active_slots[sid].pos);
            let chunk = (total - done).min(cap);
            let is_last = done + chunk == total;
            self.rt.upload_vram_dma(
                bar0,
                bar1,
                self.scratch_va + scratch::EMBED_BF16,
                &pairs_bytes[done * eb..(done + chunk) * eb],
            )?;
            let (t, dt) = self.exec_slot_batch_in_embed(
                bar0,
                bar1,
                sid,
                chunk as u32,
                want_sample && is_last,
            )?;
            tok = t;
            total_ns = total_ns.saturating_add(dt);
            done += chunk;
        }
        Ok((tok, total_ns))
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

    pub fn step_multi_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        lane_slots: &[u32],
        _use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), ExecError> {
        let b = lane_slots.len();
        if !self.graph_ready || b == 0 || b > self.num_active_slots || b > MAX_BATCH_SLOTS {
            return Err(ExecError::MissingStaticInfo);
        }
        let mut seen_slots = 0u16;
        for &sid in lane_slots {
            let s = sid as usize;
            if s >= self.num_active_slots || (seen_slots & (1u16 << s)) != 0 {
                return Err(ExecError::MissingStaticInfo);
            }
            seen_slots |= 1u16 << s;
            if self.active_slots[s].pos.saturating_add(1) > self.max_seq_len {
                return Err(ExecError::DmaOutOfMemory);
            }
        }
        let eb = self.embed_bytes();
        if pairs_bytes.len() < b * eb {
            return Err(ExecError::MissingStaticInfo);
        }
        if b == 1 {
            let sid = lane_slots[0];
            let (tok, dt) = self.step_slot_prefill(bar0, bar1, sid, pairs_bytes, 1, true)?;
            let mut out = [0u32; MAX_BATCH_SLOTS];
            out[0] = tok;
            return Ok((out, dt));
        }

        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &pairs_bytes[..b * eb],
        )?;
        self.write_mb_scalars(bar0, bar1, lane_slots)?;
        let body_slice = if b >= 5 && self.mb_gemm_preferred {
            self.mb_decode_gemm_body
        } else {
            self.mb_decode_body
        };
        let dt_ns = self.rt.submit_slices_and_wait(
            bar0,
            bar1,
            &[body_slice, self.lm_head_sample_mb],
            4_000_000_000,
        )?;
        for &sid in lane_slots {
            let s = sid as usize;
            self.active_slots[s].pos = self.active_slots[s].pos.saturating_add(1);
            self.active_slots[s].mtp_synced = false;
            self.active_slots[s].df_synced = false;
        }
        let mut raw = [0u8; MAX_BATCH_SLOTS * 4];
        self.rt.download_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_OUT_TOK,
            &mut raw[..b * 4],
        )?;
        let mut out = [0u32; MAX_BATCH_SLOTS];
        for r in 0..b {
            let v = u32::from_le_bytes(raw[r * 4..r * 4 + 4].try_into().unwrap());
            let sid = lane_slots[r] as usize;
            out[r] = self.check_tok(sid, v);
            self.inc_pen_tokens(bar0, bar1, sid, &[out[r]])?;
        }
        Ok((out, dt_ns))
    }

    pub fn stage_pf_pairs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_off: u32,
        tok_count: u32,
        pairs_bytes: &[u8],
    ) -> Result<(), ExecError> {
        if !self.graph_ready {
            return Err(ExecError::MissingStaticInfo);
        }
        let eb = self.embed_bytes();
        let end = (tok_off as usize).saturating_add(tok_count as usize);
        if end > self.pf_max_batch || pairs_bytes.len() < (tok_count as usize) * eb {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::PF_STAGE_BF16 + (tok_off as u64) * (eb as u64),
            &pairs_bytes[..(tok_count as usize) * eb],
        )
    }

    pub fn exec_pf_large(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        _skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<u64, ExecError> {
        let sid = slot_id as usize;
        if !self.graph_ready
            || sid >= self.num_active_slots
            || tok_count == 0
            || (tok_count as usize) > self.pf_max_batch
        {
            return Err(ExecError::MissingStaticInfo);
        }
        if self.active_slots[sid].pos.saturating_add(tok_count) > self.max_seq_len {
            return Err(ExecError::DmaOutOfMemory);
        }
        let eb = self.embed_bytes() as u64;
        let total = tok_count as usize;
        let mut done = 0usize;
        let mut total_ns = 0u64;
        while done < total {
            let cap = self.pf_chunk_cap(self.active_slots[sid].pos);
            let sub = (total - done).min(cap);
            self.rt.copy_vram_dma_batch(
                bar0,
                bar1,
                &[(
                    self.scratch_va + scratch::EMBED_BF16,
                    self.scratch_va + scratch::PF_STAGE_BF16 + (done as u64) * eb,
                    (sub as u64) * eb,
                )],
            )?;
            let (_, dt) = self.exec_slot_batch_in_embed(bar0, bar1, sid, sub as u32, false)?;
            total_ns = total_ns.saturating_add(dt);
            done += sub;
        }
        Ok(total_ns)
    }
}
