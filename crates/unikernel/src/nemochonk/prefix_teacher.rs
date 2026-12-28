//! Prefix cache management and teacher feature dumping for [`NemoChonkEngine`].

use chaos::gb202::exec::ExecError;
use chaos::pci::MmioRegion;
use inference::nemochonk::{
    DF_RING_SLOT_BYTES, DSA_IK_ROW_BYTES, DSA_IK_SC_BYTES, DSA_KV_ROW_BYTES, GDP_PREFIX_TOTAL_BYTES, HIDDEN_SIZE, MTP_WIN_SLOT_BYTES, NUM_DSA_LAYERS, TEACHER_DF_TAPS_SNAP_OFF, scratch,
};
use inference::ipc::{
    SamplingParams, TEACHER_DF_TAPS_ROW_F32_BYTES, TEACHER_DSA_LAYERS, TEACHER_FLAG_DF_TAPS, TEACHER_FLAG_DSA_KV, TEACHER_FLAG_GDP_S, TEACHER_FLAG_MTP, TEACHER_FLAG_TOP64, TEACHER_FLAGS_ALL, TEACHER_GDP_ANCHOR_BYTES, TEACHER_MAX_ANCHORS, TEACHER_MAX_SEQ, TEACHER_MIN_SEQ, TEACHER_NUM_SLOTS, TEACHER_SECTION_CLEANUP, TEACHER_SECTION_DF_TAPS, TEACHER_SECTION_DSA_KV, TEACHER_SECTION_GDP_S, TEACHER_TOP64_IDS_ANCHOR_BYTES, TEACHER_TOP64_LOGITS_ANCHOR_BYTES, f32_to_bf16_rne,
};

use super::{
    NemoChonkEngine, MTP_H_BYTES, NC_DF_SLOTS, NC_MTP_SLOTS, NcActiveSlot, NcPrefixSlot,
};

impl NemoChonkEngine {
    fn exec_gdp_fp8_transfer(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dst_va: u64,
        src_va: u64,
        unpack: bool,
    ) -> Result<(), ExecError> {
        let mut ptrs = [0u8; 16];
        ptrs[0..8].copy_from_slice(&dst_va.to_le_bytes());
        ptrs[8..16].copy_from_slice(&src_va.to_le_bytes());
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::SCALAR_GDP_PACK_DST,
            &ptrs,
        )?;
        let slice = if unpack {
            self.gdp_unpack_fp8_slice
        } else {
            self.gdp_pack_fp8_slice
        };
        let _ = self.rt.submit_slices_and_wait(bar0, bar1, &[slice], 2_000_000_000)?;
        Ok(())
    }

    fn prefix_slot_regions(
        &self,
        slot: NcPrefixSlot,
    ) -> ([(u64, u64); 1 + NUM_DSA_LAYERS * 3 + 4], usize, u64) {
        let pos = slot.saved_pos as u64;
        let kv_copy = pos * (DSA_KV_ROW_BYTES as u64);
        let ik_copy = pos * (DSA_IK_ROW_BYTES as u64);
        let sc_copy = pos * (DSA_IK_SC_BYTES as u64);
        let mut regions = [(0u64, 0u64); 1 + NUM_DSA_LAYERS * 3 + 4];
        regions[0] = (slot.gdp_state_va, GDP_PREFIX_TOTAL_BYTES);
        let mut n = 1usize;
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            regions[n] = (slot.dsa_va + loff, kv_copy);
            regions[n + 1] = (slot.dsa_va + ik_off, ik_copy);
            regions[n + 2] = (slot.dsa_va + sc_off, sc_copy);
            n += 3;
        }
        if slot.has_mtp_kv && slot.mtp_dsa_va != 0 {
            // Windowed-MTP ring buffer: only 1.04 MiB KV (158x smaller than 165 MiB full-256K DSA!)
            regions[n] = (slot.mtp_dsa_va, MTP_WIN_SLOT_BYTES);
            regions[n + 1] = (slot.mtp_h_va, MTP_H_BYTES);
            n += 2;
        }
        let mut total = 0u64;
        for &(_, len) in &regions[..n] {
            total += len;
        }
        (regions, n, total)
    }

    pub fn save_prefix_slot_from_active(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        active_slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        let aid = active_slot_id as usize;
        if !self.graph_ready || aid >= self.num_active_slots || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let pos = self.active_slots[aid].pos;
        if pos == 0 || pos > self.max_seq_len {
            return Err(ExecError::MissingStaticInfo);
        }
        let src_gdp = self.active_gdp_va(aid);
        let src_dsa = self.active_dsa_va(aid);
        let dst_gdp = self.prefix_slots[idx].gdp_state_va;
        let dst_dsa = self.prefix_slots[idx].dsa_va;
        let kv_copy = (pos as u64) * (DSA_KV_ROW_BYTES as u64);
        let ik_copy = (pos as u64) * (DSA_IK_ROW_BYTES as u64);
        let sc_copy = (pos as u64) * (DSA_IK_SC_BYTES as u64);
        let mut ops = [(0u64, 0u64, 0u64); NUM_DSA_LAYERS * 3 + 5];
        let mut n_ops = NUM_DSA_LAYERS * 3;
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            ops[d * 3] = (dst_dsa + loff, src_dsa + loff, kv_copy);
            ops[d * 3 + 1] = (dst_dsa + ik_off, src_dsa + ik_off, ik_copy);
            ops[d * 3 + 2] = (dst_dsa + sc_off, src_dsa + sc_off, sc_copy);
        }
        let save_mtp = self.mtp_enabled
            && aid < NC_MTP_SLOTS
            && self.active_slots[aid].mtp_synced
            && self.prefix_slots[idx].mtp_dsa_va != 0;
        if save_mtp {
            let dst_m = self.prefix_slots[idx].mtp_dsa_va;
            let src_m = self.active_mtp_dsa_va(aid);
            ops[n_ops] = (dst_m, src_m, MTP_WIN_SLOT_BYTES);
            ops[n_ops + 1] = (
                self.prefix_slots[idx].mtp_h_va,
                self.active_mtp_h_va(aid),
                MTP_H_BYTES,
            );
            n_ops += 2;
        }
        let save_df = self.df_enabled
            && aid < NC_DF_SLOTS
            && self.active_slots[aid].df_synced
            && self.prefix_slots[idx].df_ring_va != 0;
        if save_df {
            ops[n_ops] = (
                self.prefix_slots[idx].df_ring_va,
                self.df_rings_va + (aid as u64) * DF_RING_SLOT_BYTES,
                DF_RING_SLOT_BYTES,
            );
            n_ops += 1;
        }
        let t0 = chaos::time::now_ns();
        self.exec_gdp_fp8_transfer(bar0, bar1, dst_gdp, src_gdp, false)?;
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        let dt = chaos::time::now_ns().saturating_sub(t0);
        self.prefix_slots[idx].saved_pos = pos;
        self.prefix_slots[idx].has_mtp_kv = save_mtp;
        self.prefix_slots[idx].has_df_ring = save_df;
        self.prefix_slots[idx].valid = true;
        Ok((pos, dt))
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
        let aid = active_slot_id as usize;
        let idx = cache_slot_id as usize;
        if !self.graph_ready
            || aid >= self.num_active_slots
            || idx >= self.num_prefix_slots
            || !self.prefix_slots[idx].valid
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
        let dst_gdp = self.active_gdp_va(aid);
        let dst_dsa = self.active_dsa_va(aid);
        let kv_copy = (slot.saved_pos as u64) * (DSA_KV_ROW_BYTES as u64);
        let ik_copy = (slot.saved_pos as u64) * (DSA_IK_ROW_BYTES as u64);
        let sc_copy = (slot.saved_pos as u64) * (DSA_IK_SC_BYTES as u64);
        let mut ops = [(0u64, 0u64, 0u64); NUM_DSA_LAYERS * 3 + 5];
        let mut n_ops = NUM_DSA_LAYERS * 3;
        for d in 0..NUM_DSA_LAYERS {
            let loff = (d as u64) * self.dsa_layer_stride;
            let ik_off = loff + self.dsa_layer_kv_bytes;
            let sc_off = ik_off + self.dsa_layer_ik_bytes;
            ops[d * 3] = (dst_dsa + loff, slot.dsa_va + loff, kv_copy);
            ops[d * 3 + 1] = (dst_dsa + ik_off, slot.dsa_va + ik_off, ik_copy);
            ops[d * 3 + 2] = (dst_dsa + sc_off, slot.dsa_va + sc_off, sc_copy);
        }
        let restore_mtp = self.mtp_enabled && aid < NC_MTP_SLOTS && slot.has_mtp_kv;
        if restore_mtp {
            let src_m = slot.mtp_dsa_va;
            let dst_m = self.active_mtp_dsa_va(aid);
            ops[n_ops] = (dst_m, src_m, MTP_WIN_SLOT_BYTES);
            ops[n_ops + 1] = (
                self.active_mtp_h_va(aid),
                slot.mtp_h_va,
                MTP_H_BYTES,
            );
            n_ops += 2;
            if aid == 0 {
                ops[n_ops] = (
                    self.scratch_va + scratch::MTP_H_LAST,
                    slot.mtp_h_va,
                    MTP_H_BYTES,
                );
                n_ops += 1;
            }
        }
        let restore_df = self.df_enabled && aid < NC_DF_SLOTS && slot.has_df_ring;
        if restore_df {
            ops[n_ops] = (
                self.df_rings_va + (aid as u64) * DF_RING_SLOT_BYTES,
                slot.df_ring_va,
                DF_RING_SLOT_BYTES,
            );
            n_ops += 1;
        }
        let t0 = chaos::time::now_ns();
        self.exec_gdp_fp8_transfer(bar0, bar1, dst_gdp, slot.gdp_state_va, true)?;
        self.rt.copy_vram_dma_batch(bar0, bar1, &ops[..n_ops])?;
        if self.mtp_enabled && aid < NC_MTP_SLOTS && !restore_mtp {
            self.rt
                .memset_vram_dma(bar0, bar1, self.active_mtp_dsa_va(aid), MTP_WIN_SLOT_BYTES, 0)?;
            self.rt
                .memset_vram_dma(bar0, bar1, self.active_mtp_h_va(aid), MTP_H_BYTES, 0)?;
            if aid == 0 {
                self.rt.memset_vram_dma(
                    bar0,
                    bar1,
                    self.scratch_va + scratch::MTP_H_LAST,
                    MTP_H_BYTES,
                    0,
                )?;
            }
        }
        let dt = chaos::time::now_ns().saturating_sub(t0);
        self.active_slots[aid] = NcActiveSlot {
            pos: slot.saved_pos,
            inv_temp: if sampling.temperature > 1.0e-6 {
                1.0 / sampling.temperature
            } else {
                0.0
            },
            rng_seed: seed.max(1),
            mtp_synced: restore_mtp,
            df_synced: restore_df,
            sampling,
        };
        self.zero_pen_slot(bar0, bar1, aid)?;
        self.reset_dg_slot(bar0, bar1, aid)?;
        Ok((slot.saved_pos, dt))
    }

    pub fn export_prefix_meta(&self, slot_id: u32) -> Result<(u32, bool, u64), ExecError> {
        let idx = slot_id as usize;
        if !self.graph_ready || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
        if !slot.valid || slot.saved_pos == 0 {
            return Err(ExecError::MissingStaticInfo);
        }
        let (_, _, total_bytes) = self.prefix_slot_regions(slot);
        Ok((slot.saved_pos, slot.has_mtp_kv, total_bytes))
    }

    pub fn export_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        let idx = slot_id as usize;
        let (_, _, total_bytes) = self.export_prefix_meta(slot_id)?;
        let chunk_len = dst_buf.len() as u64;
        if chunk_len == 0
            || chunk_len > 8 * 1024 * 1024
            || byte_offset.checked_add(chunk_len).is_none_or(|e| e > total_bytes)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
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
        let idx = slot_id as usize;
        if !self.graph_ready
            || idx >= self.num_prefix_slots
            || saved_pos == 0
            || saved_pos > self.max_seq_len
        {
            return Err(ExecError::MissingStaticInfo);
        }
        let has_mtp_kv = use_t1 && self.mtp_enabled && self.prefix_slots[idx].mtp_dsa_va != 0;
        self.prefix_slots[idx].saved_pos = saved_pos;
        self.prefix_slots[idx].has_mtp_kv = has_mtp_kv;
        self.prefix_slots[idx].has_df_ring = false;
        self.prefix_slots[idx].valid = false;
        let (_, _, total_bytes) = self.prefix_slot_regions(self.prefix_slots[idx]);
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
        let idx = slot_id as usize;
        if !self.graph_ready || idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let slot = self.prefix_slots[idx];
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
            self.prefix_slots[idx].valid = true;
        }
        let dt_ns = chaos::time::now_ns().saturating_sub(t0);
        Ok((src_buf.len() as u32, dt_ns))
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

    pub fn evict_prefix_slot(&mut self, slot_id: u32) -> Result<u32, ExecError> {
        let idx = slot_id as usize;
        if idx >= self.num_prefix_slots {
            return Err(ExecError::MissingStaticInfo);
        }
        let was = u32::from(self.prefix_slots[idx].valid);
        self.prefix_slots[idx].valid = false;
        self.prefix_slots[idx].saved_pos = 0;
        self.prefix_slots[idx].has_mtp_kv = false;
        self.prefix_slots[idx].has_df_ring = false;
        Ok(was)
    }

    #[inline]
    fn teacher_df_taps_va(&self) -> u64 {
        if self.df_enabled && self.df_taps_va != 0 {
            self.df_taps_va
        } else if self.gdp_snap_va != 0 {
            self.gdp_snap_va + TEACHER_DF_TAPS_SNAP_OFF
        } else {
            0
        }
    }

    /// Stage BF16 token embeddings `[seq_len, 3072]` into `EMBED_BF16` for prefill-speed teacher dumping.
    pub fn stage_nc_teacher_embeds(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        embed_bytes: &[u8],
        seq_len: u32,
    ) -> Result<(), ExecError> {
        let l = seq_len as usize;
        let max_l = self.pf_max_batch.min(TEACHER_MAX_SEQ);
        let eb = self.embed_bytes();
        if !self.graph_ready
            || l < TEACHER_MIN_SEQ
            || l > max_l
            || embed_bytes.len() < l.saturating_mul(eb)
        {
            return Err(ExecError::MissingStaticInfo);
        }
        self.rt.upload_vram_dma(
            bar0,
            bar1,
            self.scratch_va + scratch::EMBED_BF16,
            &embed_bytes[..l * eb],
        )
    }

    /// Execute one prefill-speed (`B = seq_len <= 1024`) teacher feature + top-64 exact INT8 logit
    /// extraction pass on transient slot 0 (`CHNCFEAT` v1). Zero impact on normal serving or prefix cache.
    pub fn exec_nc_teacher_run(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        seq_len: u32,
        anchors: &[u32],
        req_flags: u32,
        out_inline: &mut [u8],
    ) -> Result<(u32, u32, u64, u32, u32, u32), ExecError> {
        let l = seq_len as usize;
        let m = anchors.len();
        let max_l = self.pf_max_batch.min(TEACHER_MAX_SEQ);
        if !self.graph_ready
            || l < TEACHER_MIN_SEQ
            || l > max_l
            || m == 0
            || m > TEACHER_MAX_ANCHORS
            || self.lm_head_teacher_top64.pb_bytes == 0
        {
            return Err(ExecError::MissingStaticInfo);
        }

        let mut actual_flags = req_flags & TEACHER_FLAGS_ALL;
        if !self.mtp_enabled {
            actual_flags &= !TEACHER_FLAG_MTP;
        }
        if self.gdp_snap_va == 0 {
            actual_flags &= !TEACHER_FLAG_GDP_S;
        }
        if self.teacher_df_taps_va() == 0 {
            actual_flags &= !TEACHER_FLAG_DF_TAPS;
        }

        let need_gdp = (actual_flags & TEACHER_FLAG_GDP_S) != 0;
        let mut prev_a: Option<u32> = None;
        let mut gdp_mask: u64 = 0;
        for &a in anchors {
            if a == 0 || (a as usize) + TEACHER_NUM_SLOTS >= l {
                return Err(ExecError::MissingStaticInfo);
            }
            if let Some(pa) = prev_a
                && a <= pa
            {
                return Err(ExecError::MissingStaticInfo);
            }
            if need_gdp {
                if a < 16 || (a % 16) != 0 {
                    return Err(ExecError::MissingStaticInfo);
                }
                let chunk_idx = (a / 16) - 1;
                if chunk_idx >= 63 {
                    return Err(ExecError::MissingStaticInfo);
                }
                gdp_mask |= 1u64 << chunk_idx;
            }
            prev_a = Some(a);
        }

        let top64_ids_total = if (actual_flags & TEACHER_FLAG_TOP64) != 0 {
            m * TEACHER_TOP64_IDS_ANCHOR_BYTES
        } else {
            0
        };
        let top64_log_total = if (actual_flags & TEACHER_FLAG_TOP64) != 0 {
            m * TEACHER_TOP64_LOGITS_ANCHOR_BYTES
        } else {
            0
        };
        let t1_total = if (actual_flags & TEACHER_FLAG_MTP) != 0 {
            m * 4
        } else {
            0
        };
        let hmtp_total = if (actual_flags & TEACHER_FLAG_MTP) != 0 {
            m * HIDDEN_SIZE * 2
        } else {
            0
        };
        let inline_bytes = top64_ids_total + top64_log_total + t1_total + hmtp_total;
        if out_inline.len() < inline_bytes {
            return Err(ExecError::MissingStaticInfo);
        }

        self.teacher_dump_seq_len = 0;
        self.teacher_dump_anchors = 0;
        self.teacher_dump_flags = 0;

        // Clean transient slot 0 reset (never touches prefix cache slots!)
        self.reset_active_slot(bar0, bar1, 0, SamplingParams::default(), 1, 0)?;

        // 1. Single full-sequence target prefill pass (`B = seq_len`) with optional chunk-16 GDP & 5-block DF_TAPS taps
        let df_taps_cnt: u32 = if (actual_flags & TEACHER_FLAG_DF_TAPS) != 0 && !self.df_enabled {
            seq_len
        } else {
            0
        };
        let gdp_mask_bytes = gdp_mask.to_le_bytes();
        let df_taps_cnt_bytes = df_taps_cnt.to_le_bytes();
        self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_GDP_MASK,
                    &gdp_mask_bytes,
                ),
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_DF_TAPS,
                    &df_taps_cnt_bytes,
                ),
            ],
        )?;
        self.write_solo_scalars(bar0, bar1, 0, 0, seq_len)?;
        let pf_res = self
            .rt
            .submit_slices_and_wait(bar0, bar1, &[self.prefill_body], 4_000_000_000);
        // Unconditionally clear teacher scalars so normal serving ALWAYS sees 0!
        let zero_u64 = 0u64.to_le_bytes();
        let zero_u32 = 0u32.to_le_bytes();
        let _ = self.rt.upload_vram_dma_batch(
            bar0,
            bar1,
            &[
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_GDP_MASK,
                    &zero_u64,
                ),
                (
                    self.scratch_va + scratch::SCALAR_TEACHER_DF_TAPS,
                    &zero_u32,
                ),
            ],
        );
        let mut total_gpu_ns = pf_res?;
        self.active_slots[0].pos = seq_len;

        // 2. Exact full-262K INT8 top-64 logits for all 15 draft positions `A ..= A+14` (predicting A+1 ..= A+15)
        let ids_base = 0usize;
        let log_base = ids_base + top64_ids_total;
        if (actual_flags & TEACHER_FLAG_TOP64) != 0 {
            let s = self.scratch_va;
            let scnt_bytes = (TEACHER_NUM_SLOTS as u32).to_le_bytes();
            for (mi, &a) in anchors.iter().enumerate() {
                let batch_end = a + (TEACHER_NUM_SLOTS as u32);
                self.rt.upload_vram_dma_batch(
                    bar0,
                    bar1,
                    &[
                        (s + scratch::SCALAR_BATCH, &batch_end.to_le_bytes()),
                        (s + scratch::SCALAR_SAMPLE_CNT, &scnt_bytes),
                    ],
                )?;
                total_gpu_ns = total_gpu_ns.saturating_add(self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.lm_head_teacher_top64],
                    2_000_000_000,
                )?);
                let id_off = ids_base + mi * TEACHER_TOP64_IDS_ANCHOR_BYTES;
                let lg_off = log_base + mi * TEACHER_TOP64_LOGITS_ANCHOR_BYTES;
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    s + scratch::TEACHER_TOP64_IDS,
                    &mut out_inline[id_off..id_off + TEACHER_TOP64_IDS_ANCHOR_BYTES],
                )?;
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    s + scratch::TEACHER_TOP64_LOGITS,
                    &mut out_inline[lg_off..lg_off + TEACHER_TOP64_LOGITS_ANCHOR_BYTES],
                )?;
                // Guard against non-finite Q2 screen sentinel (bit 31 on rank-0 id of any slot)
                for slot in 0..TEACHER_NUM_SLOTS {
                    let o = id_off + slot * 64 * 4;
                    let top0 = u32::from_le_bytes(out_inline[o..o + 4].try_into().unwrap());
                    if (top0 & 0x8000_0000) != 0 {
                        return Err(ExecError::MissingStaticInfo);
                    }
                }
            }
        }

        // 3. Frozen native 1-step Windowed-MTP at each anchor `A` (`mtp_pos = A - 1`) -> `t1_id` + `h_mtp` (`MTP_H_CUR`)
        let t1_base = log_base + top64_log_total;
        let hmtp_base = t1_base + t1_total;
        if (actual_flags & TEACHER_FLAG_MTP) != 0 {
            let s = self.scratch_va;
            // Populate causal Windowed-MTP KV ring [0 .. L-2] ONCE (~1 ms, L <= 1024 < 2048 -> 0 wrap!)
            self.write_mtp_scalars(bar0, bar1, 0, 0, seq_len - 1, 3)?;
            total_gpu_ns = total_gpu_ns.saturating_add(self.rt.submit_slices_and_wait(
                bar0,
                bar1,
                &[self.mtp_sync_body],
                4_000_000_000,
            )?);
            let mut h_f32_raw = [0u8; HIDDEN_SIZE * 4];
            let eb_u64 = (HIDDEN_SIZE * 2) as u64;
            for (mi, &a) in anchors.iter().enumerate() {
                let h_src = s + scratch::H_RAW_BUF + ((a - 1) as u64) * MTP_H_BYTES;
                let e_src = s + scratch::EMBED_BF16 + (a as u64) * eb_u64;
                self.rt.copy_vram_dma_batch(
                    bar0,
                    bar1,
                    &[
                        (s + scratch::MTP_H_LAST, h_src, MTP_H_BYTES),
                        (s + scratch::MTP_EMBED_IN, e_src, eb_u64),
                    ],
                )?;
                self.write_mtp_scalars(bar0, bar1, 0, a - 1, 1, 1)?;
                total_gpu_ns = total_gpu_ns.saturating_add(self.rt.submit_slices_and_wait(
                    bar0,
                    bar1,
                    &[self.mtp_draft_body, self.lm_head_sample_mtp],
                    2_000_000_000,
                )?);
                let mut t1_raw = [0u8; 4];
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    s + scratch::SCALAR_OUT_TOK,
                    &mut t1_raw,
                )?;
                let t1 = u32::from_le_bytes(t1_raw) & 0x7FFF_FFFF;
                out_inline[t1_base + mi * 4..t1_base + mi * 4 + 4]
                    .copy_from_slice(&t1.to_le_bytes());
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    s + scratch::MTP_H_CUR,
                    &mut h_f32_raw,
                )?;
                let dst = &mut out_inline[hmtp_base + mi * HIDDEN_SIZE * 2
                    ..hmtp_base + (mi + 1) * HIDDEN_SIZE * 2];
                for i in 0..HIDDEN_SIZE {
                    let f = f32::from_le_bytes(h_f32_raw[i * 4..i * 4 + 4].try_into().unwrap());
                    let b = f32_to_bf16_rne(f);
                    dst[i * 2..i * 2 + 2].copy_from_slice(&b.to_le_bytes());
                }
            }
        }

        self.teacher_dump_seq_len = seq_len;
        self.teacher_dump_anchors = m as u32;
        self.teacher_dump_flags = actual_flags;

        let dsa_total_bytes = if (actual_flags & TEACHER_FLAG_DSA_KV) != 0 {
            (TEACHER_DSA_LAYERS.len() * l * DSA_KV_ROW_BYTES) as u32
        } else {
            0
        };
        let gdp_total_bytes = if (actual_flags & TEACHER_FLAG_GDP_S) != 0 {
            (m * TEACHER_GDP_ANCHOR_BYTES) as u32
        } else {
            0
        };
        let df_taps_f32_bytes = if (actual_flags & TEACHER_FLAG_DF_TAPS) != 0 {
            (l * TEACHER_DF_TAPS_ROW_F32_BYTES) as u32
        } else {
            0
        };
        Ok((
            actual_flags,
            inline_bytes as u32,
            total_gpu_ns,
            dsa_total_bytes,
            gdp_total_bytes,
            df_taps_f32_bytes,
        ))
    }

    /// Stream VRAM teacher sections (`DSA_KV` / `GDP_S` / `DF_TAPS`) back to SHM in bounded chunks,
    /// or clean up transient slot 0 (`TEACHER_SECTION_CLEANUP`).
    pub fn step_nc_teacher_read(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        section: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<u32, ExecError> {
        if !self.graph_ready {
            return Err(ExecError::MissingStaticInfo);
        }
        match section {
            TEACHER_SECTION_CLEANUP => {
                self.teacher_dump_seq_len = 0;
                self.teacher_dump_anchors = 0;
                self.teacher_dump_flags = 0;
                self.reset_active_slot(bar0, bar1, 0, SamplingParams::default(), 1, 0)?;
                Ok(0)
            }
            TEACHER_SECTION_DSA_KV => {
                if (self.teacher_dump_flags & TEACHER_FLAG_DSA_KV) == 0
                    || self.teacher_dump_seq_len == 0
                    || dst_buf.is_empty()
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                let layer_bytes =
                    (self.teacher_dump_seq_len as u64) * (DSA_KV_ROW_BYTES as u64);
                let total = layer_bytes * (TEACHER_DSA_LAYERS.len() as u64);
                let chunk_len = dst_buf.len() as u64;
                if byte_offset
                    .checked_add(chunk_len)
                    .is_none_or(|e| e > total)
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                let byte_end = byte_offset + chunk_len;
                for (li, &dsa_layer) in TEACHER_DSA_LAYERS.iter().enumerate() {
                    let cur_s = (li as u64) * layer_bytes;
                    let cur_e = cur_s + layer_bytes;
                    let ov_s = cur_s.max(byte_offset);
                    let ov_e = cur_e.min(byte_end);
                    if ov_s < ov_e {
                        let lo = (ov_s - byte_offset) as usize;
                        let hi = (ov_e - byte_offset) as usize;
                        let va = self.dsa_slots_va
                            + (dsa_layer as u64) * self.dsa_layer_stride
                            + (ov_s - cur_s);
                        self.rt.download_vram_dma(bar0, bar1, va, &mut dst_buf[lo..hi])?;
                    }
                }
                Ok(dst_buf.len() as u32)
            }
            TEACHER_SECTION_GDP_S => {
                if (self.teacher_dump_flags & TEACHER_FLAG_GDP_S) == 0
                    || self.teacher_dump_anchors == 0
                    || self.gdp_snap_va == 0
                    || dst_buf.is_empty()
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                let total =
                    (self.teacher_dump_anchors as u64) * (TEACHER_GDP_ANCHOR_BYTES as u64);
                let chunk_len = dst_buf.len() as u64;
                if byte_offset
                    .checked_add(chunk_len)
                    .is_none_or(|e| e > total)
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    self.gdp_snap_va + byte_offset,
                    dst_buf,
                )?;
                Ok(dst_buf.len() as u32)
            }
            TEACHER_SECTION_DF_TAPS => {
                let taps_va = self.teacher_df_taps_va();
                if (self.teacher_dump_flags & TEACHER_FLAG_DF_TAPS) == 0
                    || self.teacher_dump_seq_len == 0
                    || taps_va == 0
                    || dst_buf.is_empty()
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                let total = (self.teacher_dump_seq_len as u64)
                    * (TEACHER_DF_TAPS_ROW_F32_BYTES as u64);
                let chunk_len = dst_buf.len() as u64;
                if byte_offset
                    .checked_add(chunk_len)
                    .is_none_or(|e| e > total)
                {
                    return Err(ExecError::MissingStaticInfo);
                }
                self.rt.download_vram_dma(
                    bar0,
                    bar1,
                    taps_va + byte_offset,
                    dst_buf,
                )?;
                Ok(dst_buf.len() as u32)
            }
            _ => Err(ExecError::MissingStaticInfo),
        }
    }
}
