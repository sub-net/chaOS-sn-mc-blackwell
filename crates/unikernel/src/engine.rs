//! Model-agnostic Ring-0 inference engine dispatch for [`crate::BlackwellModule`].

use chaos::dma::DmaAllocator;
use chaos::gb202::exec::ExecError;
use chaos::gb202::runtime::BlackwellRuntime;
use chaos::pci::MmioRegion;
use inference::ipc::{EngineKind, MAX_BATCH_SLOTS, SamplingParams};
use inference::qwen4::kernels::HiDraftXferEntry;

use crate::glimmer::GlimmerEngine;
use crate::minicpmo::MiniCpmOEngine;
use crate::nemochonk::NemoChonkEngine;
use crate::qwen4::Qwen4Engine;

pub const DEFAULT_MAX_SEQ_LEN: u32 = crate::qwen4::DEFAULT_MAX_SEQ_LEN;

#[allow(clippy::large_enum_variant)]
pub enum ActiveEngine {
    Qwen4(Qwen4Engine),
    NemoChonk(NemoChonkEngine),
    Glimmer(GlimmerEngine),
    MiniCpmO(MiniCpmOEngine),
}

impl ActiveEngine {
    pub fn new(
        kind: EngineKind,
        rt: BlackwellRuntime,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        kernel_bundle_bytes: &[u8],
    ) -> Result<Self, ExecError> {
        match kind {
            EngineKind::Qwen4 => Ok(Self::Qwen4(Qwen4Engine::new(
                rt,
                bar0,
                bar1,
                kernel_bundle_bytes,
            )?)),
            EngineKind::NemoChonk => Ok(Self::NemoChonk(NemoChonkEngine::new(
                rt,
                bar0,
                bar1,
                kernel_bundle_bytes,
            )?)),
            EngineKind::Glimmer => Ok(Self::Glimmer(GlimmerEngine::new(
                rt,
                bar0,
                bar1,
                kernel_bundle_bytes,
            )?)),
            EngineKind::MiniCpmO => Ok(Self::MiniCpmO(MiniCpmOEngine::new(
                rt,
                bar0,
                bar1,
                kernel_bundle_bytes,
            )?)),
        }
    }

    #[inline]
    pub const fn kind(&self) -> EngineKind {
        match self {
            Self::Qwen4(_) => EngineKind::Qwen4,
            Self::NemoChonk(_) => EngineKind::NemoChonk,
            Self::Glimmer(_) => EngineKind::Glimmer,
            Self::MiniCpmO(_) => EngineKind::MiniCpmO,
        }
    }

    #[inline]
    pub fn runtime(&self) -> &BlackwellRuntime {
        match self {
            Self::Qwen4(e) => &e.rt,
            Self::NemoChonk(e) => &e.rt,
            Self::Glimmer(e) => &e.rt,
            Self::MiniCpmO(e) => &e.rt,
        }
    }

    #[inline]
    pub fn runtime_mut(&mut self) -> &mut BlackwellRuntime {
        match self {
            Self::Qwen4(e) => &mut e.rt,
            Self::NemoChonk(e) => &mut e.rt,
            Self::Glimmer(e) => &mut e.rt,
            Self::MiniCpmO(e) => &mut e.rt,
        }
    }

    #[inline]
    pub fn embed_bytes(&self) -> usize {
        match self {
            Self::Qwen4(e) => e.embed_bytes(),
            Self::NemoChonk(e) => e.embed_bytes(),
            Self::Glimmer(e) => e.embed_bytes(),
            Self::MiniCpmO(e) => e.embed_bytes(),
        }
    }

    #[inline]
    pub fn pair_bytes(&self) -> usize {
        match self {
            Self::Qwen4(e) => e.pair_bytes(),
            Self::NemoChonk(e) => e.pair_bytes(),
            Self::Glimmer(e) => e.pair_bytes(),
            Self::MiniCpmO(e) => e.pair_bytes(),
        }
    }

    #[inline]
    pub fn vis_out_hidden(&self) -> usize {
        match self {
            Self::Qwen4(e) => e.vis_out_hidden(),
            Self::NemoChonk(e) => e.vis_out_hidden(),
            Self::Glimmer(e) => e.vis_out_hidden(),
            Self::MiniCpmO(e) => e.vis_out_hidden(),
        }
    }

    #[inline]
    pub fn aud_out_hidden(&self) -> usize {
        match self {
            Self::MiniCpmO(e) => e.aud_out_hidden(),
            Self::Qwen4(_) | Self::NemoChonk(_) | Self::Glimmer(_) => 0,
        }
    }

    #[inline]
    pub fn hidraft_page_bytes(&self) -> usize {
        match self {
            Self::Qwen4(e) => e.hidraft_page_bytes(),
            Self::NemoChonk(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => 0,
        }
    }

    pub fn cache_info(&self) -> (u32, u32, u32, u32, u32, u32, u32) {
        match self {
            Self::Qwen4(e) => e.cache_info(),
            Self::NemoChonk(e) => e.cache_info(),
            Self::Glimmer(e) => e.cache_info(),
            Self::MiniCpmO(e) => e.cache_info(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn init_model(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        dma: &mut DmaAllocator,
        hdr_bytes: &[u8],
        requested_max_seq: u32,
        requested_loop_depth: u32,
        want_flags: u32,
    ) -> Result<(), ExecError> {
        let want_vision = (want_flags & 1) != 0;
        let want_audio = (want_flags & 2) != 0;
        match self {
            Self::Qwen4(e) => e.init_model(
                bar0,
                bar1,
                dma,
                hdr_bytes,
                requested_max_seq,
                requested_loop_depth,
                want_vision,
            ),
            Self::NemoChonk(e) => e.init_model(
                bar0,
                bar1,
                dma,
                hdr_bytes,
                requested_max_seq,
                requested_loop_depth,
                want_vision,
            ),
            Self::Glimmer(e) => e.init_model(
                bar0,
                bar1,
                dma,
                hdr_bytes,
                requested_max_seq,
                requested_loop_depth,
                want_vision,
            ),
            Self::MiniCpmO(e) => e.init_model(
                bar0,
                bar1,
                dma,
                hdr_bytes,
                requested_max_seq,
                requested_loop_depth,
                want_vision,
                want_audio,
            ),
        }
    }

    pub fn upload_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(e) => e.upload_weight_chunk(bar0, bar1, vram_off, bytes),
            Self::NemoChonk(e) => e.upload_weight_chunk(bar0, bar1, vram_off, bytes),
            Self::Glimmer(e) => e.upload_weight_chunk(bar0, bar1, vram_off, bytes),
            Self::MiniCpmO(e) => e.upload_weight_chunk(bar0, bar1, vram_off, bytes),
        }
    }

    pub fn upload_weight_chunk_async(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot: usize,
        vram_off: u64,
        bytes: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(e) => e.upload_weight_chunk_async(bar0, bar1, slot, vram_off, bytes),
            Self::NemoChonk(e) => e.upload_weight_chunk_async(bar0, bar1, slot, vram_off, bytes),
            Self::Glimmer(e) => e.upload_weight_chunk_async(bar0, bar1, slot, vram_off, bytes),
            Self::MiniCpmO(e) => e.upload_weight_chunk_async(bar0, bar1, slot, vram_off, bytes),
        }
    }

    pub fn finalize_graph(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
    ) -> Result<usize, ExecError> {
        match self {
            Self::Qwen4(e) => e.finalize_graph(bar0, bar1),
            Self::NemoChonk(e) => e.finalize_graph(bar0, bar1),
            Self::Glimmer(e) => e.finalize_graph(bar0, bar1),
            Self::MiniCpmO(e) => e.finalize_graph(bar0, bar1),
        }
    }

    pub fn reset_session(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(e) => e.reset_session(bar0, bar1, sampling, seed, req_loop_depth),
            Self::NemoChonk(e) => e.reset_session(bar0, bar1, sampling, seed, req_loop_depth),
            Self::Glimmer(e) => e.reset_session(bar0, bar1, sampling, seed, req_loop_depth),
            Self::MiniCpmO(e) => e.reset_session(bar0, bar1, sampling, seed, req_loop_depth),
        }
    }

    pub fn set_df_mask(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        mask_bf16: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(e) => e.set_df_mask(bar0, bar1, mask_bf16),
            Self::NemoChonk(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn step_draft(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_id: u32,
        anchor_bf16: &[u8],
    ) -> Result<([u32; 7], [u8; 7], u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.step_draft(bar0, bar1, anchor_id, anchor_bf16),
            Self::NemoChonk(e) => e.step_draft(bar0, bar1, anchor_id, anchor_bf16),
            Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn step_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        batch: u32,
        draft_ids: &[u32; 15],
    ) -> Result<(u32, [u32; 16], [u32; 26], u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.step_verify(bar0, bar1, pairs_bytes, batch, draft_ids),
            Self::NemoChonk(e) => e.step_verify(bar0, bar1, pairs_bytes, batch, draft_ids),
            Self::Glimmer(e) => e.step_verify(bar0, bar1, pairs_bytes, batch, draft_ids),
            Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn step_q4_tree_draft(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_id: u32,
        pos_offset: u32,
        anchor_bf16: &[u8],
    ) -> Result<([u8; 320], u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.step_tree_draft(bar0, bar1, anchor_id, pos_offset, anchor_bf16),
            Self::NemoChonk(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn step_q4_tree_verify(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        batch: u32,
        tree_desc_256: &[u8; 256],
    ) -> Result<(u32, [u32; 16], [u32; 26], u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.step_tree_verify(bar0, bar1, pairs_bytes, batch, tree_desc_256),
            Self::NemoChonk(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn save_prefix_slot_from_active(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        active_slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.save_prefix_slot_from_active(bar0, bar1, slot_id, active_slot_id),
            Self::NemoChonk(e) => {
                e.save_prefix_slot_from_active(bar0, bar1, slot_id, active_slot_id)
            }
            Self::Glimmer(e) => {
                e.save_prefix_slot_from_active(bar0, bar1, slot_id, active_slot_id)
            }
            Self::MiniCpmO(e) => {
                e.save_prefix_slot_from_active(bar0, bar1, slot_id, active_slot_id)
            }
        }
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
        match self {
            Self::Qwen4(e) => e.restore_prefix_slot(bar0, bar1, slot_id, sampling, seed, req_loop_depth),
            Self::NemoChonk(e) => {
                e.restore_prefix_slot(bar0, bar1, slot_id, sampling, seed, req_loop_depth)
            }
            Self::Glimmer(e) => {
                e.restore_prefix_slot(bar0, bar1, slot_id, sampling, seed, req_loop_depth)
            }
            Self::MiniCpmO(e) => {
                e.restore_prefix_slot(bar0, bar1, slot_id, sampling, seed, req_loop_depth)
            }
        }
    }

    pub fn export_prefix_meta(&self, slot_id: u32) -> Result<(u32, bool, u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.export_prefix_meta(slot_id),
            Self::NemoChonk(e) => e.export_prefix_meta(slot_id),
            Self::Glimmer(e) => e.export_prefix_meta(slot_id),
            Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn export_prefix_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.export_prefix_chunk(bar0, bar1, slot_id, byte_offset, dst_buf),
            Self::NemoChonk(e) => {
                e.export_prefix_chunk(bar0, bar1, slot_id, byte_offset, dst_buf)
            }
            Self::Glimmer(e) => e.export_prefix_chunk(bar0, bar1, slot_id, byte_offset, dst_buf),
            Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn import_prefix_begin(
        &mut self,
        slot_id: u32,
        saved_pos: u32,
        use_t1: bool,
    ) -> Result<(u64, u32), ExecError> {
        match self {
            Self::Qwen4(e) => e.import_prefix_begin(slot_id, saved_pos, use_t1),
            Self::NemoChonk(e) => e.import_prefix_begin(slot_id, saved_pos, use_t1),
            Self::Glimmer(e) => e.import_prefix_begin(slot_id, saved_pos, use_t1),
            Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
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
        match self {
            Self::Qwen4(e) => {
                e.import_prefix_chunk(bar0, bar1, slot_id, byte_offset, src_buf, is_final)
            }
            Self::NemoChonk(e) => {
                e.import_prefix_chunk(bar0, bar1, slot_id, byte_offset, src_buf, is_final)
            }
            Self::Glimmer(e) => {
                e.import_prefix_chunk(bar0, bar1, slot_id, byte_offset, src_buf, is_final)
            }
            Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn evict_prefix_slot(&mut self, slot_id: u32) -> Result<u32, ExecError> {
        match self {
            Self::Qwen4(e) => e.evict_prefix_slot(slot_id),
            Self::NemoChonk(e) => e.evict_prefix_slot(slot_id),
            Self::Glimmer(e) => e.evict_prefix_slot(slot_id),
            Self::MiniCpmO(e) => e.evict_prefix_slot(slot_id),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hidraft_export_pages(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        start_page: u32,
        num_pages: u32,
        dst_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        match self {
            Self::Qwen4(e) => {
                e.hidraft_export_pages(bar0, bar1, slot_id, start_page, num_pages, dst_buf)
            }
            Self::NemoChonk(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn hidraft_install_pages(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        entries_in: &[HiDraftXferEntry],
        page_data: &[u8],
    ) -> Result<u64, ExecError> {
        match self {
            Self::Qwen4(e) => e.hidraft_install_pages(bar0, bar1, slot_id, entries_in, page_data),
            Self::NemoChonk(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn reset_active_slot(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        req_loop_depth: u32,
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(e) => e.reset_active_slot(bar0, bar1, slot_id, sampling, seed, req_loop_depth),
            Self::NemoChonk(e) => {
                e.reset_active_slot(bar0, bar1, slot_id, sampling, seed, req_loop_depth)
            }
            Self::Glimmer(e) => {
                e.reset_active_slot(bar0, bar1, slot_id, sampling, seed, req_loop_depth)
            }
            Self::MiniCpmO(e) => e.reset_session(bar0, bar1, sampling, seed, req_loop_depth),
        }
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
        req_loop_depth: u32,
    ) -> Result<(u32, u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.restore_prefix_to_slot(
                bar0,
                bar1,
                active_slot_id,
                cache_slot_id,
                sampling,
                seed,
                req_loop_depth,
            ),
            Self::NemoChonk(e) => e.restore_prefix_to_slot(
                bar0,
                bar1,
                active_slot_id,
                cache_slot_id,
                sampling,
                seed,
                req_loop_depth,
            ),
            Self::Glimmer(e) => e.restore_prefix_to_slot(
                bar0,
                bar1,
                active_slot_id,
                cache_slot_id,
                sampling,
                seed,
                req_loop_depth,
            ),
            Self::MiniCpmO(e) => e.restore_prefix_to_slot(
                bar0,
                bar1,
                active_slot_id,
                cache_slot_id,
                sampling,
                seed,
                req_loop_depth,
            ),
        }
    }

    pub fn step_multi_batch(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        lane_slots: &[u32],
        use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.step_multi_batch(bar0, bar1, pairs_bytes, lane_slots, use_t1),
            Self::NemoChonk(e) => e.step_multi_batch(bar0, bar1, pairs_bytes, lane_slots, use_t1),
            Self::Glimmer(e) => e.step_multi_batch(bar0, bar1, pairs_bytes, lane_slots, use_t1),
            Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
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
        match self {
            Self::Qwen4(e) => {
                e.step_slot_prefill(bar0, bar1, slot_id, pairs_bytes, token_count, want_sample)
            }
            Self::NemoChonk(e) => {
                e.step_slot_prefill(bar0, bar1, slot_id, pairs_bytes, token_count, want_sample)
            }
            Self::Glimmer(e) => {
                e.step_slot_prefill(bar0, bar1, slot_id, pairs_bytes, token_count, want_sample)
            }
            Self::MiniCpmO(e) => {
                e.step_slot_prefill(bar0, bar1, slot_id, pairs_bytes, token_count, want_sample)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_mb_df_draft(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        anchor_ids: &[u32],
        anchors_bf16: &[u8],
        k_blk: u32,
    ) -> Result<([[u32; 7]; MAX_BATCH_SLOTS], u64), ExecError> {
        match self {
            Self::Qwen4(e) => {
                e.step_mb_df_draft(bar0, bar1, lane_slots, anchor_ids, anchors_bf16, k_blk)
            }
            Self::NemoChonk(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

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
    ) -> Result<
        (
            [u32; MAX_BATCH_SLOTS],
            [[u32; 8]; MAX_BATCH_SLOTS],
            [[u32; 26]; MAX_BATCH_SLOTS],
            u64,
        ),
        ExecError,
    > {
        match self {
            Self::Qwen4(e) => {
                e.step_mb_df_verify(bar0, bar1, lane_slots, pairs_bytes, draft_ids, k_blk, use_t1)
            }
            Self::NemoChonk(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn stage_pf_pairs(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_off: u32,
        tok_count: u32,
        pairs_bytes: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(e) => e.stage_pf_pairs(bar0, bar1, tok_off, tok_count, pairs_bytes),
            Self::NemoChonk(e) => e.stage_pf_pairs(bar0, bar1, tok_off, tok_count, pairs_bytes),
            Self::Glimmer(e) => e.stage_pf_pairs(bar0, bar1, tok_off, tok_count, pairs_bytes),
            Self::MiniCpmO(e) => e.stage_pf_pairs(bar0, bar1, tok_off, tok_count, pairs_bytes),
        }
    }

    pub fn exec_pf_large(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<u64, ExecError> {
        match self {
            Self::Qwen4(e) => e.exec_pf_large(bar0, bar1, tok_count, skip_df_commit, slot_id),
            Self::NemoChonk(e) => e.exec_pf_large(bar0, bar1, tok_count, skip_df_commit, slot_id),
            Self::Glimmer(e) => e.exec_pf_large(bar0, bar1, tok_count, skip_df_commit, slot_id),
            Self::MiniCpmO(e) => e.exec_pf_large(bar0, bar1, tok_count, skip_df_commit, slot_id),
        }
    }

    pub fn exec_pf_large_sample(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok_count: u32,
        skip_df_commit: bool,
        slot_id: u32,
    ) -> Result<(u32, u64), ExecError> {
        match self {
            Self::Glimmer(e) => e.exec_pf_large_sample(bar0, bar1, tok_count, skip_df_commit, slot_id),
            Self::MiniCpmO(e) => e.exec_pf_large_sample(bar0, bar1, tok_count, skip_df_commit, slot_id),
            Self::Qwen4(_) | Self::NemoChonk(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn set_mrope(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        slot_id: u32,
        rope_delta: i32,
        pos_thw_bytes: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(e) => e.set_mrope(bar0, bar1, slot_id, rope_delta, pos_thw_bytes),
            Self::MiniCpmO(e) => e.set_mrope(bar0, bar1, slot_id, rope_delta, pos_thw_bytes),
            Self::NemoChonk(_) | Self::Glimmer(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn upload_vis_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(e) => e.upload_vis_weight_chunk(bar0, bar1, vram_off, data),
            Self::NemoChonk(e) => e.upload_vis_weight_chunk(bar0, bar1, vram_off, data),
            Self::Glimmer(e) => e.upload_vis_weight_chunk(bar0, bar1, vram_off, data),
            Self::MiniCpmO(e) => e.upload_vis_weight_chunk(bar0, bar1, vram_off, data),
        }
    }

    pub fn upload_aud_weight_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::MiniCpmO(e) => e.upload_aud_weight_chunk(bar0, bar1, vram_off, data),
            Self::Qwen4(_) | Self::NemoChonk(_) | Self::Glimmer(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn stage_aud_mel(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u32,
        data: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::MiniCpmO(e) => e.stage_aud_mel(bar0, bar1, byte_off, data),
            Self::Qwen4(_) | Self::NemoChonk(_) | Self::Glimmer(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn exec_aud_encode(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        t_mel: u32,
        out_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        match self {
            Self::MiniCpmO(e) => e.exec_aud_encode(bar0, bar1, t_mel, out_buf),
            Self::Qwen4(_) | Self::NemoChonk(_) | Self::Glimmer(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn upload_embed_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        vram_off: u64,
        data: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
            Self::NemoChonk(e) => e.upload_embed_chunk(bar0, bar1, vram_off, data),
        }
    }

    pub fn step_nc_spec(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_tok: u32,
        depth: u32,
    ) -> Result<(u32, [u32; 8], u64), ExecError> {
        match self {
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
            Self::NemoChonk(e) => e.step_nc_spec(bar0, bar1, anchor_tok, depth),
        }
    }

    pub fn step_nc_pld(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        draft_toks: &[u32],
        span_lock: u32,
    ) -> Result<(u32, [u32; 8], u64), ExecError> {
        match self {
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
            Self::NemoChonk(e) => e.step_nc_pld(bar0, bar1, draft_toks, span_lock),
        }
    }

    pub fn step_nc_df16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_tok: u32,
        verify_b: u32,
    ) -> Result<(u32, [u32; 16], u64), ExecError> {
        match self {
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
            Self::NemoChonk(e) => e.step_nc_df16(bar0, bar1, anchor_tok, verify_b),
        }
    }

    pub fn step_gl_df16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        anchor_tok: u32,
        suffix: &[u32],
        tree_mode: u8,
    ) -> Result<(u32, [u32; 32], u64), ExecError> {
        match self {
            Self::Glimmer(e) => e.step_gl_df16(bar0, bar1, anchor_tok, suffix, tree_mode),
            Self::Qwen4(_) | Self::NemoChonk(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn step_gl_mb_df16(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        lane_slots: &[u32],
        anchors: &[u32],
    ) -> Result<([u8; 4], [u32; 64], u64), ExecError> {
        match self {
            Self::Glimmer(e) => e.step_gl_mb_df16(bar0, bar1, lane_slots, anchors),
            Self::Qwen4(_) | Self::NemoChonk(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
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
        match self {
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
            Self::NemoChonk(e) => {
                e.step_nc_mb_spec4(bar0, bar1, lane_slots, anchors, depth_req, lane_span_mask)
            }
        }
    }

    pub fn set_driftguard_cfg(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        cfg_raw: &[u8; 40],
        mask_opt: Option<&[u8]>,
    ) -> Result<u32, ExecError> {
        match self {
            Self::NemoChonk(e) => e.set_driftguard_cfg(bar0, bar1, cfg_raw, mask_opt),
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn stage_nc_teacher_embeds(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        embed_bytes: &[u8],
        seq_len: u32,
    ) -> Result<(), ExecError> {
        match self {
            Self::NemoChonk(e) => e.stage_nc_teacher_embeds(bar0, bar1, embed_bytes, seq_len),
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn exec_nc_teacher_run(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        seq_len: u32,
        anchors: &[u32],
        req_flags: u32,
        out_inline: &mut [u8],
    ) -> Result<(u32, u32, u64, u32, u32, u32), ExecError> {
        match self {
            Self::NemoChonk(e) => {
                e.exec_nc_teacher_run(bar0, bar1, seq_len, anchors, req_flags, out_inline)
            }
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn step_nc_teacher_read(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        section: u32,
        byte_offset: u64,
        dst_buf: &mut [u8],
    ) -> Result<u32, ExecError> {
        match self {
            Self::NemoChonk(e) => {
                e.step_nc_teacher_read(bar0, bar1, section, byte_offset, dst_buf)
            }
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn set_coprune_cfg(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        cfg: u32,
        accept_probs: Option<&[u8; 32]>,
    ) -> Result<(), ExecError> {
        match self {
            Self::NemoChonk(e) => e.set_coprune_cfg(bar0, bar1, cfg, accept_probs),
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn set_frspec_chunk(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u64,
        data: &[u8],
        draft_tiles: u32,
        commit: u32,
    ) -> Result<u64, ExecError> {
        match self {
            Self::NemoChonk(e) => e.set_frspec_chunk(bar0, bar1, byte_off, data, draft_tiles, commit),
            Self::Qwen4(_) | Self::Glimmer(_) | Self::MiniCpmO(_) => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn stage_vis_patches(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        byte_off: u32,
        data: &[u8],
    ) -> Result<(), ExecError> {
        match self {
            Self::Qwen4(e) => e.stage_vis_patches(bar0, bar1, byte_off, data),
            Self::NemoChonk(e) => e.stage_vis_patches(bar0, bar1, byte_off, data),
            Self::Glimmer(e) => e.stage_vis_patches(bar0, bar1, byte_off, data),
            Self::MiniCpmO(e) => e.stage_vis_patches(bar0, bar1, byte_off, data),
        }
    }

    pub fn exec_vis_encode(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        grid_h: u32,
        grid_w: u32,
        out_buf: &mut [u8],
    ) -> Result<(u32, u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.exec_vis_encode(bar0, bar1, grid_h, grid_w, out_buf),
            Self::NemoChonk(e) => e.exec_vis_encode(bar0, bar1, grid_h, grid_w, out_buf),
            Self::Glimmer(e) => e.exec_vis_encode(bar0, bar1, grid_h, grid_w, out_buf),
            Self::MiniCpmO(e) => e.exec_vis_encode(bar0, bar1, grid_h, grid_w, out_buf),
        }
    }

    pub fn step_tokens(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        pairs_bytes: &[u8],
        token_count: u32,
        want_sample: bool,
    ) -> Result<(u32, u64), ExecError> {
        match self {
            Self::Qwen4(e) => e.step_tokens(bar0, bar1, pairs_bytes, token_count, want_sample),
            Self::NemoChonk(e) => e.step_tokens(bar0, bar1, pairs_bytes, token_count, want_sample),
            Self::Glimmer(e) => e.step_tokens(bar0, bar1, pairs_bytes, token_count, want_sample),
            Self::MiniCpmO(e) => e.step_tokens(bar0, bar1, pairs_bytes, token_count, want_sample),
        }
    }


    pub fn minicpmo_step_token(
        &mut self,
        bar0: &MmioRegion,
        bar1: Option<&MmioRegion>,
        tok: u32,
        mask_controls: bool,
    ) -> Result<crate::minicpmo::MiniCpmOStep, ExecError> {
        match self {
            Self::MiniCpmO(e) => e.step_token(bar0, bar1, tok, mask_controls),
            _ => Err(ExecError::MissingStaticInfo),
        }
    }

    pub fn minicpmo_configure(&mut self, listen_id: u32, speak_id: u32, rope_delta: i32) {
        if let Self::MiniCpmO(e) = self {
            e.set_listen_speak(listen_id, speak_id);
            e.set_rope_delta(rope_delta);
        }
    }

    pub fn minicpmo_limits(&self) -> (u32, u32) {
        match self {
            Self::MiniCpmO(e) => {
                let (_, max_seq, _, pos, _, _, _) = e.cache_info();
                (pos, max_seq)
            }
            _ => (0, 0),
        }
    }

    pub fn shutdown(self, bar0: &MmioRegion, session: &mut chaos::gb202::gsp::GspSession) {
        match self {
            Self::Qwen4(e) => e.shutdown(bar0, session),
            Self::NemoChonk(e) => e.shutdown(bar0, session),
            Self::Glimmer(e) => e.shutdown(bar0, session),
            Self::MiniCpmO(e) => e.shutdown(bar0, session),
        }
    }
}
