//! Solo and continuous-batching decode / speculative verify RPCs and HiDraft page management.

use std::sync::Arc;
use std::time::Duration;

use chaos_ipc::MsgType;
use inference::ipc::{
    EngineKind, MAX_BATCH_SLOTS, STEP_MODE_DF_DRAFT, STEP_MODE_DF_VERIFY, STEP_MODE_GL_DF16,
    STEP_MODE_HIDRAFT_EXPORT, STEP_MODE_HIDRAFT_INSTALL, STEP_MODE_MB_DF_DRAFT,
    STEP_MODE_MB_DF_VERIFY, STEP_MODE_MB_STEP, STEP_MODE_NC_SPEC4, STEP_MODE_Q4_TREE_DRAFT,
    STEP_MODE_Q4_TREE_VERIFY, STEP_MODE_SAMPLE,
};
use inference::qwen4::format::{DF2_RING_CAP, DF2_WINDOW};

use super::{MappedModel, PayloadWriter, Q4TreeDraft, ReplySlice, ShmClient, advance_ple};

/// Per-active-slot HiDraft (`arxiv:2612.14420`) host-DDR5 drafter KV page store & ring tracker.
#[derive(Clone)]
pub(super) struct HiDraftSlot {
    pub(super) pages: Vec<Arc<[u8]>>,
    pub(super) installed_far_start: u32,
    pub(super) installed_slots: [u32; 24],
}

impl HiDraftSlot {
    pub(super) fn new() -> Self {
        Self {
            pages: Vec::new(),
            installed_far_start: u32::MAX,
            installed_slots: [u32::MAX; 24],
        }
    }

    pub(super) fn clear(&mut self) {
        self.pages.clear();
        self.installed_far_start = u32::MAX;
        self.installed_slots = [u32::MAX; 24];
    }

    pub(super) fn restore_from(&mut self, pages: &[Arc<[u8]>]) {
        self.pages.clear();
        self.pages.extend(pages.iter().cloned());
        self.installed_far_start = u32::MAX;
        self.installed_slots = [u32::MAX; 24];
    }
}

/// Plan `(orig_page, dst_vpage, ring_page)` installs for changed far slots (`<= 24`).
/// Applies 75% set-overlap hysteresis: when `far_start` has not moved and at most 6 of the 24
/// selected pages are absent from the currently installed set (`>= 18/24` hit rate), skips
/// re-shuffling the sorted ring slots (eliminating noisy bottom-tail churn) while refreshing
/// immediately whenever target attention moves to a new context region (`missing >= 7`).
pub(super) fn plan_hidraft_installs(
    slot: &HiDraftSlot,
    new_pos: usize,
    sel: &[u32; 26],
) -> Option<(u32, [u32; 24], Vec<(u32, u32, u32)>)> {
    if new_pos < DF2_WINDOW as usize {
        return None;
    }
    let count = (sel[0] as usize).min(24);
    if count < 24 {
        return None;
    }
    let local_start = ((new_pos - 512) & !63) as u32;
    let far_start = local_start.checked_sub(24 * 64)?;
    let far_vpage0 = far_start / 64;
    let ring_pages = DF2_RING_CAP / 64;
    let mut target_slots = [u32::MAX; 24];
    for j in 0..24 {
        let orig_page = sel[2 + j];
        if (orig_page as usize) >= slot.pages.len() {
            return None;
        }
        target_slots[j] = orig_page;
    }
    if slot.installed_far_start == far_start {
        let missing = target_slots
            .iter()
            .filter(|&&p| !slot.installed_slots.contains(&p))
            .count();
        if missing <= 6 {
            return Some((far_start, slot.installed_slots, Vec::new()));
        }
    }
    let mut installs = Vec::with_capacity(24);
    for (j, &orig_page) in target_slots.iter().enumerate() {
        if slot.installed_far_start == far_start && slot.installed_slots[j] == orig_page {
            continue;
        }
        let dst_vpage = far_vpage0 + j as u32;
        let ring_page = dst_vpage % ring_pages;
        installs.push((orig_page, dst_vpage, ring_page));
    }
    Some((far_start, target_slots, installs))
}

/// Low-level `ivshmem` bulk-capable IPC client talking to the Ring-0 `chaOS` unikernel.

impl ShmClient {
    /// Execute one autoregressive decode step for `cur_tok` and return `(next_tok, gpu_ns, new_prev2, new_prev1)`.
    pub fn decode_one(
        &mut self,
        model: &MappedModel,
        prev2: u32,
        prev1: u32,
        cur_tok: u32,
        eos_id: u32,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        {
            let bulk = self.bulk_mut(pair_bytes);
            model.fill_token_pair(prev2, prev1, cur_tok, bulk);
        }
        let mut p = PayloadWriter::new();
        p.u32(1).u32(STEP_MODE_SAMPLE);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated TokenStep reply".into());
        }
        let next_tok = rp.u32_at(0);
        let gpu_ns = rp.u64_at(4);
        let (np2, np1) = advance_ple(prev1, cur_tok, eos_id);
        self.slot_pos[0] += 1;
        if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[0] >= DF2_WINDOW as usize {
            self.hidraft_archive_completed(model, 0);
        }
        Ok((next_tok, gpu_ns, np2, np1))
    }

    /// Verify `batch - 1` candidate draft tokens (`2 <= batch <= 16`) starting from `anchor` via
    /// `STEP_MODE_DF_VERIFY` without invoking `STEP_MODE_DF_DRAFT`, returning
    /// `(accepted_tokens[1..=batch], dt_verify_ns, new_prev2, new_prev1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_draft_tokens(
        &mut self,
        model: &MappedModel,
        prev2: u32,
        prev1: u32,
        anchor: u32,
        draft_ids: &[u32; 15],
        batch: usize,
        eos_id: u32,
    ) -> Result<(Vec<u32>, u64, u32, u32), String> {
        let batch = batch.clamp(2, 16);
        let pair_bytes = model.pair_bytes();

        // Build (embed, ple) pairs for [anchor, draft_ids[0..batch-1]] and record rolling PLE history
        let mut hist_after = [(eos_id, eos_id); 16];
        let mut triples = [(0u32, 0u32, 0u32); 16];
        {
            let mut p2 = prev2;
            let mut p1 = prev1;
            for k in 0..batch {
                let tok = if k == 0 { anchor } else { draft_ids[k - 1] };
                triples[k] = (p2, p1, tok);
                (p2, p1) = advance_ple(p1, tok, eos_id);
                hist_after[k] = (p2, p1);
            }
            let pairs_len = batch * pair_bytes;
            let bulk = self.bulk_mut(pairs_len + 60);
            model.fill_token_pairs_par(&triples[..batch], &mut bulk[..pairs_len]);
            for (i, &did) in draft_ids.iter().enumerate() {
                let o = pairs_len + i * 4;
                bulk[o..o + 4].copy_from_slice(&did.to_le_bytes());
            }
        }

        // Target verify + commit (draft IDs staged in shm.bulk[pairs_len..pairs_len+60];
        // accepted tokens returned in shm.bulk[0..64] so IPC stays within 48 B Message::payload).
        let mut vp = PayloadWriter::new();
        vp.u32(batch as u32).u32(STEP_MODE_DF_VERIFY);
        let vresp = self.rpc(MsgType::TokenStep, vp.as_slice(), Duration::from_secs(30))?;
        let vrp = ReplySlice(vresp.payload_slice());
        if vrp.len() < 12 {
            return Err("truncated DfVerify reply".into());
        }
        let accept_len = (vrp.u32_at(0) as usize).clamp(1, batch);
        let dt_verify = vrp.u64_at(4);
        let (out_toks, hidraft_sel) = {
            let out_bulk = self.bulk_slice(64 + 26 * 4);
            let mut toks = Vec::with_capacity(accept_len);
            for i in 0..accept_len {
                toks.push(u32::from_le_bytes(out_bulk[i * 4..i * 4 + 4].try_into().unwrap()));
            }
            let mut hsel = [0u32; 26];
            for i in 0..26 {
                let o = 64 + i * 4;
                hsel[i] = u32::from_le_bytes(out_bulk[o..o + 4].try_into().unwrap());
            }
            (toks, hsel)
        };
        self.slot_pos[0] += accept_len;
        if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[0] >= DF2_WINDOW as usize {
            self.hidraft_archive_completed(model, 0);
            self.hidraft_apply_selection(model, 0, &hidraft_sel);
        }
        let (np2, np1) = hist_after[accept_len - 1];
        Ok((out_toks, dt_verify, np2, np1))
    }

    /// Draft 7 candidate tokens from `anchor` via on-GPU DFlash2 and return
    /// `(draft_ids[0..7], Option<confs[0..7]>, dt_draft_ns)`.
    pub fn draft_dflash2(
        &mut self,
        model: &MappedModel,
        anchor: u32,
    ) -> Result<([u32; 7], Option<[f32; 7]>, u64), String> {
        let embed_bytes = model.embed_bytes();
        if model.engine_kind() == EngineKind::NemoChonk {
            let depth = model.spec_draft_len().clamp(1, 7);
            let mut draft_ids = [0u32; 7];
            let mut total_ns = 0u64;
            let mut cur_tok = anchor;
            for step in 0..depth {
                {
                    let bulk = self.bulk_mut(embed_bytes);
                    model.fill_embed_only(cur_tok, bulk);
                }
                let mut dp = PayloadWriter::new();
                dp.u32(step as u32).u32(STEP_MODE_DF_DRAFT);
                let dresp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
                let drp = ReplySlice(dresp.payload_slice());
                if drp.len() < 36 {
                    return Err("truncated NemoChonk MTP draft reply".into());
                }
                let tok = drp.u32_at(0);
                draft_ids[step] = tok;
                total_ns = total_ns.saturating_add(drp.u64_at(28));
                cur_tok = tok;
            }
            return Ok((draft_ids, None, total_ns));
        }
        {
            let bulk = self.bulk_mut(embed_bytes);
            model.fill_embed_only(anchor, bulk);
        }
        let mut dp = PayloadWriter::new();
        dp.u32(anchor).u32(STEP_MODE_DF_DRAFT);
        let dresp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let drp = ReplySlice(dresp.payload_slice());
        if drp.len() < 36 {
            return Err("truncated DfDraft reply".into());
        }
        let mut draft_ids = [0u32; 7];
        for (i, slot) in draft_ids.iter_mut().enumerate() {
            *slot = drp.u32_at(i * 4);
        }
        let dt_draft = drp.u64_at(28);
        let confs = if drp.len() >= 44 && drp.0[43] == 0xDF {
            let mut c = [0.0f32; 7];
            for (i, slot) in c.iter_mut().enumerate() {
                *slot = (drp.0[36 + i] as f32) * (1.0 / 255.0);
            }
            Some(c)
        } else {
            None
        };
        Ok((draft_ids, confs, dt_draft))
    }

    /// Run Qwen4 DFlash-2 draft at `pos + pos_offset` and return the 16-node Bilinear Lattice
    /// Draft Tree (`tok[16]`, `parent[16]`, `depth[16]`, `anc_mask[16]`, `prob[16]`) + `gpu_ns`.
    pub fn draft_q4_tree(
        &mut self,
        model: &MappedModel,
        anchor: u32,
        pos_offset: u32,
    ) -> Result<(Q4TreeDraft, u64), String> {
        let embed_bytes = model.embed_bytes();
        {
            let bulk = self.bulk_mut(embed_bytes);
            model.fill_embed_only(anchor, bulk);
        }
        let mut dp = PayloadWriter::new();
        dp.u32(anchor).u32(STEP_MODE_Q4_TREE_DRAFT).u32(pos_offset);
        let dresp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let drp = ReplySlice(dresp.payload_slice());
        if drp.len() < 8 {
            return Err("truncated Q4TreeDraft reply".into());
        }
        let gpu_ns = drp.u64_at(0);
        let raw = self.bulk_slice(320);
        let mut t = Q4TreeDraft::default();
        for i in 0..16 {
            t.tok[i] = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            t.parent[i] = u32::from_le_bytes(raw[64 + i * 4..64 + i * 4 + 4].try_into().unwrap());
            t.depth[i] = u32::from_le_bytes(raw[128 + i * 4..128 + i * 4 + 4].try_into().unwrap());
            t.anc_mask[i] = u32::from_le_bytes(raw[192 + i * 4..192 + i * 4 + 4].try_into().unwrap());
            t.prob[i] = f32::from_le_bytes(raw[256 + i * 4..256 + i * 4 + 4].try_into().unwrap());
        }
        Ok((t, gpu_ns))
    }

    /// Verify a `batch`-node (`2 <= batch <= 16`) Qwen4 Bilinear Lattice Draft Tree via
    /// Tree-PLE + Tree-GDN + Tree-QSA + on-GPU tree accept + commit.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_q4_tree(
        &mut self,
        model: &MappedModel,
        prev2: u32,
        prev1: u32,
        tree: &Q4TreeDraft,
        batch: usize,
        eos_id: u32,
    ) -> Result<(Vec<u32>, u64, u32, u32), String> {
        let batch = batch.clamp(2, 16);
        let pair_bytes = model.pair_bytes();
        let mut hist_after = [(eos_id, eos_id); 16];
        let mut triples = [(0u32, 0u32, 0u32); 16];
        for k in 0..batch {
            let (p2, p1) = if k == 0 {
                (prev2, prev1)
            } else {
                hist_after[tree.parent[k] as usize]
            };
            let tok = tree.tok[k];
            triples[k] = (p2, p1, tok);
            hist_after[k] = advance_ple(p1, tok, eos_id);
        }
        {
            let pairs_len = batch * pair_bytes;
            let bulk = self.bulk_mut(pairs_len + 256);
            model.fill_token_pairs_par(&triples[..batch], &mut bulk[..pairs_len]);
            for i in 0..16 {
                let o = pairs_len + i * 4;
                bulk[o..o + 4].copy_from_slice(&tree.tok[i].to_le_bytes());
                bulk[o + 64..o + 68].copy_from_slice(&tree.parent[i].to_le_bytes());
                bulk[o + 128..o + 132].copy_from_slice(&tree.depth[i].to_le_bytes());
                bulk[o + 192..o + 196].copy_from_slice(&tree.anc_mask[i].to_le_bytes());
            }
        }
        let mut vp = PayloadWriter::new();
        vp.u32(batch as u32).u32(STEP_MODE_Q4_TREE_VERIFY);
        let vresp = self.rpc(MsgType::TokenStep, vp.as_slice(), Duration::from_secs(30))?;
        let vrp = ReplySlice(vresp.payload_slice());
        if vrp.len() < 12 {
            return Err("truncated Q4TreeVerify reply".into());
        }
        let accept_len = (vrp.u32_at(0) as usize).clamp(1, batch);
        let dt_verify = vrp.u64_at(4);
        let (out_toks, hidraft_sel) = {
            let out_bulk = self.bulk_slice(64 + 26 * 4);
            let mut toks = Vec::with_capacity(accept_len);
            for i in 0..accept_len {
                toks.push(u32::from_le_bytes(out_bulk[i * 4..i * 4 + 4].try_into().unwrap()));
            }
            let mut hsel = [0u32; 26];
            for i in 0..26 {
                let o = 64 + i * 4;
                hsel[i] = u32::from_le_bytes(out_bulk[o..o + 4].try_into().unwrap());
            }
            (toks, hsel)
        };
        self.slot_pos[0] += accept_len;
        if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[0] >= DF2_WINDOW as usize {
            self.hidraft_archive_completed(model, 0);
            self.hidraft_apply_selection(model, 0, &hidraft_sel);
        }
        // Advance rolling PLE history along the accepted input path [root, out_toks[0..acc-1]]
        let (mut np2, mut np1) = advance_ple(prev1, tree.tok[0], eos_id);
        for &tok in &out_toks[..accept_len.saturating_sub(1)] {
            (np2, np1) = advance_ple(np1, tok, eos_id);
        }
        Ok((out_toks, dt_verify, np2, np1))
    }

    /// Single-RPC, single-GPU-submit fused N-step MTP draft + verify (`depth in {3, 4, 6, 8, 108}`) +
    /// on-GPU rollback + MTP sync for NemoChonk (zero host embedding lookups or PCIe bulk uploads!).
    /// When `span_lock` is true, bit 31 tells Ring-0 DriftGuard to hold exact verification inside
    /// an active tool-call or LaTeX math/`\boxed{}` span.
    pub fn step_nc_spec(
        &mut self,
        anchor: u32,
        depth: u32,
        span_lock: bool,
    ) -> Result<(Vec<u32>, u64), String> {
        let depth_word = (depth & 0x7FFF_FFFF) | if span_lock { 0x8000_0000 } else { 0 };
        let mut dp = PayloadWriter::new();
        dp.u32(anchor).u32(STEP_MODE_NC_SPEC4).u32(depth_word);
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 44 {
            return Err("truncated NcSpec reply".into());
        }
        let max_d = if depth == 108 { 8usize } else { depth.clamp(3, 8) as usize };
        let accept = (rp.u32_at(0) as usize).clamp(1, max_d);
        let mut toks = Vec::with_capacity(accept);
        for i in 0..accept {
            toks.push(rp.u32_at(4 + i * 4));
        }
        let gpu_ns = rp.u64_at(36);
        self.slot_pos[0] += accept;
        Ok((toks, gpu_ns))
    }

    /// Single-RPC, single-GPU-submit lossless PLD/Suffix-Match direct verify (`2 <= depth <= 8`)
    /// + on-GPU accept/rollback + MTP KV sync (0 host embedding uploads, 0 MTP draft passes!).
    pub fn step_nc_pld(
        &mut self,
        anchor: u32,
        drafts: &[u32],
        span_lock: bool,
    ) -> Result<(Vec<u32>, u64), String> {
        let n_draft = drafts.len().min(7);
        let depth = (1 + n_draft) as u32;
        let arg0 = depth | if span_lock { 0x8000_0000 } else { 0 };
        let mut dp = PayloadWriter::new();
        dp.u32(arg0)
            .u32(inference::ipc::STEP_MODE_NC_VERIFY_PLD)
            .u32(anchor);
        for &t in &drafts[..n_draft] {
            dp.u32(t);
        }
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 44 {
            return Err("truncated NcPld reply".into());
        }
        let accept = (rp.u32_at(0) as usize).clamp(1, depth as usize);
        let mut toks = Vec::with_capacity(accept);
        for i in 0..accept {
            toks.push(rp.u32_at(4 + i * 4));
        }
        let gpu_ns = rp.u64_at(36);
        self.slot_pos[0] += accept;
        Ok((toks, gpu_ns))
    }

    /// Single-RPC, single-GPU-submit fused DFlash-2 (`tree_mode`: 0=tree32, 1=tree16, 2=lin16) for Muse Glimmer 1.5.
    pub fn step_gl_df16(&mut self, anchor: u32, suffix: &[u32], tree_mode: u8) -> Result<(Vec<u32>, u64), String> {
        let suf_len = if tree_mode == 0 { suffix.len().min(31) } else { 0 };
        if suf_len > 0 {
            let bulk = self.bulk_mut(suf_len * 4);
            for i in 0..suf_len {
                bulk[i * 4..i * 4 + 4].copy_from_slice(&suffix[i].to_le_bytes());
            }
        }
        let mut dp = PayloadWriter::new();
        let packed = (suf_len as u32) | ((tree_mode as u32) << 8);
        dp.u32(anchor).u32(STEP_MODE_GL_DF16).u32(packed);
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated GlDf16 reply".into());
        }
        let accept = (rp.u32_at(0) as usize).clamp(1, 32);
        let gpu_ns = rp.u64_at(4);
        let out_bulk = self.bulk_slice(128);
        let mut toks = Vec::with_capacity(accept);
        for i in 0..accept {
            toks.push(u32::from_le_bytes(out_bulk[i * 4..i * 4 + 4].try_into().unwrap()));
        }
        self.slot_pos[0] += accept;
        Ok((toks, gpu_ns))
    }

    /// Single-RPC, single-GPU-submit fused DFlash-2 (`block_size=16`, configurable verify `B=2..=16`)
    /// for Mistral 5 NemoChonk-Nano-95B.
    pub fn step_nc_df16(&mut self, anchor: u32, verify_b: u32) -> Result<(Vec<u32>, u64), String> {
        let vb = verify_b.clamp(2, 16);
        let mut dp = PayloadWriter::new();
        dp.u32(anchor).u32(inference::ipc::STEP_MODE_NC_DF16).u32(vb);
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated NcDf16 reply".into());
        }
        let accept = (rp.u32_at(0) as usize).clamp(1, vb as usize);
        let gpu_ns = rp.u64_at(4);
        let out_bulk = self.bulk_slice(64);
        let mut toks = Vec::with_capacity(accept);
        for i in 0..accept {
            toks.push(u32::from_le_bytes(out_bulk[i * 4..i * 4 + 4].try_into().unwrap()));
        }
        self.slot_pos[0] += accept;
        Ok((toks, gpu_ns))
    }

    /// Multi-slot DFlash-2 (`block_size=16`) speculative decode (`1 <= L <= 4` slots in 1 RPC)
    /// for Meta Muse-Glimmer-1.5-30B-NVFP4.
    /// Each lane tuple is `(slot_id, prev2, prev1, anchor_tok)`.
    #[allow(clippy::type_complexity)]
    pub fn step_gl_mb_df16(
        &mut self,
        lanes: &[(u32, u32, u32, u32)],
    ) -> Result<(Vec<(Vec<u32>, u32, u32)>, u64), String> {
        let l_cnt = lanes.len();
        if !(1..=4).contains(&l_cnt) {
            return Err(format!("invalid gl_mb_df16 lane count {l_cnt}"));
        }
        let mut packed_slots = 0u32;
        for (li, &(sid, _, _, _)) in lanes.iter().enumerate() {
            packed_slots |= (sid & 0xFF) << (li * 8);
        }
        let mut dp = PayloadWriter::new();
        dp.u32(l_cnt as u32)
            .u32(inference::ipc::STEP_MODE_GL_MB_DF16)
            .u32(packed_slots);
        for &(_, _, _, anchor_tok) in lanes {
            dp.u32(anchor_tok);
        }
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated GlMbDf16 reply".into());
        }
        let acc_raw = rp.u32_at(0).to_le_bytes();
        let gpu_ns = rp.u64_at(4);
        let obulk = ReplySlice(self.bulk_slice(256));
        let mut results = Vec::with_capacity(l_cnt);
        for (li, &(_, mut p2, mut p1, mut cur)) in lanes.iter().enumerate() {
            let acc = (acc_raw[li] as usize).clamp(1, 16);
            let mut toks = Vec::with_capacity(acc);
            for r in 0..acc {
                let t = obulk.u32_at((li * 16 + r) * 4);
                toks.push(t);
                p2 = p1;
                p1 = cur;
                cur = t;
            }
            results.push((toks, p2, p1));
        }
        Ok((results, gpu_ns))
    }


    /// Multi-slot MTP speculative decode (`1 <= L <= 8` slots, `depth in 2..=4`, `L * depth <= 16`)
    /// in 1 RPC for NemoChonk. Each lane tuple is `(slot_id, prev2, prev1, anchor_tok)`.
    #[allow(clippy::type_complexity)]
    pub fn step_nc_mb_spec4(
        &mut self,
        lanes: &[(u32, u32, u32, u32)],
        depth: usize,
        lane_span_mask: u32,
    ) -> Result<(Vec<(Vec<u32>, u32, u32)>, u64), String> {
        let l_cnt = lanes.len();
        if !(1..=MAX_BATCH_SLOTS).contains(&l_cnt)
            || !(2..=4).contains(&depth)
            || l_cnt * depth > 16
        {
            return Err(format!(
                "invalid nc_mb_spec4 config: lanes={l_cnt}, depth={depth}"
            ));
        }
        let mut packed_slots = 0u32;
        for (li, &(sid, _, _, _)) in lanes.iter().enumerate() {
            if sid >= MAX_BATCH_SLOTS as u32 {
                return Err(format!("invalid nc_mb_spec4 slot_id {sid}"));
            }
            packed_slots |= (sid & 0xF) << (li * 4);
        }
        let arg0 = (l_cnt as u32) | ((depth as u32) << 8) | ((lane_span_mask & 0xFF) << 16);
        let mut dp = PayloadWriter::new();
        dp.u32(arg0)
            .u32(inference::ipc::STEP_MODE_NC_MB_SPEC4)
            .u32(packed_slots);
        for &(_, _, _, anchor_tok) in lanes {
            dp.u32(anchor_tok);
        }
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 16 {
            return Err("truncated NcMbSpec4 reply".into());
        }
        let acc_raw = &rp.0[0..8];
        let gpu_ns = rp.u64_at(8);
        let obulk = ReplySlice(self.bulk_slice(128));
        let mut results = Vec::with_capacity(l_cnt);
        for (li, &(_, mut p2, mut p1, mut cur)) in lanes.iter().enumerate() {
            let acc = (acc_raw[li] as usize).clamp(1, depth);
            let mut toks = Vec::with_capacity(acc);
            for r in 0..acc {
                let t = obulk.u32_at((li * 4 + r) * 4);
                toks.push(t);
                p2 = p1;
                p1 = cur;
                cur = t;
            }
            results.push((toks, p2, p1));
        }
        Ok((results, gpu_ns))
    }


    /// Execute one simultaneous multi-slot forward + sample step across `1..=4` active slots.
    /// Each lane tuple is `(slot_id, prev2, prev1, cur_tok)`.
    pub fn step_multi_batch(
        &mut self,
        model: &MappedModel,
        lanes: &[(u32, u32, u32, u32)],
        use_t1: bool,
    ) -> Result<([u32; MAX_BATCH_SLOTS], u64), String> {
        let b = lanes.len();
        if b == 0 || b > MAX_BATCH_SLOTS {
            return Err(format!("invalid multi-batch size {b}"));
        }
        let pair_bytes = model.pair_bytes();
        {
            let bulk = self.bulk_mut(b * pair_bytes);
            for (bi, &(_sid, p2, p1, cur)) in lanes.iter().enumerate() {
                model.fill_token_pair(
                    p2,
                    p1,
                    cur,
                    &mut bulk[bi * pair_bytes..(bi + 1) * pair_bytes],
                );
            }
        }
        let mut p = PayloadWriter::new();
        p.u32(b as u32)
            .u32(STEP_MODE_MB_STEP)
            .u32(u32::from(use_t1));
        for &(sid, _, _, _) in lanes {
            p.u32(sid);
        }
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(60))?;
        let rp = ReplySlice(resp.payload_slice());
        let g_off = MAX_BATCH_SLOTS * 4;
        if rp.len() < g_off + 8 {
            return Err("truncated MbStep reply".into());
        }
        let mut out = [0u32; MAX_BATCH_SLOTS];
        for (bi, slot) in out.iter_mut().enumerate() {
            *slot = rp.u32_at(bi * 4);
        }
        let gpu_ns = rp.u64_at(g_off);
        for &(sid_u32, _, _, _) in lanes {
            let sid = (sid_u32 as usize).min(MAX_BATCH_SLOTS - 1);
            self.slot_pos[sid] += 1;
            if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[sid] >= DF2_WINDOW as usize {
                self.hidraft_archive_completed(model, sid);
            }
        }
        Ok((out, gpu_ns))
    }


    /// Each lane tuple is `(slot_id, prev2, prev1, anchor_tok, eos_id)`.
    /// Uses `k_blk = 8` for `L <= 4` and `k_blk = 4` for `L = 5..=8` so `L * k_blk <= 32`!
    #[allow(clippy::type_complexity)]
    pub fn decode_mb_dflash2(
        &mut self,
        model: &MappedModel,
        lanes: &[(u32, u32, u32, u32, u32)],
        k_blk: usize,
        use_t1: bool,
    ) -> Result<(Vec<(Vec<u32>, u32, u32)>, u64), String> {
        let l_cnt = lanes.len();
        if l_cnt == 0 || l_cnt > MAX_BATCH_SLOTS {
            return Err(format!("invalid mb_dflash2 lane count {l_cnt}"));
        }
        let max_k: usize = if l_cnt <= 4 { 8 } else { 4 };
        let k_blk = k_blk.clamp(2, max_k);
        let emb_bytes = model.embed_bytes();
        let pair_bytes = model.pair_bytes();

        // 1. Batched DFlash2 draft across all L lanes (embeddings + anchors[MAX_BATCH_SLOTS] in bulk)
        let emb_total = l_cnt * emb_bytes;
        let anc_bytes = MAX_BATCH_SLOTS * 4;
        {
            let bulk = self.bulk_mut(emb_total + anc_bytes);
            for (li, &(_, _, _, anchor_tok, _)) in lanes.iter().enumerate() {
                model.fill_embed_only(
                    anchor_tok,
                    &mut bulk[li * emb_bytes..(li + 1) * emb_bytes],
                );
                let ao = emb_total + li * 4;
                bulk[ao..ao + 4].copy_from_slice(&anchor_tok.to_le_bytes());
            }
        }
        let mut packed_slots = 0u64;
        for (li, &(sid, _, _, _, _)) in lanes.iter().enumerate() {
            packed_slots |= ((sid & 0xFF) as u64) << (li * 8);
        }
        let mut dp = PayloadWriter::new();
        dp.u32(l_cnt as u32)
            .u32(STEP_MODE_MB_DF_DRAFT)
            .u32(k_blk as u32)
            .u64(packed_slots);
        let dresp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30))?;
        let drp = ReplySlice(dresp.payload_slice());
        if drp.len() < 8 {
            return Err("truncated MbDfDraft reply".into());
        }
        let dt_draft = drp.u64_at(0);
        let mut draft_ids = [[0u32; 7]; MAX_BATCH_SLOTS];
        let dids_len = MAX_BATCH_SLOTS * 7 * 4;
        {
            let obulk = ReplySlice(self.bulk_slice(dids_len));
            for (li, lane_dids) in draft_ids.iter_mut().enumerate().take(l_cnt) {
                for (d, slot) in lane_dids.iter_mut().enumerate().take(k_blk - 1) {
                    *slot = obulk.u32_at((li * 7 + d) * 4);
                }
            }
        }

        // 2. Build (L * k_blk) token pairs in parallel + append draft_ids[MAX_BATCH_SLOTS][7] right after pairs in bulk
        let pairs_len = l_cnt * k_blk * pair_bytes;
        let mut hist_after = [[(0u32, 0u32); 8]; MAX_BATCH_SLOTS];
        let mut triples = Vec::with_capacity(l_cnt * k_blk);
        for (li, &(_, mut p2, mut p1, anchor_tok, eos_id)) in lanes.iter().enumerate() {
            for t in 0..k_blk {
                let tok = if t == 0 { anchor_tok } else { draft_ids[li][t - 1] };
                triples.push((p2, p1, tok));
                (p2, p1) = advance_ple(p1, tok, eos_id);
                hist_after[li][t] = (p2, p1);
            }
        }
        {
            let bulk = self.bulk_mut(pairs_len + dids_len);
            model.fill_token_pairs_par(&triples, &mut bulk[..pairs_len]);
            for (li, lane_dids) in draft_ids.iter().enumerate() {
                for (d, &did) in lane_dids.iter().enumerate() {
                    let o = pairs_len + (li * 7 + d) * 4;
                    bulk[o..o + 4].copy_from_slice(&did.to_le_bytes());
                }
            }
        }

        // 3. Target batched verify + per-lane exact commit
        let mut vp = PayloadWriter::new();
        vp.u32(l_cnt as u32)
            .u32(STEP_MODE_MB_DF_VERIFY)
            .u32(k_blk as u32)
            .u64(packed_slots)
            .u32(u32::from(use_t1));
        let vresp = self.rpc(MsgType::TokenStep, vp.as_slice(), Duration::from_secs(30))?;
        let vrp = ReplySlice(vresp.payload_slice());
        let g_off = MAX_BATCH_SLOTS * 4;
        if vrp.len() < g_off + 8 {
            return Err("truncated MbDfVerify reply".into());
        }
        let dt_verify = vrp.u64_at(g_off);
        let toks_len = MAX_BATCH_SLOTS * 8 * 4;
        let hd_len = MAX_BATCH_SLOTS * 26 * 4;
        let (results, hidraft_sels) = {
            let obulk = ReplySlice(self.bulk_slice(toks_len + hd_len));
            let mut res = Vec::with_capacity(l_cnt);
            let mut hsels = [[0u32; 26]; MAX_BATCH_SLOTS];
            for li in 0..l_cnt {
                let acc = (vrp.u32_at(li * 4) as usize).clamp(1, k_blk);
                let mut toks = Vec::with_capacity(acc);
                for t in 0..acc {
                    toks.push(obulk.u32_at((li * 8 + t) * 4));
                }
                for i in 0..26 {
                    hsels[li][i] = obulk.u32_at(toks_len + (li * 26 + i) * 4);
                }
                let (np2, np1) = hist_after[li][acc - 1];
                res.push((toks, np2, np1));
            }
            (res, hsels)
        };
        for (li, &(sid_u32, _, _, _, _)) in lanes.iter().enumerate() {
            let sid = (sid_u32 as usize).min(MAX_BATCH_SLOTS - 1);
            self.slot_pos[sid] += results[li].0.len();
            if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[sid] >= DF2_WINDOW as usize {
                self.hidraft_archive_completed(model, sid);
                self.hidraft_apply_selection(model, sid, &hidraft_sels[li]);
            }
        }
        Ok((results, dt_draft.saturating_add(dt_verify)))
    }

    /// Archive any newly completed 64-token DFlash2 pages from active slot `sid`'s GPU ring
    /// into Host DDR5 `self.hidraft_slots[sid].pages` (bounded to un-overwritten ring pages).
    pub(super) fn hidraft_archive_completed(&mut self, model: &MappedModel, sid: usize) {
        let cur_pages = self.slot_pos[sid] / 64;
        let have = self.hidraft_slots[sid].pages.len();
        if cur_pages <= have {
            return;
        }
        let ring_pages = (DF2_RING_CAP / 64) as usize;
        if cur_pages - have > ring_pages {
            return;
        }
        if self.hidraft_slots[sid].installed_far_start != u32::MAX {
            let safe_from = (self.slot_pos[sid].saturating_sub(512) & !63) / 64;
            if have < safe_from {
                return;
            }
        }
        let page_bytes = model.hidraft_page_bytes();
        if page_bytes == 0 {
            return;
        }
        let max_per_rpc = ((12 * 1024 * 1024) / page_bytes).clamp(1, 32);
        let mut p = have;
        while p < cur_pages {
            let n = (cur_pages - p).min(max_per_rpc);
            let mut req = PayloadWriter::new();
            req.u32(sid as u32)
                .u32(STEP_MODE_HIDRAFT_EXPORT)
                .u32(p as u32)
                .u32(n as u32);
            let Ok(resp) = self.rpc(MsgType::TokenStep, req.as_slice(), Duration::from_secs(10)) else {
                break;
            };
            let rp = ReplySlice(resp.payload_slice());
            let written = rp.u32_or(0, 0) as usize;
            if written != n * page_bytes {
                break;
            }
            let copied: Vec<Arc<[u8]>> = {
                let bulk = self.bulk_slice(written);
                (0..n)
                    .map(|i| Arc::<[u8]>::from(&bulk[i * page_bytes..(i + 1) * page_bytes]))
                    .collect()
            };
            self.hidraft_slots[sid].pages.extend(copied);
            p += n;
        }
    }

    /// Apply target middle-layer top-24 far page selection to slot `sid`'s DFlash2 ring,
    /// uploading ONLY slots whose `(orig_page, dst_vpage)` changed since the previous round.
    fn hidraft_apply_selection(&mut self, model: &MappedModel, sid: usize, sel: &[u32; 26]) {
        let Some((far_start, target_slots, installs)) =
            plan_hidraft_installs(&self.hidraft_slots[sid], self.slot_pos[sid], sel)
        else {
            return;
        };
        if installs.is_empty() {
            return;
        }
        let page_bytes = model.hidraft_page_bytes();
        if page_bytes == 0 {
            return;
        }
        let max_per_rpc = ((12 * 1024 * 1024) / (page_bytes + 16)).clamp(1, 24);
        let mut idx = 0usize;
        let mut total_dma_ns = 0u64;
        while idx < installs.len() {
            let n = (installs.len() - idx).min(max_per_rpc);
            let hdr_bytes = n * 16;
            let total_bytes = hdr_bytes + n * page_bytes;
            {
                let page_refs: Vec<Arc<[u8]>> = installs[idx..idx + n]
                    .iter()
                    .map(|&(orig_page, _, _)| Arc::clone(&self.hidraft_slots[sid].pages[orig_page as usize]))
                    .collect();
                let bulk = self.bulk_mut(total_bytes);
                for (i, &(orig_page, dst_vpage, ring_page)) in
                    installs[idx..idx + n].iter().enumerate()
                {
                    let ho = i * 16;
                    bulk[ho..ho + 4].copy_from_slice(&orig_page.to_le_bytes());
                    bulk[ho + 4..ho + 8].copy_from_slice(&dst_vpage.to_le_bytes());
                    bulk[ho + 8..ho + 12].copy_from_slice(&ring_page.to_le_bytes());
                    bulk[ho + 12..ho + 16].copy_from_slice(&0u32.to_le_bytes());
                    let po = hdr_bytes + i * page_bytes;
                    bulk[po..po + page_bytes].copy_from_slice(&page_refs[i]);
                }
            }
            let mut req = PayloadWriter::new();
            req.u32(sid as u32)
                .u32(STEP_MODE_HIDRAFT_INSTALL)
                .u32(n as u32);
            match self.rpc(MsgType::TokenStep, req.as_slice(), Duration::from_secs(10)) {
                Ok(resp) => {
                    total_dma_ns =
                        total_dma_ns.saturating_add(ReplySlice(resp.payload_slice()).u64_or(0, 0));
                }
                Err(_) => return,
            }
            idx += n;
        }
        self.hidraft_slots[sid].installed_far_start = far_start;
        self.hidraft_slots[sid].installed_slots = target_slots;
        self.hidraft_installs_total = self.hidraft_installs_total.saturating_add(1);
        self.hidraft_pages_installed_total = self
            .hidraft_pages_installed_total
            .saturating_add(installs.len() as u64);
        if self.hidraft_installs_total <= 8 || (self.hidraft_installs_total & 31) == 0 {
            eprintln!(
                "[hidraft] slot={} pos={} far_start={} installed={}/24 pages (total_rounds={} total_pages={} dma={:.2}ms sel={:?})",
                sid,
                self.slot_pos[sid],
                far_start,
                installs.len(),
                self.hidraft_installs_total,
                self.hidraft_pages_installed_total,
                (total_dma_ns as f64) / 1e6,
                &target_slots[..8],
            );
        }
    }
}
