//! Model weight streaming, Ring-0 ViT upload/exec, mRoPE, CoPrune/DriftGuard/FR-Spec config,
//! and NemoChonk `CHNCFEAT` teacher dump RPCs.

use std::path::Path;
use std::time::{Duration, Instant};

use chaos_ipc::{BULK_CHUNK_MAX, BULK_OFFSET, MsgType};
use inference::ipc::{
    EngineKind, STEP_MODE_AUD_EXEC, STEP_MODE_AUD_STAGE, STEP_MODE_AUD_UPLOAD,
    STEP_MODE_DF_MASK_INIT, STEP_MODE_EMBED_UPLOAD, STEP_MODE_SET_MROPE, STEP_MODE_VIS_EXEC,
    STEP_MODE_VIS_STAGE, STEP_MODE_VIS_UPLOAD, SamplingParams,
};

use crate::audio::{PreprocessedAudio, pack_minicpmo_audio_weights};
use crate::vision::{PreprocessedImage, VisionBackend};
use super::{MappedModel, PayloadWriter, ReplySlice, ShmClient};

impl ShmClient {
    /// Stream the GDDR7 weight backbone (and optional Ring-0 ViT weights) into the GPU
    /// and finalize all pre-recorded compute graphs.
    pub fn load_model(
        &mut self,
        model: &MappedModel,
        max_seq_len: u32,
        loop_depth: u32,
        weights_already_loaded: bool,
        vision_safetensors: Option<&Path>,
        audio_safetensors: Option<&Path>,
    ) -> Result<u32, String> {
        let t0 = Instant::now();
        if let Ok((cache_slots, eff_max_seq, kv_tok_bytes)) = self.query_cache_info() {
            if let Some(guest_eng) = self.guest_engine
                && guest_eng != model.engine_kind()
            {
                return Err(format!(
                    "engine mismatch: guest booted {} kernels, but --model-bin is {}",
                    guest_eng.as_str(),
                    model.engine_kind().as_str()
                ));
            }
            if self.guest_model_loaded {
                let _ = self.reset_session(SamplingParams::default(), 1, loop_depth);
                self.apply_env_clock_offsets();
                self.apply_env_power_limit();
                self.maybe_prefetch_park_buf();
                eprintln!(
                    "[load] REATTACHED ({}) in {:.2}s (model already resident in VRAM, prefix_slots={}, max_seq={}, kv_row={}B, pf_cap={})",
                    model.engine_kind().as_str(),
                    t0.elapsed().as_secs_f64(),
                    cache_slots,
                    eff_max_seq,
                    kv_tok_bytes,
                    self.pf_cap,
                );
                return Ok(0);
            }
        }
        let bytes = model.as_bytes();
        let hdr_len = model.header_len();
        if hdr_len == 0 {
            return Err("invalid model header".into());
        }
        let want_flags: u32 = u32::from(vision_safetensors.is_some())
            | (u32::from(audio_safetensors.is_some()) << 1);

        // 1. ModelInit
        self.bulk_mut(hdr_len).copy_from_slice(&bytes[0..hdr_len]);
        let mut init_p = PayloadWriter::new();
        init_p
            .u32(hdr_len as u32)
            .u32(max_seq_len)
            .u32(loop_depth)
            .u32(want_flags);
        let _ = self.rpc(MsgType::ModelInit, init_p.as_slice(), Duration::from_secs(30))?;

        // 2. Stream Region A via 2-slot ping-pong async ivshmem + CE DMA (2 x 7 MiB inside 16 MiB shm)
        if !weights_already_loaded {
            const ASYNC_CHUNK: usize = 7 * 1024 * 1024;
            let use_async = self.len >= BULK_OFFSET + 2 * ASYNC_CHUNK;
            let chunk_cap = if use_async { ASYNC_CHUNK } else { BULK_CHUNK_MAX };
            let vram_off_file = model.vram_file_off();
            let total = model.vram_total_bytes() as usize;
            model.advise_region_a_sequential(vram_off_file, total as u64);
            let mut off = 0usize;
            let mut chunk_idx = 0usize;
            let mut in_flight: [Option<u64>; 2] = [None, None];
            let mut last_log = Instant::now();
            while off < total {
                let slot = chunk_idx & 1;
                if let Some(prev_seq) = in_flight[slot].take() {
                    let _ = self.wait_reply(MsgType::ModelChunk, prev_seq, Duration::from_secs(30))?;
                }
                let chunk = (total - off).min(chunk_cap);
                let bulk_off = if use_async { slot * ASYNC_CHUNK } else { 0 };
                model.read_region_a_chunk(
                    vram_off_file + (off as u64),
                    self.bulk_mut_at(bulk_off, chunk),
                )?;
                let mut p = PayloadWriter::new();
                p.u64(off as u64).u32(chunk as u32);
                if use_async {
                    p.u32(bulk_off as u32).u32(slot as u32);
                    let seq = self.push_req(MsgType::ModelChunk, p.as_slice(), Duration::from_secs(30))?;
                    in_flight[slot] = Some(seq);
                } else {
                    let _ = self.rpc(MsgType::ModelChunk, p.as_slice(), Duration::from_secs(30))?;
                }
                off += chunk;
                chunk_idx += 1;
                if last_log.elapsed() >= Duration::from_secs(1) || off == total {
                    let dt = t0.elapsed().as_secs_f64().max(1e-6);
                    let gbps = (off as f64) / (1024.0 * 1024.0 * 1024.0) / dt;
                    eprintln!(
                        "[load] {:.2}/{:.2} GiB streamed to GB202 GDDR7 ({:.2} GiB/s)",
                        (off as f64) / (1024.0 * 1024.0 * 1024.0),
                        (total as f64) / (1024.0 * 1024.0 * 1024.0),
                        gbps
                    );
                    last_log = Instant::now();
                }
            }
            // Drain any remaining in-flight async chunk acks in submission order.
            let first_drain = chunk_idx & 1;
            for s in [first_drain, first_drain ^ 1] {
                if let Some(seq) = in_flight[s].take() {
                    let _ = self.wait_reply(MsgType::ModelChunk, seq, Duration::from_secs(30))?;
                }
            }

            // Release Linux page cache for Region A immediately so host RAM stays minimal!
            model.release_backbone_page_cache();

            // 2a. Stream BF16 tok_embeddings to GB202 GDDR7 for NemoChonk single-submit chained MTP.
            if model.engine_kind() == EngineKind::NemoChonk && model.spec_draft_len() > 0 {
                let emb = model.embed_table_bytes();
                if !emb.is_empty() {
                    let te = Instant::now();
                    let etotal = emb.len();
                    let mut eoff = 0usize;
                    while eoff < etotal {
                        let chunk = (etotal - eoff).min(BULK_CHUNK_MAX);
                        self.bulk_mut(chunk).copy_from_slice(&emb[eoff..eoff + chunk]);
                        let mut ep = PayloadWriter::new();
                        ep.u32(chunk as u32)
                            .u32(STEP_MODE_EMBED_UPLOAD)
                            .u64(eoff as u64);
                        let _ = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(30))?;
                        eoff += chunk;
                    }
                    let edt = te.elapsed().as_secs_f64().max(1e-6);
                    eprintln!(
                        "[load] {:.2} MiB BF16 tok_embeddings streamed to GB202 GDDR7 ({:.2} GiB/s)",
                        (etotal as f64) / (1024.0 * 1024.0),
                        (etotal as f64) / (1024.0 * 1024.0 * 1024.0) / edt,
                    );
                }
            }

            // 2b. Optional Ring-0 ViT BF16 weights, streamed and freed immediately.
            if let Some(vpath) = vision_safetensors {
                let backend = VisionBackend::from_engine(model.engine_kind())
                    .ok_or_else(|| format!("vision not yet enabled for {}", model.engine_kind().as_str()))?;
                let vblob = backend.pack_weights_bf16(vpath, model.hidden_size())?;
                let tv = Instant::now();
                let vtotal = vblob.len();
                let mut voff = 0usize;
                while voff < vtotal {
                    let chunk = (vtotal - voff).min(BULK_CHUNK_MAX);
                    self.bulk_mut(chunk).copy_from_slice(&vblob[voff..voff + chunk]);
                    let mut vp = PayloadWriter::new();
                    vp.u32(chunk as u32)
                        .u32(STEP_MODE_VIS_UPLOAD)
                        .u64(voff as u64);
                    let _ = self.rpc(MsgType::TokenStep, vp.as_slice(), Duration::from_secs(30))?;
                    voff += chunk;
                }
                let vdt = tv.elapsed().as_secs_f64().max(1e-6);
                eprintln!(
                    "[load] {:.2} MiB Ring-0 ViT weights streamed to GB202 GDDR7 ({:.2} GiB/s)",
                    (vtotal as f64) / (1024.0 * 1024.0),
                    (vtotal as f64) / (1024.0 * 1024.0 * 1024.0) / vdt,
                );
            }

            // 2c. Optional Ring-0 APM (Whisper-medium) BF16 audio weights, streamed and freed immediately.
            if let Some(apath) = audio_safetensors {
                if model.engine_kind() != EngineKind::MiniCpmO {
                    return Err(format!(
                        "Ring-0 audio encoder not supported for {}",
                        model.engine_kind().as_str()
                    ));
                }
                let ablob = pack_minicpmo_audio_weights(apath)?;
                let ta = Instant::now();
                let atotal = ablob.len();
                let mut aoff = 0usize;
                while aoff < atotal {
                    let chunk = (atotal - aoff).min(BULK_CHUNK_MAX);
                    self.bulk_mut(chunk).copy_from_slice(&ablob[aoff..aoff + chunk]);
                    let mut ap = PayloadWriter::new();
                    ap.u32(chunk as u32)
                        .u32(STEP_MODE_AUD_UPLOAD)
                        .u64(aoff as u64);
                    let _ = self.rpc(MsgType::TokenStep, ap.as_slice(), Duration::from_secs(30))?;
                    aoff += chunk;
                }
                let adt = ta.elapsed().as_secs_f64().max(1e-6);
                eprintln!(
                    "[load] {:.2} MiB Ring-0 APM audio weights streamed to GB202 GDDR7 ({:.2} GiB/s)",
                    (atotal as f64) / (1024.0 * 1024.0),
                    (atotal as f64) / (1024.0 * 1024.0 * 1024.0) / adt,
                );
            }
        }

        // 3. Finalize pre-recorded QMD compute graph
        let fin = self.rpc(MsgType::ModelFinalize, &[], Duration::from_secs(30))?;
        let n_qmds = ReplySlice(fin.payload_slice()).u32_or(0, 0);
        let mut has_df2 = false;
        let mut effective_loop = 1u32;
        if let Some(hdr) = model.header() {
            if hdr.dflash2.present != 0 {
                has_df2 = true;
                let mask_id = hdr.dflash2.mask_token_id;
                let eb = hdr.embed_bytes();
                {
                    let bulk = self.bulk_mut(eb);
                    model.fill_embed_only(mask_id, bulk);
                }
                let mut mp = PayloadWriter::new();
                mp.u32(mask_id).u32(STEP_MODE_DF_MASK_INIT);
                let _ = self.rpc(MsgType::TokenStep, mp.as_slice(), Duration::from_secs(10))?;
            }
            if hdr.loop_adapter.present != 0 {
                effective_loop = if loop_depth == 0 {
                    hdr.loop_adapter.num_passes
                } else {
                    loop_depth.clamp(1, hdr.loop_adapter.num_passes)
                };
            }
        }
        if let Some(gh) = model.gl_header()
            && gh.has_dflash2()
        {
            has_df2 = true;
        }
        let (cache_slots, eff_max_seq, kv_tok_bytes) =
            self.query_cache_info().unwrap_or((0, max_seq_len, 512));
        self.apply_env_clock_offsets();
        self.apply_env_power_limit();
        self.maybe_prefetch_park_buf();
        eprintln!(
            "[load] READY ({}) in {:.2}s ({} pre-recorded sm_120a QMDs, dflash2={}, loop_T={}, prefix_slots={}, max_seq={}, kv_row={}B, pf_cap={})",
            model.engine_kind().as_str(),
            t0.elapsed().as_secs_f64(),
            n_qmds,
            has_df2,
            effective_loop,
            cache_slots,
            eff_max_seq,
            kv_tok_bytes,
            self.pf_cap,
        );
        Ok(n_qmds)
    }


    /// Encode one preprocessed image (`patches_bf16`, `grid_h`, `grid_w`) on the Ring-0
    /// Blackwell Tensor Core ViT and return `(embeds_bf16, gpu_ns)`.
    pub fn encode_vision_gpu(
        &mut self,
        img: &PreprocessedImage,
        out_hidden: usize,
    ) -> Result<(Vec<u8>, u64), String> {
        let total = img.patches_bf16.len();
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(BULK_CHUNK_MAX);
            self.bulk_mut(chunk)
                .copy_from_slice(&img.patches_bf16[off..off + chunk]);
            let mut sp = PayloadWriter::new();
            sp.u32(chunk as u32)
                .u32(STEP_MODE_VIS_STAGE)
                .u32(off as u32);
            let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
            off += chunk;
        }
        let mut ep = PayloadWriter::new();
        ep.u32(img.grid_h).u32(STEP_MODE_VIS_EXEC).u32(img.grid_w);
        let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated VisExec reply".into());
        }
        let n_merged = rp.u32_at(0) as usize;
        let gpu_ns = rp.u64_at(4);
        let out_bytes = n_merged
            .checked_mul(out_hidden)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "vision output byte size overflow".to_string())?;
        if BULK_OFFSET.saturating_add(out_bytes) > self.len {
            return Err(format!(
                "vision output {out_bytes}B exceeds ivshmem bulk capacity {}",
                self.len.saturating_sub(BULK_OFFSET)
            ));
        }
        let embeds_bf16 = self.bulk_slice(out_bytes).to_vec();
        Ok((embeds_bf16, gpu_ns))
    }

    /// Encode one preprocessed audio log-mel chunk (`mel_bf16`, `t_mel`) on the Ring-0
    /// Blackwell Tensor Core APM (Whisper-medium + projection + AvgPool1d(5)) and return
    /// `(embeds_bf16, gpu_ns)`.
    pub fn encode_audio_gpu(
        &mut self,
        aud: &PreprocessedAudio,
        out_hidden: usize,
    ) -> Result<(Vec<u8>, u64), String> {
        let total = aud.mel_bf16.len();
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(BULK_CHUNK_MAX);
            self.bulk_mut(chunk)
                .copy_from_slice(&aud.mel_bf16[off..off + chunk]);
            let mut sp = PayloadWriter::new();
            sp.u32(chunk as u32)
                .u32(STEP_MODE_AUD_STAGE)
                .u32(off as u32);
            let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
            off += chunk;
        }
        let mut ep = PayloadWriter::new();
        ep.u32(aud.t_mel).u32(STEP_MODE_AUD_EXEC);
        let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated AudExec reply".into());
        }
        let n_out = rp.u32_at(0) as usize;
        let gpu_ns = rp.u64_at(4);
        let out_bytes = n_out
            .checked_mul(out_hidden)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| "audio output byte size overflow".to_string())?;
        if BULK_OFFSET.saturating_add(out_bytes) > self.len {
            return Err(format!(
                "audio output {out_bytes}B exceeds ivshmem bulk capacity {}",
                self.len.saturating_sub(BULK_OFFSET)
            ));
        }
        let embeds_bf16 = self.bulk_slice(out_bytes).to_vec();
        Ok((embeds_bf16, gpu_ns))
    }

    /// Upload 3D mRoPE positions (`pos_thw[i] = [t, h, w]`) for the next prefill batch on
    /// `slot_id` and record `rope_delta` for subsequent 1D decode steps.
    pub fn set_mrope(
        &mut self,
        slot_id: u32,
        rope_delta: i32,
        pos_thw: &[[u32; 3]],
    ) -> Result<(), String> {
        let count = pos_thw.len();
        if count > 4096 {
            return Err(format!("mRoPE batch {count} exceeds 4096"));
        }
        if count > 0 {
            let bulk = self.bulk_mut(count * 12);
            for (i, &[t, h, w]) in pos_thw.iter().enumerate() {
                let o = i * 12;
                bulk[o..o + 4].copy_from_slice(&t.to_le_bytes());
                bulk[o + 4..o + 8].copy_from_slice(&h.to_le_bytes());
                bulk[o + 8..o + 12].copy_from_slice(&w.to_le_bytes());
            }
        }
        let mut p = PayloadWriter::new();
        p.u32(count as u32)
            .u32(STEP_MODE_SET_MROPE)
            .i32(rope_delta)
            .u32(slot_id);
        let _ = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        Ok(())
    }

    /// Prefill a multimodal prompt on slot 0 with vision embedding injection and exact 3D mRoPE.
    #[allow(clippy::too_many_arguments)]

    /// Return the last CoPrune / AcceptMoE config installed on the Ring-0 NemoChonk engine.
    #[inline]
    pub fn nc_coprune_cfg(&self) -> u32 {
        self.nc_coprune_cfg
    }

    /// Return the last DriftGuard + AdaptiveSpec config installed on the Ring-0 NemoChonk engine.
    #[inline]
    pub fn nc_driftguard_cfg(&self) -> inference::nemochonk::NcDriftGuardCfg {
        self.nc_driftguard_cfg
    }

    /// Install opt-in DriftGuard (`arXiv:2612.19204`) + AdaptiveSpec (`arXiv:2609.02897`) config
    /// and (when enabled) upload the 32 KiB protected-vocabulary bitmask once at boot.
    pub fn set_driftguard_cfg(
        &mut self,
        cfg: inference::nemochonk::NcDriftGuardCfg,
        mask: Option<&[u8]>,
    ) -> Result<u32, String> {
        let mask_len = if let Some(m) = mask {
            if m.len() != inference::nemochonk::DRIFTGUARD_MASK_BYTES {
                return Err(format!(
                    "invalid DriftGuard bitmask length {} (expected {})",
                    m.len(),
                    inference::nemochonk::DRIFTGUARD_MASK_BYTES
                ));
            }
            self.bulk_mut(m.len()).copy_from_slice(m);
            m.len() as u32
        } else {
            0u32
        };
        let ipc_bytes = cfg.to_ipc_bytes();
        let mut dp = PayloadWriter::new();
        dp.u32(mask_len)
            .u32(inference::ipc::STEP_MODE_SET_DRIFTGUARD);
        dp.push_bytes(&ipc_bytes);
        let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(5))?;
        self.nc_driftguard_cfg = cfg;
        let flags = ReplySlice(resp.payload_slice()).u32_or(0, cfg.flags);
        Ok(flags)
    }

    /// Execute one prefill-speed (`L <= 1024`) NemoChonk teacher feature + top-64 exact INT8 logit
    /// dump on transient slot 0, returning a self-describing `CHNCFEAT` v1 binary payload.
    /// Always cleans up slot 0 afterwards (never corrupts prefix cache or live serving).
    pub fn nc_teacher_dump(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        anchors: &[u32],
        req_flags: u32,
    ) -> Result<Vec<u8>, String> {
        use inference::ipc::{
            STEP_MODE_NC_TEACHER_READ, STEP_MODE_NC_TEACHER_RUN, TEACHER_DSA_LAYERS,
            TEACHER_FLAG_GDP_S, TEACHER_FLAGS_ALL, TEACHER_GDP_LAYERS, TEACHER_HEADER_BYTES,
            TEACHER_MAGIC, TEACHER_MAX_ANCHORS, TEACHER_MAX_SEQ, TEACHER_MIN_SEQ,
            TEACHER_NUM_SLOTS, TEACHER_SECTION_CLEANUP, TEACHER_SECTION_DF_TAPS,
            TEACHER_SECTION_DSA_KV, TEACHER_SECTION_GDP_S, TEACHER_TOP_K, TEACHER_VERSION,
            f32_to_bf16_rne,
        };
        use inference::nemochonk::DSA_KV_ROW_BYTES;

        if model.engine_kind() != EngineKind::NemoChonk {
            return Err("dash_teacher_dump is only supported on NemoChonk engine".to_string());
        }
        let l = tokens.len();
        let m = anchors.len();
        if !(TEACHER_MIN_SEQ..=TEACHER_MAX_SEQ).contains(&l) {
            return Err(format!(
                "tokens length {l} out of range [{TEACHER_MIN_SEQ}, {TEACHER_MAX_SEQ}]"
            ));
        }
        if m == 0 || m > TEACHER_MAX_ANCHORS {
            return Err(format!(
                "anchors length {m} out of range [1, {TEACHER_MAX_ANCHORS}]"
            ));
        }
        let vocab = model.vocab_size() as u32;
        for (i, &tok) in tokens.iter().enumerate() {
            if tok >= vocab {
                return Err(format!("tokens[{i}]={tok} >= vocab_size={vocab}"));
            }
        }
        let flags = req_flags & TEACHER_FLAGS_ALL;
        let need_gdp = (flags & TEACHER_FLAG_GDP_S) != 0;
        let mut prev_a: Option<u32> = None;
        for (i, &a) in anchors.iter().enumerate() {
            if a == 0 || (a as usize) + TEACHER_NUM_SLOTS >= l {
                return Err(format!(
                    "anchors[{i}]={a} out of range [1, {}]",
                    l.saturating_sub(TEACHER_NUM_SLOTS + 1)
                ));
            }
            if let Some(pa) = prev_a
                && a <= pa
            {
                return Err(format!(
                    "anchors must be strictly increasing (anchors[{i}]={a} <= {pa})"
                ));
            }
            if need_gdp && (a < 16 || (a % 16) != 0) {
                return Err(format!(
                    "anchors[{i}]={a} must be >= 16 and divisible by 16 when GDP_S flag (0x08) is set"
                ));
            }
            prev_a = Some(a);
        }

        let eb = model.embed_bytes();
        let emb_bytes = l * eb;
        let in_bytes = emb_bytes + m * 4;
        if BULK_OFFSET + in_bytes > self.len {
            return Err(format!(
                "teacher dump input ({in_bytes} B) exceeds SHM bulk window"
            ));
        }
        {
            let bulk = self.bulk_mut(in_bytes);
            for (i, &tok) in tokens.iter().enumerate() {
                model.fill_embed_only(tok, &mut bulk[i * eb..(i + 1) * eb]);
            }
            for (i, &a) in anchors.iter().enumerate() {
                let o = emb_bytes + i * 4;
                bulk[o..o + 4].copy_from_slice(&a.to_le_bytes());
            }
        }

        let mut dp = PayloadWriter::new();
        dp.u32(l as u32)
            .u32(STEP_MODE_NC_TEACHER_RUN)
            .u32(m as u32)
            .u32(flags);
        let run_res = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(30));
        let build_res: Result<Vec<u8>, String> = (|| {
            let resp = run_res?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() < 28 {
                return Err(format!(
                    "short TeacherRun reply ({} B, expected 28 B)",
                    rp.len()
                ));
            }
            let actual_flags = rp.u32_at(0);
            let inline_bytes = rp.u32_at(4) as usize;
            let gpu_ns = rp.u64_at(8);
            let dsa_bytes = rp.u32_at(16) as usize;
            let gdp_bytes = rp.u32_at(20) as usize;
            let df_taps_f32_bytes = rp.u32_at(24) as usize;
            if (df_taps_f32_bytes & 3) != 0 {
                return Err(format!(
                    "unaligned df_taps_f32_bytes ({df_taps_f32_bytes})"
                ));
            }
            let df_taps_bf16_bytes = df_taps_f32_bytes / 2;

            let total_bytes = TEACHER_HEADER_BYTES
                + m * 4
                + inline_bytes
                + dsa_bytes
                + gdp_bytes
                + df_taps_bf16_bytes;
            let mut out = Vec::with_capacity(total_bytes);

            // 64-byte CHNCFEAT v1 header
            out.extend_from_slice(&TEACHER_MAGIC);
            out.extend_from_slice(&TEACHER_VERSION.to_le_bytes());
            out.extend_from_slice(&actual_flags.to_le_bytes());
            out.extend_from_slice(&(l as u32).to_le_bytes());
            out.extend_from_slice(&(m as u32).to_le_bytes());
            out.extend_from_slice(&(model.hidden_size() as u32).to_le_bytes());
            out.extend_from_slice(&(TEACHER_NUM_SLOTS as u32).to_le_bytes());
            out.extend_from_slice(&(TEACHER_TOP_K as u32).to_le_bytes());
            out.extend_from_slice(&[
                TEACHER_DSA_LAYERS[0],
                TEACHER_DSA_LAYERS[1],
                TEACHER_DSA_LAYERS[2],
                TEACHER_DSA_LAYERS.len() as u8,
            ]);
            out.extend_from_slice(&[
                TEACHER_GDP_LAYERS[0],
                TEACHER_GDP_LAYERS[1],
                TEACHER_GDP_LAYERS[2],
                TEACHER_GDP_LAYERS.len() as u8,
            ]);
            out.extend_from_slice(&(DSA_KV_ROW_BYTES as u32).to_le_bytes());
            out.extend_from_slice(&gpu_ns.to_le_bytes());
            out.extend_from_slice(&(total_bytes as u64).to_le_bytes());
            debug_assert_eq!(out.len(), TEACHER_HEADER_BYTES);

            // 1. Anchors [M] u32
            for &a in anchors {
                out.extend_from_slice(&a.to_le_bytes());
            }

            // 2. Inline sections (TOP64 + MTP) directly from SHM bulk reply
            if inline_bytes > 0 {
                if BULK_OFFSET + inline_bytes > self.len {
                    return Err(format!("inline_bytes {inline_bytes} exceeds SHM bulk"));
                }
                out.extend_from_slice(self.bulk_slice(inline_bytes));
            }

            // 3. Stream DSA_KV & GDP_S sections in <= BULK_CHUNK_MAX chunks
            for &(sec, sec_total) in &[
                (TEACHER_SECTION_DSA_KV, dsa_bytes),
                (TEACHER_SECTION_GDP_S, gdp_bytes),
            ] {
                let mut off = 0usize;
                while off < sec_total {
                    let chunk = (sec_total - off).min(BULK_CHUNK_MAX);
                    let mut rp = PayloadWriter::new();
                    rp.u32(sec)
                        .u32(STEP_MODE_NC_TEACHER_READ)
                        .u64(off as u64)
                        .u32(chunk as u32);
                    let rresp =
                        self.rpc(MsgType::TokenStep, rp.as_slice(), Duration::from_secs(15))?;
                    let rrp = ReplySlice(rresp.payload_slice());
                    if rrp.len() < 4 {
                        return Err("short TeacherRead reply".to_string());
                    }
                    let got = rrp.u32_at(0) as usize;
                    if got != chunk {
                        return Err(format!("TeacherRead sec={sec} got {got} != {chunk}"));
                    }
                    out.extend_from_slice(self.bulk_slice(chunk));
                    off += chunk;
                }
            }

            // 4. Stream DF_TAPS [L, 5, 3072] F32 from VRAM and pack exact RNE BF16 [L, 5, 3072]
            if df_taps_f32_bytes > 0 {
                let max_f32_chunk = BULK_CHUNK_MAX & !3;
                let mut off = 0usize;
                while off < df_taps_f32_bytes {
                    let chunk = (df_taps_f32_bytes - off).min(max_f32_chunk);
                    let mut rp = PayloadWriter::new();
                    rp.u32(TEACHER_SECTION_DF_TAPS)
                        .u32(STEP_MODE_NC_TEACHER_READ)
                        .u64(off as u64)
                        .u32(chunk as u32);
                    let rresp =
                        self.rpc(MsgType::TokenStep, rp.as_slice(), Duration::from_secs(15))?;
                    let rrp = ReplySlice(rresp.payload_slice());
                    if rrp.len() < 4 {
                        return Err("short TeacherRead reply".to_string());
                    }
                    let got = rrp.u32_at(0) as usize;
                    if got != chunk {
                        return Err(format!(
                            "TeacherRead sec={TEACHER_SECTION_DF_TAPS} got {got} != {chunk}"
                        ));
                    }
                    for raw in self.bulk_slice(chunk).chunks_exact(4) {
                        let f = f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                        out.extend_from_slice(&f32_to_bf16_rne(f).to_le_bytes());
                    }
                    off += chunk;
                }
            }

            if out.len() != total_bytes {
                return Err(format!(
                    "CHNCFEAT size mismatch: built {} != header {}",
                    out.len(),
                    total_bytes
                ));
            }
            Ok(out)
        })();

        // Always reset transient slot 0 so normal serving sees spotless state
        let mut cp = PayloadWriter::new();
        cp.u32(TEACHER_SECTION_CLEANUP)
            .u32(STEP_MODE_NC_TEACHER_READ)
            .u64(0)
            .u32(0);
        let _ = self.rpc(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(5));
        self.slot_pos[0] = 0;

        build_res
    }

    /// Configure NemoChonk LuckySpec CoPrune or AcceptMoE (`0` = exact K=10), optionally
    /// uploading 8 per-depth commitment probabilities (`SCALAR_ACCEPT_PROB[0..8]`).
    pub fn set_coprune_cfg_with_probs(
        &mut self,
        cfg: u32,
        accept_probs: Option<&[f32; 8]>,
    ) -> Result<(), String> {
        let mut dp = PayloadWriter::new();
        dp.u32(cfg).u32(inference::ipc::STEP_MODE_SET_COPRUNE);
        if let Some(probs) = accept_probs {
            for &p in probs {
                dp.f32(p);
            }
        }
        let _ = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(5))?;
        self.nc_coprune_cfg = cfg;
        Ok(())
    }

    /// Configure NemoChonk LuckySpec CoPrune (`0` = exact K=10; `k_min | (resid<<8) | (use_anc<<16)`).
    pub fn set_coprune_cfg(&mut self, cfg: u32) -> Result<(), String> {
        self.set_coprune_cfg_with_probs(cfg, None)
    }

    /// Configure NemoChonk lossless FR-Spec Q2 draft vocab shortlist (`draft_tiles <= 8192`).
    /// When `perm` is `Some`, uploads the 262K token bijection and repacks Q2 in-place (~8 ms).
    pub fn set_frspec_perm(
        &mut self,
        perm: Option<&[u32]>,
        draft_tiles: u32,
    ) -> Result<u64, String> {
        if let Some(ids) = perm {
            let bytes = unsafe {
                std::slice::from_raw_parts(ids.as_ptr() as *const u8, ids.len() * 4)
            };
            let total = bytes.len();
            let mut off = 0usize;
            let mut repack_ns = 0u64;
            while off < total {
                let chunk = (total - off).min(BULK_CHUNK_MAX);
                let is_last = off + chunk == total;
                self.bulk_mut(chunk).copy_from_slice(&bytes[off..off + chunk]);
                let mut dp = PayloadWriter::new();
                dp.u32(chunk as u32)
                    .u32(inference::ipc::STEP_MODE_SET_FRSPEC)
                    .u64(off as u64)
                    .u32(draft_tiles)
                    .u32(if is_last { 2 } else { 0 });
                let resp = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(15))?;
                if is_last {
                    repack_ns = ReplySlice(resp.payload_slice()).u64_or(0, 0);
                }
                off += chunk;
            }
            Ok(repack_ns)
        } else {
            let mut dp = PayloadWriter::new();
            dp.u32(0)
                .u32(inference::ipc::STEP_MODE_SET_FRSPEC)
                .u64(0)
                .u32(draft_tiles)
                .u32(1);
            let _ = self.rpc(MsgType::TokenStep, dp.as_slice(), Duration::from_secs(5))?;
            Ok(0)
        }
    }

}
