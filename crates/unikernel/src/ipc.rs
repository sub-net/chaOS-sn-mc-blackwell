//! `ivshmem-plain` host-to-guest RPC poll loop, bulk buffer helpers, and GPU telemetry refresh.

use chaos::gb202::exec::ExecError;
use chaos::gb202::gsp::GspSession;
use chaos::ipc::{BULK_OFFSET, GuestState, Message, MsgType, ShmGpuTelemetry, ShmLayout};
use chaos::kprintln;
use chaos::pci::MmioRegion;

use crate::engine::ActiveEngine;

fn push_reply(shm: &ShmLayout, msg: Message) {
    while shm.g2h.try_push(msg).is_err() {
        core::hint::spin_loop();
    }
}

fn send_error(shm: &ShmLayout, seq: u64, code: u32) {
    let reply = Message::new(MsgType::ErrorResponse, seq, &code.to_le_bytes());
    push_reply(shm, reply);
}

const BULK_MAX_BYTES: usize = 15 * 1024 * 1024;

fn shm_bulk_slice_at(shm: &ShmLayout, off: usize, len: usize) -> Option<&'static [u8]> {
    if off.checked_add(len).is_none_or(|end| end > BULK_MAX_BYTES) {
        return None;
    }
    let base = (shm as *const ShmLayout as *const u8).wrapping_add(BULK_OFFSET + off);
    // SAFETY: `ivshmem-plain` BAR2 is 16 MiB and identity-mapped at boot; `BULK_OFFSET` = 1 MiB.
    Some(unsafe { core::slice::from_raw_parts(base, len) })
}

fn shm_bulk_slice(shm: &ShmLayout, len: usize) -> Option<&'static [u8]> {
    shm_bulk_slice_at(shm, 0, len)
}

fn shm_bulk_slice_mut_at(shm: &ShmLayout, off: usize, len: usize) -> Option<&'static mut [u8]> {
    if off.checked_add(len).is_none_or(|end| end > BULK_MAX_BYTES) {
        return None;
    }
    let base = (shm as *const ShmLayout as *mut u8).wrapping_add(BULK_OFFSET + off);
    // SAFETY: SPSC/ping-pong RPC protocol gives guest exclusive access to `[off..off+len]` until reply push.
    Some(unsafe { core::slice::from_raw_parts_mut(base, len) })
}

fn shm_bulk_slice_mut(shm: &ShmLayout, len: usize) -> Option<&'static mut [u8]> {
    shm_bulk_slice_mut_at(shm, 0, len)
}

fn refresh_gpu_telemetry(
    shm: &ShmLayout,
    active_gsp: &mut Option<(GspSession, MmioRegion, Option<MmioRegion>)>,
    active_engine: Option<&ActiveEngine>,
    log_reading: bool,
) {
    if let (Some(eng), Some((session, bar0, _))) = (active_engine, active_gsp.as_mut()) {
        let t = eng.runtime().query_telemetry(bar0, session);
        if t.is_fresh() {
            shm.record_gpu_telemetry(ShmGpuTelemetry {
                temp_mc: t.temp_mc,
                mem_temp_mc: t.mem_temp_mc,
                power_mw: t.power_mw,
                power_limit_mw: t.power_limit_mw,
                gpc_mhz: t.gpc_mhz,
                mclk_mhz: t.mclk_mhz,
                fan_rpm: t.fan_rpm,
                throttle_mask: t.throttle_mask,
                pstate: t.pstate,
                vram_used_mib: t.vram_used_mib,
                seq: 0,
            });
            if log_reading {
                kprintln!(
                    "[telem] temp={}.{}C mem={}.{}C pwr={}W/{}W clk={}/{}MHz fan={}rpm thr={:#x} pstate={:#x} vram={}MiB",
                    t.temp_mc / 1000,
                    (t.temp_mc % 1000) / 100,
                    t.mem_temp_mc / 1000,
                    (t.mem_temp_mc % 1000) / 100,
                    t.power_mw / 1000,
                    t.power_limit_mw / 1000,
                    t.gpc_mhz,
                    t.mclk_mhz,
                    t.fan_rpm,
                    t.throttle_mask,
                    t.pstate,
                    t.vram_used_mib,
                );
            }
        } else {
            shm.invalidate_gpu_telemetry(t.power_limit_mw, t.vram_used_mib);
            kprintln!(
                "[telem] STALE/BUS_LOST (bus_lost={} st={:#x})",
                t.bus_lost,
                t.temp_status,
            );
        }
    }
}

pub(crate) fn ipc_poll_loop(
    shm: &ShmLayout,
    dma: &mut chaos::dma::DmaAllocator,
    mut active_gsp: Option<(GspSession, MmioRegion, Option<MmioRegion>)>,
    mut active_engine: Option<ActiveEngine>,
) -> ! {
    const TELEM_INTERVAL_NS: u64 = 2_000_000_000;
    const IDLE_PSTATE_RELEASE_NS: u64 = 15_000_000_000;
    const IDLE_TELEM_LOG_DELAY_NS: u64 = 10_000_000_000;
    refresh_gpu_telemetry(shm, &mut active_gsp, active_engine.as_ref(), true);
    let mut last_telem_ns: u64 = chaos::time::now_ns();
    let mut last_work_ns: u64 = last_telem_ns;
    let mut p0_boosted: bool = true;
    let mut log_idle_telem_at_ns: u64 = 0;
    let mut idle_spins: u32 = 0;
    loop {
        if let Some(msg) = shm.h2g.try_pop() {
            idle_spins = 0;
            if !matches!(
                msg.kind(),
                MsgType::Ping | MsgType::InfoRequest | MsgType::Shutdown
            ) {
                last_work_ns = chaos::time::now_ns();
                log_idle_telem_at_ns = 0;
                if !p0_boosted
                    && let (Some(eng), Some((session, bar0, _))) =
                        (active_engine.as_ref(), active_gsp.as_mut())
                {
                    let mut lsink = chaos::serial::LogWriter;
                    let _ = eng.runtime().set_p0_boost(bar0, session, true, &mut lsink);
                    p0_boosted = true;
                }
            }
            match msg.kind() {
                MsgType::Ping => {
                    kprintln!("[ipc]  rx Ping seq={} len={}", msg.seq, msg.flags);
                    push_reply(shm, Message::new(MsgType::Pong, msg.seq, msg.payload_slice()));
                }
                MsgType::InfoRequest => {
                    kprintln!("[ipc]  rx InfoRequest seq={}", msg.seq);
                    push_reply(
                        shm,
                        Message::new(MsgType::InfoResponse, msg.seq, b"chaOS-sn-mc-blackwell"),
                    );
                }
                MsgType::ModelInit => {
                    let p = msg.payload_slice();
                    let hdr_len = if p.len() >= 4 {
                        u32::from_le_bytes(p[0..4].try_into().unwrap()) as usize
                    } else {
                        0
                    };
                    let max_seq = if p.len() >= 8 {
                        u32::from_le_bytes(p[4..8].try_into().unwrap())
                    } else {
                        crate::engine::DEFAULT_MAX_SEQ_LEN
                    };
                    let loop_depth = if p.len() >= 12 {
                        u32::from_le_bytes(p[8..12].try_into().unwrap())
                    } else {
                        0
                    };
                    let want_flags = if p.len() >= 16 {
                        u32::from_le_bytes(p[12..16].try_into().unwrap())
                    } else {
                        0
                    };
                    if let (Some(eng), Some((_, bar0, bar1)), Some(bulk)) = (
                        active_engine.as_mut(),
                        active_gsp.as_ref(),
                        shm_bulk_slice(shm, hdr_len),
                    ) {
                        match eng.init_model(bar0, bar1.as_ref(), dma, bulk, max_seq, loop_depth, want_flags) {
                            Ok(()) => {
                                push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[]));
                            }
                            Err(err) => {
                                kprintln!("[q4]   ModelInit failed: {:?}", err);
                                send_error(shm, msg.seq, 1);
                            }
                        }
                    } else {
                        send_error(shm, msg.seq, 2);
                    }
                }
                MsgType::ModelChunk => {
                    let p = msg.payload_slice();
                    if p.len() >= 12
                        && let (Some(eng), Some((_, bar0, bar1))) =
                            (active_engine.as_mut(), active_gsp.as_ref())
                    {
                        let vram_off = u64::from_le_bytes(p[0..8].try_into().unwrap());
                        let len = u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize;
                        let bulk_off = if p.len() >= 16 {
                            u32::from_le_bytes(p[12..16].try_into().unwrap()) as usize
                        } else {
                            0
                        };
                        let async_slot = if p.len() >= 20 {
                            Some(u32::from_le_bytes(p[16..20].try_into().unwrap()) as usize)
                        } else {
                            None
                        };
                        if let Some(bulk) = shm_bulk_slice_at(shm, bulk_off, len) {
                            let res = if let Some(slot) = async_slot {
                                eng.upload_weight_chunk_async(bar0, bar1.as_ref(), slot, vram_off, bulk)
                            } else {
                                eng.upload_weight_chunk(bar0, bar1.as_ref(), vram_off, bulk)
                            };
                            match res {
                                Ok(()) => {
                                    // In async mode `ce.bounce[slot]` already owns the chunk and CE DMA
                                    // is in flight, so releasing `ivshmem[slot]` immediately overlaps
                                    // host pread(chunk+1) with GPU CE DMA(chunk).
                                    push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[]));
                                }
                                Err(err) => {
                                    kprintln!("[q4]   ModelChunk@{:#x} failed: {:?}", vram_off, err);
                                    send_error(shm, msg.seq, 3);
                                }
                            }
                        } else {
                            send_error(shm, msg.seq, 4);
                        }
                    } else {
                        send_error(shm, msg.seq, 5);
                    }
                }
                MsgType::ModelFinalize => {
                    let finalized = if let (Some(eng), Some((_, bar0, bar1))) =
                        (active_engine.as_mut(), active_gsp.as_ref())
                    {
                        match eng.finalize_graph(bar0, bar1.as_ref()) {
                            Ok(n_qmds) => {
                                push_reply(
                                    shm,
                                    Message::new(
                                        MsgType::ModelAck,
                                        msg.seq,
                                        &(n_qmds as u32).to_le_bytes(),
                                    ),
                                );
                                true
                            }
                            Err(err) => {
                                kprintln!("[q4]   ModelFinalize failed: {:?}", err);
                                send_error(shm, msg.seq, 6);
                                false
                            }
                        }
                    } else {
                        send_error(shm, msg.seq, 7);
                        false
                    };
                    if finalized {
                        refresh_gpu_telemetry(shm, &mut active_gsp, active_engine.as_ref(), true);
                        last_telem_ns = chaos::time::now_ns();
                    }
                }
                MsgType::SessionReset => {
                    let p = msg.payload_slice();
                    let temp = if p.len() >= 4 {
                        f32::from_le_bytes(p[0..4].try_into().unwrap())
                    } else {
                        0.0
                    };
                    let seed = if p.len() >= 12 {
                        u64::from_le_bytes(p[4..12].try_into().unwrap())
                    } else {
                        1
                    };
                    let req_loop_depth = if p.len() >= 16 {
                        u32::from_le_bytes(p[12..16].try_into().unwrap())
                    } else {
                        0
                    };
                    let sampling = inference::ipc::SamplingParams::decode(
                        temp,
                        if p.len() >= 16 { &p[16..] } else { &[] },
                    );
                    if let (Some(eng), Some((_, bar0, bar1))) =
                        (active_engine.as_mut(), active_gsp.as_ref())
                    {
                        match eng.reset_session(bar0, bar1.as_ref(), sampling, seed, req_loop_depth)
                        {
                            Ok(()) => {
                                push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[]));
                            }
                            Err(err) => {
                                kprintln!("[q4]   SessionReset failed: {:?}", err);
                                send_error(shm, msg.seq, 8);
                            }
                        }
                    } else {
                        send_error(shm, msg.seq, 9);
                    }
                }
                MsgType::TokenStep => {
                    let p = msg.payload_slice();
                    if p.len() >= 8
                        && let (Some(eng), Some((session, bar0, bar1))) =
                            (active_engine.as_mut(), active_gsp.as_mut())
                    {
                        let arg0 = u32::from_le_bytes(p[0..4].try_into().unwrap());
                        let legacy_mode = u32::from_le_bytes(p[4..8].try_into().unwrap());
                        let mode = if eng.kind() == inference::ipc::EngineKind::MiniCpmO {
                            inference::ipc::minicpmo_token_step_mode(p).unwrap_or(legacy_mode)
                        } else {
                            legacy_mode
                        };
                        match mode {
                            inference::ipc::STEP_MODE_MINICPMO_DECODE => {
                                if p.len() < 44 {
                                    send_error(shm, msg.seq, 46);
                                } else {
                                    let slot_id = u32::from_le_bytes(p[0..4].try_into().unwrap());
                                    let session_gen = u32::from_le_bytes(p[4..8].try_into().unwrap());
                                    let tok = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let flags = u32::from_le_bytes(p[12..16].try_into().unwrap());
                                    let listen_id = u32::from_le_bytes(p[16..20].try_into().unwrap());
                                    let speak_id = u32::from_le_bytes(p[20..24].try_into().unwrap());
                                    eng.minicpmo_configure(listen_id, speak_id, 0);
                                    let mask = (flags & 4) != 0;
                                    match eng.minicpmo_step_token(bar0, bar1.as_ref(), tok, mask) {
                                        Ok(step) => {
                                            let mut out = [0u8; 48];
                                            let (pos_before, cap) = eng.minicpmo_limits();
                                            let mut valid = 0u32;
                                            let mut ring_idx = 0u32;
                                            let mut bulk_off = 0u32;
                                            if (flags & 1) != 0 {
                                                ring_idx = step.pos.wrapping_sub(1) & 0x7F;
                                                bulk_off = (inference::ipc::MINICPMO_HIDDEN_RING_OFF
                                                    + (ring_idx as usize)
                                                        * inference::ipc::MINICPMO_HIDDEN_SLOT_BYTES)
                                                    as u32;
                                                if let Some(dst) = shm_bulk_slice_mut_at(
                                                    shm,
                                                    bulk_off as usize,
                                                    inference::ipc::MINICPMO_HIDDEN_SLOT_BYTES,
                                                ) {
                                                    dst.fill(0);
                                                    dst[0..4].copy_from_slice(
                                                        &inference::ipc::MINICPMO_HIDDEN_MAGIC
                                                            .to_le_bytes(),
                                                    );
                                                    dst[4..8].copy_from_slice(&session_gen.to_le_bytes());
                                                    dst[8..12].copy_from_slice(&slot_id.to_le_bytes());
                                                    dst[12..16].copy_from_slice(
                                                        &step.pos.wrapping_sub(1).to_le_bytes(),
                                                    );
                                                    dst[16..20].copy_from_slice(&tok.to_le_bytes());
                                                    dst[32..32 + step.hidden_bf16.len()]
                                                        .copy_from_slice(&step.hidden_bf16);
                                                    core::sync::atomic::fence(
                                                        core::sync::atomic::Ordering::Release,
                                                    );
                                                    valid |= inference::ipc::MINICPMO_FLAG_HIDDEN;
                                                }
                                            }
                                            if (flags & 2) != 0 {
                                                valid |= inference::ipc::MINICPMO_FLAG_LS;
                                            }
                                            if cap > 0 && step.pos + 1024 >= cap {
                                                valid |= inference::ipc::MINICPMO_FLAG_CTX_NEAR;
                                            }
                                            let _ = pos_before;
                                            out[0..4].copy_from_slice(&slot_id.to_le_bytes());
                                            out[4..8].copy_from_slice(&session_gen.to_le_bytes());
                                            out[8..12].copy_from_slice(
                                                &step.pos.wrapping_sub(1).to_le_bytes(),
                                            );
                                            out[12..16].copy_from_slice(&step.sampled.to_le_bytes());
                                            out[16..20].copy_from_slice(&valid.to_le_bytes());
                                            out[20..24].copy_from_slice(&ring_idx.to_le_bytes());
                                            out[24..28].copy_from_slice(&bulk_off.to_le_bytes());
                                            out[28..32]
                                                .copy_from_slice(&step.logit_listen.to_le_bytes());
                                            out[32..36]
                                                .copy_from_slice(&step.logit_speak.to_le_bytes());
                                            out[36..40].copy_from_slice(&step.pos.to_le_bytes());
                                            out[40..44].copy_from_slice(&cap.to_le_bytes());
                                            out[44..48].copy_from_slice(
                                                &inference::ipc::MINICPMO_STATUS_OK.to_le_bytes(),
                                            );
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &out),
                                            );
                                        }
                                        Err(ExecError::InvalidArgument) => {
                                            let mut out = [0u8; 48];
                                            let (used, cap) = eng.minicpmo_limits();
                                            out[0..4].copy_from_slice(&slot_id.to_le_bytes());
                                            out[4..8].copy_from_slice(&session_gen.to_le_bytes());
                                            out[36..40].copy_from_slice(&used.to_le_bytes());
                                            out[40..44].copy_from_slice(&cap.to_le_bytes());
                                            out[44..48].copy_from_slice(
                                                &inference::ipc::MINICPMO_STATUS_CONTEXT
                                                    .to_le_bytes(),
                                            );
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &out),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!("[mc]   decode failed: {:?}", err);
                                            send_error(shm, msg.seq, 47);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_MINICPMO_PREFILL_MIXED => {
                                if p.len() < 40 {
                                    send_error(shm, msg.seq, 48);
                                } else {
                                    let slot_id = u32::from_le_bytes(p[0..4].try_into().unwrap());
                                    let session_gen = u32::from_le_bytes(p[4..8].try_into().unwrap());
                                    let num_tokens = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let num_embeds = u32::from_le_bytes(p[12..16].try_into().unwrap());
                                    let rope_delta = i32::from_le_bytes(p[16..20].try_into().unwrap());
                                    let flags = u32::from_le_bytes(p[20..24].try_into().unwrap());
                                    let listen_id = u32::from_le_bytes(p[24..28].try_into().unwrap());
                                    let speak_id = u32::from_le_bytes(p[28..32].try_into().unwrap());
                                    let bulk_len = u32::from_le_bytes(p[36..40].try_into().unwrap()) as usize;
                                    eng.minicpmo_configure(listen_id, speak_id, rope_delta);
                                    let (used, cap) = eng.minicpmo_limits();
                                    if num_tokens == 0
                                        || used.saturating_add(num_tokens) > cap
                                        || bulk_len == 0
                                    {
                                        let mut out = [0u8; 48];
                                        out[0..4].copy_from_slice(&slot_id.to_le_bytes());
                                        out[4..8].copy_from_slice(&session_gen.to_le_bytes());
                                        out[36..40].copy_from_slice(&used.to_le_bytes());
                                        out[40..44].copy_from_slice(&cap.to_le_bytes());
                                        let status = if used.saturating_add(num_tokens) > cap {
                                            inference::ipc::MINICPMO_STATUS_CONTEXT
                                        } else {
                                            1
                                        };
                                        out[44..48].copy_from_slice(&status.to_le_bytes());
                                        push_reply(
                                            shm,
                                            Message::new(MsgType::ModelAck, msg.seq, &out),
                                        );
                                    } else if let Some(r0) = shm_bulk_slice_at(shm, 0, bulk_len) {
                                        // R0: 32 B header, L selectors, L token ids, L*[T,H,W], K embeddings.
                                        let sel_off = 32usize;
                                        let tok_off = sel_off + num_tokens as usize;
                                        let mrope_off = tok_off + (num_tokens as usize) * 4;
                                        let emb_off = mrope_off + (num_tokens as usize) * 12;
                                        let need = emb_off + (num_embeds as usize) * (2048 * 2);
                                        let mut ok = need <= r0.len();
                                        let mut last = None;
                                        let mut embed_i = 0usize;
                                        if ok {
                                            for i in 0..num_tokens as usize {
                                                let sel = r0[sel_off + i];
                                                let step = if sel == 0 {
                                                    let to = tok_off + i * 4;
                                                    let tok = u32::from_le_bytes(
                                                        r0[to..to + 4].try_into().unwrap(),
                                                    );
                                                    eng.minicpmo_step_token(
                                                        bar0,
                                                        bar1.as_ref(),
                                                        tok,
                                                        false,
                                                    )
                                                } else if sel == 1 && embed_i < num_embeds as usize {
                                                    let eo = emb_off + embed_i * (2048 * 2);
                                                    embed_i += 1;
                                                    // Host embeddings reuse the ordinary pair step.
                                                    eng.step_tokens(
                                                        bar0,
                                                        bar1.as_ref(),
                                                        &r0[eo..eo + 2048 * 2],
                                                        1,
                                                        true,
                                                    )
                                                    .map(|(sampled, gpu_ns)| {
                                                        crate::minicpmo::MiniCpmOStep {
                                                            sampled,
                                                            hidden_bf16: [0u8; 4096],
                                                            logit_listen: 0.0,
                                                            logit_speak: 0.0,
                                                            pos: eng.minicpmo_limits().0,
                                                            gpu_ns,
                                                        }
                                                    })
                                                } else {
                                                    Err(ExecError::InvalidArgument)
                                                };
                                                match step {
                                                    Ok(s) => last = Some(s),
                                                    Err(_) => {
                                                        ok = false;
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        if let (true, Some(step)) = (ok, last) {
                                            let mut out = [0u8; 48];
                                            let mut valid = 0u32;
                                            let mut ring_idx = 0u32;
                                            let mut bulk_off = 0u32;
                                            if (flags & 1) != 0 && step.hidden_bf16.iter().any(|&b| b != 0)
                                            {
                                                ring_idx = step.pos.wrapping_sub(1) & 0x7F;
                                                bulk_off = (inference::ipc::MINICPMO_HIDDEN_RING_OFF
                                                    + (ring_idx as usize)
                                                        * inference::ipc::MINICPMO_HIDDEN_SLOT_BYTES)
                                                    as u32;
                                                if let Some(dst) = shm_bulk_slice_mut_at(
                                                    shm,
                                                    bulk_off as usize,
                                                    inference::ipc::MINICPMO_HIDDEN_SLOT_BYTES,
                                                ) {
                                                    dst.fill(0);
                                                    dst[0..4].copy_from_slice(
                                                        &inference::ipc::MINICPMO_HIDDEN_MAGIC
                                                            .to_le_bytes(),
                                                    );
                                                    dst[4..8]
                                                        .copy_from_slice(&session_gen.to_le_bytes());
                                                    dst[8..12].copy_from_slice(&slot_id.to_le_bytes());
                                                    dst[12..16].copy_from_slice(
                                                        &step.pos.wrapping_sub(1).to_le_bytes(),
                                                    );
                                                    dst[32..32 + step.hidden_bf16.len()]
                                                        .copy_from_slice(&step.hidden_bf16);
                                                    core::sync::atomic::fence(
                                                        core::sync::atomic::Ordering::Release,
                                                    );
                                                    valid |= inference::ipc::MINICPMO_FLAG_HIDDEN;
                                                }
                                            }
                                            if (flags & 2) != 0 {
                                                valid |= inference::ipc::MINICPMO_FLAG_LS;
                                            }
                                            out[0..4].copy_from_slice(&slot_id.to_le_bytes());
                                            out[4..8].copy_from_slice(&session_gen.to_le_bytes());
                                            out[8..12].copy_from_slice(
                                                &step.pos.wrapping_sub(1).to_le_bytes(),
                                            );
                                            out[12..16].copy_from_slice(&step.sampled.to_le_bytes());
                                            out[16..20].copy_from_slice(&valid.to_le_bytes());
                                            out[20..24].copy_from_slice(&ring_idx.to_le_bytes());
                                            out[24..28].copy_from_slice(&bulk_off.to_le_bytes());
                                            out[28..32]
                                                .copy_from_slice(&step.logit_listen.to_le_bytes());
                                            out[32..36]
                                                .copy_from_slice(&step.logit_speak.to_le_bytes());
                                            out[36..40].copy_from_slice(&step.pos.to_le_bytes());
                                            out[40..44].copy_from_slice(&cap.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &out),
                                            );
                                        } else {
                                            send_error(shm, msg.seq, 49);
                                        }
                                    } else {
                                        send_error(shm, msg.seq, 50);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_DF_MASK_INIT => {
                                let embed_bytes = eng.embed_bytes();
                                if let Some(bulk) = shm_bulk_slice(shm, embed_bytes) {
                                    match eng.set_df_mask(bar0, bar1.as_ref(), bulk) {
                                        Ok(()) => push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[])),
                                        Err(_) => send_error(shm, msg.seq, 13),
                                    }
                                } else {
                                    send_error(shm, msg.seq, 14);
                                }
                            }
                            inference::ipc::STEP_MODE_DF_DRAFT => {
                                let embed_bytes = eng.embed_bytes();
                                if let Some(bulk) = shm_bulk_slice(shm, embed_bytes) {
                                    match eng.step_draft(bar0, bar1.as_ref(), arg0, bulk) {
                                        Ok((draft_ids, conf_u8, gpu_ns)) => {
                                            let mut out = [0u8; 44];
                                            for i in 0..7 {
                                                out[i * 4..i * 4 + 4].copy_from_slice(&draft_ids[i].to_le_bytes());
                                            }
                                            out[28..36].copy_from_slice(&gpu_ns.to_le_bytes());
                                            out[36..43].copy_from_slice(&conf_u8);
                                            out[43] = 0xDF;
                                            push_reply(shm, Message::new(MsgType::OutputToken, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!("[q4]   DfDraft failed: {:?}", err);
                                            send_error(shm, msg.seq, 15);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 16);
                                }
                            }
                            inference::ipc::STEP_MODE_DF_VERIFY => {
                                let byte_len = (arg0 as usize).saturating_mul(eng.pair_bytes());
                                if let Some(bulk) = shm_bulk_slice(shm, byte_len.saturating_add(60)) {
                                    let mut draft_ids = [0u32; 15];
                                    for i in 0..15 {
                                        let o = byte_len + i * 4;
                                        draft_ids[i] = u32::from_le_bytes(bulk[o..o + 4].try_into().unwrap());
                                    }
                                    match eng.step_verify(bar0, bar1.as_ref(), &bulk[..byte_len], arg0, &draft_ids) {
                                        Ok((accept_len, toks, hidraft_sel, gpu_ns)) => {
                                            if let Some(out_bulk) = shm_bulk_slice_mut(shm, 64 + 26 * 4) {
                                                for i in 0..16 {
                                                    out_bulk[i * 4..i * 4 + 4].copy_from_slice(&toks[i].to_le_bytes());
                                                }
                                                for i in 0..26 {
                                                    let o = 64 + i * 4;
                                                    out_bulk[o..o + 4].copy_from_slice(&hidraft_sel[i].to_le_bytes());
                                                }
                                            }
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&accept_len.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::OutputToken, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   DfVerify failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                err, gg, gp, pb, qm
                                            );
                                            let mut lsink = chaos::serial::LogWriter;
                                            session.log_rm.drain_to(&mut lsink);
                                            session.log_intr.drain_to(&mut lsink);
                                            send_error(shm, msg.seq, 17);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 18);
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_SAVE => {
                                let active_slot = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                match eng.save_prefix_slot_from_active(bar0, bar1.as_ref(), arg0, active_slot) {
                                    Ok((saved_pos, dma_ns)) => {
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&saved_pos.to_le_bytes());
                                        out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                        push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   CacheSave slot={} active={} failed: {:?}", arg0, active_slot, err);
                                        send_error(shm, msg.seq, 19);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_RESTORE => {
                                let temp = if p.len() >= 12 {
                                    f32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0.0
                                };
                                let seed = if p.len() >= 20 {
                                    u64::from_le_bytes(p[12..20].try_into().unwrap())
                                } else {
                                    1
                                };
                                let req_loop_depth = if p.len() >= 24 {
                                    u32::from_le_bytes(p[20..24].try_into().unwrap())
                                } else {
                                    0
                                };
                                let sampling = inference::ipc::SamplingParams::decode(
                                    temp,
                                    if p.len() >= 24 { &p[24..] } else { &[] },
                                );
                                match eng.restore_prefix_slot(
                                    bar0,
                                    bar1.as_ref(),
                                    arg0,
                                    sampling,
                                    seed,
                                    req_loop_depth,
                                ) {
                                    Ok((restored_pos, dma_ns)) => {
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&restored_pos.to_le_bytes());
                                        out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                        push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   CacheRestore slot={} failed: {:?}", arg0, err);
                                        send_error(shm, msg.seq, 20);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_INFO => {
                                let (slots, max_seq, kv_tok_bytes, prefix_max_seq, active_slots, pf_cap, aux_max_seq) =
                                    eng.cache_info();
                                let mut out = [0u8; 32];
                                out[0..4].copy_from_slice(&slots.to_le_bytes());
                                out[4..8].copy_from_slice(&max_seq.to_le_bytes());
                                out[8..12].copy_from_slice(&kv_tok_bytes.to_le_bytes());
                                out[12..16].copy_from_slice(&prefix_max_seq.to_le_bytes());
                                out[16..20].copy_from_slice(&active_slots.to_le_bytes());
                                out[20..24].copy_from_slice(&pf_cap.to_le_bytes());
                                out[24..28].copy_from_slice(&aux_max_seq.to_le_bytes());
                                out[28..32].copy_from_slice(&(eng.kind() as u32).to_le_bytes());
                                push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                            }
                            inference::ipc::STEP_MODE_CACHE_EXPORT_META => {
                                match eng.export_prefix_meta(arg0) {
                                    Ok((saved_pos, use_t1, total_bytes)) => {
                                        let mut out = [0u8; 16];
                                        out[0..4].copy_from_slice(&saved_pos.to_le_bytes());
                                        out[4..8].copy_from_slice(&u32::from(use_t1).to_le_bytes());
                                        out[8..16].copy_from_slice(&total_bytes.to_le_bytes());
                                        push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   CacheExportMeta slot={} failed: {:?}", arg0, err);
                                        send_error(shm, msg.seq, 33);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_EXPORT_CHUNK => {
                                if p.len() < 20 {
                                    send_error(shm, msg.seq, 34);
                                } else {
                                    let byte_offset = u64::from_le_bytes(p[8..16].try_into().unwrap());
                                    let chunk_len = u32::from_le_bytes(p[16..20].try_into().unwrap()) as usize;
                                    let bulk_off = if p.len() >= 24 {
                                        u32::from_le_bytes(p[20..24].try_into().unwrap()) as usize
                                    } else {
                                        0
                                    };
                                    let Some(dst_buf) = shm_bulk_slice_mut_at(shm, bulk_off, chunk_len) else {
                                        send_error(shm, msg.seq, 34);
                                        continue;
                                    };
                                    match eng.export_prefix_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        arg0,
                                        byte_offset,
                                        dst_buf,
                                    ) {
                                        Ok((written, dma_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&written.to_le_bytes());
                                            out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   CacheExportChunk slot={} off={} len={} failed: {:?}",
                                                arg0,
                                                byte_offset,
                                                chunk_len,
                                                err
                                            );
                                            send_error(shm, msg.seq, 35);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_IMPORT_BEGIN => {
                                if p.len() < 16 {
                                    send_error(shm, msg.seq, 36);
                                } else {
                                    let saved_pos = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let use_t1 = u32::from_le_bytes(p[12..16].try_into().unwrap()) != 0;
                                    match eng.import_prefix_begin(arg0, saved_pos, use_t1) {
                                        Ok((total_bytes, evicted_mask)) => {
                                            let mut out = [0u8; 12];
                                            out[0..8].copy_from_slice(&total_bytes.to_le_bytes());
                                            out[8..12].copy_from_slice(&evicted_mask.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   CacheImportBegin slot={} pos={} failed: {:?}",
                                                arg0,
                                                saved_pos,
                                                err
                                            );
                                            send_error(shm, msg.seq, 37);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_IMPORT_CHUNK => {
                                if p.len() < 24 {
                                    send_error(shm, msg.seq, 38);
                                } else {
                                    let byte_offset = u64::from_le_bytes(p[8..16].try_into().unwrap());
                                    let chunk_len = u32::from_le_bytes(p[16..20].try_into().unwrap()) as usize;
                                    let is_final = u32::from_le_bytes(p[20..24].try_into().unwrap()) != 0;
                                    let bulk_off = if p.len() >= 28 {
                                        u32::from_le_bytes(p[24..28].try_into().unwrap()) as usize
                                    } else {
                                        0
                                    };
                                    let Some(src_buf) = shm_bulk_slice_at(shm, bulk_off, chunk_len) else {
                                        send_error(shm, msg.seq, 38);
                                        continue;
                                    };
                                    match eng.import_prefix_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        arg0,
                                        byte_offset,
                                        src_buf,
                                        is_final,
                                    ) {
                                        Ok((written, dma_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&written.to_le_bytes());
                                            out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   CacheImportChunk slot={} off={} len={} final={} failed: {:?}",
                                                arg0,
                                                byte_offset,
                                                chunk_len,
                                                is_final,
                                                err
                                            );
                                            send_error(shm, msg.seq, 39);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_CACHE_EVICT => {
                                match eng.evict_prefix_slot(arg0) {
                                    Ok(freed) => {
                                        push_reply(
                                            shm,
                                            Message::new(MsgType::ModelAck, msg.seq, &freed.to_le_bytes()),
                                        );
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   CacheEvict slot={} failed: {:?}", arg0, err);
                                        send_error(shm, msg.seq, 40);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_SET_CLK_OFFSETS => {
                                let gpc_mhz = arg0 as i32;
                                let mem_eff_mhz = if p.len() >= 12 {
                                    i32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let probe_only = if p.len() >= 16 {
                                    u32::from_le_bytes(p[12..16].try_into().unwrap()) != 0
                                } else {
                                    true
                                };
                                let r = eng.runtime_mut().apply_clock_offsets(
                                    bar0,
                                    session,
                                    gpc_mhz,
                                    mem_eff_mhz,
                                    probe_only,
                                );
                                kprintln!(
                                    "[clk]  probe={} req=(gpc={}MHz, mclk_eff={}MHz) applied=({}kHz, {}kHz) vbios_gpc=[{},{}]kHz vbios_mclk=[{},{}]kHz mask={:#x} status={:#x}",
                                    probe_only,
                                    gpc_mhz,
                                    mem_eff_mhz,
                                    r.gpc_applied_khz,
                                    r.mclk_applied_khz,
                                    r.gpc_min_khz,
                                    r.gpc_max_khz,
                                    r.mclk_min_khz,
                                    r.mclk_max_khz,
                                    r.patched_mask,
                                    r.status
                                );
                                let mut out = [0u8; 32];
                                out[0..4].copy_from_slice(&r.status.to_le_bytes());
                                out[4..8].copy_from_slice(&r.patched_mask.to_le_bytes());
                                out[8..12].copy_from_slice(&(r.gpc_applied_khz as u32).to_le_bytes());
                                out[12..16].copy_from_slice(&(r.mclk_applied_khz as u32).to_le_bytes());
                                out[16..20].copy_from_slice(&(r.gpc_min_khz as u32).to_le_bytes());
                                out[20..24].copy_from_slice(&(r.gpc_max_khz as u32).to_le_bytes());
                                out[24..28].copy_from_slice(&(r.mclk_min_khz as u32).to_le_bytes());
                                out[28..32].copy_from_slice(&(r.mclk_max_khz as u32).to_le_bytes());
                                push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                            }
                            inference::ipc::STEP_MODE_SET_POWER_LIMIT => {
                                let mut lsink = chaos::serial::LogWriter;
                                let eff_mw = eng.runtime_mut().set_power_limit_mw(
                                    bar0,
                                    session,
                                    arg0,
                                    &mut lsink,
                                );
                                push_reply(
                                    shm,
                                    Message::new(MsgType::ModelAck, msg.seq, &eff_mw.to_le_bytes()),
                                );
                            }
                            inference::ipc::STEP_MODE_Q4_TREE_DRAFT => {
                                let embed_bytes = eng.embed_bytes();
                                let pos_offset = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                if let Some(bulk) = shm_bulk_slice(shm, embed_bytes) {
                                    match eng.step_q4_tree_draft(
                                        bar0,
                                        bar1.as_ref(),
                                        arg0,
                                        pos_offset,
                                        bulk,
                                    ) {
                                        Ok((tree_raw, gpu_ns)) => {
                                            if let Some(out_bulk) = shm_bulk_slice_mut(shm, 320) {
                                                out_bulk.copy_from_slice(&tree_raw);
                                            }
                                            push_reply(
                                                shm,
                                                Message::new(
                                                    MsgType::OutputToken,
                                                    msg.seq,
                                                    &gpu_ns.to_le_bytes(),
                                                ),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!("[q4]   Q4TreeDraft failed: {:?}", err);
                                            send_error(shm, msg.seq, 51);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 52);
                                }
                            }
                            inference::ipc::STEP_MODE_Q4_TREE_VERIFY => {
                                let byte_len = (arg0 as usize).saturating_mul(eng.pair_bytes());
                                if let Some(bulk) = shm_bulk_slice(shm, byte_len.saturating_add(256))
                                {
                                    let mut td = [0u8; 256];
                                    td.copy_from_slice(&bulk[byte_len..byte_len + 256]);
                                    match eng.step_q4_tree_verify(
                                        bar0,
                                        bar1.as_ref(),
                                        &bulk[..byte_len],
                                        arg0,
                                        &td,
                                    ) {
                                        Ok((accept_len, toks, hidraft_sel, gpu_ns)) => {
                                            if let Some(out_bulk) =
                                                shm_bulk_slice_mut(shm, 64 + 26 * 4)
                                            {
                                                for i in 0..16 {
                                                    out_bulk[i * 4..i * 4 + 4]
                                                        .copy_from_slice(&toks[i].to_le_bytes());
                                                }
                                                for i in 0..26 {
                                                    let o = 64 + i * 4;
                                                    out_bulk[o..o + 4].copy_from_slice(
                                                        &hidraft_sel[i].to_le_bytes(),
                                                    );
                                                }
                                            }
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&accept_len.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::OutputToken, msg.seq, &out),
                                            );
                                        }
                                        Err(err) => {
                                            let (gg, gp, pb, qm) =
                                                eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   Q4TreeVerify failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                err,
                                                gg,
                                                gp,
                                                pb,
                                                qm
                                            );
                                            let mut lsink = chaos::serial::LogWriter;
                                            session.log_rm.drain_to(&mut lsink);
                                            session.log_intr.drain_to(&mut lsink);
                                            send_error(shm, msg.seq, 53);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 54);
                                }
                            }
                            inference::ipc::STEP_MODE_HIDRAFT_EXPORT => {
                                if p.len() < 16 {
                                    send_error(shm, msg.seq, 41);
                                } else {
                                    let start_page = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let num_pages = u32::from_le_bytes(p[12..16].try_into().unwrap());
                                    let need = (num_pages as usize).saturating_mul(eng.hidraft_page_bytes());
                                    let Some(dst_buf) = shm_bulk_slice_mut(shm, need) else {
                                        send_error(shm, msg.seq, 41);
                                        continue;
                                    };
                                    match eng.hidraft_export_pages(
                                        bar0,
                                        bar1.as_ref(),
                                        arg0,
                                        start_page,
                                        num_pages,
                                        dst_buf,
                                    ) {
                                        Ok((written, dma_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&written.to_le_bytes());
                                            out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   HiDraftExport slot={} start={} n={} failed: {:?}",
                                                arg0, start_page, num_pages, err
                                            );
                                            send_error(shm, msg.seq, 42);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_HIDRAFT_INSTALL => {
                                if p.len() < 12 {
                                    send_error(shm, msg.seq, 43);
                                } else {
                                    let num_pages = u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize;
                                    let hdr_bytes = num_pages.saturating_mul(16);
                                    let data_bytes = num_pages.saturating_mul(eng.hidraft_page_bytes());
                                    let tot = hdr_bytes.saturating_add(data_bytes);
                                    if num_pages == 0 || num_pages > 32 {
                                        send_error(shm, msg.seq, 43);
                                        continue;
                                    }
                                    let Some(src_buf) = shm_bulk_slice(shm, tot) else {
                                        send_error(shm, msg.seq, 43);
                                        continue;
                                    };
                                    let mut entries = [inference::qwen4::kernels::HiDraftXferEntry::default(); 32];
                                    for i in 0..num_pages {
                                        let o = i * 16;
                                        entries[i] = inference::qwen4::kernels::HiDraftXferEntry {
                                            orig_page: u32::from_le_bytes(src_buf[o..o + 4].try_into().unwrap()),
                                            dst_vpage: u32::from_le_bytes(src_buf[o + 4..o + 8].try_into().unwrap()),
                                            ring_page: u32::from_le_bytes(src_buf[o + 8..o + 12].try_into().unwrap()),
                                            _pad: 0,
                                        };
                                    }
                                    match eng.hidraft_install_pages(
                                        bar0,
                                        bar1.as_ref(),
                                        arg0,
                                        &entries[..num_pages],
                                        &src_buf[hdr_bytes..tot],
                                    ) {
                                        Ok(dma_ns) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &dma_ns.to_le_bytes()),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   HiDraftInstall slot={} n={} failed: {:?}",
                                                arg0, num_pages, err
                                            );
                                            send_error(shm, msg.seq, 44);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_SLOT_RESET => {
                                let temp = if p.len() >= 12 {
                                    f32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0.0
                                };
                                let seed = if p.len() >= 20 {
                                    u64::from_le_bytes(p[12..20].try_into().unwrap())
                                } else {
                                    1
                                };
                                let req_loop_depth = if p.len() >= 24 {
                                    u32::from_le_bytes(p[20..24].try_into().unwrap())
                                } else {
                                    0
                                };
                                let sampling = inference::ipc::SamplingParams::decode(
                                    temp,
                                    if p.len() >= 24 { &p[24..] } else { &[] },
                                );
                                match eng.reset_active_slot(
                                    bar0,
                                    bar1.as_ref(),
                                    arg0,
                                    sampling,
                                    seed,
                                    req_loop_depth,
                                ) {
                                    Ok(()) => push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[])),
                                    Err(err) => {
                                        kprintln!("[q4]   SlotReset slot={} failed: {:?}", arg0, err);
                                        send_error(shm, msg.seq, 21);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_SLOT_CACHE_RESTORE => {
                                let cache_slot = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let temp = if p.len() >= 16 {
                                    f32::from_le_bytes(p[12..16].try_into().unwrap())
                                } else {
                                    0.0
                                };
                                let seed = if p.len() >= 24 {
                                    u64::from_le_bytes(p[16..24].try_into().unwrap())
                                } else {
                                    1
                                };
                                let req_loop_depth = if p.len() >= 28 {
                                    u32::from_le_bytes(p[24..28].try_into().unwrap())
                                } else {
                                    0
                                };
                                let sampling = inference::ipc::SamplingParams::decode(
                                    temp,
                                    if p.len() >= 28 { &p[28..] } else { &[] },
                                );
                                match eng.restore_prefix_to_slot(
                                    bar0,
                                    bar1.as_ref(),
                                    arg0,
                                    cache_slot,
                                    sampling,
                                    seed,
                                    req_loop_depth,
                                ) {
                                    Ok((restored_pos, dma_ns)) => {
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&restored_pos.to_le_bytes());
                                        out[4..12].copy_from_slice(&dma_ns.to_le_bytes());
                                        push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &out));
                                    }
                                    Err(err) => {
                                        kprintln!("[q4]   SlotCacheRestore active={} cache={} failed: {:?}", arg0, cache_slot, err);
                                        send_error(shm, msg.seq, 22);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_MB_STEP => {
                                let b = arg0 as usize;
                                let use_t1 = p.len() >= 12
                                    && u32::from_le_bytes(p[8..12].try_into().unwrap()) == 1;
                                if b >= 1
                                    && b <= inference::ipc::MAX_BATCH_SLOTS
                                    && p.len() >= 12 + b * 4
                                    && let Some(bulk) =
                                        shm_bulk_slice(shm, b.saturating_mul(eng.pair_bytes()))
                                {
                                    let mut slots = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                    for bi in 0..b {
                                        slots[bi] = u32::from_le_bytes(
                                            p[12 + bi * 4..16 + bi * 4].try_into().unwrap(),
                                        );
                                    }
                                    match eng.step_multi_batch(
                                        bar0,
                                        bar1.as_ref(),
                                        bulk,
                                        &slots[..b],
                                        use_t1,
                                    ) {
                                        Ok((toks, gpu_ns)) => {
                                            let mut out = [0u8; inference::ipc::MAX_BATCH_SLOTS * 4 + 8];
                                            for bi in 0..inference::ipc::MAX_BATCH_SLOTS {
                                                out[bi * 4..bi * 4 + 4]
                                                    .copy_from_slice(&toks[bi].to_le_bytes());
                                            }
                                            let g_off = inference::ipc::MAX_BATCH_SLOTS * 4;
                                            out[g_off..g_off + 8].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::OutputToken, msg.seq, &out),
                                            );
                                        }
                                        Err(err) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   MbStep b={} failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                b, err, gg, gp, pb, qm
                                            );
                                            let mut lsink = chaos::serial::LogWriter;
                                            session.log_rm.drain_to(&mut lsink);
                                            session.log_intr.drain_to(&mut lsink);
                                            send_error(shm, msg.seq, 23);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 24);
                                }
                            }
                            inference::ipc::STEP_MODE_SLOT_PREFILL => {
                                let tok_count = arg0;
                                let slot_id = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let want_sample = p.len() >= 16
                                    && u32::from_le_bytes(p[12..16].try_into().unwrap()) != 0;
                                let byte_len =
                                    (tok_count as usize).saturating_mul(eng.pair_bytes());
                                if let Some(bulk) = shm_bulk_slice(shm, byte_len) {
                                    match eng.step_slot_prefill(
                                        bar0,
                                        bar1.as_ref(),
                                        slot_id,
                                        bulk,
                                        tok_count,
                                        want_sample,
                                    ) {
                                        Ok((tok_id, gpu_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&tok_id.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(shm, Message::new(MsgType::OutputToken, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            kprintln!("[q4]   SlotPrefill slot={} n={} failed: {:?}", slot_id, tok_count, err);
                                            send_error(shm, msg.seq, 25);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 26);
                                }
                            }
                            inference::ipc::STEP_MODE_MB_DF_DRAFT => {
                                let l_cnt = arg0 as usize;
                                let emb_total = l_cnt.checked_mul(eng.embed_bytes());
                                let anc_bytes = inference::ipc::MAX_BATCH_SLOTS * 4;
                                if l_cnt >= 1
                                    && l_cnt <= inference::ipc::MAX_BATCH_SLOTS
                                    && p.len() >= 20
                                    && let Some(emb_len) = emb_total
                                    && let Some(in_len) = emb_len.checked_add(anc_bytes)
                                {
                                    let k_blk = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let packed_slots = u64::from_le_bytes(p[12..20].try_into().unwrap());
                                    let mut slots = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                    for li in 0..l_cnt {
                                        slots[li] = ((packed_slots >> (li * 8)) & 0xFF) as u32;
                                    }
                                    let step_res = if let Some(bulk) = shm_bulk_slice(shm, in_len) {
                                        let mut anchors = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                        for li in 0..l_cnt {
                                            let ao = emb_len + li * 4;
                                            anchors[li] = u32::from_le_bytes(
                                                bulk[ao..ao + 4].try_into().unwrap(),
                                            );
                                        }
                                        Some(eng.step_mb_df_draft(
                                            bar0,
                                            bar1.as_ref(),
                                            &slots[..l_cnt],
                                            &anchors[..l_cnt],
                                            &bulk[..emb_len],
                                            k_blk,
                                        ))
                                    } else {
                                        None
                                    };
                                    match step_res {
                                        Some(Ok((draft_ids, gpu_ns))) => {
                                            let obulk_len = inference::ipc::MAX_BATCH_SLOTS * 7 * 4;
                                            if let Some(obulk) = shm_bulk_slice_mut(shm, obulk_len) {
                                                for li in 0..inference::ipc::MAX_BATCH_SLOTS {
                                                    for d in 0..7 {
                                                        let o = (li * 7 + d) * 4;
                                                        obulk[o..o + 4].copy_from_slice(&draft_ids[li][d].to_le_bytes());
                                                    }
                                                }
                                                push_reply(
                                                    shm,
                                                    Message::new(MsgType::OutputToken, msg.seq, &gpu_ns.to_le_bytes()),
                                                );
                                            } else {
                                                send_error(shm, msg.seq, 27);
                                            }
                                        }
                                        Some(Err(err)) => {
                                            kprintln!("[q4]   MbDfDraft l={} k={} failed: {:?}", l_cnt, k_blk, err);
                                            send_error(shm, msg.seq, 28);
                                        }
                                        None => {
                                            send_error(shm, msg.seq, 29);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 29);
                                }
                            }
                            inference::ipc::STEP_MODE_MB_DF_VERIFY => {
                                let l_cnt = arg0 as usize;
                                if l_cnt >= 1
                                    && l_cnt <= inference::ipc::MAX_BATCH_SLOTS
                                    && p.len() >= 24
                                {
                                    let k_blk = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let packed_slots = u64::from_le_bytes(p[12..20].try_into().unwrap());
                                    let use_t1 = u32::from_le_bytes(p[20..24].try_into().unwrap()) == 1;
                                    let mut slots = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                    for li in 0..l_cnt {
                                        slots[li] = ((packed_slots >> (li * 8)) & 0xFF) as u32;
                                    }
                                    let dids_len = inference::ipc::MAX_BATCH_SLOTS * 7 * 4;
                                    let checked_lens = if (2..=8).contains(&k_blk) {
                                        l_cnt
                                            .checked_mul(k_blk as usize)
                                            .and_then(|t| t.checked_mul(eng.pair_bytes()))
                                            .and_then(|pl| pl.checked_add(dids_len).map(|tot| (pl, tot)))
                                    } else {
                                        None
                                    };
                                    let step_res = if let Some((pairs_len, tot_len)) = checked_lens
                                        && let Some(bulk) = shm_bulk_slice(shm, tot_len)
                                    {
                                        let mut draft_ids = [[0u32; 7]; inference::ipc::MAX_BATCH_SLOTS];
                                        for li in 0..inference::ipc::MAX_BATCH_SLOTS {
                                            for d in 0..7 {
                                                let o = pairs_len + (li * 7 + d) * 4;
                                                draft_ids[li][d] = u32::from_le_bytes(bulk[o..o + 4].try_into().unwrap());
                                            }
                                        }
                                        Some(eng.step_mb_df_verify(
                                            bar0,
                                            bar1.as_ref(),
                                            &slots[..l_cnt],
                                            &bulk[..pairs_len],
                                            &draft_ids,
                                            k_blk,
                                            use_t1,
                                        ))
                                    } else {
                                        None
                                    };
                                    match step_res {
                                        Some(Ok((acc_lens, out_toks, hidraft_sels, gpu_ns))) => {
                                            let toks_len = inference::ipc::MAX_BATCH_SLOTS * 8 * 4;
                                            let hd_len = inference::ipc::MAX_BATCH_SLOTS * 26 * 4;
                                            let obulk_len = toks_len + hd_len;
                                            if let Some(obulk) = shm_bulk_slice_mut(shm, obulk_len) {
                                                for li in 0..inference::ipc::MAX_BATCH_SLOTS {
                                                    for t in 0..8 {
                                                        let o = (li * 8 + t) * 4;
                                                        obulk[o..o + 4].copy_from_slice(&out_toks[li][t].to_le_bytes());
                                                    }
                                                    for i in 0..26 {
                                                        let o = toks_len + (li * 26 + i) * 4;
                                                        obulk[o..o + 4].copy_from_slice(&hidraft_sels[li][i].to_le_bytes());
                                                    }
                                                }
                                                let mut out = [0u8; inference::ipc::MAX_BATCH_SLOTS * 4 + 8];
                                                for li in 0..inference::ipc::MAX_BATCH_SLOTS {
                                                    out[li * 4..li * 4 + 4].copy_from_slice(&acc_lens[li].to_le_bytes());
                                                }
                                                let g_off = inference::ipc::MAX_BATCH_SLOTS * 4;
                                                out[g_off..g_off + 8].copy_from_slice(&gpu_ns.to_le_bytes());
                                                push_reply(shm, Message::new(MsgType::OutputToken, msg.seq, &out));
                                            } else {
                                                send_error(shm, msg.seq, 30);
                                            }
                                        }
                                        Some(Err(err)) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   MbDfVerify l={} k={} failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                l_cnt, k_blk, err, gg, gp, pb, qm
                                            );
                                            send_error(shm, msg.seq, 31);
                                        }
                                        None => {
                                            send_error(shm, msg.seq, 32);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 33);
                                }
                            }
                            inference::ipc::STEP_MODE_PF_STAGE => {
                                let tok_count = arg0;
                                let tok_off = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let byte_len =
                                    (tok_count as usize).saturating_mul(eng.pair_bytes());
                                if let Some(bulk) = shm_bulk_slice(shm, byte_len) {
                                    match eng.stage_pf_pairs(
                                        bar0,
                                        bar1.as_ref(),
                                        tok_off,
                                        tok_count,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(shm, Message::new(MsgType::ModelAck, msg.seq, &[]));
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   PfStage off={} n={} failed: {:?}",
                                                tok_off, tok_count, err
                                            );
                                            send_error(shm, msg.seq, 34);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 35);
                                }
                            }
                            inference::ipc::STEP_MODE_PF_EXEC => {
                                let tok_count = arg0;
                                let flags = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let skip_df = (flags & 1) != 0;
                                let want_sample = (flags & 2) != 0;
                                let slot_id = if p.len() >= 16 {
                                    u32::from_le_bytes(p[12..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                if want_sample {
                                    match eng.exec_pf_large_sample(bar0, bar1.as_ref(), tok_count, skip_df, slot_id) {
                                        Ok((tok, gpu_ns)) => {
                                            let mut rb = [0u8; 12];
                                            rb[0..4].copy_from_slice(&tok.to_le_bytes());
                                            rb[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &rb),
                                            );
                                        }
                                        Err(err) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   PfExecSample n={} failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                tok_count, err, gg, gp, pb, qm
                                            );
                                            let mut lsink = chaos::serial::LogWriter;
                                            session.log_rm.drain_to(&mut lsink);
                                            session.log_intr.drain_to(&mut lsink);
                                            send_error(shm, msg.seq, 36);
                                        }
                                    }
                                } else {
                                    match eng.exec_pf_large(bar0, bar1.as_ref(), tok_count, skip_df, slot_id) {
                                        Ok(gpu_ns) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &gpu_ns.to_le_bytes()),
                                            );
                                        }
                                        Err(err) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   PfExec n={} failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                tok_count, err, gg, gp, pb, qm
                                            );
                                            let mut lsink = chaos::serial::LogWriter;
                                            session.log_rm.drain_to(&mut lsink);
                                            session.log_intr.drain_to(&mut lsink);
                                            send_error(shm, msg.seq, 36);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_SET_MROPE => {
                                let count = arg0 as usize;
                                let rope_delta = if p.len() >= 12 {
                                    i32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let slot_id = if p.len() >= 16 {
                                    u32::from_le_bytes(p[12..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                let byte_len = count.saturating_mul(12);
                                let slice_opt = if byte_len == 0 {
                                    Some(&[][..])
                                } else {
                                    shm_bulk_slice(shm, byte_len)
                                };
                                if let Some(bulk) = slice_opt {
                                    match eng.set_mrope(
                                        bar0,
                                        bar1.as_ref(),
                                        slot_id,
                                        rope_delta,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   SetMrope slot={} n={} delta={} failed: {:?}",
                                                slot_id, count, rope_delta, err
                                            );
                                            send_error(shm, msg.seq, 37);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 38);
                                }
                            }
                            inference::ipc::STEP_MODE_VIS_UPLOAD => {
                                let len = arg0 as usize;
                                let vram_off = if p.len() >= 16 {
                                    u64::from_le_bytes(p[8..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                if let Some(bulk) = shm_bulk_slice(shm, len) {
                                    match eng.upload_vis_weight_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        vram_off,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   VisUpload@{:#x} failed: {:?}",
                                                vram_off, err
                                            );
                                            send_error(shm, msg.seq, 39);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 40);
                                }
                            }
                            inference::ipc::STEP_MODE_EMBED_UPLOAD => {
                                let len = arg0 as usize;
                                let vram_off = if p.len() >= 16 {
                                    u64::from_le_bytes(p[8..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                if let Some(bulk) = shm_bulk_slice(shm, len) {
                                    match eng.upload_embed_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        vram_off,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[nc]   EmbedUpload@{:#x} failed: {:?}",
                                                vram_off, err
                                            );
                                            send_error(shm, msg.seq, 51);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 52);
                                }
                            }
                            inference::ipc::STEP_MODE_NC_VERIFY_PLD => {
                                let span_lock = (arg0 >> 31) & 1;
                                let depth = ((arg0 & 0x7FFF_FFFF) as usize).clamp(2, 8);
                                if p.len() < 8 + depth * 4 {
                                    send_error(shm, msg.seq, 56);
                                } else {
                                    let mut dtoks = [0u32; 8];
                                    for i in 0..depth {
                                        let o = 8 + i * 4;
                                        dtoks[i] = u32::from_le_bytes(p[o..o + 4].try_into().unwrap());
                                    }
                                    match eng.step_nc_pld(bar0, bar1.as_ref(), &dtoks[..depth], span_lock) {
                                        Ok((accept, toks, gpu_ns)) => {
                                            let mut out = [0u8; 44];
                                            out[0..4].copy_from_slice(&accept.to_le_bytes());
                                            for i in 0..8 {
                                                out[4 + i * 4..8 + i * 4]
                                                    .copy_from_slice(&toks[i].to_le_bytes());
                                            }
                                            out[36..44].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::OutputToken, msg.seq, &out),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!("[nc]   NcPld({}) failed: {:?}", depth, err);
                                            send_error(shm, msg.seq, 56);
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_NC_SPEC4 => {
                                let has_depth = p.len() >= 12;
                                let depth = if has_depth {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    4
                                };
                                match eng.step_nc_spec(bar0, bar1.as_ref(), arg0, depth) {
                                    Ok((accept, toks, gpu_ns)) => {
                                        if has_depth {
                                            let mut out = [0u8; 44];
                                            out[0..4].copy_from_slice(&accept.to_le_bytes());
                                            for i in 0..8 {
                                                out[4 + i * 4..8 + i * 4]
                                                    .copy_from_slice(&toks[i].to_le_bytes());
                                            }
                                            out[36..44].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::OutputToken, msg.seq, &out),
                                            );
                                        } else {
                                            let mut out = [0u8; 28];
                                            out[0..4].copy_from_slice(&accept.to_le_bytes());
                                            for i in 0..4 {
                                                out[4 + i * 4..8 + i * 4]
                                                    .copy_from_slice(&toks[i].to_le_bytes());
                                            }
                                            out[20..28].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::OutputToken, msg.seq, &out),
                                            );
                                        }
                                    }
                                    Err(err) => {
                                        kprintln!("[nc]   NcSpec({}) failed: {:?}", depth, err);
                                        send_error(shm, msg.seq, 53);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_GL_DF16 => {
                                let arg2 = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let suf_len = ((arg2 & 0xFF) as usize).min(31);
                                let tree_mode = ((arg2 >> 8) & 0xFF) as u8;
                                let mut suf_buf = [0u32; 31];
                                if suf_len > 0
                                    && let Some(in_bulk) = shm_bulk_slice(shm, suf_len * 4)
                                {
                                    for i in 0..suf_len {
                                        suf_buf[i] = u32::from_le_bytes(
                                            in_bulk[i * 4..i * 4 + 4].try_into().unwrap(),
                                        );
                                    }
                                }
                                match eng.step_gl_df16(bar0, bar1.as_ref(), arg0, &suf_buf[..suf_len], tree_mode) {
                                    Ok((accept, toks, gpu_ns)) => {
                                        if let Some(out_bulk) = shm_bulk_slice_mut(shm, 128) {
                                            for i in 0..32 {
                                                out_bulk[i * 4..i * 4 + 4]
                                                    .copy_from_slice(&toks[i].to_le_bytes());
                                            }
                                        }
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&accept.to_le_bytes());
                                        out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                        push_reply(
                                            shm,
                                            Message::new(MsgType::OutputToken, msg.seq, &out),
                                        );
                                    }
                                    Err(err) => {
                                        kprintln!("[gl]   GlDf16 failed: {:?}", err);
                                        send_error(shm, msg.seq, 55);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_NC_DF16 => {
                                let verify_b = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    16
                                };
                                match eng.step_nc_df16(bar0, bar1.as_ref(), arg0, verify_b) {
                                    Ok((accept, toks, gpu_ns)) => {
                                        if let Some(out_bulk) = shm_bulk_slice_mut(shm, 64) {
                                            for i in 0..16 {
                                                out_bulk[i * 4..i * 4 + 4]
                                                    .copy_from_slice(&toks[i].to_le_bytes());
                                            }
                                        }
                                        let mut out = [0u8; 12];
                                        out[0..4].copy_from_slice(&accept.to_le_bytes());
                                        out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                        push_reply(
                                            shm,
                                            Message::new(MsgType::OutputToken, msg.seq, &out),
                                        );
                                    }
                                    Err(err) => {
                                        kprintln!("[nc]   NcDf16 failed: {:?}", err);
                                        send_error(shm, msg.seq, 56);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_GL_MB_DF16 => {
                                let l_cnt = (arg0 as usize).min(4);
                                if l_cnt >= 1 && p.len() >= 12 + l_cnt * 4 {
                                    let packed = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let mut lane_slots = [0u32; 4];
                                    let mut anchors = [0u32; 4];
                                    for li in 0..l_cnt {
                                        lane_slots[li] = (packed >> (li * 8)) & 0xFF;
                                        let off = 12 + li * 4;
                                        anchors[li] = u32::from_le_bytes(p[off..off + 4].try_into().unwrap());
                                    }
                                    match eng.step_gl_mb_df16(
                                        bar0,
                                        bar1.as_ref(),
                                        &lane_slots[..l_cnt],
                                        &anchors[..l_cnt],
                                    ) {
                                        Ok((accepts, toks, gpu_ns)) => {
                                            if let Some(bulk) = shm_bulk_slice_mut(shm, 256) {
                                                for i in 0..64 {
                                                    bulk[i * 4..i * 4 + 4]
                                                        .copy_from_slice(&toks[i].to_le_bytes());
                                                }
                                                let mut out = [0u8; 12];
                                                out[0..4].copy_from_slice(&accepts);
                                                out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                                push_reply(
                                                    shm,
                                                    Message::new(MsgType::OutputToken, msg.seq, &out),
                                                );
                                            } else {
                                                send_error(shm, msg.seq, 57);
                                            }
                                        }
                                        Err(err) => {
                                            kprintln!("[gl]   GlMbDf16({}) failed: {:?}", l_cnt, err);
                                            send_error(shm, msg.seq, 58);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 59);
                                }
                            }
                            inference::ipc::STEP_MODE_NC_MB_SPEC4 => {
                                let l_cnt = ((arg0 & 0xFF) as usize).min(inference::ipc::MAX_BATCH_SLOTS);
                                let depth_req = ((arg0 >> 8) & 0xFF) as usize;
                                let lane_span_mask = (arg0 >> 16) & 0xFF;
                                if l_cnt >= 1 && p.len() >= 12 + l_cnt * 4 {
                                    let packed = u32::from_le_bytes(p[8..12].try_into().unwrap());
                                    let mut lane_slots = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                    let mut anchors = [0u32; inference::ipc::MAX_BATCH_SLOTS];
                                    for li in 0..l_cnt {
                                        lane_slots[li] = (packed >> (li * 4)) & 0xF;
                                        let off = 12 + li * 4;
                                        anchors[li] = u32::from_le_bytes(p[off..off + 4].try_into().unwrap());
                                    }
                                    match eng.step_nc_mb_spec4(
                                        bar0,
                                        bar1.as_ref(),
                                        &lane_slots[..l_cnt],
                                        &anchors[..l_cnt],
                                        depth_req,
                                        lane_span_mask,
                                    ) {
                                        Ok((accepts, toks, gpu_ns)) => {
                                            if let Some(bulk) = shm_bulk_slice_mut(shm, 128) {
                                                for i in 0..32 {
                                                    bulk[i * 4..i * 4 + 4]
                                                        .copy_from_slice(&toks[i].to_le_bytes());
                                                }
                                                let mut out = [0u8; 16];
                                                out[0..8].copy_from_slice(&accepts);
                                                out[8..16].copy_from_slice(&gpu_ns.to_le_bytes());
                                                push_reply(
                                                    shm,
                                                    Message::new(MsgType::OutputToken, msg.seq, &out),
                                                );
                                            } else {
                                                send_error(shm, msg.seq, 54);
                                            }
                                        }
                                        Err(_) => {
                                            send_error(shm, msg.seq, 55);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 56);
                                }
                            }
                            inference::ipc::STEP_MODE_SET_COPRUNE => {
                                let probs: Option<[u8; 32]> = if p.len() >= 40 {
                                    Some(p[8..40].try_into().unwrap())
                                } else {
                                    None
                                };
                                match eng.set_coprune_cfg(bar0, bar1.as_ref(), arg0, probs.as_ref()) {
                                    Ok(()) => {
                                        kprintln!("[nc]   set_coprune_cfg=0x{:08x}", arg0);
                                        push_reply(
                                            shm,
                                            Message::new(MsgType::ModelAck, msg.seq, &arg0.to_le_bytes()),
                                        );
                                    }
                                    Err(_) => send_error(shm, msg.seq, 60),
                                }
                            }
                            inference::ipc::STEP_MODE_SET_DRIFTGUARD => {
                                let mask_len = arg0 as usize;
                                if p.len() < 48 {
                                    send_error(shm, msg.seq, 63);
                                } else {
                                    let cfg_raw: [u8; 40] = p[8..48].try_into().unwrap();
                                    let mask_opt = if mask_len == 0 {
                                        Some(None)
                                    } else {
                                        shm_bulk_slice(shm, mask_len).map(Some)
                                    };
                                    if let Some(mask) = mask_opt {
                                        match eng.set_driftguard_cfg(
                                            bar0,
                                            bar1.as_ref(),
                                            &cfg_raw,
                                            mask,
                                        ) {
                                            Ok(flags) => {
                                                kprintln!(
                                                    "[nc]   set_driftguard: flags=0x{:x} mask={}B",
                                                    flags,
                                                    mask_len
                                                );
                                                push_reply(
                                                    shm,
                                                    Message::new(
                                                        MsgType::ModelAck,
                                                        msg.seq,
                                                        &flags.to_le_bytes(),
                                                    ),
                                                );
                                            }
                                            Err(_) => send_error(shm, msg.seq, 63),
                                        }
                                    } else {
                                        send_error(shm, msg.seq, 64);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_NC_TEACHER_RUN => {
                                let seq_len = arg0;
                                if p.len() < 16 {
                                    send_error(shm, msg.seq, 65);
                                } else {
                                    let num_anchors =
                                        u32::from_le_bytes(p[8..12].try_into().unwrap()) as usize;
                                    let req_flags =
                                        u32::from_le_bytes(p[12..16].try_into().unwrap());
                                    let eb = eng.embed_bytes();
                                    let emb_len = (seq_len as usize).checked_mul(eb);
                                    let anc_len = num_anchors.checked_mul(4);
                                    let in_len = emb_len.and_then(|e| anc_len.and_then(|a| e.checked_add(a)));
                                    let max_inline = num_anchors.saturating_mul(
                                        inference::ipc::TEACHER_TOP64_IDS_ANCHOR_BYTES
                                            + inference::ipc::TEACHER_TOP64_LOGITS_ANCHOR_BYTES
                                            + 4
                                            + eb,
                                    );
                                    if num_anchors == 0
                                        || num_anchors > inference::ipc::TEACHER_MAX_ANCHORS
                                        || in_len.is_none()
                                    {
                                        send_error(shm, msg.seq, 65);
                                    } else {
                                        let emb_bytes_len = emb_len.unwrap();
                                        let total_in_len = in_len.unwrap();
                                        let mut anchors = [0u32; inference::ipc::TEACHER_MAX_ANCHORS];
                                        let stage_res = if let Some(in_bulk) =
                                            shm_bulk_slice(shm, total_in_len)
                                        {
                                            for mi in 0..num_anchors {
                                                let o = emb_bytes_len + mi * 4;
                                                anchors[mi] = u32::from_le_bytes(
                                                    in_bulk[o..o + 4].try_into().unwrap(),
                                                );
                                            }
                                            Some(eng.stage_nc_teacher_embeds(
                                                bar0,
                                                bar1.as_ref(),
                                                &in_bulk[..emb_bytes_len],
                                                seq_len,
                                            ))
                                        } else {
                                            None
                                        };
                                        match stage_res {
                                            Some(Ok(())) => {
                                                if let Some(out_bulk) =
                                                    shm_bulk_slice_mut(shm, max_inline)
                                                {
                                                    match eng.exec_nc_teacher_run(
                                                        bar0,
                                                        bar1.as_ref(),
                                                        seq_len,
                                                        &anchors[..num_anchors],
                                                        req_flags,
                                                        out_bulk,
                                                    ) {
                                                        Ok((
                                                            actual_flags,
                                                            inline_bytes,
                                                            gpu_ns,
                                                            dsa_bytes,
                                                            gdp_bytes,
                                                            df_taps_bytes,
                                                        )) => {
                                                            let mut out = [0u8; 28];
                                                            out[0..4].copy_from_slice(
                                                                &actual_flags.to_le_bytes(),
                                                            );
                                                            out[4..8].copy_from_slice(
                                                                &inline_bytes.to_le_bytes(),
                                                            );
                                                            out[8..16].copy_from_slice(
                                                                &gpu_ns.to_le_bytes(),
                                                            );
                                                            out[16..20].copy_from_slice(
                                                                &dsa_bytes.to_le_bytes(),
                                                            );
                                                            out[20..24].copy_from_slice(
                                                                &gdp_bytes.to_le_bytes(),
                                                            );
                                                            out[24..28].copy_from_slice(
                                                                &df_taps_bytes.to_le_bytes(),
                                                            );
                                                            push_reply(
                                                                shm,
                                                                Message::new(
                                                                    MsgType::ModelAck,
                                                                    msg.seq,
                                                                    &out,
                                                                ),
                                                            );
                                                        }
                                                        Err(err) => {
                                                            kprintln!(
                                                                "[nc]   TeacherRun L={} M={} flags=0x{:x} failed: {:?}",
                                                                seq_len,
                                                                num_anchors,
                                                                req_flags,
                                                                err
                                                            );
                                                            send_error(shm, msg.seq, 66);
                                                        }
                                                    }
                                                } else {
                                                    send_error(shm, msg.seq, 67);
                                                }
                                            }
                                            Some(Err(err)) => {
                                                kprintln!(
                                                    "[nc]   TeacherStage L={} failed: {:?}",
                                                    seq_len,
                                                    err
                                                );
                                                send_error(shm, msg.seq, 66);
                                            }
                                            None => send_error(shm, msg.seq, 67),
                                        }
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_NC_TEACHER_READ => {
                                let section = arg0;
                                if p.len() < 20 {
                                    send_error(shm, msg.seq, 68);
                                } else {
                                    let byte_off =
                                        u64::from_le_bytes(p[8..16].try_into().unwrap());
                                    let chunk_len =
                                        u32::from_le_bytes(p[16..20].try_into().unwrap()) as usize;
                                    let mut empty = [];
                                    let dst_opt = if section
                                        == inference::ipc::TEACHER_SECTION_CLEANUP
                                    {
                                        Some(&mut empty[..])
                                    } else {
                                        shm_bulk_slice_mut(shm, chunk_len)
                                    };
                                    if let Some(dst_buf) = dst_opt {
                                        match eng.step_nc_teacher_read(
                                            bar0,
                                            bar1.as_ref(),
                                            section,
                                            byte_off,
                                            dst_buf,
                                        ) {
                                            Ok(written) => {
                                                push_reply(
                                                    shm,
                                                    Message::new(
                                                        MsgType::ModelAck,
                                                        msg.seq,
                                                        &written.to_le_bytes(),
                                                    ),
                                                );
                                            }
                                            Err(err) => {
                                                kprintln!(
                                                    "[nc]   TeacherRead sec={} off={} len={} failed: {:?}",
                                                    section,
                                                    byte_off,
                                                    chunk_len,
                                                    err
                                                );
                                                send_error(shm, msg.seq, 69);
                                            }
                                        }
                                    } else {
                                        send_error(shm, msg.seq, 68);
                                    }
                                }
                            }
                            inference::ipc::STEP_MODE_SET_FRSPEC => {
                                let len = arg0 as usize;
                                let byte_off = if p.len() >= 16 {
                                    u64::from_le_bytes(p[8..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                let draft_tiles = if p.len() >= 20 {
                                    u32::from_le_bytes(p[16..20].try_into().unwrap())
                                } else {
                                    8192
                                };
                                let commit = if p.len() >= 24 {
                                    u32::from_le_bytes(p[20..24].try_into().unwrap())
                                } else {
                                    0
                                };
                                let bulk_opt = if len == 0 {
                                    Some(&[][..])
                                } else {
                                    shm_bulk_slice(shm, len)
                                };
                                if let Some(bulk) = bulk_opt {
                                    match eng.set_frspec_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        byte_off,
                                        bulk,
                                        draft_tiles,
                                        commit,
                                    ) {
                                        Ok(repack_ns) => {
                                            if commit != 0 {
                                                kprintln!(
                                                    "[nc]   set_frspec: draft_tiles={} ({}K) commit={} repack={}us",
                                                    draft_tiles,
                                                    (draft_tiles * 32) / 1024,
                                                    commit,
                                                    repack_ns / 1000
                                                );
                                            }
                                            push_reply(
                                                shm,
                                                Message::new(
                                                    MsgType::ModelAck,
                                                    msg.seq,
                                                    &repack_ns.to_le_bytes(),
                                                ),
                                            );
                                        }
                                        Err(_) => send_error(shm, msg.seq, 61),
                                    }
                                } else {
                                    send_error(shm, msg.seq, 62);
                                }
                            }
                            inference::ipc::STEP_MODE_AUD_UPLOAD => {
                                let len = arg0 as usize;
                                let vram_off = if p.len() >= 16 {
                                    u64::from_le_bytes(p[8..16].try_into().unwrap())
                                } else {
                                    0
                                };
                                if let Some(bulk) = shm_bulk_slice(shm, len) {
                                    match eng.upload_aud_weight_chunk(
                                        bar0,
                                        bar1.as_ref(),
                                        vram_off,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[mc]   AudUpload@{:#x} failed: {:?}",
                                                vram_off, err
                                            );
                                            send_error(shm, msg.seq, 63);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 64);
                                }
                            }
                            inference::ipc::STEP_MODE_AUD_STAGE => {
                                let len = arg0 as usize;
                                let byte_off = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                if let Some(bulk) = shm_bulk_slice(shm, len) {
                                    match eng.stage_aud_mel(
                                        bar0,
                                        bar1.as_ref(),
                                        byte_off,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[mc]   AudStage@{:#x} failed: {:?}",
                                                byte_off, err
                                            );
                                            send_error(shm, msg.seq, 65);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 66);
                                }
                            }
                            inference::ipc::STEP_MODE_AUD_EXEC => {
                                let t_mel = arg0;
                                let t_cnn = if t_mel >= 1 { (t_mel - 1) / 2 + 1 } else { 0 };
                                let t_out = if t_cnn >= 5 { (t_cnn - 5) / 5 + 1 } else { 0 };
                                let out_bytes =
                                    (t_out as usize).saturating_mul(eng.aud_out_hidden() * 2);
                                if out_bytes > 0
                                    && let Some(obulk) = shm_bulk_slice_mut(shm, out_bytes)
                                {
                                    match eng.exec_aud_encode(
                                        bar0,
                                        bar1.as_ref(),
                                        t_mel,
                                        obulk,
                                    ) {
                                        Ok((nt, gpu_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&nt.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &out),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[mc]   AudExec t_mel={} failed: {:?}",
                                                t_mel, err
                                            );
                                            send_error(shm, msg.seq, 67);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 68);
                                }
                            }
                            inference::ipc::STEP_MODE_VIS_STAGE => {
                                let len = arg0 as usize;
                                let byte_off = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                if let Some(bulk) = shm_bulk_slice(shm, len) {
                                    match eng.stage_vis_patches(
                                        bar0,
                                        bar1.as_ref(),
                                        byte_off,
                                        bulk,
                                    ) {
                                        Ok(()) => {
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &[]),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   VisStage@{:#x} failed: {:?}",
                                                byte_off, err
                                            );
                                            send_error(shm, msg.seq, 41);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 42);
                                }
                            }
                            inference::ipc::STEP_MODE_VIS_EXEC => {
                                let grid_h = arg0;
                                let grid_w = if p.len() >= 12 {
                                    u32::from_le_bytes(p[8..12].try_into().unwrap())
                                } else {
                                    0
                                };
                                let n_merged = (grid_h.saturating_mul(grid_w)) / 4;
                                let out_bytes =
                                    (n_merged as usize).saturating_mul(eng.vis_out_hidden() * 2);
                                if let Some(obulk) = shm_bulk_slice_mut(shm, out_bytes) {
                                    match eng.exec_vis_encode(
                                        bar0,
                                        bar1.as_ref(),
                                        grid_h,
                                        grid_w,
                                        obulk,
                                    ) {
                                        Ok((nm, gpu_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&nm.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            push_reply(
                                                shm,
                                                Message::new(MsgType::ModelAck, msg.seq, &out),
                                            );
                                        }
                                        Err(err) => {
                                            kprintln!(
                                                "[q4]   VisExec {}x{} failed: {:?}",
                                                grid_h, grid_w, err
                                            );
                                            send_error(shm, msg.seq, 43);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 44);
                                }
                            }
                            inference::ipc::STEP_MODE_PREFILL
                            | inference::ipc::STEP_MODE_SAMPLE => {
                                let tok_count = arg0;
                                let want_sample = mode == inference::ipc::STEP_MODE_SAMPLE;
                                let byte_len =
                                    (tok_count as usize).saturating_mul(eng.pair_bytes());
                                if let Some(bulk) = shm_bulk_slice(shm, byte_len) {
                                    match eng.step_tokens(bar0, bar1.as_ref(), bulk, tok_count, want_sample) {
                                        Ok((tok_id, gpu_ns)) => {
                                            let mut out = [0u8; 12];
                                            out[0..4].copy_from_slice(&tok_id.to_le_bytes());
                                            out[4..12].copy_from_slice(&gpu_ns.to_le_bytes());
                                            let kind = if want_sample {
                                                MsgType::OutputToken
                                            } else {
                                                MsgType::ModelAck
                                            };
                                            push_reply(shm, Message::new(kind, msg.seq, &out));
                                        }
                                        Err(err) => {
                                            let (gg, gp, pb, qm) = eng.runtime().debug_gr_state(bar0);
                                            kprintln!(
                                                "[q4]   TokenStep failed: {:?} (GP_GET={} GP_PUT={} pb={}B qmds={})",
                                                err, gg, gp, pb, qm
                                            );
                                            let mut lsink = chaos::serial::LogWriter;
                                            session.log_rm.drain_to(&mut lsink);
                                            session.log_intr.drain_to(&mut lsink);
                                            send_error(shm, msg.seq, 10);
                                        }
                                    }
                                } else {
                                    send_error(shm, msg.seq, 11);
                                }
                            }
                            _ => {
                                kprintln!("[q4]   unknown TokenStep mode={}", mode);
                                send_error(shm, msg.seq, 45);
                            }
                        }
                    } else {
                        send_error(shm, msg.seq, 12);
                    }
                }
                MsgType::Shutdown => {
                    kprintln!("[ipc]  rx Shutdown seq={} -> halting guest", msg.seq);
                    if let Some((ref mut session, ref bar0, _)) = active_gsp {
                        if let Some(eng) = active_engine.take() {
                            kprintln!("[rt]   freeing BlackwellRuntime channels...");
                            eng.shutdown(bar0, session);
                        }
                        kprintln!("[gsp]  unloading GSP-RM driver cleanly...");
                        let _ = session.unload_driver(bar0, 5_000_000);
                    }
                    let reply = Message::new(MsgType::Pong, msg.seq, b"bye");
                    let _ = shm.g2h.try_push(reply);
                    shm.set_guest_state(GuestState::Offline);
                    chaos::halt();
                }
                other => {
                    kprintln!("[ipc]  rx unhandled msg {:?} seq={}", other, msg.seq);
                }
            }
        } else {
            let now_ns = chaos::time::now_ns();
            // Release the infinite boot-time CUDA P0 boost once the GPU has been idle for 15 s
            // so GSP-RM can step down clocks/P-state (P8) between requests.
            if p0_boosted
                && idle_spins >= 50_000
                && now_ns.saturating_sub(last_work_ns) >= IDLE_PSTATE_RELEASE_NS
                && let (Some(eng), Some((session, bar0, _))) =
                    (active_engine.as_ref(), active_gsp.as_mut())
            {
                let mut lsink = chaos::serial::LogWriter;
                let _ = eng.runtime().set_p0_boost(bar0, session, false, &mut lsink);
                p0_boosted = false;
                log_idle_telem_at_ns = now_ns.saturating_add(IDLE_TELEM_LOG_DELAY_NS);
            }
            // Avoid interrupting active draft<->verify cycles with synchronous GSP-RM telemetry RPCs:
            // poll every 2 s when idle (`idle_spins >= 50_000`), or fallback every 10 s under continuous load.
            let elapsed_ns = now_ns.saturating_sub(last_telem_ns);
            if (idle_spins >= 50_000 && elapsed_ns >= TELEM_INTERVAL_NS)
                || elapsed_ns >= 10_000_000_000
            {
                let log_settled = log_idle_telem_at_ns != 0 && now_ns >= log_idle_telem_at_ns;
                if log_settled {
                    log_idle_telem_at_ns = 0;
                }
                refresh_gpu_telemetry(shm, &mut active_gsp, active_engine.as_ref(), log_settled);
                last_telem_ns = chaos::time::now_ns();
            }
            if idle_spins < 2_000_000 {
                idle_spins += 1;
                core::hint::spin_loop();
            } else {
                // Sleep in Ring-0 HLT via LAPIC one-shot timer (10 ms) for sub-1% idle host CPU.
                let _ = chaos::idle_us(10_000);
            }
        }
    }
}
