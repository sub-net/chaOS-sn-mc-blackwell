//! Zero-pin `mmap` loader for Blackwell `.chaosbin` models and Ring-0 `ivshmem`
//! bulk streaming, prefix caching, and speculative decode IPC client.

mod decode;
mod loader;
mod mapped_model;
mod prefill;
mod prefix_cache;

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use chaos_ipc::{BULK_CHUNK_MAX, BULK_OFFSET, Message, MsgType, ShmLayout};
use inference::ipc::{
    EngineKind, MAX_BATCH_SLOTS, STEP_MODE_CACHE_INFO, STEP_MODE_SET_CLK_OFFSETS,
    STEP_MODE_SET_POWER_LIMIT, SamplingParams,
};

pub use mapped_model::{MappedModel, advance_ple};
use decode::HiDraftSlot;
use prefix_cache::{ParkedPrefixEntry, PrefixEntry};

/// Fixed-capacity stack encoder for little-endian Ring-0 IPC command payloads (`<= 48 B`,
/// matching `chaos_ipc::Message::payload`).
struct PayloadWriter {
    buf: [u8; 48],
    len: usize,
}

impl PayloadWriter {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0u8; 48],
            len: 0,
        }
    }

    #[inline]
    fn push_bytes(&mut self, src: &[u8]) {
        let end = self.len + src.len();
        self.buf[self.len..end].copy_from_slice(src);
        self.len = end;
    }

    #[inline]
    fn u32(&mut self, v: u32) -> &mut Self {
        self.push_bytes(&v.to_le_bytes());
        self
    }

    #[inline]
    fn i32(&mut self, v: i32) -> &mut Self {
        self.push_bytes(&v.to_le_bytes());
        self
    }

    #[inline]
    fn u64(&mut self, v: u64) -> &mut Self {
        self.push_bytes(&v.to_le_bytes());
        self
    }

    #[inline]
    fn f32(&mut self, v: f32) -> &mut Self {
        self.push_bytes(&v.to_le_bytes());
        self
    }

    #[inline]
    fn sampling_extra(&mut self, s: SamplingParams) -> &mut Self {
        let mut extra = [0u8; SamplingParams::EXTRA_BYTES];
        s.write_extra(&mut extra);
        self.push_bytes(&extra);
        self
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

/// Little-endian reader over Ring-0 IPC reply payloads and output bulk slices.
#[derive(Clone, Copy)]
struct ReplySlice<'a>(&'a [u8]);

impl<'a> ReplySlice<'a> {
    #[inline]
    fn len(self) -> usize {
        self.0.len()
    }

    #[inline]
    fn u32_at(self, off: usize) -> u32 {
        u32::from_le_bytes(self.0[off..off + 4].try_into().unwrap())
    }

    #[inline]
    fn u64_at(self, off: usize) -> u64 {
        u64::from_le_bytes(self.0[off..off + 8].try_into().unwrap())
    }

    #[inline]
    fn u32_or(self, off: usize, default: u32) -> u32 {
        if self.0.len() >= off + 4 {
            self.u32_at(off)
        } else {
            default
        }
    }

    #[inline]
    fn u64_or(self, off: usize, default: u64) -> u64 {
        if self.0.len() >= off + 8 {
            self.u64_at(off)
        } else {
            default
        }
    }
}

#[derive(Debug, Clone)]
pub struct VisionSpan {
    pub start_idx: usize,
    pub num_tokens: usize,
    pub embeds_bf16: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct VisionPayload {
    pub spans: Vec<VisionSpan>,
    pub pos_thw: Vec<[u32; 3]>,
    pub rope_delta: i32,
}

#[derive(Debug, Clone, Copy)]
pub struct PrefillResult {
    pub first_tok: u32,
    pub prefill_gpu_ns: u64,
    pub restore_ns: u64,
    pub cached_tokens: usize,
    pub prev2: u32,
    pub prev1: u32,
}


/// 16-node Qwen4 Bilinear Lattice Draft Tree (matching GPU `Q4TreeDesc` layout).
#[derive(Clone, Copy, Debug)]
pub struct Q4TreeDraft {
    pub tok: [u32; 16],
    pub parent: [u32; 16],
    pub depth: [u32; 16],
    pub anc_mask: [u32; 16],
    pub prob: [f32; 16],
}

impl Default for Q4TreeDraft {
    fn default() -> Self {
        Self {
            tok: [0; 16],
            parent: [u32::MAX; 16],
            depth: [0; 16],
            anc_mask: [0; 16],
            prob: [0.0; 16],
        }
    }
}

pub struct ShmClient {
    base_ptr: *mut u8,
    len: usize,
    seq: AtomicU64,
    prefix_slots: Vec<Option<PrefixEntry>>,
    prefix_clock: u64,
    host_prefix_cache: Vec<ParkedPrefixEntry>,
    host_prefix_bytes: usize,
    host_prefix_max_bytes: usize,
    park_buf_pool: Vec<Vec<u8>>,
    park_prefetch_rx: Option<std::sync::mpsc::Receiver<Vec<u8>>>,
    park_high_water_bytes: usize,
    park_idle_secs: u64,
    park_keep_vram: usize,
    host_parks_total: u64,
    host_reloads_total: u64,
    slot_pos: [usize; MAX_BATCH_SLOTS],
    hidraft_slots: [HiDraftSlot; MAX_BATCH_SLOTS],
    hidraft_enabled: bool,
    hidraft_installs_total: u64,
    hidraft_pages_installed_total: u64,
    max_seq_len: u32,
    prefix_max_seq: usize,
    active_slots_cap: usize,
    aux_slot_max_seq: usize,
    pf_cap: usize,
    guest_engine: Option<EngineKind>,
    guest_model_loaded: bool,
    nc_coprune_cfg: u32,
    nc_driftguard_cfg: inference::nemochonk::NcDriftGuardCfg,
}

// SAFETY: Synchronized externally (owned by the GPU scheduler thread in `serve`).
unsafe impl Send for ShmClient {}

impl ShmClient {
    pub fn new(base_ptr: *mut u8, len: usize) -> Result<Self, String> {
        if len < BULK_OFFSET + BULK_CHUNK_MAX {
            return Err(format!(
                "ivshmem size {} too small; need at least {} bytes",
                len,
                BULK_OFFSET + BULK_CHUNK_MAX
            ));
        }
        let host_cache_mib: usize = std::env::var("CHAOS_HOST_CACHE_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);
        let park_idle_secs: u64 = std::env::var("CHAOS_PREFIX_PARK_IDLE_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15);
        let park_keep_vram: usize = std::env::var("CHAOS_PREFIX_PARK_KEEP_VRAM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12);
        let hidraft_enabled = std::env::var("CHAOS_HIDRAFT")
            .map(|v| !matches!(v.as_str(), "0" | "false" | "FALSE" | "off" | "OFF"))
            .unwrap_or(true);
        Ok(Self {
            base_ptr,
            len,
            seq: AtomicU64::new(100),
            prefix_slots: Vec::new(),
            prefix_clock: 0,
            host_prefix_cache: Vec::new(),
            host_prefix_bytes: 0,
            host_prefix_max_bytes: host_cache_mib.saturating_mul(1024 * 1024),
            park_buf_pool: Vec::new(),
            park_prefetch_rx: None,
            park_high_water_bytes: 128 * 1024 * 1024,
            park_idle_secs,
            park_keep_vram,
            host_parks_total: 0,
            host_reloads_total: 0,
            slot_pos: [0; MAX_BATCH_SLOTS],
            hidraft_slots: std::array::from_fn(|_| HiDraftSlot::new()),
            hidraft_enabled,
            hidraft_installs_total: 0,
            hidraft_pages_installed_total: 0,
            max_seq_len: 131_072,
            prefix_max_seq: 32_768,
            active_slots_cap: 1,
            aux_slot_max_seq: 32_768,
            pf_cap: 0,
            guest_engine: None,
            guest_model_loaded: false,
            nc_coprune_cfg: 0,
            nc_driftguard_cfg: inference::nemochonk::NcDriftGuardCfg::OFF,
        })
    }

    pub fn hidraft_enabled(&self) -> bool {
        self.hidraft_enabled
    }

    pub fn host_cache_enabled(&self) -> bool {
        self.host_prefix_max_bytes > 0
    }

    /// Return `(entries, bytes, parks_total, reloads_total)` for Prometheus metrics.
    pub fn host_cache_stats(&self) -> (u64, u64, u64, u64) {
        (
            self.host_prefix_cache.len() as u64,
            self.host_prefix_bytes as u64,
            self.host_parks_total,
            self.host_reloads_total,
        )
    }

    pub fn max_seq_len(&self) -> u32 {
        self.max_seq_len
    }

    pub fn aux_slot_max_seq(&self) -> usize {
        self.aux_slot_max_seq
    }

    pub fn prefix_slot_count(&self) -> usize {
        self.prefix_slots.len()
    }

    pub fn active_slot_count(&self) -> usize {
        self.active_slots_cap
    }

    /// Probe VBIOS VF clock bounds (`0x2080_9029`) and optionally apply opt-in
    /// `CHAOS_GPCCLK_OFFSET_MHZ` / `CHAOS_MCLK_OFFSET_MHZ` (effective MHz, clamped to VBIOS).
    /// When neither env var is set, runs read-only (`probe_only = true`) with zero GPU mutation.
    pub fn apply_env_clock_offsets(&self) {
        let gpc_env = std::env::var("CHAOS_GPCCLK_OFFSET_MHZ").ok();
        let mem_env = std::env::var("CHAOS_MCLK_OFFSET_MHZ").ok();
        let probe_only = gpc_env.is_none() && mem_env.is_none();
        let gpc_mhz: i32 = gpc_env.and_then(|v| v.parse().ok()).unwrap_or(0);
        let mem_eff_mhz: i32 = mem_env.and_then(|v| v.parse().ok()).unwrap_or(0);
        let mut p = PayloadWriter::new();
        p.u32(gpc_mhz as u32)
            .u32(STEP_MODE_SET_CLK_OFFSETS)
            .i32(mem_eff_mhz)
            .u32(u32::from(probe_only));
        match self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10)) {
            Ok(resp) => {
                let rp = ReplySlice(resp.payload_slice());
                if rp.len() >= 32 {
                    let st = rp.u32_at(0);
                    let mask = rp.u32_at(4);
                    let gpc_khz = rp.u32_at(8) as i32;
                    let mclk_khz = rp.u32_at(12) as i32;
                    let gpc_min = rp.u32_at(16) as i32;
                    let gpc_max = rp.u32_at(20) as i32;
                    let mclk_min = rp.u32_at(24) as i32;
                    let mclk_max = rp.u32_at(28) as i32;
                    eprintln!(
                        "[clk]  probe={} req=(gpc={}MHz, mclk_eff={}MHz) applied=({}kHz, {}kHz) vbios_gpc=[{},{}]kHz vbios_mclk=[{},{}]kHz mask={:#x} status={:#x}",
                        probe_only, gpc_mhz, mem_eff_mhz, gpc_khz, mclk_khz, gpc_min, gpc_max, mclk_min, mclk_max, mask, st
                    );
                }
            }
            Err(e) => {
                eprintln!("[clk]  clock offset probe/set skipped: {e}");
            }
        }
    }

    /// Opt-in live TGP power limit override via `CHAOS_POWER_LIMIT_W` (e.g. `575`).
    /// When unset, leaves the Ring-0 default (`450 W`) untouched.
    pub fn apply_env_power_limit(&self) {
        let Ok(raw) = std::env::var("CHAOS_POWER_LIMIT_W") else {
            return;
        };
        let Ok(watts) = raw.trim().parse::<u32>() else {
            eprintln!("[pwr]  ignoring invalid CHAOS_POWER_LIMIT_W={raw:?}");
            return;
        };
        let target_mw = watts.clamp(150, 600).saturating_mul(1000);
        let mut p = PayloadWriter::new();
        p.u32(target_mw).u32(STEP_MODE_SET_POWER_LIMIT);
        match self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10)) {
            Ok(resp) => {
                let rp = ReplySlice(resp.payload_slice());
                let eff_mw = if rp.len() >= 4 { rp.u32_at(0) } else { 0 };
                eprintln!("[pwr]  req={}W -> effective={}W", watts, eff_mw / 1000);
            }
            Err(e) => {
                eprintln!("[pwr]  set power limit ({watts}W) failed: {e}");
            }
        }
    }

    pub fn query_cache_info(&mut self) -> Result<(usize, u32, u32), String> {
        let mut w = PayloadWriter::new();
        w.u32(0).u32(STEP_MODE_CACHE_INFO);
        let resp = self.rpc(MsgType::TokenStep, w.as_slice(), Duration::from_secs(10))?;
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated CacheInfo reply".into());
        }
        let slots = rp.u32_at(0) as usize;
        let max_seq = rp.u32_at(4);
        let kv_tok_bytes = rp.u32_at(8);
        let prefix_max_seq = rp.u32_or(12, max_seq) as usize;
        let active_slots = rp.u32_or(16, 1) as usize;
        let pf_cap = rp.u32_or(20, 0) as usize;
        let aux_max_seq = rp.u32_or(24, max_seq.min(32_768)) as usize;
        self.guest_engine = EngineKind::from_u32(rp.u32_or(28, 0));
        // Raw unclamped guest values: `cache_info()` returns `(0, 0, ..., 0)` before
        // `ModelFinalize` finishes, so only treat the model as resident when both are non-zero.
        self.guest_model_loaded = max_seq > 0 && active_slots > 0;
        self.prefix_slots = vec![None; slots];
        self.prefix_clock = 0;
        self.host_prefix_cache.clear();
        self.host_prefix_bytes = 0;
        self.max_seq_len = max_seq.max(256);
        self.prefix_max_seq = prefix_max_seq.max(256);
        self.active_slots_cap = active_slots.clamp(1, MAX_BATCH_SLOTS);
        self.aux_slot_max_seq = aux_max_seq.max(256);
        self.pf_cap = pf_cap;
        Ok((slots, self.max_seq_len, kv_tok_bytes))
    }

    #[inline]
    pub fn shm(&self) -> &ShmLayout {
        unsafe { chaos_ipc::map_layout(self.base_ptr, self.len).expect("valid ShmLayout") }
    }

    #[inline]
    pub fn bulk_mut_at(&mut self, off: usize, len: usize) -> &mut [u8] {
        assert!(BULK_OFFSET + off + len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.base_ptr.add(BULK_OFFSET + off), len) }
    }

    #[inline]
    pub fn bulk_mut(&mut self, len: usize) -> &mut [u8] {
        self.bulk_mut_at(0, len)
    }

    fn push_req(&self, kind: MsgType, payload: &[u8], timeout: Duration) -> Result<u64, String> {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let req = Message::new(kind, seq, payload);
        let shm = self.shm();
        let start = Instant::now();
        while shm.h2g.try_push(req).is_err() {
            if start.elapsed() > timeout {
                return Err(format!("timeout pushing {:?} seq={seq}", kind));
            }
            std::hint::spin_loop();
        }
        Ok(seq)
    }

    fn wait_reply(&self, kind: MsgType, seq: u64, timeout: Duration) -> Result<Message, String> {
        let shm = self.shm();
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            if let Some(reply) = shm.g2h.try_pop() {
                if reply.seq != seq {
                    continue;
                }
                if reply.kind() == MsgType::ErrorResponse {
                    let code = ReplySlice(reply.payload_slice()).u32_or(0, 0);
                    return Err(format!("guest returned ErrorResponse(code={code}) for {:?} seq={seq}", kind));
                }
                return Ok(reply);
            }
            if start.elapsed() > timeout {
                return Err(format!("timeout waiting for {:?} reply seq={seq}", kind));
            }
            spins = spins.wrapping_add(1);
            if spins < 2048 {
                std::hint::spin_loop();
            } else if start.elapsed() < Duration::from_millis(2) {
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
    }

    pub fn rpc(&self, kind: MsgType, payload: &[u8], timeout: Duration) -> Result<Message, String> {
        let seq = self.push_req(kind, payload, timeout)?;
        self.wait_reply(kind, seq, timeout)
    }


    pub fn reset_session(
        &mut self,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(), String> {
        let mut p = PayloadWriter::new();
        p.f32(sampling.temperature)
            .u64(seed)
            .u32(loop_depth)
            .sampling_extra(sampling);
        let _ = self.rpc(MsgType::SessionReset, p.as_slice(), Duration::from_secs(10))?;
        self.slot_pos[0] = 0;
        self.hidraft_slots[0].clear();
        Ok(())
    }


    #[inline]
    fn bulk_slice_at(&self, off: usize, len: usize) -> &[u8] {
        assert!(BULK_OFFSET + off + len <= self.len);
        unsafe { std::slice::from_raw_parts(self.base_ptr.add(BULK_OFFSET + off), len) }
    }

    #[inline]
    fn bulk_slice(&self, len: usize) -> &[u8] {
        self.bulk_slice_at(0, len)
    }

    #[inline]
    pub fn pf_cap(&self) -> usize {
        self.pf_cap
    }
}

#[cfg(test)]
mod ipc_framing_tests {
    use super::*;

    #[test]
    fn payload_writer_matches_ipc_48b_limit_and_reply_slice_respects_len() {
        // Largest real IPC command (`restore_prefix_to_slot`): 3*u32 + f32 + u64 + u32 + 20B = 48B.
        let mut pw = PayloadWriter::new();
        pw.u32(1)
            .u32(2)
            .u32(3)
            .f32(0.7)
            .u64(42)
            .u32(1)
            .sampling_extra(SamplingParams::default());
        assert_eq!(pw.as_slice().len(), 48);
        assert_eq!(pw.buf.len(), std::mem::size_of_val(&Message::new(MsgType::Ping, 0, &[]).payload));

        // ReplySlice uses actual payload_slice() length, not the fixed 48B Message::payload array.
        let msg = Message::new(MsgType::TokenStep, 1, &7u32.to_le_bytes());
        assert_eq!(msg.payload.len(), 48);
        let rs = ReplySlice(msg.payload_slice());
        assert_eq!(rs.len(), 4);
        assert_eq!(rs.u32_or(0, 99), 7);
        assert_eq!(rs.u32_or(4, 99), 99);
        assert_eq!(rs.u64_or(0, 1234), 1234);
    }
}
