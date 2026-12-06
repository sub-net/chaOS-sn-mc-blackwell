//! Zero-pin `mmap` loader for `qwen4-35b-a3b-nvfp4.chaosbin` and Ring-0 `ivshmem`
//! bulk streaming + per-token PLE/embedding synthesis.

use std::fs::File;
use std::mem::size_of;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use chaos_ipc::{BULK_CHUNK_MAX, BULK_OFFSET, Message, MsgType, ShmLayout};
use inference::format::{ModelHeader, build_ple_lut, ple_lookup_bf16_bytes};
use inference::kernels::{
    MAX_BATCH_SLOTS, PREFILL_MAX_BATCH, STEP_MODE_CACHE_INFO, STEP_MODE_CACHE_RESTORE,
    STEP_MODE_CACHE_SAVE, STEP_MODE_DF_DRAFT, STEP_MODE_DF_MASK_INIT, STEP_MODE_DF_VERIFY,
    STEP_MODE_MB_DF_DRAFT, STEP_MODE_MB_DF_VERIFY, STEP_MODE_MB_STEP, STEP_MODE_PF_EXEC,
    STEP_MODE_PF_STAGE, STEP_MODE_SET_MROPE, STEP_MODE_SLOT_CACHE_RESTORE, STEP_MODE_SLOT_PREFILL,
    STEP_MODE_SLOT_RESET, STEP_MODE_VIS_EXEC, STEP_MODE_VIS_STAGE, STEP_MODE_VIS_UPLOAD,
};
use crate::vision::{PreprocessedImage, pack_vision_weights_bf16};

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

#[derive(Debug, Clone)]
struct PrefixEntry {
    tokens: Vec<u32>,
    loop_depth: u32,
    prev2: u32,
    prev1: u32,
    last_used: u64,
    hits: u64,
    last_touch: Instant,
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

pub struct MappedModel {
    file: File,
    ptr: *const u8,
    len: usize,
    ple_lut: [u16; 256],
    embed_bytes: usize,
    pair_bytes: usize,
    vocab_size: usize,
    embed_off: usize,
}

// SAFETY: `MappedModel` is an immutable read-only `MAP_SHARED` file mapping.
unsafe impl Send for MappedModel {}
unsafe impl Sync for MappedModel {}

impl MappedModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = f
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!(
                "mmap {} failed: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        let mut m = Self {
            file: f,
            ptr: ptr as *const u8,
            len,
            ple_lut: [0u16; 256],
            embed_bytes: 0,
            pair_bytes: 0,
            vocab_size: 0,
            embed_off: 0,
        };
        let (ple_scale, emb_off, emb_len, ple_off, ple_len, eb, pb, vs) = match m.header() {
            Some(h) => (
                h.ple_weight_scale,
                h.embed_tokens_file_off as usize,
                (h.vocab_size as usize).saturating_mul(h.embed_bytes()),
                h.ple_table_file_off as usize,
                (h.ple_table_rows as usize).saturating_mul(h.ple_head_dim()),
                h.embed_bytes(),
                h.pair_bytes(),
                h.vocab_size as usize,
            ),
            None => {
                return Err(format!(
                    "{} does not contain a valid CHQ4NVF4 ModelHeader",
                    path.display()
                ));
            }
        };
        if emb_off.saturating_add(emb_len) > len || ple_off.saturating_add(ple_len) > len {
            return Err(format!(
                "{} is truncated: file len={} < embed/ple table end",
                path.display(),
                len
            ));
        }
        m.ple_lut = build_ple_lut(ple_scale);
        m.embed_bytes = eb;
        m.pair_bytes = pb;
        m.vocab_size = vs;
        m.embed_off = emb_off;
        // Pre-warm embed_tokens asynchronously; PLE readahead runs after Region A page cache is dropped.
        if emb_len > 0 {
            unsafe {
                libc::madvise(
                    m.ptr.add(emb_off) as *mut libc::c_void,
                    emb_len,
                    libc::MADV_WILLNEED,
                );
            }
        }
        // Disable 128 KiB sequential readahead on the 19 GiB random-access PLE n-gram table (32x less NVMe I/O on cold miss).
        if ple_len > 0 {
            unsafe {
                let ple_ptr = m.ptr.add(ple_off) as *mut libc::c_void;
                libc::madvise(ple_ptr, ple_len, libc::MADV_RANDOM);
                libc::madvise(ple_ptr, ple_len, libc::MADV_HUGEPAGE);
            }
        }
        Ok(m)
    }

    #[inline]
    pub fn read_region_a_chunk(&self, file_off: u64, dst: &mut [u8]) -> Result<(), String> {
        self.file
            .read_exact_at(dst, file_off)
            .map_err(|e| format!("pread Region A @ {file_off}: {e}"))
    }

    #[inline]
    pub fn advise_region_a_sequential(&self, file_off: u64, len: u64) {
        unsafe {
            libc::posix_fadvise(
                self.file.as_raw_fd(),
                file_off as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_SEQUENTIAL,
            );
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn header(&self) -> Option<&ModelHeader> {
        ModelHeader::from_bytes(self.as_bytes())
    }

    /// Evict Region A (GDDR7 backbone) from the Linux page cache via `posix_fadvise`
    /// (not `madvise(MADV_DONTNEED)`, which only zaps PTEs on `MAP_SHARED`), then warm
    /// `embed_tokens` + `ple_table` if sufficient host RAM is available.
    pub fn release_backbone_page_cache(&self) {
        if let Some(hdr) = self.header() {
            let off = hdr.vram_file_off;
            let len = hdr.vram_total_bytes;
            if (off as usize).saturating_add(len as usize) <= self.len {
                unsafe {
                    libc::posix_fadvise(
                        self.file.as_raw_fd(),
                        off as libc::off_t,
                        len as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
            }
            let emb_off = hdr.embed_tokens_file_off as usize;
            let emb_len = (hdr.vocab_size as usize).saturating_mul(hdr.embed_bytes());
            if emb_len > 0 && emb_off.saturating_add(emb_len) <= self.len {
                unsafe {
                    libc::madvise(
                        self.ptr.add(emb_off) as *mut libc::c_void,
                        emb_len,
                        libc::MADV_WILLNEED,
                    );
                }
            }
            let ple_off = hdr.ple_table_file_off as usize;
            let ple_len = (hdr.ple_table_rows as usize).saturating_mul(hdr.ple_head_dim());
            if ple_len > 0
                && ple_off.saturating_add(ple_len) <= self.len
                && let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo")
                && let Some(avail_kb) = meminfo
                    .lines()
                    .find(|l| l.starts_with("MemAvailable:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|s| s.parse::<usize>().ok())
            {
                let avail_bytes = avail_kb.saturating_mul(1024);
                if avail_bytes > ple_len.saturating_add(4 * 1024 * 1024 * 1024) {
                    unsafe {
                        libc::madvise(
                            self.ptr.add(ple_off) as *mut libc::c_void,
                            ple_len,
                            libc::MADV_WILLNEED,
                        );
                    }
                }
            }
        }
    }

    #[inline]
    pub fn has_dflash2(&self) -> bool {
        self.header().is_some_and(|h| h.dflash2.present != 0)
    }

    #[inline]
    pub fn has_loop_adapter(&self) -> bool {
        self.header().is_some_and(|h| h.loop_adapter.present != 0)
    }

    /// Copy one raw BF16 embedding row (`hidden_size * 2` bytes) for `tok_id`.
    #[inline]
    pub fn fill_embed_only(&self, tok_id: u32, out_embed: &mut [u8]) {
        let bytes = self.as_bytes();
        let tok = (tok_id as usize).min(self.vocab_size - 1);
        let emb_off = self.embed_off + tok * self.embed_bytes;
        out_embed[0..self.embed_bytes].copy_from_slice(&bytes[emb_off..emb_off + self.embed_bytes]);
    }

    /// Build the `(embed_bf16[H*2 B], ple_bf16[H*2 B])` pair for one token.
    #[inline]
    pub fn fill_token_pair(&self, prev2: u32, prev1: u32, cur_tok: u32, out_pair: &mut [u8]) {
        let bytes = self.as_bytes();
        let hdr = self.header().expect("validated header");
        let eb = self.embed_bytes;
        let pb = self.pair_bytes;
        let tok = (cur_tok as usize).min(self.vocab_size - 1);
        let emb_off = self.embed_off + tok * eb;
        out_pair[0..eb].copy_from_slice(&bytes[emb_off..emb_off + eb]);

        ple_lookup_bf16_bytes(
            hdr,
            bytes,
            &self.ple_lut,
            prev2,
            prev1,
            cur_tok,
            &mut out_pair[eb..pb],
        );
    }

    /// Fill multiple `(embed_bf16, ple_bf16)` pairs. Runs inline for small batches (`<= 16`, e.g.
    /// every speculative decode/verify round) to avoid OS thread-spawn overhead, and fans out
    /// across up to 8 scoped workers for large prefill chunks.
    pub fn fill_token_pairs_par(&self, triples: &[(u32, u32, u32)], out_bulk: &mut [u8]) {
        let pb = self.pair_bytes;
        let n = triples.len();
        if n <= 16 {
            for (k, &(p2, p1, cur)) in triples.iter().enumerate() {
                self.fill_token_pair(p2, p1, cur, &mut out_bulk[k * pb..(k + 1) * pb]);
            }
            return;
        }
        let n_threads = (n / 32).clamp(2, 8);
        let per = n.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rest = out_bulk;
            for t_slice in triples.chunks(per) {
                let (mine, tail) = rest.split_at_mut(t_slice.len() * pb);
                rest = tail;
                s.spawn(move || {
                    for (k, &(p2, p1, cur)) in t_slice.iter().enumerate() {
                        self.fill_token_pair(p2, p1, cur, &mut mine[k * pb..(k + 1) * pb]);
                    }
                });
            }
        });
    }

    /// Fill `(embed_bf16, ple_bf16)` pairs starting at prompt index `base_idx`, overriding
    /// the embedding half (`0..eb`) with pre-encoded BF16 vision embeddings for any token
    /// falling inside `spans`.
    pub fn fill_token_pairs_par_with_vision(
        &self,
        triples: &[(u32, u32, u32)],
        base_idx: usize,
        spans: &[VisionSpan],
        out_bulk: &mut [u8],
    ) {
        self.fill_token_pairs_par(triples, out_bulk);
        if spans.is_empty() {
            return;
        }
        let hdr = self.header().expect("validated header");
        let eb = hdr.embed_bytes();
        let pb = hdr.pair_bytes();
        for (k, _) in triples.iter().enumerate() {
            let tok_idx = base_idx + k;
            for sp in spans {
                if tok_idx >= sp.start_idx && tok_idx < sp.start_idx + sp.num_tokens {
                    let rel = tok_idx - sp.start_idx;
                    let src_off = rel * eb;
                    let dst_off = k * pb;
                    out_bulk[dst_off..dst_off + eb]
                        .copy_from_slice(&sp.embeds_bf16[src_off..src_off + eb]);
                    break;
                }
            }
        }
    }
}

impl Drop for MappedModel {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

/// Low-level `ivshmem` bulk-capable IPC client talking to the Ring-0 `chaOS` unikernel.
pub struct ShmClient {
    base_ptr: *mut u8,
    len: usize,
    seq: AtomicU64,
    prefix_slots: Vec<Option<PrefixEntry>>,
    prefix_clock: u64,
    max_seq_len: u32,
    prefix_max_seq: usize,
    active_slots_cap: usize,
    aux_slot_max_seq: usize,
    pf_cap: usize,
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
        Ok(Self {
            base_ptr,
            len,
            seq: AtomicU64::new(100),
            prefix_slots: Vec::new(),
            prefix_clock: 0,
            max_seq_len: 131_072,
            prefix_max_seq: 32_768,
            active_slots_cap: 1,
            aux_slot_max_seq: 32_768,
            pf_cap: 0,
        })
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

    pub fn query_cache_info(&mut self) -> Result<(usize, u32, u32), String> {
        let mut p = [0u8; 8];
        p[4..8].copy_from_slice(&STEP_MODE_CACHE_INFO.to_le_bytes());
        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(10))?;
        let rp = resp.payload_slice();
        if rp.len() < 12 {
            return Err("truncated CacheInfo reply".into());
        }
        let slots = u32::from_le_bytes(rp[0..4].try_into().unwrap()) as usize;
        let max_seq = u32::from_le_bytes(rp[4..8].try_into().unwrap());
        let kv_tok_bytes = u32::from_le_bytes(rp[8..12].try_into().unwrap());
        let prefix_max_seq = if rp.len() >= 16 {
            u32::from_le_bytes(rp[12..16].try_into().unwrap()) as usize
        } else {
            max_seq as usize
        };
        let active_slots = if rp.len() >= 20 {
            u32::from_le_bytes(rp[16..20].try_into().unwrap()) as usize
        } else {
            1
        };
        let pf_cap = if rp.len() >= 24 {
            u32::from_le_bytes(rp[20..24].try_into().unwrap()) as usize
        } else {
            0
        };
        let aux_max_seq = if rp.len() >= 28 {
            u32::from_le_bytes(rp[24..28].try_into().unwrap()) as usize
        } else {
            (max_seq as usize).min(32_768)
        };
        self.prefix_slots = vec![None; slots];
        self.prefix_clock = 0;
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
    pub fn bulk_mut(&mut self, len: usize) -> &mut [u8] {
        assert!(BULK_OFFSET + len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.base_ptr.add(BULK_OFFSET), len) }
    }

    pub fn rpc(&self, kind: MsgType, payload: &[u8], timeout: Duration) -> Result<Message, String> {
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
        let mut spins = 0u32;
        loop {
            if let Some(reply) = shm.g2h.try_pop() {
                if reply.seq != seq {
                    continue;
                }
                if reply.kind() == MsgType::ErrorResponse {
                    let code = if reply.payload_slice().len() >= 4 {
                        u32::from_le_bytes(reply.payload_slice()[0..4].try_into().unwrap())
                    } else {
                        0
                    };
                    return Err(format!("guest returned ErrorResponse(code={code}) for {:?} seq={seq}", kind));
                }
                return Ok(reply);
            }
            if start.elapsed() > timeout {
                return Err(format!("timeout waiting for {:?} reply seq={seq}", kind));
            }
            spins = spins.wrapping_add(1);
            if spins < 4096 {
                std::hint::spin_loop();
            } else if (spins & 0x3F) == 0 && start.elapsed() > Duration::from_millis(5) {
                std::thread::sleep(Duration::from_micros(50));
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Stream the GDDR7 weight backbone (and optional Ring-0 ViT weights) into the GPU
    /// and finalize all pre-recorded compute graphs.
    pub fn load_model(
        &mut self,
        model: &MappedModel,
        max_seq_len: u32,
        loop_depth: u32,
        weights_already_loaded: bool,
        vision_safetensors: Option<&Path>,
    ) -> Result<u32, String> {
        let t0 = Instant::now();
        let bytes = model.as_bytes();
        let hdr = model.header().ok_or("invalid ModelHeader")?;
        let hdr_len = size_of::<ModelHeader>();
        let want_vision: u32 = if vision_safetensors.is_some() { 1 } else { 0 };

        // 1. ModelInit
        self.bulk_mut(hdr_len).copy_from_slice(&bytes[0..hdr_len]);
        let mut init_p = [0u8; 16];
        init_p[0..4].copy_from_slice(&(hdr_len as u32).to_le_bytes());
        init_p[4..8].copy_from_slice(&max_seq_len.to_le_bytes());
        init_p[8..12].copy_from_slice(&loop_depth.to_le_bytes());
        init_p[12..16].copy_from_slice(&want_vision.to_le_bytes());
        let _ = self.rpc(MsgType::ModelInit, &init_p, Duration::from_secs(30))?;

        // 2. Stream Region A in 8 MiB chunks via Copy Engine DMA (unless reusing VRAM weights)
        if !weights_already_loaded {
            let vram_off_file = hdr.vram_file_off;
            let total = hdr.vram_total_bytes as usize;
            model.advise_region_a_sequential(vram_off_file, total as u64);
            let mut off = 0usize;
            let mut last_log = Instant::now();
            while off < total {
                let chunk = (total - off).min(BULK_CHUNK_MAX);
                model.read_region_a_chunk(vram_off_file + (off as u64), self.bulk_mut(chunk))?;
                let mut p = [0u8; 12];
                p[0..8].copy_from_slice(&(off as u64).to_le_bytes());
                p[8..12].copy_from_slice(&(chunk as u32).to_le_bytes());
                let _ = self.rpc(MsgType::ModelChunk, &p, Duration::from_secs(30))?;
                off += chunk;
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

            // Release Linux page cache for Region A immediately so host RAM stays minimal!
            model.release_backbone_page_cache();

            // 2b. Optional Ring-0 Qwen4-VL ViT BF16 weights (`~852-857 MiB`), streamed and freed immediately.
            if let Some(vpath) = vision_safetensors {
                let vblob = pack_vision_weights_bf16(vpath, hdr.hidden_size as usize)?;
                let tv = Instant::now();
                let vtotal = vblob.len();
                let mut voff = 0usize;
                while voff < vtotal {
                    let chunk = (vtotal - voff).min(BULK_CHUNK_MAX);
                    self.bulk_mut(chunk).copy_from_slice(&vblob[voff..voff + chunk]);
                    let mut vp = [0u8; 16];
                    vp[0..4].copy_from_slice(&(chunk as u32).to_le_bytes());
                    vp[4..8].copy_from_slice(&STEP_MODE_VIS_UPLOAD.to_le_bytes());
                    vp[8..16].copy_from_slice(&(voff as u64).to_le_bytes());
                    let _ = self.rpc(MsgType::TokenStep, &vp, Duration::from_secs(30))?;
                    voff += chunk;
                }
                let vdt = tv.elapsed().as_secs_f64().max(1e-6);
                eprintln!(
                    "[load] {:.2} MiB Ring-0 ViT weights streamed to GB202 GDDR7 ({:.2} GiB/s)",
                    (vtotal as f64) / (1024.0 * 1024.0),
                    (vtotal as f64) / (1024.0 * 1024.0 * 1024.0) / vdt,
                );
            }
        }

        // 3. Finalize pre-recorded 40-layer QMD compute graph
        let fin = self.rpc(MsgType::ModelFinalize, &[], Duration::from_secs(30))?;
        let n_qmds = if fin.payload_slice().len() >= 4 {
            u32::from_le_bytes(fin.payload_slice()[0..4].try_into().unwrap())
        } else {
            0
        };
        if hdr.dflash2.present != 0 {
            let mask_id = hdr.dflash2.mask_token_id;
            let eb = hdr.embed_bytes();
            {
                let bulk = self.bulk_mut(eb);
                model.fill_embed_only(mask_id, bulk);
            }
            let mut mp = [0u8; 8];
            mp[0..4].copy_from_slice(&mask_id.to_le_bytes());
            mp[4..8].copy_from_slice(&STEP_MODE_DF_MASK_INIT.to_le_bytes());
            let _ = self.rpc(MsgType::TokenStep, &mp, Duration::from_secs(10))?;
        }
        let effective_loop = if hdr.loop_adapter.present != 0 {
            if loop_depth == 0 {
                hdr.loop_adapter.num_passes
            } else {
                loop_depth.clamp(1, hdr.loop_adapter.num_passes)
            }
        } else {
            1
        };
        let (cache_slots, eff_max_seq, kv_tok_bytes) =
            self.query_cache_info().unwrap_or((0, max_seq_len, 512));
        eprintln!(
            "[load] READY in {:.2}s ({} pre-recorded sm_120a QMDs, dflash2={}, loop_T={}, prefix_slots={}, max_seq={}, kv_row={}B, pf_cap={})",
            t0.elapsed().as_secs_f64(),
            n_qmds,
            hdr.dflash2.present != 0,
            effective_loop,
            cache_slots,
            eff_max_seq,
            kv_tok_bytes,
            self.pf_cap,
        );
        Ok(n_qmds)
    }

    pub fn reset_session(&self, temperature: f32, seed: u64, loop_depth: u32) -> Result<(), String> {
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&temperature.to_le_bytes());
        p[4..12].copy_from_slice(&seed.to_le_bytes());
        p[12..16].copy_from_slice(&loop_depth.to_le_bytes());
        let _ = self.rpc(MsgType::SessionReset, &p, Duration::from_secs(10))?;
        Ok(())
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
            let mut sp = [0u8; 12];
            sp[0..4].copy_from_slice(&(chunk as u32).to_le_bytes());
            sp[4..8].copy_from_slice(&STEP_MODE_VIS_STAGE.to_le_bytes());
            sp[8..12].copy_from_slice(&(off as u32).to_le_bytes());
            let _ = self.rpc(MsgType::TokenStep, &sp, Duration::from_secs(30))?;
            off += chunk;
        }
        let mut ep = [0u8; 12];
        ep[0..4].copy_from_slice(&img.grid_h.to_le_bytes());
        ep[4..8].copy_from_slice(&STEP_MODE_VIS_EXEC.to_le_bytes());
        ep[8..12].copy_from_slice(&img.grid_w.to_le_bytes());
        let resp = self.rpc(MsgType::TokenStep, &ep, Duration::from_secs(30))?;
        let rp = resp.payload_slice();
        if rp.len() < 12 {
            return Err("truncated VisExec reply".into());
        }
        let n_merged = u32::from_le_bytes(rp[0..4].try_into().unwrap()) as usize;
        let gpu_ns = u64::from_le_bytes(rp[4..12].try_into().unwrap());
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
        let mut p = [0u8; 16];
        p[0..4].copy_from_slice(&(count as u32).to_le_bytes());
        p[4..8].copy_from_slice(&STEP_MODE_SET_MROPE.to_le_bytes());
        p[8..12].copy_from_slice(&rope_delta.to_le_bytes());
        p[12..16].copy_from_slice(&slot_id.to_le_bytes());
        let _ = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(10))?;
        Ok(())
    }

    /// Prefill a multimodal prompt on slot 0 with vision embedding injection and exact 3D mRoPE.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_multimodal(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        vision: &VisionPayload,
        eos_id: u32,
        temperature: f32,
        seed: u64,
        loop_depth: u32,
        cancel: &AtomicBool,
    ) -> Result<PrefillResult, String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        if vision.pos_thw.len() != tokens.len() {
            return Err(format!(
                "mRoPE pos_thw length {} != prompt length {}",
                vision.pos_thw.len(),
                tokens.len()
            ));
        }
        // Pure-text tokens strictly before the first image span have 1D RoPE (`t=h=w=pos`) and
        // can reuse GDDR7 prefix-cache checkpoints (system prompt + tools + prior text turns).
        let first_img_start = vision
            .spans
            .iter()
            .map(|s| s.start_idx)
            .min()
            .unwrap_or(tokens.len());
        let (mut i, mut prev2, mut prev1, restore_ns, cached_tokens) = if first_img_start >= 64
            && let Some((slot_idx, hit_len, p2, p1)) =
                self.find_prefix_match(&tokens[..first_img_start], loop_depth, first_img_start)
        {
            let mut rp_req = [0u8; 24];
            rp_req[0..4].copy_from_slice(&(slot_idx as u32).to_le_bytes());
            rp_req[4..8].copy_from_slice(&STEP_MODE_CACHE_RESTORE.to_le_bytes());
            rp_req[8..12].copy_from_slice(&temperature.to_le_bytes());
            rp_req[12..20].copy_from_slice(&seed.to_le_bytes());
            rp_req[20..24].copy_from_slice(&loop_depth.to_le_bytes());
            let resp = self.rpc(MsgType::TokenStep, &rp_req, Duration::from_secs(30))?;
            let rp = resp.payload_slice();
            let restored_pos = if rp.len() >= 4 {
                u32::from_le_bytes(rp[0..4].try_into().unwrap()) as usize
            } else {
                0
            };
            let dma_ns = if rp.len() >= 12 {
                u64::from_le_bytes(rp[4..12].try_into().unwrap())
            } else {
                0
            };
            if restored_pos == hit_len {
                self.prefix_clock = self.prefix_clock.wrapping_add(1);
                if let Some(ent) = self.prefix_slots[slot_idx as usize].as_mut() {
                    ent.last_used = self.prefix_clock;
                    ent.hits = ent.hits.saturating_add(1);
                    ent.last_touch = Instant::now();
                }
                (hit_len, p2, p1, dma_ns, hit_len)
            } else {
                self.reset_session(temperature, seed, loop_depth)?;
                (0, eos_id, eos_id, 0, 0)
            }
        } else {
            self.reset_session(temperature, seed, loop_depth)?;
            (0, eos_id, eos_id, 0, 0)
        };

        let pair_bytes = model.header().expect("validated header").pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes;
        let use_t1 = loop_depth == 1 || !model.has_loop_adapter();
        let prefill_end = tokens.len().saturating_sub(1);
        let mut total_gpu_ns = 0u64;

        // Large-batch TC prefill for T=1 chunks (`<= min(pf_cap, 4096)`) with full 3D mRoPE.
        let pf_cap = self.pf_cap.min(4096);
        while pf_cap >= 48 && use_t1 && (prefill_end - i) >= 48 {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let chunk = (prefill_end - i).min(pf_cap);
            let mut staged = 0usize;
            while staged < chunk {
                let sub = (chunk - staged).min(batch_max);
                let mut triples = Vec::with_capacity(sub);
                for k in 0..sub {
                    let cur = tokens[i + staged + k];
                    triples.push((prev2, prev1, cur));
                    if cur == eos_id {
                        prev2 = eos_id;
                        prev1 = eos_id;
                    } else {
                        prev2 = prev1;
                        prev1 = cur;
                    }
                }
                {
                    let bulk = self.bulk_mut(sub * pair_bytes);
                    model.fill_token_pairs_par_with_vision(
                        &triples,
                        i + staged,
                        &vision.spans,
                        bulk,
                    );
                }
                let mut sp = [0u8; 12];
                sp[0..4].copy_from_slice(&(sub as u32).to_le_bytes());
                sp[4..8].copy_from_slice(&STEP_MODE_PF_STAGE.to_le_bytes());
                sp[8..12].copy_from_slice(&(staged as u32).to_le_bytes());
                let _ = self.rpc(MsgType::TokenStep, &sp, Duration::from_secs(30))?;
                staged += sub;
            }
            self.set_mrope(0, vision.rope_delta, &vision.pos_thw[i..i + chunk])?;
            let skip_df = if (tokens.len() - (i + chunk)) > 2048 { 1u32 } else { 0u32 };
            let mut ep = [0u8; 12];
            ep[0..4].copy_from_slice(&(chunk as u32).to_le_bytes());
            ep[4..8].copy_from_slice(&STEP_MODE_PF_EXEC.to_le_bytes());
            ep[8..12].copy_from_slice(&skip_df.to_le_bytes());
            let resp = self.rpc(MsgType::TokenStep, &ep, Duration::from_secs(120))?;
            let rp = resp.payload_slice();
            if rp.len() >= 8 {
                total_gpu_ns = total_gpu_ns
                    .saturating_add(u64::from_le_bytes(rp[0..8].try_into().unwrap()));
            }
            i += chunk;
        }

        // Remaining prefill tokens in `<= PREFILL_MAX_BATCH` (32) chunks with exact 3D mRoPE.
        while i < prefill_end {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let n = (prefill_end - i).min(PREFILL_MAX_BATCH);
            let mut triples = Vec::with_capacity(n);
            for k in 0..n {
                let cur = tokens[i + k];
                triples.push((prev2, prev1, cur));
                if cur == eos_id {
                    prev2 = eos_id;
                    prev1 = eos_id;
                } else {
                    prev2 = prev1;
                    prev1 = cur;
                }
            }
            self.set_mrope(0, vision.rope_delta, &vision.pos_thw[i..i + n])?;
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par_with_vision(&triples, i, &vision.spans, bulk);
            }
            let mut p = [0u8; 8];
            p[0..4].copy_from_slice(&(n as u32).to_le_bytes());
            p[4..8].copy_from_slice(&0u32.to_le_bytes());
            let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(120))?;
            let rp = resp.payload_slice();
            if rp.len() >= 12 {
                total_gpu_ns = total_gpu_ns
                    .saturating_add(u64::from_le_bytes(rp[4..12].try_into().unwrap()));
            }
            i += n;
        }

        if cancel.load(Ordering::Relaxed) {
            return Err("client disconnected".into());
        }
        // Final prompt token (`<think>` / `</think>`): text token with `t == h == w == pos + rope_delta`.
        let last_idx = tokens.len() - 1;
        let last_tok = tokens[last_idx];
        let last_triple = [(prev2, prev1, last_tok)];
        if last_tok == eos_id {
            prev2 = eos_id;
            prev1 = eos_id;
        } else {
            prev2 = prev1;
            prev1 = last_tok;
        }
        self.set_mrope(0, vision.rope_delta, &[])?;
        {
            let bulk = self.bulk_mut(pair_bytes);
            model.fill_token_pairs_par_with_vision(&last_triple, last_idx, &vision.spans, bulk);
        }
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&1u32.to_le_bytes());
        p[4..8].copy_from_slice(&1u32.to_le_bytes());
        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(120))?;
        let rp = resp.payload_slice();
        let mut first_tok = 0u32;
        if rp.len() >= 12 {
            first_tok = u32::from_le_bytes(rp[0..4].try_into().unwrap());
            total_gpu_ns = total_gpu_ns
                .saturating_add(u64::from_le_bytes(rp[4..12].try_into().unwrap()));
        }

        Ok(PrefillResult {
            first_tok,
            prefill_gpu_ns: total_gpu_ns,
            restore_ns,
            cached_tokens,
            prev2,
            prev1,
        })
    }

    /// Save the guest's active slot 0 session state into an LRU GDDR7 prefix-cache slot.
    pub fn save_prefix_checkpoint(
        &mut self,
        tokens: &[u32],
        loop_depth: u32,
        prev2: u32,
        prev1: u32,
    ) -> Result<u64, String> {
        self.save_prefix_checkpoint_from_slot(0, tokens, loop_depth, prev2, prev1)
    }

    /// Save any active slot `active_slot_id` session state into an LRU GDDR7 prefix-cache slot.
    pub fn save_prefix_checkpoint_from_slot(
        &mut self,
        active_slot_id: u32,
        tokens: &[u32],
        loop_depth: u32,
        prev2: u32,
        prev1: u32,
    ) -> Result<u64, String> {
        if self.prefix_slots.is_empty()
            || tokens.len() < 32
            || tokens.len() > self.prefix_max_seq
        {
            return Ok(0);
        }
        // If an identical `(tokens, loop_depth)` is already cached, just refresh recency.
        for slot in &mut self.prefix_slots {
            if let Some(ent) = slot.as_mut()
                && ent.loop_depth == loop_depth
                && ent.tokens.as_slice() == tokens
            {
                self.prefix_clock = self.prefix_clock.wrapping_add(1);
                ent.last_used = self.prefix_clock;
                ent.last_touch = Instant::now();
                return Ok(0);
            }
        }
        // Pick first empty slot, or evict by lowest reuse value (Basalt b2cc878d):
        // score = (1 + hits) * tokens_saved / idle_secs, protecting long & hot agent prefixes.
        let now = Instant::now();
        let mut target_idx = 0usize;
        let mut best_score = f64::INFINITY;
        let mut best_lru = u64::MAX;
        for (idx, slot) in self.prefix_slots.iter().enumerate() {
            match slot {
                None => {
                    target_idx = idx;
                    break;
                }
                Some(ent) => {
                    let idle_secs = now.saturating_duration_since(ent.last_touch).as_secs_f64().max(1.0);
                    let score = ((1u64.saturating_add(ent.hits)) as f64) * (ent.tokens.len() as f64) / idle_secs;
                    if score < best_score || (score == best_score && ent.last_used < best_lru) {
                        best_score = score;
                        best_lru = ent.last_used;
                        target_idx = idx;
                    }
                }
            }
        }
        // Invalidate host metadata BEFORE overwriting VRAM slot `target_idx` so a length
        // mismatch or RPC error can never leave stale metadata pointing at overwritten KV.
        self.prefix_slots[target_idx] = None;
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&(target_idx as u32).to_le_bytes());
        p[4..8].copy_from_slice(&STEP_MODE_CACHE_SAVE.to_le_bytes());
        p[8..12].copy_from_slice(&active_slot_id.to_le_bytes());
        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(30))?;
        let rp = resp.payload_slice();
        let saved_pos = if rp.len() >= 4 {
            u32::from_le_bytes(rp[0..4].try_into().unwrap()) as usize
        } else {
            0
        };
        let dma_ns = if rp.len() >= 12 {
            u64::from_le_bytes(rp[4..12].try_into().unwrap())
        } else {
            0
        };
        if saved_pos == tokens.len() {
            self.prefix_clock = self.prefix_clock.wrapping_add(1);
            self.prefix_slots[target_idx] = Some(PrefixEntry {
                tokens: tokens.to_vec(),
                loop_depth,
                prev2,
                prev1,
                last_used: self.prefix_clock,
                hits: 0,
                last_touch: Instant::now(),
            });
        }
        Ok(dma_ns)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_prefill_range(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
        mut prev2: u32,
        mut prev1: u32,
        want_sample_last: bool,
        use_t1: bool,
        tail_after_range: usize,
        cancel: &AtomicBool,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.header().expect("validated header").pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes; // full 8 MiB bulk buffer
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;
        let mut i = 0usize;

        // Stage C: High-throughput Tensor Core chunked prefill (B <= pf_cap) for non-sampled T=1 prefix chunks >= 48 tok.
        let prefill_end = if want_sample_last {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        while self.pf_cap >= 48 && use_t1 && (prefill_end - i) >= 48 {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let chunk = (prefill_end - i).min(self.pf_cap);
            let t_st = Instant::now();
            let mut staged = 0usize;
            while staged < chunk {
                let sub = (chunk - staged).min(batch_max);
                let mut triples = Vec::with_capacity(sub);
                for k in 0..sub {
                    let cur = tokens[i + staged + k];
                    triples.push((prev2, prev1, cur));
                    if cur == eos_id {
                        prev2 = eos_id;
                        prev1 = eos_id;
                    } else {
                        prev2 = prev1;
                        prev1 = cur;
                    }
                }
                {
                    let bulk = self.bulk_mut(sub * pair_bytes);
                    model.fill_token_pairs_par(&triples, bulk);
                }
                let mut sp = [0u8; 12];
                sp[0..4].copy_from_slice(&(sub as u32).to_le_bytes());
                sp[4..8].copy_from_slice(&STEP_MODE_PF_STAGE.to_le_bytes());
                sp[8..12].copy_from_slice(&(staged as u32).to_le_bytes());
                let _ = self.rpc(MsgType::TokenStep, &sp, Duration::from_secs(30))?;
                staged += sub;
            }
            let stage_ms = t_st.elapsed().as_secs_f64() * 1000.0;
            let t_ex = Instant::now();
            // Skip DFlash2 ring commit on intermediate chunks > 2048 tokens before prompt end (only needed
            // within DF2_WINDOW of a saved checkpoint or generation start).
            let rem_in_range = tokens.len() - (i + chunk);
            let skip_df = if tail_after_range == 0 && rem_in_range > 2048 {
                1u32
            } else if tail_after_range > 0 && rem_in_range > 2048 {
                1u32
            } else {
                0u32
            };
            let mut ep = [0u8; 12];
            ep[0..4].copy_from_slice(&(chunk as u32).to_le_bytes());
            ep[4..8].copy_from_slice(&STEP_MODE_PF_EXEC.to_le_bytes());
            ep[8..12].copy_from_slice(&skip_df.to_le_bytes());
            let resp = self.rpc(MsgType::TokenStep, &ep, Duration::from_secs(120))?;
            let rp = resp.payload_slice();
            let gpu_ns = if rp.len() >= 8 {
                u64::from_le_bytes(rp[0..8].try_into().unwrap())
            } else {
                0
            };
            total_gpu_ns = total_gpu_ns.saturating_add(gpu_ns);
            eprintln!(
                "[pf]   B={} stage={:.1}ms gpu={:.1}ms wall_exec={:.1}ms ({:.0} tok/s)",
                chunk,
                stage_ms,
                (gpu_ns as f64) / 1e6,
                t_ex.elapsed().as_secs_f64() * 1000.0,
                if gpu_ns > 0 { (chunk as f64) * 1e9 / (gpu_ns as f64) } else { 0.0 },
            );
            i += chunk;
        }

        while i < tokens.len() {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let n = (tokens.len() - i).min(batch_max);
            let is_last = want_sample_last && (i + n == tokens.len());
            let mut triples = Vec::with_capacity(n);
            for k in 0..n {
                let cur = tokens[i + k];
                triples.push((prev2, prev1, cur));
                if cur == eos_id {
                    prev2 = eos_id;
                    prev1 = eos_id;
                } else {
                    prev2 = prev1;
                    prev1 = cur;
                }
            }
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut p = [0u8; 8];
            p[0..4].copy_from_slice(&(n as u32).to_le_bytes());
            p[4..8].copy_from_slice(&(if is_last { 1u32 } else { 0u32 }).to_le_bytes());
            let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(120))?;
            let rp = resp.payload_slice();
            if rp.len() >= 12 {
                sampled = u32::from_le_bytes(rp[0..4].try_into().unwrap());
                total_gpu_ns = total_gpu_ns
                    .saturating_add(u64::from_le_bytes(rp[4..12].try_into().unwrap()));
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }

    /// Prefill `tokens` with GDDR7 prefix-cache lookup, restore, and semantic boundary checkpointing.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_cached(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
        temperature: f32,
        seed: u64,
        loop_depth: u32,
        split_points: &[usize],
        cancel: &AtomicBool,
    ) -> Result<PrefillResult, String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let n_tok = tokens.len();

        // 1. Find longest strict prefix match (`cached_len < n_tok`) with matching `loop_depth`.
        let best = self.find_prefix_match(tokens, loop_depth, n_tok);

        let (mut cur_pos, mut prev2, mut prev1, restore_ns, cached_tokens) =
            if let Some((slot_idx, hit_len, p2, p1)) = best {
                let mut rp_req = [0u8; 24];
                rp_req[0..4].copy_from_slice(&(slot_idx as u32).to_le_bytes());
                rp_req[4..8].copy_from_slice(&STEP_MODE_CACHE_RESTORE.to_le_bytes());
                rp_req[8..12].copy_from_slice(&temperature.to_le_bytes());
                rp_req[12..20].copy_from_slice(&seed.to_le_bytes());
                rp_req[20..24].copy_from_slice(&loop_depth.to_le_bytes());
                let resp = self.rpc(MsgType::TokenStep, &rp_req, Duration::from_secs(30))?;
                let rp = resp.payload_slice();
                let restored_pos = if rp.len() >= 4 {
                    u32::from_le_bytes(rp[0..4].try_into().unwrap()) as usize
                } else {
                    0
                };
                let dma_ns = if rp.len() >= 12 {
                    u64::from_le_bytes(rp[4..12].try_into().unwrap())
                } else {
                    0
                };
                if restored_pos == hit_len {
                    self.prefix_clock = self.prefix_clock.wrapping_add(1);
                    if let Some(ent) = self.prefix_slots[slot_idx as usize].as_mut() {
                        ent.last_used = self.prefix_clock;
                        ent.hits = ent.hits.saturating_add(1);
                        ent.last_touch = Instant::now();
                    }
                    (hit_len, p2, p1, dma_ns, hit_len)
                } else {
                    self.reset_session(temperature, seed, loop_depth)?;
                    (0, eos_id, eos_id, 0, 0)
                }
            } else {
                self.reset_session(temperature, seed, loop_depth)?;
                (0, eos_id, eos_id, 0, 0)
            };

        // 2. Build sorted semantic checkpoint boundaries strictly inside `(cur_pos .. n_tok)` within `prefix_max_seq`.
        // Avoid fixed 2K/4K stride checkpoints so one long prompt doesn't thrash all LRU prefix slots.
        let mut cps: Vec<usize> = Vec::new();
        let cp_cap = (n_tok - 1).min(self.prefix_max_seq);
        if !self.prefix_slots.is_empty() && n_tok >= 32 && cp_cap > cur_pos {
            for &sp in split_points {
                // Only split at intermediate checkpoints when both halves are substantial;
                // otherwise a short follow-up turn (e.g. 444 tok) gets split into two full-model
                // passes (373 + 70) instead of one single TC prefill chunk.
                if sp >= 64
                    && sp >= cur_pos.saturating_add(512)
                    && cp_cap >= sp.saturating_add(256)
                {
                    cps.push(sp);
                }
            }
            if cp_cap >= 32 && cp_cap > cur_pos {
                cps.push(cp_cap);
            }
            cps.sort_unstable();
            cps.dedup();
        }

        // 3. Prefill up to each semantic checkpoint and save snapshot in GDDR7.
        let use_t1 = loop_depth == 1 || !model.has_loop_adapter();
        let mut total_gpu_ns = 0u64;
        for cp in cps {
            if cp > cur_pos {
                let (_, dt, p2, p1) = self.step_prefill_range(
                    model,
                    &tokens[cur_pos..cp],
                    eos_id,
                    prev2,
                    prev1,
                    false,
                    use_t1,
                    n_tok - cp,
                    cancel,
                )?;
                total_gpu_ns = total_gpu_ns.saturating_add(dt);
                prev2 = p2;
                prev1 = p1;
                cur_pos = cp;
                let _ = self.save_prefix_checkpoint(&tokens[..cp], loop_depth, prev2, prev1);
            }
        }

        // 4. Prefill remaining tail (at least the final token) and sample `first_tok`.
        let (first_tok, dt, p2, p1) = self.step_prefill_range(
            model,
            &tokens[cur_pos..n_tok],
            eos_id,
            prev2,
            prev1,
            true,
            use_t1,
            0,
            cancel,
        )?;
        total_gpu_ns = total_gpu_ns.saturating_add(dt);

        Ok(PrefillResult {
            first_tok,
            prefill_gpu_ns: total_gpu_ns,
            restore_ns,
            cached_tokens,
            prev2: p2,
            prev1: p1,
        })
    }

    /// Prefill a slice of prompt tokens in batched chunks (up to 512 tokens per IPC call)
    /// and return `(first_sampled_token, total_gpu_ns)`.
    pub fn prefill(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
    ) -> Result<(u32, u64, u32, u32), String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let pair_bytes = model.header().expect("validated header").pair_bytes();
        let batch_max = (4 * 1024 * 1024) / pair_bytes; // <= 4 MiB (< 8 MiB bulk buffer)
        let mut prev2 = eos_id;
        let mut prev1 = eos_id;
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;

        let mut i = 0usize;
        while i < tokens.len() {
            let n = (tokens.len() - i).min(batch_max);
            let is_last = i + n == tokens.len();
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                for k in 0..n {
                    let cur = tokens[i + k];
                    model.fill_token_pair(
                        prev2,
                        prev1,
                        cur,
                        &mut bulk[k * pair_bytes..(k + 1) * pair_bytes],
                    );
                    if cur == eos_id {
                        prev2 = eos_id;
                        prev1 = eos_id;
                    } else {
                        prev2 = prev1;
                        prev1 = cur;
                    }
                }
            }
            let mut p = [0u8; 8];
            p[0..4].copy_from_slice(&(n as u32).to_le_bytes());
            p[4..8].copy_from_slice(&(if is_last { 1u32 } else { 0u32 }).to_le_bytes());
            let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(120))?;
            let rp = resp.payload_slice();
            if rp.len() >= 12 {
                sampled = u32::from_le_bytes(rp[0..4].try_into().unwrap());
                total_gpu_ns = total_gpu_ns
                    .saturating_add(u64::from_le_bytes(rp[4..12].try_into().unwrap()));
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }

    /// Execute one autoregressive decode step for `cur_tok` and return `(next_tok, gpu_ns, new_prev2, new_prev1)`.
    pub fn decode_one(
        &mut self,
        model: &MappedModel,
        prev2: u32,
        prev1: u32,
        cur_tok: u32,
        eos_id: u32,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.header().expect("validated header").pair_bytes();
        {
            let bulk = self.bulk_mut(pair_bytes);
            model.fill_token_pair(prev2, prev1, cur_tok, bulk);
        }
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&1u32.to_le_bytes());
        p[4..8].copy_from_slice(&1u32.to_le_bytes());
        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(30))?;
        let rp = resp.payload_slice();
        if rp.len() < 12 {
            return Err("truncated TokenStep reply".into());
        }
        let next_tok = u32::from_le_bytes(rp[0..4].try_into().unwrap());
        let gpu_ns = u64::from_le_bytes(rp[4..12].try_into().unwrap());
        let (np2, np1) = if cur_tok == eos_id {
            (eos_id, eos_id)
        } else {
            (prev1, cur_tok)
        };
        Ok((next_tok, gpu_ns, np2, np1))
    }

    /// Verify `batch - 1` candidate draft tokens starting from `anchor` via `STEP_MODE_DF_VERIFY`
    /// without invoking `STEP_MODE_DF_DRAFT`, returning
    /// `(accepted_tokens[1..=batch], dt_verify_ns, new_prev2, new_prev1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_draft_tokens(
        &mut self,
        model: &MappedModel,
        prev2: u32,
        prev1: u32,
        anchor: u32,
        draft_ids: &[u32; 7],
        batch: usize,
        eos_id: u32,
    ) -> Result<(Vec<u32>, u64, u32, u32), String> {
        let batch = batch.clamp(2, 8);
        let pair_bytes = model.header().expect("validated header").pair_bytes();

        // Build (embed, ple) pairs for [anchor, draft_ids[0..batch-1]] in parallel and record rolling PLE history
        let mut hist_after = [(eos_id, eos_id); 8];
        let mut triples = [(0u32, 0u32, 0u32); 8];
        {
            let mut p2 = prev2;
            let mut p1 = prev1;
            for k in 0..batch {
                let tok = if k == 0 { anchor } else { draft_ids[k - 1] };
                triples[k] = (p2, p1, tok);
                if tok == eos_id {
                    p2 = eos_id;
                    p1 = eos_id;
                } else {
                    p2 = p1;
                    p1 = tok;
                }
                hist_after[k] = (p2, p1);
            }
            let bulk = self.bulk_mut(batch * pair_bytes);
            model.fill_token_pairs_par(&triples[..batch], bulk);
        }

        // Target verify + commit
        let mut vp = [0u8; 36];
        vp[0..4].copy_from_slice(&(batch as u32).to_le_bytes());
        vp[4..8].copy_from_slice(&STEP_MODE_DF_VERIFY.to_le_bytes());
        for (i, &did) in draft_ids.iter().enumerate() {
            vp[8 + i * 4..12 + i * 4].copy_from_slice(&did.to_le_bytes());
        }
        let vresp = self.rpc(MsgType::TokenStep, &vp, Duration::from_secs(30))?;
        let vrp = vresp.payload_slice();
        if vrp.len() < 44 {
            return Err("truncated DfVerify reply".into());
        }
        let accept_len = (u32::from_le_bytes(vrp[0..4].try_into().unwrap()) as usize).clamp(1, batch);
        let mut out_toks = Vec::with_capacity(accept_len);
        for i in 0..accept_len {
            out_toks.push(u32::from_le_bytes(vrp[4 + i * 4..8 + i * 4].try_into().unwrap()));
        }
        let dt_verify = u64::from_le_bytes(vrp[36..44].try_into().unwrap());
        let (np2, np1) = hist_after[accept_len - 1];
        Ok((out_toks, dt_verify, np2, np1))
    }

    /// Execute one DFlash2 speculative round (draft 7 + target verify B<=8) and return
    /// `(accepted_tokens[1..=8], total_gpu_ns, new_prev2, new_prev1)`.
    pub fn decode_dflash2(
        &mut self,
        model: &MappedModel,
        prev2: u32,
        prev1: u32,
        anchor: u32,
        eos_id: u32,
        max_emit: usize,
    ) -> Result<(Vec<u32>, u64, u32, u32), String> {
        let batch = max_emit.clamp(2, 8);

        let hdr = model.header().expect("validated header");
        let embed_bytes = hdr.embed_bytes();

        // 1. Draft 7 candidate tokens from `anchor`
        {
            let bulk = self.bulk_mut(embed_bytes);
            model.fill_embed_only(anchor, bulk);
        }
        let mut dp = [0u8; 8];
        dp[0..4].copy_from_slice(&anchor.to_le_bytes());
        dp[4..8].copy_from_slice(&STEP_MODE_DF_DRAFT.to_le_bytes());
        let dresp = self.rpc(MsgType::TokenStep, &dp, Duration::from_secs(30))?;
        let drp = dresp.payload_slice();
        if drp.len() < 36 {
            return Err("truncated DfDraft reply".into());
        }
        let mut draft_ids = [0u32; 7];
        for (i, slot) in draft_ids.iter_mut().enumerate() {
            *slot = u32::from_le_bytes(drp[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let dt_draft = u64::from_le_bytes(drp[28..36].try_into().unwrap());

        // 2 & 3. Build token pairs + target verify + commit
        let (out_toks, dt_verify, np2, np1) =
            self.verify_draft_tokens(model, prev2, prev1, anchor, &draft_ids, batch, eos_id)?;
        Ok((out_toks, dt_draft.saturating_add(dt_verify), np2, np1))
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

    pub fn reset_active_slot(
        &mut self,
        slot_id: u32,
        temperature: f32,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(), String> {
        let mut p = [0u8; 24];
        p[0..4].copy_from_slice(&slot_id.to_le_bytes());
        p[4..8].copy_from_slice(&STEP_MODE_SLOT_RESET.to_le_bytes());
        p[8..12].copy_from_slice(&temperature.to_le_bytes());
        p[12..20].copy_from_slice(&seed.to_le_bytes());
        p[20..24].copy_from_slice(&loop_depth.to_le_bytes());
        let _ = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(10))?;
        Ok(())
    }

    pub fn restore_prefix_to_slot(
        &mut self,
        active_slot_id: u32,
        cache_slot_id: u32,
        temperature: f32,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(usize, u64), String> {
        let mut p = [0u8; 28];
        p[0..4].copy_from_slice(&active_slot_id.to_le_bytes());
        p[4..8].copy_from_slice(&STEP_MODE_SLOT_CACHE_RESTORE.to_le_bytes());
        p[8..12].copy_from_slice(&cache_slot_id.to_le_bytes());
        p[12..16].copy_from_slice(&temperature.to_le_bytes());
        p[16..24].copy_from_slice(&seed.to_le_bytes());
        p[24..28].copy_from_slice(&loop_depth.to_le_bytes());
        let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(30))?;
        let rp = resp.payload_slice();
        if rp.len() < 12 {
            return Err("truncated SlotCacheRestore reply".into());
        }
        let restored_pos = u32::from_le_bytes(rp[0..4].try_into().unwrap()) as usize;
        let dma_ns = u64::from_le_bytes(rp[4..12].try_into().unwrap());
        self.prefix_clock = self.prefix_clock.wrapping_add(1);
        if let Some(Some(ent)) = self.prefix_slots.get_mut(cache_slot_id as usize) {
            ent.last_used = self.prefix_clock;
            ent.hits = ent.hits.saturating_add(1);
            ent.last_touch = Instant::now();
        }
        Ok((restored_pos, dma_ns))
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
        let pair_bytes = model.header().expect("validated header").pair_bytes();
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
        let mut p = [0u8; 12 + MAX_BATCH_SLOTS * 4];
        p[0..4].copy_from_slice(&(b as u32).to_le_bytes());
        p[4..8].copy_from_slice(&STEP_MODE_MB_STEP.to_le_bytes());
        p[8..12].copy_from_slice(&(if use_t1 { 1u32 } else { 0u32 }).to_le_bytes());
        for (bi, &(sid, _, _, _)) in lanes.iter().enumerate() {
            p[12 + bi * 4..16 + bi * 4].copy_from_slice(&sid.to_le_bytes());
        }
        let resp = self.rpc(MsgType::TokenStep, &p[..12 + b * 4], Duration::from_secs(60))?;
        let rp = resp.payload_slice();
        let g_off = MAX_BATCH_SLOTS * 4;
        if rp.len() < g_off + 8 {
            return Err("truncated MbStep reply".into());
        }
        let mut out = [0u32; MAX_BATCH_SLOTS];
        for bi in 0..MAX_BATCH_SLOTS {
            out[bi] = u32::from_le_bytes(rp[bi * 4..bi * 4 + 4].try_into().unwrap());
        }
        let gpu_ns = u64::from_le_bytes(rp[g_off..g_off + 8].try_into().unwrap());
        Ok((out, gpu_ns))
    }

    #[inline]
    fn bulk_slice(&self, len: usize) -> &[u8] {
        assert!(BULK_OFFSET + len <= self.len);
        unsafe { std::slice::from_raw_parts(self.base_ptr.add(BULK_OFFSET), len) }
    }

    /// Batched prefill directly on active slot `slot_id` (updates GDN, PLE, QSA KV, and DF2 rings).
    #[allow(clippy::too_many_arguments)]
    pub fn step_slot_prefill(
        &mut self,
        model: &MappedModel,
        slot_id: u32,
        tokens: &[u32],
        eos_id: u32,
        mut prev2: u32,
        mut prev1: u32,
        want_sample_last: bool,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.header().expect("validated header").pair_bytes();
        let batch_max = (4 * 1024 * 1024) / pair_bytes;
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;
        let mut i = 0usize;
        while i < tokens.len() {
            let n = (tokens.len() - i).min(batch_max);
            let is_last = want_sample_last && (i + n == tokens.len());
            let mut triples = Vec::with_capacity(n);
            for k in 0..n {
                let cur = tokens[i + k];
                triples.push((prev2, prev1, cur));
                if cur == eos_id {
                    prev2 = eos_id;
                    prev1 = eos_id;
                } else {
                    prev2 = prev1;
                    prev1 = cur;
                }
            }
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut p = [0u8; 16];
            p[0..4].copy_from_slice(&(n as u32).to_le_bytes());
            p[4..8].copy_from_slice(&STEP_MODE_SLOT_PREFILL.to_le_bytes());
            p[8..12].copy_from_slice(&slot_id.to_le_bytes());
            p[12..16].copy_from_slice(&(if is_last { 1u32 } else { 0u32 }).to_le_bytes());
            let resp = self.rpc(MsgType::TokenStep, &p, Duration::from_secs(120))?;
            let rp = resp.payload_slice();
            if rp.len() >= 12 {
                sampled = u32::from_le_bytes(rp[0..4].try_into().unwrap());
                total_gpu_ns = total_gpu_ns
                    .saturating_add(u64::from_le_bytes(rp[4..12].try_into().unwrap()));
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }

    /// Execute one multi-slot batched DFlash2 draft + verify + commit round across `1..=MAX_BATCH_SLOTS` slots.
    /// Each lane tuple is `(slot_id, prev2, prev1, anchor_tok, eos_id)`.
    /// Uses `k_blk = 8` for `L <= 4` and `k_blk = 4` for `L = 5..=8` so `L * k_blk <= 32`!
    #[allow(clippy::type_complexity)]
    pub fn decode_mb_dflash2(
        &mut self,
        model: &MappedModel,
        lanes: &[(u32, u32, u32, u32, u32)],
        use_t1: bool,
    ) -> Result<(Vec<(Vec<u32>, u32, u32)>, u64), String> {
        let l_cnt = lanes.len();
        if l_cnt == 0 || l_cnt > MAX_BATCH_SLOTS {
            return Err(format!("invalid mb_dflash2 lane count {l_cnt}"));
        }
        let k_blk: usize = if l_cnt <= 4 { 8 } else { 4 };
        let hdr = model.header().expect("validated header");
        let emb_bytes = hdr.embed_bytes();
        let pair_bytes = hdr.pair_bytes();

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
        let mut dp = [0u8; 20];
        dp[0..4].copy_from_slice(&(l_cnt as u32).to_le_bytes());
        dp[4..8].copy_from_slice(&STEP_MODE_MB_DF_DRAFT.to_le_bytes());
        dp[8..12].copy_from_slice(&(k_blk as u32).to_le_bytes());
        dp[12..20].copy_from_slice(&packed_slots.to_le_bytes());
        let dresp = self.rpc(MsgType::TokenStep, &dp, Duration::from_secs(30))?;
        let drp = dresp.payload_slice();
        if drp.len() < 8 {
            return Err("truncated MbDfDraft reply".into());
        }
        let dt_draft = u64::from_le_bytes(drp[0..8].try_into().unwrap());
        let mut draft_ids = [[0u32; 7]; MAX_BATCH_SLOTS];
        let dids_len = MAX_BATCH_SLOTS * 7 * 4;
        {
            let obulk = self.bulk_slice(dids_len);
            for (li, lane_dids) in draft_ids.iter_mut().enumerate().take(l_cnt) {
                for (d, slot) in lane_dids.iter_mut().enumerate().take(k_blk - 1) {
                    let o = (li * 7 + d) * 4;
                    *slot = u32::from_le_bytes(obulk[o..o + 4].try_into().unwrap());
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
                if tok == eos_id {
                    p2 = eos_id;
                    p1 = eos_id;
                } else {
                    p2 = p1;
                    p1 = tok;
                }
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
        let mut vp = [0u8; 24];
        vp[0..4].copy_from_slice(&(l_cnt as u32).to_le_bytes());
        vp[4..8].copy_from_slice(&STEP_MODE_MB_DF_VERIFY.to_le_bytes());
        vp[8..12].copy_from_slice(&(k_blk as u32).to_le_bytes());
        vp[12..20].copy_from_slice(&packed_slots.to_le_bytes());
        vp[20..24].copy_from_slice(&(if use_t1 { 1u32 } else { 0u32 }).to_le_bytes());
        let vresp = self.rpc(MsgType::TokenStep, &vp, Duration::from_secs(30))?;
        let vrp = vresp.payload_slice();
        let g_off = MAX_BATCH_SLOTS * 4;
        if vrp.len() < g_off + 8 {
            return Err("truncated MbDfVerify reply".into());
        }
        let dt_verify = u64::from_le_bytes(vrp[g_off..g_off + 8].try_into().unwrap());
        let obulk = self.bulk_slice(MAX_BATCH_SLOTS * 8 * 4);
        let mut results = Vec::with_capacity(l_cnt);
        for li in 0..l_cnt {
            let acc = (u32::from_le_bytes(vrp[li * 4..li * 4 + 4].try_into().unwrap()) as usize)
                .clamp(1, k_blk);
            let mut toks = Vec::with_capacity(acc);
            for t in 0..acc {
                let o = (li * 8 + t) * 4;
                toks.push(u32::from_le_bytes(obulk[o..o + 4].try_into().unwrap()));
            }
            let (np2, np1) = hist_after[li][acc - 1];
            results.push((toks, np2, np1));
        }
        Ok((results, dt_draft.saturating_add(dt_verify)))
    }
}
