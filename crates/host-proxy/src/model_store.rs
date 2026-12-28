//! Zero-pin `mmap` loader for `qwen4-35b-a3b-nvfp4.chaosbin` and Ring-0 `ivshmem`
//! bulk streaming + per-token PLE/embedding synthesis.

use std::fs::File;
use std::mem::size_of;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use chaos_ipc::{BULK_CHUNK_MAX, BULK_OFFSET, Message, MsgType, ShmLayout};
use inference::glimmer::{GlimmerHeader, MODEL_MAGIC as GLIMMER_MODEL_MAGIC};
use inference::ipc::{
    EngineKind, MAX_BATCH_SLOTS, PREFILL_MAX_BATCH, STEP_MODE_CACHE_EVICT,
    STEP_MODE_CACHE_EXPORT_CHUNK, STEP_MODE_CACHE_EXPORT_META, STEP_MODE_CACHE_IMPORT_BEGIN,
    STEP_MODE_CACHE_IMPORT_CHUNK, STEP_MODE_CACHE_INFO, STEP_MODE_CACHE_RESTORE,
    STEP_MODE_CACHE_SAVE, STEP_MODE_DF_DRAFT, STEP_MODE_DF_MASK_INIT, STEP_MODE_DF_VERIFY,
    STEP_MODE_EMBED_UPLOAD, STEP_MODE_GL_DF16, STEP_MODE_HIDRAFT_EXPORT,
    STEP_MODE_HIDRAFT_INSTALL, STEP_MODE_MB_DF_DRAFT, STEP_MODE_NC_SPEC4,
    STEP_MODE_MB_DF_VERIFY, STEP_MODE_MB_STEP, STEP_MODE_PF_EXEC, STEP_MODE_PF_STAGE,
    STEP_MODE_PREFILL, STEP_MODE_Q4_TREE_DRAFT, STEP_MODE_Q4_TREE_VERIFY, STEP_MODE_SAMPLE,
    STEP_MODE_SET_CLK_OFFSETS, STEP_MODE_SET_MROPE, STEP_MODE_SET_POWER_LIMIT,
    STEP_MODE_SLOT_CACHE_RESTORE, STEP_MODE_SLOT_PREFILL, STEP_MODE_SLOT_RESET, STEP_MODE_VIS_EXEC,
    STEP_MODE_VIS_STAGE, STEP_MODE_VIS_UPLOAD, SamplingParams,
};
use inference::nemochonk::{MODEL_MAGIC as NEMOCHONK_MODEL_MAGIC, NemoChonkHeader};
use inference::qwen4::format::{
    DF2_NUM_LAYERS, DF2_RING_CAP, DF2_WINDOW, ModelHeader, build_ple_lut, ple_lookup_bf16_bytes,
};
use crate::vision::{PreprocessedImage, VisionBackend};

/// Advance rolling 2-token PLE n-gram context `(prev2, prev1)` across one token.
#[inline]
pub fn advance_ple(prev1: u32, cur: u32, eos_id: u32) -> (u32, u32) {
    if cur == eos_id {
        (eos_id, eos_id)
    } else {
        (prev1, cur)
    }
}

/// Build `(prev2, prev1, cur)` PLE triples for a slice of tokens, advancing `(prev2, prev1)`.
fn collect_ple_triples(
    tokens: &[u32],
    eos_id: u32,
    prev2: &mut u32,
    prev1: &mut u32,
) -> Vec<(u32, u32, u32)> {
    let mut triples = Vec::with_capacity(tokens.len());
    for &cur in tokens {
        triples.push((*prev2, *prev1, cur));
        (*prev2, *prev1) = advance_ple(*prev1, cur, eos_id);
    }
    triples
}

/// Fixed-capacity stack encoder for little-endian Ring-0 IPC command payloads (`<= 64 B`).
struct PayloadWriter {
    buf: [u8; 64],
    len: usize,
}

impl PayloadWriter {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0u8; 64],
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

#[derive(Debug, Clone)]
struct PrefixEntry {
    tokens: Vec<u32>,
    loop_depth: u32,
    prev2: u32,
    prev1: u32,
    last_used: u64,
    hits: u64,
    last_touch: Instant,
    is_system_prefix: bool,
    is_post_decode: bool,
    hidraft_pages: Vec<Arc<[u8]>>,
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
    engine_kind: EngineKind,
    has_ple: bool,
    spec_draft_len: usize,
    header_len: usize,
    hidden_size: usize,
    vram_file_off: u64,
    vram_total_bytes: u64,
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
            engine_kind: EngineKind::Qwen4,
            has_ple: false,
            spec_draft_len: 0,
            header_len: 0,
            hidden_size: 0,
            vram_file_off: 0,
            vram_total_bytes: 0,
            ple_lut: [0u16; 256],
            embed_bytes: 0,
            pair_bytes: 0,
            vocab_size: 0,
            embed_off: 0,
        };
        if len >= 8 && m.as_bytes()[0..8] == GLIMMER_MODEL_MAGIC {
            let (emb_off, emb_len, vram_off, vram_len, hs, eb, vs, has_df2) = match m.gl_header() {
                Some(h) => (
                    h.embed_file_off as usize,
                    h.embed_total_bytes as usize,
                    h.vram_file_off,
                    h.vram_total_bytes,
                    h.hidden_size as usize,
                    h.embed_bytes(),
                    h.vocab_size as usize,
                    h.has_dflash2(),
                ),
                None => {
                    return Err(format!(
                        "{} does not contain a valid CHGL4NV4 GlimmerHeader",
                        path.display()
                    ));
                }
            };
            if emb_off.saturating_add(emb_len) > len
                || (vram_off as usize).saturating_add(vram_len as usize) > len
            {
                return Err(format!(
                    "{} is truncated: file len={} < Region A/B end",
                    path.display(),
                    len
                ));
            }
            m.engine_kind = EngineKind::Glimmer;
            m.has_ple = false;
            m.spec_draft_len = if has_df2 { 15 } else { 0 };
            m.header_len = GlimmerHeader::SIZE;
            m.hidden_size = hs;
            m.vram_file_off = vram_off;
            m.vram_total_bytes = vram_len;
            m.embed_bytes = eb;
            m.pair_bytes = eb;
            m.vocab_size = vs;
            m.embed_off = emb_off;
            if emb_len > 0 {
                unsafe {
                    libc::madvise(
                        m.ptr.add(emb_off) as *mut libc::c_void,
                        emb_len,
                        libc::MADV_WILLNEED,
                    );
                }
            }
            return Ok(m);
        }
        if len >= 8 && m.as_bytes()[0..8] == NEMOCHONK_MODEL_MAGIC {
            let (emb_off, emb_len, vram_off, vram_len, hs, eb, vs, has_mtp) = match m.nc_header() {
                Some(h) => (
                    h.embed_file_off as usize,
                    h.embed_total_bytes as usize,
                    h.vram_file_off,
                    h.vram_total_bytes,
                    h.hidden_size as usize,
                    h.embed_bytes(),
                    h.vocab_size as usize,
                    h.has_mtp(),
                ),
                None => {
                    return Err(format!(
                        "{} does not contain a valid CHNC4MX4 NemoChonkHeader",
                        path.display()
                    ));
                }
            };
            if emb_off.saturating_add(emb_len) > len
                || (vram_off as usize).saturating_add(vram_len as usize) > len
            {
                return Err(format!(
                    "{} is truncated: file len={} < Region A/B end",
                    path.display(),
                    len
                ));
            }
            m.engine_kind = EngineKind::NemoChonk;
            m.has_ple = false;
            m.spec_draft_len = if has_mtp { 3 } else { 0 };
            m.header_len = NemoChonkHeader::SIZE;
            m.hidden_size = hs;
            m.vram_file_off = vram_off;
            m.vram_total_bytes = vram_len;
            m.embed_bytes = eb;
            m.pair_bytes = eb;
            m.vocab_size = vs;
            m.embed_off = emb_off;
            if emb_len > 0 {
                unsafe {
                    libc::madvise(
                        m.ptr.add(emb_off) as *mut libc::c_void,
                        emb_len,
                        libc::MADV_WILLNEED,
                    );
                }
            }
            return Ok(m);
        }
        let (
            ple_scale,
            emb_off,
            emb_len,
            ple_off,
            ple_len,
            eb,
            pb,
            vs,
            has_ple,
            spec_draft_len,
            hidden_size,
            vram_file_off,
            vram_total_bytes,
        ) = match m.header() {
            Some(h) => (
                h.ple_weight_scale,
                h.embed_tokens_file_off as usize,
                (h.vocab_size as usize).saturating_mul(h.embed_bytes()),
                h.ple_table_file_off as usize,
                (h.ple_table_rows as usize).saturating_mul(h.ple_head_dim()),
                h.embed_bytes(),
                h.pair_bytes(),
                h.vocab_size as usize,
                h.ple_table_rows > 0,
                if h.dflash2.present != 0 { 7 } else { 0 },
                h.hidden_size as usize,
                h.vram_file_off,
                h.vram_total_bytes,
            ),
            None => {
                return Err(format!(
                    "{} does not contain a valid CHQ4NVF4 or CHNC4MX4 ModelHeader",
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
        m.has_ple = has_ple;
        m.spec_draft_len = spec_draft_len;
        m.header_len = size_of::<ModelHeader>();
        m.hidden_size = hidden_size;
        m.vram_file_off = vram_file_off;
        m.vram_total_bytes = vram_total_bytes;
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

    #[inline]
    pub fn nc_header(&self) -> Option<&NemoChonkHeader> {
        NemoChonkHeader::from_bytes(self.as_bytes())
    }

    #[inline]
    pub fn gl_header(&self) -> Option<&GlimmerHeader> {
        GlimmerHeader::from_bytes(self.as_bytes())
    }

    #[inline]
    pub const fn header_len(&self) -> usize {
        self.header_len
    }

    #[inline]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    #[inline]
    pub const fn vram_file_off(&self) -> u64 {
        self.vram_file_off
    }

    #[inline]
    pub const fn embed_bytes(&self) -> usize {
        self.embed_bytes
    }

    #[inline]
    pub const fn pair_bytes(&self) -> usize {
        self.pair_bytes
    }

    #[inline]
    pub const fn vram_total_bytes(&self) -> u64 {
        self.vram_total_bytes
    }

    /// Evict Region A (GDDR7 backbone) from the Linux page cache via `posix_fadvise`
    /// (not `madvise(MADV_DONTNEED)`, which only zaps PTEs on `MAP_SHARED`), then warm
    /// `embed_tokens` + `ple_table` if sufficient host RAM is available.
    pub fn release_backbone_page_cache(&self) {
        let off = self.vram_file_off;
        let len = self.vram_total_bytes;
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
        let emb_off = self.embed_off;
        let emb_len = self.vocab_size.saturating_mul(self.embed_bytes);
        if emb_len > 0 && emb_off.saturating_add(emb_len) <= self.len {
            unsafe {
                libc::madvise(
                    self.ptr.add(emb_off) as *mut libc::c_void,
                    emb_len,
                    libc::MADV_WILLNEED,
                );
            }
        }
        if let Some(hdr) = self.header() {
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
                let warm_total = emb_len.saturating_add(ple_len);
                if avail_bytes > warm_total.saturating_add(8 * 1024 * 1024 * 1024)
                    && let Ok(file) = self.file.try_clone()
                {
                    let emb_range = (emb_off as u64, emb_len as u64);
                    let ple_range = (ple_off as u64, ple_len as u64);
                    let _ = std::thread::Builder::new()
                        .name("ple-cache-warm".into())
                        .spawn(move || {
                            let t0 = Instant::now();
                            let mut buf = vec![0u8; 4 * 1024 * 1024];
                            let mut read_bytes = 0u64;
                            for (off0, len0) in [emb_range, ple_range] {
                                if len0 == 0 {
                                    continue;
                                }
                                let mut pos = off0;
                                let end = off0.saturating_add(len0);
                                while pos < end {
                                    let chunk = ((end - pos) as usize).min(buf.len());
                                    if file.read_exact_at(&mut buf[..chunk], pos).is_err() {
                                        break;
                                    }
                                    pos += chunk as u64;
                                    read_bytes += chunk as u64;
                                }
                            }
                            eprintln!(
                                "[cache] warmed embed+PLE ({:.2} GiB) into page cache in {:.2}s",
                                (read_bytes as f64) / 1_073_741_824.0,
                                t0.elapsed().as_secs_f64(),
                            );
                        });
                }
            }
        }
    }

    #[inline]
    pub const fn engine_kind(&self) -> EngineKind {
        self.engine_kind
    }

    #[inline]
    pub const fn has_ple(&self) -> bool {
        self.has_ple
    }

    #[inline]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub const fn spec_draft_len(&self) -> usize {
        self.spec_draft_len
    }

    #[inline]
    pub fn has_dflash2(&self) -> bool {
        self.header().is_some_and(|h| h.dflash2.present != 0)
    }

    #[inline]
    pub fn nc_has_dflash2(&self) -> bool {
        self.nc_header().is_some_and(|h| h.has_dflash2() || h.has_dash())
    }

    #[inline]
    pub fn hidraft_page_bytes(&self) -> usize {
        let kv = self
            .header()
            .map(|h| {
                if h.dflash2.num_kv_heads != 0 {
                    h.dflash2.num_kv_heads as usize
                } else {
                    2
                }
            })
            .unwrap_or(2);
        DF2_NUM_LAYERS * 2 * 64 * kv * 128
    }

    #[inline]
    pub fn has_loop_adapter(&self) -> bool {
        self.header().is_some_and(|h| h.loop_adapter.present != 0)
    }

    /// Raw BF16 token embedding table slice (`vocab_size * hidden_size * 2` bytes).
    #[inline]
    pub fn embed_table_bytes(&self) -> &[u8] {
        let len = self.vocab_size.saturating_mul(self.embed_bytes);
        let end = self.embed_off.saturating_add(len);
        let bytes = self.as_bytes();
        if len > 0 && end <= bytes.len() {
            &bytes[self.embed_off..end]
        } else {
            &[]
        }
    }

    /// Copy one raw BF16 embedding row (`hidden_size * 2` bytes) for `tok_id`.
    #[inline]
    pub fn fill_embed_only(&self, tok_id: u32, out_embed: &mut [u8]) {
        let bytes = self.as_bytes();
        let tok = (tok_id as usize).min(self.vocab_size - 1);
        let emb_off = self.embed_off + tok * self.embed_bytes;
        out_embed[0..self.embed_bytes].copy_from_slice(&bytes[emb_off..emb_off + self.embed_bytes]);
    }

    /// Build the `(embed_bf16, optional ple_bf16)` input row for one token.
    #[inline]
    pub fn fill_token_pair(&self, prev2: u32, prev1: u32, cur_tok: u32, out_pair: &mut [u8]) {
        let bytes = self.as_bytes();
        let eb = self.embed_bytes;
        let pb = self.pair_bytes;
        let tok = (cur_tok as usize).min(self.vocab_size - 1);
        let emb_off = self.embed_off + tok * eb;
        out_pair[0..eb].copy_from_slice(&bytes[emb_off..emb_off + eb]);

        if self.has_ple
            && pb > eb
            && let Some(hdr) = self.header()
        {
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
        let eb = self.embed_bytes;
        let pb = self.pair_bytes;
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

/// Minimum prefix token length worth parking in host DDR5 RAM.
const HOST_PREFIX_MIN_TOKENS: usize = 256;
/// Minimum ancestor length eligible for in-place VRAM overwrite (keeps short <2K repeat prompts intact).
const PREFIX_INPLACE_MIN_TOKENS: usize = 2048;
/// Maximum linear token extension for superseding a single-use session ancestor in VRAM or DDR5.
const PREFIX_SUPERSEDE_MAX_DELTA: usize = 8192;
/// Maximum pre-faulted park buffers kept warm in DDR5 (1 small <=32 MiB + 1 large >=64 MiB).
const PARK_BUF_POOL_MAX: usize = 2;
/// Small pre-faulted spare park buffer size (covers 16-24 MiB short/NemoChonk parks without RSS bloat).
const PARK_SMALL_SPARE_BYTES: usize = 24 * 1024 * 1024;
/// Upper capacity threshold classifying a pooled park buffer as a small spare.
const PARK_SMALL_MAX_CAP: usize = 32 * 1024 * 1024;

/// One serialized GDDR7 prefix-cache checkpoint parked in host DDR5 RAM.
struct ParkedPrefixEntry {
    tokens: Vec<u32>,
    loop_depth: u32,
    prev2: u32,
    prev1: u32,
    use_t1: bool,
    last_used: u64,
    hits: u64,
    is_system_prefix: bool,
    is_post_decode: bool,
    data: Vec<u8>,
    hidraft_pages: Vec<Arc<[u8]>>,
}

/// Minimum uncached prefill tail before emitting a `[prefix-miss]` divergence diagnostic.
const PREFIX_MISS_DIAG_MIN_UNCACHED: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefixLcpDiag {
    lcp: usize,
    entry_len: usize,
    in_ddr5: bool,
    is_post_decode: bool,
    tok_in: Option<u32>,
    tok_cache: Option<u32>,
}

/// Per-active-slot HiDraft (`arxiv:2612.14420`) host-DDR5 drafter KV page store & ring tracker.
#[derive(Clone)]
struct HiDraftSlot {
    pages: Vec<Arc<[u8]>>,
    installed_far_start: u32,
    installed_slots: [u32; 24],
}

impl HiDraftSlot {
    fn new() -> Self {
        Self {
            pages: Vec::new(),
            installed_far_start: u32::MAX,
            installed_slots: [u32::MAX; 24],
        }
    }

    fn clear(&mut self) {
        self.pages.clear();
        self.installed_far_start = u32::MAX;
        self.installed_slots = [u32::MAX; 24];
    }

    fn restore_from(&mut self, pages: &[Arc<[u8]>]) {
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
fn plan_hidraft_installs(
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
        let want_vision: u32 = if vision_safetensors.is_some() { 1 } else { 0 };

        // 1. ModelInit
        self.bulk_mut(hdr_len).copy_from_slice(&bytes[0..hdr_len]);
        let mut init_p = PayloadWriter::new();
        init_p
            .u32(hdr_len as u32)
            .u32(max_seq_len)
            .u32(loop_depth)
            .u32(want_vision);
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

    fn touch_prefix_slot(&mut self, slot_idx: usize, count_hit: bool) {
        self.prefix_clock = self.prefix_clock.wrapping_add(1);
        if let Some(Some(ent)) = self.prefix_slots.get_mut(slot_idx) {
            ent.last_used = self.prefix_clock;
            if count_hit {
                ent.hits = ent.hits.saturating_add(1);
            }
            ent.last_touch = Instant::now();
        }
    }

    fn restore_or_reset_slot0(
        &mut self,
        candidate: Option<(u32, usize, u32, u32, u64)>,
        eos_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(usize, u32, u32, u64, usize), String> {
        if let Some((slot_idx, hit_len, p2, p1, promote_ns)) = candidate {
            let mut rp_req = PayloadWriter::new();
            rp_req
                .u32(slot_idx)
                .u32(STEP_MODE_CACHE_RESTORE)
                .f32(sampling.temperature)
                .u64(seed)
                .u32(loop_depth)
                .sampling_extra(sampling);
            match self.rpc(MsgType::TokenStep, rp_req.as_slice(), Duration::from_secs(30)) {
                Ok(resp) => {
                    let rp = ReplySlice(resp.payload_slice());
                    let restored_pos = rp.u32_or(0, 0) as usize;
                    let dma_ns = rp.u64_or(4, 0);
                    if restored_pos == hit_len {
                        self.touch_prefix_slot(slot_idx as usize, true);
                        self.slot_pos[0] = hit_len;
                        if let Some(Some(ent)) = self.prefix_slots.get(slot_idx as usize) {
                            let pages = ent.hidraft_pages.clone();
                            self.hidraft_slots[0].restore_from(&pages);
                        } else {
                            self.hidraft_slots[0].clear();
                        }
                        return Ok((hit_len, p2, p1, dma_ns.saturating_add(promote_ns), hit_len));
                    }
                    if let Some(slot) = self.prefix_slots.get_mut(slot_idx as usize) {
                        *slot = None;
                    }
                }
                Err(_) => {
                    if let Some(slot) = self.prefix_slots.get_mut(slot_idx as usize) {
                        *slot = None;
                    }
                }
            }
        }
        self.reset_session(sampling, seed, loop_depth)?;
        Ok((0, eos_id, eos_id, 0, 0))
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
    pub fn prefill_multimodal(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        vision: &VisionPayload,
        eos_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
        cancel: &AtomicBool,
    ) -> Result<PrefillResult, String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let use_mrope = !vision.pos_thw.is_empty();
        if use_mrope && vision.pos_thw.len() != tokens.len() {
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
        let candidate = (first_img_start >= 64)
            .then(|| self.find_or_promote_prefix_match(&tokens[..first_img_start], loop_depth, first_img_start))
            .flatten();
        let (mut i, mut prev2, mut prev1, restore_ns, cached_tokens) =
            self.restore_or_reset_slot0(candidate, eos_id, sampling, seed, loop_depth)?;

        let pair_bytes = model.pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes;
        let use_t1 = loop_depth == 1 || !model.has_loop_adapter();
        let prefill_end = tokens.len().saturating_sub(1);
        let mut total_gpu_ns = 0u64;

        // Large-batch TC prefill for chunks (`<= min(pf_cap, 4096)`) with full 3D mRoPE (T=1 and Looped T=2/T=3).
        let _ = use_t1;
        let pf_cap = self.pf_cap.min(4096);
        while pf_cap >= 96 && (prefill_end - i) >= 96 {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let chunk = (prefill_end - i).min(pf_cap);
            let mut staged = 0usize;
            while staged < chunk {
                let sub = (chunk - staged).min(batch_max);
                let triples = collect_ple_triples(
                    &tokens[i + staged..i + staged + sub],
                    eos_id,
                    &mut prev2,
                    &mut prev1,
                );
                {
                    let bulk = self.bulk_mut(sub * pair_bytes);
                    model.fill_token_pairs_par_with_vision(
                        &triples,
                        i + staged,
                        &vision.spans,
                        bulk,
                    );
                }
                let mut sp = PayloadWriter::new();
                sp.u32(sub as u32)
                    .u32(STEP_MODE_PF_STAGE)
                    .u32(staged as u32);
                let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
                staged += sub;
            }
            if use_mrope {
                self.set_mrope(0, vision.rope_delta, &vision.pos_thw[i..i + chunk])?;
            }
            let skip_df = u32::from((tokens.len() - (i + chunk)) > DF2_WINDOW as usize);
            let mut ep = PayloadWriter::new();
            ep.u32(chunk as u32).u32(STEP_MODE_PF_EXEC).u32(skip_df);
            let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(120))?;
            total_gpu_ns =
                total_gpu_ns.saturating_add(ReplySlice(resp.payload_slice()).u64_or(0, 0));
            i += chunk;
        }

        // Remaining prefill tokens in `<= PREFILL_MAX_BATCH` (32) chunks with exact 3D mRoPE.
        while i < prefill_end {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let n = (prefill_end - i).min(PREFILL_MAX_BATCH);
            let triples = collect_ple_triples(&tokens[i..i + n], eos_id, &mut prev2, &mut prev1);
            if use_mrope {
                self.set_mrope(0, vision.rope_delta, &vision.pos_thw[i..i + n])?;
            }
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par_with_vision(&triples, i, &vision.spans, bulk);
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32).u32(STEP_MODE_PREFILL);
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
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
        (prev2, prev1) = advance_ple(prev1, last_tok, eos_id);
        if use_mrope {
            self.set_mrope(0, vision.rope_delta, &[])?;
        }
        {
            let bulk = self.bulk_mut(pair_bytes);
            model.fill_token_pairs_par_with_vision(&last_triple, last_idx, &vision.spans, bulk);
        }
        let mut p = PayloadWriter::new();
        p.u32(1).u32(STEP_MODE_SAMPLE);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
        let rp = ReplySlice(resp.payload_slice());
        let mut first_tok = 0u32;
        if rp.len() >= 12 {
            first_tok = rp.u32_at(0);
            total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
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
        is_system_prefix: bool,
    ) -> Result<u64, String> {
        self.save_prefix_checkpoint_from_slot(
            0,
            tokens,
            loop_depth,
            prev2,
            prev1,
            is_system_prefix,
            false,
        )
    }

    /// Save any active slot `active_slot_id` session state into an LRU GDDR7 prefix-cache slot.
    /// When `is_post_decode` is true (saved after completion, potentially containing client-stripped
    /// reasoning tokens), it never supersedes a pre-decode checkpoint in VRAM or DDR5.
    #[allow(clippy::too_many_arguments)]
    pub fn save_prefix_checkpoint_from_slot(
        &mut self,
        active_slot_id: u32,
        tokens: &[u32],
        loop_depth: u32,
        prev2: u32,
        prev1: u32,
        is_system_prefix: bool,
        is_post_decode: bool,
    ) -> Result<u64, String> {
        if self.prefix_slots.is_empty()
            || tokens.len() < 32
            || tokens.len() > self.prefix_max_seq
        {
            return Ok(0);
        }
        // If an identical `(tokens, loop_depth)` is already cached, just refresh recency.
        if let Some(idx) = self.prefix_slots.iter().position(|slot| {
            slot.as_ref()
                .is_some_and(|ent| ent.loop_depth == loop_depth && ent.tokens.as_slice() == tokens)
        }) {
            if let Some(Some(ent)) = self.prefix_slots.get_mut(idx) {
                ent.is_system_prefix |= is_system_prefix;
                ent.is_post_decode &= is_post_decode;
            }
            self.touch_prefix_slot(idx, false);
            return Ok(0);
        }
        // If a VRAM slot already holds a single-use non-system linear ancestor from this same long
        // session, update it in-place without spilling the obsolete earlier turn to DDR5.
        let (target_idx, skip_park) = if let Some(anc_idx) =
            find_vram_linear_ancestor(&self.prefix_slots, tokens, loop_depth, is_post_decode)
        {
            (anc_idx, true)
        } else {
                // Pick first empty slot, or evict via three-tier quick demotion + Premix
                // shadowed-ancestor / mirror-aware scoring (arXiv:2609.28870 + 2612.00909 + 2612.17776).
                let idx = pick_prefix_eviction_slot_with_ddr5(
                    &self.prefix_slots,
                    &self.host_prefix_cache,
                    Instant::now(),
                );
                // Never self-evict a reusable ancestor checkpoint (e.g. a shared system-prompt split
                // boundary just saved in this same request) just to extend it by a tiny trailing user
                // turn (< 256 tokens) that follow-up turns cannot reuse.
                if let Some(ent) = &self.prefix_slots[idx]
                    && ent.loop_depth == loop_depth
                    && tokens.starts_with(&ent.tokens)
                    && tokens.len().saturating_sub(ent.tokens.len()) < 256
                {
                    self.touch_prefix_slot(idx, false);
                    return Ok(0);
                }
                (idx, false)
            };
        // Before overwriting an occupied GDDR7 slot, spill its checkpoint to host DDR5 RAM so
        // evicted long-context sessions reload in ~50-100ms instead of multi-second cold prefill.
        if !skip_park && self.prefix_slots[target_idx].is_some() {
            let _ = self.park_vram_prefix_slot(target_idx, false);
        }
        // Invalidate host metadata BEFORE overwriting VRAM slot `target_idx` so a length
        // mismatch or RPC error can never leave stale metadata pointing at overwritten KV.
        self.prefix_slots[target_idx] = None;
        let mut p = PayloadWriter::new();
        p.u32(target_idx as u32)
            .u32(STEP_MODE_CACHE_SAVE)
            .u32(active_slot_id);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(30))?;
        let rp = ReplySlice(resp.payload_slice());
        let saved_pos = rp.u32_or(0, 0) as usize;
        let dma_ns = rp.u64_or(4, 0);
        if saved_pos == tokens.len() {
            self.prefix_clock = self.prefix_clock.wrapping_add(1);
            // Retain any clean DDR5 mirror of this exact prefix so future VRAM evictions
            // skip re-exporting it (zero-copy eviction).
            if let Some(mirror) = self
                .host_prefix_cache
                .iter_mut()
                .find(|e| e.loop_depth == loop_depth && e.tokens.as_slice() == tokens)
            {
                mirror.last_used = self.prefix_clock;
                mirror.is_system_prefix |= is_system_prefix;
                mirror.is_post_decode &= is_post_decode;
            }
            let sid = (active_slot_id as usize).min(MAX_BATCH_SLOTS - 1);
            let n_pages = saved_pos / 64;
            let hidraft_pages = if self.hidraft_slots[sid].pages.len() >= n_pages {
                self.hidraft_slots[sid].pages[..n_pages].to_vec()
            } else {
                Vec::new()
            };
            self.prefix_slots[target_idx] = Some(PrefixEntry {
                tokens: tokens.to_vec(),
                loop_depth,
                prev2,
                prev1,
                last_used: self.prefix_clock,
                hits: 0,
                last_touch: Instant::now(),
                is_system_prefix,
                is_post_decode,
                hidraft_pages,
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
        want_hidraft: bool,
        cancel: &AtomicBool,
    ) -> Result<(u32, u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes; // full 8 MiB bulk buffer
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;
        let mut i = 0usize;

        // Stage C: High-throughput Tensor Core chunked prefill (B <= pf_cap) for non-sampled prefix chunks >= 96 tok
        // (supports both T=1 and Looped T=2/T=3 via dedicated pf_large_body / pf_large_body_t1 slices!).
        let _ = use_t1;
        let fused_sample_pf = want_sample_last && model.engine_kind() == EngineKind::Glimmer;
        let prefill_end = if want_sample_last && !fused_sample_pf {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let eff_pf_cap = if want_hidraft {
            self.pf_cap.min(DF2_WINDOW as usize)
        } else {
            self.pf_cap
        };
        while eff_pf_cap >= 96 && (prefill_end - i) >= 96 {
            if cancel.load(Ordering::Relaxed) {
                return Err("client disconnected".into());
            }
            let chunk = (prefill_end - i).min(eff_pf_cap);
            let t_st = Instant::now();
            let mut staged = 0usize;
            while staged < chunk {
                let sub = (chunk - staged).min(batch_max);
                let triples = collect_ple_triples(
                    &tokens[i + staged..i + staged + sub],
                    eos_id,
                    &mut prev2,
                    &mut prev1,
                );
                {
                    let bulk = self.bulk_mut(sub * pair_bytes);
                    model.fill_token_pairs_par(&triples, bulk);
                }
                let mut sp = PayloadWriter::new();
                sp.u32(sub as u32)
                    .u32(STEP_MODE_PF_STAGE)
                    .u32(staged as u32);
                let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
                staged += sub;
            }
            let stage_ms = t_st.elapsed().as_secs_f64() * 1000.0;
            let t_ex = Instant::now();
            // Skip DFlash2 ring commit on intermediate chunks > DF2_WINDOW tokens before prompt end unless HiDraft is archiving.
            let rem_in_range = tokens.len() - (i + chunk);
            let skip_df = u32::from(!want_hidraft && rem_in_range > DF2_WINDOW as usize);
            let do_sample = fused_sample_pf && (i + chunk == tokens.len());
            let flags = skip_df | (u32::from(do_sample) << 1);
            let mut ep = PayloadWriter::new();
            ep.u32(chunk as u32).u32(STEP_MODE_PF_EXEC).u32(flags);
            let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            let gpu_ns = if do_sample && rp.len() >= 12 {
                sampled = rp.u32_at(0);
                rp.u64_at(4)
            } else {
                rp.u64_or(0, 0)
            };
            total_gpu_ns = total_gpu_ns.saturating_add(gpu_ns);
            self.slot_pos[0] += chunk;
            if want_hidraft {
                self.hidraft_archive_completed(model, 0);
            }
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
            let triples = collect_ple_triples(&tokens[i..i + n], eos_id, &mut prev2, &mut prev1);
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32)
                .u32(if is_last { STEP_MODE_SAMPLE } else { STEP_MODE_PREFILL });
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                sampled = rp.u32_at(0);
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            self.slot_pos[0] += n;
            if want_hidraft {
                self.hidraft_archive_completed(model, 0);
            }
            i += n;
        }
        Ok((sampled, total_gpu_ns, prev2, prev1))
    }

    /// Plan sorted semantic checkpoint boundaries strictly inside `(cur_pos .. n_tok)` within `prefix_max_seq`.
    /// Avoids fixed 2K/4K stride checkpoints so one long prompt doesn't thrash all LRU prefix slots.
    pub fn plan_prefix_checkpoints(
        &self,
        cur_pos: usize,
        n_tok: usize,
        split_points: &[usize],
        min_prompt_len: usize,
    ) -> Vec<usize> {
        if self.prefix_slots.is_empty() || n_tok < min_prompt_len {
            return Vec::new();
        }
        let cp_cap = n_tok.saturating_sub(1).min(self.prefix_max_seq);
        if cp_cap <= cur_pos {
            return Vec::new();
        }
        let mut cps: Vec<usize> = Vec::new();
        for &sp in split_points {
            // Only split at intermediate checkpoints when both halves are substantial,
            // EXCEPT always checkpoint system/agent prefixes (`sp >= 512`) even when
            // the trailing user turn is short so follow-up requests get instant
            // prefix-cache hits instead of full re-prefill.
            if sp >= 64
                && sp >= cur_pos.saturating_add(512)
                && (cp_cap >= sp.saturating_add(256) || (sp >= 512 && cp_cap > sp))
            {
                cps.push(sp);
            }
        }
        if cp_cap >= min_prompt_len && cp_cap > cur_pos {
            cps.push(cp_cap);
        }
        cps.sort_unstable();
        cps.dedup();
        cps
    }

    /// Prefill `tokens` with GDDR7 prefix-cache lookup, restore, and semantic boundary checkpointing.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_cached(
        &mut self,
        model: &MappedModel,
        tokens: &[u32],
        eos_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
        split_points: &[usize],
        cancel: &AtomicBool,
    ) -> Result<PrefillResult, String> {
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let n_tok = tokens.len();

        // 1. Find longest strict prefix match (`cached_len < n_tok`) across GDDR7 and host DDR5 RAM.
        let best = self.find_or_promote_prefix_match(tokens, loop_depth, n_tok);
        let (mut cur_pos, mut prev2, mut prev1, restore_ns, cached_tokens) =
            self.restore_or_reset_slot0(best, eos_id, sampling, seed, loop_depth)?;
        self.log_prefix_miss_diag(tokens, loop_depth, cached_tokens);

        // 2. Build sorted semantic checkpoint boundaries strictly inside `(cur_pos .. n_tok)` within `prefix_max_seq`.
        // On Glimmer, short prompts (< 1024 tok) run in a single fused `g_prefill_sample` call without
        // stalling TTFT on a pre-decode checkpoint + synchronous DDR5 park (post-decode still checkpoints!).
        let min_cp = if model.engine_kind() == EngineKind::Glimmer { 1024 } else { 32 };
        let cps = self.plan_prefix_checkpoints(cur_pos, n_tok, split_points, min_cp);

        // 3. Prefill up to each semantic checkpoint and save snapshot in GDDR7.
        let use_t1 = loop_depth == 1 || !model.has_loop_adapter();
        let want_hidraft = self.hidraft_enabled && model.has_dflash2() && n_tok >= DF2_WINDOW as usize;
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
                    want_hidraft,
                    cancel,
                )?;
                total_gpu_ns = total_gpu_ns.saturating_add(dt);
                prev2 = p2;
                prev1 = p1;
                cur_pos = cp;
                let is_sys = split_points.first().copied() == Some(cp);
                let _ = self.save_prefix_checkpoint(&tokens[..cp], loop_depth, prev2, prev1, is_sys);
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
            want_hidraft,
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
        let pair_bytes = model.pair_bytes();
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
                    (prev2, prev1) = advance_ple(prev1, cur, eos_id);
                }
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32)
                .u32(if is_last { STEP_MODE_SAMPLE } else { STEP_MODE_PREFILL });
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                sampled = rp.u32_at(0);
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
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
        let flags = if resp.payload.len() >= 4 {
            u32::from_le_bytes(resp.payload[0..4].try_into().unwrap())
        } else {
            cfg.flags
        };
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
            if resp.payload.len() < 28 {
                return Err(format!(
                    "short TeacherRun reply ({} B, expected 28 B)",
                    resp.payload.len()
                ));
            }
            let actual_flags = u32::from_le_bytes(resp.payload[0..4].try_into().unwrap());
            let inline_bytes = u32::from_le_bytes(resp.payload[4..8].try_into().unwrap()) as usize;
            let gpu_ns = u64::from_le_bytes(resp.payload[8..16].try_into().unwrap());
            let dsa_bytes = u32::from_le_bytes(resp.payload[16..20].try_into().unwrap()) as usize;
            let gdp_bytes = u32::from_le_bytes(resp.payload[20..24].try_into().unwrap()) as usize;
            let df_taps_f32_bytes =
                u32::from_le_bytes(resp.payload[24..28].try_into().unwrap()) as usize;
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
                    if rresp.payload.len() < 4 {
                        return Err("short TeacherRead reply".to_string());
                    }
                    let got = u32::from_le_bytes(rresp.payload[0..4].try_into().unwrap()) as usize;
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
                    if rresp.payload.len() < 4 {
                        return Err("short TeacherRead reply".to_string());
                    }
                    let got = u32::from_le_bytes(rresp.payload[0..4].try_into().unwrap()) as usize;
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
                if is_last && resp.payload.len() >= 8 {
                    repack_ns = u64::from_le_bytes(resp.payload[0..8].try_into().unwrap());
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

    fn evict_vram_slot_rpc(&self, slot_idx: usize) -> Result<u32, String> {
        let mut p = PayloadWriter::new();
        p.u32(slot_idx as u32).u32(STEP_MODE_CACHE_EVICT);
        let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        Ok(ReplySlice(resp.payload_slice()).u32_or(0, 0))
    }

    /// Export GDDR7 prefix slot `slot_idx` into the host DDR5 RAM pool. When `evict_vram` is
    /// true, immediately releases the slot's GDDR7 KV blocks via `STEP_MODE_CACHE_EVICT`.
    pub fn park_vram_prefix_slot(&mut self, slot_idx: usize, evict_vram: bool) -> bool {
        if self.host_prefix_max_bytes == 0 {
            return false;
        }
        let Some(ent) = self.prefix_slots.get(slot_idx).and_then(|s| s.as_ref()) else {
            return false;
        };
        if ent.tokens.len() < HOST_PREFIX_MIN_TOKENS {
            return false;
        }
        let tokens = ent.tokens.clone();
        let loop_depth = ent.loop_depth;
        let prev2 = ent.prev2;
        let prev1 = ent.prev1;
        let last_used = ent.last_used;
        let hits = ent.hits;
        let is_system_prefix = ent.is_system_prefix;
        let is_post_decode = ent.is_post_decode;
        let hidraft_pages = ent.hidraft_pages.clone();

        // Avoid duplicate serialization if a clean DDR5 mirror (or strictly fresher linear
        // descendant of a single-use non-system turn) is already parked in DDR5.
        if refresh_ddr5_mirror_or_covered(
            &mut self.host_prefix_cache,
            &tokens,
            loop_depth,
            last_used,
            hits,
            is_system_prefix,
            is_post_decode,
        ) {
            if evict_vram {
                let _ = self.evict_vram_slot_rpc(slot_idx);
                self.prefix_slots[slot_idx] = None;
                return true;
            }
            return false;
        }

        let t0 = Instant::now();
        let mut mp = PayloadWriter::new();
        mp.u32(slot_idx as u32).u32(STEP_MODE_CACHE_EXPORT_META);
        let meta_resp = match self.rpc(MsgType::TokenStep, mp.as_slice(), Duration::from_secs(10)) {
            Ok(r) => r,
            Err(_) => {
                // Unikernel already evicted this slot under VRAM pressure.
                self.prefix_slots[slot_idx] = None;
                return false;
            }
        };
        let mrp = ReplySlice(meta_resp.payload_slice());
        if mrp.len() < 16 {
            return false;
        }
        let saved_pos = mrp.u32_at(0) as usize;
        let use_t1 = mrp.u32_at(4) != 0;
        let total_bytes = mrp.u64_at(8) as usize;
        if saved_pos != tokens.len() || total_bytes == 0 || total_bytes > self.host_prefix_max_bytes
        {
            return false;
        }

        const PARK_PING_PONG_CHUNK: usize = 7 * 1024 * 1024;
        let use_ping_pong = self.len >= BULK_OFFSET + 2 * PARK_PING_PONG_CHUNK;
        let chunk_cap = if use_ping_pong {
            PARK_PING_PONG_CHUNK
        } else {
            BULK_CHUNK_MAX
        };
        self.drain_prefetched_park_buf();
        let mut data = take_park_buf(&mut self.park_buf_pool, total_bytes);
        self.park_high_water_bytes = self.park_high_water_bytes.max(total_bytes);
        self.maybe_prefetch_park_buf();
        let mut total_dma_ns = 0u64;
        if use_ping_pong {
            // Overlap host `ivshmem -> DDR5` copy of chunk `k-1` with guest GPU CE DMA of chunk `k`.
            let mut off = 0usize;
            let mut idx = 0usize;
            let first_len = total_bytes.min(chunk_cap);
            let mut cp0 = PayloadWriter::new();
            cp0.u32(slot_idx as u32)
                .u32(STEP_MODE_CACHE_EXPORT_CHUNK)
                .u64(0)
                .u32(first_len as u32)
                .u32(0);
            let mut in_flight = match self.push_req(
                MsgType::TokenStep,
                cp0.as_slice(),
                Duration::from_secs(30),
            ) {
                Ok(seq) => Some((seq, 0usize, first_len)),
                Err(e) => {
                    eprintln!("[park] VRAM->DDR5 export push failed slot={slot_idx}: {e}");
                    recycle_park_buf(&mut self.park_buf_pool, data);
                    return false;
                }
            };
            off += first_len;
            idx += 1;
            while let Some((seq, prev_bulk_off, prev_len)) = in_flight.take() {
                let resp = match self.wait_reply(MsgType::TokenStep, seq, Duration::from_secs(30)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[park] VRAM->DDR5 export chunk failed slot={slot_idx}: {e}");
                        recycle_park_buf(&mut self.park_buf_pool, data);
                        return false;
                    }
                };
                let rp = ReplySlice(resp.payload_slice());
                if rp.u32_or(0, 0) as usize != prev_len {
                    recycle_park_buf(&mut self.park_buf_pool, data);
                    return false;
                }
                total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                if off < total_bytes {
                    let next_len = (total_bytes - off).min(chunk_cap);
                    let next_bulk_off = (idx & 1) * PARK_PING_PONG_CHUNK;
                    let mut cp = PayloadWriter::new();
                    cp.u32(slot_idx as u32)
                        .u32(STEP_MODE_CACHE_EXPORT_CHUNK)
                        .u64(off as u64)
                        .u32(next_len as u32)
                        .u32(next_bulk_off as u32);
                    match self.push_req(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                        Ok(next_seq) => {
                            in_flight = Some((next_seq, next_bulk_off, next_len));
                            off += next_len;
                            idx += 1;
                        }
                        Err(e) => {
                            eprintln!("[park] VRAM->DDR5 export push failed slot={slot_idx}: {e}");
                            recycle_park_buf(&mut self.park_buf_pool, data);
                            return false;
                        }
                    }
                }
                data.extend_from_slice(self.bulk_slice_at(prev_bulk_off, prev_len));
            }
        } else {
            let mut off = 0usize;
            while off < total_bytes {
                let chunk = (total_bytes - off).min(chunk_cap);
                let mut cp = PayloadWriter::new();
                cp.u32(slot_idx as u32)
                    .u32(STEP_MODE_CACHE_EXPORT_CHUNK)
                    .u64(off as u64)
                    .u32(chunk as u32);
                let resp = match self.rpc(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[park] VRAM->DDR5 export chunk failed slot={slot_idx}: {e}");
                        recycle_park_buf(&mut self.park_buf_pool, data);
                        return false;
                    }
                };
                let rp = ReplySlice(resp.payload_slice());
                if rp.u32_or(0, 0) as usize != chunk {
                    recycle_park_buf(&mut self.park_buf_pool, data);
                    return false;
                }
                total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                data.extend_from_slice(self.bulk_slice(chunk));
                off += chunk;
            }
        }

        let entry = ParkedPrefixEntry {
            tokens,
            loop_depth,
            prev2,
            prev1,
            use_t1,
            last_used,
            hits,
            is_system_prefix,
            is_post_decode,
            data,
            hidraft_pages,
        };
        if !insert_host_cache_entry_with_vram(
            &mut self.host_prefix_cache,
            &mut self.host_prefix_bytes,
            self.host_prefix_max_bytes,
            &mut self.park_buf_pool,
            &self.prefix_slots,
            entry,
        ) {
            return false;
        }
        self.host_parks_total = self.host_parks_total.saturating_add(1);
        if evict_vram {
            let _ = self.evict_vram_slot_rpc(slot_idx);
            self.prefix_slots[slot_idx] = None;
        }
        eprintln!(
            "[park] VRAM->DDR5 slot={} tok={} size={:.1}MiB dma={:.1}ms wall={:.1}ms evict={} (ddr5={}/{:.1}MiB)",
            slot_idx,
            saved_pos,
            (total_bytes as f64) / (1024.0 * 1024.0),
            (total_dma_ns as f64) / 1e6,
            t0.elapsed().as_secs_f64() * 1e3,
            evict_vram,
            self.host_prefix_cache.len(),
            (self.host_prefix_bytes as f64) / (1024.0 * 1024.0),
        );
        true
    }

    /// Drain a completed background pre-faulted park buffer into `park_buf_pool` (non-blocking).
    fn drain_prefetched_park_buf(&mut self) {
        if let Some(rx) = &self.park_prefetch_rx {
            match rx.try_recv() {
                Ok(buf) => {
                    self.park_prefetch_rx = None;
                    recycle_park_buf(&mut self.park_buf_pool, buf);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.park_prefetch_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
    }

    /// Keep up to 2 spare park buffers (1 small 24 MiB + 1 large >=64 MiB) pre-faulted
    /// asynchronously off the GPU scheduler thread so both short and deep VRAM->DDR5 parks hit
    /// zero 4 KiB page-fault stalls (`wall ≈ dma`) without trapping oversized DDR5 RSS.
    fn maybe_prefetch_park_buf(&mut self) {
        self.drain_prefetched_park_buf();
        if self.host_prefix_max_bytes < 256 * 1024 * 1024
            || self.park_buf_pool.len() >= PARK_BUF_POOL_MAX
            || self.park_prefetch_rx.is_some()
        {
            return;
        }
        let has_small = self
            .park_buf_pool
            .iter()
            .any(|b| b.capacity() <= PARK_SMALL_MAX_CAP);
        let has_large = self
            .park_buf_pool
            .iter()
            .any(|b| b.capacity() > PARK_SMALL_MAX_CAP);
        let max_spare = (self.host_prefix_max_bytes / 4).min(512 * 1024 * 1024);
        let want = if !has_small {
            PARK_SMALL_SPARE_BYTES
        } else if !has_large {
            self.park_high_water_bytes.clamp(64 * 1024 * 1024, max_spare)
        } else {
            return;
        };
        if self.host_prefix_bytes.saturating_add(want) > self.host_prefix_max_bytes {
            return;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.park_prefetch_rx = Some(rx);
        let _ = std::thread::Builder::new()
            .name("park-prefault".into())
            .spawn(move || {
                let buf = alloc_prefaulted_park_buf(want);
                let _ = tx.send(buf);
            });
    }

    /// Park one idle GDDR7 prefix slot to host DDR5 RAM when occupied VRAM slots exceed
    /// `park_keep_vram` and the oldest candidate has been idle for at least `park_idle_secs`.
    pub fn maybe_park_one_idle_prefix(&mut self) -> bool {
        if self.host_prefix_max_bytes == 0 || self.prefix_slots.is_empty() {
            return false;
        }
        let occupied = self.prefix_slots.iter().filter(|s| s.is_some()).count();
        if occupied <= self.park_keep_vram {
            return false;
        }
        let now = Instant::now();
        let mut best: Option<(usize, (u8, u64))> = None;
        for (idx, slot) in self.prefix_slots.iter().enumerate() {
            let Some(ent) = slot else {
                continue;
            };
            if ent.tokens.len() < HOST_PREFIX_MIN_TOKENS {
                continue;
            }
            let idle_secs = now.saturating_duration_since(ent.last_touch).as_secs();
            if idle_secs < self.park_idle_secs {
                continue;
            }
            // Keep reused shared system/tool prefixes hot in VRAM (arxiv:2612.00909).
            if is_pinned_system_prefix(ent.is_system_prefix, ent.hits, idle_secs as f64) {
                continue;
            }
            let key = (u8::from(ent.hits > 0), ent.last_used);
            if best.is_none_or(|(_, bk)| key < bk) {
                best = Some((idx, key));
            }
        }
        let Some((slot_idx, _)) = best else {
            return false;
        };
        self.park_vram_prefix_slot(slot_idx, true)
    }

    /// Reload parked host-RAM entry `host_idx` into a GDDR7 prefix slot via CE DMA.
    fn promote_host_prefix_to_vram(
        &mut self,
        host_idx: usize,
    ) -> Option<(u32, usize, u32, u32, u64)> {
        if self.prefix_slots.is_empty() || host_idx >= self.host_prefix_cache.len() {
            return None;
        }
        let t0 = Instant::now();
        let entry = self.host_prefix_cache.swap_remove(host_idx);
        self.host_prefix_bytes = self.host_prefix_bytes.saturating_sub(entry.data.len());

        let target_idx = pick_prefix_eviction_slot_with_ddr5(
            &self.prefix_slots,
            &self.host_prefix_cache,
            Instant::now(),
        );
        if self.prefix_slots[target_idx].is_some() {
            let _ = self.park_vram_prefix_slot(target_idx, false);
        }
        self.prefix_slots[target_idx] = None;

        let tok_len = entry.tokens.len();
        let mut bp = PayloadWriter::new();
        bp.u32(target_idx as u32)
            .u32(STEP_MODE_CACHE_IMPORT_BEGIN)
            .u32(tok_len as u32)
            .u32(u32::from(entry.use_t1));
        let bresp = match self.rpc(MsgType::TokenStep, bp.as_slice(), Duration::from_secs(10)) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[park] DDR5->VRAM import begin failed slot={target_idx}: {e}");
                let _ = insert_host_cache_entry_with_vram(
                    &mut self.host_prefix_cache,
                    &mut self.host_prefix_bytes,
                    self.host_prefix_max_bytes,
                    &mut self.park_buf_pool,
                    &self.prefix_slots,
                    entry,
                );
                return None;
            }
        };
        let brp = ReplySlice(bresp.payload_slice());
        if brp.len() < 12 {
            let _ = self.evict_vram_slot_rpc(target_idx);
            let _ = insert_host_cache_entry_with_vram(
                &mut self.host_prefix_cache,
                &mut self.host_prefix_bytes,
                self.host_prefix_max_bytes,
                &mut self.park_buf_pool,
                &self.prefix_slots,
                entry,
            );
            return None;
        }
        let expected_total = brp.u64_at(0) as usize;
        let evicted_mask = brp.u32_at(8);
        for cid in 0..self.prefix_slots.len().min(32) {
            if (evicted_mask & (1u32 << cid)) != 0 {
                self.prefix_slots[cid] = None;
            }
        }
        if expected_total != entry.data.len() {
            let _ = self.evict_vram_slot_rpc(target_idx);
            let _ = insert_host_cache_entry_with_vram(
                &mut self.host_prefix_cache,
                &mut self.host_prefix_bytes,
                self.host_prefix_max_bytes,
                &mut self.park_buf_pool,
                &self.prefix_slots,
                entry,
            );
            return None;
        }

        const IMPORT_PING_PONG_CHUNK: usize = 7 * 1024 * 1024;
        let use_ping_pong = self.len >= BULK_OFFSET + 2 * IMPORT_PING_PONG_CHUNK;
        let chunk_cap = if use_ping_pong {
            IMPORT_PING_PONG_CHUNK
        } else {
            BULK_CHUNK_MAX
        };
        let mut total_dma_ns = 0u64;
        let mut import_ok = true;
        if use_ping_pong {
            // Overlap host `DDR5 -> ivshmem` staging of chunk `k+1` with guest GPU CE DMA of chunk `k`.
            let mut off = 0usize;
            let mut idx = 0usize;
            let mut in_flight: Option<(u64, usize)> = None;
            while off < expected_total {
                let chunk = (expected_total - off).min(chunk_cap);
                let is_final = off + chunk == expected_total;
                let bulk_off = (idx & 1) * IMPORT_PING_PONG_CHUNK;
                self.bulk_mut_at(bulk_off, chunk)
                    .copy_from_slice(&entry.data[off..off + chunk]);
                if let Some((prev_seq, prev_len)) = in_flight.take() {
                    match self.wait_reply(MsgType::TokenStep, prev_seq, Duration::from_secs(30)) {
                        Ok(r) => {
                            let rp = ReplySlice(r.payload_slice());
                            if rp.u32_or(0, 0) as usize != prev_len {
                                import_ok = false;
                                break;
                            }
                            total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                        }
                        Err(e) => {
                            eprintln!("[park] DDR5->VRAM import chunk failed slot={target_idx}: {e}");
                            import_ok = false;
                            break;
                        }
                    }
                }
                let mut cp = PayloadWriter::new();
                cp.u32(target_idx as u32)
                    .u32(STEP_MODE_CACHE_IMPORT_CHUNK)
                    .u64(off as u64)
                    .u32(chunk as u32)
                    .u32(u32::from(is_final))
                    .u32(bulk_off as u32);
                match self.push_req(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                    Ok(seq) => {
                        in_flight = Some((seq, chunk));
                        off += chunk;
                        idx += 1;
                    }
                    Err(e) => {
                        eprintln!("[park] DDR5->VRAM import push failed slot={target_idx}: {e}");
                        import_ok = false;
                        break;
                    }
                }
            }
            if let Some((last_seq, last_len)) = in_flight.take() {
                match self.wait_reply(MsgType::TokenStep, last_seq, Duration::from_secs(30)) {
                    Ok(r) => {
                        let rp = ReplySlice(r.payload_slice());
                        if rp.u32_or(0, 0) as usize != last_len {
                            import_ok = false;
                        } else {
                            total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                        }
                    }
                    Err(e) => {
                        eprintln!("[park] DDR5->VRAM import chunk failed slot={target_idx}: {e}");
                        import_ok = false;
                    }
                }
            }
        } else {
            let mut off = 0usize;
            while off < expected_total {
                let chunk = (expected_total - off).min(chunk_cap);
                let is_final = off + chunk == expected_total;
                self.bulk_mut(chunk).copy_from_slice(&entry.data[off..off + chunk]);
                let mut cp = PayloadWriter::new();
                cp.u32(target_idx as u32)
                    .u32(STEP_MODE_CACHE_IMPORT_CHUNK)
                    .u64(off as u64)
                    .u32(chunk as u32)
                    .u32(u32::from(is_final));
                let resp = match self.rpc(MsgType::TokenStep, cp.as_slice(), Duration::from_secs(30)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("[park] DDR5->VRAM import chunk failed slot={target_idx}: {e}");
                        import_ok = false;
                        break;
                    }
                };
                let rp = ReplySlice(resp.payload_slice());
                if rp.u32_or(0, 0) as usize != chunk {
                    import_ok = false;
                    break;
                }
                total_dma_ns = total_dma_ns.saturating_add(rp.u64_or(4, 0));
                off += chunk;
            }
        }
        if !import_ok {
            let _ = self.evict_vram_slot_rpc(target_idx);
            let _ = insert_host_cache_entry_with_vram(
                &mut self.host_prefix_cache,
                &mut self.host_prefix_bytes,
                self.host_prefix_max_bytes,
                &mut self.park_buf_pool,
                &self.prefix_slots,
                entry,
            );
            return None;
        }

        let p2 = entry.prev2;
        let p1 = entry.prev1;
        let size_bytes = entry.data.len();
        self.prefix_clock = self.prefix_clock.wrapping_add(1);
        self.prefix_slots[target_idx] = Some(PrefixEntry {
            tokens: entry.tokens.clone(),
            loop_depth: entry.loop_depth,
            prev2: p2,
            prev1: p1,
            last_used: self.prefix_clock,
            hits: entry.hits,
            last_touch: Instant::now(),
            is_system_prefix: entry.is_system_prefix,
            is_post_decode: entry.is_post_decode,
            hidraft_pages: entry.hidraft_pages.clone(),
        });
        // Keep a clean read-only mirror in DDR5 so future VRAM evictions of this prefix
        // skip the VRAM->DDR5 export (zero-copy eviction).
        let mut mirror = entry;
        mirror.last_used = self.prefix_clock;
        mirror.hits = mirror.hits.saturating_add(1);
        let _ = insert_host_cache_entry_with_vram(
            &mut self.host_prefix_cache,
            &mut self.host_prefix_bytes,
            self.host_prefix_max_bytes,
            &mut self.park_buf_pool,
            &self.prefix_slots,
            mirror,
        );
        self.host_reloads_total = self.host_reloads_total.saturating_add(1);
        let wall_ns = t0.elapsed().as_nanos() as u64;
        eprintln!(
            "[park] DDR5->VRAM slot={} tok={} size={:.1}MiB dma={:.1}ms wall={:.1}ms (ddr5={}/{:.1}MiB)",
            target_idx,
            tok_len,
            (size_bytes as f64) / (1024.0 * 1024.0),
            (total_dma_ns as f64) / 1e6,
            (wall_ns as f64) / 1e6,
            self.host_prefix_cache.len(),
            (self.host_prefix_bytes as f64) / (1024.0 * 1024.0),
        );
        Some((target_idx as u32, tok_len, p2, p1, wall_ns))
    }

    /// Find the longest strict prefix match across hot GDDR7 slots and parked host DDR5 RAM.
    /// If DDR5 holds a strictly longer prefix match, transparently reloads it into GDDR7 and
    /// returns `(vram_slot_id, hit_len, prev2, prev1, promote_ns)`.
    pub fn find_or_promote_prefix_match(
        &mut self,
        tokens: &[u32],
        loop_depth: u32,
        max_len: usize,
    ) -> Option<(u32, usize, u32, u32, u64)> {
        let vram_best = self.find_prefix_match(tokens, loop_depth, max_len);
        let vram_len = vram_best.map_or(0, |b| b.1);
        if let Some((host_idx, _)) =
            find_best_host_prefix_match(&self.host_prefix_cache, tokens, loop_depth, max_len, vram_len)
            && let Some(promoted) = self.promote_host_prefix_to_vram(host_idx)
        {
            return Some(promoted);
        }
        vram_best.map(|(idx, len, p2, p1)| (idx, len, p2, p1, 0))
    }

    /// Emit a compact `[prefix-miss]` line (token indices and token IDs only, no user text)
    /// whenever a request leaves >= `PREFIX_MISS_DIAG_MIN_UNCACHED` uncached tokens so we can
    /// separate client mid-prompt mutations from cache eviction or tail-checkpoint divergence.
    pub fn log_prefix_miss_diag(&self, tokens: &[u32], loop_depth: u32, matched_len: usize) {
        let uncached = tokens.len().saturating_sub(matched_len);
        if uncached < PREFIX_MISS_DIAG_MIN_UNCACHED {
            return;
        }
        let vram_used = self.prefix_slots.iter().filter(|s| s.is_some()).count();
        let ddr5_mib = (self.host_prefix_bytes as f64) / (1024.0 * 1024.0);
        if let Some(d) =
            find_best_prefix_lcp(&self.prefix_slots, &self.host_prefix_cache, tokens, loop_depth)
        {
            let src = if d.in_ddr5 { "ddr5" } else { "vram" };
            let kind = if d.is_post_decode { "post" } else { "pre" };
            let tin = d.tok_in.map_or(-1i64, i64::from);
            let tca = d.tok_cache.map_or(-1i64, i64::from);
            eprintln!(
                "[prefix-miss] prompt={} matched={} uncached={} best_lcp={}/{} ({},{}) diff_at={} tok_in={} tok_cache={} vram={} ddr5={}/{:.0}MiB",
                tokens.len(),
                matched_len,
                uncached,
                d.lcp,
                d.entry_len,
                src,
                kind,
                d.lcp,
                tin,
                tca,
                vram_used,
                self.host_prefix_cache.len(),
                ddr5_mib,
            );
        } else {
            eprintln!(
                "[prefix-miss] prompt={} matched={} uncached={} best_lcp=none vram={} ddr5={}/{:.0}MiB",
                tokens.len(),
                matched_len,
                uncached,
                vram_used,
                self.host_prefix_cache.len(),
                ddr5_mib,
            );
        }
    }

    pub fn reset_active_slot(
        &mut self,
        slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(), String> {
        let mut p = PayloadWriter::new();
        p.u32(slot_id)
            .u32(STEP_MODE_SLOT_RESET)
            .f32(sampling.temperature)
            .u64(seed)
            .u32(loop_depth)
            .sampling_extra(sampling);
        let _ = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(10))?;
        let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] = 0;
        self.hidraft_slots[sid].clear();
        Ok(())
    }

    pub fn restore_prefix_to_slot(
        &mut self,
        active_slot_id: u32,
        cache_slot_id: u32,
        sampling: SamplingParams,
        seed: u64,
        loop_depth: u32,
    ) -> Result<(usize, u64), String> {
        let mut p = PayloadWriter::new();
        p.u32(active_slot_id)
            .u32(STEP_MODE_SLOT_CACHE_RESTORE)
            .u32(cache_slot_id)
            .f32(sampling.temperature)
            .u64(seed)
            .u32(loop_depth)
            .sampling_extra(sampling);
        let resp = match self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(30)) {
            Ok(r) => r,
            Err(e) => {
                if let Some(slot) = self.prefix_slots.get_mut(cache_slot_id as usize) {
                    *slot = None;
                }
                return Err(e);
            }
        };
        let rp = ReplySlice(resp.payload_slice());
        if rp.len() < 12 {
            return Err("truncated SlotCacheRestore reply".into());
        }
        let restored_pos = rp.u32_at(0) as usize;
        let dma_ns = rp.u64_at(4);
        self.touch_prefix_slot(cache_slot_id as usize, true);
        let sid = (active_slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] = restored_pos;
        if let Some(Some(ent)) = self.prefix_slots.get(cache_slot_id as usize) {
            let pages = ent.hidraft_pages.clone();
            self.hidraft_slots[sid].restore_from(&pages);
        } else {
            self.hidraft_slots[sid].clear();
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

    /// Execute one Tensor Core `pf_large` chunk (`<= pf_cap` tokens) directly on active slot `slot_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_slot_pf_large(
        &mut self,
        model: &MappedModel,
        slot_id: u32,
        tokens: &[u32],
        eos_id: u32,
        mut prev2: u32,
        mut prev1: u32,
        skip_df: bool,
    ) -> Result<(u64, u32, u32), String> {
        let pair_bytes = model.pair_bytes();
        let batch_max = BULK_CHUNK_MAX / pair_bytes;
        let chunk = tokens.len();
        let mut staged = 0usize;
        while staged < chunk {
            let sub = (chunk - staged).min(batch_max);
            let triples = collect_ple_triples(
                &tokens[staged..staged + sub],
                eos_id,
                &mut prev2,
                &mut prev1,
            );
            {
                let bulk = self.bulk_mut(sub * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut sp = PayloadWriter::new();
            sp.u32(sub as u32)
                .u32(STEP_MODE_PF_STAGE)
                .u32(staged as u32);
            let _ = self.rpc(MsgType::TokenStep, sp.as_slice(), Duration::from_secs(30))?;
            staged += sub;
        }
        let mut ep = PayloadWriter::new();
        ep.u32(chunk as u32)
            .u32(STEP_MODE_PF_EXEC)
            .u32(u32::from(skip_df))
            .u32(slot_id);
        let resp = self.rpc(MsgType::TokenStep, ep.as_slice(), Duration::from_secs(120))?;
        let gpu_ns = ReplySlice(resp.payload_slice()).u64_or(0, 0);
        let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
        self.slot_pos[sid] += chunk;
        if !skip_df && self.hidraft_enabled && model.has_dflash2() {
            self.hidraft_archive_completed(model, sid);
        }
        Ok((gpu_ns, prev2, prev1))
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
        let pair_bytes = model.pair_bytes();
        let batch_max = (4 * 1024 * 1024) / pair_bytes;
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;
        let mut i = 0usize;
        while i < tokens.len() {
            let n = (tokens.len() - i).min(batch_max);
            let is_last = want_sample_last && (i + n == tokens.len());
            let triples = collect_ple_triples(&tokens[i..i + n], eos_id, &mut prev2, &mut prev1);
            {
                let bulk = self.bulk_mut(n * pair_bytes);
                model.fill_token_pairs_par(&triples, bulk);
            }
            let mut p = PayloadWriter::new();
            p.u32(n as u32)
                .u32(STEP_MODE_SLOT_PREFILL)
                .u32(slot_id)
                .u32(u32::from(is_last));
            let resp = self.rpc(MsgType::TokenStep, p.as_slice(), Duration::from_secs(120))?;
            let rp = ReplySlice(resp.payload_slice());
            if rp.len() >= 12 {
                sampled = rp.u32_at(0);
                total_gpu_ns = total_gpu_ns.saturating_add(rp.u64_at(4));
            }
            let sid = (slot_id as usize).min(MAX_BATCH_SLOTS - 1);
            self.slot_pos[sid] += n;
            if self.hidraft_enabled && model.has_dflash2() && self.slot_pos[sid] >= DF2_WINDOW as usize {
                self.hidraft_archive_completed(model, sid);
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
    fn hidraft_archive_completed(&mut self, model: &MappedModel, sid: usize) {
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

/// Protected prefix slots idle longer than this (30 min) drop back to the probation tier
/// so dead sessions cannot pin GDDR7 slots indefinitely.
const PREFIX_PROTECTED_STALE_SECS: f64 = 1800.0;

/// Reused shared system/tool prefixes stay pinned above single-session tails for up to 4 hours
/// (arxiv:2612.00909: keeping the shared prefix out of eviction costs zero extra memory per
/// session and prevents tool-documentation loss / cold prefill across sessions).
const PREFIX_SYSTEM_PIN_STALE_SECS: f64 = 14_400.0;

#[inline]
fn is_pinned_system_prefix(is_system_prefix: bool, hits: u64, idle_secs: f64) -> bool {
    is_system_prefix && hits >= 1 && idle_secs < PREFIX_SYSTEM_PIN_STALE_SECS
}

/// Select which prefix-cache slot to fill or evict (arxiv:2609.28870 + arxiv:2612.00909).
///
/// 1. Any empty slot (`None`) is returned immediately.
/// 2. Three-tier quick demotion + shared-prefix pinning:
///    - Tier 0 (probation): one-hit (`hits == 0`) or stale slots (`idle >= 30 min`, or `>= 4 h`
///      for shared system prefixes).
///    - Tier 1 (active session): reused single-session prefixes (`hits > 0 && idle < 30 min`).
///    - Tier 2 (pinned shared system prefix): reused system+tools boundary checkpoints
///      (`is_system_prefix && hits >= 1 && idle < 4 h`), never evicted ahead of Tier 0/1.
/// 3. Within a tier, eviction minimizes compute-aware reuse value:
///    `score = (1 + hits) * tokens * (1 + tokens / 16384.0) / idle_secs`,
///    weighting deeper prefixes super-linearly to reflect attention prefill cost.
#[cfg(test)]
fn pick_prefix_eviction_slot(slots: &[Option<PrefixEntry>], now: Instant) -> usize {
    pick_prefix_eviction_slot_with_ddr5(slots, &[], now)
}

/// Premix-aware VRAM prefix eviction (arXiv:2609.28870 + arXiv:2612.00909 + arXiv:2612.17776):
/// - Discounts non-system VRAM ancestors that are shadowed by a live strict descendant in VRAM
///   (value dependency: requests resume from the descendant, not the ancestor).
/// - Prefers evicting slots already mirrored in DDR5 (zero-copy eviction avoids synchronous
///   VRAM->DDR5 export stalls on the TTFT critical path).
fn pick_prefix_eviction_slot_with_ddr5(
    slots: &[Option<PrefixEntry>],
    ddr5_cache: &[ParkedPrefixEntry],
    now: Instant,
) -> usize {
    let mut target_idx = 0usize;
    let mut best_tier = u8::MAX;
    let mut best_score = f64::INFINITY;
    let mut best_lru = u64::MAX;
    for (idx, slot) in slots.iter().enumerate() {
        let Some(ent) = slot else {
            return idx;
        };
        let idle_secs = now.saturating_duration_since(ent.last_touch).as_secs_f64().max(1.0);
        let tier = if is_pinned_system_prefix(ent.is_system_prefix, ent.hits, idle_secs) {
            2u8
        } else if ent.hits > 0 && idle_secs < PREFIX_PROTECTED_STALE_SECS {
            1u8
        } else {
            0u8
        };
        let tok = ent.tokens.len() as f64;
        let mut depth_cost = tok * (1.0 + tok / 16384.0);
        if !ent.is_system_prefix {
            let shadowed_in_vram = slots.iter().enumerate().any(|(other_idx, other_slot)| {
                other_idx != idx
                    && other_slot.as_ref().is_some_and(|other| {
                        other.loop_depth == ent.loop_depth
                            && (!other.is_post_decode || ent.is_post_decode)
                            && other.tokens.len() > ent.tokens.len()
                            && other.tokens.starts_with(&ent.tokens)
                    })
            });
            if shadowed_in_vram {
                depth_cost *= 0.25;
            }
        }
        let has_ddr5_mirror = ddr5_cache
            .iter()
            .any(|d| d.loop_depth == ent.loop_depth && d.tokens == ent.tokens);
        let mirror_factor = if has_ddr5_mirror { 0.5 } else { 1.0 };
        let score = ((1u64.saturating_add(ent.hits)) as f64) * depth_cost * mirror_factor / idle_secs;
        let is_better = tier < best_tier
            || (tier == best_tier
                && (score < best_score || (score == best_score && ent.last_used < best_lru)));
        if is_better {
            best_tier = tier;
            best_score = score;
            best_lru = ent.last_used;
            target_idx = idx;
        }
    }
    target_idx
}

/// Premix (arXiv:2612.17776 Alg. 1): net TTFT saved (ms) by promoting a DDR5 prefix of
/// `host_len` tokens (`data_bytes`) over an existing `vram_len` hit instead of prefilling the delta.
fn host_promotion_net_gain_ms(vram_len: usize, host_len: usize, data_bytes: usize) -> f64 {
    let delta_tok = host_len.saturating_sub(vram_len);
    if delta_tok == 0 {
        return -1.0;
    }
    let prefill_saved_ms = (delta_tok as f64) * (1.0 + (host_len as f64) / 32_768.0) / 8.0;
    let fixed_ms = if data_bytes >= 1024 * 1024 { 6.0 } else { 0.0 };
    let dma_ms = fixed_ms + (data_bytes as f64) / (2.5 * 1024.0 * 1024.0);
    prefill_saved_ms - dma_ms
}

/// Find the best strict prefix match in the host DDR5 pool strictly exceeding `min_len` whose
/// incremental prefill savings exceed the estimated CE DMA reload cost (Premix Alg. 1).
fn find_best_host_prefix_match(
    cache: &[ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
    max_len: usize,
    min_len: usize,
) -> Option<(usize, usize)> {
    let limit = tokens.len().min(max_len);
    let mut best: Option<(usize, usize, f64)> = None;
    for (idx, ent) in cache.iter().enumerate() {
        let clen = ent.tokens.len();
        if ent.loop_depth == loop_depth
            && clen > min_len
            && clen < limit
            && tokens[..clen] == ent.tokens[..clen]
        {
            let net_gain_ms = host_promotion_net_gain_ms(min_len, clen, ent.data.len());
            if min_len > 0 && net_gain_ms <= 0.0 {
                continue;
            }
            let better = match best {
                None => true,
                Some((_, blen, bgain)) => {
                    net_gain_ms > bgain || ((net_gain_ms - bgain).abs() < 1e-6 && clen > blen)
                }
            };
            if better {
                best = Some((idx, clen, net_gain_ms));
            }
        }
    }
    best.map(|(idx, len, _)| (idx, len))
}

fn find_best_prefix_lcp(
    vram_slots: &[Option<PrefixEntry>],
    ddr5_cache: &[ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
) -> Option<PrefixLcpDiag> {
    let mut best: Option<PrefixLcpDiag> = None;
    let mut consider = |ent_toks: &[u32], in_ddr5: bool, is_post_decode: bool| {
        let lcp = tokens
            .iter()
            .zip(ent_toks.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let cand = PrefixLcpDiag {
            lcp,
            entry_len: ent_toks.len(),
            in_ddr5,
            is_post_decode,
            tok_in: tokens.get(lcp).copied(),
            tok_cache: ent_toks.get(lcp).copied(),
        };
        let better = match best {
            None => true,
            Some(cur) => {
                cand.lcp > cur.lcp
                    || (cand.lcp == cur.lcp && cand.entry_len < cur.entry_len)
            }
        };
        if better {
            best = Some(cand);
        }
    };
    for ent in vram_slots.iter().flatten() {
        if ent.loop_depth == loop_depth {
            consider(&ent.tokens, false, ent.is_post_decode);
        }
    }
    for ent in ddr5_cache {
        if ent.loop_depth == loop_depth {
            consider(&ent.tokens, true, ent.is_post_decode);
        }
    }
    best
}

/// Find the longest single-use non-system linear ancestor in VRAM that belongs to the same long
/// session (`len >= PREFIX_INPLACE_MIN_TOKENS`, `hits <= 1`, delta `<= PREFIX_SUPERSEDE_MAX_DELTA`).
/// Updating this slot in-place avoids spilling obsolete earlier turns to DDR5.
/// Post-decode completions (`is_post_decode == true`) never supersede pre-decode checkpoints so
/// clients that strip thinking tokens still hit the clean `prompt - 1` checkpoint on the next turn.
fn find_vram_linear_ancestor(
    slots: &[Option<PrefixEntry>],
    tokens: &[u32],
    loop_depth: u32,
    is_post_decode: bool,
) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    for (idx, slot) in slots.iter().enumerate() {
        let Some(ent) = slot else {
            continue;
        };
        if is_post_decode && !ent.is_post_decode {
            continue;
        }
        let clen = ent.tokens.len();
        if ent.loop_depth == loop_depth
            && !ent.is_system_prefix
            && clen >= PREFIX_INPLACE_MIN_TOKENS
            && ent.hits <= 1
            && tokens.len() > clen
            && tokens.len() - clen <= PREFIX_SUPERSEDE_MAX_DELTA
            && tokens.starts_with(&ent.tokens)
            && best.is_none_or(|(_, blen)| clen > blen)
        {
            best = Some((idx, clen));
        }
    }
    best.map(|(idx, _)| idx)
}

/// Check whether a VRAM prefix is already backed by a clean DDR5 mirror (refreshing its
/// recency/hits/pin metadata in place) or superseded by a strictly fresher linear descendant
/// of a single-use non-system turn. A post-decode DDR5 entry never covers a pre-decode VRAM entry.
fn refresh_ddr5_mirror_or_covered(
    cache: &mut [ParkedPrefixEntry],
    tokens: &[u32],
    loop_depth: u32,
    last_used: u64,
    hits: u64,
    is_system_prefix: bool,
    is_post_decode: bool,
) -> bool {
    if let Some(mirror) = cache
        .iter_mut()
        .find(|e| e.loop_depth == loop_depth && e.tokens.as_slice() == tokens)
    {
        mirror.last_used = mirror.last_used.max(last_used);
        mirror.hits = mirror.hits.max(hits);
        mirror.is_system_prefix |= is_system_prefix;
        mirror.is_post_decode &= is_post_decode;
        return true;
    }
    hits == 0
        && !is_system_prefix
        && cache.iter().any(|e| {
            e.loop_depth == loop_depth
                && (is_post_decode || !e.is_post_decode)
                && e.tokens.len() > tokens.len()
                && e.tokens.len() - tokens.len() <= PREFIX_SUPERSEDE_MAX_DELTA
                && e.tokens.starts_with(tokens)
        })
}

/// Returns true only when Linux `/sys/kernel/mm/transparent_hugepage/defrag` is non-blocking
/// (`[never]` or `[defer]`). On default `[madvise]` / `[defer+madvise]` / `[always]` hosts
/// with large model page cache, `MADV_HUGEPAGE` triggers synchronous direct memory compaction
/// inside page faults (+100–200 ms stalls per park buffer).
fn parse_thp_defrag_nonblocking(defrag_line: &str) -> bool {
    defrag_line.contains("[never]") || defrag_line.contains("[defer]")
}

#[cfg(target_os = "linux")]
fn thp_madvise_is_nonblocking() -> bool {
    static SAFE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SAFE.get_or_init(|| {
        std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/defrag")
            .map(|s| parse_thp_defrag_nonblocking(&s))
            .unwrap_or(false)
    })
}

/// Hint Linux Transparent Huge Pages (`MADV_HUGEPAGE`, 2 MiB faults instead of 4 KiB) on fresh
/// multi-megabyte park buffers only when THP defrag is non-blocking (`defer` or `never`).
#[cfg(target_os = "linux")]
fn hint_hugepage_buf(buf: &mut Vec<u8>) {
    const THP_MIN_BYTES: usize = 2 * 1024 * 1024;
    let cap = buf.capacity();
    if cap < THP_MIN_BYTES || !thp_madvise_is_nonblocking() {
        return;
    }
    let base = buf.as_mut_ptr() as usize;
    let start = (base + 4095) & !4095;
    let end = (base + cap) & !4095;
    if end > start {
        // SAFETY: `start..end` is page-aligned and lies strictly within `buf`'s live allocation.
        // `MADV_HUGEPAGE` is an advisory hint only.
        unsafe {
            let _ = libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_HUGEPAGE);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn hint_hugepage_buf(_buf: &mut Vec<u8>) {}

/// Allocate a `need`-byte park buffer and pre-fault every 4 KiB page (1 byte per page, safe Rust)
/// so subsequent `extend_from_slice` on the GPU scheduler thread incurs zero page-fault stalls.
fn alloc_prefaulted_park_buf(need: usize) -> Vec<u8> {
    let mut buf = Vec::with_capacity(need);
    hint_hugepage_buf(&mut buf);
    for page in buf.spare_capacity_mut().chunks_mut(4096) {
        page[0].write(0);
    }
    buf
}

/// Recycle a parked DDR5 buffer into the warm pool (preserving 1 small <=32 MiB and 1 large
/// >32 MiB pre-faulted buffer up to `PARK_BUF_POOL_MAX`) so subsequent parks skip page faults.
fn recycle_park_buf(pool: &mut Vec<Vec<u8>>, mut buf: Vec<u8>) {
    if buf.capacity() < 4 * 1024 * 1024 {
        return;
    }
    buf.clear();
    pool.push(buf);
    while pool.len() > PARK_BUF_POOL_MAX {
        // Keep one small (<=32 MiB) and one large (>32 MiB) buffer when both classes exist;
        // drop duplicates within the same size class by keeping the larger capacity in that class.
        let smalls: Vec<(usize, usize)> = pool
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() <= PARK_SMALL_MAX_CAP)
            .map(|(i, b)| (i, b.capacity()))
            .collect();
        let drop_idx = if smalls.len() > 1 {
            smalls.iter().min_by_key(|(_, c)| *c).map(|(i, _)| *i)
        } else {
            let larges: Vec<(usize, usize)> = pool
                .iter()
                .enumerate()
                .filter(|(_, b)| b.capacity() > PARK_SMALL_MAX_CAP)
                .map(|(i, b)| (i, b.capacity()))
                .collect();
            if larges.len() > 1 {
                larges.iter().min_by_key(|(_, c)| *c).map(|(i, _)| *i)
            } else {
                pool.iter().enumerate().min_by_key(|(_, b)| b.capacity()).map(|(i, _)| i)
            }
        };
        if let Some(i) = drop_idx {
            pool.swap_remove(i);
        } else {
            break;
        }
    }
}

/// Borrow a pre-faulted buffer from `pool`, refusing grossly oversized buffers (`cap > max(2*need, 32 MiB)`)
/// so tiny 16–24 MiB parks never trap 128–256 MiB spare allocations in host DDR5 RSS.
fn take_park_buf(pool: &mut Vec<Vec<u8>>, need: usize) -> Vec<u8> {
    let max_cap = need.saturating_mul(2).max(PARK_SMALL_MAX_CAP);
    let picked = pool
        .iter()
        .enumerate()
        .filter(|(_, b)| b.capacity() >= need && b.capacity() <= max_cap)
        .min_by_key(|(_, b)| b.capacity())
        .or_else(|| {
            pool.iter()
                .enumerate()
                .filter(|(_, b)| b.capacity() < need)
                .max_by_key(|(_, b)| b.capacity())
        })
        .map(|(i, _)| i);
    if let Some(i) = picked {
        let mut buf = pool.swap_remove(i);
        buf.clear();
        if buf.capacity() < need {
            buf.reserve(need - buf.capacity());
            hint_hugepage_buf(&mut buf);
        }
        buf
    } else {
        let mut buf = Vec::with_capacity(need);
        hint_hugepage_buf(&mut buf);
        buf
    }
}

#[cfg(test)]
fn insert_host_cache_entry(
    cache: &mut Vec<ParkedPrefixEntry>,
    used_bytes: &mut usize,
    max_bytes: usize,
    pool: &mut Vec<Vec<u8>>,
    entry: ParkedPrefixEntry,
) -> bool {
    insert_host_cache_entry_with_vram(cache, used_bytes, max_bytes, pool, &[], entry)
}

/// Insert `entry` into the host DDR5 pool, superseding any single-use non-system linear ancestor
/// from the same session and applying Premix tiered Landlord eviction (arXiv:2612.17776 §4.2, §6.3):
/// - Tier 0: clean DDR5 mirrors whose exact prefix is still resident in VRAM (0 recompute loss).
/// - Tier 1: DDR5-only probation (`hits == 0`).
/// - Tier 2: DDR5-only active sessions (`hits > 0`).
/// - Tier 3: DDR5-only pinned shared system prefixes (`is_system_prefix && hits >= 1`).
/// Within each DDR5-only tier, evicts the lowest marginal recompute value per byte (aged by recency).
fn insert_host_cache_entry_with_vram(
    cache: &mut Vec<ParkedPrefixEntry>,
    used_bytes: &mut usize,
    max_bytes: usize,
    pool: &mut Vec<Vec<u8>>,
    vram_slots: &[Option<PrefixEntry>],
    entry: ParkedPrefixEntry,
) -> bool {
    let need = entry.data.len();
    if need == 0 || need > max_bytes {
        recycle_park_buf(pool, entry.data);
        return false;
    }
    let mut i = 0usize;
    while i < cache.len() {
        let e = &cache[i];
        let is_linear_ancestor = e.loop_depth == entry.loop_depth
            && !e.is_system_prefix
            && (!entry.is_post_decode || e.is_post_decode)
            && e.hits <= 1
            && entry.tokens.len() > e.tokens.len()
            && entry.tokens.len() - e.tokens.len() <= PREFIX_SUPERSEDE_MAX_DELTA
            && entry.tokens.starts_with(&e.tokens);
        if is_linear_ancestor {
            let removed = cache.swap_remove(i);
            *used_bytes = used_bytes.saturating_sub(removed.data.len());
            recycle_park_buf(pool, removed.data);
        } else {
            i += 1;
        }
    }
    while used_bytes.saturating_add(need) > max_bytes {
        let max_clock = cache.iter().map(|e| e.last_used).max().unwrap_or(0);
        let mut victim_idx: Option<usize> = None;
        let mut best_tier = u8::MAX;
        let mut best_score = f64::INFINITY;
        let mut best_lru = u64::MAX;

        for (idx, e) in cache.iter().enumerate() {
            let is_vram_mirrored = vram_slots
                .iter()
                .flatten()
                .any(|v| v.loop_depth == e.loop_depth && v.tokens == e.tokens);
            let is_sys = e.is_system_prefix && e.hits >= 1;
            let tier = if is_vram_mirrored {
                0u8
            } else if is_sys {
                3u8
            } else if e.hits > 0 {
                2u8
            } else {
                1u8
            };
            let score = if is_vram_mirrored {
                if is_sys { 1.0 } else { 0.0 }
            } else {
                let mut anc_len = 0usize;
                for (oidx, other) in cache.iter().enumerate() {
                    if oidx != idx
                        && other.loop_depth == e.loop_depth
                        && (!e.is_post_decode || other.is_post_decode)
                        && other.tokens.len() < e.tokens.len()
                        && e.tokens.starts_with(&other.tokens)
                    {
                        anc_len = anc_len.max(other.tokens.len());
                    }
                }
                for v in vram_slots.iter().flatten() {
                    if v.loop_depth == e.loop_depth
                        && (!e.is_post_decode || v.is_post_decode)
                        && v.tokens.len() < e.tokens.len()
                        && e.tokens.starts_with(&v.tokens)
                    {
                        anc_len = anc_len.max(v.tokens.len());
                    }
                }
                let marginal_tok = e.tokens.len().saturating_sub(anc_len).max(1) as f64;
                let depth_cost = marginal_tok * (1.0 + (e.tokens.len() as f64) / 16_384.0);
                let age = max_clock.saturating_sub(e.last_used) as f64;
                ((1u64.saturating_add(e.hits)) as f64) * depth_cost
                    / ((e.data.len().max(1) as f64) * (1.0 + age / 16.0))
            };
            let is_better = tier < best_tier
                || (tier == best_tier
                    && (score < best_score || (score == best_score && e.last_used < best_lru)));
            if is_better {
                best_tier = tier;
                best_score = score;
                best_lru = e.last_used;
                victim_idx = Some(idx);
            }
        }
        let Some(victim) = victim_idx else {
            break;
        };
        let removed = cache.swap_remove(victim);
        *used_bytes = used_bytes.saturating_sub(removed.data.len());
        recycle_park_buf(pool, removed.data);
    }
    *used_bytes = used_bytes.saturating_add(need);
    cache.push(entry);
    true
}

#[cfg(test)]
mod prefix_eviction_tests {
    use super::*;

    fn mk_entry(tokens: usize, hits: u64, last_used: u64, idle_secs: u64, now: Instant) -> Option<PrefixEntry> {
        Some(PrefixEntry {
            tokens: vec![1u32; tokens],
            loop_depth: 2,
            prev2: 0,
            prev1: 0,
            last_used,
            hits,
            last_touch: now - Duration::from_secs(idle_secs),
            is_system_prefix: false,
            is_post_decode: false,
            hidraft_pages: Vec::new(),
        })
    }

    #[test]
    fn pinned_shared_system_prefix_survives_deep_session_in_vram() {
        let now = Instant::now();
        let mut sys = mk_entry(2_007, 1, 5, 60, now);
        sys.as_mut().unwrap().is_system_prefix = true;
        let deep_session = mk_entry(34_490, 2, 20, 10, now);
        let slots = vec![sys, deep_session];
        // Reused shared system prompt (Tier 2) must survive a much longer single-session tail (Tier 1).
        assert_eq!(pick_prefix_eviction_slot(&slots, now), 1);

        // One-off un-reused system prompt (hits=0) stays in Tier 0 probation and evicts first.
        let mut one_off_sys = mk_entry(2_007, 0, 25, 1, now);
        one_off_sys.as_mut().unwrap().is_system_prefix = true;
        let slots2 = vec![one_off_sys, mk_entry(8_000, 1, 10, 30, now)];
        assert_eq!(pick_prefix_eviction_slot(&slots2, now), 0);
    }

    #[test]
    fn quick_demotion_evicts_fresh_one_hit_before_active_agent() {
        let now = Instant::now();
        let slots = vec![
            // Active multi-turn agent paused 30s between tool calls (hits=5, 16k tokens).
            mk_entry(16_000, 5, 10, 30, now),
            // Brand-new single-turn one-hit prompt (hits=0, 8k tokens, idle=1s).
            mk_entry(8_000, 0, 11, 1, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now), 1);
    }

    #[test]
    fn stale_protected_session_yields_to_active_reused_session() {
        let now = Instant::now();
        let slots = vec![
            // Dead session from 45 min ago (stale > 30 min -> demoted to probation).
            mk_entry(32_000, 12, 1, 2700, now),
            // Active session with fewer hits but touched 20s ago.
            mk_entry(8_000, 2, 20, 20, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now), 0);
    }

    #[test]
    fn depth_weighting_protects_expensive_deep_prefix_within_same_tier() {
        let now = Instant::now();
        let slots = vec![
            mk_entry(32_768, 2, 10, 15, now),
            mk_entry(4_096, 2, 11, 15, now),
        ];
        assert_eq!(pick_prefix_eviction_slot(&slots, now), 1);
    }

    #[test]
    fn replay_mixed_agent_and_one_hit_workload_beats_plain_lru() {
        // Offline trace replay on 16 prefix slots (matching gpu02 chaOS Ring-0):
        // 4 active multi-turn Hermes agent sessions (32k-64k tokens, turning every 25s)
        // interleaved with a steady stream of one-hit single-turn prompts (2k-8k tokens, every 2s).
        #[derive(Clone)]
        struct Req {
            key: u32,
            tokens: usize,
            t_sec: u64,
        }
        let mut trace = Vec::new();
        let mut one_hit_id = 1000u32;
        for step in 0..240u64 {
            let t = step * 2;
            // Every 12s, one of the 4 active long-context agents takes a turn (48s cadence per agent),
            // interleaved with 20 one-hit single-turn calls per cycle (overflowing the 16-slot LRU window).
            if step % 6 == 0 {
                let agent = ((step / 6) % 4) as u32;
                let tok = 32_768 + (agent as usize) * 8_192;
                trace.push(Req { key: agent, tokens: tok, t_sec: t });
            } else {
                // Single-turn one-hit call (never reused).
                let tok = 2_048 + ((step as usize % 4) * 2_048);
                trace.push(Req { key: one_hit_id, tokens: tok, t_sec: t });
                one_hit_id += 1;
            }
        }

        let base = Instant::now() - Duration::from_secs(10_000);
        let run_sim = |use_smart: bool| -> (usize, usize) {
            let mut slots: Vec<Option<PrefixEntry>> = vec![None; 16];
            let mut clock = 0u64;
            let mut agent_hits = 0usize;
            let mut tokens_saved = 0usize;
            for req in &trace {
                let now = base + Duration::from_secs(req.t_sec);
                if let Some(pos) = slots.iter().position(|s| {
                    s.as_ref().is_some_and(|e| e.prev1 == req.key)
                }) {
                    clock += 1;
                    let ent = slots[pos].as_mut().unwrap();
                    ent.hits += 1;
                    ent.last_used = clock;
                    ent.last_touch = now;
                    agent_hits += 1;
                    tokens_saved += req.tokens;
                    continue;
                }
                let victim = if use_smart {
                    pick_prefix_eviction_slot(&slots, now)
                } else {
                    slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.as_ref().map_or(0, |e| e.last_used))
                        .map(|(i, _)| i)
                        .unwrap()
                };
                clock += 1;
                slots[victim] = Some(PrefixEntry {
                    tokens: vec![1u32; req.tokens],
                    loop_depth: 2,
                    prev2: 0,
                    prev1: req.key,
                    last_used: clock,
                    hits: 0,
                    last_touch: now,
                    is_system_prefix: false,
                    is_post_decode: false,
                    hidraft_pages: Vec::new(),
                });
            }
            (agent_hits, tokens_saved)
        };

        let (lru_hits, lru_saved) = run_sim(false);
        let (smart_hits, smart_saved) = run_sim(true);
        eprintln!(
            "REPLAY_RESULT: plain_lru hits={lru_hits} saved_tok={lru_saved} | smart hits={smart_hits} saved_tok={smart_saved}"
        );
        // After warm-up (4 agent cold starts out of 40 agent turns = 36 possible hits),
        // quick-demotion + depth-weighting must preserve active agent prefixes
        // while plain LRU thrashes under the 20-request one-hit burst.
        assert!(smart_hits >= 32, "expected >=32 smart hits, got {smart_hits}");
        assert!(smart_hits > lru_hits, "expected smart ({smart_hits}) > plain LRU ({lru_hits})");
        assert!(smart_saved > lru_saved);
    }

    #[test]
    fn host_ddr5_cache_evicts_probation_lru_and_picks_strictly_longer_match() {
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        let max_bytes = 250usize;

        let mk = |toks: Vec<u32>, hits: u64, last_used: u64, bytes: usize| ParkedPrefixEntry {
            tokens: toks,
            loop_depth: 2,
            prev2: 0,
            prev1: 0,
            use_t1: false,
            last_used,
            hits,
            is_system_prefix: false,
            is_post_decode: false,
            data: vec![0u8; bytes],
            hidraft_pages: Vec::new(),
        };

        // Reused deep prefix (hits=3, 100B) and one-hit probation prefix (hits=0, 100B).
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2, 3, 4], 3, 1, 100)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![9, 9, 9], 0, 10, 100)));
        assert_eq!(used, 200);

        // Oversized entry (> max_bytes) is rejected without evicting existing entries.
        assert!(!insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![7, 7], 0, 20, 300)));
        assert_eq!(cache.len(), 2);

        // Inserting 100B must evict the newer probation entry (hits=0) and keep the reused entry (hits=3).
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2], 0, 30, 100)));
        assert_eq!(used, 200);
        assert_eq!(cache.len(), 2);

        // Longest strict prefix match beats a shorter VRAM match (min_len=2 -> picks len=4).
        let prompt = [1u32, 2, 3, 4, 5];
        let m = find_best_host_prefix_match(&cache, &prompt, 2, prompt.len(), 2);
        assert_eq!(m.map(|(_, len)| len), Some(4));
        // If VRAM already matches len=4, host cache does not trigger a redundant reload.
        assert_eq!(find_best_host_prefix_match(&cache, &prompt, 2, prompt.len(), 4), None);

        // Tier-2 pinned shared system prefix survives DDR5 eviction ahead of Tier-1 active sessions.
        let mut cache2 = Vec::new();
        let mut pool2 = Vec::new();
        let mut used2 = 0usize;
        let mut sys = mk(vec![10, 20], 1, 1, 100);
        sys.is_system_prefix = true;
        assert!(insert_host_cache_entry(&mut cache2, &mut used2, 200, &mut pool2, sys));
        assert!(insert_host_cache_entry(&mut cache2, &mut used2, 200, &mut pool2, mk(vec![30, 40], 5, 50, 100)));
        assert!(insert_host_cache_entry(&mut cache2, &mut used2, 200, &mut pool2, mk(vec![50, 60], 0, 60, 100)));
        assert!(cache2.iter().any(|e| e.is_system_prefix && e.tokens == vec![10, 20]));

        // Clean DDR5 mirror refreshes recency/hits/pin metadata and short-circuits re-export.
        assert!(refresh_ddr5_mirror_or_covered(&mut cache2, &[10, 20], 2, 99, 4, true, false));
        let mirrored = cache2.iter().find(|e| e.tokens == vec![10, 20]).unwrap();
        assert_eq!(mirrored.last_used, 99);
        assert_eq!(mirrored.hits, 4);
        assert!(mirrored.is_system_prefix);
        assert!(!refresh_ddr5_mirror_or_covered(&mut cache2, &[70, 80], 2, 100, 1, false, false));

        // THP MADV_HUGEPAGE only fires when kernel defrag is non-blocking ([never] or [defer]).
        assert!(parse_thp_defrag_nonblocking("always defer defer+madvise madvise [never]\n"));
        assert!(parse_thp_defrag_nonblocking("always [defer] defer+madvise madvise never\n"));
        assert!(!parse_thp_defrag_nonblocking("always defer defer+madvise [madvise] never\n"));
        assert!(!parse_thp_defrag_nonblocking("always defer [defer+madvise] madvise never\n"));
        assert!(!parse_thp_defrag_nonblocking("[always] defer defer+madvise madvise never\n"));

        // Pre-faulted small+large spare park pool keeps both classes and refuses 128 MiB -> 16 MiB bloat.
        let mut p = Vec::new();
        recycle_park_buf(&mut p, alloc_prefaulted_park_buf(128 * 1024 * 1024));
        let small_fresh = take_park_buf(&mut p, 16 * 1024 * 1024);
        assert!(small_fresh.capacity() < 32 * 1024 * 1024);
        assert_eq!(p.len(), 1, "128 MiB spare must stay pooled for large parks");
        recycle_park_buf(&mut p, alloc_prefaulted_park_buf(24 * 1024 * 1024));
        assert_eq!(p.len(), 2, "pool must keep both 24 MiB small and 128 MiB large spares");
        let small_hit = take_park_buf(&mut p, 18 * 1024 * 1024);
        assert!(small_hit.capacity() >= 18 * 1024 * 1024 && small_hit.capacity() <= 32 * 1024 * 1024);
        assert_eq!(p.len(), 1);
        let large_hit = take_park_buf(&mut p, 100 * 1024 * 1024);
        assert!(large_hit.capacity() >= 100 * 1024 * 1024);
        assert!(p.is_empty());
    }

    #[test]
    fn host_ddr5_supersedes_linear_session_ancestors_without_evicting_peers() {
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        let max_bytes = 300usize;
        let mk = |toks: Vec<u32>, hits: u64, last_used: u64, is_sys: bool| ParkedPrefixEntry {
            tokens: toks,
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            use_t1: true,
            last_used,
            hits,
            is_system_prefix: is_sys,
            is_post_decode: false,
            data: vec![0u8; 100],
            hidraft_pages: Vec::new(),
        };

        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2], 1, 1, true)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2, 10, 11], 1, 2, false)));
        assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(vec![1, 2, 20, 21], 1, 3, false)));
        assert_eq!(cache.len(), 3);

        for turn in 0u32..3 {
            let mut toks = vec![1, 2, 10, 11];
            for step in 0..=turn {
                toks.push(100 + step);
            }
            assert!(insert_host_cache_entry(&mut cache, &mut used, max_bytes, &mut pool, mk(toks, 0, 10 + turn as u64, false)));
            assert_eq!(cache.len(), 3);
            assert_eq!(used, 300);
        }
        assert!(cache.iter().any(|e| e.is_system_prefix && e.tokens == vec![1, 2]));
        assert!(cache.iter().any(|e| e.tokens == vec![1, 2, 20, 21]));
        assert!(cache.iter().any(|e| e.tokens == vec![1, 2, 10, 11, 100, 101, 102]));

        // VRAM linear ancestor updates single-use non-system session in-place, never system prefix.
        let now = Instant::now();
        let mut sys = mk_entry(4096, 0, 1, 1, now);
        sys.as_mut().unwrap().is_system_prefix = true;
        let sess = mk_entry(4096, 1, 2, 1, now);
        let slots = vec![sys, sess];
        let mut ext = vec![1u32; 4200];
        ext[4096] = 9;
        assert_eq!(find_vram_linear_ancestor(&slots, &ext, 2, false), Some(1));
        assert_eq!(find_vram_linear_ancestor(&slots, &ext, 2, true), None);
    }

    #[test]
    fn hidraft_far_slot_diff_and_ring_bounds() {
        let mut slot = HiDraftSlot::new();
        for _ in 0..800 {
            slot.pages.push(Arc::<[u8]>::from(vec![0u8; 4]));
        }
        let mut sel = [0u32; 26];
        sel[0] = 24;
        sel[1] = 750;
        for j in 0..24 {
            sel[2 + j] = (j as u32) * 10;
        }
        // First install at pos=48748 -> all 24 slots installed, zero ring wrap collision with local window.
        let (far_start, target, installs) = plan_hidraft_installs(&slot, 48748, &sel).unwrap();
        assert_eq!(far_start, ((48748 - 512) & !63) - 24 * 64);
        assert_eq!(installs.len(), 24);
        assert!((48748 + 8) - (far_start as usize) <= DF2_RING_CAP as usize);
        slot.installed_far_start = far_start;
        slot.installed_slots = target;

        // Same local_start (pos advances +5) and identical selection -> 0 installs!
        let (far_start2, _, installs2) = plan_hidraft_installs(&slot, 48753, &sel).unwrap();
        assert_eq!(far_start2, far_start);
        assert!(installs2.is_empty());

        // <=6 changed pages in selection -> 75% hysteresis skips noisy tail reshuffle!
        for k in 0..6 {
            sel[2 + k * 3] = (k as u32) * 30 + 5;
        }
        let (_, _, installs3) = plan_hidraft_installs(&slot, 48753, &sel).unwrap();
        assert!(installs3.is_empty());

        // 7 changed pages in selection -> refreshes immediately (only changed indices uploaded)!
        sel[2 + 20] = 205;
        let (_, _, installs4) = plan_hidraft_installs(&slot, 48753, &sel).unwrap();
        assert_eq!(installs4.len(), 7);
        assert_eq!(installs4[0].0, 5);
        assert_eq!(installs4[6].0, 205);
    }

    #[test]
    fn premix_cost_gated_promotion_and_mirror_first_landlord_eviction() {
        let now = Instant::now();
        let mk_parked = |toks: Vec<u32>, hits: u64, last_used: u64, bytes: usize, is_sys: bool| {
            ParkedPrefixEntry {
                tokens: toks,
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                use_t1: true,
                last_used,
                hits,
                is_system_prefix: is_sys,
                is_post_decode: false,
                data: vec![0u8; bytes],
                hidraft_pages: Vec::new(),
            }
        };

        // 1. Cost-gated promotion (Premix Alg. 1): a 100 MiB DDR5 entry only +64 tokens ahead
        // of VRAM must NOT promote (DMA ~46 ms > prefill ~10 ms), while +2048 tokens DOES promote.
        let base_prompt: Vec<u32> = (0u32..10_500).collect();
        let ddr5_tiny_gain = vec![mk_parked(base_prompt[..8064].to_vec(), 2, 10, 100 * 1024 * 1024, false)];
        assert_eq!(
            find_best_host_prefix_match(&ddr5_tiny_gain, &base_prompt, 1, base_prompt.len(), 8000),
            None,
            "100 MiB reload for +64 tokens loses to incremental prefill"
        );
        let ddr5_big_gain = vec![mk_parked(base_prompt[..10_048].to_vec(), 2, 10, 100 * 1024 * 1024, false)];
        assert_eq!(
            find_best_host_prefix_match(&ddr5_big_gain, &base_prompt, 1, base_prompt.len(), 8000),
            Some((0, 10_048))
        );

        // 2. Mirror-first DDR5 eviction (Premix §6.3): a DDR5 mirror of a hot VRAM system prompt
        // must evict ahead of a DDR5-only unique session so recomputation is never thrown away.
        let sys_toks = vec![10u32; 2000];
        let vram_slots = vec![Some(PrefixEntry {
            tokens: sys_toks.clone(),
            loop_depth: 1,
            prev2: 0,
            prev1: 0,
            last_used: 50,
            hits: 10,
            last_touch: now,
            is_system_prefix: true,
            is_post_decode: false,
            hidraft_pages: Vec::new(),
        })];
        let mut cache = Vec::new();
        let mut pool = Vec::new();
        let mut used = 0usize;
        assert!(insert_host_cache_entry_with_vram(
            &mut cache, &mut used, 200, &mut pool, &vram_slots,
            mk_parked(sys_toks.clone(), 10, 50, 100, true),
        ));
        assert!(insert_host_cache_entry_with_vram(
            &mut cache, &mut used, 200, &mut pool, &vram_slots,
            mk_parked(vec![20u32; 4000], 0, 1, 100, false),
        ));
        // Inserting a 3rd 100B entry must drop the VRAM-mirrored sys copy, keeping the DDR5-only session.
        assert!(insert_host_cache_entry_with_vram(
            &mut cache, &mut used, 200, &mut pool, &vram_slots,
            mk_parked(vec![30u32; 4000], 0, 2, 100, false),
        ));
        assert!(cache.iter().any(|e| e.tokens == vec![20u32; 4000]));
        assert!(!cache.iter().any(|e| e.tokens == sys_toks));

        // 3. Shadowed VRAM ancestor discounting + mirror tie-break (Premix §3 & §4.2):
        // an ancestor shadowed by a live VRAM descendant evicts before an unshadowed peer.
        let anc_toks: Vec<u32> = (0u32..8000).collect();
        let desc_toks: Vec<u32> = (0u32..16000).collect();
        let peer_toks: Vec<u32> = (100_000u32..108_000).collect();
        let mk_v = |toks: Vec<u32>, lu: u64| {
            Some(PrefixEntry {
                tokens: toks,
                loop_depth: 1,
                prev2: 0,
                prev1: 0,
                last_used: lu,
                hits: 2,
                last_touch: now - Duration::from_secs(10),
                is_system_prefix: false,
                is_post_decode: false,
                hidraft_pages: Vec::new(),
            })
        };
        let slots = vec![mk_v(anc_toks, 20), mk_v(desc_toks, 25), mk_v(peer_toks.clone(), 15)];
        assert_eq!(pick_prefix_eviction_slot_with_ddr5(&slots, &[], now), 0);

        // Among equal peers, the one already mirrored in DDR5 evicts first (zero-copy eviction).
        let peer2_toks: Vec<u32> = (200_000u32..208_000).collect();
        let slots_eq = vec![mk_v(peer_toks.clone(), 15), mk_v(peer2_toks.clone(), 20)];
        let ddr5_m = vec![mk_parked(peer2_toks, 2, 20, 100, false)];
        assert_eq!(pick_prefix_eviction_slot_with_ddr5(&slots_eq, &ddr5_m, now), 1);
    }
}
