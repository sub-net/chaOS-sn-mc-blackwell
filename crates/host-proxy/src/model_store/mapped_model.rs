//! Zero-pin `mmap` loader for `CHQ4NVF4` / `CHNC4MX4` / `CHGL4NV4` `.chaosbin` model files
//! and parallel per-token PLE/embedding synthesis.

use std::fs::File;
use std::mem::size_of;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

use inference::glimmer::{GlimmerHeader, MODEL_MAGIC as GLIMMER_MODEL_MAGIC};
use inference::ipc::EngineKind;
use inference::minicpmo::{
    HIDDEN as MC_HIDDEN, MODEL_MAGIC as MINICPMO_MODEL_MAGIC, MiniCpmOHeader, PAYLOAD_OFF,
    VOCAB as MC_VOCAB, validate_header_table,
};
use inference::nemochonk::{MODEL_MAGIC as NEMOCHONK_MODEL_MAGIC, NemoChonkHeader};
use inference::qwen4::format::{
    DF2_NUM_LAYERS, ModelHeader, build_ple_lut, ple_lookup_bf16_bytes,
};

use super::VisionSpan;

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
pub(super) fn collect_ple_triples(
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
        if len >= 8 && m.as_bytes()[0..8] == MINICPMO_MODEL_MAGIC {
            let bytes = m.as_bytes();
            let Some(h) = validate_header_table(bytes.get(..PAYLOAD_OFF).unwrap_or(&[])) else {
                return Err(format!(
                    "{} does not contain a valid CHMC0NV4 MiniCPM-o header and tensor table",
                    path.display()
                ));
            };
            let emb_off = (h.payload_off + h.vram_payload_bytes) as usize;
            let emb_len = (MC_VOCAB).saturating_mul(MC_HIDDEN * 2);
            let total = h.total_payload_bytes as usize;
            if h.payload_off as usize + total > len || emb_off.saturating_add(emb_len) > len {
                return Err(format!(
                    "{} is truncated: file len={} < CHMC0NV4 payload end",
                    path.display(),
                    len
                ));
            }
            let _ = MiniCpmOHeader::parse(bytes);
            m.engine_kind = EngineKind::MiniCpmO;
            m.has_ple = false;
            m.spec_draft_len = 0;
            m.header_len = PAYLOAD_OFF;
            m.hidden_size = MC_HIDDEN;
            m.vram_file_off = h.payload_off;
            // Stream Region A and the BF16 embed table so the guest can look up tokens.
            m.vram_total_bytes = h.total_payload_bytes;
            m.embed_bytes = MC_HIDDEN * 2;
            m.pair_bytes = MC_HIDDEN * 2;
            m.vocab_size = MC_VOCAB;
            m.embed_off = emb_off;
            unsafe {
                libc::madvise(
                    m.ptr.add(emb_off) as *mut libc::c_void,
                    emb_len,
                    libc::MADV_WILLNEED,
                );
            }
            return Ok(m);
        }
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

