//! Zero-pin `mmap` loader for `qwen4-35b-a3b-nvfp4.chaosbin` and Ring-0 `ivshmem`
//! bulk streaming + per-token PLE/embedding synthesis.

use std::fs::File;
use std::mem::size_of;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use chaos_ipc::{BULK_CHUNK_MAX, BULK_OFFSET, Message, MsgType, ShmLayout};
use inference::format::{ModelHeader, ple_lookup_bf16};

pub struct MappedModel {
    ptr: *const u8,
    len: usize,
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
        let m = Self {
            ptr: ptr as *const u8,
            len,
        };
        if m.header().is_none() {
            return Err(format!(
                "{} does not contain a valid CHQ4NVF4 ModelHeader",
                path.display()
            ));
        }
        Ok(m)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn header(&self) -> Option<&ModelHeader> {
        ModelHeader::from_bytes(self.as_bytes())
    }

    /// Advise Linux to release page cache for Region A (GDDR7 backbone) after GPU DMA upload.
    pub fn release_backbone_page_cache(&self) {
        if let Some(hdr) = self.header() {
            let off = hdr.vram_file_off as usize;
            let len = hdr.vram_total_bytes as usize;
            if off + len <= self.len {
                unsafe {
                    libc::madvise(
                        self.ptr.add(off) as *mut libc::c_void,
                        len,
                        libc::MADV_DONTNEED,
                    );
                }
            }
        }
    }

    /// Build the 8 KiB `(embed_bf16[4096 B], ple_bf16[4096 B])` pair for one token.
    pub fn fill_token_pair(&self, prev2: u32, prev1: u32, cur_tok: u32, out_8192: &mut [u8]) {
        let bytes = self.as_bytes();
        let hdr = self.header().expect("validated header");
        let tok = (cur_tok as usize).min((hdr.vocab_size as usize) - 1);
        let emb_off = (hdr.embed_tokens_file_off as usize) + tok * 4096;
        out_8192[0..4096].copy_from_slice(&bytes[emb_off..emb_off + 4096]);

        let mut ple_u16 = [0u16; 2048];
        ple_lookup_bf16(hdr, bytes, prev2, prev1, cur_tok, &mut ple_u16);
        let ple_dst = &mut out_8192[4096..8192];
        for (i, &w) in ple_u16.iter().enumerate() {
            ple_dst[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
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
}

// SAFETY: Synchronized externally behind a `Mutex<ShmClient>` for serialized GPU access.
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
        })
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
        loop {
            if let Some(reply) = shm.g2h.try_pop() {
                if reply.kind() == MsgType::ErrorResponse {
                    let code = if reply.payload_slice().len() >= 4 {
                        u32::from_le_bytes(reply.payload_slice()[0..4].try_into().unwrap())
                    } else {
                        0
                    };
                    return Err(format!("guest returned ErrorResponse(code={code}) for {:?} seq={seq}", kind));
                }
                if reply.seq != seq {
                    continue;
                }
                return Ok(reply);
            }
            if start.elapsed() > timeout {
                return Err(format!("timeout waiting for {:?} reply seq={seq}", kind));
            }
            std::hint::spin_loop();
        }
    }

    /// Stream the 21.17 GiB GDDR7 weight backbone into the RTX 5090 and finalize the compute graph.
    pub fn load_model(&mut self, model: &MappedModel, max_seq_len: u32) -> Result<u32, String> {
        let t0 = Instant::now();
        let bytes = model.as_bytes();
        let hdr = model.header().ok_or("invalid ModelHeader")?;
        let hdr_len = size_of::<ModelHeader>();

        // 1. ModelInit
        self.bulk_mut(hdr_len).copy_from_slice(&bytes[0..hdr_len]);
        let mut init_p = [0u8; 8];
        init_p[0..4].copy_from_slice(&(hdr_len as u32).to_le_bytes());
        init_p[4..8].copy_from_slice(&max_seq_len.to_le_bytes());
        let _ = self.rpc(MsgType::ModelInit, &init_p, Duration::from_secs(30))?;

        // 2. Stream Region A in 8 MiB chunks via Copy Engine DMA
        let vram_off_file = hdr.vram_file_off as usize;
        let total = hdr.vram_total_bytes as usize;
        let mut off = 0usize;
        let mut last_log = Instant::now();
        while off < total {
            let chunk = (total - off).min(BULK_CHUNK_MAX);
            self.bulk_mut(chunk)
                .copy_from_slice(&bytes[vram_off_file + off..vram_off_file + off + chunk]);
            let mut p = [0u8; 12];
            p[0..8].copy_from_slice(&(off as u64).to_le_bytes());
            p[8..12].copy_from_slice(&(chunk as u32).to_le_bytes());
            let _ = self.rpc(MsgType::ModelChunk, &p, Duration::from_secs(30))?;
            off += chunk;
            if last_log.elapsed() >= Duration::from_secs(1) || off == total {
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                let gbps = (off as f64) / (1024.0 * 1024.0 * 1024.0) / dt;
                eprintln!(
                    "[load] {:.2}/{:.2} GiB streamed to RTX 5090 GDDR7 ({:.2} GiB/s)",
                    (off as f64) / (1024.0 * 1024.0 * 1024.0),
                    (total as f64) / (1024.0 * 1024.0 * 1024.0),
                    gbps
                );
                last_log = Instant::now();
            }
        }

        // Release Linux page cache for Region A immediately so host RAM stays minimal!
        model.release_backbone_page_cache();

        // 3. Finalize pre-recorded 40-layer QMD compute graph
        let fin = self.rpc(MsgType::ModelFinalize, &[], Duration::from_secs(30))?;
        let n_qmds = if fin.payload_slice().len() >= 4 {
            u32::from_le_bytes(fin.payload_slice()[0..4].try_into().unwrap())
        } else {
            0
        };
        eprintln!(
            "[load] READY in {:.2}s ({} pre-recorded sm_120a QMDs)",
            t0.elapsed().as_secs_f64(),
            n_qmds
        );
        Ok(n_qmds)
    }

    pub fn reset_session(&self, temperature: f32, seed: u64) -> Result<(), String> {
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&temperature.to_le_bytes());
        p[4..12].copy_from_slice(&seed.to_le_bytes());
        let _ = self.rpc(MsgType::SessionReset, &p, Duration::from_secs(10))?;
        Ok(())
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
        const BATCH_MAX: usize = 512; // 512 * 8 KiB = 4 MiB (< 8 MiB bulk buffer)
        let mut prev2 = eos_id;
        let mut prev1 = eos_id;
        let mut total_gpu_ns = 0u64;
        let mut sampled = 0u32;

        let mut i = 0usize;
        while i < tokens.len() {
            let n = (tokens.len() - i).min(BATCH_MAX);
            let is_last = i + n == tokens.len();
            {
                let bulk = self.bulk_mut(n * 8192);
                for k in 0..n {
                    let cur = tokens[i + k];
                    model.fill_token_pair(prev2, prev1, cur, &mut bulk[k * 8192..(k + 1) * 8192]);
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
        {
            let bulk = self.bulk_mut(8192);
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
}
