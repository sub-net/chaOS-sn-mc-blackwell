//! Pure-Rust Qwen4-VL (`Qwen3VLVisionModel`) vision encoder for `host-proxy`.
//!
//! Runs the 27-layer ViT + 2×2 spatial PatchMerger on host CPU using AVX2+FMA
//! `gemm` + `rayon` parallelism, producing `[N_merged, 2048]` BF16 vision
//! embeddings that replace `<|image_pad|>` token embeddings streamed over
//! `ivshmem` to the Ring-0 `chaOS-sn-mc-blackwell` unikernel.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use gemm::Parallelism;
use image::imageops::FilterType;
use rayon::prelude::*;
use serde_json::Value;

pub const VIT_DEPTH: usize = 27;
pub const VIT_HIDDEN: usize = 1152;
pub const VIT_INTER: usize = 4304;
pub const VIT_HEADS: usize = 16;
pub const VIT_HEAD_DIM: usize = 72; // 1152 / 16
pub const VIT_PATCH: usize = 16;
pub const VIT_TEMPORAL: usize = 2;
pub const VIT_MERGE: usize = 2;
pub const VIT_PATCH_DIM: usize = 3 * VIT_TEMPORAL * VIT_PATCH * VIT_PATCH; // 1536
pub const VIT_POS_SIDE: usize = 48; // 48 * 48 = 2304
pub const VIT_POS_COUNT: usize = VIT_POS_SIDE * VIT_POS_SIDE;
pub const VIT_MERGER_DIM: usize = VIT_HIDDEN * VIT_MERGE * VIT_MERGE; // 4608
pub const VIT_OUT_HIDDEN: usize = 2048;
pub const VIT_ROPE_THETA: f32 = 10_000.0;
pub const VIT_NORM_EPS: f32 = 1e-6;
pub const DEFAULT_VISION_MIN_PIXELS: usize = 65_536; // 256 * 256 -> 64 vision tokens
pub const DEFAULT_VISION_MAX_PIXELS: usize = 589_824; // 768 * 768 -> 576 vision tokens

#[derive(Debug, Clone)]
pub struct EncodedImage {
    /// Patch grid height before 2×2 spatial merge (`resized_h / 16`, even).
    pub grid_h: u32,
    /// Patch grid width before 2×2 spatial merge (`resized_w / 16`, even).
    pub grid_w: u32,
    /// Number of merged vision tokens (`(grid_h / 2) * (grid_w / 2)`).
    pub num_tokens: usize,
    /// Raw BF16 embeddings (`num_tokens * VIT_OUT_HIDDEN * 2` bytes, LE).
    pub embeds_bf16: Vec<u8>,
}

struct VitBlock {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    qkv_w: Vec<f32>,  // [3456, 1152]
    qkv_b: Vec<f32>,  // [3456]
    proj_w: Vec<f32>, // [1152, 1152]
    proj_b: Vec<f32>, // [1152]
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    fc1_w: Vec<f32>,  // [4304, 1152]
    fc1_b: Vec<f32>,  // [4304]
    fc2_w: Vec<f32>,  // [1152, 4304]
    fc2_b: Vec<f32>,  // [1152]
}

pub struct VisionEncoder {
    patch_w: Vec<f32>,        // [1152, 1536]
    patch_b: Vec<f32>,        // [1152]
    pos_embed: Vec<f32>,      // [2304, 1152]
    blocks: Vec<VitBlock>,    // 27 blocks
    merger_norm_w: Vec<f32>,  // [1152]
    merger_norm_b: Vec<f32>,  // [1152]
    merger_fc1_w: Vec<f32>,   // [4608, 4608]
    merger_fc1_b: Vec<f32>,   // [4608]
    merger_fc2_w: Vec<f32>,   // [2048, 4608]
    merger_fc2_b: Vec<f32>,   // [2048]
    inv_freq: [f32; VIT_HEAD_DIM / 4], // 18 frequencies
    max_pixels: usize,
}

#[inline]
fn bf16_to_f32(u: u16) -> f32 {
    f32::from_bits((u as u32) << 16)
}

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Fast pure-Rust `erf(x)` (Abramowitz & Stegun 7.1.26, max error < 1.5e-7).
#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * std::f32::consts::FRAC_1_SQRT_2))
}

struct SafetensorsFile {
    file: File,
    data_start: u64,
    tensors: HashMap<String, (String, Vec<usize>, u64, u64)>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("read safetensors header len: {e}"))?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| format!("read safetensors header: {e}"))?;
        let hdr_val: Value = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| format!("parse safetensors JSON header: {e}"))?;
        let obj = hdr_val
            .as_object()
            .ok_or_else(|| "safetensors header is not a JSON object".to_string())?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|x| x.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|n| n.as_u64().map(|u| u as usize))
                        .collect()
                })
                .unwrap_or_default();
            let offs = v
                .get("data_offsets")
                .and_then(|x| x.as_array())
                .ok_or_else(|| format!("missing data_offsets for {k}"))?;
            let start = offs
                .first()
                .and_then(|x| x.as_u64())
                .ok_or_else(|| format!("bad start offset for {k}"))?;
            let end = offs
                .get(1)
                .and_then(|x| x.as_u64())
                .ok_or_else(|| format!("bad end offset for {k}"))?;
            tensors.insert(k.clone(), (dtype, shape, start, end));
        }
        Ok(Self {
            file,
            data_start: 8 + hdr_len as u64,
            tensors,
        })
    }

    fn load_f32(&mut self, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
        let (dtype, _shape, start, end) = self
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing vision tensor {name}"))?;
        let byte_len = (end - start) as usize;
        let mut raw = vec![0u8; byte_len];
        self.file
            .seek(SeekFrom::Start(self.data_start + start))
            .map_err(|e| format!("seek {name}: {e}"))?;
        self.file
            .read_exact(&mut raw)
            .map_err(|e| format!("read {name}: {e}"))?;
        let out = match dtype.as_str() {
            "BF16" => {
                if byte_len != expected_len * 2 {
                    return Err(format!(
                        "tensor {name} byte_len={byte_len} != expected {}",
                        expected_len * 2
                    ));
                }
                let mut v = Vec::with_capacity(expected_len);
                for chunk in raw.chunks_exact(2) {
                    v.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
                }
                v
            }
            "F32" => {
                if byte_len != expected_len * 4 {
                    return Err(format!(
                        "tensor {name} byte_len={byte_len} != expected {}",
                        expected_len * 4
                    ));
                }
                let mut v = Vec::with_capacity(expected_len);
                for chunk in raw.chunks_exact(4) {
                    v.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                v
            }
            other => {
                return Err(format!("unsupported vision tensor dtype {other} for {name}"));
            }
        };
        Ok(out)
    }
}

fn resolve_vision_safetensors_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        let idx_path = path.join("model.safetensors.index.json");
        if idx_path.is_file() {
            let txt = std::fs::read_to_string(&idx_path)
                .map_err(|e| format!("read {}: {e}", idx_path.display()))?;
            let val: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("parse {}: {e}", idx_path.display()))?;
            if let Some(shard) = val
                .get("weight_map")
                .and_then(|wm| wm.get("model.visual.patch_embed.proj.weight"))
                .and_then(|s| s.as_str())
            {
                return Ok(path.join(shard));
            }
        }
        let single = path.join("model.safetensors");
        if single.is_file() {
            return Ok(single);
        }
    }
    Err(format!(
        "cannot locate vision safetensors from {}",
        path.display()
    ))
}

/// Compute `dst[m, n] = (add ? dst : 0) + lhs[m, k] @ rhs_t[n, k]^T` (all row-major).
#[inline]
fn linear_gemm(
    m: usize,
    n: usize,
    k: usize,
    lhs: &[f32],
    rhs_t: &[f32],
    dst: &mut [f32],
    add: bool,
    par: Parallelism,
) {
    debug_assert_eq!(lhs.len(), m * k);
    debug_assert_eq!(rhs_t.len(), n * k);
    debug_assert_eq!(dst.len(), m * n);
    // In `gemm::gemm`: dst = (read_dst ? alpha * dst : 0) + beta * (lhs * rhs).
    // Row-major [m, n]: dst_cs = 1, dst_rs = n.
    // lhs row-major [m, k]: lhs_cs = 1, lhs_rs = k.
    // rhs = rhs_t^T [k, n] where rhs_t is row-major [n, k]:
    //   rhs(depth, col) = rhs_t[col * k + depth] => rhs_rs = 1, rhs_cs = k.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            dst.as_mut_ptr(),
            1,
            n as isize,
            add,
            lhs.as_ptr(),
            1,
            k as isize,
            rhs_t.as_ptr(),
            k as isize,
            1,
            if add { 1.0f32 } else { 0.0f32 },
            1.0f32,
            false,
            false,
            false,
            par,
        );
    }
}

/// Add row-broadcast bias `b[n]` to `x[m, n]`.
fn add_bias(x: &mut [f32], bias: &[f32], n: usize) {
    x.par_chunks_exact_mut(n).for_each(|row| {
        for j in 0..n {
            row[j] += bias[j];
        }
    });
}

/// LayerNorm over last dim `d` for `x[m, d]` -> `out[m, d]`.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32], d: usize) {
    let inv_d = 1.0f32 / (d as f32);
    x.par_chunks_exact(d)
        .zip(out.par_chunks_exact_mut(d))
        .for_each(|(src, dst)| {
            let mut sum = 0.0f32;
            for &v in src {
                sum += v;
            }
            let mean = sum * inv_d;
            let mut var = 0.0f32;
            for &v in src {
                let diff = v - mean;
                var += diff * diff;
            }
            let inv_std = 1.0f32 / (var * inv_d + VIT_NORM_EPS).sqrt();
            for j in 0..d {
                dst[j] = (src[j] - mean) * inv_std * w[j] + b[j];
            }
        });
}

/// `smart_resize` matching `transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("image has zero dimension".into());
    }
    let aspect = (height.max(width) as f64) / (height.min(width) as f64);
    if aspect > 200.0 {
        return Err(format!("image aspect ratio {aspect:.1} exceeds 200"));
    }
    let f = factor as f64;
    let mut h_bar = ((height as f64) / f).round().max(1.0) as usize * factor;
    let mut w_bar = ((width as f64) / f).round().max(1.0) as usize * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / (max_pixels as f64)).sqrt();
        h_bar = (((height as f64) / beta / f).floor() as usize * factor).max(factor);
        w_bar = (((width as f64) / beta / f).floor() as usize * factor).max(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / ((height * width) as f64)).sqrt();
        h_bar = (((height as f64) * beta / f).ceil() as usize * factor).max(factor);
        w_bar = (((width as f64) * beta / f).ceil() as usize * factor).max(factor);
    }
    Ok((h_bar, w_bar))
}

fn decode_b64_bytes(input: &str) -> Result<Vec<u8>, String> {
    let mut clean = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    let mut out = Vec::with_capacity((clean.len() * 3) / 4);
    let val = |c: u8| -> Result<u32, String> {
        match c {
            b'A'..=b'Z' => Ok((c - b'A') as u32),
            b'a'..=b'z' => Ok((c - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((c - b'0' + 52) as u32),
            b'+' | b'-' => Ok(62),
            b'/' | b'_' => Ok(63),
            _ => Err(format!("invalid base64 byte {c}")),
        }
    };
    let mut i = 0usize;
    while i < clean.len() {
        if clean[i] == b'=' {
            break;
        }
        let v0 = val(clean[i])?;
        if i + 1 >= clean.len() || clean[i + 1] == b'=' {
            return Err("truncated base64 image payload".into());
        }
        let v1 = val(clean[i + 1])?;
        out.push(((v0 << 2) | (v1 >> 4)) as u8);
        if i + 2 < clean.len() && clean[i + 2] != b'=' {
            let v2 = val(clean[i + 2])?;
            out.push((((v1 & 0xF) << 4) | (v2 >> 2)) as u8);
            if i + 3 < clean.len() && clean[i + 3] != b'=' {
                let v3 = val(clean[i + 3])?;
                out.push((((v2 & 0x3) << 6) | v3) as u8);
            }
        }
        i += 4;
    }
    Ok(out)
}

/// Decode an OpenAI `image_url` string (`data:image/...;base64,...` or raw base64) into image bytes.
pub fn decode_image_url_bytes(url: &str) -> Result<Vec<u8>, String> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((meta, data)) = rest.split_once(',') else {
            return Err("malformed data: URI (missing comma)".into());
        };
        if !meta.contains(";base64") {
            return Err("only base64 data: image URIs are supported".into());
        }
        return decode_b64_bytes(data);
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(
            "remote HTTP image URLs are not fetched directly by host-proxy; pass data:image/...;base64,..."
                .into(),
        );
    }
    decode_b64_bytes(trimmed)
}

impl VisionEncoder {
    pub fn load(path: &Path, max_pixels: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let shard_path = resolve_vision_safetensors_path(path)?;
        let mut st = SafetensorsFile::open(&shard_path)?;

        let patch_w = st.load_f32(
            "model.visual.patch_embed.proj.weight",
            VIT_HIDDEN * VIT_PATCH_DIM,
        )?;
        let patch_b = st.load_f32("model.visual.patch_embed.proj.bias", VIT_HIDDEN)?;
        let pos_embed = st.load_f32("model.visual.pos_embed.weight", VIT_POS_COUNT * VIT_HIDDEN)?;

        let mut blocks = Vec::with_capacity(VIT_DEPTH);
        for i in 0..VIT_DEPTH {
            let p = format!("model.visual.blocks.{i}");
            blocks.push(VitBlock {
                norm1_w: st.load_f32(&format!("{p}.norm1.weight"), VIT_HIDDEN)?,
                norm1_b: st.load_f32(&format!("{p}.norm1.bias"), VIT_HIDDEN)?,
                qkv_w: st.load_f32(&format!("{p}.attn.qkv.weight"), VIT_HIDDEN * 3 * VIT_HIDDEN)?,
                qkv_b: st.load_f32(&format!("{p}.attn.qkv.bias"), VIT_HIDDEN * 3)?,
                proj_w: st.load_f32(&format!("{p}.attn.proj.weight"), VIT_HIDDEN * VIT_HIDDEN)?,
                proj_b: st.load_f32(&format!("{p}.attn.proj.bias"), VIT_HIDDEN)?,
                norm2_w: st.load_f32(&format!("{p}.norm2.weight"), VIT_HIDDEN)?,
                norm2_b: st.load_f32(&format!("{p}.norm2.bias"), VIT_HIDDEN)?,
                fc1_w: st.load_f32(&format!("{p}.mlp.linear_fc1.weight"), VIT_INTER * VIT_HIDDEN)?,
                fc1_b: st.load_f32(&format!("{p}.mlp.linear_fc1.bias"), VIT_INTER)?,
                fc2_w: st.load_f32(&format!("{p}.mlp.linear_fc2.weight"), VIT_HIDDEN * VIT_INTER)?,
                fc2_b: st.load_f32(&format!("{p}.mlp.linear_fc2.bias"), VIT_HIDDEN)?,
            });
        }

        let merger_norm_w = st.load_f32("model.visual.merger.norm.weight", VIT_HIDDEN)?;
        let merger_norm_b = st.load_f32("model.visual.merger.norm.bias", VIT_HIDDEN)?;
        let merger_fc1_w = st.load_f32(
            "model.visual.merger.linear_fc1.weight",
            VIT_MERGER_DIM * VIT_MERGER_DIM,
        )?;
        let merger_fc1_b = st.load_f32("model.visual.merger.linear_fc1.bias", VIT_MERGER_DIM)?;
        let merger_fc2_w = st.load_f32(
            "model.visual.merger.linear_fc2.weight",
            VIT_OUT_HIDDEN * VIT_MERGER_DIM,
        )?;
        let merger_fc2_b = st.load_f32("model.visual.merger.linear_fc2.bias", VIT_OUT_HIDDEN)?;

        let spatial_dim = (VIT_HEAD_DIM / 2) as f32; // 36.0
        let mut inv_freq = [0.0f32; VIT_HEAD_DIM / 4];
        for (k, slot) in inv_freq.iter_mut().enumerate() {
            *slot = 1.0 / VIT_ROPE_THETA.powf((2 * k) as f32 / spatial_dim);
        }

        eprintln!(
            "[vis]  loaded Qwen4 ViT ({} blocks, {}H -> {} out, max_pixels={}) from {} in {:.2}s",
            VIT_DEPTH,
            VIT_HIDDEN,
            VIT_OUT_HIDDEN,
            max_pixels,
            shard_path.display(),
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
            inv_freq,
            max_pixels,
        })
    }

    pub fn encode_image_url(&self, url: &str) -> Result<EncodedImage, String> {
        let bytes = decode_image_url_bytes(url)?;
        self.encode_image_bytes(&bytes)
    }

    pub fn encode_image_bytes(&self, bytes: &[u8]) -> Result<EncodedImage, String> {
        let t0 = Instant::now();
        let dyn_img = image::load_from_memory(bytes)
            .map_err(|e| format!("decode image failed: {e}"))?;
        let orig_w = dyn_img.width() as usize;
        let orig_h = dyn_img.height() as usize;
        let (rh, rw) = smart_resize(
            orig_h,
            orig_w,
            VIT_PATCH * VIT_MERGE,
            DEFAULT_VISION_MIN_PIXELS,
            self.max_pixels,
        )?;
        let rgb = if orig_h == rh && orig_w == rw {
            dyn_img.to_rgb8()
        } else {
            image::imageops::resize(&dyn_img.to_rgb8(), rw as u32, rh as u32, FilterType::CatmullRom)
        };
        let raw_rgb = rgb.as_raw();

        let grid_h = rh / VIT_PATCH;
        let grid_w = rw / VIT_PATCH;
        let n_patches = grid_h * grid_w;
        let blocks_h = grid_h / VIT_MERGE;
        let blocks_w = grid_w / VIT_MERGE;

        // 1. Patchify in spatial-merge-block order `(bh, bw, mh, mw)` with temporal dup `t=2`.
        let mut patches = vec![0.0f32; n_patches * VIT_PATCH_DIM];
        let mut coords: Vec<(usize, usize)> = Vec::with_capacity(n_patches);
        for bh in 0..blocks_h {
            for bw in 0..blocks_w {
                for mh in 0..VIT_MERGE {
                    for mw in 0..VIT_MERGE {
                        let row = bh * VIT_MERGE + mh;
                        let col = bw * VIT_MERGE + mw;
                        let p_idx = coords.len();
                        coords.push((row, col));
                        let dst = &mut patches[p_idx * VIT_PATCH_DIM..(p_idx + 1) * VIT_PATCH_DIM];
                        let y0 = row * VIT_PATCH;
                        let x0 = col * VIT_PATCH;
                        for py in 0..VIT_PATCH {
                            let y = y0 + py;
                            for px in 0..VIT_PATCH {
                                let x = x0 + px;
                                let rgb_off = (y * rw + x) * 3;
                                let r = (raw_rgb[rgb_off] as f32) * (2.0 / 255.0) - 1.0;
                                let g = (raw_rgb[rgb_off + 1] as f32) * (2.0 / 255.0) - 1.0;
                                let b = (raw_rgb[rgb_off + 2] as f32) * (2.0 / 255.0) - 1.0;
                                let pxy = py * VIT_PATCH + px;
                                // Layout: [ch=0..3, t=0..2, py=0..16, px=0..16]
                                dst[pxy] = r;
                                dst[256 + pxy] = r;
                                dst[512 + pxy] = g;
                                dst[768 + pxy] = g;
                                dst[1024 + pxy] = b;
                                dst[1280 + pxy] = b;
                            }
                        }
                    }
                }
            }
        }

        // 2. Patch embedding: X[N, 1152] = patches[N, 1536] @ patch_w^T + patch_b.
        let mut x = vec![0.0f32; n_patches * VIT_HIDDEN];
        linear_gemm(
            n_patches,
            VIT_HIDDEN,
            VIT_PATCH_DIM,
            &patches,
            &self.patch_w,
            &mut x,
            false,
            Parallelism::Rayon(0),
        );
        add_bias(&mut x, &self.patch_b, VIT_HIDDEN);

        // 3. Bilinear pos_embed interpolation (`side=48`, `align_corners=true`).
        let h_denom = ((grid_h - 1).max(1)) as f32;
        let w_denom = ((grid_w - 1).max(1)) as f32;
        let side_m1 = (VIT_POS_SIDE - 1) as f32;
        x.par_chunks_exact_mut(VIT_HIDDEN)
            .enumerate()
            .for_each(|(p, row_out)| {
                let (r, c) = coords[p];
                let sh = (r as f32) * side_m1 / h_denom;
                let sw = (c as f32) * side_m1 / w_denom;
                let h0 = (sh.floor() as usize).min(VIT_POS_SIDE - 1);
                let h1 = (h0 + 1).min(VIT_POS_SIDE - 1);
                let w0 = (sw.floor() as usize).min(VIT_POS_SIDE - 1);
                let w1 = (w0 + 1).min(VIT_POS_SIDE - 1);
                let wh1 = sh - (h0 as f32);
                let wh0 = 1.0 - wh1;
                let ww1 = sw - (w0 as f32);
                let ww0 = 1.0 - ww1;
                let k00 = wh0 * ww0;
                let k01 = wh0 * ww1;
                let k10 = wh1 * ww0;
                let k11 = wh1 * ww1;
                let e00 = &self.pos_embed[(h0 * VIT_POS_SIDE + w0) * VIT_HIDDEN..];
                let e01 = &self.pos_embed[(h0 * VIT_POS_SIDE + w1) * VIT_HIDDEN..];
                let e10 = &self.pos_embed[(h1 * VIT_POS_SIDE + w0) * VIT_HIDDEN..];
                let e11 = &self.pos_embed[(h1 * VIT_POS_SIDE + w1) * VIT_HIDDEN..];
                for j in 0..VIT_HIDDEN {
                    row_out[j] += k00 * e00[j] + k01 * e01[j] + k10 * e10[j] + k11 * e11[j];
                }
            });

        // 4. Precompute 2D axial vision RoPE cos/sin `[N, 36]`.
        let half_hd = VIT_HEAD_DIM / 2; // 36
        let quarter_hd = VIT_HEAD_DIM / 4; // 18
        let mut rope_cos = vec![0.0f32; n_patches * half_hd];
        let mut rope_sin = vec![0.0f32; n_patches * half_hd];
        for (p, &(r, c)) in coords.iter().enumerate() {
            let rf = r as f32;
            let cf = c as f32;
            let base = p * half_hd;
            for k in 0..quarter_hd {
                let (sh, ch) = (rf * self.inv_freq[k]).sin_cos();
                rope_cos[base + k] = ch;
                rope_sin[base + k] = sh;
                let (sw, cw) = (cf * self.inv_freq[k]).sin_cos();
                rope_cos[base + quarter_hd + k] = cw;
                rope_sin[base + quarter_hd + k] = sw;
            }
        }

        // 5. Run 27 ViT transformer blocks.
        let mut norm_buf = vec![0.0f32; n_patches * VIT_HIDDEN];
        let mut qkv_buf = vec![0.0f32; n_patches * VIT_HIDDEN * 3];
        let mut attn_out = vec![0.0f32; n_patches * VIT_HIDDEN];
        let mut mlp_buf = vec![0.0f32; n_patches * VIT_INTER];
        let attn_scale = 1.0f32 / (VIT_HEAD_DIM as f32).sqrt();

        for blk in &self.blocks {
            // 5a. norm1 + QKV projection
            layer_norm(&x, &blk.norm1_w, &blk.norm1_b, &mut norm_buf, VIT_HIDDEN);
            linear_gemm(
                n_patches,
                VIT_HIDDEN * 3,
                VIT_HIDDEN,
                &norm_buf,
                &blk.qkv_w,
                &mut qkv_buf,
                false,
                Parallelism::Rayon(0),
            );
            add_bias(&mut qkv_buf, &blk.qkv_b, VIT_HIDDEN * 3);

            // 5b. Multi-head bidirectional self-attention (16 heads in parallel across CPU cores).
            let head_outputs: Vec<Vec<f32>> = (0..VIT_HEADS)
                .into_par_iter()
                .map(|h| {
                    let mut q_h = vec![0.0f32; n_patches * VIT_HEAD_DIM];
                    let mut k_h = vec![0.0f32; n_patches * VIT_HEAD_DIM];
                    let mut v_h = vec![0.0f32; n_patches * VIT_HEAD_DIM];
                    let h_off = h * VIT_HEAD_DIM;
                    for p in 0..n_patches {
                        let qkv_p = &qkv_buf[p * VIT_HIDDEN * 3..];
                        let q_src = &qkv_p[h_off..h_off + VIT_HEAD_DIM];
                        let k_src = &qkv_p[VIT_HIDDEN + h_off..VIT_HIDDEN + h_off + VIT_HEAD_DIM];
                        let v_src =
                            &qkv_p[2 * VIT_HIDDEN + h_off..2 * VIT_HIDDEN + h_off + VIT_HEAD_DIM];
                        let cs = &rope_cos[p * half_hd..(p + 1) * half_hd];
                        let sn = &rope_sin[p * half_hd..(p + 1) * half_hd];
                        let q_dst = &mut q_h[p * VIT_HEAD_DIM..(p + 1) * VIT_HEAD_DIM];
                        let k_dst = &mut k_h[p * VIT_HEAD_DIM..(p + 1) * VIT_HEAD_DIM];
                        for j in 0..half_hd {
                            let c = cs[j];
                            let s = sn[j];
                            let q0 = q_src[j];
                            let q1 = q_src[j + half_hd];
                            q_dst[j] = q0 * c - q1 * s;
                            q_dst[j + half_hd] = q1 * c + q0 * s;
                            let k0 = k_src[j];
                            let k1 = k_src[j + half_hd];
                            k_dst[j] = k0 * c - k1 * s;
                            k_dst[j + half_hd] = k1 * c + k0 * s;
                        }
                        v_h[p * VIT_HEAD_DIM..(p + 1) * VIT_HEAD_DIM].copy_from_slice(v_src);
                    }

                    // S[N, N] = scale * Q_h[N, 72] @ K_h[N, 72]^T
                    let mut scores = vec![0.0f32; n_patches * n_patches];
                    unsafe {
                        gemm::gemm(
                            n_patches,
                            n_patches,
                            VIT_HEAD_DIM,
                            scores.as_mut_ptr(),
                            1,
                            n_patches as isize,
                            false,
                            q_h.as_ptr(),
                            1,
                            VIT_HEAD_DIM as isize,
                            k_h.as_ptr(),
                            VIT_HEAD_DIM as isize,
                            1,
                            0.0f32,
                            attn_scale,
                            false,
                            false,
                            false,
                            Parallelism::None,
                        );
                    }

                    // Row-wise softmax
                    for p in 0..n_patches {
                        let row = &mut scores[p * n_patches..(p + 1) * n_patches];
                        let mut mx = f32::NEG_INFINITY;
                        for &v in row.iter() {
                            if v > mx {
                                mx = v;
                            }
                        }
                        let mut sum = 0.0f32;
                        for v in row.iter_mut() {
                            let e = (*v - mx).exp();
                            *v = e;
                            sum += e;
                        }
                        let inv = 1.0f32 / sum;
                        for v in row.iter_mut() {
                            *v *= inv;
                        }
                    }

                    // O_h[N, 72] = S[N, N] @ V_h[N, 72]
                    let mut out_h = vec![0.0f32; n_patches * VIT_HEAD_DIM];
                    unsafe {
                        gemm::gemm(
                            n_patches,
                            VIT_HEAD_DIM,
                            n_patches,
                            out_h.as_mut_ptr(),
                            1,
                            VIT_HEAD_DIM as isize,
                            false,
                            scores.as_ptr(),
                            1,
                            n_patches as isize,
                            v_h.as_ptr(),
                            1,
                            VIT_HEAD_DIM as isize,
                            0.0f32,
                            1.0f32,
                            false,
                            false,
                            false,
                            Parallelism::None,
                        );
                    }
                    out_h
                })
                .collect();

            // Concatenate heads back into `attn_out[N, 1152]`
            attn_out
                .par_chunks_exact_mut(VIT_HIDDEN)
                .enumerate()
                .for_each(|(p, dst_row)| {
                    for (h, oh) in head_outputs.iter().enumerate() {
                        let src = &oh[p * VIT_HEAD_DIM..(p + 1) * VIT_HEAD_DIM];
                        dst_row[h * VIT_HEAD_DIM..(h + 1) * VIT_HEAD_DIM].copy_from_slice(src);
                    }
                });

            // 5c. Output projection + residual add: x += attn_out @ proj_w^T + proj_b
            linear_gemm(
                n_patches,
                VIT_HIDDEN,
                VIT_HIDDEN,
                &attn_out,
                &blk.proj_w,
                &mut x,
                true,
                Parallelism::Rayon(0),
            );
            add_bias(&mut x, &blk.proj_b, VIT_HIDDEN);

            // 5d. norm2 + MLP (fc1 -> gelu_pytorch_tanh -> fc2) + residual add
            layer_norm(&x, &blk.norm2_w, &blk.norm2_b, &mut norm_buf, VIT_HIDDEN);
            linear_gemm(
                n_patches,
                VIT_INTER,
                VIT_HIDDEN,
                &norm_buf,
                &blk.fc1_w,
                &mut mlp_buf,
                false,
                Parallelism::Rayon(0),
            );
            mlp_buf.par_chunks_exact_mut(VIT_INTER).for_each(|row| {
                for j in 0..VIT_INTER {
                    row[j] = gelu_pytorch_tanh(row[j] + blk.fc1_b[j]);
                }
            });
            linear_gemm(
                n_patches,
                VIT_HIDDEN,
                VIT_INTER,
                &mlp_buf,
                &blk.fc2_w,
                &mut x,
                true,
                Parallelism::Rayon(0),
            );
            add_bias(&mut x, &blk.fc2_b, VIT_HIDDEN);
        }

        // 6. PatchMerger (`use_postshuffle_norm = False`):
        //    LayerNorm([N, 1152]) -> view([N/4, 4608]) -> fc1 -> GELU(exact) -> fc2 -> [N/4, 2048]
        layer_norm(
            &x,
            &self.merger_norm_w,
            &self.merger_norm_b,
            &mut norm_buf,
            VIT_HIDDEN,
        );
        let n_merged = n_patches / (VIT_MERGE * VIT_MERGE);
        let mut m_mid = vec![0.0f32; n_merged * VIT_MERGER_DIM];
        linear_gemm(
            n_merged,
            VIT_MERGER_DIM,
            VIT_MERGER_DIM,
            &norm_buf,
            &self.merger_fc1_w,
            &mut m_mid,
            false,
            Parallelism::Rayon(0),
        );
        m_mid.par_chunks_exact_mut(VIT_MERGER_DIM).for_each(|row| {
            for j in 0..VIT_MERGER_DIM {
                row[j] = gelu_exact(row[j] + self.merger_fc1_b[j]);
            }
        });
        let mut out_f32 = vec![0.0f32; n_merged * VIT_OUT_HIDDEN];
        linear_gemm(
            n_merged,
            VIT_OUT_HIDDEN,
            VIT_MERGER_DIM,
            &m_mid,
            &self.merger_fc2_w,
            &mut out_f32,
            false,
            Parallelism::Rayon(0),
        );
        add_bias(&mut out_f32, &self.merger_fc2_b, VIT_OUT_HIDDEN);

        let mut embeds_bf16 = Vec::with_capacity(n_merged * VIT_OUT_HIDDEN * 2);
        for &v in &out_f32 {
            embeds_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }

        eprintln!(
            "[vis]  encoded {}x{} -> {}x{} ({} patches -> {} vision tok) in {:.1}ms",
            orig_w,
            orig_h,
            rw,
            rh,
            n_patches,
            n_merged,
            t0.elapsed().as_secs_f64() * 1000.0
        );

        Ok(EncodedImage {
            grid_h: grid_h as u32,
            grid_w: grid_w as u32,
            num_tokens: n_merged,
            embeds_bf16,
        })
    }
}
