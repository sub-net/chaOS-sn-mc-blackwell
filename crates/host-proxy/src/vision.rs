//! Qwen4-VL (`Qwen3VLVisionModel`) image preprocessing & Ring-0 weight packing for `host-proxy`.
//!
//! All 27 ViT layers + 2×2 spatial PatchMerger execute natively on Blackwell Tensor Cores
//! inside the Ring-0 `chaOS-sn-mc-blackwell` unikernel. `host-proxy` only:
//! 1. Packs the 333 raw BF16 vision tensors from `model-00006-of-00011.safetensors` at startup
//!    and streams them once over `ivshmem` into GB202 GDDR7 (then drops the host buffer).
//! 2. Decodes, `smart_resize`s, normalizes, and patchifies incoming request images into
//!    `[N_patches, 1536]` BF16 patches on HTTP worker threads before GPU ViT execution.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage};
use inference::kernels::vis;
use serde_json::Value;

pub const VIT_PATCH: usize = 16;
pub const VIT_TEMPORAL: usize = 2;
pub const VIT_MERGE: usize = 2;
pub const VIT_PATCH_DIM: usize = 3 * VIT_TEMPORAL * VIT_PATCH * VIT_PATCH; // 1536
pub const DEFAULT_VISION_MIN_PIXELS: usize = 65_536; // 256 * 256 -> 64 vision tokens
pub const DEFAULT_VISION_MAX_PIXELS: usize = 1_048_576; // 1024 * 1024 -> 1024 vision tokens (4096 patches)

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub grid_h: u32,
    pub grid_w: u32,
    pub num_tokens: usize,
    pub patches_bf16: Vec<u8>,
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

struct SafetensorsFile {
    file: File,
    data_start: u64,
    tensors: HashMap<String, (String, u64, u64)>,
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
            tensors.insert(k.clone(), (dtype, start, end));
        }
        Ok(Self {
            file,
            data_start: 8 + hdr_len as u64,
            tensors,
        })
    }

    fn load_bf16_raw_into(
        &mut self,
        name: &str,
        expected_elems: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let (dtype, start, end) = self
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing vision tensor {name}"))?;
        let byte_len = (end - start) as usize;
        if dtype != "BF16" || byte_len != expected_elems * 2 {
            return Err(format!(
                "tensor {name} dtype={dtype} bytes={byte_len} != expected BF16 {} bytes",
                expected_elems * 2
            ));
        }
        self.file
            .seek(SeekFrom::Start(self.data_start + start))
            .map_err(|e| format!("seek {name}: {e}"))?;
        self.file
            .read_exact(&mut dst[..byte_len])
            .map_err(|e| format!("read {name}: {e}"))?;
        Ok(())
    }
}

/// Pack all 333 BF16 vision tensors from the model's visual safetensors shard into the
/// exact 256-byte-aligned GDDR7 layout defined by `inference::kernels::vis`.
pub fn pack_vision_weights_bf16(path: &Path, out_hidden: usize) -> Result<Vec<u8>, String> {
    let t0 = Instant::now();
    let shard_path = resolve_vision_safetensors_path(path)?;
    let mut st = SafetensorsFile::open(&shard_path)?;
    let mut buf = vec![0u8; vis::weights_total_bytes(out_hidden) as usize];

    let mut put = |name: &str, off: u64, elems: usize| -> Result<(), String> {
        let o = off as usize;
        st.load_bf16_raw_into(name, elems, &mut buf[o..o + elems * 2])
    };

    put(
        "model.visual.patch_embed.proj.weight",
        vis::W_PATCH_W,
        vis::HIDDEN * vis::PATCH_DIM,
    )?;
    put(
        "model.visual.patch_embed.proj.bias",
        vis::W_PATCH_B,
        vis::HIDDEN,
    )?;
    put(
        "model.visual.pos_embed.weight",
        vis::W_POS_EMBED,
        vis::POS_COUNT * vis::HIDDEN,
    )?;

    for i in 0..vis::DEPTH {
        let p = format!("model.visual.blocks.{i}");
        let bb = vis::W_BLOCKS_BASE + (i as u64) * vis::BLK_STRIDE;
        put(&format!("{p}.norm1.weight"), bb + vis::BLK_NORM1_W, vis::HIDDEN)?;
        put(&format!("{p}.norm1.bias"), bb + vis::BLK_NORM1_B, vis::HIDDEN)?;
        put(
            &format!("{p}.attn.qkv.weight"),
            bb + vis::BLK_QKV_W,
            vis::HIDDEN * 3 * vis::HIDDEN,
        )?;
        put(
            &format!("{p}.attn.qkv.bias"),
            bb + vis::BLK_QKV_B,
            vis::HIDDEN * 3,
        )?;
        put(
            &format!("{p}.attn.proj.weight"),
            bb + vis::BLK_PROJ_W,
            vis::HIDDEN * vis::HIDDEN,
        )?;
        put(
            &format!("{p}.attn.proj.bias"),
            bb + vis::BLK_PROJ_B,
            vis::HIDDEN,
        )?;
        put(&format!("{p}.norm2.weight"), bb + vis::BLK_NORM2_W, vis::HIDDEN)?;
        put(&format!("{p}.norm2.bias"), bb + vis::BLK_NORM2_B, vis::HIDDEN)?;
        put(
            &format!("{p}.mlp.linear_fc1.weight"),
            bb + vis::BLK_FC1_W,
            vis::INTER * vis::HIDDEN,
        )?;
        put(
            &format!("{p}.mlp.linear_fc1.bias"),
            bb + vis::BLK_FC1_B,
            vis::INTER,
        )?;
        put(
            &format!("{p}.mlp.linear_fc2.weight"),
            bb + vis::BLK_FC2_W,
            vis::HIDDEN * vis::INTER,
        )?;
        put(
            &format!("{p}.mlp.linear_fc2.bias"),
            bb + vis::BLK_FC2_B,
            vis::HIDDEN,
        )?;
    }

    put(
        "model.visual.merger.norm.weight",
        vis::W_MERGER_NORM_W,
        vis::HIDDEN,
    )?;
    put(
        "model.visual.merger.norm.bias",
        vis::W_MERGER_NORM_B,
        vis::HIDDEN,
    )?;
    put(
        "model.visual.merger.linear_fc1.weight",
        vis::W_MERGER_FC1_W,
        vis::MERGER_DIM * vis::MERGER_DIM,
    )?;
    put(
        "model.visual.merger.linear_fc1.bias",
        vis::W_MERGER_FC1_B,
        vis::MERGER_DIM,
    )?;
    put(
        "model.visual.merger.linear_fc2.weight",
        vis::W_MERGER_FC2_W,
        out_hidden * vis::MERGER_DIM,
    )?;
    put(
        "model.visual.merger.linear_fc2.bias",
        vis::w_merger_fc2_b(out_hidden),
        out_hidden,
    )?;

    eprintln!(
        "[vis]  packed {:.1} MiB BF16 ViT weights from {} in {:.2}s",
        (buf.len() as f64) / (1024.0 * 1024.0),
        shard_path.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(buf)
}

/// Decode, `smart_resize`, normalize, and patchify an image URL into BF16 patches ready
/// for Ring-0 Blackwell Tensor Core ViT execution (`grid_h * grid_w <= 4096`).
pub fn preprocess_image_url(url: &str, max_pixels: usize) -> Result<PreprocessedImage, String> {
    let bytes = decode_image_url_bytes(url)?;
    preprocess_image_bytes(&bytes, max_pixels)
}

pub fn preprocess_image_bytes(bytes: &[u8], max_pixels: usize) -> Result<PreprocessedImage, String> {
    let cap_pixels = max_pixels.min((vis::MAX_PATCHES as usize) * VIT_PATCH * VIT_PATCH);
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("guess image format failed: {e}"))?
        .into_decoder()
        .map_err(|e| format!("decode image header failed: {e}"))?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("decode image failed: {e}"))?;
    dyn_img.apply_orientation(orientation);

    // Alpha-composite transparent images onto white so dark text/diagrams on transparent
    // backgrounds don't collapse into black-on-black when converting to RGB.
    let rgb_src: RgbImage = if dyn_img.color().has_alpha() {
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut out = RgbImage::new(w, h);
        for (dst, src) in out.chunks_exact_mut(3).zip(rgba.chunks_exact(4)) {
            let a = src[3] as u32;
            let inv_a = 255 - a;
            dst[0] = ((src[0] as u32 * a + 255 * inv_a + 127) / 255) as u8;
            dst[1] = ((src[1] as u32 * a + 255 * inv_a + 127) / 255) as u8;
            dst[2] = ((src[2] as u32 * a + 255 * inv_a + 127) / 255) as u8;
        }
        out
    } else {
        dyn_img.to_rgb8()
    };

    let orig_w = rgb_src.width() as usize;
    let orig_h = rgb_src.height() as usize;
    let (rh, rw) = smart_resize(
        orig_h,
        orig_w,
        VIT_PATCH * VIT_MERGE,
        DEFAULT_VISION_MIN_PIXELS.min(cap_pixels),
        cap_pixels,
    )?;
    let rgb = if orig_h == rh && orig_w == rw {
        rgb_src
    } else {
        image::imageops::resize(&rgb_src, rw as u32, rh as u32, FilterType::CatmullRom)
    };
    let raw_rgb = rgb.as_raw();

    let grid_h = rh / VIT_PATCH;
    let grid_w = rw / VIT_PATCH;
    let n_patches = grid_h * grid_w;
    if n_patches > vis::MAX_PATCHES as usize {
        return Err(format!(
            "image patch count {n_patches} exceeds Ring-0 ViT cap {}",
            vis::MAX_PATCHES
        ));
    }
    let blocks_h = grid_h / VIT_MERGE;
    let blocks_w = grid_w / VIT_MERGE;

    let mut patches_bf16 = vec![0u8; n_patches * VIT_PATCH_DIM * 2];
    let mut p_idx = 0usize;
    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..VIT_MERGE {
                for mw in 0..VIT_MERGE {
                    let row = bh * VIT_MERGE + mh;
                    let col = bw * VIT_MERGE + mw;
                    let dst = &mut patches_bf16
                        [p_idx * VIT_PATCH_DIM * 2..(p_idx + 1) * VIT_PATCH_DIM * 2];
                    let y0 = row * VIT_PATCH;
                    let x0 = col * VIT_PATCH;
                    for py in 0..VIT_PATCH {
                        let y = y0 + py;
                        for px in 0..VIT_PATCH {
                            let x = x0 + px;
                            let rgb_off = (y * rw + x) * 3;
                            let r = f32_to_bf16((raw_rgb[rgb_off] as f32) * (2.0 / 255.0) - 1.0)
                                .to_le_bytes();
                            let g = f32_to_bf16((raw_rgb[rgb_off + 1] as f32) * (2.0 / 255.0) - 1.0)
                                .to_le_bytes();
                            let b = f32_to_bf16((raw_rgb[rgb_off + 2] as f32) * (2.0 / 255.0) - 1.0)
                                .to_le_bytes();
                            let pxy = py * VIT_PATCH + px;
                            let put_bf16 = |dst: &mut [u8], elem: usize, v: [u8; 2]| {
                                dst[elem * 2] = v[0];
                                dst[elem * 2 + 1] = v[1];
                            };
                            put_bf16(dst, pxy, r);
                            put_bf16(dst, 256 + pxy, r);
                            put_bf16(dst, 512 + pxy, g);
                            put_bf16(dst, 768 + pxy, g);
                            put_bf16(dst, 1024 + pxy, b);
                            put_bf16(dst, 1280 + pxy, b);
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }

    Ok(PreprocessedImage {
        grid_h: grid_h as u32,
        grid_w: grid_w as u32,
        num_tokens: n_patches / (VIT_MERGE * VIT_MERGE),
        patches_bf16,
    })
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
        while h_bar * w_bar > max_pixels && (h_bar > factor || w_bar > factor) {
            if h_bar >= w_bar && h_bar > factor {
                h_bar -= factor;
            } else if w_bar > factor {
                w_bar -= factor;
            } else {
                break;
            }
        }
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
    if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data:") {
        let rest = &trimmed[5..];
        let Some((meta, data)) = rest.split_once(',') else {
            return Err("malformed data: URI (missing comma)".into());
        };
        if !meta.to_ascii_lowercase().contains(";base64") {
            return Err("only base64 data: image URIs are supported".into());
        }
        return decode_b64_bytes(data);
    }
    if trimmed.len() >= 7
        && (trimmed[..7].eq_ignore_ascii_case("http://")
            || (trimmed.len() >= 8 && trimmed[..8].eq_ignore_ascii_case("https://")))
    {
        return Err(
            "remote HTTP image URLs are not fetched directly by host-proxy; pass data:image/...;base64,..."
                .into(),
        );
    }
    decode_b64_bytes(trimmed)
}
